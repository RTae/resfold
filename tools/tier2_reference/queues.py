#!/usr/bin/env python3
"""Write and check native comparison queues for the existing Slurm tools.

Smokes gate later arms; alternating repeats pair runs on one card. Dry-run
checks exercise real launchers with fake ceilings. Commands: README.md.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path[1:1] = [str(REPO / "benchmarks"), str(REPO / "benchmarks" / "run")]

from fuse.tier1_queues import parse_sbatch  # noqa: E402

PREFIX = "t2h"
CONTROL = "Boltz2-cueq"          # native Boltz-2, the control of every claim (the gate's decision rule 6)
PINNED_ARM = "LMI4Boltz"         # it copies tensors between host and GPU, so it runs on the gen-5 card
SMOKE_ORDER = ("BioIR-Boltz2", "LMI4Boltz", "Boltz2-cueq")   # BioIR first, as its runner is new code
TIME_ORDER = ("Boltz2-cueq", "LMI4Boltz", "BioIR-Boltz2")    # repeat r starts at arm r, then wraps round
SEARCH_ORDER = ("LMI4Boltz", "Boltz2-cueq", "BioIR-Boltz2")  # LMI4Boltz takes the gen-5 card first
FOLLOW_ORDER = ("Boltz2-cueq", "BioIR-Boltz2", "LMI4Boltz")  # the follow-ons, in the order their searches should end
BUS = "27:00.0"                  # the gen-5 H100 of fuse1, Slurm's GPU index 0. Nothing pins the gen-2 card
LENGTHS = (1024, 2048, 2560)
REPEATS = (1, 2, 3)
MAX_LEN = 12288
START_LEN = {"LMI4Boltz": 2560}
# --time of each job. A time job folds all three arms, cold and warm. Its limit is a cap, so it leaves room for
# BioIR's cold start, whose length no run has measured yet.
LIMITS = {"smoke": {"BioIR-Boltz2": "01:00:00", "LMI4Boltz": "00:30:00", "Boltz2-cueq": "00:30:00"},
          "time": {1024: "01:30:00", 2048: "01:30:00", 2560: "02:00:00"},
          "ceiling": {"LMI4Boltz": "08:00:00", "Boltz2-cueq": "03:00:00", "BioIR-Boltz2": "04:00:00"},
          "bisect": {"LMI4Boltz": "08:00:00", "Boltz2-cueq": "03:00:00", "BioIR-Boltz2": "04:00:00"}}
# The gate's expected GPU-hours of each job of the three-arm plan, low and high (its job plan table)
EXPECTED_HOURS = {"smoke": {"BioIR-Boltz2": (0.2, 0.5), "LMI4Boltz": (0.1, 0.2), "Boltz2-cueq": (0.1, 0.2)},
                  "time": {1024: (0.3, 0.6), 2048: (0.45, 0.8), 2560: (0.7, 1.2)},
                  "ceiling": {"LMI4Boltz": (5.0, 8.0), "Boltz2-cueq": (0.9, 1.5), "BioIR-Boltz2": (1.0, 2.6)},
                  "bisect": {"LMI4Boltz": (0.0, 4.5), "Boltz2-cueq": (0.0, 0.5), "BioIR-Boltz2": (0.0, 1.0)}}
OPTIONS = {"-p": "Star", "--nodelist": "fuse1", "--gres": "gpu:H100:1", "--cpus-per-task": "8",
           "--open-mode": "append"}
# Host memory (--mem) of a job. LMI4Boltz copies pair-sized tensors to host memory
# (benchmarks-models/lmi4boltz/src/boltz/model/models/boltz2.py:457,506,539-544), so its search and its follow-on, which climb to
# 12288 tokens, get the 480G of D5's runs. A kernel OOM kill of a probe closes the bracket at a host bound.
HOST_MEM = "192G"
HOST_MEM_SEARCH = {PINNED_ARM: "480G"}
NAME = re.compile(rf"{PREFIX}-(?:(smoke|ceiling|bisect)-(.+)|(time)-n(\d+)-r(\d+))")


def smoke_name(arm):
    return f"{PREFIX}-smoke-{arm}"


def time_name(length, repeat):
    return f"{PREFIX}-time-n{length}-r{repeat}"


def ceiling_name(arm):
    return f"{PREFIX}-ceiling-{arm}"


def bisect_name(arm):
    return f"{PREFIX}-bisect-{arm}"


def host_mem(kind, arm):
    """--mem of a job: more host memory for the search of LMI4Boltz and its follow-on, as they climb to 12288 tokens."""
    return HOST_MEM_SEARCH.get(arm, HOST_MEM) if kind in ("ceiling", "bisect") else HOST_MEM


def time_order(arms, repeat):
    """The arms of repeat r in their order: TIME_ORDER from arm r on, then from its start. Over 3 repeats of three
    arms each arm runs first, second and third once, so no arm keeps one place (decision rule 5)."""
    arms = [arm for arm in TIME_ORDER if arm in arms]
    start = (repeat - 1) % len(arms)
    return arms[start:] + arms[:start]


def hours(limit):
    h, m, s = (int(x) for x in limit.split(":"))
    return h + m / 60 + s / 3600


def sbatch(code_repo, name, log_dir, script, argv, limit, env, mem, *, gres=OPTIONS["--gres"]):
    """One sbatch line. Slurm splits --export at commas, so no value may hold one."""
    if any("," in str(value) for value in env.values()):
        raise ValueError(f"{name}: an --export value holds a comma")
    command = ["sbatch", "-p", OPTIONS["-p"], f"--nodelist={OPTIONS['--nodelist']}", f"--gres={gres}",
               f"--cpus-per-task={OPTIONS['--cpus-per-task']}", f"--mem={mem}",
               f"--time={limit}", f"--open-mode={OPTIONS['--open-mode']}", "-J", name,
               "-o", str(log_dir / "slurm-%j.out"),
               "--export=ALL," + ",".join(f"{key}={value}" for key, value in env.items()),
               str(Path(code_repo) / script), *map(str, argv)]
    return shlex.join(command)


def plan(commit, code_repo, run_root, inputs_dir, arms):
    """The queue lines of the plan for the given arms, and the log folder of every job."""
    code_repo, run_root, inputs_dir = Path(code_repo), Path(run_root), Path(inputs_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(path.is_absolute() for path in (code_repo, run_root, inputs_dir)):
        raise ValueError("the cluster checkout, the inputs and the run folder must be absolute paths")
    arms = tuple(arms)
    if len(set(arms)) != len(arms) or not set(arms) <= set(SMOKE_ORDER):
        raise ValueError(f"the arms are a subset of {', '.join(SMOKE_ORDER)}, each named once")
    if CONTROL not in arms:
        raise ValueError(f"every queue runs the control {CONTROL}: no claim stands without it (decision rule 6)")
    smoke_root = run_root / "smoke"
    lines = ["# Tier 2 on the H100, written by tools/tier2_reference/queues.py write. "
             "Run queues.py check --dry-run on it before the throttle reads it.", "@drain"]
    folders = []

    def job(name, folder, script, argv, limit, pinned, run_var="CEILING_RUN_ROOT", run_dir=None, monitor=None,
            mem=HOST_MEM, **extra):
        env = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=monitor or folder / "monitor")
        env[run_var] = run_dir or folder
        if pinned:
            env["SF_REQUIRE_PCI_BUS"] = BUS
        env.update(extra)
        folders.append(folder)
        lines.append(sbatch(code_repo, name, folder, script, argv, limit, env, mem))

    for arm in (a for a in SMOKE_ORDER if a in arms):
        job(smoke_name(arm), smoke_root / arm, "benchmarks/tier2/ceiling.sh",
            [arm, "--lengths", 1024, "--inputs-dir", inputs_dir, "--no-prepare", "--fresh-caches", "--require-fit",
             "--max-len", MAX_LEN], LIMITS["smoke"][arm], arm == PINNED_ARM)
        lines.append(f"@require {smoke_name(arm)}")
    for repeat in REPEATS:
        for length in LENGTHS:
            lines.append("@drain")
            job(time_name(length, repeat), run_root / "timing" / f"n{length}" / f"r{repeat}",
                "benchmarks/tier2/timing.sh", [length, 1, *time_order(arms, repeat)], LIMITS["time"][length], True,
                run_var="TIMING_ROOT", TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs_dir,
                TIMING_FIRST_REPEAT=repeat, TIMING_ALTERNATE=0, TIMING_RUNS="both", TIMING_ALLOW_SHARED=0,
                TIER2_SMOKE_ROOT=smoke_root)
    lines.append("@drain")
    for arm in (a for a in SEARCH_ORDER if a in arms):
        start = ["--start-len", START_LEN[arm]] if arm in START_LEN else []
        job(ceiling_name(arm), run_root / "ceilings" / arm, "benchmarks/tier2/ceiling.sh",
            [arm, "--inputs-dir", inputs_dir, "--no-prepare", "--max-len", MAX_LEN, *start],
            LIMITS["ceiling"][arm], arm == PINNED_ARM, mem=host_mem("ceiling", arm), TIER2_SMOKE_ROOT=smoke_root)
    for arm in (a for a in FOLLOW_ORDER if a in arms):
        # The follow-on appends to the search's rows, so it shares its run folder but keeps its own monitor. It
        # bisects a bracket wider than 128 tokens, climbs on when no length failed in memory, and else exits 0
        search = run_root / "ceilings" / arm
        lines.append(f"@after {ceiling_name(arm)}")
        job(bisect_name(arm), search, "benchmarks/fuse/ceiling_next.sh",
            ["bisect", arm, "none", arm, "--inputs-dir", inputs_dir, "--no-prepare", "--max-len", MAX_LEN],
            LIMITS["bisect"][arm], arm == PINNED_ARM, monitor=search / "monitor-bisect", mem=host_mem("bisect", arm),
            CEILING_NEXT_DRIVER=code_repo / "benchmarks/tier2/ceiling.sh", NEXT_BISECT_FLAGS="--timing-factor=1",
            NEXT_TIME_LIMIT="go", TIER2_SMOKE_ROOT=smoke_root)
    lines.append("@drain")
    return lines, folders


def write_queue(args):
    lines, folders = plan(args.commit, args.code_repo, args.run_root, args.inputs_dir, args.arms)
    if not args.no_mkdir:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job's own mkdir
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    return lines


def expected_hours(arms):
    """(low, high) GPU-hours of the gate's job plan, which it gives for the three-arm queue only."""
    if set(arms) != set(SMOKE_ORDER):
        return None
    parts = [*EXPECTED_HOURS["smoke"].values(), *EXPECTED_HOURS["ceiling"].values(),
             *EXPECTED_HOURS["bisect"].values(), *(EXPECTED_HOURS["time"][n] for n in LENGTHS for _ in REPEATS)]
    return round(sum(low for low, _ in parts), 2), round(sum(high for _, high in parts), 2)


def check_queue(path, repo=REPO, dry_run=False):
    """Check a written queue against the plan, then against what write writes for its settings."""
    if (part := later_part(Path(path).read_text())) is not None:
        return part(path, repo, dry_run)       # the queue of a later part: OpenFold3 preview2 and graph, or MegaFold
    repo = Path(repo)
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    if not rows or rows[0] != "@drain" or rows[-1] != "@drain":
        raise ValueError("the queue opens and ends with @drain")
    jobs, skeleton = [], []
    for row in rows:
        words = row.split()
        if row.startswith("@"):
            if not (words == ["@drain"] or (len(words) == 2 and words[0] in ("@require", "@after"))):
                raise ValueError(f"only @drain, @require NAME and @after NAME stand in this queue: {row}")
            skeleton.append(tuple(words))
            continue
        if words[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        opts, env, script, argv = parse_sbatch(row)
        match = NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"unknown job name {opts.get('-J')!r}")
        kind = match[1] or match[3]
        jobs.append(dict(name=opts["-J"], kind=kind, arm=match[2], opts=opts, env=env, script=script, argv=argv,
                         line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")

    # The rules of the plan, each with its own message
    for job in jobs:
        opts, env, name = job["opts"], job["env"], job["name"]
        for key, value in OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != host_mem(job["kind"], job["arm"]):
            raise ValueError(f"{name}: --mem must be {host_mem(job['kind'], job['arm'])}, the host memory of the plan")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if env.get("SF_REQUIRE_PCI_BUS") not in (None, BUS):
            raise ValueError(f"{name}: a job may pin only the gen-5 card at {BUS}, never the gen-2 card")
        pinned = job["kind"] == "time" or job["arm"] == PINNED_ARM
        if (env.get("SF_REQUIRE_PCI_BUS") == BUS) != pinned:
            raise ValueError(f"{name}: only the time jobs and the jobs of {PINNED_ARM} pin the gen-5 card")
        if "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a failed fit in a time run must not stop its job")
        if job["kind"] in ("time", "ceiling", "bisect") and "TIER2_SMOKE_ROOT" not in env:
            raise ValueError(f"{name}: a later job must leave out an arm whose smoke did not fit")
        if job["kind"] == "smoke" and ("TIER2_SMOKE_ROOT" in env or "--require-fit" not in job["argv"]):
            raise ValueError(f"{name}: a smoke must fit, and it reads no smoke itself")
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or not job["script"].startswith(checkout + "/benchmarks/"):
            raise ValueError(f"{name}: the script must be a committed script of the job's checkout")
        if not (repo / Path(job["script"]).relative_to(checkout)).is_file():
            raise FileNotFoundError(f"{name}: {job['script']} is not in {repo}")
    commits = {job["env"]["CEILING_COMMIT"] for job in jobs}
    checkouts = {job["env"]["BOLTZ_CP_REPO"] for job in jobs}
    if len(commits) != 1 or len(checkouts) != 1:
        raise ValueError("every job runs one checkout at one commit")
    arms = [job["arm"] for job in jobs if job["kind"] == "smoke"]
    if CONTROL not in arms:
        raise ValueError(f"the queue needs a smoke of the control {CONTROL}")

    # The order of the plan, then each line as write writes it for these settings
    first = next(job for job in jobs if job["kind"] == "smoke")
    run_root = Path(first["env"]["CEILING_RUN_ROOT"]).parent.parent
    inputs_dir = first["argv"][first["argv"].index("--inputs-dir") + 1]
    expected, _ = plan(next(iter(commits)), next(iter(checkouts)), run_root, inputs_dir, arms)
    want = [tuple(line.split()) if line.startswith("@") else ("job", parse_sbatch(line)[0]["-J"])
            for line in expected if not line.startswith("#")]
    if skeleton != want:
        at = next(i for i in range(max(len(skeleton), len(want)))
                  if i >= len(skeleton) or i >= len(want) or skeleton[i] != want[i])
        got = " ".join(skeleton[at]) if at < len(skeleton) else "the end"
        raise ValueError(f"row {at + 1} differs from the plan: {got}, where the plan has "
                         f"{' '.join(want[at]) if at < len(want) else 'the end'}")
    lines = [line for line in expected if line.startswith("sbatch ")]
    for job, line in zip(jobs, lines):
        if shlex.split(job["line"]) != shlex.split(line):
            raise ValueError(f"{job['name']} differs from the line that write writes:\n  {line}")

    total = sum(hours(job["opts"]["--time"]) for job in jobs)
    result = dict(jobs=len(jobs), arms=arms, smoke_gates=sum(1 for row in skeleton if row[0] == "@require"),
                  pinned_jobs=sum(1 for job in jobs if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  time_limit_gpu_hours=round(total, 2), expected_gpu_hours=expected_hours(arms), dry_run=dry_run)
    if dry_run:
        result.update(dry_run_queue(jobs, repo, arms))
    return result


def dry_run_queue(jobs, repo, arms, main_arms=()):
    """Run each job's scripts without a GPU: the smoke filter, the timing script, the chooser and the driver.

    Each run of a later job also runs once more for each failed smoke that leaves its arm out: the smoke of its own
    arm and the smoke of the control, or of each arm of the job's TIER2_SMOKE_GROUP. It must print SKIP, run no
    driver and exit 0 (skip_checks). main_arms are the arms of the queue of Tier 2 on the H100 that a job of the
    extras queue reads from that queue's smoke folder (TIER2_MAIN_SMOKE_ROOT)."""
    counts = dict(job_scripts_dry_run=0, driver_dry_runs=0, skip_checks=0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def smokes(failed=None, keys=("TIER2_SMOKE_ROOT", "TIER2_MAIN_SMOKE_ROOT")):
            """The folders of smoke rows that the keys name: every arm fits, except the arm failed."""
            folders = {}
            for key, names in (("TIER2_SMOKE_ROOT", arms), ("TIER2_MAIN_SMOKE_ROOT", main_arms)):
                if key not in keys or not names:
                    continue
                root = tmp / key.lower() / (f"smoke-{failed}-failed" if failed else "smoke")
                if not root.exists():
                    for arm in names:
                        (root / arm).mkdir(parents=True)
                        status = "oom" if arm == failed else "fit"
                        (root / arm / "ceiling_probes.csv").write_text(f"arm,N,status\n{arm}-fresh,1024,{status}\n")
                folders[key] = str(root)
            return folders

        base = {key: value for key, value in os.environ.items()
                if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
        base.update(BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_DRIVER_PYTHON=sys.executable)

        def run(command, env):
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                raise RuntimeError(f"the dry run of {Path(command[1]).name} failed with exit {result.returncode}: "
                                   f"{(result.stdout + result.stderr)[-800:]}")
            return result.stdout

        def driver(argv, folder, env):
            out = run(["bash", str(repo / "benchmarks/tier2/ceiling.sh"), *argv, "--dry-run", "--fake-ceiling", "2048"],
                      dict(env, CEILING_RUN_ROOT=str(folder)))
            if f"configuration {argv[0]}" not in out or "bracket" not in out:
                raise RuntimeError(f"the driver's dry run of {argv[0]} gave no search result")
            counts["driver_dry_runs"] += 1

        def left_out(command, arm, folder, env, name):
            """A failed smoke of the arm, or of the control, or of any arm of the job's group, leaves the arm out of
            this run: SKIP and exit 0."""
            group = env["TIER2_SMOKE_GROUP"].split("+") if env.get("TIER2_SMOKE_GROUP") else (arm, CONTROL)
            for failed in dict.fromkeys(group):
                empty = folder / f"left-out-{failed}"     # a folder without rows, as a skipped search leaves
                empty.mkdir(parents=True, exist_ok=True)
                out = run(command, dict(env, **smokes(failed, keys=tuple(env)), CEILING_RUN_ROOT=str(empty)))
                if "SKIP" not in out or "configuration" in out:
                    raise RuntimeError(f"{name}: a failed smoke of {failed} did not leave {arm} out")
                counts["skip_checks"] += 1

        def ceiling_run(argv):
            return ["bash", str(repo / "benchmarks/tier2/ceiling.sh"), *argv, "--dry-run", "--fake-ceiling", "2048"]

        for job in jobs:
            folder = tmp / job["name"]
            # the job's own smoke variables, with the dry run's folders of smoke rows in place of the cluster's
            env = dict(base, **{key: value for key, value in job["env"].items() if key.startswith("TIER2_SMOKE")
                                or key == "TIER2_MAIN_SMOKE_ROOT"})
            env.update(smokes(keys=tuple(env)))
            if job["kind"] in ("smoke", "ceiling"):
                driver(job["argv"], folder, env)
                if job["kind"] == "ceiling":
                    left_out(ceiling_run(job["argv"]), job["arm"], folder, env, job["name"])
            elif job["kind"] == "time":
                timing = {key: value for key, value in job["env"].items()
                          if key.startswith("TIMING_") and key != "TIMING_ROOT"}
                out = run(["bash", str(repo / "benchmarks/tier2/timing.sh"), *job["argv"]],
                          dict(env, **timing, TIMING_ROOT=str(folder), TIMING_DRY_RUN="1"))
                runs = [shlex.split(line) for line in out.splitlines() if line.startswith("run ")]
                if len(runs) != len(job["argv"]) - 2:
                    raise RuntimeError(f"{job['name']}: the timing script runs {len(runs)} of its arms")
                for fields in runs:
                    if fields[2] != str(repo / "benchmarks/tier2/ceiling.sh") or not {
                            "--warmup", "--fresh-caches", "--no-prepare"} <= set(fields):
                        raise RuntimeError(f"{job['name']}: a time run lacks its gate script, its warm forward, "
                                           "its empty caches or --no-prepare")
                    driver(fields[3:], folder / fields[3], env)
                    left_out(ceiling_run(fields[3:]), fields[3], folder / fields[3], env, job["name"])
            else:
                # The follow-on reads the search's rows: a bracket to bisect, or a time limit to climb past
                env.update(CEILING_NEXT_DRIVER=str(repo / "benchmarks/tier2/ceiling.sh"),
                           NEXT_BISECT_FLAGS=job["env"]["NEXT_BISECT_FLAGS"],
                           NEXT_TIME_LIMIT=job["env"]["NEXT_TIME_LIMIT"])
                label = job["argv"][1]
                for case, rows in (("bracket", [(4096, "fit", ""), (4608, "oom", "framework_oom")]),
                                   ("climb", [(4096, "fit", ""), (4608, "error", "time_limit")])):
                    search = folder / case
                    search.mkdir(parents=True)
                    (search / "ceiling_probes.csv").write_text("arm,N,status,failure class\n" + "".join(
                        f"{label},{n},{status},{cls}\n" for n, status, cls in rows))
                    out = run(["bash", str(repo / "benchmarks/fuse/ceiling_next.sh"), *job["argv"], "--dry-run",
                               "--fake-ceiling", "4300"], dict(env, CEILING_RUN_ROOT=str(search)))
                    if f"configuration {label}" not in out or "bracket" not in out:
                        raise RuntimeError(f"{job['name']}: the follow-on ran no search in the {case} case")
                    counts["driver_dry_runs"] += 1
                left_out(["bash", str(repo / "benchmarks/fuse/ceiling_next.sh"), *job["argv"], "--dry-run",
                          "--fake-ceiling", "4300"], job["arm"], folder, env, job["name"])
            counts["job_scripts_dry_run"] += 1
    return counts


# The queue of the part "OpenFold3 preview2 and the BioIR CUDA graph" of the same gate, prefix t2x. Its throttle
# starts after the queue of Tier 2 on the H100 has ended, as each @drain line waits for every job of ours on fuse.
#   @drain, three smokes, each with its @require line: the control, BioIR OpenFold3 and the graph arm
#   @drain, the graph job at 1024 tokens: native Boltz-2, BioIR Boltz-2, BioIR Boltz-2 with its graph, one repeat
#   nine OpenFold3 time jobs, each after @drain: repeat 1 at each length, then repeat 2, then repeat 3
#   @drain, the two searches, then each follow-on after an @after line, and a closing @drain
EXTRAS_PREFIX = "t2x"
OF3_CONTROL = "OF3p2-cueq-ds"                # native OpenFold3 0.4.3, the control of BioIR OpenFold3 preview2
OF3_ARMS = (OF3_CONTROL, "BioIR-OF3p2")      # one smoke group: the control's runs serve no other comparison
GRAPH_ARMS = ("Boltz2-cueq", "BioIR-Boltz2", "BioIR-Boltz2-graph")   # the graph job's arms, in their order
EXTRAS_SMOKE_ORDER = (OF3_CONTROL, "BioIR-OF3p2", "BioIR-Boltz2-graph")
EXTRAS_TIME_ORDER = {1: OF3_ARMS, 2: OF3_ARMS[::-1], 3: OF3_ARMS}   # the control first in repeats 1 and 3
EXTRAS_SEARCH_ORDER = (OF3_CONTROL, "BioIR-OF3p2")                 # the control takes the gen-5 card first
EXTRAS_FOLLOW_ORDER = ("BioIR-OF3p2", OF3_CONTROL)                 # in the order their searches should end
GRAPH_LENGTH = 1024                          # BioIR graphs its diffusion module up to 1024 tokens only
# The OpenFold3 time lengths. The third, 2304, lies below the control's modelled fit of its reserved peak, near 2410
# tokens, and 2560 lies above it (the part's predictions). No ratio joins an OpenFold3 arm and a Boltz-2 arm, so the
# part needs no length of Tier 2 on the H100.
EXTRAS_LENGTHS = (1024, 2048, 2304)
EXTRAS_LIMITS = {"smoke": dict.fromkeys(EXTRAS_SMOKE_ORDER, "01:00:00"), "graph": "01:30:00",
                 "time": {1024: "01:30:00", 2048: "02:00:00", 2304: "02:30:00"},
                 "ceiling": {OF3_CONTROL: "06:00:00", "BioIR-OF3p2": "04:00:00"},
                 "bisect": {OF3_CONTROL: "04:00:00", "BioIR-OF3p2": "03:00:00"}}
# The gate's expected GPU-hours of each job of the part's job plan, low and high
EXTRAS_EXPECTED_HOURS = {"smoke": {OF3_CONTROL: (0.15, 0.35), "BioIR-OF3p2": (0.1, 0.3),
                                   "BioIR-Boltz2-graph": (0.2, 0.5)},
                         "graph": (0.3, 0.6), "time": {1024: (0.2, 0.45), 2048: (0.3, 1.05), 2304: (0.35, 1.4)},
                         "ceiling": {OF3_CONTROL: (1.3, 4.2), "BioIR-OF3p2": (1.0, 3.0)},
                         "bisect": {OF3_CONTROL: (0.0, 1.5), "BioIR-OF3p2": (0.0, 1.0)}}
EXTRAS_NAME = re.compile(rf"{EXTRAS_PREFIX}-(?:(smoke|ceiling|bisect)-(.+)|(time)-(graph|OF3p2)-n(\d+)(?:-r(\d+))?)")


def group_of(arm):
    """The arms whose smokes must all fit before a later job of the extras queue runs the arm (smoke_ok.sh)."""
    return GRAPH_ARMS if arm in GRAPH_ARMS else OF3_ARMS


def extras_pinned(kind, arm):
    """The extras jobs on the gen-5 card: every time job, and the control's search and follow-on, as the control
    copies tensors to host memory above 2800 tokens. The smokes and BioIR's search take either card."""
    return kind == "time" or (kind in ("ceiling", "bisect") and arm == OF3_CONTROL)


def plan_extras(commit, code_repo, run_root, inputs_dir, of3_inputs_dir, main_smoke_root):
    """The queue lines of the extras part, and the log folder of every job.

    inputs_dir holds the native Boltz-2 inputs of the graph job, of3_inputs_dir the OpenFold3 query JSON of both
    OpenFold3 arms (tools/tier2_reference/inputs.py, in a folder of its own), and main_smoke_root the smokes of the
    queue of Tier 2 on the H100, which the graph job reads for native Boltz-2 and BioIR Boltz-2."""
    code_repo, run_root = Path(code_repo), Path(run_root)
    inputs_dir, of3_inputs_dir, main_smoke_root = Path(inputs_dir), Path(of3_inputs_dir), Path(main_smoke_root)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(path.is_absolute() for path in (code_repo, run_root, inputs_dir, of3_inputs_dir, main_smoke_root)):
        raise ValueError("the cluster checkout, the inputs, the run folder and the main smoke folder must be "
                         "absolute paths")
    if inputs_dir == of3_inputs_dir:
        raise ValueError("the OpenFold3 inputs need a folder of their own: a run of inputs.py rewrites the "
                         "manifest of its folder")
    smoke_root = run_root / "smoke"
    lines = ["# OpenFold3 preview2 and the BioIR CUDA graph, written by tools/tier2_reference/queues.py write-extras. "
             "Run queues.py check --dry-run on it before the throttle reads it.", "@drain"]
    folders = []

    def job(name, folder, script, argv, limit, pinned, run_var="CEILING_RUN_ROOT", monitor=None, **extra):
        env = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=monitor or folder / "monitor")
        env[run_var] = folder
        if pinned:
            env["SF_REQUIRE_PCI_BUS"] = BUS
        env.update(extra)
        folders.append(folder)
        lines.append(sbatch(code_repo, name, folder, script, argv, limit, env, HOST_MEM))

    def later(arm):
        """The smoke variables of a later job that runs the arm."""
        extra = dict(TIER2_SMOKE_ROOT=smoke_root, TIER2_SMOKE_GROUP="+".join(group_of(arm)))
        if arm in GRAPH_ARMS:
            extra["TIER2_MAIN_SMOKE_ROOT"] = main_smoke_root
        return extra

    for arm in EXTRAS_SMOKE_ORDER:
        job(f"{EXTRAS_PREFIX}-smoke-{arm}", smoke_root / arm, "benchmarks/tier2/ceiling.sh",
            [arm, "--lengths", GRAPH_LENGTH, "--inputs-dir", inputs_dir if arm in GRAPH_ARMS else of3_inputs_dir,
             "--no-prepare", "--fresh-caches", "--require-fit", "--max-len", MAX_LEN],
            EXTRAS_LIMITS["smoke"][arm], extras_pinned("smoke", arm))
        lines.append(f"@require {EXTRAS_PREFIX}-smoke-{arm}")
    timing = dict(run_var="TIMING_ROOT", TIMING_CLUSTER="fuse", TIMING_ALTERNATE=0, TIMING_RUNS="both",
                  TIMING_ALLOW_SHARED=0)
    lines.append("@drain")
    job(f"{EXTRAS_PREFIX}-time-graph-n{GRAPH_LENGTH}", run_root / "timing" / "graph" / f"n{GRAPH_LENGTH}" / "r1",
        "benchmarks/tier2/timing.sh", [GRAPH_LENGTH, 1, *GRAPH_ARMS], EXTRAS_LIMITS["graph"], True,
        TIMING_INPUTS=inputs_dir, TIMING_FIRST_REPEAT=1, **timing, **later(GRAPH_ARMS[-1]))
    for repeat in REPEATS:
        for length in EXTRAS_LENGTHS:
            lines.append("@drain")
            job(f"{EXTRAS_PREFIX}-time-OF3p2-n{length}-r{repeat}", run_root / "timing" / "OF3p2" / f"n{length}" /
                f"r{repeat}", "benchmarks/tier2/timing.sh", [length, 1, *EXTRAS_TIME_ORDER[repeat]],
                EXTRAS_LIMITS["time"][length], True, TIMING_INPUTS=of3_inputs_dir, TIMING_FIRST_REPEAT=repeat,
                **timing, **later(OF3_CONTROL))
    lines.append("@drain")
    for arm in EXTRAS_SEARCH_ORDER:
        job(f"{EXTRAS_PREFIX}-ceiling-{arm}", run_root / "ceilings" / arm, "benchmarks/tier2/ceiling.sh",
            [arm, "--inputs-dir", of3_inputs_dir, "--no-prepare", "--max-len", MAX_LEN],
            EXTRAS_LIMITS["ceiling"][arm], extras_pinned("ceiling", arm), **later(arm))
    for arm in EXTRAS_FOLLOW_ORDER:
        # The follow-on appends to the search's rows, as in plan: it bisects, climbs on, or exits 0
        search = run_root / "ceilings" / arm
        lines.append(f"@after {EXTRAS_PREFIX}-ceiling-{arm}")
        job(f"{EXTRAS_PREFIX}-bisect-{arm}", search, "benchmarks/fuse/ceiling_next.sh",
            ["bisect", arm, "none", arm, "--inputs-dir", of3_inputs_dir, "--no-prepare", "--max-len", MAX_LEN],
            EXTRAS_LIMITS["bisect"][arm], extras_pinned("bisect", arm), monitor=search / "monitor-bisect",
            CEILING_NEXT_DRIVER=code_repo / "benchmarks/tier2/ceiling.sh", NEXT_BISECT_FLAGS="--timing-factor=1",
            NEXT_TIME_LIMIT="go", **later(arm))
    lines.append("@drain")
    return lines, folders


def check_main_smokes(main_smoke_root):
    """Refuse a smoke folder of Tier 2 on the H100 that lacks the smoke row of a main arm of the graph job.

    The graph job reads the smokes of native Boltz-2 and BioIR Boltz-2 from that folder (benchmarks/tier2/smoke_ok.sh,
    TIER2_MAIN_SMOKE_ROOT), and the smoke filter reads a missing row as a smoke that did not fit. So a wrong folder
    would leave every arm of the graph job out without an error. A row of any status passes here: a smoke that did not
    fit still leaves its arm out at run time. write-extras runs this check unless --no-mkdir."""
    import csv

    missing = []
    for arm in GRAPH_ARMS[:-1]:
        path = Path(main_smoke_root) / arm / "ceiling_probes.csv"
        try:
            with path.open(newline="") as handle:
                found = any(row.get("arm") == f"{arm}-fresh" and row.get("N") == str(GRAPH_LENGTH)
                            for row in csv.DictReader(handle))
        except OSError:
            found = False
        if not found:
            missing.append(str(path))
    if missing:
        raise ValueError("--main-smoke-root must name the smoke folder of the queue of Tier 2 on the H100. No smoke "
                         f"row <ARM>-fresh at {GRAPH_LENGTH} tokens in: {', '.join(missing)}")


def write_extras(args):
    lines, folders = plan_extras(args.commit, args.code_repo, args.run_root, args.inputs_dir, args.of3_inputs_dir,
                                 args.main_smoke_root)
    if not args.no_mkdir:
        check_main_smokes(args.main_smoke_root)        # on the cluster: the folder that the graph job will read
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job's own mkdir
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    return lines


def extras_expected_hours():
    """(low, high) GPU-hours of the part's job plan."""
    hours = EXTRAS_EXPECTED_HOURS
    parts = [*hours["smoke"].values(), hours["graph"], *hours["ceiling"].values(), *hours["bisect"].values(),
             *(hours["time"][n] for n in EXTRAS_LENGTHS for _ in REPEATS)]
    return round(sum(low for low, _ in parts), 2), round(sum(high for _, high in parts), 2)


def check_extras(path, repo=REPO, dry_run=False):
    """Check a written extras queue against its plan, then against what write-extras writes for its settings."""
    repo = Path(repo)
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    if not rows or rows[0] != "@drain" or rows[-1] != "@drain":
        raise ValueError("the queue opens and ends with @drain")
    jobs, skeleton = [], []
    for row in rows:
        words = row.split()
        if row.startswith("@"):
            if not (words == ["@drain"] or (len(words) == 2 and words[0] in ("@require", "@after"))):
                raise ValueError(f"only @drain, @require NAME and @after NAME stand in this queue: {row}")
            skeleton.append(tuple(words))
            continue
        if words[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        opts, env, script, argv = parse_sbatch(row)
        match = EXTRAS_NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"unknown job name {opts.get('-J')!r}")
        kind = match[1] or match[3]
        arm = match[2] or (GRAPH_ARMS[-1] if match[4] == "graph" else OF3_CONTROL)
        jobs.append(dict(name=opts["-J"], kind=kind, arm=arm, opts=opts, env=env, script=script, argv=argv,
                         line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")

    for job in jobs:
        opts, env, name = job["opts"], job["env"], job["name"]
        for key, value in OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != HOST_MEM:
            raise ValueError(f"{name}: --mem must be {HOST_MEM}, the host memory of the plan")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if env.get("SF_REQUIRE_PCI_BUS") not in (None, BUS):
            raise ValueError(f"{name}: a job may pin only the gen-5 card at {BUS}, never the gen-2 card")
        if (env.get("SF_REQUIRE_PCI_BUS") == BUS) != extras_pinned(job["kind"], job["arm"]):
            raise ValueError(f"{name}: only the time jobs and the control's search and follow-on pin the gen-5 card")
        if "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a failed fit in a time run must not stop its job")
        if job["kind"] == "smoke" and (any(key.startswith("TIER2_") for key in env)
                                       or "--require-fit" not in job["argv"]):
            raise ValueError(f"{name}: a smoke must fit, and it reads no smoke itself")
        if job["kind"] != "smoke" and (env.get("TIER2_SMOKE_GROUP") != "+".join(group_of(job["arm"]))
                                       or "TIER2_SMOKE_ROOT" not in env):
            raise ValueError(f"{name}: a later job must leave out every arm of its group when one smoke did not fit")
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or not job["script"].startswith(checkout + "/benchmarks/"):
            raise ValueError(f"{name}: the script must be a committed script of the job's checkout")
        if not (repo / Path(job["script"]).relative_to(checkout)).is_file():
            raise FileNotFoundError(f"{name}: {job['script']} is not in {repo}")
    commits = {job["env"]["CEILING_COMMIT"] for job in jobs}
    checkouts = {job["env"]["BOLTZ_CP_REPO"] for job in jobs}
    if len(commits) != 1 or len(checkouts) != 1:
        raise ValueError("every job runs one checkout at one commit")

    # The order of the plan, then each line as write-extras writes it for these settings
    smokes = {job["arm"]: job for job in jobs if job["kind"] == "smoke"}
    graph = [job for job in jobs if job["kind"] == "time" and job["arm"] == GRAPH_ARMS[-1]]
    if set(smokes) != set(EXTRAS_SMOKE_ORDER) or len(graph) != 1:
        raise ValueError("the queue needs the three smokes and the graph job of the plan")
    settings = dict(run_root=Path(smokes[OF3_CONTROL]["env"]["CEILING_RUN_ROOT"]).parent.parent,
                    inputs_dir=graph[0]["env"].get("TIMING_INPUTS", ""),
                    of3_inputs_dir=smokes[OF3_CONTROL]["argv"][smokes[OF3_CONTROL]["argv"].index("--inputs-dir") + 1],
                    main_smoke_root=graph[0]["env"].get("TIER2_MAIN_SMOKE_ROOT", ""))
    expected, _ = plan_extras(next(iter(commits)), next(iter(checkouts)), **settings)
    want = [tuple(line.split()) if line.startswith("@") else ("job", parse_sbatch(line)[0]["-J"])
            for line in expected if not line.startswith("#")]
    if skeleton != want:
        at = next(i for i in range(max(len(skeleton), len(want)))
                  if i >= len(skeleton) or i >= len(want) or skeleton[i] != want[i])
        got = " ".join(skeleton[at]) if at < len(skeleton) else "the end"
        raise ValueError(f"row {at + 1} differs from the plan: {got}, where the plan has "
                         f"{' '.join(want[at]) if at < len(want) else 'the end'}")
    for job, line in zip(jobs, [line for line in expected if line.startswith("sbatch ")]):
        if shlex.split(job["line"]) != shlex.split(line):
            raise ValueError(f"{job['name']} differs from the line that write-extras writes:\n  {line}")

    total = sum(hours(job["opts"]["--time"]) for job in jobs)
    result = dict(jobs=len(jobs), arms=list(EXTRAS_SMOKE_ORDER),
                  smoke_gates=sum(1 for row in skeleton if row[0] == "@require"),
                  pinned_jobs=sum(1 for job in jobs if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  time_limit_gpu_hours=round(total, 2), expected_gpu_hours=extras_expected_hours(),
                  dry_run=dry_run, **{key: str(value) for key, value in settings.items()})
    if dry_run:
        result.update(dry_run_queue(jobs, repo, EXTRAS_SMOKE_ORDER, main_arms=GRAPH_ARMS[:-1]))
    return result


# The queue of the part "MegaFold at Tier 2's settings and LMI4Boltz at 1 sample" of the same gate (added 2026-10-07),
# prefix t2m. No @drain opens it, so its throttle may start while other jobs of ours run: the smoke and the probe take
# a free card, and the first time job waits at its @drain line for every job of ours on fuse (owner, 2026-10-07). It
# writes 17 jobs, in an order that keeps both cards busy:
#   the smoke of MegaFold with random weights at 1024 tokens, then its @require line
#   the probe of MegaFold's command-line batch at 1024 tokens, which the next @drain line waits for
#   nine time jobs of MegaFold alone, each after @drain: repeat 1 at each length, then repeat 2, then repeat 3
#   @drain, then the three searches of LENGTH_ORDER, then each follow-on after an @after line of its search in the
#   same order, and a closing @drain
# MegaFold's later jobs read its smoke as a group of one arm (benchmarks/tier2/smoke_ok.sh, TIER2_SMOKE_GROUP), as
# MegaFold has no control. The probe reads it too. The diagnostic reads no smoke. Its jobs stand in the last block of
# the queue, which no later job follows, and each 1-sample search starts at a length that fit at 5 samples. So its
# first probe checks the path of its arm (the gate's stop rule 7 of this part).
MEGAFOLD_PREFIX = "t2m"
MEGAFOLD_ARM = "MegaFold-random"
# The probe of MegaFold's command-line batch: one forward of a batch of 5 copies at 1024 tokens, which is predicted to
# run out of memory (owner, 2026-10-07). It needs no bracket, so it probes one length and has no follow-on.
BATCH_ARM = "MegaFold-random-batch5"
MEGAFOLD_ARMS = (MEGAFOLD_ARM, BATCH_ARM)
DIAGNOSTIC_SAMPLES = 1
DIAGNOSTIC_ARMS = (CONTROL, PINNED_ARM)                # native Boltz-2 and LMI4Boltz at 1 sample


def label_of(arm):
    """The driver's label of a search: the arm, with -samples1 for the diagnostic (ceiling_probe.py:635-645)."""
    return arm if arm in MEGAFOLD_ARMS else f"{arm}-samples{DIAGNOSTIC_SAMPLES}"


MEGAFOLD_SEARCHES = (MEGAFOLD_ARM, BATCH_ARM, *DIAGNOSTIC_ARMS)   # every job of the driver's searches, the probe too
# The searches of the last block, then their follow-ons, in this order. LMI4Boltz's pinned search goes first, so that
# it takes the gen-5 card, as in plan: Slurm gives a job the lowest free GPU index. MegaFold's search takes the other
# card, and the GPU gate holds the control's search until a card frees, so a card stays busy whichever search ends first
LENGTH_ORDER = (PINNED_ARM, MEGAFOLD_ARM, CONTROL)
MEGAFOLD_START_LEN = {CONTROL: 2048, PINNED_ARM: 3072}  # each fit at 5 samples. MegaFold climbs from 1024
MEGAFOLD_LIMITS = {"smoke": "01:00:00", "time": {1024: "01:00:00", 2048: "01:30:00", 2560: "02:00:00"},
                   "ceiling": {MEGAFOLD_ARM: "04:00:00", BATCH_ARM: "01:00:00", CONTROL: "03:00:00",
                               PINNED_ARM: "08:00:00"},
                   "bisect": {MEGAFOLD_ARM: "03:00:00", CONTROL: "03:00:00", PINNED_ARM: "08:00:00"}}
# The gate's expected GPU-hours of each job of the part's job plan, low and high
MEGAFOLD_EXPECTED_HOURS = {"smoke": (0.15, 0.3), "time": {1024: (0.25, 0.4), 2048: (0.1, 0.2), 2560: (0.1, 0.2)},
                           "ceiling": {MEGAFOLD_ARM: (1.2, 2.2), BATCH_ARM: (0.05, 0.15), CONTROL: (0.4, 0.8),
                                       PINNED_ARM: (0.9, 3.0)},
                           "bisect": {MEGAFOLD_ARM: (0.0, 0.4), CONTROL: (0.0, 0.4), PINNED_ARM: (0.0, 1.5)}}
MEGAFOLD_NAME = re.compile(rf"{MEGAFOLD_PREFIX}-(?:(smoke|ceiling|bisect)-(.+)|(time)-n(\d+)-r(\d+))")


def megafold_pinned(kind, arm):
    """The jobs on the gen-5 card: every time job, and LMI4Boltz's search and follow-on, as LMI4Boltz copies tensors
    between host memory and the GPU. The smoke and the other searches take either card."""
    return kind == "time" or arm == PINNED_ARM


def megafold_mem(kind, arm):
    """--mem of a job: LMI4Boltz's search and follow-on climb to 12288 tokens, as in the queue of Tier 2 on the H100."""
    return host_mem(kind, arm)


def plan_megafold(commit, code_repo, run_root, megafold_inputs_dir, inputs_dir):
    """The queue lines of the MegaFold part, and the log folder of every job.

    megafold_inputs_dir holds MegaFold's converted inputs (tools/tier2_reference/inputs.py --programs megafold, in a
    folder of its own), and inputs_dir the native Boltz-2 and LMI4Boltz inputs of Tier 2 on the H100, which the
    diagnostic reads."""
    code_repo, run_root = Path(code_repo), Path(run_root)
    megafold_inputs_dir, inputs_dir = Path(megafold_inputs_dir), Path(inputs_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(path.is_absolute() for path in (code_repo, run_root, megafold_inputs_dir, inputs_dir)):
        raise ValueError("the cluster checkout, the inputs and the run folder must be absolute paths")
    if megafold_inputs_dir == inputs_dir:
        raise ValueError("MegaFold's inputs need a folder of their own: a run of inputs.py rewrites the manifest of "
                         "its folder")
    smoke_root = run_root / "smoke"
    lines = ["# MegaFold at Tier 2's settings and LMI4Boltz at 1 sample, written by tools/tier2_reference/queues.py "
             "write-megafold. Run queues.py check --dry-run on it before the throttle reads it."]
    folders = []

    def job(name, folder, script, argv, limit, kind, arm, run_var="CEILING_RUN_ROOT", monitor=None, **extra):
        env = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=monitor or folder / "monitor")
        env[run_var] = folder
        if megafold_pinned(kind, arm):
            env["SF_REQUIRE_PCI_BUS"] = BUS
        env.update(extra)
        folders.append(folder)
        lines.append(sbatch(code_repo, name, folder, script, argv, limit, env, megafold_mem(kind, arm)))

    def smoke_group(arm):
        """MegaFold's later jobs read its smoke as a group of one arm. The diagnostic reads no smoke."""
        return dict(TIER2_SMOKE_ROOT=smoke_root, TIER2_SMOKE_GROUP=MEGAFOLD_ARM) if arm in MEGAFOLD_ARMS else {}

    def inputs_of(arm):
        return megafold_inputs_dir if arm in MEGAFOLD_ARMS else inputs_dir

    def settings_of(arm):
        start = ["--start-len", MEGAFOLD_START_LEN[arm]] if arm in MEGAFOLD_START_LEN else []
        return start + ([] if arm == MEGAFOLD_ARM else ["--samples", DIAGNOSTIC_SAMPLES])

    name = f"{MEGAFOLD_PREFIX}-smoke-{MEGAFOLD_ARM}"
    job(name, smoke_root / MEGAFOLD_ARM, "benchmarks/tier2/ceiling.sh",
        [MEGAFOLD_ARM, "--lengths", 1024, "--inputs-dir", megafold_inputs_dir, "--no-prepare", "--fresh-caches",
         "--require-fit", "--max-len", MAX_LEN], MEGAFOLD_LIMITS["smoke"], "smoke", MEGAFOLD_ARM)
    lines.append(f"@require {name}")
    # The probe of the command-line batch: one length, no --require-fit, as its failure is the predicted result. It
    # takes the free card, and the first time job's @drain line waits for it
    probe = f"{MEGAFOLD_PREFIX}-ceiling-{BATCH_ARM}"
    job(probe, run_root / "ceilings" / BATCH_ARM, "benchmarks/tier2/ceiling.sh",
        [BATCH_ARM, "--lengths", 1024, "--inputs-dir", megafold_inputs_dir, "--no-prepare", "--max-len", MAX_LEN],
        MEGAFOLD_LIMITS["ceiling"][BATCH_ARM], "ceiling", BATCH_ARM, **smoke_group(BATCH_ARM))
    for repeat in REPEATS:
        for length in LENGTHS:
            lines.append("@drain")
            job(f"{MEGAFOLD_PREFIX}-time-n{length}-r{repeat}", run_root / "timing" / f"n{length}" / f"r{repeat}",
                "benchmarks/tier2/timing.sh", [length, 1, MEGAFOLD_ARM], MEGAFOLD_LIMITS["time"][length], "time",
                MEGAFOLD_ARM, run_var="TIMING_ROOT", TIMING_CLUSTER="fuse", TIMING_INPUTS=megafold_inputs_dir,
                TIMING_FIRST_REPEAT=repeat, TIMING_ALTERNATE=0, TIMING_RUNS="both", TIMING_ALLOW_SHARED=0,
                **smoke_group(MEGAFOLD_ARM))
    def search(arm):
        job(f"{MEGAFOLD_PREFIX}-ceiling-{label_of(arm)}", run_root / "ceilings" / label_of(arm),
            "benchmarks/tier2/ceiling.sh", [arm, "--inputs-dir", inputs_of(arm), "--no-prepare", "--max-len", MAX_LEN,
                                            *settings_of(arm)],
            MEGAFOLD_LIMITS["ceiling"][arm], "ceiling", arm, **smoke_group(arm))

    def follow_on(arm):
        # The follow-on appends to the search's rows, as in plan: it bisects, climbs on, or exits 0
        folder = run_root / "ceilings" / label_of(arm)
        lines.append(f"@after {MEGAFOLD_PREFIX}-ceiling-{label_of(arm)}")
        job(f"{MEGAFOLD_PREFIX}-bisect-{label_of(arm)}", folder, "benchmarks/fuse/ceiling_next.sh",
            ["bisect", label_of(arm), "none", arm, "--inputs-dir", inputs_of(arm), "--no-prepare", "--max-len", MAX_LEN,
             *([] if arm == MEGAFOLD_ARM else ["--samples", DIAGNOSTIC_SAMPLES])],
            MEGAFOLD_LIMITS["bisect"][arm], "bisect", arm, monitor=folder / "monitor-bisect",
            CEILING_NEXT_DRIVER=code_repo / "benchmarks/tier2/ceiling.sh", NEXT_BISECT_FLAGS="--timing-factor=1",
            NEXT_TIME_LIMIT="go", **smoke_group(arm))

    lines.append("@drain")
    for arm in LENGTH_ORDER:
        search(arm)
    for arm in LENGTH_ORDER:
        follow_on(arm)
    lines.append("@drain")
    return lines, folders


def write_megafold(args):
    lines, folders = plan_megafold(args.commit, args.code_repo, args.run_root, args.megafold_inputs_dir,
                                   args.inputs_dir)
    if not args.no_mkdir:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job's own mkdir
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    return lines


def megafold_expected_hours():
    """(low, high) GPU-hours of the part's job plan."""
    hours = MEGAFOLD_EXPECTED_HOURS
    parts = [hours["smoke"], *hours["ceiling"].values(), *hours["bisect"].values(),
             *(hours["time"][n] for n in LENGTHS for _ in REPEATS)]
    return round(sum(low for low, _ in parts), 2), round(sum(high for _, high in parts), 2)


def megafold_arm_of(name):
    """The arm of a job of the MegaFold part, from its name: MegaFold for its smoke and time jobs."""
    match = MEGAFOLD_NAME.fullmatch(name)
    if not match:
        raise ValueError(f"unknown job name {name!r}")
    if match[3]:
        return "time", MEGAFOLD_ARM
    label = match[2]
    arms = [arm for arm in MEGAFOLD_SEARCHES if label_of(arm) == label]
    if len(arms) != 1:
        raise ValueError(f"unknown job name {name!r}")
    return match[1], arms[0]


def check_megafold(path, repo=REPO, dry_run=False):
    """Check a written MegaFold queue against its plan, then against what write-megafold writes for its settings."""
    repo = Path(repo)
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    if not rows or rows[-1] != "@drain":
        raise ValueError("the queue ends with @drain")
    jobs, skeleton = [], []
    for row in rows:
        words = row.split()
        if row.startswith("@"):
            if not (words == ["@drain"] or (len(words) == 2 and words[0] in ("@require", "@after"))):
                raise ValueError(f"only @drain, @require NAME and @after NAME stand in this queue: {row}")
            skeleton.append(tuple(words))
            continue
        if words[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        opts, env, script, argv = parse_sbatch(row)
        kind, arm = megafold_arm_of(str(opts.get("-J", "")))
        jobs.append(dict(name=opts["-J"], kind=kind, arm=arm, opts=opts, env=env, script=script, argv=argv, line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")

    for job in jobs:
        opts, env, name = job["opts"], job["env"], job["name"]
        for key, value in OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != megafold_mem(job["kind"], job["arm"]):
            raise ValueError(f"{name}: --mem must be {megafold_mem(job['kind'], job['arm'])}, the host memory of the "
                             "plan")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if env.get("SF_REQUIRE_PCI_BUS") not in (None, BUS):
            raise ValueError(f"{name}: a job may pin only the gen-5 card at {BUS}, never the gen-2 card")
        if (env.get("SF_REQUIRE_PCI_BUS") == BUS) != megafold_pinned(job["kind"], job["arm"]):
            raise ValueError(f"{name}: only the time jobs and the jobs of {PINNED_ARM} pin the gen-5 card")
        if "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a failed fit in a time run must not stop its job")
        if job["kind"] == "smoke" and (any(key.startswith("TIER2_") for key in env)
                                       or "--require-fit" not in job["argv"]):
            raise ValueError(f"{name}: a smoke must fit, and it reads no smoke itself")
        if job["kind"] != "smoke" and job["arm"] in MEGAFOLD_ARMS and (
                env.get("TIER2_SMOKE_GROUP") != MEGAFOLD_ARM or "TIER2_SMOKE_ROOT" not in env):
            raise ValueError(f"{name}: a later job of {MEGAFOLD_ARM} must leave it out when its smoke did not fit")
        if job["arm"] not in MEGAFOLD_ARMS and any(key.startswith("TIER2_") for key in env):
            raise ValueError(f"{name}: the diagnostic at 1 sample reads no smoke")
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or not job["script"].startswith(checkout + "/benchmarks/"):
            raise ValueError(f"{name}: the script must be a committed script of the job's checkout")
        if not (repo / Path(job["script"]).relative_to(checkout)).is_file():
            raise FileNotFoundError(f"{name}: {job['script']} is not in {repo}")
    commits = {job["env"]["CEILING_COMMIT"] for job in jobs}
    checkouts = {job["env"]["BOLTZ_CP_REPO"] for job in jobs}
    if len(commits) != 1 or len(checkouts) != 1:
        raise ValueError("every job runs one checkout at one commit")

    # The order of the plan, then each line as write-megafold writes it for these settings
    smoke = [job for job in jobs if job["kind"] == "smoke"]
    diagnostic = [job for job in jobs if job["kind"] == "ceiling" and job["arm"] == CONTROL]
    if len(smoke) != 1 or len(diagnostic) != 1:
        raise ValueError("the queue needs the smoke of MegaFold and the control's search of the plan")
    settings = dict(run_root=Path(smoke[0]["env"]["CEILING_RUN_ROOT"]).parent.parent,
                    megafold_inputs_dir=smoke[0]["argv"][smoke[0]["argv"].index("--inputs-dir") + 1],
                    inputs_dir=diagnostic[0]["argv"][diagnostic[0]["argv"].index("--inputs-dir") + 1])
    expected, _ = plan_megafold(next(iter(commits)), next(iter(checkouts)), **settings)
    want = [tuple(line.split()) if line.startswith("@") else ("job", parse_sbatch(line)[0]["-J"])
            for line in expected if not line.startswith("#")]
    if skeleton != want:
        at = next(i for i in range(max(len(skeleton), len(want)))
                  if i >= len(skeleton) or i >= len(want) or skeleton[i] != want[i])
        got = " ".join(skeleton[at]) if at < len(skeleton) else "the end"
        raise ValueError(f"row {at + 1} differs from the plan: {got}, where the plan has "
                         f"{' '.join(want[at]) if at < len(want) else 'the end'}")
    for job, line in zip(jobs, [line for line in expected if line.startswith("sbatch ")]):
        if shlex.split(job["line"]) != shlex.split(line):
            raise ValueError(f"{job['name']} differs from the line that write-megafold writes:\n  {line}")

    total = sum(hours(job["opts"]["--time"]) for job in jobs)
    result = dict(jobs=len(jobs), arms=[label_of(arm) for arm in MEGAFOLD_SEARCHES],
                  smoke_gates=sum(1 for row in skeleton if row[0] == "@require"),
                  pinned_jobs=sum(1 for job in jobs if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  time_limit_gpu_hours=round(total, 2), expected_gpu_hours=megafold_expected_hours(),
                  dry_run=dry_run, **{key: str(value) for key, value in settings.items()})
    if dry_run:
        counts = dry_run_queue([job for job in jobs if job["arm"] in MEGAFOLD_ARMS], repo, (MEGAFOLD_ARM,))
        diagnostic_counts = dry_run_diagnostic([job for job in jobs if job["arm"] not in MEGAFOLD_ARMS], repo)
        result.update({key: counts[key] + diagnostic_counts.get(key, 0) for key in counts})
    return result


def dry_run_diagnostic(jobs, repo):
    """Run the scripts of the diagnostic's jobs without a GPU: each search's driver against a fake ceiling, and each
    follow-on's chooser in a bracket case and a climb case. These jobs read no smoke, so no case leaves an arm out."""
    counts = dict(job_scripts_dry_run=0, driver_dry_runs=0)
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    base.update(BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_DRIVER_PYTHON=sys.executable)

    def run(command, env, label):
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        out = result.stdout
        if result.returncode != 0 or f"configuration {label}" not in out or "bracket" not in out:
            raise RuntimeError(f"the dry run of {Path(command[1]).name} for {label} failed with exit "
                               f"{result.returncode}: {(out + result.stderr)[-800:]}")
        if "SKIP" in out:
            raise RuntimeError(f"the diagnostic's {label} read a smoke: {out[-400:]}")
        counts["driver_dry_runs"] += 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for job in jobs:
            folder = tmp / job["name"]
            label = label_of(job["arm"])
            if job["kind"] == "ceiling":
                folder.mkdir(parents=True)
                run(["bash", str(repo / "benchmarks/tier2/ceiling.sh"), *job["argv"], "--dry-run", "--fake-ceiling",
                     "4300"], dict(base, CEILING_RUN_ROOT=str(folder)), label)
            else:
                env = dict(base, CEILING_NEXT_DRIVER=str(repo / "benchmarks/tier2/ceiling.sh"),
                           NEXT_BISECT_FLAGS=job["env"]["NEXT_BISECT_FLAGS"], NEXT_TIME_LIMIT=job["env"]["NEXT_TIME_LIMIT"])
                for case, rows in (("bracket", [(4096, "fit", ""), (4608, "oom", "framework_oom")]),
                                   ("climb", [(4096, "fit", ""), (4608, "error", "time_limit")])):
                    search = folder / case
                    search.mkdir(parents=True)
                    (search / "ceiling_probes.csv").write_text("arm,N,status,failure class\n" + "".join(
                        f"{label},{n},{status},{cls}\n" for n, status, cls in rows))
                    run(["bash", str(repo / "benchmarks/fuse/ceiling_next.sh"), *job["argv"], "--dry-run",
                         "--fake-ceiling", "4300"], dict(env, CEILING_RUN_ROOT=str(search)), label)
            counts["job_scripts_dry_run"] += 1
    return counts


def later_part(text):
    """The checker of a later part's queue, from its job names, or None for the queue of Tier 2 on the H100."""
    parts = [check for prefix, check in ((EXTRAS_PREFIX, check_extras), (MEGAFOLD_PREFIX, check_megafold),
                                                       (CHUNK_PREFIX, check_chunk), (CARD24_PREFIX, check_card24))
             if f" -J {prefix}-" in text]
    if len(parts) > 1:
        raise ValueError("a queue holds the jobs of one part only")
    return parts[0] if parts else None


# The queue of LMI4Boltz with the preprint's chunk flags, the search that the owner added to the MegaFold part on
# 2026-10-08, prefix t2k. It holds two jobs: the 1-sample search of the arm LMI4Boltz-chunk
# (benchmarks/fuse/ceiling_probe.py, tools/lmi4boltz_reference/chunk.py), then its follow-on after an @after line.
# Both pin the gen-5 card and take LMI4Boltz's 480G, as LMI4Boltz copies tensors between host memory and the GPU. The
# chain of the time curves runs them one after the other (benchmarks/cluster/queue_to_chain.sh), so the queue holds no
# @drain line and reads no smoke. The search starts at a length of the driver's ladder at which LMI4Boltz fit at 1
# sample with its defaults, and at its 5-sample fit 3584 at least, so its first probe checks the path of its arm.
CHUNK_PREFIX = "t2k"
CHUNK_ARM = "LMI4Boltz-chunk"
CHUNK_LABEL = f"{CHUNK_ARM}-samples{DIAGNOSTIC_SAMPLES}"   # the driver's label at --samples 1
CHUNK_MIN_START = 3584     # LMI4Boltz's largest fit at 5 samples
CHUNK_MAX_START = 6144     # the limit holds the driver's first estimate, 300 s + 60 s * (N / 1024)**3, up to here
CHUNK_LIMIT = "04:00:00"   # the --time of the search and of its follow-on
CHUNK_EXPECTED_HOURS = (0.7, 2.9)   # the gate's GPU-hours of both jobs, low and high
CHUNK_NAME = re.compile(rf"{CHUNK_PREFIX}-(ceiling|bisect)-{re.escape(CHUNK_LABEL)}")


def chunk_start(start_len):
    """The start length of the search: a length of the driver's ladder from 3584 to 6144 tokens."""
    from fuse.ceiling_probe import BUCKETS, STEP_ABOVE

    start = int(start_len)
    on_ladder = start in BUCKETS or (start > BUCKETS[-1] and (start - BUCKETS[-1]) % STEP_ABOVE == 0)
    if not on_ladder or not CHUNK_MIN_START <= start <= CHUNK_MAX_START:
        raise ValueError(f"--start-len {start_len} must be a length of the driver's ladder from {CHUNK_MIN_START} to "
                         f"{CHUNK_MAX_START} tokens")
    return start


def plan_chunk(commit, code_repo, run_root, inputs_dir, start_len):
    """The queue lines of the chunk search, and the log folder of each job. inputs_dir holds the native Boltz-2 and
    LMI4Boltz inputs of Tier 2 on the H100."""
    code_repo, run_root, inputs_dir = Path(code_repo), Path(run_root), Path(inputs_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(path.is_absolute() for path in (code_repo, run_root, inputs_dir)):
        raise ValueError("the cluster checkout, the inputs and the run folder must be absolute paths")
    start = chunk_start(start_len)
    folder = run_root / "ceilings" / CHUNK_LABEL
    search, follow = f"{CHUNK_PREFIX}-ceiling-{CHUNK_LABEL}", f"{CHUNK_PREFIX}-bisect-{CHUNK_LABEL}"
    mem = HOST_MEM_SEARCH[PINNED_ARM]
    lines = ["# LMI4Boltz with the preprint's chunk flags, written by tools/tier2_reference/queues.py write-chunk. "
             "Run queues.py check --dry-run on it before queue_to_chain.sh reads it."]

    def env(monitor, **extra):
        return dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=monitor, CEILING_RUN_ROOT=folder,
                    SF_REQUIRE_PCI_BUS=BUS, **extra)

    common = ["--inputs-dir", inputs_dir, "--no-prepare", "--max-len", MAX_LEN]
    lines.append(sbatch(code_repo, search, folder, "benchmarks/tier2/ceiling.sh",
                        [CHUNK_ARM, *common, "--start-len", start, "--samples", DIAGNOSTIC_SAMPLES], CHUNK_LIMIT,
                        env(folder / "monitor"), mem))
    # The follow-on appends to the search's rows, as in plan: it bisects, climbs on, or exits 0
    lines.append(f"@after {search}")
    lines.append(sbatch(code_repo, follow, folder, "benchmarks/fuse/ceiling_next.sh",
                        ["bisect", CHUNK_LABEL, "none", CHUNK_ARM, *common, "--samples", DIAGNOSTIC_SAMPLES],
                        CHUNK_LIMIT, env(folder / "monitor-bisect",
                                         CEILING_NEXT_DRIVER=code_repo / "benchmarks/tier2/ceiling.sh",
                                         NEXT_BISECT_FLAGS="--timing-factor=1", NEXT_TIME_LIMIT="go"), mem))
    return lines, [folder]


def write_chunk(args):
    lines, folders = plan_chunk(args.commit, args.code_repo, args.run_root, args.inputs_dir, args.start_len)
    if not args.no_mkdir:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job's own mkdir
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    return lines


def check_chunk(path, repo=REPO, dry_run=False):
    """Check a written chunk queue against its plan, then against what write-chunk writes for its settings."""
    repo = Path(repo)
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    jobs, skeleton = [], []
    for row in rows:
        words = row.split()
        if row.startswith("@"):
            if not (len(words) == 2 and words[0] == "@after"):
                raise ValueError(f"only @after NAME stands in this queue, as a chain runs it: {row}")
            skeleton.append(tuple(words))
            continue
        if words[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        opts, env, script, argv = parse_sbatch(row)
        match = CHUNK_NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"unknown job name {opts.get('-J')!r}")
        jobs.append(dict(name=opts["-J"], kind=match[1], opts=opts, env=env, script=script, argv=argv, line=row))
        skeleton.append(("job", opts["-J"]))
    for job in jobs:
        opts, env, name = job["opts"], job["env"], job["name"]
        for key, value in OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != HOST_MEM_SEARCH[PINNED_ARM]:
            raise ValueError(f"{name}: --mem must be {HOST_MEM_SEARCH[PINNED_ARM]}, the host memory of LMI4Boltz")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if env.get("SF_REQUIRE_PCI_BUS") != BUS:
            raise ValueError(f"{name}: both jobs pin the gen-5 card at {BUS}")
        if any(key.startswith(("TIER2_", "TIMING_")) for key in env):
            raise ValueError(f"{name}: the chunk search reads no smoke and runs no time job")
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or not job["script"].startswith(checkout + "/benchmarks/"):
            raise ValueError(f"{name}: the script must be a committed script of the job's checkout")
        if not (repo / Path(job["script"]).relative_to(checkout)).is_file():
            raise FileNotFoundError(f"{name}: {job['script']} is not in {repo}")
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    commits = {job["env"]["CEILING_COMMIT"] for job in jobs}
    checkouts = {job["env"]["BOLTZ_CP_REPO"] for job in jobs}
    if len(commits) != 1 or len(checkouts) != 1:
        raise ValueError("every job runs one checkout at one commit")
    search = [job for job in jobs if job["kind"] == "ceiling"]
    if len(search) != 1 or "--start-len" not in search[0]["argv"]:
        raise ValueError("the queue needs the search of the plan, with its start length")
    argv = search[0]["argv"]
    settings = dict(run_root=Path(search[0]["env"]["CEILING_RUN_ROOT"]).parent.parent,
                    inputs_dir=argv[argv.index("--inputs-dir") + 1], start_len=argv[argv.index("--start-len") + 1])
    expected, _ = plan_chunk(next(iter(commits)), next(iter(checkouts)), **settings)
    want = [tuple(line.split()) if line.startswith("@") else ("job", parse_sbatch(line)[0]["-J"])
            for line in expected if not line.startswith("#")]
    if skeleton != want:
        raise ValueError(f"the rows differ from the plan: {skeleton}, where the plan has {want}")
    for job, line in zip(jobs, [line for line in expected if line.startswith("sbatch ")]):
        if shlex.split(job["line"]) != shlex.split(line):
            raise ValueError(f"{job['name']} differs from the line that write-chunk writes:\n  {line}")

    total = sum(hours(job["opts"]["--time"]) for job in jobs)
    result = dict(jobs=len(jobs), arms=[CHUNK_LABEL], smoke_gates=0,
                  pinned_jobs=sum(1 for job in jobs if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  time_limit_gpu_hours=round(total, 2), expected_gpu_hours=CHUNK_EXPECTED_HOURS, dry_run=dry_run,
                  **{key: str(value) for key, value in settings.items()})
    if dry_run:
        result.update(dry_run_chunk(jobs, repo, chunk_start(settings["start_len"])))
    return result


def dry_run_chunk(jobs, repo, start):
    """Run the scripts of the chunk queue without a GPU: the search's driver against a fake ceiling 704 tokens above
    its start, and the follow-on's chooser in a bracket case and a climb case above it."""
    counts = dict(job_scripts_dry_run=0, driver_dry_runs=0)
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    base.update(BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_DRIVER_PYTHON=sys.executable)
    ceiling = str(start + 704)

    def run(command, env):
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        out = result.stdout
        if result.returncode != 0 or f"configuration {CHUNK_LABEL}" not in out or "bracket" not in out \
                or "SKIP" in out:
            raise RuntimeError(f"the dry run of {Path(command[1]).name} for {CHUNK_LABEL} failed with exit "
                               f"{result.returncode}: {(out + result.stderr)[-800:]}")
        counts["driver_dry_runs"] += 1

    with tempfile.TemporaryDirectory() as tmp:
        for job in jobs:
            folder = Path(tmp) / job["name"]
            if job["kind"] == "ceiling":
                folder.mkdir(parents=True)
                run(["bash", str(repo / "benchmarks/tier2/ceiling.sh"), *job["argv"], "--dry-run", "--fake-ceiling",
                     ceiling], dict(base, CEILING_RUN_ROOT=str(folder)))
            else:
                env = dict(base, CEILING_NEXT_DRIVER=str(repo / "benchmarks/tier2/ceiling.sh"),
                           NEXT_BISECT_FLAGS=job["env"]["NEXT_BISECT_FLAGS"], NEXT_TIME_LIMIT=job["env"]["NEXT_TIME_LIMIT"])
                for case, last in (("bracket", ("oom", "framework_oom")), ("climb", ("error", "time_limit"))):
                    search = folder / case
                    search.mkdir(parents=True)
                    (search / "ceiling_probes.csv").write_text(
                        f"arm,N,status,failure class\n{CHUNK_LABEL},{start + 512},fit,\n"
                        f"{CHUNK_LABEL},{start + 1024},{last[0]},{last[1]}\n")
                    run(["bash", str(repo / "benchmarks/fuse/ceiling_next.sh"), *job["argv"], "--dry-run",
                         "--fake-ceiling", ceiling], dict(env, CEILING_RUN_ROOT=str(search)))
            counts["job_scripts_dry_run"] += 1
    return counts


# The 1-sample searches of native Boltz-2 and LMI4Boltz on an RTX 4090 of fuse1, the check of the card's size that the
# owner approved on 2026-10-08 (decision 11b), prefix t2r. Each arm runs one search from 1024 tokens to its bracket of
# 128 tokens inside one job, with no follow-on. The two jobs run side by side on fuse1's two RTX 4090 cards, so the
# queue holds no @ line, and each job stands in a batch file of its own: queue_to_chain.sh makes each line of one file
# wait for the line before it (queue_to_chain.sh:154-159). Each batch goes into the chain of the time curves with
# QUEUE_TO_CHAIN_AFTER, and both append to one chain record of the queue. The jobs pin no bus, read no smoke and run
# no time job. Each job asks the launcher for the card with CEILING_GPU=4090, and Slurm for it with sbatch()'s gres,
# which is the H100 for every other part.
CARD24_PREFIX = "t2r"
CARD24_GRES = "gpu:4090:1"
CARD24_GPU = "4090"                  # the card's name for the launcher, and a part of nvidia-smi's name of the card
CARD24_ARMS = DIAGNOSTIC_ARMS        # native Boltz-2 first, then LMI4Boltz
CARD24_START = 1024                  # the first length of the driver's ladder (ceiling_probe.py:191)
# --time of each search: the H100 searches at 1 sample, about 0.5 and 1.0 h of wall time (jobs 18406 and 18403 of
# tier2_ceiling_probes_h100.csv), at 2 to 4 times the time of each probe on the RTX 4090, with room for the probes
# below their largest fit. The chain waits only for the real end
CARD24_LIMITS = {CONTROL: "01:30:00", PINNED_ARM: "02:30:00"}
CARD24_EXPECTED_HOURS = {CONTROL: (0.3, 0.9), PINNED_ARM: (0.8, 1.4)}   # the gate's GPU-hours, low and high
CARD24_DRY_AFTER = "4242"            # the job that each batch waits for in the chain's dry run


def card24_name(arm):
    return f"{CARD24_PREFIX}-ceiling-{label_of(arm)}"


def plan_card24(commit, code_repo, run_root, inputs_dir):
    """The queue lines of the RTX 4090 check, and the log folder of each job. inputs_dir holds the native Boltz-2 and
    LMI4Boltz inputs of Tier 2 on the H100."""
    code_repo, run_root, inputs_dir = Path(code_repo), Path(run_root), Path(inputs_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(path.is_absolute() for path in (code_repo, run_root, inputs_dir)):
        raise ValueError("the cluster checkout, the inputs and the run folder must be absolute paths")
    lines = ["# The 1-sample searches on fuse1's RTX 4090, written by tools/tier2_reference/queues.py write-card24. "
             "Run queues.py check --dry-run on it, then chain each batch with benchmarks/cluster/queue_to_chain.sh."]
    folders = []
    for arm in CARD24_ARMS:
        folder = run_root / "ceilings" / label_of(arm)
        env = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=folder / "monitor",
                   CEILING_RUN_ROOT=folder, CEILING_GPU=CARD24_GPU)
        lines.append(sbatch(code_repo, card24_name(arm), folder, "benchmarks/tier2/ceiling.sh",
                            [arm, "--inputs-dir", inputs_dir, "--no-prepare", "--max-len", MAX_LEN, "--start-len",
                             CARD24_START, "--samples", DIAGNOSTIC_SAMPLES], CARD24_LIMITS[arm], env,
                            host_mem("ceiling", arm), gres=CARD24_GRES))
        folders.append(folder)
    return lines, folders


def card24_batches(lines):
    """The batch files' slices of the queue: one job each, the header with the first."""
    starts = [i for i, line in enumerate(lines) if line.startswith("sbatch ")]
    bounds = [0, *starts[1:], len(lines)]
    return [lines[a:b] for a, b in zip(bounds, bounds[1:])]


def card24_batch_path(queue, k):
    queue = Path(queue)
    return queue.with_name(f"{queue.name[:-len('.txt')]}.b{k}.txt")


def write_card24(args):
    """Write the queue and its two batch files. Refuse any file that exists, before writing any."""
    lines, folders = plan_card24(args.commit, args.code_repo, args.run_root, args.inputs_dir)
    out = Path(args.out)
    if out.suffix != ".txt":
        raise ValueError(f"--out must end in .txt, as each batch is <queue without .txt>.b<k>.txt: {out}")
    parts = card24_batches(lines)
    targets = [out] + [card24_batch_path(out, k) for k in range(1, len(parts) + 1)]
    taken = [str(path) for path in targets if path.exists()]
    if taken:
        # A chain reads its batch while it submits, so never rewrite a queue: write a new one
        raise FileExistsError(f"{', '.join(taken)} exists: write the queue to a new file")
    if not args.no_mkdir:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job's own mkdir
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, part in zip(targets, [lines, *parts]):
        path.write_text("\n".join(part) + "\n")
    return lines


def card24_launcher_problem(repo):
    """Why the launcher of the checkout refuses an RTX 4090 job, or ''. It runs benchmarks/tier2/ceiling.sh as a
    Slurm job would, with CEILING_GPU=4090 and a commit that is not the checkout's. A launcher that takes the card
    stops at its commit check (ceiling.sh:35), before any GPU work. It must also not grep nvidia-smi's name for H100
    alone (ceiling.sh:58). The dry runs of the driver stop before both checks (ceiling.sh:29-31), so they cannot show
    this."""
    script = Path(repo) / "benchmarks/tier2/ceiling.sh"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    env.update(SLURM_JOB_ID="1", CEILING_GPU=CARD24_GPU, CEILING_COMMIT="f" * 40, BOLTZ_CP_REPO=str(repo))
    result = subprocess.run(["bash", str(script), CONTROL], env=env, capture_output=True, text=True, timeout=60)
    out = (result.stdout + result.stderr).strip()
    if "set CEILING_COMMIT" not in out:
        return (f"{script} refuses CEILING_GPU={CARD24_GPU} before its commit check, with exit {result.returncode}: "
                f"{out[-300:] or 'no message'}. Its card checks must take the RTX 4090 (the gate's open decision D1)")
    if re.search(r"grep -q H100\b", script.read_text()):
        return f"{script} still requires an H100 in nvidia-smi's name (the gate's open decision D1)"
    return ""


def check_card24(path, repo=REPO, dry_run=False):
    """Check a written RTX 4090 queue and its batch files against what write-card24 writes for its settings."""
    repo, path = Path(repo), Path(path)
    rows = [line.strip() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    jobs = []
    for row in rows:
        if row.startswith("@"):
            raise ValueError(f"no @ line stands in this queue, as its two searches run side by side: {row}")
        if row.split()[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        opts, env, script, argv = parse_sbatch(row)
        arms = [arm for arm in CARD24_ARMS if opts.get("-J") == card24_name(arm)]
        if not arms:
            raise ValueError(f"unknown job name {opts.get('-J')!r}")
        jobs.append(dict(name=opts["-J"], kind="ceiling", arm=arms[0], opts=opts, env=env, script=script, argv=argv,
                         line=row))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    for job in jobs:
        opts, env, name, arm = job["opts"], job["env"], job["name"], job["arm"]
        for key, value in dict(OPTIONS, **{"--gres": CARD24_GRES}).items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed RTX 4090 on fuse1 and an appended log")
        if opts.get("--mem") != host_mem("ceiling", arm):
            raise ValueError(f"{name}: --mem must be {host_mem('ceiling', arm)}, the host memory of its search")
        if opts.get("--time") != CARD24_LIMITS[arm]:
            raise ValueError(f"{name}: --time must be {CARD24_LIMITS[arm]}, the limit of the plan")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if "SF_REQUIRE_PCI_BUS" in env:
            raise ValueError(f"{name}: no job pins a bus: the bus names an H100 of fuse1, not an RTX 4090")
        if env.get("CEILING_GPU") != CARD24_GPU:
            raise ValueError(f"{name}: CEILING_GPU must be {CARD24_GPU}, so that the launcher takes the RTX 4090")
        if any(key.startswith(("TIER2_", "TIMING_")) for key in env):
            raise ValueError(f"{name}: the RTX 4090 check reads no smoke and runs no time job")
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or not job["script"].startswith(checkout + "/benchmarks/"):
            raise ValueError(f"{name}: the script must be a committed script of the job's checkout")
        if not (repo / Path(job["script"]).relative_to(checkout)).is_file():
            raise FileNotFoundError(f"{name}: {job['script']} is not in {repo}")
    commits = {job["env"]["CEILING_COMMIT"] for job in jobs}
    checkouts = {job["env"]["BOLTZ_CP_REPO"] for job in jobs}
    if len(commits) != 1 or len(checkouts) != 1:
        raise ValueError("every job runs one checkout at one commit")
    if sorted(job["arm"] for job in jobs) != sorted(CARD24_ARMS):
        raise ValueError(f"the queue needs both searches, {' and '.join(map(card24_name, CARD24_ARMS))}")

    # Each line as write-card24 writes it for these settings, then the queue and each batch byte for byte
    first = jobs[0]
    settings = dict(run_root=Path(first["env"]["CEILING_RUN_ROOT"]).parent.parent,
                    inputs_dir=first["argv"][first["argv"].index("--inputs-dir") + 1])
    expected, _ = plan_card24(next(iter(commits)), next(iter(checkouts)), **settings)
    lines = [line for line in expected if line.startswith("sbatch ")]
    if [job["name"] for job in jobs] != [parse_sbatch(line)[0]["-J"] for line in lines]:
        raise ValueError(f"the jobs must run in the order {', '.join(map(card24_name, CARD24_ARMS))}")
    for job, line in zip(jobs, lines):
        if shlex.split(job["line"]) != shlex.split(line):
            raise ValueError(f"{job['name']} differs from the line that write-card24 writes:\n  {line}")
    if path.read_text() != "\n".join(expected) + "\n":
        raise ValueError(f"{path.name} differs from the bytes that write-card24 writes")
    parts = card24_batches(expected)
    batch_files = [card24_batch_path(path, k) for k in range(1, len(parts) + 1)]
    for k, (batch, part) in enumerate(zip(batch_files, parts), 1):
        if not batch.is_file() or batch.read_text() != "\n".join(part) + "\n":
            raise ValueError(f"{batch.name} must hold job {k} of the queue, byte for byte: write it with write-card24")

    total = sum(hours(job["opts"]["--time"]) for job in jobs)
    expected_hours = tuple(round(sum(CARD24_EXPECTED_HOURS[arm][i] for arm in CARD24_ARMS), 2) for i in (0, 1))
    result = dict(jobs=len(jobs), arms=[label_of(arm) for arm in CARD24_ARMS], smoke_gates=0, pinned_jobs=0,
                  batches=[str(batch) for batch in batch_files], time_limit_gpu_hours=round(total, 2),
                  expected_gpu_hours=expected_hours, dry_run=dry_run, **{k: str(v) for k, v in settings.items()})
    if dry_run:
        problem = card24_launcher_problem(repo)
        if problem:
            raise RuntimeError(problem)
        result.update(dry_run_diagnostic(jobs, repo))
        result["chain_dry_runs"] = dry_run_card24_chain(batch_files, repo)
    return result


def dry_run_card24_chain(batch_files, repo):
    """Run each batch through queue_to_chain.sh's dry run after a placeholder job: it must submit its one job, after
    that job, under the job's own name."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("QUEUE_TO_CHAIN_")}
    env.update(QUEUE_TO_CHAIN_DRY_RUN="1", QUEUE_TO_CHAIN_AFTER=CARD24_DRY_AFTER)
    for batch in batch_files:
        (name,) = [parse_sbatch(line)[0]["-J"] for line in batch.read_text().splitlines() if line.startswith("sbatch ")]
        result = subprocess.run(["bash", str(Path(repo) / "benchmarks/cluster/queue_to_chain.sh"), str(batch), "1"],
                                env=env, capture_output=True, text=True, timeout=60)
        submitted = [line.split() for line in result.stdout.splitlines() if line.startswith("sbatch ")]
        if result.returncode != 0 or len(submitted) != 1 or \
                f"--dependency=afterany:{CARD24_DRY_AFTER}" not in submitted[0] or \
                f" -J {name} " not in f" {' '.join(submitted[0])} ":
            raise RuntimeError(f"the chain's dry run of {batch.name} did not submit {name} after job "
                               f"{CARD24_DRY_AFTER}: {(result.stdout + result.stderr)[-600:]}")
    return len(batch_files)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    writer = subparsers.add_parser("write")
    writer.add_argument("--commit", required=True)
    writer.add_argument("--code-repo", type=Path, required=True)
    writer.add_argument("--run-root", type=Path, required=True)
    writer.add_argument("--inputs-dir", type=Path, required=True)
    writer.add_argument("--out", type=Path, required=True)
    writer.add_argument("--arms", nargs="+", choices=SMOKE_ORDER, default=list(SMOKE_ORDER),
                        help="the arms of the queue, the control among them")
    writer.add_argument("--no-mkdir", action="store_true",
                        help="write the queue without its job folders, for a preview off the cluster")
    extras = subparsers.add_parser("write-extras", help="the queue of the part OpenFold3 preview2 and the BioIR "
                                                       "CUDA graph")
    extras.add_argument("--commit", required=True)
    extras.add_argument("--code-repo", type=Path, required=True)
    extras.add_argument("--run-root", type=Path, required=True)
    extras.add_argument("--inputs-dir", type=Path, required=True, help="the native Boltz-2 inputs of the graph job")
    extras.add_argument("--of3-inputs-dir", type=Path, required=True,
                        help="the OpenFold3 query JSON of both OpenFold3 arms, in a folder of its own")
    extras.add_argument("--main-smoke-root", type=Path, required=True,
                        help="the smoke folder of the queue of Tier 2 on the H100, with the smoke rows of native "
                             "Boltz-2 and BioIR Boltz-2")
    extras.add_argument("--out", type=Path, required=True)
    extras.add_argument("--no-mkdir", action="store_true",
                        help="write the queue without its job folders and without the check of --main-smoke-root, "
                             "for a preview off the cluster")
    megafold = subparsers.add_parser("write-megafold", help="the queue of the part MegaFold at Tier 2's settings and "
                                                             "LMI4Boltz at 1 sample")
    megafold.add_argument("--commit", required=True)
    megafold.add_argument("--code-repo", type=Path, required=True)
    megafold.add_argument("--run-root", type=Path, required=True)
    megafold.add_argument("--megafold-inputs-dir", type=Path, required=True,
                          help="MegaFold's converted inputs (inputs.py --programs megafold), in a folder of their own")
    megafold.add_argument("--inputs-dir", type=Path, required=True,
                          help="the native Boltz-2 and LMI4Boltz inputs of Tier 2 on the H100, for the diagnostic")
    megafold.add_argument("--out", type=Path, required=True)
    megafold.add_argument("--no-mkdir", action="store_true",
                          help="write the queue without its job folders, for a preview off the cluster")
    chunk = subparsers.add_parser("write-chunk", help="the queue of LMI4Boltz with the preprint's chunk flags")
    chunk.add_argument("--commit", required=True)
    chunk.add_argument("--code-repo", type=Path, required=True)
    chunk.add_argument("--run-root", type=Path, required=True)
    chunk.add_argument("--inputs-dir", type=Path, required=True,
                       help="the native Boltz-2 and LMI4Boltz inputs of Tier 2 on the H100")
    chunk.add_argument("--start-len", type=int, required=True,
                       help=f"a length of the driver's ladder from {CHUNK_MIN_START} to {CHUNK_MAX_START} at which "
                            "LMI4Boltz fit at 1 sample with its defaults, or 3584")
    chunk.add_argument("--out", type=Path, required=True)
    chunk.add_argument("--no-mkdir", action="store_true",
                       help="write the queue without its job folder, for a preview off the cluster")
    card24 = subparsers.add_parser("write-card24", help="the queue of the 1-sample searches on fuse1's RTX 4090")
    card24.add_argument("--commit", required=True)
    card24.add_argument("--code-repo", type=Path, required=True)
    card24.add_argument("--run-root", type=Path, required=True)
    card24.add_argument("--inputs-dir", type=Path, required=True,
                        help="the native Boltz-2 and LMI4Boltz inputs of Tier 2 on the H100")
    card24.add_argument("--out", type=Path, required=True, help="the queue, ending in .txt, beside its two batches")
    card24.add_argument("--no-mkdir", action="store_true",
                        help="write the queue without its job folders, for a preview off the cluster")
    checker = subparsers.add_parser("check")
    checker.add_argument("queue", type=Path)
    checker.add_argument("--repo", type=Path, default=REPO)
    checker.add_argument("--dry-run", action="store_true")
    # queues.py collect --mirror M --queue Q [--submitted S] [--out DIR] writes the two run files of the results plan
    subparsers.add_parser("collect", add_help=False,
                          help="write the run files from a mirror of the run folder (tools/tier2_reference/collect.py)")
    args, rest = parser.parse_known_args()
    if args.command == "collect":
        from tools.tier2_reference.collect import main as collect

        return collect(rest)
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "write":
        lines = write_queue(args)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of Tier 2 on the H100 to {args.out}")
    elif args.command == "write-extras":
        lines = write_extras(args)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of the OpenFold3 preview2 and graph "
              f"part to {args.out}")
    elif args.command == "write-megafold":
        lines = write_megafold(args)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of the MegaFold part to {args.out}")
    elif args.command == "write-chunk":
        lines = write_chunk(args)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of the chunk search to {args.out}")
    elif args.command == "write-card24":
        lines = write_card24(args)
        batches = ", ".join(str(card24_batch_path(args.out, k)) for k in (1, 2))
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of the RTX 4090 check to {args.out}, "
              f"one in each of {batches}")
    else:
        print(json.dumps(check_queue(args.queue, args.repo, args.dry_run), indent=2))


if __name__ == "__main__":
    sys.exit(main())
