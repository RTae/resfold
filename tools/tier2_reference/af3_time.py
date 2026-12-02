#!/usr/bin/env python3
"""Write and check paired AF3/native timing queues at the comparison settings.

Keep alternating repeats on one card, with cold compilation and warm execution
recorded separately. No jobs are submitted. Commands and options: README.md.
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

from fuse.tier1_queues import gate_argv  # noqa: E402

from tools.tier2_reference.queues import BUS, OPTIONS, hours, parse_sbatch, sbatch  # noqa: E402

PREFIX = "t2a"
NATIVE = "BioIR-Boltz2"                  # the Tier 2 arm, with its own settings (ceiling_probe.py ARMS)
SCRIPT = "benchmarks/fuse/tier1_timing.sh"
LENGTHS = (1024, 2048, 2560)
REPEATS = (1, 2, 3)
# The order of the arms in each repeat. Each arm runs at three different places, each place holds three different
# arms, and each pair of arms runs in both orders at least once. Repeats 1 and 2 put no two StreamFold runs next
# to each other, and repeat 3 one pair.
ORDERS = {1: ("S", "C-docker", "S-recompute", NATIVE, "S-recompute-offload-whole"),
          2: ("S-recompute", NATIVE, "S-recompute-offload-whole", "C-docker", "S"),
          3: ("C-docker", "S-recompute-offload-whole", NATIVE, "S", "S-recompute")}
ARMS = ORDERS[1]
# Tier 2's settings for every arm but the native one, which keeps its own: 5 samples, 3 recycles and so 4 trunk
# passes, 200 steps (ceiling_probe.py ARMS["BioIR-Boltz2"]). No arm takes a seed from here. Official AF3 and BioIR
# sample with seed 1 (ceiling_probe.py:948,888). StreamFold's harness takes no seed: its generator starts from seed 0
# (benchmarks/run/official_model.py:455). The batches were featurised with seed 1.
SETTINGS = {"TIMING_SAMPLES": 5, "TIMING_RECYCLES": 3, "TIMING_STEPS": 200}
# --time of each job: twice the high end of its expected time plus the driver's 240 s margin, rounded up to a quarter
# hour (the gate's job plan of this part)
LIMITS = {1024: "01:00:00", 2048: "01:15:00", 2560: "01:45:00"}
EXPECTED_HOURS = {1024: (0.14, 0.35), 2048: (0.29, 0.58), 2560: (0.45, 0.84)}   # GPU-hours of one job, low and high
# Host memory: the time jobs of Tier 1 and of Tier 2 on the H100 ask for 192G. One process runs at a time, and the
# earlier time runs of these arms held at most about 20 GiB of host memory each.
HOST_MEM = "192G"
NAME = re.compile(rf"{PREFIX}-time-n(\d+)-r(\d+)")


def time_name(length, repeat):
    return f"{PREFIX}-time-n{length}-r{repeat}"


def label(arm):
    """The driver's label of an arm's run in these jobs, which names its folder and its probe rows."""
    if arm == NATIVE:
        return f"{arm}-warm-fresh"
    allocator = "-expandable" if arm.startswith("S") else ""
    return f"{arm}-official-samples5-recycles3-steps200{allocator}-warm-fresh"


def plan(commit, code_repo, run_root, inputs_dir, native_inputs_dir):
    """The queue lines of the nine time jobs, and the log folder of every job."""
    code_repo, run_root = Path(code_repo), Path(run_root)
    inputs_dir, native_inputs_dir = Path(inputs_dir), Path(native_inputs_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(path.is_absolute() for path in (code_repo, run_root, inputs_dir, native_inputs_dir)):
        raise ValueError("the cluster checkout, the run folder and both input folders must be absolute paths")
    if inputs_dir == native_inputs_dir:
        raise ValueError("StreamFold and official AF3 read the Tier 1 batches, and BioIR the converted inputs: "
                         "two folders")
    lines = ["# StreamFold and official AF3 at Tier 2's settings, written by tools/tier2_reference/af3_time.py write. "
             "Run af3_time.py check --dry-run on it before the throttle reads it."]
    folders = []
    for repeat in REPEATS:
        for length in LENGTHS:
            folder = run_root / "timing" / f"n{length}" / f"r{repeat}"
            env = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=folder / "monitor",
                       TIMING_ROOT=folder, SF_REQUIRE_PCI_BUS=BUS, TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs_dir,
                       TIMING_NATIVE_IDS=NATIVE, TIMING_NATIVE_INPUTS=native_inputs_dir, **SETTINGS,
                       TIMING_FIRST_REPEAT=repeat, TIMING_ALTERNATE=0, TIMING_RUNS="both", TIMING_ALLOW_SHARED=0)
            lines += ["@drain", sbatch(code_repo, time_name(length, repeat), folder, SCRIPT,
                                       [length, 1, *ORDERS[repeat]], LIMITS[length], env, HOST_MEM)]
            folders.append(folder)
    lines.append("@drain")
    return lines, folders


def write_queue(args, plan_of=plan):
    lines, folders = plan_of(args.commit, args.code_repo, args.run_root, args.inputs_dir, args.native_inputs_dir)
    if args.out.exists():
        # A throttle stops when the lines it has read change (throttle_submit.sh:35-37), so write a new file
        raise FileExistsError(f"{args.out} exists: write the block to a new file, then join it to another queue")
    if not args.no_mkdir:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job's own mkdir
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    return lines


def expected_hours():
    """(low, high) GPU-hours of the nine jobs."""
    return (round(sum(EXPECTED_HOURS[n][0] for n in LENGTHS) * len(REPEATS), 2),
            round(sum(EXPECTED_HOURS[n][1] for n in LENGTHS) * len(REPEATS), 2))


def check_queue(path, repo=REPO, dry_run=False):
    """Check the block of this part's jobs in a queue file, then each line against what write writes."""
    repo = Path(repo)
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    parsed = {i: parse_sbatch(row) for i, row in enumerate(rows) if row.startswith("sbatch ")}
    marks = [i for i, (opts, *_) in parsed.items() if str(opts.get("-J", "")).startswith(f"{PREFIX}-")]
    if not marks:
        raise ValueError(f"the queue holds no job of this part (prefix {PREFIX})")
    first, last = marks[0] - 1, marks[-1] + 1
    if first < 0 or last >= len(rows) or rows[first] != "@drain" or rows[last] != "@drain":
        raise ValueError("an @drain line stands before the first job of this part and after its last")
    jobs, skeleton = [], []
    for i in range(first, last + 1):
        row = rows[i]
        if i not in parsed:
            skeleton.append(tuple(row.split()))
            continue
        opts, env, script, argv = parsed[i]
        match = NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"a job of another plan stands inside this part's block: {opts.get('-J')!r}")
        jobs.append(dict(name=opts["-J"], length=int(match[1]), repeat=int(match[2]), opts=opts, env=env,
                         script=script, argv=argv, line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    # No other line of the file may write into a folder of this part, as the time jobs of a queue of the layout of
    # Tier 2 on the H100 would (tools/tier2_reference/queues.py:156): two jobs would share rep<r>/ceiling_probes.csv
    ours = {Path(str(job["env"].get("TIMING_ROOT", ""))) for job in jobs}
    for i, (opts, env, *_) in parsed.items():
        if first <= i <= last:
            continue
        for key in ("TIMING_ROOT", "CEILING_RUN_ROOT"):
            folder = Path(str(env.get(key, "")))
            if env.get(key) and any(folder == mine or mine in folder.parents for mine in ours):
                raise ValueError(f"{opts.get('-J')!r} of another part writes into {folder}, a folder of this part: "
                                 "join the block only to a queue whose time jobs lie elsewhere")

    # The rules of the plan, each with its own message
    for job in jobs:
        opts, env, name = job["opts"], job["env"], job["name"]
        for key, value in OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != HOST_MEM:
            raise ValueError(f"{name}: --mem must be {HOST_MEM}, the host memory of the plan")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if env.get("SF_REQUIRE_PCI_BUS") != BUS:
            raise ValueError(f"{name}: every time job runs on the gen-5 card at {BUS}")
        if env.get("TIMING_ALLOW_SHARED") != "0" or "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a time job runs alone on the node, and a failed fit must not stop it")
        if any(env.get(key) != str(value) for key, value in SETTINGS.items()):
            raise ValueError(f"{name}: the settings must be 5 samples, 3 recycles and 200 steps")
        if env.get("TIMING_NATIVE_IDS") != NATIVE or "TIMING_NATIVE" in env or "TIMING_GATE" in env:
            raise ValueError(f"{name}: only {NATIVE} runs through the native launcher")
        if job["argv"][2:] != list(ORDERS.get(job["repeat"], ())):
            raise ValueError(f"{name}: the arms must run in the order of repeat {job['repeat']}")
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or job["script"] != f"{checkout}/{SCRIPT}":
            raise ValueError(f"{name}: the script must be {SCRIPT} of the job's checkout")
        if not (repo / SCRIPT).is_file():
            raise FileNotFoundError(f"{name}: {SCRIPT} is not in {repo}")
    commits = {job["env"]["CEILING_COMMIT"] for job in jobs}
    checkouts = {job["env"]["BOLTZ_CP_REPO"] for job in jobs}
    if len(commits) != 1 or len(checkouts) != 1:
        raise ValueError("every job runs one checkout at one commit")

    # The order of the plan, then each line as write writes it for these settings
    env = jobs[0]["env"]
    expected, _ = plan(next(iter(commits)), next(iter(checkouts)), Path(env["TIMING_ROOT"]).parents[2],
                       env.get("TIMING_INPUTS", ""), env.get("TIMING_NATIVE_INPUTS", ""))
    want = [tuple(line.split()) if line.startswith("@") else ("job", parse_sbatch(line)[0]["-J"])
            for line in expected if not line.startswith("#")]
    if skeleton != want:
        at = next(i for i in range(max(len(skeleton), len(want)))
                  if i >= len(skeleton) or i >= len(want) or skeleton[i] != want[i])
        got = " ".join(skeleton[at]) if at < len(skeleton) else "the end"
        raise ValueError(f"row {at + 1} of the block differs from the plan: {got}, where the plan has "
                         f"{' '.join(want[at]) if at < len(want) else 'the end'}")
    for job, line in zip(jobs, [line for line in expected if line.startswith("sbatch ")]):
        if shlex.split(job["line"]) != shlex.split(line):
            raise ValueError(f"{job['name']} differs from the line that write writes:\n  {line}")

    total = sum(hours(job["opts"]["--time"]) for job in jobs)
    result = dict(jobs=len(jobs), arms=list(ARMS), pinned_jobs=sum(1 for job in jobs
                                                                   if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  time_limit_gpu_hours=round(total, 2), expected_gpu_hours=expected_hours(),
                  other_rows=len(rows) - (last + 1 - first), dry_run=dry_run)
    if dry_run:
        result.update(dry_run_jobs(jobs, repo))
    return result


def dry_run_jobs(jobs, repo, orders=ORDERS, natives=(NATIVE,), label_of=label):
    """Run each job's timing script and each run's length driver without a GPU.

    The timing script prints each run's gate script and arguments. Each run of the cluster's gate script then runs the
    driver with the arguments that ceiling_gate_fuse.sh adds (tier1_queues.gate_argv), and each native run runs
    benchmarks/tier2/ceiling.sh, against a fake ceiling above the length. Each must give one fit at the job's length,
    with the label and the settings of the plan: the orders, the native arms and the labels of the block."""
    counts = dict(job_scripts_dry_run=0, driver_dry_runs=0)
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    native_gate = str(repo / "benchmarks/tier2/ceiling.sh")
    fuse_gate = str(repo / "benchmarks/fuse/ceiling_gate_fuse.sh")
    seen = set()

    def run(command, env, name):
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            raise RuntimeError(f"{name}: the dry run of {Path(command[1]).name} failed with exit {done.returncode}: "
                               f"{(done.stdout + done.stderr)[-800:]}")
        return done.stdout

    for job in jobs:
        env, name, n = job["env"], job["name"], job["length"]
        timing = {key: value for key, value in env.items() if key.startswith("TIMING_") and key != "TIMING_ROOT"}
        out = run(["bash", str(repo / SCRIPT), *job["argv"]],
                  dict(base, **timing, BOLTZ_CP_REPO=str(repo), TIMING_ROOT="/dry-run", TIMING_DRY_RUN="1"), name)
        runs = [shlex.split(line) for line in out.splitlines() if line.startswith("run ")]
        if [fields[3] for fields in runs] != list(orders[job["repeat"]]):
            raise RuntimeError(f"{name}: the timing script runs {[fields[3] for fields in runs]}")
        for fields in runs:
            gate, arm, args = fields[2], fields[3], fields[4:]
            if not {"--warmup", "--fresh-caches", "--no-prepare", "--no-confirm"} <= set(args) or "--require-fit" in args:
                raise RuntimeError(f"{name}: run {arm} lacks its warm forward, its empty caches, --no-prepare or "
                                   "--no-confirm, or it must fit")
            settings = dict(zip(args, args[1:]))     # each word and the word after it, so each flag and its value
            if settings.get("--lengths") != str(n):
                raise RuntimeError(f"{name}: run {arm} folds {settings.get('--lengths')} tokens, not {n}")
            if arm in natives:
                ok = (gate == native_gate and settings.get("--inputs-dir") == env["TIMING_NATIVE_INPUTS"]
                      and not {"--samples", "--recycles", "--steps", "--feature-profile", "--allocator"} & set(args))
            else:
                ok = (gate == fuse_gate and settings.get("--inputs-dir") == env["TIMING_INPUTS"]
                      and settings.get("--feature-profile") == "official" and settings.get("--samples") == "5"
                      and settings.get("--recycles") == "3" and settings.get("--steps") == "200"
                      and (settings.get("--allocator") == "expandable") == arm.startswith("S")
                      and ("--no-xla-dump" in args) == (not arm.startswith("S")))
            if not ok:
                raise RuntimeError(f"{name}: run {arm} has the wrong gate script, inputs or settings: {gate} "
                                   f"{' '.join(args)}")
            if (arm, n) in seen:
                continue
            seen.add((arm, n))
            with tempfile.TemporaryDirectory() as tmp:
                fake = ["--dry-run", "--fake-ceiling", "12288"]
                if arm in natives:
                    run(["bash", native_gate, arm, *args, *fake],
                        dict(base, BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_RUN_ROOT=tmp,
                             CEILING_DRIVER_PYTHON=sys.executable), name)
                else:
                    argv = gate_argv("ceiling_gate_fuse.sh", arm, args, dict(CEILING_RUN_ROOT=tmp), arm.startswith("S"))
                    run([sys.executable, str(repo / "benchmarks/fuse/ceiling_probe.py"), *argv, *fake,
                         "--time-budget-s", str(int(hours(job["opts"]["--time"]) * 3600))], dict(base), name)
                summaries = list(Path(tmp).glob("*/summary_search_j*.json"))
                if len(summaries) != 1:
                    raise RuntimeError(f"{name}: run {arm} wrote {len(summaries)} summaries")
                summary = json.loads(summaries[0].read_text())
                want = dict(samples=5, recycles=3, steps=200, profile="tier2" if arm in natives else "official")
                got = {key: summary["settings"].get(key) for key in want}
                probes = [(p["N"], p["steps"], p["outcome"]) for p in summary["probes"]]
                if summary["label"] != label_of(arm) or got != want or probes != [(n, 200, "fit")]:
                    raise RuntimeError(f"{name}: run {arm} gave {summary['label']}, {summary['settings']} and "
                                       f"{probes}")
                memory = summary.get("memory_env") or {}
                if arm == "C-docker" and memory.get("XLA_FLAGS") != "--xla_gpu_enable_triton_gemm=false":
                    raise RuntimeError(f"{name}: official AF3 runs without DeepMind's Docker flag: {memory}")
            counts["driver_dry_runs"] += 1
        counts["job_scripts_dry_run"] += 1
    return counts


# ---- The graph block (owner, 2026-10-07) ----------------------------------------------------------------------------
# The time set's BioIR ran eager, and StreamFold replays each denoiser call from a CUDA graph. So the graph block adds
# three more time jobs at 1024 tokens, prefix t2g, in a run folder of its own. Each folds the five arms of ORDERS and
# BioIR Boltz-2 with BioIR's default CUDA graph of its diffusion module (BioIR-Boltz2-graph, an arm of the OpenFold3
# part), which applies up to 1024 tokens only. A ratio between StreamFold and BioIR with its graph then pairs two runs
# of one job that each replay a CUDA graph. Files of BioIR's path changed since Tier 2 on the H100, so a smoke of the
# graph arm at the block's commit and its @require line head the block (the part's stop rule 5):
#   @drain, the smoke, @require, then each time job after an @drain line, and a closing @drain
#
#     af3_time.py write-graph --commit SHA --code-repo W --run-root R --inputs-dir I --native-inputs-dir J --out Q
#
# check reads the graph block when the file holds a job of the prefix t2g (check_file), and the time set otherwise.
GRAPH = "BioIR-Boltz2-graph"
GRAPH_PREFIX = "t2g"
GRAPH_NATIVE = (NATIVE, GRAPH)              # both BioIR arms run through the native launcher
GRAPH_LENGTH = 1024                          # BioIR graphs its diffusion module up to 1024 tokens only
# Each repeat keeps the order of the five arms in ORDERS and puts the graph arm third, fourth and fifth. So each arm
# runs at three places, each place holds three arms, and each pair runs in both orders. No two StreamFold runs and no
# two BioIR runs stand side by side, and no BioIR run comes first.
GRAPH_ORDERS = {1: ("S", "C-docker", GRAPH, "S-recompute", NATIVE, "S-recompute-offload-whole"),
                2: ("S-recompute", NATIVE, "S-recompute-offload-whole", GRAPH, "C-docker", "S"),
                3: ("C-docker", "S-recompute-offload-whole", NATIVE, "S", GRAPH, "S-recompute")}
# --time of each time job by the rule of LIMITS: twice the high end of its job plus the driver's 240 s, rounded up to
# a quarter hour. The time set's jobs at 1024 tokens ran 9.4 to 9.8 minutes, and one more BioIR process makes 0.2 to
# 0.3 h (the gate's job plan of the graph block).
GRAPH_LIMIT = "00:45:00"
GRAPH_EXPECTED_HOURS = (0.2, 0.3)            # GPU-hours of one time job, low and high
# The smoke runs the command, the limit and the hours of the graph smoke of the extras queue (queues.py plan_extras,
# EXTRAS_LIMITS and EXTRAS_EXPECTED_HOURS), in the block's run folder at the block's commit
SMOKE_LIMIT = "01:00:00"
SMOKE_EXPECTED_HOURS = (0.2, 0.5)
MAX_LEN = 12288                              # the --max-len of every Tier 2 smoke (queues.py MAX_LEN)
GRAPH_NAME = re.compile(rf"{GRAPH_PREFIX}-(?:smoke-({re.escape(GRAPH)})|time-n({GRAPH_LENGTH})-r(\d+))")


def graph_smoke_name():
    return f"{GRAPH_PREFIX}-smoke-{GRAPH}"


def graph_time_name(repeat):
    return f"{GRAPH_PREFIX}-time-n{GRAPH_LENGTH}-r{repeat}"


def graph_label(arm):
    """The driver's label of an arm's run in the graph block: each BioIR arm keeps its own settings."""
    return f"{arm}-warm-fresh" if arm in GRAPH_NATIVE else label(arm)


def plan_graph(commit, code_repo, run_root, inputs_dir, native_inputs_dir):
    """The queue lines of the graph block, and the log folder of every job."""
    code_repo, run_root = Path(code_repo), Path(run_root)
    inputs_dir, native_inputs_dir = Path(inputs_dir), Path(native_inputs_dir)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(path.is_absolute() for path in (code_repo, run_root, inputs_dir, native_inputs_dir)):
        raise ValueError("the cluster checkout, the run folder and both input folders must be absolute paths")
    if inputs_dir == native_inputs_dir:
        raise ValueError("StreamFold and official AF3 read the Tier 1 batches, and BioIR the converted inputs: "
                         "two folders")
    smoke = run_root / "smoke" / GRAPH
    lines = ["# The graph block of StreamFold and official AF3 at Tier 2's settings, written by "
             "tools/tier2_reference/af3_time.py write-graph. Run af3_time.py check --dry-run on it before the "
             "throttle reads it.", "@drain",
             sbatch(code_repo, graph_smoke_name(), smoke, "benchmarks/tier2/ceiling.sh",
                    [GRAPH, "--lengths", GRAPH_LENGTH, "--inputs-dir", native_inputs_dir, "--no-prepare",
                     "--fresh-caches", "--require-fit", "--max-len", MAX_LEN], SMOKE_LIMIT,
                    dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=smoke / "monitor",
                         CEILING_RUN_ROOT=smoke), HOST_MEM),
             f"@require {graph_smoke_name()}"]
    folders = [smoke]
    for repeat in REPEATS:
        folder = run_root / "timing" / f"n{GRAPH_LENGTH}" / f"r{repeat}"
        env = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit, SF_MONITOR_DIR=folder / "monitor",
                   TIMING_ROOT=folder, SF_REQUIRE_PCI_BUS=BUS, TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs_dir,
                   TIMING_NATIVE_IDS="+".join(GRAPH_NATIVE), TIMING_NATIVE_INPUTS=native_inputs_dir, **SETTINGS,
                   TIMING_FIRST_REPEAT=repeat, TIMING_ALTERNATE=0, TIMING_RUNS="both", TIMING_ALLOW_SHARED=0)
        lines += ["@drain", sbatch(code_repo, graph_time_name(repeat), folder, SCRIPT,
                                   [GRAPH_LENGTH, 1, *GRAPH_ORDERS[repeat]], GRAPH_LIMIT, env, HOST_MEM)]
        folders.append(folder)
    lines.append("@drain")
    return lines, folders


def graph_expected_hours():
    """(low, high) GPU-hours of the graph block: its smoke and its three time jobs."""
    return tuple(round(SMOKE_EXPECTED_HOURS[i] + GRAPH_EXPECTED_HOURS[i] * len(REPEATS), 2) for i in (0, 1))


def check_graph(path, repo=REPO, dry_run=False):
    """Check the graph block in a queue file, then each line against what write-graph writes.

    The block runs from the @drain line before its smoke to the @drain line after its last job, as check_queue reads
    the time set. It checks no other line of the file, and it refuses a file in which another line writes into a
    folder of the block."""
    repo = Path(repo)
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    parsed = {i: parse_sbatch(row) for i, row in enumerate(rows) if row.startswith("sbatch ")}
    marks = [i for i, (opts, *_) in parsed.items() if str(opts.get("-J", "")).startswith(f"{GRAPH_PREFIX}-")]
    if not marks:
        raise ValueError(f"the queue holds no job of the graph block (prefix {GRAPH_PREFIX})")
    first, last = marks[0] - 1, marks[-1] + 1
    if first < 0 or last >= len(rows) or rows[first] != "@drain" or rows[last] != "@drain":
        raise ValueError("an @drain line stands before the first job of the graph block and after its last")
    jobs, skeleton = [], []
    for i in range(first, last + 1):
        if i not in parsed:
            skeleton.append(tuple(rows[i].split()))
            continue
        opts, env, script, argv = parsed[i]
        match = GRAPH_NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"a job of another plan stands inside the graph block: {opts.get('-J')!r}")
        jobs.append(dict(name=opts["-J"], kind="smoke" if match[1] else "time", length=GRAPH_LENGTH,
                         repeat=int(match[3]) if match[3] else None, opts=opts, env=env, script=script, argv=argv,
                         line=rows[i]))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    # No other line of the file may write into a folder of the block, as in check_queue
    ours = {Path(str(job["env"].get("TIMING_ROOT") or job["env"].get("CEILING_RUN_ROOT") or "")) for job in jobs}
    for i, (opts, env, *_) in parsed.items():
        if first <= i <= last:
            continue
        for key in ("TIMING_ROOT", "CEILING_RUN_ROOT"):
            folder = Path(str(env.get(key, "")))
            if env.get(key) and any(folder == mine or mine in folder.parents for mine in ours):
                raise ValueError(f"{opts.get('-J')!r} of another part writes into {folder}, a folder of the graph "
                                 "block: join the block only to a queue whose folders lie elsewhere")

    # The rules of the plan, each with its own message
    for job in jobs:
        opts, env, name = job["opts"], job["env"], job["name"]
        for key, value in OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != HOST_MEM:
            raise ValueError(f"{name}: --mem must be {HOST_MEM}, the host memory of the plan")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        script = "benchmarks/tier2/ceiling.sh" if job["kind"] == "smoke" else SCRIPT
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or job["script"] != f"{checkout}/{script}":
            raise ValueError(f"{name}: the script must be {script} of the job's checkout")
        if not (repo / script).is_file():
            raise FileNotFoundError(f"{name}: {script} is not in {repo}")
        if job["kind"] == "smoke":
            if job["argv"][:3] != [GRAPH, "--lengths", str(GRAPH_LENGTH)] or "--require-fit" not in job["argv"]:
                raise ValueError(f"{name}: the smoke folds {GRAPH} once at {GRAPH_LENGTH} tokens, and it must fit")
            if "SF_REQUIRE_PCI_BUS" in env or any(key.startswith(("TIMING_", "TIER2_")) for key in env):
                raise ValueError(f"{name}: the smoke takes either card, and it reads no smoke itself")
            continue
        if env.get("SF_REQUIRE_PCI_BUS") != BUS:
            raise ValueError(f"{name}: every time job runs on the gen-5 card at {BUS}")
        if env.get("TIMING_ALLOW_SHARED") != "0" or "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a time job runs alone on the node, and a failed fit must not stop it")
        if any(env.get(key) != str(value) for key, value in SETTINGS.items()):
            raise ValueError(f"{name}: the settings must be 5 samples, 3 recycles and 200 steps")
        if env.get("TIMING_NATIVE_IDS") != "+".join(GRAPH_NATIVE) or "TIMING_NATIVE" in env or "TIMING_GATE" in env:
            raise ValueError(f"{name}: both BioIR arms, and only they, run through the native launcher")
        if job["argv"][:2] != [str(GRAPH_LENGTH), "1"] or job["argv"][2:] != list(GRAPH_ORDERS.get(job["repeat"], ())):
            raise ValueError(f"{name}: the six arms must run once at {GRAPH_LENGTH} tokens, in the order of repeat "
                             f"{job['repeat']}")
    commits = {job["env"]["CEILING_COMMIT"] for job in jobs}
    checkouts = {job["env"]["BOLTZ_CP_REPO"] for job in jobs}
    if len(commits) != 1 or len(checkouts) != 1:
        raise ValueError("the smoke and every time job run one checkout at one commit")

    # The order of the plan, then each line as write-graph writes it for these settings
    smokes = [job for job in jobs if job["kind"] == "smoke"]
    times = [job for job in jobs if job["kind"] == "time"]
    if len(smokes) != 1 or not times:
        raise ValueError("the graph block needs its smoke and its time jobs")
    smoke = smokes[0]
    root = Path(str(smoke["env"].get("CEILING_RUN_ROOT", "")))
    if root.name != GRAPH or root.parent.name != "smoke":
        raise ValueError(f"{smoke['name']}: the smoke writes into <run root>/smoke/{GRAPH}")
    argv = smoke["argv"]
    native_inputs = argv[argv.index("--inputs-dir") + 1] if "--inputs-dir" in argv[:-1] else ""
    expected, _ = plan_graph(next(iter(commits)), next(iter(checkouts)), root.parent.parent,
                             times[0]["env"].get("TIMING_INPUTS", ""), native_inputs)
    want = [tuple(line.split()) if line.startswith("@") else ("job", parse_sbatch(line)[0]["-J"])
            for line in expected if not line.startswith("#")]
    if skeleton != want:
        at = next(i for i in range(max(len(skeleton), len(want)))
                  if i >= len(skeleton) or i >= len(want) or skeleton[i] != want[i])
        got = " ".join(skeleton[at]) if at < len(skeleton) else "the end"
        raise ValueError(f"row {at + 1} of the block differs from the plan: {got}, where the plan has "
                         f"{' '.join(want[at]) if at < len(want) else 'the end'}")
    for job, line in zip(jobs, [line for line in expected if line.startswith("sbatch ")]):
        if shlex.split(job["line"]) != shlex.split(line):
            raise ValueError(f"{job['name']} differs from the line that write-graph writes:\n  {line}")

    total = sum(hours(job["opts"]["--time"]) for job in jobs)
    result = dict(jobs=len(jobs), smoke=smoke["name"], time_jobs=len(times), arms=list(GRAPH_ORDERS[1]),
                  smoke_gates=sum(1 for row in skeleton if row[0] == "@require"),
                  pinned_jobs=sum(1 for job in jobs if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  time_limit_gpu_hours=round(total, 2), expected_gpu_hours=graph_expected_hours(),
                  other_rows=len(rows) - (last + 1 - first), dry_run=dry_run)
    if dry_run:
        dry_run_smoke(smoke, repo)
        counts = dry_run_jobs(times, repo, GRAPH_ORDERS, GRAPH_NATIVE, graph_label)
        result.update({key: value + 1 for key, value in counts.items()})   # with the smoke's own run
    return result


def dry_run_smoke(job, repo):
    """Run the smoke's launcher and its driver without a GPU, against a fake ceiling above its length. It must give
    one fit at 1024 tokens, with the label and the settings of the graph arm."""
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run(["bash", str(Path(repo) / "benchmarks/tier2/ceiling.sh"), *job["argv"], "--dry-run",
                               "--fake-ceiling", "12288"],
                              env=dict(base, BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_RUN_ROOT=tmp,
                                       CEILING_DRIVER_PYTHON=sys.executable),
                              capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            raise RuntimeError(f"{job['name']}: the dry run of ceiling.sh failed with exit {done.returncode}: "
                               f"{(done.stdout + done.stderr)[-800:]}")
        summaries = list(Path(tmp).glob("*/summary_search_j*.json"))
        if len(summaries) != 1:
            raise RuntimeError(f"{job['name']}: the smoke wrote {len(summaries)} summaries")
        summary = json.loads(summaries[0].read_text())
    probes = [(p["N"], p["steps"], p["outcome"]) for p in summary["probes"]]
    if ((summary["arm"], summary["label"]) != (GRAPH, f"{GRAPH}-fresh") or probes != [(GRAPH_LENGTH, 200, "fit")]
            or summary["settings"] != dict(profile="tier2", samples=5, recycles=3, steps=200)):
        raise RuntimeError(f"{job['name']}: the smoke gave {summary['label']}, {summary['settings']} and {probes}")


def check_file(path, repo=REPO, dry_run=False):
    """check: the graph block when the file holds a job of the prefix t2g, else the time set."""
    text = Path(path).read_text()
    if f" -J {GRAPH_PREFIX}-" not in text:
        return check_queue(path, repo, dry_run)
    if f" -J {PREFIX}-" in text:
        raise ValueError(f"the file holds jobs of the time set ({PREFIX}) and of the graph block ({GRAPH_PREFIX}): "
                         "check each block in a file of its own")
    return check_graph(path, repo, dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, text in (("write", "the 9 time jobs of the time set, prefix t2a"),
                          ("write-graph", "the graph block, prefix t2g: a smoke of BioIR Boltz-2 with its own CUDA "
                                          "graph, then 3 time jobs of six arms at 1024 tokens")):
        writer = subparsers.add_parser(command, help=text)
        writer.add_argument("--commit", required=True)
        writer.add_argument("--code-repo", type=Path, required=True)
        writer.add_argument("--run-root", type=Path, required=True)
        writer.add_argument("--inputs-dir", type=Path, required=True,
                            help="the Tier 1 batches of StreamFold and official AF3 (bench_v2/tier1_inputs_20261002)")
        writer.add_argument("--native-inputs-dir", type=Path, required=True,
                            help="the converted inputs that BioIR reads (bench_v2/native_inputs_*)")
        writer.add_argument("--out", type=Path, required=True)
        writer.add_argument("--no-mkdir", action="store_true",
                            help="write the queue without its job folders, for a preview off the cluster")
    checker = subparsers.add_parser("check", help="the graph block when the file holds a t2g job, else the time set")
    checker.add_argument("queue", type=Path)
    checker.add_argument("--repo", type=Path, default=REPO)
    checker.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "write":
        lines = write_queue(args)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} time jobs of StreamFold and official AF3 "
              f"at Tier 2's settings to {args.out}")
    elif args.command == "write-graph":
        lines = write_queue(args, plan_graph)
        print(f"Wrote the graph block, its smoke and {sum(line.startswith('sbatch ') for line in lines) - 1} time "
              f"jobs, to {args.out}")
    else:
        print(json.dumps(check_file(args.queue, args.repo, args.dry_run), indent=2))


if __name__ == "__main__":
    main()
