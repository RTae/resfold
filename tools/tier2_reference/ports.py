#!/usr/bin/env python3
"""Write and check paired port/reference smoke, time and ceiling queues.

Port timing requires fitting smokes and exact output identity. Preserve model
settings and precision-switch probes; submit nothing here. See README.md.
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

from tools.tier2_reference import curves, queues  # noqa: E402

parse_sbatch = curves.parse_sbatch
PREFIX = "t2p"
BUS = queues.BUS                       # the gen-5 H100 of fuse1. Every line pins it (the gate's job plan)
HOST_MEM = "192G"
TIME_SCRIPT = "benchmarks/tier2/timing.sh"
SEARCH_SCRIPT = "benchmarks/tier2/ceiling.sh"
NEXT_SCRIPT = "benchmarks/fuse/ceiling_next.sh"
CHAIN_SCRIPT = "benchmarks/cluster/queue_to_chain.sh"
OPENDDE = "OpenDDE-cueq"               # native OpenDDE 1.2.0 with its released weights
REFERENCES = {"Boltz2": "BioIR-Boltz2", "OF3p2": "BioIR-OF3p2"}   # the arm of each check line, by family
PORTS = {"Boltz2": ("Boltz2-S", "Boltz2-S-recompute"), "OF3p2": ("OF3p2-S", "OF3p2-S-recompute")}
# Tier 2's converted inputs, which the check jobs must read again to reproduce its rows (the gate's Inputs)
TIER2_INPUTS = {"Boltz2": Path("/mnt/fuse4_data/tae/bench_v2/native_inputs_adf29398"),
                "OF3p2": Path("/mnt/fuse4_data/tae/inputs/native/openfold3_inputs_32fd8899")}
OPENDDE_INPUTS = re.compile(r"opendde_inputs_[0-9a-f]{8}")
MAX_LEN = 4096
OPENDDE_LENGTHS = (1024, 1536, 2048)
PORT_LENGTHS = (1024, 2048)
CHAIN_MAX = curves.CHAIN_MAX           # queue_to_chain.sh's cap of our listed jobs (QUEUE_TO_CHAIN_MAX)
MAX_LIMIT_S = 8 * 3600                 # the partition's limit
GRID_S = 600                           # a limit is rounded up to 10 minutes (the gate's basis of the hours)
# --time of each job of the gate's job plan. The three OpenDDE time lines take the canary's measured wall in the gate's
# formula: a cold forward of 240.4 s at 1024 tokens and about 55 s of start-up, scaled by (N/1024)^2.6, 1.10 times each
# of the cold and the warm forward plus 120 s, then 1.25 times that, rounded up to 10 minutes
LIMITS = {"t2p-time-Boltz2-n1024-r1": "00:20:00", "t2p-time-OF3p2-n1024-r1": "00:20:00",
          "t2p-smoke-OpenDDE-cueq": "00:30:00", "t2p-time-OpenDDE-n1024-r1": "00:20:00",
          "t2p-ceiling-OpenDDE-cueq": "08:00:00", "t2p-bisect-OpenDDE-cueq": "04:50:00",
          "t2p-time-OpenDDE-n1536-r1": "00:40:00", "t2p-time-OpenDDE-n2048-r1": "01:20:00"}
# The gate gives no limit for a port's lines. These take a smoke's 30 minutes and a paired job's three runs at the
# reference's high hours and more. --limit replaces them
PORT_LIMITS = {"smoke": "00:30:00", 1024: "01:00:00", 2048: "02:00:00"}
# GPU-hours of each job of the gate's job plan: low, central and high
EXPECTED_HOURS = {"t2p-time-Boltz2-n1024-r1": (0.06, 0.08, 0.20), "t2p-time-OF3p2-n1024-r1": (0.06, 0.08, 0.20),
                  "t2p-smoke-OpenDDE-cueq": (0.08, 0.17, 0.30), "t2p-time-OpenDDE-n1024-r1": (0.12, 0.28, 0.48),
                  "t2p-ceiling-OpenDDE-cueq": (0.38, 1.70, 6.53), "t2p-bisect-OpenDDE-cueq": (0.31, 0.95, 3.87),
                  "t2p-time-OpenDDE-n1536-r1": (0.10, 0.60, 1.17), "t2p-time-OpenDDE-n2048-r1": (0.00, 0.60, 2.34)}
# Samples, recycles and steps of each arm (the gate's Settings): OpenDDE's 10 passes are 9 recycles. A port runs its
# reference's settings
SETTINGS = {"BioIR-Boltz2": (5, 3, 200), "BioIR-OF3p2": (5, 3, 200), OPENDDE: (5, 9, 200)}
SETTINGS.update({arm: SETTINGS[REFERENCES[family]] for family, arms in PORTS.items() for arm in arms})
FAKE_CEILING = {OPENDDE: 1792}         # the dry run's largest fit of OpenDDE (D5). Every other arm fits up to 4096
FAKE_CEILING_OTHER = MAX_LEN
FAMILIES = ("Boltz2", "OF3p2", "OpenDDE")
NAME = re.compile(rf"{PREFIX}-(?:(?P<step>smoke|ceiling|bisect)-(?P<arm>.+)|"
                  rf"time-(?P<family>{'|'.join(FAMILIES)})-n(?P<n>\d+)-r1)")


def smoke_name(arm):
    return f"{PREFIX}-smoke-{arm}"


def time_name(family, n):
    return f"{PREFIX}-time-{family}-n{n}-r1"


def seconds(limit):
    match = re.fullmatch(r"(\d\d):(\d\d):(\d\d)", str(limit))
    if not match:
        raise ValueError(f"a limit is HH:MM:SS, not {limit!r}")
    h, m, s = (int(x) for x in match.groups())
    return h * 3600 + m * 60 + s


def check_limit(name, limit):
    s = seconds(limit)
    if not 0 < s <= MAX_LIMIT_S or s % GRID_S:
        raise ValueError(f"{name}: the limit {limit} must be a whole number of 10 minutes, at most 08:00:00")


def jobs_of(with_port=None, opendde=True):
    """The jobs of the plan in queue order. Each is a dict of kind, name, family, arm, arms and length n."""
    if with_port is not None and with_port not in PORTS:
        raise ValueError(f"--with-port takes {' or '.join(PORTS)}: a port takes the place of its reference's check "
                         f"line, and native OpenDDE has none, so the chain would pass {CHAIN_MAX} jobs")
    jobs = []
    for family, reference in REFERENCES.items():
        if family != with_port:
            jobs.append(dict(kind="time", name=time_name(family, 1024), family=family, arm=None, arms=(reference,),
                             n=1024))
            continue
        for arm in PORTS[family]:
            jobs.append(dict(kind="smoke", name=smoke_name(arm), family=family, arm=arm, arms=(arm,), n=1024))
        for n in PORT_LENGTHS:   # one repeat each, the reference first
            jobs.append(dict(kind="time", name=time_name(family, n), family=family, arm=None,
                             arms=(reference, *PORTS[family]), n=n))
    if opendde:
        jobs.append(dict(kind="smoke", name=smoke_name(OPENDDE), family="OpenDDE", arm=OPENDDE, arms=(OPENDDE,),
                         n=1024))
        jobs.append(dict(kind="time", name=time_name("OpenDDE", 1024), family="OpenDDE", arm=None, arms=(OPENDDE,),
                         n=1024))
        for kind in ("ceiling", "bisect"):
            jobs.append(dict(kind=kind, name=f"{PREFIX}-{kind}-{OPENDDE}", family="OpenDDE", arm=OPENDDE,
                             arms=(OPENDDE,), n=None))
        # with a port, line 8 leaves for the next night, so the chain holds 10 jobs (the gate's read-back item 126)
        for n in OPENDDE_LENGTHS[1:] if with_port is None else OPENDDE_LENGTHS[1:2]:
            jobs.append(dict(kind="time", name=time_name("OpenDDE", n), family="OpenDDE", arm=None, arms=(OPENDDE,),
                             n=n))
    if len(jobs) > CHAIN_MAX:
        raise ValueError(f"the plan holds {len(jobs)} jobs, more than the chain's cap of {CHAIN_MAX}")
    return jobs


def default_limit(job):
    if job["name"] in LIMITS and not (job["family"] in PORTS and len(job["arms"]) > 1):
        return LIMITS[job["name"]]
    return PORT_LIMITS["smoke" if job["kind"] == "smoke" else job["n"]]


def overridable(job):
    """Whether --limit may set the job's limit: an OpenDDE line or a port's line, never a check line."""
    return job["family"] == "OpenDDE" or job["kind"] == "smoke" or len(job["arms"]) > 1


def limits_of(jobs, limits=None):
    """The limit of every job: the plan's, or one that --limit sets for an OpenDDE or port line."""
    limits = dict(limits or {})
    names = {job["name"]: job for job in jobs}
    for name, limit in limits.items():
        if name not in names:
            raise ValueError(f"--limit names {name}, which is no job of this queue")
        if not overridable(names[name]):
            raise ValueError(f"--limit {name}: a check line keeps the plan's limit, as it repeats a run of Tier 2")
        check_limit(name, limit)
    return {job["name"]: limits.get(job["name"], default_limit(job)) for job in jobs}


def check_settings(commit, code_repo, run_root, inputs):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    paths = [Path(code_repo), Path(run_root), *map(Path, inputs.values())]
    if not all(path.is_absolute() for path in paths):
        raise ValueError("the cluster checkout, the run folder and every input folder must be absolute paths")
    for what, path in (("the job checkout", code_repo), ("the run folder", run_root)):
        if Path(path).name != f"{PREFIX}_{commit[:8]}":
            raise ValueError(f"{what} must be named {PREFIX}_{commit[:8]} after the commit, not {Path(path).name}")
    for family, folder in TIER2_INPUTS.items():
        if Path(inputs[family]) != folder:
            raise ValueError(f"the {family} check reads Tier 2's inputs {folder}, so it can reproduce Tier 2's rows")
    if "OpenDDE" in inputs and not OPENDDE_INPUTS.fullmatch(Path(inputs["OpenDDE"]).name):
        raise ValueError("the OpenDDE inputs are the converter's folder opendde_inputs_<sha8>")


def plan(commit, code_repo, run_root, boltz2_inputs, of3_inputs, opendde_inputs=None, with_port=None, limits=None):
    """The queue lines of the plan and the log folder of every job. Without opendde_inputs, OpenDDE stays out."""
    inputs = dict(Boltz2=boltz2_inputs, OF3p2=of3_inputs)
    if opendde_inputs is not None:
        inputs["OpenDDE"] = opendde_inputs
    check_settings(commit, code_repo, run_root, inputs)
    inputs = {family: Path(folder) for family, folder in inputs.items()}
    code_repo, run_root = Path(code_repo), Path(run_root)
    jobs = jobs_of(with_port, opendde_inputs is not None)
    limit = limits_of(jobs, limits)
    smoke_root = run_root / "smoke"
    lines = ["# The queue of part 4, ported models against their references, written by tools/tier2_reference/ports.py "
             "write. Run ports.py check --dry-run on it, then chain it with benchmarks/cluster/queue_to_chain.sh.",
             "@drain"]
    folders = []
    for job in jobs:
        kind, family, name = job["kind"], job["family"], job["name"]
        base = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit)
        # only the OpenDDE jobs after the smoke read it. The reference of a check line or of a port's time job has
        # no smoke in this queue, so it runs without one. A port's time job runs the port's arms only after both of
        # its smokes fit with bit-identical outputs (stop rule 10, benchmarks/tier2/port_ok.sh)
        gate = (dict(TIER2_SMOKE_ROOT=smoke_root, TIER2_SMOKE_GROUP=OPENDDE)
                if family == "OpenDDE" and kind != "smoke" else {})
        if kind == "time" and len(job["arms"]) > 1:
            gate = dict(TIER2_PORT_SMOKE_ROOT=smoke_root, TIER2_PORT_PAIR="+".join(PORTS[family]))
        search = ["--inputs-dir", inputs[family], "--no-prepare", "--max-len", MAX_LEN]
        if kind == "smoke":
            folder = smoke_root / job["arm"]
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", CEILING_RUN_ROOT=folder, SF_REQUIRE_PCI_BUS=BUS)
            script, argv = SEARCH_SCRIPT, [job["arm"], "--lengths", 1024, "--inputs-dir", inputs[family],
                                           "--no-prepare", "--fresh-caches", "--require-fit", "--max-len", MAX_LEN]
        elif kind == "time":
            folder = run_root / "timing" / family / f"n{job['n']}" / "r1"
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", TIMING_ROOT=folder, SF_REQUIRE_PCI_BUS=BUS,
                       TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs[family], TIMING_FIRST_REPEAT=1, TIMING_ALTERNATE=0,
                       TIMING_RUNS="both", TIMING_ALLOW_SHARED=0, **gate)
            script, argv = TIME_SCRIPT, [job["n"], 1, *job["arms"]]
        elif kind == "ceiling":
            folder = run_root / "ceilings" / job["arm"]
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", CEILING_RUN_ROOT=folder, SF_REQUIRE_PCI_BUS=BUS, **gate)
            script, argv = SEARCH_SCRIPT, [job["arm"], *search]
        else:
            # The follow-on appends to the search's rows, so it shares its folder but keeps its own monitor. It bisects
            # a bracket wider than 128 tokens, climbs on when no length failed in memory, and else exits 0. Then the
            # switch probe may run once above a switch point, in the switch subfolder of its folder
            folder = run_root / "ceilings" / job["arm"]
            env = dict(base, SF_MONITOR_DIR=folder / "monitor-bisect", CEILING_RUN_ROOT=folder, SF_REQUIRE_PCI_BUS=BUS,
                       CEILING_NEXT_DRIVER=code_repo / SEARCH_SCRIPT, NEXT_BISECT_FLAGS="--timing-factor=1",
                       NEXT_TIME_LIMIT="go", **gate, **SWITCH)
            script, argv = SWITCH_SCRIPT, ["bisect", job["arm"], "none", job["arm"], *search]
        if kind in ("time", "ceiling"):
            lines.append("@drain")
        elif kind == "bisect":
            lines.append(f"@after {PREFIX}-ceiling-{job['arm']}")
        if lines[-1] == "@drain" and lines[-2] == "@drain":
            lines.pop()            # the queue opens with @drain: no second one before its first time job
        lines.append(queues.sbatch(code_repo, name, folder, script, argv, limit[name], env, HOST_MEM))
        if kind == "smoke":
            lines.append(f"@require {name}")
        folders.append(folder)
    lines.append("@drain")
    return lines, folders


# ---- the check ------------------------------------------------------------------------------------------------------

def read(path):
    """The rows of a queue without comments and blank lines, with each sbatch row parsed."""
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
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
        problem = curves.chain_problem(row)
        if problem:
            raise ValueError(f"queue_to_chain.sh would refuse this line: {problem}: {row[:120]}")
        opts, env, script, argv = parse_sbatch(row)
        match = NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"{opts.get('-J')!r} is no job of this part (prefix {PREFIX})")
        kind = match["step"] or "time"
        arm = match["arm"]
        family = match["family"] or next((f for f, arms in PORTS.items() if arm in arms),
                                         "OpenDDE" if arm == OPENDDE else None)
        if family is None:
            raise ValueError(f"{opts['-J']}: {arm} is no arm of this part")
        jobs.append(dict(name=opts["-J"], kind=kind, family=family, arm=arm, n=int(match["n"]) if match["n"] else None,
                         opts=opts, env=env, script=script, argv=argv, line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    if len(jobs) > CHAIN_MAX:
        # the chain's dry run stops before its cap (queue_to_chain.sh:161-168,193-197), so the check counts here
        raise ValueError(f"the queue holds {len(jobs)} jobs, more than the chain's cap of {CHAIN_MAX}")
    return jobs, skeleton


def check_rules(jobs, repo):
    """The rules of the plan, each with its own message."""
    for job in jobs:
        opts, env, name, kind = job["opts"], job["env"], job["name"], job["kind"]
        for key, value in queues.OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != HOST_MEM:
            raise ValueError(f"{name}: --mem must be {HOST_MEM}, the host memory of the plan")
        check_limit(name, opts.get("--time", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if env.get("SF_REQUIRE_PCI_BUS") != BUS:
            raise ValueError(f"{name}: every line pins the gen-5 card at {BUS}: each measures time or copies "
                             "between host and GPU")
        if "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a failed fit in a time run must not stop its job")
        if kind == "smoke":
            if any(key.startswith(("TIER2_", "TIMING_")) for key in env) or "--require-fit" not in job["argv"]:
                raise ValueError(f"{name}: a smoke must fit, and it reads no smoke itself")
        elif job["family"] == "OpenDDE":
            if env.get("TIER2_SMOKE_GROUP") != OPENDDE or "TIER2_SMOKE_ROOT" not in env:
                raise ValueError(f"{name}: a later OpenDDE job must leave the arm out when its smoke did not fit")
        elif kind == "time" and len(job["argv"]) > 3:
            pair = "+".join(PORTS[job["family"]])
            if (env.get("TIER2_PORT_PAIR") != pair or "TIER2_PORT_SMOKE_ROOT" not in env
                    or any(key.startswith("TIER2_SMOKE_") for key in env)):
                raise ValueError(f"{name}: a port's time job runs {pair} only after both smokes fit with bit-identical "
                                 "outputs, and its reference without a smoke")
        elif any(key.startswith("TIER2_") for key in env):
            raise ValueError(f"{name}: a check line reads no smoke, as its reference has none here")
        if kind == "time":
            want = dict(TIMING_FIRST_REPEAT="1", TIMING_ALTERNATE="0", TIMING_RUNS="both", TIMING_ALLOW_SHARED="0")
            if any(env.get(key) != value for key, value in want.items()):
                raise ValueError(f"{name}: a time job runs one repeat alone on the node, cold and warm")
        if kind == "bisect" and any(env.get(key) != value for key, value in SWITCH.items()):
            raise ValueError(f"{name}: the follow-on sets the switch points and probes of OpenDDE, "
                             f"{', '.join(f'{key}={value}' for key, value in SWITCH.items())}")
        script = {"smoke": SEARCH_SCRIPT, "ceiling": SEARCH_SCRIPT, "time": TIME_SCRIPT, "bisect": SWITCH_SCRIPT}[kind]
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or job["script"] != f"{checkout}/{script}":
            raise ValueError(f"{name}: the script must be {script} of the job's checkout")
        if not (Path(repo) / script).is_file():
            raise FileNotFoundError(f"{name}: {script} is not in {repo}")
    if len({job["env"]["CEILING_COMMIT"] for job in jobs}) != 1 or len({job["env"]["BOLTZ_CP_REPO"]
                                                                          for job in jobs}) != 1:
        raise ValueError("every job runs one checkout at one commit")


def settings_of(jobs):
    """The writer's settings of a queue, read from its own lines."""
    times = {(job["family"], job["n"]): job for job in jobs if job["kind"] == "time"}
    smokes = {job["arm"]: job for job in jobs if job["kind"] == "smoke"}
    if ("Boltz2", 1024) not in times or ("OF3p2", 1024) not in times:
        raise ValueError("the queue needs a time job of Boltz2 and of OF3p2 at 1024 tokens")
    first = times[("Boltz2", 1024)]
    ports = sorted({job["family"] for job in smokes.values() if job["family"] in PORTS})
    if len(ports) > 1:
        raise ValueError("the queue holds the lines of two ports: the chain would pass its cap of 10 jobs")

    def inputs(arm):
        argv = smokes[arm]["argv"] if arm in smokes else []
        return argv[argv.index("--inputs-dir") + 1] if "--inputs-dir" in argv[:-1] else None

    return dict(commit=first["env"]["CEILING_COMMIT"], code_repo=first["env"]["BOLTZ_CP_REPO"],
                run_root=Path(first["env"].get("TIMING_ROOT", "")).parents[3],
                boltz2_inputs=first["env"].get("TIMING_INPUTS"),
                of3_inputs=times[("OF3p2", 1024)]["env"].get("TIMING_INPUTS"), opendde_inputs=inputs(OPENDDE),
                with_port=ports[0] if ports else None)


def check_queue(path, repo=REPO, dry_run=False):
    """Check a queue against the plan, then against what write writes for the queue's settings and limits."""
    repo, path = Path(repo), Path(path)
    jobs, skeleton = read(path)
    if not jobs:
        raise ValueError(f"the queue holds no job of this part (prefix {PREFIX})")
    check_rules(jobs, repo)
    settings = settings_of(jobs)
    planned = jobs_of(settings["with_port"], settings["opendde_inputs"] is not None)
    by_name = {job["name"]: job for job in jobs}
    limits = {job["name"]: by_name[job["name"]]["opts"]["--time"] for job in planned
              if overridable(job) and job["name"] in by_name}
    expected, _ = plan(**settings, limits=limits)
    curves.compare(skeleton, jobs, expected, "ports.py write")
    off = {job["name"]: dict(limit=by_name[job["name"]]["opts"]["--time"], plan=default_limit(job)) for job in planned
           if by_name[job["name"]]["opts"]["--time"] != default_limit(job)}
    full = [job["name"] for job in jobs] == list(EXPECTED_HOURS)
    result = dict(jobs=len(jobs), with_port=settings["with_port"], opendde=settings["opendde_inputs"] is not None,
                  smoke_gates=sum(1 for row in skeleton if row[0] == "@require"),
                  pinned_jobs=sum(1 for job in jobs if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  time_limit_gpu_hours=round(sum(seconds(job["opts"]["--time"]) for job in jobs) / 3600, 2),
                  expected_gpu_hours=[round(sum(h[k] for h in EXPECTED_HOURS.values()), 2) for k in range(3)]
                  if full else None, limits_off_plan=off, dry_run=dry_run)
    if dry_run:
        result.update(dry_run_queue(path, jobs, repo))
    return result


# ---- the dry run ----------------------------------------------------------------------------------------------------

def run_order(job):
    """The arms of a time job in the order its one repeat runs them: the line's order, reversed in an even repeat
    when the line sets TIMING_ALTERNATE=1 (benchmarks/fuse/tier1_timing.sh:161-168)."""
    arms, env = list(job["argv"][2:]), job["env"]
    if env.get("TIMING_ALTERNATE") == "1" and int(env.get("TIMING_FIRST_REPEAT", "1")) % 2 == 0:
        return arms[::-1]
    return arms


def arm_ready(repo, arm):
    """Whether the launcher of the checkout takes the arm (benchmarks/tier2/ceiling.sh, its ARMS)."""
    text = (Path(repo) / SEARCH_SCRIPT).read_text()
    match = re.search(r"^ARMS='([^']*)'", text, re.M)
    return bool(match) and arm in match[1].split("|")


def dry_run_queue(path, jobs, repo):
    """Run every job's scripts without a GPU, then the queue through the chain's dry run.

    1. Each smoke and search: the launcher's dry run against the fake ceiling of its arm, 1792 tokens for OpenDDE. Its
       summary must name the arm's samples, recycles and steps of the gate, and a smoke must fit at 1024 tokens.
    2. Each time job: the timing script prints its runs, which must be the job's arms in order, each through the
       launcher with its warm forward, empty caches, no preparation and the job's length and inputs. Each run's dry run
       must fit below the fake ceiling and fail in memory above it: OpenDDE fits at 1024 and 1536 and fails at 2048.
    3. The follow-on: a bracket to bisect and a time limit to climb past, each from fake rows of the search.
    4. Each OpenDDE job after the smoke runs once more with a failed smoke: it must print SKIP and run no driver.
       Each run of a port's time job runs twice more, once with a failed smoke of the port and once with smoke outputs
       that differ: a port arm must print SKIP and run no driver, and the reference must run its driver.
    5. The queue through queue_to_chain.sh with QUEUE_TO_CHAIN_DRY_RUN=1.

    The follow-on runs through switch_next.sh with the job's switch points: neither fake search starts a probe."""
    repo = Path(repo)
    missing = sorted({arm for job in jobs for arm in (job["argv"][2:] if job["kind"] == "time" else [job["arm"]])
                      if not arm_ready(repo, arm)})
    if missing:
        raise RuntimeError(f"the launcher {SEARCH_SCRIPT} of {repo} takes no arm {', '.join(missing)}: the dry run "
                           "needs the arms of the queue")
    counts = dict(job_scripts_dry_run=0, driver_dry_runs=0, skip_checks=0, chain_dry_runs=0)
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    base.update(BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_DRIVER_PYTHON=sys.executable)
    gate = str(repo / SEARCH_SCRIPT)

    def run(command, env, name):
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            raise RuntimeError(f"{name}: the dry run of {Path(command[1]).name} failed with exit {done.returncode}: "
                               f"{(done.stdout + done.stderr)[-800:]}")
        return done.stdout

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def smokes(job, failed=None):
            """The job's smoke variables, with a folder of smoke rows in which every arm of its group fits, except
            the arm failed."""
            if "TIER2_SMOKE_ROOT" not in job["env"]:
                return {}
            group = job["env"]["TIER2_SMOKE_GROUP"]
            rows = tmp / (f"smoke-{failed}-failed" if failed else "smoke")
            for arm in group.split("+"):
                if not (rows / arm).is_dir():
                    (rows / arm).mkdir(parents=True)
                    status = "oom" if arm == failed else "fit"
                    (rows / arm / "ceiling_probes.csv").write_text(f"arm,N,status\n{arm}-fresh,1024,{status}\n")
            return dict(TIER2_SMOKE_ROOT=str(rows), TIER2_SMOKE_GROUP=group)

        def port_smokes(job, case="same"):
            """A port's time job's smoke variables, with a folder of smoke rows and outputs: both fit with the same
            outputs, the recompute smoke failed, or both fit with outputs that differ in one array."""
            pair = job["env"].get("TIER2_PORT_PAIR")
            if not pair:
                return {}
            fixture = tmp / f"port-smoke-{case}"
            if not fixture.is_dir():
                import numpy as np
                for i, arm in enumerate(pair.split("+")):
                    status = "oom" if case == "failed" and i else "fit"
                    (fixture / arm).mkdir(parents=True)
                    (fixture / arm / "ceiling_probes.csv").write_text(f"arm,N,status,job\n{arm}-fresh,1024,{status},{i + 1}\n")
                    output = fixture / arm / f"{arm}-fresh" / f"{arm}-fresh_n1024_s200_j{i + 1}" / "output"
                    output.mkdir(parents=True)
                    np.savez(output / "outputs.npz", positions=np.arange(4.0) + (1e-6 if case == "differ" and i else 0))
            return dict(TIER2_PORT_SMOKE_ROOT=str(fixture), TIER2_PORT_PAIR=pair, TIER2_PORT_PYTHON=sys.executable)

        def fake(arm):
            return str(FAKE_CEILING.get(arm, FAKE_CEILING_OTHER))

        def driver(job, arm, argv, folder, label, n=None):
            folder.mkdir(parents=True, exist_ok=True)
            out = run(["bash", gate, *argv, "--dry-run", "--fake-ceiling", fake(arm)],
                      dict(base, **smokes(job), **port_smokes(job), CEILING_RUN_ROOT=str(folder)), job["name"])
            summaries = list(folder.glob("*/summary_search_j*.json"))
            if f"configuration {label}" not in out or "bracket" not in out or len(summaries) != 1:
                raise RuntimeError(f"{job['name']}: the driver's dry run of {arm} gave no search result")
            summary = json.loads(summaries[0].read_text())
            got = tuple(summary["settings"].get(key) for key in ("samples", "recycles", "steps"))
            if summary["label"] != label or summary["settings"].get("profile") != "tier2" or got != SETTINGS[arm]:
                raise RuntimeError(f"{job['name']}: {arm} ran {summary['label']} with {summary['settings']}, not the "
                                   f"gate's samples, recycles and steps {SETTINGS[arm]}")
            if n is not None:
                probes = [(p["N"], p["steps"], p["outcome"]) for p in summary["probes"]]
                want = [(n, 200, "fit" if n <= int(fake(arm)) else "memory")]
                if probes != want:
                    raise RuntimeError(f"{job['name']}: {arm} gave the probes {probes}, not {want}")
            counts["driver_dry_runs"] += 1

        def left_out(job, command, arm):
            """A failed OpenDDE smoke leaves the arm out: SKIP, no driver and exit 0."""
            if "TIER2_SMOKE_ROOT" not in job["env"]:
                return
            empty = tmp / job["name"] / "left-out"
            empty.mkdir(parents=True, exist_ok=True)
            env = dict(base, **smokes(job, failed=arm), CEILING_RUN_ROOT=str(empty))
            if job["kind"] == "bisect":
                env.update({key: value for key, value in job["env"].items() if key.startswith(("NEXT_", "SWITCH_"))},
                           CEILING_NEXT_DRIVER=gate)
            out = run(command, env, job["name"])
            if "SKIP" not in out or "configuration" in out:
                raise RuntimeError(f"{job['name']}: a failed smoke of {arm} did not leave it out")
            counts["skip_checks"] += 1

        def port_left_out(job, command, arm):
            """A failed or differing port smoke leaves each port arm out, SKIP and no driver, and the reference runs."""
            pair = job["env"].get("TIER2_PORT_PAIR")
            if not pair:
                return
            for case in ("failed", "differ"):
                folder = tmp / job["name"] / f"left-out-{case}" / arm
                folder.mkdir(parents=True, exist_ok=True)
                out = run(command, dict(base, **port_smokes(job, case), CEILING_RUN_ROOT=str(folder)), job["name"])
                if arm in pair.split("+") and ("SKIP" not in out or "configuration" in out):
                    raise RuntimeError(f"{job['name']}: a {case} smoke of the port did not leave {arm} out")
                if arm not in pair.split("+") and ("SKIP" in out or f"configuration {arm}" not in out):
                    raise RuntimeError(f"{job['name']}: a {case} smoke of the port left the reference {arm} out")
                counts["skip_checks"] += 1

        for job in jobs:
            folder, argv, arm = tmp / job["name"], job["argv"], job["arm"]
            if job["kind"] == "smoke":
                driver(job, arm, argv, folder, f"{arm}-fresh", 1024)
            elif job["kind"] == "ceiling":
                driver(job, arm, argv, folder, arm)
                left_out(job, ["bash", gate, *argv, "--dry-run", "--fake-ceiling", fake(arm)], arm)
            elif job["kind"] == "time":
                timing = {key: value for key, value in job["env"].items()
                          if key.startswith("TIMING_") and key != "TIMING_ROOT"}
                out = run(["bash", str(repo / TIME_SCRIPT), *argv],
                          dict(base, **timing, TIMING_ROOT=str(folder), TIMING_DRY_RUN="1"), job["name"])
                runs = [shlex.split(line) for line in out.splitlines() if line.startswith("run ")]
                if [fields[3] for fields in runs] != run_order(job):
                    raise RuntimeError(f"{job['name']}: the timing script runs {[fields[3] for fields in runs]}, "
                                       f"not {run_order(job)}")
                for fields in runs:
                    run_arm, args = fields[3], fields[4:]
                    flags = dict(zip(args, args[1:]))
                    if (fields[2] != gate or flags.get("--lengths") != str(job["n"])
                            or flags.get("--inputs-dir") != job["env"]["TIMING_INPUTS"]
                            or not {"--warmup", "--fresh-caches", "--no-prepare"} <= set(args)):
                        raise RuntimeError(f"{job['name']}: run {run_arm} lacks its launcher, length, inputs, warm "
                                           f"forward, empty caches or --no-prepare: {' '.join(fields[2:])}")
                    driver(job, run_arm, fields[3:], folder / run_arm, f"{run_arm}-warm-fresh", job["n"])
                    left_out(job, ["bash", gate, *fields[3:], "--dry-run", "--fake-ceiling", fake(run_arm)], run_arm)
                    port_left_out(job, ["bash", gate, *fields[3:], "--dry-run", "--fake-ceiling", fake(run_arm)],
                                  run_arm)
            else:
                # The follow-on reads the search's rows: a bracket to bisect, or a time limit to climb past
                label = argv[1]
                env = dict(base, **smokes(job), **{key: value for key, value in job["env"].items()
                                                   if key.startswith(("NEXT_", "SWITCH_"))},
                           CEILING_NEXT_DRIVER=gate)
                for case, rows in (("bracket", [(1536, "fit", ""), (2048, "oom", "framework_oom")]),
                                   ("climb", [(1536, "fit", ""), (2048, "error", "time_limit")])):
                    search = folder / case
                    search.mkdir(parents=True)
                    (search / "ceiling_probes.csv").write_text("arm,N,status,failure class\n" + "".join(
                        f"{label},{n},{status},{cls}\n" for n, status, cls in rows))
                    out = run(["bash", str(repo / SWITCH_SCRIPT), *argv, "--dry-run", "--fake-ceiling", fake(arm)],
                              dict(env, CEILING_RUN_ROOT=str(search)), job["name"])
                    if f"configuration {label}" not in out or "bracket" not in out:
                        raise RuntimeError(f"{job['name']}: the follow-on ran no search in the {case} case")
                    if "== switch: smallest memory failure" not in out or (search / "switch").exists():
                        raise RuntimeError(f"{job['name']}: the switch step did not run, or probed, in the {case} case")
                    counts["driver_dry_runs"] += 1
                left_out(job, ["bash", str(repo / SWITCH_SCRIPT), *argv, "--dry-run", "--fake-ceiling", fake(arm)],
                         arm)
            counts["job_scripts_dry_run"] += 1
    done = subprocess.run(["bash", str(repo / CHAIN_SCRIPT), str(path), "1"],
                          env=dict(os.environ, QUEUE_TO_CHAIN_DRY_RUN="1"), capture_output=True, text=True,
                          timeout=120)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    if done.returncode != 0 or not last.startswith(f"dry run: {len(jobs)} jobs from line 1 of "):
        raise RuntimeError(f"the chain's dry run of {Path(path).name} failed with exit {done.returncode}: "
                           f"{(done.stdout + done.stderr)[-800:]}")
    counts["chain_dry_runs"] += 1
    return counts


def limit_arg(text):
    name, sep, limit = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"--limit takes NAME=HH:MM:SS, not {text}")
    return name, limit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    writer = subparsers.add_parser("write", help="the queue of part 4")
    writer.add_argument("--commit", required=True)
    writer.add_argument("--code-repo", type=Path, required=True, help="the job checkout, checkouts/t2p_<sha8>")
    writer.add_argument("--run-root", type=Path, required=True, help="the run folder, run/t2p_<sha8>")
    writer.add_argument("--boltz2-inputs", type=Path, required=True, help="Tier 2's native_inputs_adf29398")
    writer.add_argument("--of3-inputs", type=Path, required=True, help="Tier 2's openfold3_inputs_32fd8899")
    choice = writer.add_mutually_exclusive_group(required=True)
    choice.add_argument("--opendde-inputs", type=Path, help="the converter's folder opendde_inputs_<sha8>")
    choice.add_argument("--no-opendde", action="store_true", help="lines 1 and 2 only: the arm missed the commit")
    writer.add_argument("--with-port", action="append", default=[], choices=FAMILIES,
                        help="a qualifying port's lines in place of its reference's check line (Boltz2 or OF3p2)")
    writer.add_argument("--limit", action="append", default=[], type=limit_arg, metavar="NAME=HH:MM:SS",
                        help="the limit of an OpenDDE or port line, such as one that the canary sets")
    writer.add_argument("--out", type=Path, required=True)
    writer.add_argument("--no-mkdir", action="store_true",
                        help="write the queue without its log folders, for a preview off the cluster")
    day2 = subparsers.add_parser("day2", help="one block of day 2 (DAY2_BLOCKS)")
    day2.add_argument("--block", required=True, choices=DAY2_BLOCKS)
    day2.add_argument("--commit", required=True)
    day2.add_argument("--code-repo", type=Path, required=True, help="the job checkout, checkouts/t2p_<sha8>")
    day2.add_argument("--run-root", type=Path, required=True, help="the run folder, run/t2p_<sha8>")
    day2.add_argument("--inputs", type=Path, required=True,
                      help="the converted inputs of the block's reference: Tier 2's native_inputs_adf29398 for "
                           "Boltz2, the converter's opendde_inputs_<sha8> for OpenDDE, Tier 2's "
                           "openfold3_inputs_32fd8899 for OF3p2")
    day2.add_argument("--limit", action="append", default=[], type=limit_arg, metavar="NAME=HH:MM:SS")
    day2.add_argument("--out", type=Path, required=True)
    day2.add_argument("--no-mkdir", action="store_true")
    checker = subparsers.add_parser("check", help="a written queue")
    checker.add_argument("queue", type=Path)
    checker.add_argument("--repo", type=Path, default=REPO)
    checker.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "write":
        if len(args.with_port) > 1:
            parser.error(f"--with-port takes one port: two would pass the chain's cap of {CHAIN_MAX} jobs")
        lines, folders = plan(args.commit, args.code_repo, args.run_root, args.boltz2_inputs, args.of3_inputs,
                              args.opendde_inputs, args.with_port[0] if args.with_port else None, dict(args.limit))
        curves.write_files(args.out, lines, folders, args.no_mkdir, split=False)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of part 4 to {args.out}")
    elif args.command == "day2":
        lines, folders = day2_plan(args.block, args.commit, args.code_repo, args.run_root, args.inputs,
                                   dict(args.limit))
        curves.write_files(args.out, lines, folders, args.no_mkdir, split=False)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of day-2 block {args.block} "
              f"to {args.out}")
    else:
        check = check_day2 if day2_block_of(args.queue) else check_queue
        print(json.dumps(check(args.queue, args.repo, args.dry_run), indent=2))
    return 0


# The follow-on of line 6 and its switch probe (the gate's job plan): OpenDDE's confidence head runs BF16 above 2560
# tokens and its sampler above 3840, so one probe at 2688 or 3968 may fit above a failure just below a switch point
SWITCH_SCRIPT = "benchmarks/tier2/switch_next.sh"
SWITCH = dict(SWITCH_POINTS="2560+3840", SWITCH_PROBES="2688+3968")


# ---- the OpenDDE port (benchmark arms OpenDDE-S and OpenDDE-S-recompute, added 2026-10-12) ----------------------------
# --with-port OpenDDE adds the port's two smokes after native OpenDDE's smoke and runs the port's arms in the OpenDDE
# time jobs at 1024 and 1536 tokens, native first. Native OpenDDE has no check line to replace, so the 2048 time line
# leaves instead, as native fails there in memory: the queue holds 9 jobs. A paired line keeps native OpenDDE's smoke
# gate and adds the port's (stop rule 10, benchmarks/tier2/port_ok.sh). benchmarks/tier2/ceiling.sh sends each port
# arm to port_ok.sh and native OpenDDE to smoke_ok.sh. It sits at the end of the module, so the cited lines stay put.
PORTS["OpenDDE"] = ("OpenDDE-S", "OpenDDE-S-recompute")
SETTINGS.update({arm: SETTINGS[OPENDDE] for arm in PORTS["OpenDDE"]})   # 5 samples, 9 recycles (10 passes), 200 steps
OPENDDE_PORT_LENGTHS = (1024, 1536)
# Three arms, each a cold and a warm forward. The gate's formula with the H100 smoke's cold forwards at 1024 tokens,
# 243 s in store mode and 263 s in recompute mode, and native's 240.4 s: (N/1024)^2.6, 1.10 times each forward plus
# 120 s, then 1.25 times that. It gives 42 minutes at 1024 tokens and 106 minutes at 1536; each limit adds a margin
# for the empty Triton caches
OPENDDE_PORT_LIMITS = {1024: "01:00:00", 1536: "02:00:00"}
_before_opendde_jobs_of = jobs_of
_before_opendde_default_limit = default_limit
_before_opendde_plan = plan
_before_opendde_check_rules = check_rules
_before_opendde_settings_of = settings_of
_before_opendde_dry_run_queue = dry_run_queue


def opendde_paired(job):
    return job["family"] == "OpenDDE" and job["kind"] == "time" and len(job["arms"] if "arms" in job
                                                                         else job["argv"][2:]) > 1


def jobs_of(with_port=None, opendde=True):  # noqa: F811
    """The jobs of the plan in queue order, with the OpenDDE port's lines for --with-port OpenDDE, else as before."""
    if with_port != "OpenDDE":
        return _before_opendde_jobs_of(with_port, opendde)
    if not opendde:
        raise ValueError("--with-port OpenDDE needs the OpenDDE inputs: the port folds native OpenDDE's input")
    jobs = []
    for job in _before_opendde_jobs_of(None, True):
        if job["kind"] == "time" and job["family"] == "OpenDDE":
            if job["n"] not in OPENDDE_PORT_LENGTHS:
                continue
            job = dict(job, arms=(OPENDDE, *PORTS["OpenDDE"]))
        jobs.append(job)
        if job["kind"] == "smoke" and job["arm"] == OPENDDE:
            jobs += [dict(kind="smoke", name=smoke_name(arm), family="OpenDDE", arm=arm, arms=(arm,), n=1024)
                     for arm in PORTS["OpenDDE"]]
    if len(jobs) > CHAIN_MAX:
        raise ValueError(f"the plan holds {len(jobs)} jobs, more than the chain's cap of {CHAIN_MAX}")
    return jobs


def default_limit(job):  # noqa: F811
    if opendde_paired(job):
        return OPENDDE_PORT_LIMITS[job["n"]]
    return _before_opendde_default_limit(job)


def with_smoke_gate(line, run_root):
    """A paired OpenDDE line with native OpenDDE's smoke gate before the port's, as plan writes a port's line."""
    words = shlex.split(line)
    i = next(k for k, word in enumerate(words) if word.startswith("--export=ALL,"))
    pairs = words[i].removeprefix("--export=ALL,").split(",")
    gate = [f"TIER2_SMOKE_ROOT={Path(run_root) / 'smoke'}", f"TIER2_SMOKE_GROUP={OPENDDE}"]
    port = [pair for pair in pairs if pair.startswith("TIER2_PORT_")]
    words[i] = "--export=ALL," + ",".join([pair for pair in pairs if not pair.startswith("TIER2_PORT_")] + gate + port)
    return shlex.join(words)


def plan(commit, code_repo, run_root, boltz2_inputs, of3_inputs, opendde_inputs=None, with_port=None,  # noqa: F811
         limits=None):
    """The queue lines of the plan, with native OpenDDE's smoke gate kept on the OpenDDE port's paired lines."""
    lines, folders = _before_opendde_plan(commit, code_repo, run_root, boltz2_inputs, of3_inputs, opendde_inputs,
                                          with_port, limits)
    if with_port != "OpenDDE":
        return lines, folders
    pair = f"TIER2_PORT_PAIR={'+'.join(PORTS['OpenDDE'])}"
    return [with_smoke_gate(line, run_root) if line.startswith("sbatch ") and pair in line else line
            for line in lines], folders


def check_rules(jobs, repo):  # noqa: F811
    """The rules of the plan, and both gates of each paired OpenDDE line."""
    _before_opendde_check_rules(jobs, repo)
    pair = "+".join(PORTS["OpenDDE"])
    for job in jobs:
        if opendde_paired(job) and (job["env"].get("TIER2_PORT_PAIR") != pair
                                    or "TIER2_PORT_SMOKE_ROOT" not in job["env"]):
            raise ValueError(f"{job['name']}: a paired OpenDDE job runs {pair} only after both smokes fit with "
                             "bit-identical outputs, and native OpenDDE after its own smoke")


def settings_of(jobs):  # noqa: F811
    """The writer's settings of a queue: native OpenDDE's smoke is no port's smoke."""
    native = [job for job in jobs if job["kind"] == "smoke" and job["arm"] == OPENDDE]
    settings = _before_opendde_settings_of([job for job in jobs if job not in native])
    if native:
        argv = native[0]["argv"]
        settings["opendde_inputs"] = argv[argv.index("--inputs-dir") + 1]
    return settings


def dry_run_queue(path, jobs, repo):  # noqa: F811
    """The dry run as before, then native OpenDDE's left-out case in each paired OpenDDE job.

    The run before leaves the smoke gate out of a paired OpenDDE job, as its check of a failed smoke drops the port's
    gate and would ask smoke_ok.sh about a port arm outside native OpenDDE's group. Here native OpenDDE runs with a
    failed smoke of its own and the port's smokes fitting: it must print SKIP and run no driver."""
    paired = [job for job in jobs if opendde_paired(job)]
    held = [dict(job, env={key: value for key, value in job["env"].items() if not key.startswith("TIER2_SMOKE_")})
            if job in paired else job for job in jobs]
    counts = _before_opendde_dry_run_queue(path, held, repo)
    repo = Path(repo)
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    base.update(BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_DRIVER_PYTHON=sys.executable)
    with tempfile.TemporaryDirectory() as tmp:
        for job in paired:
            rows = Path(tmp) / job["name"] / "smoke"
            for arm in (OPENDDE, *PORTS["OpenDDE"]):
                (rows / arm).mkdir(parents=True)
                status = "oom" if arm == OPENDDE else "fit"
                (rows / arm / "ceiling_probes.csv").write_text(f"arm,N,status\n{arm}-fresh,1024,{status}\n")
            folder = Path(tmp) / job["name"] / "run"
            folder.mkdir()
            env = dict(base, TIER2_SMOKE_ROOT=str(rows), TIER2_SMOKE_GROUP=OPENDDE, CEILING_RUN_ROOT=str(folder),
                       TIER2_PORT_SMOKE_ROOT=str(rows), TIER2_PORT_PAIR=job["env"]["TIER2_PORT_PAIR"])
            command = ["bash", str(repo / SEARCH_SCRIPT), OPENDDE, "--lengths", str(job["n"]), "--inputs-dir",
                       job["env"]["TIMING_INPUTS"], "--no-prepare", "--warmup", "--fresh-caches", "--max-len",
                       str(MAX_LEN), "--dry-run", "--fake-ceiling", str(FAKE_CEILING[OPENDDE])]
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
            if done.returncode != 0 or "SKIP" not in done.stdout or "configuration" in done.stdout:
                raise RuntimeError(f"{job['name']}: a failed smoke of {OPENDDE} did not leave it out: "
                                   f"{(done.stdout + done.stderr)[-800:]}")
            counts["skip_checks"] += 1
    return counts


# ---- day 2: the ports against their references, in alternating repeats ------------------------------------------------
# The day-2 gate (benchmark v2 part 4, day 2, Method: Queue) runs each port's two smokes and its paired time jobs in three
# repeats. Each block is one queue file, and the lead chains each with queue_to_chain.sh. Block A runs the smokes and
# repeat 1, block C repeats 2 and 3 and the OpenDDE port alone at 2048 tokens. Block B, the searches, waits. Every line
# of a block runs one commit, as each port's lines run at one commit (the gate's decision rule 4).
#
# - A paired time line folds the reference, store mode and recompute mode once each, cold and warm. TIMING_FIRST_REPEAT
#   names its repeat and TIMING_ALTERNATE=1 reverses repeat 2 (run_order), so store stays in the middle. It runs alone
#   on the node (TIMING_ALLOW_SHARED=0) and runs the port's arms only after both smokes fit with bit-identical outputs
#   (TIER2_PORT_PAIR, benchmarks/tier2/port_ok.sh). Block C reads block A's smokes in the same run folder. The reference
#   reads no smoke: native OpenDDE's smoke and its time rows of the night stay valid (the gate's Reuse audit).
# - Lane 1 is the gen-5 H100 at 27:00.0 with --mem=192G, lane 2 the gen-2 H100 at 38:00.0 with --mem=64G. Every time
#   line, every Boltz-2 line and every OpenFold3 line takes lane 1: those two ports copy their logits to host memory
#   (src/models/boltz2/heads.py:330,:345, src/models/openfold3/heads.py:153-158). Lane 2 is for the OpenDDE port's
#   searches only, which no block holds yet, so every day-2 line pins lane 1.
# - The limits and GPU-hours are the gate's table: 1.25 times the high hours, rounded up to 10 minutes.
# - The OpenFold3 port's blocks, A-OF3p2 and C-OF3p2, read Tier 2's OpenFold3 inputs, whose batches the port folds, and
#   divide by BioIR OpenFold3. They take the commit that holds the port, in run and checkout folders of their own.
DAY2_LANES = {1: (BUS, HOST_MEM), 2: ("38:00.0", "64G")}
DAY2_PORTS = {"Boltz2": ("Boltz2-S", "Boltz2-S-recompute"), "OpenDDE": ("OpenDDE-S", "OpenDDE-S-recompute"),
              "OF3p2": PORTS["OF3p2"]}
DAY2_REFERENCES = {"Boltz2": "BioIR-Boltz2", "OpenDDE": OPENDDE, "OF3p2": REFERENCES["OF3p2"]}
DAY2_LENGTHS = {"Boltz2": (1024, 2048), "OpenDDE": (1024, 1536), "OF3p2": (1024, 2048)}
DAY2_PORT_ONLY = {"OpenDDE": 2048}     # the port alone: native OpenDDE fails there in memory (its bracket [1536, 1664))
SETTINGS.update({arm: SETTINGS[OPENDDE] for arm in DAY2_PORTS["OpenDDE"]})   # 5 samples, 9 recycles, 200 steps
# --time and GPU-hours (low, central, high) of each line, by kind, family and length
DAY2_LIMITS = {("smoke", "Boltz2"): "00:20:00", ("smoke", "OpenDDE"): "00:20:00",
               ("time", "Boltz2", 1024): "00:30:00", ("time", "Boltz2", 2048): "01:00:00",
               ("time", "OpenDDE", 1024): "00:50:00", ("time", "OpenDDE", 1536): "01:40:00",
               ("time", "OpenDDE", 2048): "02:10:00", ("smoke", "OF3p2"): "00:20:00",
               ("time", "OF3p2", 1024): "00:30:00", ("time", "OF3p2", 2048): "01:00:00"}
DAY2_HOURS = {"t2p-smoke-Boltz2-S": (0.05, 0.06, 0.08), "t2p-smoke-Boltz2-S-recompute": (0.05, 0.05, 0.07),
              ("time", "Boltz2", 1024): (0.27, 0.29, 0.38), ("time", "Boltz2", 2048): (0.48, 0.52, 0.67),
              "t2p-smoke-OpenDDE-S": (0.09, 0.10, 0.14), "t2p-smoke-OpenDDE-S-recompute": (0.10, 0.11, 0.14),
              ("time", "OpenDDE", 1024): (0.45, 0.49, 0.63), ("time", "OpenDDE", 1536): (1.02, 1.09, 1.25),
              ("time", "OpenDDE", 2048): (1.19, 1.38, 1.66),
              "t2p-smoke-OF3p2-S": (0.06, 0.06, 0.09), "t2p-smoke-OF3p2-S-recompute": (0.06, 0.07, 0.09),
              ("time", "OF3p2", 1024): (0.22, 0.24, 0.31), ("time", "OF3p2", 2048): (0.50, 0.57, 0.75)}
DAY2_BLOCKS = ("A-Boltz2", "A-OpenDDE", "A-OF3p2", "C-Boltz2", "C-OpenDDE", "C-OF3p2")
DAY2_HEADER = re.compile(r"# day-2 block (?P<block>\S+) of part 4")
DAY2_NAME = re.compile(rf"{PREFIX}-(?:smoke-(?P<arm>.+)|time-(?P<family>{'|'.join(DAY2_PORTS)})-n(?P<n>\d+)-r(?P<r>\d+))")
RIVAL_WEIGHTS = Path("/mnt/fuse4_data/tae/weights/programs")   # ceiling_probe.py --rival-weights, its default


def day2_time_name(family, n, r):
    return f"{PREFIX}-time-{family}-n{n}-r{r}"


def day2_jobs(block):
    """The jobs of one day-2 block in queue order. Each is a dict of kind, name, family, arm, arms (the line's order),
    n, repeat and lane."""
    if block not in DAY2_BLOCKS:
        raise ValueError(f"the day-2 blocks are {', '.join(DAY2_BLOCKS)}, not {block}")
    step, family = block.split("-", 1)
    port, reference = DAY2_PORTS[family], DAY2_REFERENCES[family]
    jobs = []
    if step == "A":
        jobs += [dict(kind="smoke", name=smoke_name(arm), family=family, arm=arm, arms=(arm,), n=1024, repeat=None,
                      lane=1) for arm in port]
    for r in (1,) if step == "A" else (2, 3):
        jobs += [dict(kind="time", name=day2_time_name(family, n, r), family=family, arm=None,
                      arms=(reference, *port), n=n, repeat=r, lane=1) for n in DAY2_LENGTHS[family]]
    if step == "C" and family in DAY2_PORT_ONLY:
        n = DAY2_PORT_ONLY[family]
        jobs.append(dict(kind="time", name=day2_time_name(family, n, 1), family=family, arm=None, arms=port, n=n,
                         repeat=1, lane=1))
    if len(jobs) > CHAIN_MAX:
        raise ValueError(f"block {block} holds {len(jobs)} jobs, more than the chain's cap of {CHAIN_MAX}")
    return jobs


def day2_run_order(job):
    """The arms of a day-2 time job in the order its repeat runs them (run_order)."""
    arms = list(job["arms"])
    return arms[::-1] if job["repeat"] % 2 == 0 else arms


def day2_default_limit(job):
    return DAY2_LIMITS[("smoke", job["family"]) if job["kind"] == "smoke" else ("time", job["family"], job["n"])]


def day2_hours(job):
    return DAY2_HOURS[job["name"] if job["kind"] == "smoke" else ("time", job["family"], job["n"])]


def day2_check_settings(block, commit, code_repo, run_root, inputs):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(Path(path).is_absolute() for path in (code_repo, run_root, inputs)):
        raise ValueError("the cluster checkout, the run folder and the input folder must be absolute paths")
    for what, path in (("the job checkout", code_repo), ("the run folder", run_root)):
        if Path(path).name != f"{PREFIX}_{commit[:8]}":
            raise ValueError(f"{what} must be named {PREFIX}_{commit[:8]} after the commit, not {Path(path).name}")
    family = block.split("-", 1)[1]
    if family == "Boltz2" and Path(inputs) != TIER2_INPUTS["Boltz2"]:
        raise ValueError(f"the Boltz2 block reads Tier 2's inputs {TIER2_INPUTS['Boltz2']}, whose batches the port "
                         "folds")
    if family == "OpenDDE" and not OPENDDE_INPUTS.fullmatch(Path(inputs).name):
        raise ValueError("the OpenDDE inputs are the converter's folder opendde_inputs_<sha8>")
    if family == "OF3p2" and Path(inputs) != TIER2_INPUTS["OF3p2"]:
        raise ValueError(f"the OF3p2 block reads Tier 2's inputs {TIER2_INPUTS['OF3p2']}, whose batches the port "
                         "folds")


def day2_plan(block, commit, code_repo, run_root, inputs, limits=None):
    """The queue lines of one day-2 block and the log folder of every job."""
    day2_check_settings(block, commit, code_repo, run_root, inputs)
    code_repo, run_root, inputs = Path(code_repo), Path(run_root), Path(inputs)
    jobs = day2_jobs(block)
    names = {job["name"] for job in jobs}
    limits = dict(limits or {})
    for name, limit in limits.items():
        if name not in names:
            raise ValueError(f"--limit names {name}, which is no job of block {block}")
        check_limit(name, limit)
    smoke_root = run_root / "smoke"
    lines = [f"# day-2 block {block} of part 4, ported models against their references, written by "
             "tools/tier2_reference/ports.py day2. Run ports.py check --dry-run on it, then chain it with "
             "benchmarks/cluster/queue_to_chain.sh.", "@drain"]
    folders = []
    for job in jobs:
        name, family = job["name"], job["family"]
        bus, mem = DAY2_LANES[job["lane"]]
        base = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit)
        if job["kind"] == "smoke":
            folder = smoke_root / job["arm"]
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", CEILING_RUN_ROOT=folder, SF_REQUIRE_PCI_BUS=bus)
            script, argv = SEARCH_SCRIPT, [job["arm"], "--lengths", 1024, "--inputs-dir", inputs, "--no-prepare",
                                           "--fresh-caches", "--require-fit", "--max-len", MAX_LEN]
        else:
            folder = run_root / "timing" / family / f"n{job['n']}" / f"r{job['repeat']}"
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", TIMING_ROOT=folder, SF_REQUIRE_PCI_BUS=bus,
                       TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs, TIMING_FIRST_REPEAT=job["repeat"],
                       TIMING_ALTERNATE=1, TIMING_RUNS="both", TIMING_ALLOW_SHARED=0,
                       TIER2_PORT_SMOKE_ROOT=smoke_root, TIER2_PORT_PAIR="+".join(DAY2_PORTS[family]))
            script, argv = TIME_SCRIPT, [job["n"], 1, *job["arms"]]
            if lines[-1] != "@drain":
                lines.append("@drain")
        lines.append(queues.sbatch(code_repo, name, folder, script, argv, limits.get(name, day2_default_limit(job)),
                                   env, mem))
        if job["kind"] == "smoke":
            lines.append(f"@require {name}")
        folders.append(folder)
    lines.append("@drain")
    return lines, folders


def day2_block_of(path):
    """The block that a day-2 queue names in its first line, or None for a queue of the night."""
    first = (Path(path).read_text().splitlines() or [""])[0]
    match = DAY2_HEADER.match(first)
    return match["block"] if match else None


def day2_read(path):
    """The rows of a day-2 queue as read() gives them, with each time job's repeat."""
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    jobs, skeleton = [], []
    for row in rows:
        words = row.split()
        if row.startswith("@"):
            if not (words == ["@drain"] or (len(words) == 2 and words[0] == "@require")):
                raise ValueError(f"only @drain and @require NAME stand in a day-2 queue: {row}")
            skeleton.append(tuple(words))
            continue
        if words[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        problem = curves.chain_problem(row)
        if problem:
            raise ValueError(f"queue_to_chain.sh would refuse this line: {problem}: {row[:120]}")
        opts, env, script, argv = parse_sbatch(row)
        match = DAY2_NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"{opts.get('-J')!r} is no day-2 job of this part (prefix {PREFIX})")
        arm = match["arm"]
        family = match["family"] or next((f for f, arms in DAY2_PORTS.items() if arm in arms), None)
        if family is None:
            raise ValueError(f"{opts['-J']}: {arm} is no port arm of day 2")
        jobs.append(dict(name=opts["-J"], kind="smoke" if arm else "time", family=family, arm=arm,
                         n=int(match["n"]) if match["n"] else None, repeat=int(match["r"]) if match["r"] else None,
                         opts=opts, env=env, script=script, argv=argv, line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    if len(jobs) > CHAIN_MAX:
        raise ValueError(f"the queue holds {len(jobs)} jobs, more than the chain's cap of {CHAIN_MAX}")
    return jobs, skeleton


def day2_check_rules(jobs, repo):
    """The rules of the day-2 gate, each with its own message."""
    lanes = {bus: lane for lane, (bus, _) in DAY2_LANES.items()}
    for job in jobs:
        opts, env, name, kind = job["opts"], job["env"], job["name"], job["kind"]
        for key, value in queues.OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        lane = lanes.get(env.get("SF_REQUIRE_PCI_BUS"))
        if lane is None:
            raise ValueError(f"{name}: every line pins a lane, {' or '.join(lanes)}")
        if lane != 1 and (kind == "time" or job["family"] in ("Boltz2", "OF3p2")):
            raise ValueError(f"{name}: a time line and every Boltz-2 and OpenFold3 line run on lane 1, the gen-5 card "
                             f"at {BUS}")
        if opts.get("--mem") != DAY2_LANES[lane][1]:
            raise ValueError(f"{name}: --mem must be {DAY2_LANES[lane][1]} on lane {lane}")
        check_limit(name, opts.get("--time", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a failed fit in a time run must not stop its job")
        if kind == "smoke":
            if any(key.startswith(("TIER2_", "TIMING_")) for key in env) or "--require-fit" not in job["argv"]:
                raise ValueError(f"{name}: a smoke must fit, and it reads no smoke itself")
        else:
            if env.get("TIMING_ALLOW_SHARED") != "0":
                raise ValueError(f"{name}: a time line runs alone on the node, TIMING_ALLOW_SHARED=0")
            want = dict(TIMING_FIRST_REPEAT=str(job["repeat"]), TIMING_ALTERNATE="1", TIMING_RUNS="both")
            if any(env.get(key) != value for key, value in want.items()):
                raise ValueError(f"{name}: a time line runs repeat {job['repeat']} of the alternating order, cold "
                                 "and warm")
            pair = "+".join(DAY2_PORTS[job["family"]])
            if (env.get("TIER2_PORT_PAIR") != pair or "TIER2_PORT_SMOKE_ROOT" not in env
                    or any(key.startswith("TIER2_SMOKE_") for key in env)):
                raise ValueError(f"{name}: a time job runs {pair} only after both smokes fit with bit-identical "
                                 "outputs, and its reference without a smoke")
        script = SEARCH_SCRIPT if kind == "smoke" else TIME_SCRIPT
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or job["script"] != f"{checkout}/{script}":
            raise ValueError(f"{name}: the script must be {script} of the job's checkout")
        if not (Path(repo) / script).is_file():
            raise FileNotFoundError(f"{name}: {script} is not in {repo}")
    if len({job["env"]["CEILING_COMMIT"] for job in jobs}) != 1 or len({job["env"]["BOLTZ_CP_REPO"]
                                                                          for job in jobs}) != 1:
        raise ValueError("every job runs one checkout at one commit")


def day2_settings_of(jobs):
    """The writer's settings of a day-2 queue, read from its own lines."""
    first = jobs[0]
    env = first["env"]
    if first["kind"] == "smoke":
        run_root, inputs = Path(env["CEILING_RUN_ROOT"]).parents[1], first["argv"][first["argv"].index("--inputs-dir") + 1]
    else:
        run_root, inputs = Path(env.get("TIMING_ROOT", "")).parents[3], env.get("TIMING_INPUTS")
    return dict(commit=env["CEILING_COMMIT"], code_repo=env["BOLTZ_CP_REPO"], run_root=run_root, inputs=inputs)


def port_driver_dry_runs(jobs, repo, rival_weights=RIVAL_WEIGHTS):
    """Each port driver's own --dry-run at every length that a line folds, with the arm's entry arguments, input,
    weights folder, settings and interpreter as ceiling_probe.py starts it (ceiling_probe.py:886-892). Each checks the
    converted input, the batch that native made of it and the weights, and folds nothing. So a missing batch or a broken
    arm environment fails the check. The result names each interpreter that ran."""
    from fuse.ceiling_probe import ARMS as DRIVER_ARMS

    folds, pythons = {}, set()
    for job in jobs:
        if job["kind"] == "smoke":
            inputs = job["argv"][job["argv"].index("--inputs-dir") + 1]
            folds[(job["arm"], 1024)] = inputs
        else:
            for arm in job["argv"][2:]:
                if arm in DAY2_PORTS[job["family"]]:
                    folds[(arm, job["n"])] = job["env"]["TIMING_INPUTS"]
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PYTORCH_", "SLURM_"))}
    env["PYTHONPATH"] = os.pathsep.join(x for x in (str(repo), env.get("PYTHONPATH")) if x)
    with tempfile.TemporaryDirectory() as tmp:
        for (arm, n), inputs in sorted(folds.items()):
            spec = DRIVER_ARMS[arm]
            samples, recycles, steps = SETTINGS[arm]
            out = Path(tmp) / f"{arm}_n{n}"
            python = spec.get("python") or sys.executable
            pythons.add(python)
            command = [python, str(Path(repo) / spec["entry"]), *spec.get("entry_args", ()),
                       "--input-file", str(Path(inputs) / spec["input_program"] / f"n{n}" /
                                           spec.get("input_file", "input.yaml")),
                       "--output-dir", str(out / "output"),
                       "--weights-dir", str(Path(rival_weights) / spec["weights_folder"]), "--seed", "1",
                       "--samples", str(samples), "--recycles", str(recycles), "--steps", str(steps),
                       "--status-json", str(out / "status.json"), "--warmup", "--dry-run"]
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
            if done.returncode != 0:
                raise RuntimeError(f"{arm} at {n} tokens: the port driver's dry run failed with exit "
                                   f"{done.returncode}: {(done.stdout + done.stderr)[-800:]}")
    return dict(port_driver_dry_runs=len(folds), port_driver_pythons=sorted(pythons))


def check_day2(path, repo=REPO, dry_run=False):
    """Check a day-2 queue against the gate's rules, then against what day2_plan writes for its settings. The dry run
    runs every job's scripts as the night's check does, in each repeat's order, then each port driver's own dry run."""
    repo, path = Path(repo), Path(path)
    block = day2_block_of(path)
    jobs, skeleton = day2_read(path)
    if not jobs:
        raise ValueError(f"the queue holds no job of this part (prefix {PREFIX})")
    day2_check_rules(jobs, repo)
    settings = day2_settings_of(jobs)
    planned = day2_jobs(block)
    by_name = {job["name"]: job for job in jobs}
    limits = {job["name"]: by_name[job["name"]]["opts"]["--time"] for job in planned if job["name"] in by_name}
    expected, _ = day2_plan(block, **settings, limits=limits)
    curves.compare(skeleton, jobs, expected, "ports.py day2")
    off = {job["name"]: dict(limit=by_name[job["name"]]["opts"]["--time"], plan=day2_default_limit(job))
           for job in planned if by_name[job["name"]]["opts"]["--time"] != day2_default_limit(job)}
    result = dict(block=block, jobs=len(jobs), commit=settings["commit"],
                  lanes=sorted({job["env"]["SF_REQUIRE_PCI_BUS"] for job in jobs}),
                  smoke_gates=sum(1 for row in skeleton if row[0] == "@require"),
                  time_limit_gpu_hours=round(sum(seconds(job["opts"]["--time"]) for job in jobs) / 3600, 2),
                  expected_gpu_hours=[round(sum(day2_hours(job)[k] for job in planned), 2) for k in range(3)],
                  limits_off_plan=off, dry_run=dry_run)
    if dry_run:
        result.update(dry_run_queue(path, jobs, repo))
        result.update(port_driver_dry_runs(jobs, repo))
    return result


# ---- the whole-run offload of the ports (gate 11, owner decisions 419 to 422, added 2026-10-19) -----------------------
# PORT_ARMS names every configuration of every port by the label that the length driver gives its runs
# (benchmarks/fuse/ceiling_probe.py, Runner): its family, its mode and the phases of its whole-run offload, () without
# the offload. A label of a run from before the offload list is the arm's ID, or the ID with -phases<names joined by .>
# when the run named phases of the whole-run offload's flags. Each port has five configurations: store mode and recompute
# mode, each without the offload and with the offload in every phase, and store mode with the offload after the trunk
# (AFTER_TRUNK), which the figures name "Ours (store + offload)" (decision 240, owner decision 421). The phases come from
# the driver's arms, so OpenDDE's start with its structural phase. The configurations of the offload list (2026-10-30)
# name the same runs by the IDs of their lists, beside the labels of the records from before. The collector reads
# PORT_ARMS. plot_ports.py and bench.py keep copies. PORTS and DAY2_PORTS retain the configurations of earlier queues.
PORT_FAMILIES = ("Boltz2", "OF3p2", "OpenDDE")
AFTER_TRUNK = {"Boltz2": ("diffusion", "confidence"), "OF3p2": ("diffusion", "confidence"),
               "OpenDDE": ("structural", "diffusion", "confidence")}
PHASES_LABEL = re.compile(r"-phases([a-z]+(?:\.[a-z]+)*)(?=-|\+|$)")   # the driver's label of some phases


def _port_arms():
    from fuse.ceiling_probe import ARMS as DRIVER_ARMS
    from fuse.ceiling_probe import arm_phases

    arms = {}
    for family in PORT_FAMILIES:
        store, recompute = f"{family}-S", f"{family}-S-recompute"
        every = arm_phases(DRIVER_ARMS[f"{store}-offload-whole"])
        arms.update({store: (family, "store", ()), recompute: (family, "recompute", ()),
                     f"{store}-offload-whole": (family, "store", every),
                     f"{store}-offload-whole-phases{'.'.join(AFTER_TRUNK[family])}": (family, "store",
                                                                                      AFTER_TRUNK[family]),
                     f"{recompute}-offload-whole": (family, "recompute", every),
                     # the configurations of the offload list (2026-10-30), each with the phases of its flags before
                     f"{store}-offload-pair-diffusion-confidence": (family, "store", AFTER_TRUNK[family]),
                     f"{recompute}-offload-pair-trunk-diffusion-confidence": (family, "recompute", every)})
    return arms


PORT_ARMS = _port_arms()
SETTINGS.update({arm: SETTINGS[arm.split("-offload-")[0]] for arm in PORT_ARMS if "-offload-" in arm})


def configuration(arm, label=""):
    """The configuration of a run: its arm, with -phases<names> when its driver label names some phases."""
    m = PHASES_LABEL.search(label or "")
    return f"{arm}-phases{m.group(1)}" if m else arm


def arm_of(configuration):
    """The driver's arm ID of a configuration of PORT_ARMS."""
    return PHASES_LABEL.sub("", configuration)


def identity_pairs():
    """(family, store mode's configuration, another configuration) for each other configuration of each port, in the
    order of PORT_ARMS: each mode's outputs must match store mode's bit for bit in one job on one card."""
    return [(family, f"{family}-S", conf) for conf, (family, _, _) in PORT_ARMS.items() if conf != f"{family}-S"]


# ---- gate 11: the ports in four modes, blocks A and C (owner decisions 682, 683 and 685 b, added 2026-10-20) ---------
# Paired jobs time each port in its
# four modes: store mode, recompute mode, store mode with the whole-run offload after the trunk (AFTER_TRUNK) and
# recompute mode with the offload in every phase. Block A runs each port's four smokes at 1024 tokens and repeat 1 of
# its paired jobs, block C repeats 2 and 3, the order reversed in repeat 2. A paired job folds the port's reference and
# the four modes, each as one process, cold and warm. Boltz-2 and OpenFold3 run at 1024, 2048 and 2560 tokens (decision
# 683), OpenDDE at 1024 and 1536 with native OpenDDE, and at 2048 once without it: line C1, first in block C, so the
# lead reads its bits before any later OpenDDE line (the gate's stop rule 16).
#
# - Each queue file holds one block of one port, at most the chain's cap of jobs, in the order of GATE11_BLOCKS. Its
#   first line names the block and the card of its lines (gate11_block_of), and check re-writes the file from them.
# - A paired line runs the port's four modes only when all four smokes fit with outputs that match store mode's bit for
#   bit. TIER2_PORT_GROUP names the four configurations joined by "+", store mode first, and TIER2_PORT_SMOKE_ROOT the
#   folder of the smokes, each in <run root>/smoke/<configuration> (benchmarks/tier2/port_ok.sh). TIER2_PORT_PAIR
#   stays for the queues of day 2. The reference reads no smoke.
# - A run token is ID[@INPUT][=N] (benchmarks/fuse/tier1_timing.sh:12): store + offload runs as the ID of its offload
#   list, as its smoke does. A token of the whole-run offload's flags, ID:PHASES, ran the queues of before.
# - The head of every line comes from the row of its card in the table of node cards, benchmarks/cluster/README.md
#   (gate11_head). The writer holds no node, bus or Slurm GPU label of its own: --node and --card name the row. A line
#   of lane 1 or 2 pins the row's bus with the guard's tries of the row, and a line of lane 3 names the row to the
#   card guard with SF_NODE and SF_CARD instead (the build's decision D2). Blocks A and C time their runs, so their
#   card must hold the role "time" in the table, the card of record.
# - --time and GPU-hours: the gate's cost model, per line. A paired line takes 1.25 times its high hours plus 240 s,
#   rounded up to 10 minutes. Each smoke takes 0:20:00, and its hours split its port's row of A1 by the model's terms
#   (the cold forward of its mode, the copies and page-locking of recompute + offload, half a job's start).
GATE11_MARK = "# ---- gate 11: the ports in four modes"
GATE11_REFERENCES = {"Boltz2": "BioIR-Boltz2", "OF3p2": "BioIR-OF3p2", "OpenDDE": OPENDDE}
GATE11_LENGTHS = {"Boltz2": (1024, 2048, 2560), "OF3p2": (1024, 2048, 2560), "OpenDDE": (1024, 1536)}
GATE11_PORT_ONLY = {"OpenDDE": 2048}    # line C1: native OpenDDE fails there in memory, its bracket [1536, 1664)
GATE11_BLOCKS = ("A-Boltz2", "A-OF3p2", "A-OpenDDE", "C1-OpenDDE", "C-Boltz2", "C-OF3p2", "C-OpenDDE")
GATE11_HEADER = re.compile(r"# gate-11 block (?P<block>\S+) of part 4 on SF_NODE=(?P<node>\S+) SF_CARD=(?P<card>\S+),")
GATE11_LANE_MODES = {1: "pin", 2: "pin", 3: "card"}   # how a line of each lane names its card to the guard
GATE11_TIME_ROLE = "time"               # the role of the card of record in the table of node cards
GATE11_MEM = HOST_MEM                   # --mem of every line of blocks A and C
GATE11_SMOKE_LIMIT = "00:20:00"
# --time and GPU-hours (low, central, high) of each paired line, by port and length. OpenDDE at 2048 is line C1
GATE11_LIMITS = {("Boltz2", 1024): "00:40:00", ("Boltz2", 2048): "01:20:00", ("Boltz2", 2560): "02:00:00",
                 ("OF3p2", 1024): "00:50:00", ("OF3p2", 2048): "02:20:00", ("OF3p2", 2560): "04:00:00",
                 ("OpenDDE", 1024): "01:20:00", ("OpenDDE", 1536): "02:40:00", ("OpenDDE", 2048): "04:00:00"}
GATE11_HOURS = {("Boltz2", 1024): (0.283, 0.413, 0.465), ("Boltz2", 2048): (0.762, 0.823, 0.982),
                ("Boltz2", 2560): (1.138, 1.259, 1.469),
                ("OF3p2", 1024): (0.420, 0.464, 0.534), ("OF3p2", 2048): (1.415, 1.516, 1.707),
                ("OF3p2", 2560): (2.340, 2.599, 3.041),
                ("OpenDDE", 1024): (0.814, 0.884, 1.002), ("OpenDDE", 1536): (1.706, 1.816, 2.025),
                ("OpenDDE", 2048): (2.510, 2.684, 3.047)}
# GPU-hours of each smoke, by port and mode: store, recompute, store + offload, recompute + offload
GATE11_SMOKE_HOURS = {"Boltz2": ((0.0489, 0.0572, 0.0656), (0.0403, 0.0486, 0.0569), (0.0489, 0.0580, 0.0696),
                                 (0.0408, 0.0497, 0.0591)),
                      "OF3p2": ((0.0689, 0.0772, 0.0856), (0.0631, 0.0714, 0.0797), (0.0689, 0.0784, 0.0916),
                                (0.0639, 0.0731, 0.0832)),
                      "OpenDDE": ((0.1094, 0.1178, 0.1261), (0.1061, 0.1144, 0.1228), (0.1094, 0.1198, 0.1362),
                                  (0.1093, 0.1207, 0.1353))}
TOKEN = re.compile(r"(?P<id>[A-Za-z0-9-]+)(?::(?P<phases>[a-z]+(?:\.[a-z]+)*))?(?:@(?P<input>[A-Za-z0-9][A-Za-z0-9_.-]*))?"
                   r"(?:=(?P<n>[1-9][0-9]*))?")   # tier1_timing.sh:137-140, its check of a token

from cluster import node_cards  # noqa: E402


def gate11_modes(family):
    """The four modes of a port as configurations of PORT_ARMS, in the order of TIER2_PORT_GROUP."""
    return (f"{family}-S", f"{family}-S-recompute", f"{family}-S-offload-pair-diffusion-confidence",
            f"{family}-S-recompute-offload-pair-trunk-diffusion-confidence")


def split_token(token):
    """(ID, PHASES, INPUT, N) of a run token ID[:PHASES][@INPUT][=N] of a time line (tier1_timing.sh:170-178): PHASES
    joined by "." or "" for the configuration's own, INPUT "synthetic" by default, and N None for the job's length."""
    match = TOKEN.fullmatch(token)
    if match is None:
        raise ValueError(f"{token} is not ID[:PHASES][@INPUT][=N]")
    return match["id"], match["phases"] or "", match["input"] or "synthetic", int(match["n"]) if match["n"] else None


def token_configuration(token):
    """The configuration of a run token, as the driver labelled it: its ID, with -phases<PHASES> when PHASES differ
    from the ID's own phases. Only a token of the queues from before the offload list holds PHASES."""
    from fuse.ceiling_probe import ARMS as DRIVER_ARMS
    from fuse.ceiling_probe import arm_phases

    arm, phases, _, _ = split_token(token)
    spec = DRIVER_ARMS.get(arm, {})
    if not phases or (spec.get("offload_whole") and tuple(phases.split(".")) == arm_phases(spec)):
        return arm
    return f"{arm}-phases{phases}"


def gate11_token(configuration):
    """The run token of a configuration: its arm, with :PHASES for some of its phases."""
    match = PHASES_LABEL.search(configuration)
    return f"{arm_of(configuration)}:{match.group(1)}" if match else configuration


def gate11_head(lane, node, card, mem, table=node_cards.TABLE):
    """The sbatch options and the --export variables of a line on LANE for the card of NODE and CARD in TABLE: the
    partition, the node and the Slurm GPU request of its row, and the row's bus with the guard's tries (lanes 1 and 2)
    or the row's names, which the card guard reads itself (lane 3). Raises ValueError where node_cards.py refuses the
    row or the --mem."""
    if lane not in GATE11_LANE_MODES:
        raise ValueError(f"the lanes are {', '.join(map(str, GATE11_LANE_MODES))}, not {lane}")
    row = node_cards.read_row(node, card, table)
    node_cards.head(node, card, mem, table)    # its checks of --mem against the row's max_mem
    if GATE11_LANE_MODES[lane] == "card":
        env = dict(SF_NODE=row["node"], SF_CARD=row["card"])
    else:
        env = dict(SF_REQUIRE_PCI_BUS=row["bus"], SF_REQUIRE_PCI_BUS_TRIES=row["guard_tries"])
    return {"-p": node_cards.PARTITION, "--nodelist": row["node"], "--gres": row["gres"]}, env


def gate11_sbatch(code_repo, name, log_dir, script, argv, limit, env, opts, mem):
    """One sbatch line with the head OPTS of its card. Slurm splits --export at commas, so no value may hold one."""
    if any("," in str(value) for value in env.values()):
        raise ValueError(f"{name}: an --export value holds a comma")
    command = ["sbatch", "-p", opts["-p"], f"--nodelist={opts['--nodelist']}", f"--gres={opts['--gres']}",
               f"--cpus-per-task={queues.OPTIONS['--cpus-per-task']}", f"--mem={mem}", f"--time={limit}",
               f"--open-mode={queues.OPTIONS['--open-mode']}", "-J", name, "-o", str(Path(log_dir) / "slurm-%j.out"),
               "--export=ALL," + ",".join(f"{key}={value}" for key, value in env.items()),
               str(Path(code_repo) / script), *map(str, argv)]
    return shlex.join(command)


def gate11_jobs(block):
    """The jobs of one gate-11 block in queue order. Each is a dict of kind, name, family, arm (a smoke's
    configuration), arms (a time line's tokens in the line's order), n and repeat."""
    if block not in GATE11_BLOCKS:
        raise ValueError(f"the gate-11 blocks are {', '.join(GATE11_BLOCKS)}, not {block}")
    step, family = block.split("-", 1)
    modes = gate11_modes(family)
    tokens = tuple(gate11_token(conf) for conf in modes)
    jobs = []
    if step == "A":
        jobs += [dict(kind="smoke", name=smoke_name(conf), family=family, arm=conf, arms=(conf,), n=1024, repeat=None)
                 for conf in modes]
    if step == "C1":
        n = GATE11_PORT_ONLY[family]
        jobs.append(dict(kind="time", name=day2_time_name(family, n, 1), family=family, arm=None, arms=tokens, n=n,
                         repeat=1))
    else:
        for r in (1,) if step == "A" else (2, 3):
            jobs += [dict(kind="time", name=day2_time_name(family, n, r), family=family, arm=None,
                          arms=(GATE11_REFERENCES[family], *tokens), n=n, repeat=r) for n in GATE11_LENGTHS[family]]
    if len(jobs) > CHAIN_MAX:
        raise ValueError(f"block {block} holds {len(jobs)} jobs, more than the chain's cap of {CHAIN_MAX}")
    return jobs


def gate11_run_order(job):
    """The run tokens of a gate-11 time job in the order its repeat runs them (run_order)."""
    return day2_run_order(job)


def gate11_default_limit(job):
    return GATE11_SMOKE_LIMIT if job["kind"] == "smoke" else GATE11_LIMITS[job["family"], job["n"]]


def gate11_hours(job):
    if job["kind"] == "smoke":
        return GATE11_SMOKE_HOURS[job["family"]][gate11_modes(job["family"]).index(job["arm"])]
    return GATE11_HOURS[job["family"], job["n"]]


def gate11_card(block, node, card, table=node_cards.TABLE):
    """The row of the card of a block's lines, which must hold the role of the card of record."""
    row = node_cards.read_row(node, card, table)
    if GATE11_TIME_ROLE not in row["roles"].split(","):
        raise ValueError(f"block {block} times its runs, so its card holds the role {GATE11_TIME_ROLE} in {table}: "
                         f"the row of SF_NODE={node} SF_CARD={card} holds the roles {row['roles']}")
    return row


def gate11_plan(block, commit, code_repo, run_root, inputs, node, card, limits=None, table=node_cards.TABLE):
    """The queue lines of one gate-11 block on the card of NODE and CARD in TABLE, and the log folder of every job."""
    family = block.split("-", 1)[-1]
    day2_check_settings(f"A-{family}", commit, code_repo, run_root, inputs)    # the same folders and inputs as day 2
    gate11_card(block, node, card, table)
    opts, lane = gate11_head(1, node, card, GATE11_MEM, table)
    code_repo, run_root, inputs = Path(code_repo), Path(run_root), Path(inputs)
    jobs = gate11_jobs(block)
    names = {job["name"] for job in jobs}
    limits = dict(limits or {})
    for name, limit in limits.items():
        if name not in names:
            raise ValueError(f"--limit names {name}, which is no job of block {block}")
        check_limit(name, limit)
    smoke_root = run_root / "smoke"
    lines = [f"# gate-11 block {block} of part 4 on SF_NODE={node} SF_CARD={card}, the ports in four modes, written by "
             "tools/tier2_reference/ports.py gate11. Run ports.py check --dry-run on it, then chain it with "
             "benchmarks/cluster/queue_to_chain.sh.", "@drain"]
    folders = []
    for job in jobs:
        name = job["name"]
        base = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit)
        if job["kind"] == "smoke":
            folder = smoke_root / job["arm"]
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", CEILING_RUN_ROOT=folder, **lane)
            arm = split_token(gate11_token(job["arm"]))[0]
            script, argv = SEARCH_SCRIPT, [arm, "--lengths", 1024, "--inputs-dir", inputs, "--no-prepare",
                                           "--fresh-caches", "--require-fit", "--max-len", MAX_LEN]
        else:
            folder = run_root / "timing" / family / f"n{job['n']}" / f"r{job['repeat']}"
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", TIMING_ROOT=folder, **lane, TIMING_CLUSTER="fuse",
                       TIMING_INPUTS=inputs, TIMING_FIRST_REPEAT=job["repeat"], TIMING_ALTERNATE=1, TIMING_RUNS="both",
                       TIMING_ALLOW_SHARED=0, TIER2_PORT_SMOKE_ROOT=smoke_root,
                       TIER2_PORT_GROUP="+".join(gate11_modes(family)))
            script, argv = TIME_SCRIPT, [job["n"], 1, *job["arms"]]
            if lines[-1] != "@drain":
                lines.append("@drain")
        lines.append(gate11_sbatch(code_repo, name, folder, script, argv, limits.get(name, gate11_default_limit(job)),
                                   env, opts, GATE11_MEM))
        if job["kind"] == "smoke":
            lines.append(f"@require {name}")
        folders.append(folder)
    lines.append("@drain")
    return lines, folders


def gate11_block_of(path):
    """(block, node, card) that a gate-11 queue names in its first line, or None for any other queue."""
    first = (Path(path).read_text().splitlines() or [""])[0]
    match = GATE11_HEADER.match(first)
    return (match["block"], match["node"], match["card"]) if match else None


def gate11_read(path):
    """The rows of a gate-11 queue as day2_read gives them: a smoke's arm is its configuration."""
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    jobs, skeleton = [], []
    for row in rows:
        words = row.split()
        if row.startswith("@"):
            if not (words == ["@drain"] or (len(words) == 2 and words[0] == "@require")):
                raise ValueError(f"only @drain and @require NAME stand in a gate-11 queue: {row}")
            skeleton.append(tuple(words))
            continue
        if words[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        problem = curves.chain_problem(row)
        if problem:
            raise ValueError(f"queue_to_chain.sh would refuse this line: {problem}: {row[:120]}")
        opts, env, script, argv = parse_sbatch(row)
        match = DAY2_NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"{opts.get('-J')!r} is no gate-11 job of this part (prefix {PREFIX})")
        arm = match["arm"]
        family = match["family"] or (PORT_ARMS[arm][0] if arm in PORT_ARMS else None)
        if family is None:
            raise ValueError(f"{opts['-J']}: {arm} is no configuration of a port")
        jobs.append(dict(name=opts["-J"], kind="smoke" if arm else "time", family=family, arm=arm,
                         n=int(match["n"]) if match["n"] else None, repeat=int(match["r"]) if match["r"] else None,
                         opts=opts, env=env, script=script, argv=argv, line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    if len(jobs) > CHAIN_MAX:
        raise ValueError(f"the queue holds {len(jobs)} jobs, more than the chain's cap of {CHAIN_MAX}")
    return jobs, skeleton


def gate11_check_rules(jobs, repo, block, row):
    """The rules of gate 11's blocks A and C, each with its own message. ROW is the card's row in the table."""
    opts_want = {"-p": node_cards.PARTITION, "--nodelist": row["node"], "--gres": row["gres"],
                 "--cpus-per-task": queues.OPTIONS["--cpus-per-task"], "--open-mode": queues.OPTIONS["--open-mode"]}
    names = f"SF_NODE={row['node']} SF_CARD={row['card']}"
    for job in jobs:
        opts, env, name, kind = job["opts"], job["env"], job["name"], job["kind"]
        for key, value in opts_want.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}, from the row of {names} in the table of node cards")
        if opts.get("--mem") != GATE11_MEM:
            raise ValueError(f"{name}: --mem must be {GATE11_MEM}")
        if (env.get("SF_REQUIRE_PCI_BUS"), env.get("SF_REQUIRE_PCI_BUS_TRIES")) != (row["bus"], row["guard_tries"]) \
                or "SF_NODE" in env or "SF_CARD" in env:
            raise ValueError(f"{name}: a line of block {block} pins {row['bus']} with SF_REQUIRE_PCI_BUS_TRIES="
                             f"{row['guard_tries']}, from the row of {names}, and names no row to the card guard")
        check_limit(name, opts.get("--time", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        if "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a failed fit in a time run must not stop its job")
        if kind == "smoke":
            if any(key.startswith(("TIER2_", "TIMING_")) for key in env) or "--require-fit" not in job["argv"]:
                raise ValueError(f"{name}: a smoke must fit, and it reads no smoke itself")
        else:
            if env.get("TIMING_ALLOW_SHARED") != "0":
                raise ValueError(f"{name}: a time line runs alone on the node, TIMING_ALLOW_SHARED=0")
            want = dict(TIMING_FIRST_REPEAT=str(job["repeat"]), TIMING_ALTERNATE="1", TIMING_RUNS="both")
            if any(env.get(key) != value for key, value in want.items()):
                raise ValueError(f"{name}: a time line runs repeat {job['repeat']} of the alternating order, cold "
                                 "and warm")
            group = "+".join(gate11_modes(job["family"]))
            if (env.get("TIER2_PORT_GROUP") != group or "TIER2_PORT_SMOKE_ROOT" not in env
                    or any(key.startswith("TIER2_SMOKE_") or key == "TIER2_PORT_PAIR" for key in env)):
                raise ValueError(f"{name}: a time job runs {group} only after the four smokes fit with bit-identical "
                                 "outputs, and its reference without a smoke")
        script = SEARCH_SCRIPT if kind == "smoke" else TIME_SCRIPT
        checkout = env.get("BOLTZ_CP_REPO", "")
        if not checkout.startswith("/") or job["script"] != f"{checkout}/{script}":
            raise ValueError(f"{name}: the script must be {script} of the job's checkout")
        if not (Path(repo) / script).is_file():
            raise FileNotFoundError(f"{name}: {script} is not in {repo}")
    if len({job["env"]["CEILING_COMMIT"] for job in jobs}) != 1 or len({job["env"]["BOLTZ_CP_REPO"]
                                                                          for job in jobs}) != 1:
        raise ValueError("every job runs one checkout at one commit")


def gate11_driver_dry_runs(jobs, repo, rival_weights=RIVAL_WEIGHTS):
    """port_driver_dry_runs for every configuration of every line at every length that it folds, with the offload
    list in the arm's entry arguments, as ceiling_probe.py passes it to the port's driver."""
    from fuse.ceiling_probe import ARMS as DRIVER_ARMS

    folds, pythons = {}, set()
    for job in jobs:
        if job["kind"] == "smoke":
            folds[(job["arm"], 1024)] = job["argv"][job["argv"].index("--inputs-dir") + 1]
            continue
        for token in job["argv"][2:]:
            conf = token_configuration(token)
            if conf in PORT_ARMS:
                folds[(conf, job["n"])] = job["env"]["TIMING_INPUTS"]
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PYTORCH_", "SLURM_"))}
    env["PYTHONPATH"] = os.pathsep.join(x for x in (str(repo), env.get("PYTHONPATH")) if x)
    with tempfile.TemporaryDirectory() as tmp:
        for (conf, n), inputs in sorted(folds.items()):
            arm = arm_of(conf)
            spec = DRIVER_ARMS[arm]
            samples, recycles, steps = SETTINGS[arm]
            out = Path(tmp) / f"{conf}_n{n}"
            python = spec.get("python") or sys.executable
            pythons.add(python)
            command = [python, str(Path(repo) / spec["entry"]), *spec.get("entry_args", ()),
                       "--input-file", str(Path(inputs) / spec["input_program"] / f"n{n}" /
                                           spec.get("input_file", "input.yaml")),
                       "--output-dir", str(out / "output"),
                       "--weights-dir", str(Path(rival_weights) / spec["weights_folder"]),
                       "--seed", "1",
                       "--samples", str(samples), "--recycles", str(recycles), "--steps", str(steps),
                       "--status-json", str(out / "status.json"), "--warmup", "--dry-run"]
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
            if done.returncode != 0:
                raise RuntimeError(f"{conf} at {n} tokens: the port driver's dry run failed with exit "
                                   f"{done.returncode}: {(done.stdout + done.stderr)[-800:]}")
    return dict(port_driver_dry_runs=len(folds), port_driver_pythons=sorted(pythons))


GATE11_SMOKE_CASES = ("recompute", "offload", "failed")   # recompute differs, store + offload differs, recompute failed


def gate11_dry_run(path, jobs, repo):
    """Run every job's scripts without a GPU, then the queue through the chain's dry run, as dry_run_queue does.

    1. Each smoke: the launcher's dry run of its configuration, which must fit at 1024 tokens with the gate's samples,
       recycles and steps.
    2. Each time job: the timing script prints its runs, which must be the IDs of its tokens in its repeat's order, each
       through the launcher with its phases, warm forward, empty caches, no preparation and the job's length and
       inputs. Each run's driver dry run reads smokes of the four modes that fit with the same outputs.
    3. Each run of a time job runs three times more, with the smokes of GATE11_SMOKE_CASES: recompute mode's outputs
       differ from store mode's, so the four modes print SKIP; store + offload's differ, so only the two offload modes
       do; or recompute mode's smoke failed, so the four modes do. The reference runs its driver in each case.
    4. The queue through queue_to_chain.sh with QUEUE_TO_CHAIN_DRY_RUN=1."""
    repo = Path(repo)
    ids = {job["arm"] if job["kind"] == "smoke" else split_token(token)[0]
           for job in jobs for token in (job["argv"][2:] if job["kind"] == "time" else [None])}
    missing = sorted(arm for arm in {arm_of(x) for x in ids} if not arm_ready(repo, arm))
    if missing:
        raise RuntimeError(f"the launcher {SEARCH_SCRIPT} of {repo} takes no arm {', '.join(missing)}: the dry run "
                           "needs the arms of the queue")
    counts = dict(job_scripts_dry_run=0, driver_dry_runs=0, skip_checks=0, chain_dry_runs=0)
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    base.update(BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_DRIVER_PYTHON=sys.executable)
    gate = str(repo / SEARCH_SCRIPT)

    def run(command, env, name):
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            raise RuntimeError(f"{name}: the dry run of {Path(command[1]).name} failed with exit {done.returncode}: "
                               f"{(done.stdout + done.stderr)[-800:]}")
        return done.stdout

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def group_smokes(job, case="same"):
            """A time job's smoke variables, with a folder of each mode's smoke row and outputs for CASE."""
            if job["kind"] != "time":
                return {}
            import numpy as np
            group = job["env"]["TIER2_PORT_GROUP"]
            fixture = tmp / f"group-{case}-{job['family']}"
            if not fixture.is_dir():
                for i, conf in enumerate(group.split("+")):
                    status = "oom" if case == "failed" and i == 1 else "fit"
                    differs = (case, i) in (("recompute", 1), ("offload", 2))
                    (fixture / conf).mkdir(parents=True)
                    (fixture / conf / "ceiling_probes.csv").write_text(
                        f"arm,N,status,job\n{conf}-fresh,1024,{status},{i + 1}\n")
                    output = fixture / conf / f"{conf}-fresh" / f"{conf}-fresh_n1024_s200_j{i + 1}" / "output"
                    output.mkdir(parents=True)
                    np.savez(output / "outputs.npz", positions=np.arange(4.0) + (1e-6 if differs else 0))
            return dict(TIER2_PORT_SMOKE_ROOT=str(fixture), TIER2_PORT_GROUP=group, TIER2_PORT_PYTHON=sys.executable)

        def fake(arm):
            return str(FAKE_CEILING.get(arm, FAKE_CEILING_OTHER))

        def driver(job, arm, argv, folder, label, n):
            folder.mkdir(parents=True, exist_ok=True)
            out = run(["bash", gate, *argv, "--dry-run", "--fake-ceiling", fake(arm)],
                      dict(base, **group_smokes(job), CEILING_RUN_ROOT=str(folder)), job["name"])
            summaries = list(folder.glob("*/summary_search_j*.json"))
            if f"configuration {label}" not in out or "bracket" not in out or len(summaries) != 1:
                raise RuntimeError(f"{job['name']}: the driver's dry run of {label} gave no search result")
            summary = json.loads(summaries[0].read_text())
            got = tuple(summary["settings"].get(key) for key in ("samples", "recycles", "steps"))
            if summary["label"] != label or summary["settings"].get("profile") != "tier2" or got != SETTINGS[arm]:
                raise RuntimeError(f"{job['name']}: {arm} ran {summary['label']} with {summary['settings']}, not "
                                   f"{label} with the gate's samples, recycles and steps {SETTINGS[arm]}")
            probes = [(p["N"], p["steps"], p["outcome"]) for p in summary["probes"]]
            want = [(n, 200, "fit" if n <= int(fake(arm)) else "memory")]
            if probes != want:
                raise RuntimeError(f"{job['name']}: {label} gave the probes {probes}, not {want}")
            counts["driver_dry_runs"] += 1

        def left_out(job, command, conf):
            """Each smoke case leaves out the modes that it must, SKIP and no driver, and the others run."""
            modes = job["env"]["TIER2_PORT_GROUP"].split("+")
            for case in GATE11_SMOKE_CASES:
                folder = tmp / job["name"] / f"left-out-{case}" / conf
                folder.mkdir(parents=True, exist_ok=True)
                out = run(command, dict(base, **group_smokes(job, case), CEILING_RUN_ROOT=str(folder)), job["name"])
                skip = conf in modes and (case != "offload" or modes.index(conf) >= 2)
                if skip and ("SKIP" not in out or "configuration" in out):
                    raise RuntimeError(f"{job['name']}: the smokes of case {case} did not leave {conf} out")
                if not skip and ("SKIP" in out or f"configuration {conf}" not in out):
                    raise RuntimeError(f"{job['name']}: the smokes of case {case} left {conf} out")
                counts["skip_checks"] += 1

        for job in jobs:
            folder, argv = tmp / job["name"], job["argv"]
            if job["kind"] == "smoke":
                driver(job, arm_of(job["arm"]), argv, folder, f"{job['arm']}-fresh", 1024)
            else:
                timing = {key: value for key, value in job["env"].items()
                          if key.startswith("TIMING_") and key != "TIMING_ROOT"}
                out = run(["bash", str(repo / TIME_SCRIPT), *argv],
                          dict(base, **timing, TIMING_ROOT=str(folder), TIMING_DRY_RUN="1"), job["name"])
                runs = [shlex.split(line) for line in out.splitlines() if line.startswith("run ")]
                order = gate11_run_order(dict(job, arms=tuple(argv[2:])))
                if [fields[3] for fields in runs] != [split_token(token)[0] for token in order]:
                    raise RuntimeError(f"{job['name']}: the timing script runs {[fields[3] for fields in runs]}, "
                                       f"not the IDs of {order}")
                for fields, token in zip(runs, order):
                    run_arm, args = fields[3], fields[4:]
                    flags = dict(zip(args, args[1:]))
                    if (fields[2] != gate or flags.get("--lengths") != str(job["n"])
                            or flags.get("--inputs-dir") != job["env"]["TIMING_INPUTS"]
                            or not {"--warmup", "--fresh-caches", "--no-prepare"} <= set(args)):
                        raise RuntimeError(f"{job['name']}: run {token} lacks its launcher, length, inputs, "
                                           f"warm forward, empty caches or --no-prepare: {' '.join(fields[2:])}")
                    conf = token_configuration(token)
                    driver(job, run_arm, fields[3:], folder / conf, f"{conf}-warm-fresh", job["n"])
                    left_out(job, ["bash", gate, *fields[3:], "--dry-run", "--fake-ceiling", fake(run_arm)], conf)
            counts["job_scripts_dry_run"] += 1
    done = subprocess.run(["bash", str(repo / CHAIN_SCRIPT), str(path), "1"],
                          env=dict(os.environ, QUEUE_TO_CHAIN_DRY_RUN="1"), capture_output=True, text=True,
                          timeout=120)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    if done.returncode != 0 or not last.startswith(f"dry run: {len(jobs)} jobs from line 1 of "):
        raise RuntimeError(f"the chain's dry run of {Path(path).name} failed with exit {done.returncode}: "
                           f"{(done.stdout + done.stderr)[-800:]}")
    counts["chain_dry_runs"] += 1
    return counts


def check_gate11(path, repo=REPO, dry_run=False, table=node_cards.TABLE):
    """Check a gate-11 queue against the gate's rules and its card's row in TABLE, then against what gate11_plan writes
    for its settings. The dry run runs every job's scripts and each port driver's own dry run."""
    repo, path = Path(repo), Path(path)
    named = gate11_block_of(path)
    if named is None:
        raise ValueError(f"{path} names no gate-11 block in its first line")
    block, node, card = named
    jobs, skeleton = gate11_read(path)
    if not jobs:
        raise ValueError(f"the queue holds no job of this part (prefix {PREFIX})")
    row = gate11_card(block, node, card, table)
    gate11_check_rules(jobs, repo, block, row)
    settings = day2_settings_of(jobs)
    planned = gate11_jobs(block)
    by_name = {job["name"]: job for job in jobs}
    limits = {job["name"]: by_name[job["name"]]["opts"]["--time"] for job in planned if job["name"] in by_name}
    expected, _ = gate11_plan(block, **settings, node=node, card=card, limits=limits, table=table)
    curves.compare(skeleton, jobs, expected, "ports.py gate11")
    off = {job["name"]: dict(limit=by_name[job["name"]]["opts"]["--time"], plan=gate11_default_limit(job))
           for job in planned if by_name[job["name"]]["opts"]["--time"] != gate11_default_limit(job)}
    result = dict(block=block, card=dict(node=node, card=card, bus=row["bus"]), jobs=len(jobs),
                  commit=settings["commit"], smoke_gates=sum(1 for x in skeleton if x[0] == "@require"),
                  time_limit_gpu_hours=round(sum(seconds(job["opts"]["--time"]) for job in jobs) / 3600, 2),
                  expected_gpu_hours=[round(sum(gate11_hours(job)[k] for job in planned), 2) for k in range(3)],
                  limits_off_plan=off, dry_run=dry_run)
    if dry_run:
        result.update(gate11_dry_run(path, jobs, repo))
        result.update(gate11_driver_dry_runs(jobs, repo))
    return result


_before_gate11_main = main


def main(argv=None):  # noqa: F811
    """As before, with the subcommand gate11, and check of a gate-11 queue, which its first line names."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["gate11"]:
        parser = argparse.ArgumentParser(prog="ports.py gate11", description="one block of gate 11 (GATE11_BLOCKS)")
        parser.add_argument("--block", required=True, choices=GATE11_BLOCKS)
        parser.add_argument("--node", required=True, help="the node of the card's row in the table of node cards")
        parser.add_argument("--card", required=True, help="the card of the row, which holds the role time")
        parser.add_argument("--commit", required=True)
        parser.add_argument("--code-repo", type=Path, required=True, help="the job checkout, checkouts/t2p_<sha8>")
        parser.add_argument("--run-root", type=Path, required=True, help="the run folder, run/t2p_<sha8>")
        parser.add_argument("--inputs", type=Path, required=True,
                            help="the converted inputs of the block's reference, as for ports.py day2")
        parser.add_argument("--table", type=Path, default=node_cards.TABLE, help="the table of node cards")
        parser.add_argument("--limit", action="append", default=[], type=limit_arg, metavar="NAME=HH:MM:SS")
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--no-mkdir", action="store_true")
        args = parser.parse_args(argv[1:])
        lines, folders = gate11_plan(args.block, args.commit, args.code_repo, args.run_root, args.inputs, args.node,
                                     args.card, dict(args.limit), args.table)
        curves.write_files(args.out, lines, folders, args.no_mkdir, split=False)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of gate-11 block {args.block} "
              f"to {args.out}")
        return 0
    if argv[:1] == ["check"]:
        checker = argparse.ArgumentParser(prog="ports.py check")
        checker.add_argument("queue", type=Path)
        checker.add_argument("--repo", type=Path, default=REPO)
        checker.add_argument("--dry-run", action="store_true")
        checker.add_argument("--table", type=Path, default=None, help="the table of node cards of a gate-11 queue")
        args = checker.parse_args(argv[1:])
        if gate11_block_of(args.queue):
            result = check_gate11(args.queue, args.repo, args.dry_run, args.table or node_cards.TABLE)
            print(json.dumps(result, indent=2))
            return 0
        if args.table is not None:
            checker.error("--table applies to a gate-11 queue only")
    return _before_gate11_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
