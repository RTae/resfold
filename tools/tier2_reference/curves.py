#!/usr/bin/env python3
"""Write and check native/reference timing curves up to each recorded fit.

Smoke gates precede paired jobs; batches preserve queue order and the job cap.
MegaFold's random weights support memory/time only. Commands: README.md.
"""

import argparse
import json
import math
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

from fuse.ceiling_probe import TIMING as PRIORS  # noqa: E402
from fuse.tier1_queues import parse_sbatch  # noqa: E402

from tools.tier2_reference import af3_time, queues  # noqa: E402

PREFIX = "t2c"
BUS = queues.BUS
HOST_MEM = "192G"
NATIVE_SCRIPT = "benchmarks/tier2/timing.sh"
SMOKE_SCRIPT = "benchmarks/tier2/ceiling.sh"
MEGAFOLD = queues.MEGAFOLD_ARM
# The arms of each family in their base order: the time set's order without BioIR (af3_time.ORDERS), Tier 2 on the
# H100's (queues.TIME_ORDER), the OpenFold3 part's (queues.OF3_ARMS) and MegaFold alone
FAMILIES = {"AF3": tuple(arm for arm in af3_time.ORDERS[1] if arm != af3_time.NATIVE),
            "Boltz2": queues.TIME_ORDER, "OF3p2": queues.OF3_ARMS, "MegaFold": (MEGAFOLD,)}
FAMILY_OF = {arm: family for family, arms in FAMILIES.items() for arm in arms}
# The largest fit of each arm on the H100 at 5 samples: Tier 1's brackets of StreamFold and official AF3, each
# confirmed at 200 steps (tier1_ceilings.csv), and the searches of the Tier 2 programs (tier2_ceiling_probes_h100.csv).
# MegaFold's comes from the queue t2m (--megafold-fit). The keys are the arms of the queue lines and their records
# (af3_time.ORDERS, queues.TIME_ORDER), which keep their old IDs, not the configuration IDs of the data files
FITS = {"S": 5632, "S-recompute": 8064, "S-recompute-offload-whole": 9984, "C-docker": 5376, "Boltz2-cueq": 2432,
        "LMI4Boltz": 3584, "BioIR-Boltz2": 3968, "OF3p2-cueq-ds": 3200, "BioIR-OF3p2": 3200}
STEP = 1024
GRID = 64                                  # the searches' grid: every fit is a multiple of 64 tokens
# The smokes in their order, each with the inputs of its family: BioIR first, as in Tier 2 on the H100, then the
# OpenFold3 arms, then MegaFold. Each keeps the command, the limit and the card of its earlier writer
# (queues.py plan, plan_extras and plan_megafold)
SMOKE_ORDER = (*queues.SMOKE_ORDER, *queues.OF3_ARMS, MEGAFOLD)
SMOKE_LIMITS = {**queues.LIMITS["smoke"], **{arm: queues.EXTRAS_LIMITS["smoke"][arm] for arm in queues.OF3_ARMS},
                MEGAFOLD: queues.MEGAFOLD_LIMITS["smoke"]}
SMOKE_GROUP = {"OF3p2": "+".join(queues.OF3_ARMS), "MegaFold": MEGAFOLD}   # Boltz2 keeps the control rule
# Expected GPU-hours of each job, low and high, from the gate's job plan of this part. A time job's hours hold its
# runs' cold and warm forwards, their start-up and 60 s of job start. MegaFold's time jobs take megafold_hours
SMOKE_HOURS = {"BioIR-Boltz2": (0.07, 0.10), "LMI4Boltz": (0.05, 0.08), "Boltz2-cueq": (0.05, 0.08),
               "OF3p2-cueq-ds": (0.04, 0.08), "BioIR-OF3p2": (0.05, 0.08), MEGAFOLD: (0.15, 0.30)}
EXPECTED_HOURS = {
    ("AF3", 1024): (0.12, 0.24), ("AF3", 2048): (0.28, 0.42), ("AF3", 3072): (0.60, 0.80), ("AF3", 4096): (1.12, 1.44),
    ("AF3", 5120): (1.90, 2.42), ("AF3", 5376): (0.60, 0.78), ("AF3", 5632): (0.52, 0.67), ("AF3", 6144): (1.52, 1.92),
    ("AF3", 7168): (2.25, 2.85), ("AF3", 8064): (1.53, 1.94), ("AF3", 8192): (1.58, 2.02), ("AF3", 9216): (2.16, 2.77),
    ("AF3", 9984): (2.67, 3.43),
    ("Boltz2", 1024): (0.19, 0.26), ("Boltz2", 2048): (0.49, 0.57), ("Boltz2", 2432): (0.30, 0.32),
    ("Boltz2", 3072): (0.62, 0.70), ("Boltz2", 3584): (0.65, 0.69), ("Boltz2", 3968): (0.27, 0.32),
    ("OF3p2", 1024): (0.11, 0.13), ("OF3p2", 2048): (0.26, 0.28), ("OF3p2", 3072): (0.58, 0.62),
    ("OF3p2", 3200): (0.63, 0.67)}
# MegaFold's basis: a warm call of 5 forwards takes 330 to 410 s at 1024 tokens (the MegaFold part's prediction). Its
# trunk part grows as N^3 and its sampler part as N^2: 4 trunk passes of 6.82 s and 399 denoiser calls of 0.1135 s per
# forward at 1024 tokens. The cold call adds 10 to 60 s, and start-up 240 to 480 s
MEGAFOLD_WARM_S = (330.0, 410.0)
MEGAFOLD_TRUNK_S, MEGAFOLD_SAMPLER_S = 4 * 6.82 * 5, 399 * 0.1135 * 5
MEGAFOLD_COLD_EXTRA_S, MEGAFOLD_START_S = (10.0, 60.0), (240.0, 480.0)
JOB_START_S = 60.0
# --time of a time job: the larger of twice its high estimate plus the driver's 240 s margin, and its high estimate
# plus the largest launch prior of its runs, the margin and 900 s more. The driver starts a run only when its prior
# fits in what is left of the job (benchmarks/fuse/ceiling_probe.py:692-704,740-744), and a run starts at most the
# high estimate after the job does. Round up to a quarter hour, at most 8 h, the partition's limit
MARGIN_S, SLACK_S, QUARTER_S, MAX_S = 240.0, 900.0, 900.0, 8 * 3600.0
BATCH_JOBS = 5
CHAIN_MAX = 10                             # queue_to_chain.sh's cap of our listed jobs (QUEUE_TO_CHAIN_MAX)
# A line that queue_to_chain.sh takes: plain words (queue_to_chain.sh:89,106-131)
PLAIN = re.compile(r"[A-Za-z0-9_./:,=%@+\s-]+")
NAME = re.compile(rf"{PREFIX}-(?:smoke-(?P<arm>.+)|time-(?P<family>{'|'.join(FAMILIES)})-n(?P<n>\d+)-r(?P<r>\d+))")


def smoke_name(arm):
    return f"{PREFIX}-smoke-{arm}"


def time_name(family, n):
    return f"{PREFIX}-time-{family}-n{n}-r1"


def lengths(fit):
    """The lengths of an arm: each 1024-token step up to its largest fit, and the fit itself."""
    return sorted({*range(STEP, fit + 1, STEP), fit})


def fits_of(megafold_fit=None):
    """FITS, with MegaFold's fit when it runs."""
    return {**FITS, **({MEGAFOLD: megafold_fit} if megafold_fit else {})}


def family_lengths(family, fits):
    return sorted({n for arm in FAMILIES[family] if arm in fits for n in lengths(fits[arm])})


def order_of(family, n, fits=None):
    """The arms of the family's job at n tokens, in the order of its runs, or None for a length off the plan.

    i is the index of n among the family's lengths. The order rotates with i, as the repeats of the earlier queues did:
    AF3 takes af3_time.ORDERS[i % 3 + 1] without BioIR, Boltz2 queues.time_order(arms, i + 1) and OF3p2
    queues.EXTRAS_TIME_ORDER[i % 3 + 1]. A job holds only the arms whose lengths hold n."""
    if family == "MegaFold":
        return (MEGAFOLD,)
    fits = fits or FITS
    if family not in FAMILIES or n not in family_lengths(family, fits):
        return None
    i = family_lengths(family, fits).index(n)
    here = [arm for arm in FAMILIES[family] if n in lengths(fits[arm])]
    if family == "AF3":
        return tuple(arm for arm in af3_time.ORDERS[i % 3 + 1] if arm in here)
    if family == "Boltz2":
        return tuple(queues.time_order(here, i + 1))
    return tuple(arm for arm in queues.EXTRAS_TIME_ORDER[i % 3 + 1] if arm in here)


def planned_order(part, n):
    """The collector's planned order of a time job of this queue, by its part t2c-time-<family>, else None."""
    match = re.fullmatch(rf"{PREFIX}-time-({'|'.join(FAMILIES)})", part or "")
    return order_of(match[1], n) if match and n else None


def megafold_hours(n):
    """(low, high) GPU-hours of MegaFold's time job at n tokens, by MegaFold's basis above."""
    x = n / STEP
    scale = (MEGAFOLD_TRUNK_S * x ** 3 + MEGAFOLD_SAMPLER_S * x ** 2) / (MEGAFOLD_TRUNK_S + MEGAFOLD_SAMPLER_S)
    return tuple(round((JOB_START_S + 2 * MEGAFOLD_WARM_S[k] * scale + MEGAFOLD_COLD_EXTRA_S[k]
                        + MEGAFOLD_START_S[k]) / 3600, 2) for k in (0, 1))


def hours_of(family, n):
    return megafold_hours(n) if family == "MegaFold" else EXPECTED_HOURS[(family, n)]


def prior_s(arm, n):
    """The driver's launch prior of a run of the arm at n tokens
    (benchmarks/fuse/ceiling_probe.py:363-395,697,1772-1839)."""
    return PRIORS[arm]["overhead_s"] + PRIORS[arm]["scaled_s"] * (n / STEP) ** 3


def clock(seconds):
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def time_limit(family, n, arms):
    """--time of a time job, by the rule above."""
    high = hours_of(family, n)[1] * 3600
    need = max(2 * high + MARGIN_S, high + max(prior_s(arm, n) for arm in arms) + MARGIN_S + SLACK_S)
    return clock(min(MAX_S, math.ceil(need / QUARTER_S - 1e-9) * QUARTER_S))


def jobs_of(megafold_fit=None, families=tuple(FAMILIES)):
    """The jobs of the plan in queue order: the smokes, then the time jobs by round and expected hours. Each is a
    dict of kind, family, arm or arms, length, limit and hours."""
    fits = fits_of(megafold_fit)
    smokes = [dict(kind="smoke", family=FAMILY_OF[arm], arm=arm, arms=(arm,), n=STEP, limit=SMOKE_LIMITS[arm],
                   hours=SMOKE_HOURS[arm], name=smoke_name(arm))
              for arm in SMOKE_ORDER if arm in fits and FAMILY_OF[arm] in families and FAMILY_OF[arm] != "AF3"]
    times = []
    for family in families:
        if any(arm not in fits for arm in FAMILIES[family]):
            continue
        for n in family_lengths(family, fits):
            arms = order_of(family, n, fits)
            times.append(dict(kind="time", family=family, arm=None, arms=arms, n=n,
                              limit=time_limit(family, n, arms), hours=hours_of(family, n), name=time_name(family, n)))
    times.sort(key=lambda job: (math.ceil(job["n"] / STEP), sum(job["hours"]) / 2, job["family"]))
    return smokes + times


def check_fit(megafold_fit):
    if megafold_fit is not None and (megafold_fit < STEP or megafold_fit % GRID):
        raise ValueError(f"--megafold-fit must be a length of the searches' grid: a multiple of {GRID}, at least "
                         f"{STEP}, not {megafold_fit}")


def check_paths(commit, *paths):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--commit must name the full pushed commit, 40 lowercase hex digits")
    if not all(Path(path).is_absolute() for path in paths):
        raise ValueError("the cluster checkout, the run folder and every input folder must be absolute paths")


def lines_of(jobs, commit, code_repo, run_root, inputs):
    """The queue lines of the jobs, and the log folder of every job. inputs maps a family to its input folder."""
    code_repo, run_root = Path(code_repo), Path(run_root)
    smoke_root = run_root / "smoke"
    lines, folders = [], []
    for job in jobs:
        family, name = job["family"], job["name"]
        base = dict(BOLTZ_CP_REPO=code_repo, CEILING_COMMIT=commit)
        if job["kind"] == "smoke":
            # the smoke line of its earlier writer (queues.py:148-152,478-483,750-754) in this queue's folder
            arm, folder = job["arm"], smoke_root / job["arm"]
            env = dict(base, SF_MONITOR_DIR=folder / "monitor", CEILING_RUN_ROOT=folder)
            if arm == queues.PINNED_ARM:
                env["SF_REQUIRE_PCI_BUS"] = BUS
            lines += [queues.sbatch(code_repo, name, folder, SMOKE_SCRIPT,
                                    [arm, "--lengths", STEP, "--inputs-dir", inputs[family], "--no-prepare",
                                     "--fresh-caches", "--require-fit", "--max-len", queues.MAX_LEN],
                                    job["limit"], env, HOST_MEM), f"@require {name}"]
            folders.append(folder)
            continue
        folder = run_root / "timing" / family / f"n{job['n']}" / "r1"
        head = dict(base, SF_MONITOR_DIR=folder / "monitor", TIMING_ROOT=folder, SF_REQUIRE_PCI_BUS=BUS)
        runs = dict(TIMING_ALTERNATE=0, TIMING_RUNS="both", TIMING_ALLOW_SHARED=0)
        # each family keeps the order of its earlier writer's variables: af3_time.plan, queues.plan, plan_extras and
        # plan_megafold, with the repeat 1 and the smoke folder of this queue
        if family == "AF3":
            env = dict(head, TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs[family], **af3_time.SETTINGS,
                       TIMING_FIRST_REPEAT=1, **runs)
            script = af3_time.SCRIPT
        elif family == "Boltz2":
            env = dict(head, TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs[family], TIMING_FIRST_REPEAT=1, **runs,
                       TIER2_SMOKE_ROOT=smoke_root)
            script = NATIVE_SCRIPT
        elif family == "OF3p2":
            env = dict(head, TIMING_INPUTS=inputs[family], TIMING_FIRST_REPEAT=1, TIMING_CLUSTER="fuse", **runs,
                       TIER2_SMOKE_ROOT=smoke_root, TIER2_SMOKE_GROUP=SMOKE_GROUP[family])
            script = NATIVE_SCRIPT
        else:
            env = dict(head, TIMING_CLUSTER="fuse", TIMING_INPUTS=inputs[family], TIMING_FIRST_REPEAT=1, **runs,
                       TIER2_SMOKE_ROOT=smoke_root, TIER2_SMOKE_GROUP=SMOKE_GROUP[family])
            script = NATIVE_SCRIPT
        lines += ["@drain", queues.sbatch(code_repo, name, folder, script, [job["n"], 1, *job["arms"]], job["limit"],
                                          env, HOST_MEM)]
        folders.append(folder)
    return lines + ["@drain"], folders


def plan(commit, code_repo, run_root, inputs_dir, boltz2_inputs_dir, of3_inputs_dir, megafold_inputs_dir=None,
         megafold_fit=None):
    """The lines of the curve queue and the log folder of every job. Without megafold_fit, MegaFold stays out."""
    check_fit(megafold_fit)
    if (megafold_fit is None) != (megafold_inputs_dir is None):
        raise ValueError("give MegaFold's inputs and its fit together, or --no-megafold")
    dirs = [inputs_dir, boltz2_inputs_dir, of3_inputs_dir] + ([megafold_inputs_dir] if megafold_fit else [])
    check_paths(commit, code_repo, run_root, *dirs)
    if len({Path(d) for d in dirs}) != len(dirs):
        raise ValueError("each family reads its inputs from a folder of its own: the Tier 1 batches, the Boltz-2 "
                         "inputs, the OpenFold3 inputs and MegaFold's")
    inputs = dict(AF3=Path(inputs_dir), Boltz2=Path(boltz2_inputs_dir), OF3p2=Path(of3_inputs_dir),
                  MegaFold=Path(megafold_inputs_dir) if megafold_fit else None)
    families = tuple(FAMILIES) if megafold_fit else tuple(f for f in FAMILIES if f != "MegaFold")
    lines, folders = lines_of(jobs_of(megafold_fit, families), commit, code_repo, run_root, inputs)
    header = ("# The time curves of the comparison, written by tools/tier2_reference/curves.py write. Run curves.py "
              "check --dry-run on it, then chain its batches with benchmarks/cluster/queue_to_chain.sh.")
    return [header] + lines, folders


def plan_megafold(commit, code_repo, run_root, megafold_inputs_dir, megafold_fit):
    """The second queue: MegaFold's smoke and its time jobs at 1024 tokens and at its fit, in a run folder of its own."""
    check_fit(megafold_fit)
    check_paths(commit, code_repo, run_root, megafold_inputs_dir)
    lines, folders = lines_of(jobs_of(megafold_fit, ("MegaFold",)), commit, code_repo, run_root,
                              dict(MegaFold=Path(megafold_inputs_dir)))
    header = ("# MegaFold's time curve, written by tools/tier2_reference/curves.py write-megafold. Run curves.py check "
              "--dry-run on it, then chain it with benchmarks/cluster/queue_to_chain.sh.")
    return [header] + lines, folders


def batches(lines):
    """The slices of the queue that the chain takes one at a time: the first CHAIN_MAX jobs, the smokes first, then at
    most BATCH_JOBS jobs each. Each @ line goes with the job after it, and the closing @drain with the last batch."""
    jobs = [i for i, line in enumerate(lines) if line.startswith("sbatch ")]
    # the first batch fills the chain's cap, so the next one may go in once BATCH_JOBS jobs have ended
    counts = [min(CHAIN_MAX, len(jobs))]       # the jobs up to the end of each batch
    while counts[-1] < len(jobs):
        counts.append(min(counts[-1] + BATCH_JOBS, len(jobs)))
    ends = [jobs[count - 1] for count in counts[:-1]] + [len(lines) - 1]
    starts = [0] + [end + 1 for end in ends[:-1]]
    return [lines[a:b + 1] for a, b in zip(starts, ends)]


def batch_path(queue, k):
    queue = Path(queue)
    return queue.with_name(f"{queue.name[:-len('.txt')]}.b{k}.txt")


def write_files(out, lines, folders, no_mkdir, split=True):
    """Write the queue and, when split, its batch files. Refuse any file that exists, before writing any."""
    out = Path(out)
    if out.suffix != ".txt":
        raise ValueError(f"--out must end in .txt, as each batch is <queue without .txt>.b<k>.txt: {out}")
    parts = batches(lines) if split else []
    targets = [out] + [batch_path(out, k) for k in range(1, len(parts) + 1)]
    taken = [str(path) for path in targets if path.exists()]
    if taken:
        # A chain reads its batch while it submits, so never rewrite a queue: write a new one
        raise FileExistsError(f"{', '.join(taken)} exists: write the queue to a new file")
    if not no_mkdir:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)   # Slurm opens the log before the job's own mkdir
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    for path, part in zip(targets[1:], parts):
        path.write_text("\n".join(part) + "\n")
    return targets


def chain_problem(line):
    """Why queue_to_chain.sh refuses an sbatch line (queue_to_chain.sh:106-131), or ''."""
    if "{{job:" in line:
        return "it needs the job ID of an earlier line ({{job:NAME}}), which a chain does not fill"
    if not PLAIN.fullmatch(line):
        return "it holds a character that a shell would read: quotes, $, ~, a glob or another"
    for word in line.split()[1:]:
        if word.startswith(("--dependency", "-d", "--comment")) or word == "--parsable":
            return f"it sets {word}, which the chain sets itself"
    return ""


def read(path):
    """The rows of a queue file without comments and blank lines, each sbatch row parsed, and the problems."""
    rows = [line.strip() for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    jobs, skeleton = [], []
    for row in rows:
        words = row.split()
        if row.startswith("@"):
            if not (words == ["@drain"] or (len(words) == 2 and words[0] == "@require")):
                raise ValueError(f"only @drain and @require NAME stand in this queue: {row}")
            skeleton.append(tuple(words))
            continue
        if words[0] != "sbatch":
            raise ValueError(f"not an sbatch line: {row[:80]}")
        problem = chain_problem(row)
        if problem:
            raise ValueError(f"queue_to_chain.sh would refuse this line: {problem}: {row[:120]}")
        opts, env, script, argv = parse_sbatch(row)
        match = NAME.fullmatch(str(opts.get("-J", "")))
        if not match:
            raise ValueError(f"{opts.get('-J')!r} is no job of the time curves (prefix {PREFIX})")
        kind = "smoke" if match["arm"] else "time"
        family = FAMILY_OF.get(match["arm"]) if kind == "smoke" else match["family"]
        if kind == "smoke" and (family is None or family == "AF3"):
            raise ValueError(f"{opts['-J']}: the queue smokes the native arms only, not {match['arm']}")
        jobs.append(dict(name=opts["-J"], kind=kind, family=family, arm=match["arm"],
                         length=int(match["n"]) if match["n"] else STEP, repeat=int(match["r"]) if match["r"] else 1,
                         opts=opts, env=env, script=script, argv=argv, line=row))
        skeleton.append(("job", opts["-J"]))
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("two lines share a job name")
    return rows, jobs, skeleton


def check_rules(jobs, repo):
    """The rules of the plan, each with its own message."""
    for job in jobs:
        opts, env, name, family = job["opts"], job["env"], job["name"], job["family"]
        for key, value in queues.OPTIONS.items():
            if opts.get(key) != value:
                raise ValueError(f"{name}: {key} must be {value}: one typed H100 on fuse1 and an appended log")
        if opts.get("--mem") != HOST_MEM:
            raise ValueError(f"{name}: --mem must be {HOST_MEM}, the host memory of the plan")
        if not re.fullmatch(r"[0-9a-f]{40}", env.get("CEILING_COMMIT", "")):
            raise ValueError(f"{name}: CEILING_COMMIT must name the full pushed commit")
        pinned = job["kind"] == "time" or job["arm"] == queues.PINNED_ARM
        if env.get("SF_REQUIRE_PCI_BUS") not in (None, BUS) or (env.get("SF_REQUIRE_PCI_BUS") == BUS) != pinned:
            raise ValueError(f"{name}: every time job and only the smoke of {queues.PINNED_ARM} pin the gen-5 card at "
                             f"{BUS}")
        if "TIMING_REQUIRE_FIT" in env:
            raise ValueError(f"{name}: a failed fit in a time run must not stop its job")
        if job["kind"] == "smoke":
            if any(key.startswith(("TIER2_", "TIMING_")) for key in env) or "--require-fit" not in job["argv"]:
                raise ValueError(f"{name}: a smoke must fit, and it reads no smoke itself")
            script = SMOKE_SCRIPT
        else:
            want = dict(TIMING_FIRST_REPEAT="1", TIMING_ALTERNATE="0", TIMING_RUNS="both", TIMING_ALLOW_SHARED="0")
            if job["repeat"] != 1 or any(env.get(key) != value for key, value in want.items()):
                raise ValueError(f"{name}: a time job runs one repeat alone on the node, cold and warm")
            if family == "AF3":
                if any(env.get(key) != str(value) for key, value in af3_time.SETTINGS.items()):
                    raise ValueError(f"{name}: the settings must be 5 samples, 3 recycles and 200 steps")
                if any(key.startswith(("TIER2_", "TIMING_NATIVE")) or key == "TIMING_GATE" for key in env):
                    raise ValueError(f"{name}: StreamFold and official AF3 run no native arm and read no smoke")
                script = af3_time.SCRIPT
            else:
                if env.get("TIER2_SMOKE_GROUP") != SMOKE_GROUP.get(family) or "TIER2_SMOKE_ROOT" not in env:
                    raise ValueError(f"{name}: a later job must leave out each arm whose smoke group did not fit")
                script = NATIVE_SCRIPT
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
    smokes = {job["arm"]: job for job in jobs if job["kind"] == "smoke"}
    if not smokes:
        raise ValueError("the queue needs the smokes of the plan")
    first = smokes[next(iter(smokes))]
    run_root = Path(first["env"].get("CEILING_RUN_ROOT", "")).parent.parent

    def inputs(arm):
        argv = smokes[arm]["argv"] if arm in smokes else []
        return argv[argv.index("--inputs-dir") + 1] if "--inputs-dir" in argv[:-1] else None

    megafold = [job["length"] for job in jobs if job["kind"] == "time" and job["family"] == "MegaFold"]
    settings = dict(commit=first["env"]["CEILING_COMMIT"], code_repo=first["env"]["BOLTZ_CP_REPO"], run_root=run_root,
                    megafold_inputs_dir=inputs(MEGAFOLD), megafold_fit=max(megafold) if megafold else None)
    if MEGAFOLD in smokes and not megafold:
        raise ValueError("the queue smokes MegaFold but holds no MegaFold time job, so its fit is unknown")
    if set(smokes) == {MEGAFOLD}:
        return "megafold", settings
    af3 = [job for job in jobs if job["family"] == "AF3"]
    settings.update(inputs_dir=af3[0]["env"].get("TIMING_INPUTS", "") if af3 else "",
                    boltz2_inputs_dir=inputs(queues.CONTROL), of3_inputs_dir=inputs(queues.OF3_CONTROL))
    if None in (settings["boltz2_inputs_dir"], settings["of3_inputs_dir"]) or not af3:
        raise ValueError("the queue needs the smokes of the plan and its time jobs of StreamFold and official AF3")
    return "main", settings


def compare(skeleton, jobs, expected, writer):
    """The order of the plan, then each line as the writer writes it."""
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
            raise ValueError(f"{job['name']} differs from the line that {writer} writes:\n  {line}")


def check_batches(path, expected, split):
    """Each batch file must hold its slice of the queue, byte for byte, and no other batch file may exist."""
    path = Path(path)
    parts = batches(expected) if split else []
    found = sorted(path.parent.glob(f"{path.name[:-len('.txt')]}.b*.txt")) if path.suffix == ".txt" else []
    found = [p for p in found if re.fullmatch(r"\.b\d+\.txt", p.name[len(path.name) - len(".txt"):])]
    want = [batch_path(path, k) for k in range(1, len(parts) + 1)]
    if sorted(map(str, found)) != sorted(map(str, want)):
        raise ValueError(f"the batch files must be {[p.name for p in want] or 'none'}, not "
                         f"{[p.name for p in found] or 'none'}: write them with curves.py write")
    if path.read_text() != "\n".join(expected) + "\n":
        raise ValueError(f"{path.name} differs from the bytes that the writer writes")
    for k, (batch, part) in enumerate(zip(want, parts), 1):
        if batch.read_text() != "\n".join(part) + "\n":
            raise ValueError(f"{batch.name} is not slice {k} of the queue, byte for byte")
    return want


def table(jobs, batch_files):
    """One row per job: its limit, its hours, the cumulative hours and its batch."""
    names = {}
    for k, batch in enumerate(batch_files, 1):
        for line in batch.read_text().splitlines():
            if line.startswith("sbatch "):
                names[parse_sbatch(line)[0]["-J"]] = k
    rows, low, high = [], 0.0, 0.0
    for i, job in enumerate(jobs, 1):
        family = job["family"]
        hours = (SMOKE_HOURS[job["arm"]] if job["kind"] == "smoke" else hours_of(family, job["length"]))
        low, high = low + hours[0], high + hours[1]
        rows.append(dict(job=i, name=job["name"], arms="+".join(job["argv"][2:]) if job["kind"] == "time" else job["arm"],
                         time_limit=job["opts"]["--time"], gpu_hours=list(hours),
                         cumulative_gpu_hours=[round(low, 2), round(high, 2)], batch=names.get(job["name"])))
    return rows


def check_queue(path, repo=REPO, dry_run=False):
    """Check a curve queue against its plan, then against what its writer writes for its settings."""
    repo, path = Path(repo), Path(path)
    rows, jobs, skeleton = read(path)
    if not jobs:
        raise ValueError(f"the queue holds no job of the time curves (prefix {PREFIX})")
    check_rules(jobs, repo)
    kind, settings = settings_of(jobs)
    if kind == "megafold":
        expected, _ = plan_megafold(settings["commit"], settings["code_repo"], settings["run_root"],
                                    settings["megafold_inputs_dir"], settings["megafold_fit"])
    else:
        expected, _ = plan(**settings)
    compare(skeleton, jobs, expected, "curves.py write-megafold" if kind == "megafold" else "curves.py write")
    batch_files = check_batches(path, expected, kind == "main")
    rows_of = table(jobs, batch_files)
    total = sum(queues.hours(job["opts"]["--time"]) for job in jobs)
    sizes = [sum(1 for line in batch.read_text().splitlines() if line.startswith("sbatch ")) for batch in batch_files]
    if any(size > CHAIN_MAX for size in sizes):
        raise ValueError(f"a batch holds more than {CHAIN_MAX} jobs, the chain's cap")
    result = dict(queue=kind, jobs=len(jobs), smokes=sum(job["kind"] == "smoke" for job in jobs),
                  smoke_gates=sum(1 for row in skeleton if row[0] == "@require"),
                  pinned_jobs=sum(1 for job in jobs if job["env"].get("SF_REQUIRE_PCI_BUS") == BUS),
                  batches=sizes, time_limit_gpu_hours=round(total, 2),
                  expected_gpu_hours=rows_of[-1]["cumulative_gpu_hours"], megafold_fit=settings["megafold_fit"],
                  dry_run=dry_run, table=rows_of)
    if dry_run:
        result.update(dry_run_queue(path, jobs, repo, batch_files))
    return result


def dry_run_queue(path, jobs, repo, batch_files):
    """Run every job's scripts without a GPU, and each batch through the chain's dry run.

    1. Each AF3 job: af3_time.dry_run_jobs, one job at a time with its own order and no native arm. Its timing script
       must run the job's arms, and each run's driver must fit the job's length at Tier 2's settings.
    2. The native jobs: queues.dry_run_queue, with the smoke filter, the timing script and the driver, and each case of
       a failed smoke, which must leave the arm out.
    3. Each run of a native time job again, without the smoke filter, against a fake ceiling of 12288 tokens. It must
       fit the job's length with the label <arm>-warm-fresh and Tier 2's settings. queues.dry_run_queue's ceiling of
       2048 tokens proves no fit above 2048.
    4. Each batch, or the queue without batches, through queue_to_chain.sh with QUEUE_TO_CHAIN_DRY_RUN=1."""
    counts = dict(af3_job_scripts_dry_run=0, af3_driver_dry_runs=0)
    for job in (job for job in jobs if job["family"] == "AF3"):
        done = af3_time.dry_run_jobs([job], repo, orders={1: tuple(job["argv"][2:])}, natives=())
        counts["af3_job_scripts_dry_run"] += done["job_scripts_dry_run"]
        counts["af3_driver_dry_runs"] += done["driver_dry_runs"]
    native = [job for job in jobs if job["family"] != "AF3"]
    smoke_arms = tuple(job["arm"] for job in native if job["kind"] == "smoke")
    counts.update({f"native_{key}": value for key, value in queues.dry_run_queue(native, repo, smoke_arms).items()})
    counts["native_fit_dry_runs"] = fit_dry_runs([job for job in native if job["kind"] == "time"], repo)
    counts["chain_dry_runs"] = 0
    for batch in batch_files or [Path(path)]:
        done = subprocess.run(["bash", str(Path(repo) / "benchmarks/cluster/queue_to_chain.sh"), str(batch), "1"],
                              env=dict(os.environ, QUEUE_TO_CHAIN_DRY_RUN="1"), capture_output=True, text=True,
                              timeout=120)
        want = sum(1 for line in batch.read_text().splitlines() if line.startswith("sbatch "))
        last = (done.stdout.strip().splitlines() or [""])[-1]
        if done.returncode != 0 or not last.startswith(f"dry run: {want} jobs from line 1 of "):
            raise RuntimeError(f"the chain's dry run of {batch.name} failed with exit {done.returncode}: "
                               f"{(done.stdout + done.stderr)[-800:]}")
        counts["chain_dry_runs"] += 1
    return counts


def fit_dry_runs(jobs, repo):
    """Check 3 of dry_run_queue: each native run's driver against a fake ceiling of 12288 tokens."""
    base = {key: value for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    gate = str(Path(repo) / SMOKE_SCRIPT)
    count = 0

    def run(command, env, name):
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        if done.returncode != 0:
            raise RuntimeError(f"{name}: the dry run of {Path(command[1]).name} failed with exit {done.returncode}: "
                               f"{(done.stdout + done.stderr)[-800:]}")
        return done.stdout

    for job in jobs:
        name, n = job["name"], job["length"]
        timing = {key: value for key, value in job["env"].items() if key.startswith("TIMING_") and key != "TIMING_ROOT"}
        out = run(["bash", str(Path(repo) / NATIVE_SCRIPT), *job["argv"]],
                  dict(base, **timing, BOLTZ_CP_REPO=str(repo), TIMING_ROOT="/dry-run", TIMING_DRY_RUN="1"), name)
        runs = [shlex.split(line) for line in out.splitlines() if line.startswith("run ")]
        if [fields[3] for fields in runs] != job["argv"][2:]:
            raise RuntimeError(f"{name}: the timing script runs {[fields[3] for fields in runs]}")
        for fields in runs:
            arm, args = fields[3], fields[4:]
            if fields[2] != gate or dict(zip(args, args[1:])).get("--lengths") != str(n):
                raise RuntimeError(f"{name}: run {arm} has the wrong gate script or length: {' '.join(fields[2:])}")
            with tempfile.TemporaryDirectory() as tmp:
                run(["bash", gate, arm, *args, "--dry-run", "--fake-ceiling", "12288"],
                    dict(base, BOLTZ_CP_REPO=str(repo), CEILING_DRY_RUN="1", CEILING_RUN_ROOT=tmp,
                         CEILING_DRIVER_PYTHON=sys.executable), name)
                summaries = list(Path(tmp).glob("*/summary_search_j*.json"))
                if len(summaries) != 1:
                    raise RuntimeError(f"{name}: run {arm} wrote {len(summaries)} summaries")
                summary = json.loads(summaries[0].read_text())
            want = dict(profile="tier2", samples=5, recycles=3, steps=200)
            got = {key: summary["settings"].get(key) for key in want}
            probes = [(p["N"], p["steps"], p["outcome"]) for p in summary["probes"]]
            if summary["label"] != f"{arm}-warm-fresh" or got != want or probes != [(n, 200, "fit")]:
                raise RuntimeError(f"{name}: run {arm} gave {summary['label']}, {summary['settings']} and {probes}")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    writer = subparsers.add_parser("write", help="the curve queue and its batches")
    second = subparsers.add_parser("write-megafold", help="MegaFold's curve as a second queue, after --no-megafold")
    for sub in (writer, second):
        sub.add_argument("--commit", required=True)
        sub.add_argument("--code-repo", type=Path, required=True)
        sub.add_argument("--run-root", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--no-mkdir", action="store_true",
                         help="write the queue without its job folders, for a preview off the cluster")
    writer.add_argument("--inputs-dir", type=Path, required=True,
                        help="the Tier 1 batches of StreamFold and official AF3 (bench_v2/tier1_inputs_20261002)")
    writer.add_argument("--boltz2-inputs-dir", type=Path, required=True,
                        help="the converted inputs of the Boltz-2 programs (bench_v2/native_inputs_*)")
    writer.add_argument("--of3-inputs-dir", type=Path, required=True,
                        help="the OpenFold3 query JSON of both OpenFold3 arms (bench_v2/openfold3_inputs_*)")
    choice = writer.add_mutually_exclusive_group(required=True)
    choice.add_argument("--megafold-fit", type=int, help="MegaFold's largest fit from the queue t2m")
    choice.add_argument("--no-megafold", action="store_true",
                        help="leave MegaFold out; write-megafold writes its curve later")
    writer.add_argument("--megafold-inputs-dir", type=Path, help="MegaFold's converted inputs, with --megafold-fit")
    second.add_argument("--megafold-inputs-dir", type=Path, required=True)
    second.add_argument("--megafold-fit", type=int, required=True)
    checker = subparsers.add_parser("check", help="a queue of either writer, with its batches")
    checker.add_argument("queue", type=Path)
    checker.add_argument("--repo", type=Path, default=REPO)
    checker.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "write":
        if args.megafold_fit is not None and args.megafold_inputs_dir is None:
            parser.error("--megafold-fit needs --megafold-inputs-dir")
        if args.no_megafold and args.megafold_inputs_dir is not None:
            parser.error("--no-megafold takes no --megafold-inputs-dir")
        lines, folders = plan(args.commit, args.code_repo, args.run_root, args.inputs_dir, args.boltz2_inputs_dir,
                              args.of3_inputs_dir, args.megafold_inputs_dir, args.megafold_fit)
        files = write_files(args.out, lines, folders, args.no_mkdir)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of the time curves to {args.out}, and "
              f"{len(files) - 1} batches: {', '.join(path.name for path in files[1:])}")
    elif args.command == "write-megafold":
        lines, folders = plan_megafold(args.commit, args.code_repo, args.run_root, args.megafold_inputs_dir,
                                       args.megafold_fit)
        write_files(args.out, lines, folders, args.no_mkdir, split=False)
        print(f"Wrote {sum(line.startswith('sbatch ') for line in lines)} jobs of MegaFold's time curve to {args.out}")
    else:
        result = check_queue(args.queue, args.repo, args.dry_run)
        print(f"{'#':>2} {'job':30} {'--time':>8} {'GPU-h':>11} {'cumulative':>12} batch  arms")
        for row in result["table"]:
            low, high = row["gpu_hours"]
            print(f"{row['job']:2d} {row['name']:30} {row['time_limit']:>8} {low:5.2f}-{high:<5.2f} "
                  f"{row['cumulative_gpu_hours'][0]:5.2f}-{row['cumulative_gpu_hours'][1]:<6.2f} "
                  f"{row['batch'] or '-':>5}  {row['arms']}")
        print(json.dumps({key: value for key, value in result.items() if key != "table"}, indent=2))


if __name__ == "__main__":
    main()
