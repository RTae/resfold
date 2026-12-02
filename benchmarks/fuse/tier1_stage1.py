#!/usr/bin/env python3
"""Collect legacy ceiling, peak and timing records from local run mirrors.

Join probes by configuration, workload, allocator, input and GPU. Search
brackets exclude confirmations and expandable reruns; time limits never imply
OOM. Keep confirmations at their own passes and step count. XLA in-use/pool
counters and PyTorch allocated/reserved peaks are not interchangeable.
Only accepted fitting, isolated timing rows with card/link evidence support
timing summaries; superseded tries and incomplete records remain explicit.
Cold time includes compilation, warm time is the same process's next forward.
Commands, mirror records and output options are in README.md.
"""

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import re
import statistics
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "benchmarks/figures/data/streamfold"
FILES = ("tier1_ceilings.csv", "tier1_peak_checks.csv", "tier1_timing_rows.csv", "tier1_probes.csv",
         "tier1_unified_searches.csv")
GPUS = ("h100", "rtx4090", "a100")
USER = "tae"   # the user of the jobs on both clusters


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(f"{name}_tier1_stage1", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TQ = load_sibling("tier1_queues")
CARD = {"h100": TQ.H100_BUS, "rtx4090": None, "a100": TQ.A100_BUS}   # the card of record of a time run
PART = re.compile(r"^# ([a-z0-9]+(?:_[a-z0-9]+)+): ")
# The marks of a time limit in a Slurm log: Slurm's own, the driver's exit code 5 (SIGTERM) and its time-budget lines
TIME_MARK = re.compile(r"DUE TO TIME LIMIT|CANCELLED AT|TIME LIMIT|time limit at N=|time budget: N=|driver exit 5\b")
COMMIT_LINE = re.compile(r"git (\w+), (\d+) modified tracked files")
FAILED_ALLOCATION = re.compile(r"Tried to allocate ([\d.]+ \w+)|trying to allocate ([\d.]+\w+)")
CHAIN_RECORD = re.compile(r"(.+)\.chain_[^/]+\.tsv")   # queue_to_chain.sh's record of QUEUE: its default name
# QUEUE.chain_<date>-<time>.tsv, or the name its third argument gives, such as QUEUE.chain_C.tsv (queue_to_chain.sh:33,200)
ISOLATION = re.compile(r"^(\S+) job (\d+), run (.*): other jobs of (\S+) on (\S+): (.*)$")
PLAIN_ALLOC = {"expandable_segments:True": "expandable segments",
               "expandable_segments:False": "PyTorch default allocator"}
COUNTERS = {True: ("XLA in-use peak (peak_bytes_in_use)", "XLA pool (peak_pool_bytes)"),
            False: ("PyTorch allocated peak", "PyTorch reserved peak")}
AFTER_TRUNK = ("diffusion", "confidence")
AFTER_TRUNK_ID = "S-offload-whole-phasesdiffusion.confidence"     # the records' ID, which write() maps to S-offload-pair-diffusion-confidence (configuration_ids.py)
AFTER_TRUNK_TEXT = "S-offload-whole-after (S-offload-whole --offload-whole-phases diffusion,confidence)"   # old spelling, kept for the check across the rename
GIB = 2 ** 30

BRACKET_COLUMNS = [
    "kind", "part", "queue_line", "job", "label", "config_id", "plain_name", "input", "feature_profile", "samples",
    "trunk_passes", "steps", "allocator", "counter_first", "counter_second", "gpu_buses", "largest_fit",
    "smallest_failure", "bracket_text", "bracket_kind", "lower_bound_only", "upper_bound_only", "failure_class",
    "failure_stage", "failure_detail", "time_limit_ends", "slurm_time_limit_markers", "probes_20", "n_probes_fit",
    "n_probes_fail", "monotone", "first_counter_largest_fit_gib", "second_counter_largest_fit_gib",
    "first_counter_at_failure_gib", "second_counter_at_failure_gib", "confirm_200", "confirm_N", "confirm_steps",
    "confirm_trunk_passes", "confirm_samples", "confirm_status", "confirm_first_counter_gib",
    "confirm_second_counter_gib", "confirm_at_largest_fit", "notes"]
PROVENANCE = ["gpu", "node", "commit", "modified_tracked_files", "job_end"]
CEILING_KEY = ("gpu", "configuration", "samples", "trunk_passes", "steps", "allocator", "input")
CEILING_COLUMNS = (["gpu", "configuration"] + BRACKET_COLUMNS[:-1]
                   + ["confirm_job", "confirm_pci_bus", "deepmind_check", "deepmind_check_job", "probed_lengths",
                      "peak_phase_at_largest_fit",
                      "xla_plan_at_largest_fit_gib", "xla_plan_at_smallest_failure_gib", "auto_rungs",
                      "expandable_rerun"] + PROVENANCE[1:] + ["notes"])
PEAK_COLUMNS = (["gpu", "configuration"] + BRACKET_COLUMNS[:-1]
                + ["peak_phase", "xla_plan_gib", "batch_sha256", "synthetic_job", "complex_minus_synthetic_first_gib",
                   "same_peak_phase"] + PROVENANCE[1:] + ["notes"])
TIMING_COLUMNS = [
    "gpu", "job", "queue_line", "part", "run_id", "configuration", "input", "N", "repeat", "run_kind", "samples",
    "trunk_passes", "steps", "run_exit", "status", "compile_s", "execute_s", "cold_s", "link_text", "expected_link",
    "window_samples", "busy_samples", "busy_gen", "busy_width", "busy_below_link", "loaded_samples",
    "loaded_pstates", "loaded_gen", "loaded_width", "card_of_record", "on_card_of_record", "other_jobs_of_ours",
    "other_users_on_node", "collector_accepted", "collector_reason", "link_accepted", "accepted", "reasons",
    "pci_bus", "gpu_uuid", "node", "commit", "modified_tracked_files", "job_end"]
PROBE_COLUMNS = [
    "gpu", "configuration", "label", "variant", "input", "feature_profile", "samples", "trunk_passes", "steps",
    "allocator", "N", "status", "failure_class", "failure_detail", "peak_phase", "pytorch_allocated_peak_gib",
    "pytorch_reserved_peak_gib", "xla_in_use_peak_gib", "xla_pool_gib", "xla_plan_gib", "device_total_gib", "rung",
    "job", "pci_bus", "node", "commit", "modified_tracked_files"]
STATUS_TEXT = {"fit": "fit", "oom": "out of memory", "time limit": "time limit"}   # end_class's words in plain text
# a search's probes, then its check, then the rerun, then the later checks that join it
VARIANT_ORDER = {"": 0, "200steps": 1, "expandable": 2, "check": 3}
CHECK_JOBS = ("bv2d-", "bv2d1-")   # the later checks at 200 steps: part (d) and the 1-sample checks of a100_2
DEEPMIND = (5, 11, 200)   # DeepMind's settings: samples, trunk passes and steps
# The later checks at other trunk passes than their search's, by GPU, configuration and passes, and the reason. Such a
# check is its search's 200-step check, and its row names its passes (tier1_queues.py:866-881).
OTHER_PASSES = {("a100", "S-recompute-offload-whole", 1): (
    "recompute mode with the offload runs 1 trunk pass on the A100, the A100 protocol of gate 09: at 3 passes the "
    "check needs 50 to 54 minutes of its 1-hour limit, and trunk passes do not move the peak, which lies in the "
    "diffusion phase")}


# ---- inputs ----------------------------------------------------------------------------------------------------------

def read_parts(path):
    """The part of each sbatch line of a queue file: the name of the last '# <part>: ' comment above it."""
    parts, part = {}, ""
    for i, text in enumerate(Path(path).read_text().splitlines(), 1):
        m = PART.match(text)
        if m:
            part = m.group(1)
        elif text.startswith("sbatch"):
            parts[i] = part
    return parts


def sbatch_facts(command):
    """The -J name and the --time of a sbatch command."""
    name = re.search(r" -J (\S+)", command)
    limit = re.search(r"--time=(\S+)", command)
    return name.group(1) if name else "", limit.group(1) if limit else ""


def read_submitted(path, queue=None):
    """The jobs of a queue, by job ID: each job's queue line, -J name and --time.

    The record is the throttle's QUEUE.submitted, one line per submitted job: its time, job ID, queue line and sbatch
    command. Or it is a chain record of queue_to_chain.sh: its time, job ID, -J name and the job that it waits for
    (queue_to_chain.sh:32-33). A chain record names no line, so each name joins the one sbatch line of QUEUE that
    sets it. QUEUE is ``queue``, or else the file that the record's default name QUEUE.chain_<date>-<time>.tsv names.
    A record with neither is a throttle record. A chain name that no line or two lines of QUEUE set stops the script.
    A throttle record may also come with its QUEUE, as a later queue of a run folder may run from a throttle of its
    own: each row then has a line number and a sbatch command, and the line of QUEUE must set the same -J name.
    """
    chain = CHAIN_RECORD.fullmatch(Path(path).name)
    if queue is None and chain:
        queue = Path(path).with_name(chain.group(1))
    rows = [row for row in csv.reader(open(path, newline=""), delimiter="\t") if len(row) >= 4 and row[1].isdigit()]
    jobs = {}
    if queue is None or all(row[2].isdigit() and row[3].startswith("sbatch") for row in rows):
        text = Path(queue).read_text().splitlines() if queue is not None else None
        for row in rows:
            if not row[2].isdigit():
                raise SystemExit(f"{path}: job {row[1]} has no queue line, so this is no throttle record. A chain "
                                 "record of queue_to_chain.sh needs its queue file")
            name, limit = sbatch_facts(row[3])
            line = int(row[2])
            if text is not None and (not 0 < line <= len(text) or sbatch_facts(text[line - 1])[0] != name):
                raise SystemExit(f"{path}: job {row[1]} ({name}) names line {row[2]} of {queue}, which does not set "
                                 f"-J {name}")
            jobs[row[1]] = dict(job=row[1], line=line, name=name, time_limit=limit)
        return jobs
    lines = defaultdict(list)   # each -J name of QUEUE's sbatch lines: its line numbers and commands
    for i, text in enumerate(Path(queue).read_text().splitlines(), 1):
        if text.startswith("sbatch"):
            lines[sbatch_facts(text)[0]].append((i, text))
    for row in rows:
        hits = lines.get(row[2], []) if row[2] not in ("", "-") else []
        if len(hits) != 1:
            raise SystemExit(f"{path}: job {row[1]} names {row[2]!r}, which "
                             + (f"sbatch lines {', '.join(str(i) for i, _ in hits)} of {queue} all set"
                                if hits else f"no sbatch line of {queue} sets"))
        i, text = hits[0]
        jobs[row[1]] = dict(job=row[1], line=i, name=row[2], time_limit=sbatch_facts(text)[1])
    return jobs


SACCT_FIELDS = ("job", "name", "state", "exit", "elapsed", "limit", "node", "start", "end", "mem", "partition",
                "submit", "restarts")


def read_sacct(path):
    out = {}
    for row in csv.reader(open(path, newline=""), delimiter="|"):
        if len(row) >= len(SACCT_FIELDS) and row[0].isdigit():
            out[row[0]] = dict(zip(SACCT_FIELDS, row))
    return out


def index_files(mirror):
    """The files of a mirror that this script reads by job: Slurm logs and monitor records."""
    found = defaultdict(list)
    for p in Path(mirror).rglob("*"):
        m = re.fullmatch(r"(slurm|gpu|node)_?-?(\d+)\.(out|csv|txt|log)", p.name)
        if m and p.is_file():
            found[(m.group(1), m.group(2), m.group(3))].append(p)
    return found


def log_facts(path):
    text = path.read_text(errors="replace") if path else ""
    return dict(commits=sorted(set(COMMIT_LINE.findall(text))), driver_exits=re.findall(r"== driver exit (\d+)", text),
                time_marks=len(TIME_MARK.findall(text)),
                commands=re.findall(r"^== python3 ceiling_probe.py (.*)$", text, re.M))


# ---- probes ----------------------------------------------------------------------------------------------------------

def failed_allocation(line):
    m = FAILED_ALLOCATION.search(line or "")
    return ("failed allocation " + (m.group(1) or m.group(2))) if m else (line or "")[:60]


def official(env):
    return "XLA_FLAGS" in env or "XLA_CLIENT_MEM_FRACTION" in env


def allocator(env):
    """The allocator of a probe, from the environment that it ran with (its command.json): XLA's memory settings and
    the Docker flag for official AF3, else PyTorch's allocator setting."""
    if official(env):
        flags = env.get("XLA_FLAGS", "")
        return (f"XLA mem_fraction={env.get('XLA_CLIENT_MEM_FRACTION')} "
                f"preallocate={env.get('XLA_PYTHON_CLIENT_PREALLOCATE')} "
                f"unified={'true' if env.get('TF_FORCE_UNIFIED_MEMORY') == 'true' else 'false'} "
                f"triton_gemm={'false' if '--xla_gpu_enable_triton_gemm=false' in flags else 'default'}")
    alloc = env.get("PYTORCH_CUDA_ALLOC_CONF")
    return PLAIN_ALLOC.get(alloc, alloc or "PyTorch default allocator")


def end_class(p):
    """fit, time limit (the driver's failure class time_limit, ceiling_probe.py:20-23 and :491-500), or the status.
    timeout_is_rule5 only marks a unified-memory probe whose limit is the rest of the job (ceiling_probe.py:750)."""
    if p["status"] == "fit":
        return "fit"
    if "time" in (p.get("failure_class") or ""):
        return "time limit"
    return p["status"]


def g4(x):
    return "" if x is None or x == "" else round(float(x), 4)


def load_probes(gpu, mirror, subs):
    """Every probe of every Tier 1 summary under the mirror, and the jobs of other queues that the mirror holds: one
    run folder on fuse holds the H100 and the RTX 4090 queues. A probe folder sits beside its summary file."""
    out, other = [], set()
    for path in sorted(Path(mirror).rglob("summary_*_j*.json")):
        s = json.loads(path.read_text())
        job = str(s["job"])
        if job not in subs:
            other.add(job)
            continue
        sub = subs[job]
        if sub["name"].startswith("g11r"):
            continue
        st = s["settings"]
        for p in s["probes"]:
            pdir = path.parent / Path(p["dir"]).name if p.get("dir") else None
            if pdir is not None and not (pdir / "command.json").is_file():
                raise SystemExit(f"{path}: no {pdir.name}/command.json beside it")
            env = json.loads((pdir / "command.json").read_text())["env"] if pdir else None
            status = json.loads((pdir / "status.json").read_text()) if pdir and (pdir / "status.json").is_file() \
                else {}
            plan = (status.get("compiler_memory") or {}).get("estimated_peak_bytes")
            out.append(dict(
                p, gpu_key=gpu, summary=path, job=job, name=sub["name"], line=sub["line"],
                part=sub["part"],
                label=s["label"], probe_arm=p["arm"], arm=s["arm"], program=s["program"], input=s["input"],
                profile=st.get("profile", ""), samples=st["samples"], passes=st["recycles"] + 1,
                search_steps=st["steps"], phases=tuple(st.get("offload_whole_phases") or ()),
                phases_raw=st.get("offload_whole_phases"), result=s.get("result") or {},
                N=int(p["N"]), steps=int(p["steps"]), variant=p.get("variant") or "", env=env,
                plan_gib=plan / GIB if plan else None, rung=(status.get("mode_prediction") or {}).get("rung") or "",
                device_total=status.get("device_total_gib"), end=end_class(p)))
    return out, other


def configuration(p):
    """The configuration's ID as the records name it, its ``config_id`` and its plain name."""
    if p["arm"] == "S-offload-whole" and p["phases"] == AFTER_TRUNK:
        return AFTER_TRUNK_ID, AFTER_TRUNK_TEXT, p["program"] + " after the trunk"
    return p["arm"], p["arm"], p["program"]


def stage_text(p):
    return (p.get("stage") or "") + (f", phase {p['peak_phase']}" if p.get("peak_phase") else "")


def joined(values, sep=";"):
    return sep.join(dict.fromkeys(str(v) for v in values))


def count(n, noun):
    return f"{n} {noun}{'' if n == 1 else 'es' if noun.endswith('s') else 's'}"


# The H100 time jobs at the largest common length, 5376 tokens: two chained queues, h100_lstar.b1.txt (store mode and
# official AF3) and h100_lstar.b2.txt (the offload forms, store mode and official AF3), one repeat per job
LSTAR = "bv2t-h100-lstar-"
LSTAR_PART = "h100_lstar"   # their queue files hold sbatch lines only, so no part comment names them
# The later jobs of each GPU that tier1_timing.sh runs, by -J prefix: the GPU, the part, the kind, and whether the
# part comes from this table (True) or must match the queue file's part comment (False). The longest prefix that a
# name starts with wins. The A100's part a100_3_timing runs as one chain of a100_timing.txt in five batches, one
# repeat per 1-hour job, and most of its jobs run one cold run. The rest of the second stage runs on fuse:
# fuse_timing holds the time jobs of the H100 and the RTX 4090, and fuse_unified the D5 runs (kind d5) and the
# three-step searches with unified memory (kind search), each cold only with its own sample and step counts.
TIME_KINDS = (
    (LSTAR, "h100", LSTAR_PART, "time", True),
    ("bv2t-h100-", "h100", "fuse_timing", "time", False),
    ("bv2d5-", "h100", "fuse_unified", "d5", False),
    ("bv2u-E-docker-", "h100", "fuse_unified", "search", False),
    ("bv2t-4090-", "rtx4090", "fuse_timing", "time", False),
    ("bv2u-T1E-4090-", "rtx4090", "fuse_unified", "search", False),
    ("bv2t-a100-", "a100", "a100_3_timing", "time", True))
# An RTX 4090 time job beside the H100 search's first length has its own name and run folder (answer 31): its part
# is fuse_timing_shared, from fuse_timing_shared.txt, and its kind shared
SHARED, SHARED_PART = "-shared", "fuse_timing_shared"
LATER_TIME_PARTS = frozenset({k[2] for k in TIME_KINDS} | {SHARED_PART})   # plot_benchmark.py leaves them out
# The link of the card of record, which every busy sample of a time job must reach (job_monitor.sh:106-110)
LINK_OF_RECORD = {"h100": "generation 5 x16", "rtx4090": "generation 4 x16", "a100": "generation 4 x16"}
TIME_TEXT = {LSTAR_PART: "a time job at the largest common length", "a100_3_timing": "an A100 time job of part "
             "a100_3_timing"}
GPU_TEXT = {"h100": "H100", "rtx4090": "RTX 4090", "a100": "A100"}
KIND_TEXT = {"time": "an {gpu} time job of part {part}", "shared": "an {gpu} time job beside the H100 search, part {part}",
             "d5": "a D5 run beyond the card, part {part}", "search": "a length of the {gpu} search with unified "
             "memory, part {part}"}
FIRST_REPEAT = re.compile(r"[=,]TIMING_FIRST_REPEAT=(\d+)\b")   # tier1_timing.sh:118, by default 1
TIMING_ARGS = re.compile(r"/tier1_timing\.sh (\d+) (\d+) (.*)$")   # tier1_timing.sh N REPEATS ID ...
GRES = re.compile(r" --gres=gpu:([^:\s]+):")
ALLOW_SHARED = re.compile(r"[=,]TIMING_ALLOW_SHARED=1\b")   # benchmarks/fuse/tier1_timing.sh:165, a run beside other jobs of ours
# The parts whose runs also take the node log's rule: no other job of ours runs on the node during the run
NODE_RULE_PARTS = ("fuse_timing", SHARED_PART, "fuse_unified")
GRES_GPU = {"H100": "h100", "4090": "rtx4090", "a100": "a100"}   # the --gres types of the queue lines


def time_kind(key, name):
    """(part, kind, part from the table) of a later job of tier1_timing.sh on GPU key (``TIME_KINDS``), or None."""
    hits = [k for k in TIME_KINDS if k[1] == key and name.startswith(k[0])]
    if not hits:
        return None
    _, _, part, kind, fixed = max(hits, key=lambda k: len(k[0]))
    if key == "rtx4090" and kind == "time" and name.endswith(SHARED):
        return SHARED_PART, "shared", False
    return part, kind, fixed


def time_text(key, s):
    """The words of a time job's kind in the reasons of its rows."""
    return TIME_TEXT.get(s["part"]) or KIND_TEXT[s.get("kind", "time")].format(gpu=GPU_TEXT[key], part=s["part"])


def first_repeat(queue, line):
    """The repeat number of a time job: TIMING_FIRST_REPEAT of its sbatch line, by default 1 (tier1_timing.sh:118)."""
    m = FIRST_REPEAT.search(Path(queue).read_text().splitlines()[line - 1])
    return m.group(1) if m else "1"


def line_gpu(key, text):
    """The GPU of a queue line by its --gres type, or None for a line without one."""
    m = GRES.search(text)
    if m is None:
        return None
    if m.group(1) not in GRES_GPU:
        raise SystemExit(f"{key}: a queue line asks for --gres type {m.group(1)}, no GPU of this script: {text[:80]}")
    return GRES_GPU[m.group(1)]


class Gpu:
    """One GPU's mirror, queue, submission record and, for the A100, its sacct listing.

    ``chains`` adds queues of length searches that ran from the same run folder as Slurm chains: pairs of a queue
    file and its chain record of queue_to_chain.sh. Each job keeps its own queue's line and part. Its ``order`` sorts
    the jobs of the Tier 1 queue first, and its ``queue_line`` names the queue file of a chained job, such as
    ``h100_whole_lower.txt:1``, as its line number is not a line of the Tier 1 queue. A chain may also hold the time
    jobs of its GPU (``TIME_KINDS``): on the H100 those at the largest common length and those of the rest of the
    second stage, on the RTX 4090 those of the rest of the second stage, on the A100 those of part a100_3_timing. Each
    takes its part, its kind, the repeat number of its sbatch line (``first_repeat``) and its count of repeats
    (``tier1_timing.sh N REPEATS``, by default 1). One record of fuse may name jobs of the H100 and of the RTX 4090,
    so a chained job whose line asks for another GPU by its --gres type belongs to that GPU, and this GPU leaves it
    and its line out (``line_gpu``)."""

    def __init__(self, key, mirror, queue, submitted, sacct=None, chains=()):
        self.key, self.mirror = key, Path(mirror)
        self.parts = read_parts(queue)
        self.queues = [(Path(queue).name, self.parts, read_submitted(submitted))]
        self.queues += [(Path(q).name, read_parts(q), read_submitted(record, queue=q)) for q, record in chains]
        paths = [queue] + [q for q, _ in chains]
        self.texts = [Path(q).read_text().splitlines() for q in paths]
        for k, (name, parts, subs) in enumerate(self.queues):   # the lines and jobs of another GPU leave a chain
            if k:
                mine = {i for i in parts if line_gpu(key, self.texts[k][i - 1]) in (None, key)}
                self.queues[k] = (name, {i: p for i, p in parts.items() if i in mine},
                                  {j: s for j, s in subs.items() if s["line"] in mine})
        self.subs = {}
        for k, (name, parts, subs) in enumerate(self.queues):
            for job, s in subs.items():
                if job in self.subs:
                    raise SystemExit(f"{key}: job {job} is in two records")
                later = time_kind(key, s["name"])
                timed = later is not None
                if k and not (s["name"].startswith(("bv2a-", "bv2b-") + CHECK_JOBS) or timed):
                    raise SystemExit(f"{key}: job {job} ({s['name']}) of the chained queue {name} is no length search, "
                                     f"no check and no time job of the {key}")
                part = parts.get(s["line"], "")
                if timed and k and not later[2] and part != later[0]:
                    raise SystemExit(f"{key}: job {job} ({s['name']}) of the chained queue {name} is no length search, "
                                     f"no check and no time job of the {key}: its line's part comment names "
                                     f"{part or 'no part'}, not {later[0]}")
                self.subs[job] = dict(s, part=later[0] if timed else part,
                                      order=(k, s["line"]), queue_line=f"{name}:{s['line']}" if k else s["line"])
                if timed:
                    text = self.texts[k][s["line"] - 1]
                    m = TIMING_ARGS.search(text)
                    self.subs[job].update(first_repeat=first_repeat(paths[k], s["line"]), kind=later[1],
                                          repeats=int(m.group(2)) if m else 1, length=m.group(1) if m else "",
                                          ids=m.group(3).split() if m else [], rule_a=key == "rtx4090",
                                          node_rule=later[0] in NODE_RULE_PARTS,
                                          allow_shared=bool(ALLOW_SHARED.search(text)))
        self.excused = {(k, i) for k, q in enumerate(paths) if k
                            for i, text in enumerate(Path(q).read_text().splitlines(), 1)
                            if text.startswith("sbatch") and sbatch_facts(text)[0].startswith("bv2bits")}
        # A chained line of a later part needs no job of its own when a job of this GPU ran it under its -J name or
        # under the name of its other form (X and X-shared, answer 31), or when it is a length of a search, which
        # submits three lengths at most (stop rule 5 of the rest of the second stage)
        names = {s["name"] for s in self.subs.values()}
        for k, (name, parts, subs) in enumerate(self.queues):
            for i in parts if k else ():
                ran = sbatch_facts(self.texts[k][i - 1])[0]
                twin = ran[:-len(SHARED)] if ran.endswith(SHARED) else ran + SHARED
                if ran in names or twin in names or ran.startswith("bv2u-"):
                    self.excused.add((k, i))
        self.sacct = read_sacct(sacct) if sacct else {}
        self.files = index_files(mirror)
        self.probes, self.other_jobs = load_probes(key, mirror, self.subs)
        self.facts = {}

    def file(self, kind, job, ext):
        hits = self.files.get((kind, job, ext), [])
        if len(hits) > 1:
            raise SystemExit(f"{self.key}: {len(hits)} {kind} files of job {job}: {hits}")
        return hits[0] if hits else None

    def fact(self, job):
        if job not in self.facts:
            self.facts[job] = log_facts(self.file("slurm", job, "out"))
        return self.facts[job]

    def provenance(self, jobs, probes):
        """gpu, node, commit, modified_tracked_files and job_end of a row's jobs and probes."""
        mods = [n for job in jobs for c, n in self.fact(job)["commits"]]
        if self.sacct:
            ends = [f"{self.sacct[j]['state']} {self.sacct[j]['exit']}" if j in self.sacct else "not in sacct"
                    for j in jobs]
        else:
            ends = ["driver exit " + joined(self.fact(j)["driver_exits"], ",") if self.fact(j)["driver_exits"]
                    else "no driver exit in the Slurm log" for j in jobs]
        return dict(gpu=joined(p["gpu"] for p in probes), node=joined(p["node"] for p in probes),
                    commit=joined(p["commit"] for p in probes), modified_tracked_files=joined(mods),
                    job_end=joined(ends))


# ---- ceilings --------------------------------------------------------------------------------------------------------

def confirm_text(conf, lf, search, no_confirm, sweep):
    """confirm_200: the 200-step check of the largest fit, or why there is none."""
    if conf is not None:
        if conf["status"] == "fit" and lf is not None and conf["N"] == lf["N"]:
            return "yes"
        text = f"no: {conf['status']}"
        if conf["status"] == "not_run":
            text += f" (driver skip: {conf.get('first_error_line')}; not a time limit)"
        elif lf is None or conf["N"] != lf["N"]:
            text += f" at {conf['N']}, not at the largest fit"
        return text
    if search["search_steps"] == 200:
        return f"n/a: the search itself ran at 200 steps and {search['passes']} passes"
    if lf is None:
        return "no: no fit to confirm"
    if no_confirm:
        return "no: not run (--no-confirm" + (", the part (a) sweep)" if sweep else ")")
    return "no: not run"


def rerun_text(x):
    """The driver's expandable-segments rerun of a default-allocator failure."""
    text = f"{x['N']} {x['status']} with expandable segments"
    if x["allocated_peak_gib"] is not None:
        text += f", {g4(x['allocated_peak_gib'])} / {g4(x['reserved_peak_gib'])} GiB"
    gib = (x["result"].get("first_failure_reserved_not_allocated") or {}).get("gib")
    if gib is not None:
        text += f"; the default allocator's first failure left {g4(gib)} GiB reserved but unallocated"
    return text


def confirm_at(conf, lf):
    if conf is None:
        return "n/a"
    if lf is None or conf["N"] != lf["N"]:
        return f"no: the check ran at {conf['N']}, not at the largest fit {lf['N'] if lf else 'none'}"
    return "yes" if conf["status"] == "fit" else f"no: {conf['status']}"


def search_groups(g):
    """The probes of each length search of the GPU, by label."""
    groups = defaultdict(list)
    for p in g.probes:
        if p["name"].startswith(("bv2a-", "bv2b-")):
            groups[p["label"]].append(p)
    return groups


def check_targets(g, groups):
    """The search that each later check joins, and its slot: ``confirm`` or ``deepmind``.

    A check job (``CHECK_JOBS``) runs one probe at 200 steps, with its own label. Its sample count, trunk passes and
    steps come from its summary. The flags of its Slurm log's driver command and the tokens of its label must agree,
    where they name them. It joins the one search of its GPU with the same configuration, input, feature profile,
    sample count and allocator. At DeepMind's settings (``DEEPMIND``) it takes the slot ``deepmind``. At the search's
    trunk passes it is the search's 200-step check, slot ``confirm``. So is a check at the passes that
    ``OTHER_PASSES`` names for its GPU and configuration, such as the A100's 1-pass checks of recompute mode with the
    offload. Anything else stops the script."""
    keys = defaultdict(list)
    for label, ps in groups.items():
        r = next((p for p in ps if not p["variant"] and p["env"] is not None), None)
        if r is not None:
            keys[(configuration(r)[0], r["input"], r["profile"], r["samples"], allocator(r["env"]))].append(label)
    out = {}
    for job in sorted({p["job"] for p in g.probes if p["name"].startswith(CHECK_JOBS)}, key=int):
        ps = [p for p in g.probes if p["job"] == job]
        p = ps[0]
        if len(ps) != 1 or p["variant"] or p["steps"] != 200 or p["search_steps"] != 200:
            raise SystemExit(f"{g.key} job {job} ({p['name']}): a check needs one probe at 200 steps, not "
                             + ", ".join(f"{x['N']} at {x['steps']} steps ({x['variant'] or 'no variant'}, "
                                         f"{x['status']})" for x in ps))
        summary = json.loads(p["summary"].read_text())["settings"]
        for key in ("samples", "recycles", "steps"):   # the driver's flag and label token of each setting
            given = [m.group(1) for c in g.fact(job)["commands"] for m in [re.search(rf"--{key} (\d+)\b", c)] if m]
            given += re.findall(rf"-{key}(\d+)(?:-|$)", p["label"])
            if any(int(v) != summary[key] for v in given):
                raise SystemExit(f"{g.key} job {job} ({p['name']}): its summary sets {key} {summary[key]}, but its "
                                 f"Slurm log or its label {p['label']} gives {', '.join(given)}")
        env = p["env"]
        if env is None:   # a check that the driver did not start (ceiling_probe.py:728,741-744) has no command.json
            env = p.get("memory_env") or {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True" if re.search(
                r"-expandable(?:-|$)", p["label"]) else "expandable_segments:False"}
        key = (configuration(p)[0], p["input"], p["profile"], p["samples"], allocator(env))
        if len(keys.get(key, [])) != 1:
            raise SystemExit(f"{g.key} job {job} ({p['name']}): {len(keys.get(key, []))} searches of {key} to join")
        label = keys[key][0]
        passes = next(x["passes"] for x in groups[label] if not x["variant"])
        slot = "deepmind" if (p["samples"], p["passes"], p["steps"]) == DEEPMIND else "confirm" if (
            p["passes"] == passes or (g.key, configuration(p)[0], p["passes"]) in OTHER_PASSES) else None
        if slot is None:
            raise SystemExit(f"{g.key} job {job} ({p['name']}): a check at {p['samples']} samples, {p['passes']} "
                             f"passes and 200 steps is neither at DeepMind's settings nor at the passes of {label}")
        out[job] = (label, slot, p)
    return out


def deepmind_text(d, lf, r0):
    """deepmind_check: the check of the largest fit at DeepMind's settings, or why there is none."""
    if d is None:
        return ("n/a: the search itself ran at DeepMind's settings" if (r0["samples"], r0["passes"],
                                                                         r0["search_steps"]) == DEEPMIND else "not run")
    if d["status"] == "not_run":
        return f"no: not_run (driver skip: {d.get('first_error_line')}; not a time limit)"
    if lf is None or d["N"] != lf["N"]:
        return f"no: the check ran at {d['N']}, not at the largest fit {lf['N'] if lf else 'none'}"
    return "yes" if d["end"] == "fit" else f"no: {STATUS_TEXT.get(d['end'], d['end'])}"


def ceiling_rows(g):
    groups = search_groups(g)
    joins = defaultdict(list)   # each search's later checks, by job
    for job, (label, slot, p) in check_targets(g, groups).items():
        joins[label].append((slot, p))
    rows = []
    for label, ps in groups.items():
        search = sorted((p for p in ps if not p["variant"]), key=lambda p: p["N"])
        confirm = [p for p in ps if p["variant"] == "200steps"]
        later = [p for slot, p in joins[label] if slot == "confirm"]   # by job, as deep: the last one is the check
        deep = [p for slot, p in joins[label] if slot == "deepmind"]   # by job, so the last one gives the verdict
        if later and confirm:
            raise SystemExit(f"{g.key} {label}: {len(confirm)} 200-step checks of its own and the later checks of jobs "
                             f"{', '.join(p['job'] for p in later)}")
        rerun = [p for p in ps if p["variant"] == "expandable"]
        if not search or len(search) + len(confirm) + len(rerun) != len(ps) or len(confirm) > 1:
            raise SystemExit(f"{g.key} {label}: {len(search)} search probes, {len(confirm)} checks, "
                             f"{len(rerun)} reruns of {len(ps)}")
        keys = {(p["arm"], p["program"], p["input"], p["profile"], p["samples"], p["passes"], p["search_steps"],
                 p["phases"]) for p in ps}
        allocs = {allocator(p["env"]) for p in search if p["env"] is not None}
        if len(keys) != 1 or len(allocs) != 1 or any(p["steps"] != p["search_steps"] for p in search):
            raise SystemExit(f"{g.key} {label}: one label with several settings {keys} or allocators {allocs}")
        r0 = search[0]
        is_xla = official(r0["env"])
        jobs = sorted({p["job"] for p in search + rerun}, key=int)
        conf = confirm[0] if confirm else later[-1] if later else None
        all_jobs = (jobs + [p["job"] for p in later[:-1]] + ([conf["job"]] if conf and conf["job"] not in jobs else [])
                    + [p["job"] for p in deep])
        checks = later + deep
        ran = conf is not None and conf["status"] != "not_run"   # a check that the driver skipped is no time limit
        # The time counters read the search's own jobs and probes and the check that fills confirm_*. A check at
        # DeepMind's settings and an earlier check of a rerun keep their verdicts in deepmind_check and the notes.
        time_jobs = jobs + ([conf["job"]] if ran and conf["job"] not in jobs else [])
        fits = [p for p in search if p["status"] == "fit"]
        fails = [p for p in search if p["status"] != "fit"]
        lf = max(fits, key=lambda p: p["N"]) if fits else None
        sf = min((p for p in fails if lf is None or p["N"] > lf["N"]), key=lambda p: p["N"], default=None)
        mono = "yes" if not fits or not fails or max(p["N"] for p in fits) < min(p["N"] for p in fails) else "NO"
        closed = bool(lf and sf)
        no_confirm = any("--no-confirm" in c.split() for j in jobs for c in g.fact(j)["commands"])
        sweep = all(g.subs[j]["name"].startswith("bv2a-") for j in jobs)
        conf_id, config_id, plain = configuration(r0)
        notes = [f"width {sf['N'] - lf['N']}" if closed else "no closed bracket", f"monotone {mono}",
                 f"{count(len(search), 'probe')} in {count(len(jobs), 'job')} on "
                 f"{count(len({p['pci_bus'] for p in search}), 'card')}"]
        for x in later[:-1]:
            notes.append(f"an earlier 200-step check from job {x['job']} ({x['name']}): "
                         f"{STATUS_TEXT.get(x['end'], x['end'])} at {x['N']}")
        if later:
            notes.append(f"200-step check from job {conf['job']} ({conf['name']}, a later check at "
                         f"{count(conf['samples'], 'sample')}, {count(conf['passes'], 'pass')} and 200 steps), "
                         "joined here")
            if conf["passes"] != r0["passes"]:
                why = OTHER_PASSES[g.key, conf_id, conf["passes"]]
                notes.append(f"the check runs {count(conf['passes'], 'pass')}, not the "
                             f"{count(r0['passes'], 'pass')} of the search: {why}")
        elif conf and conf["job"] not in jobs:
            notes.append(f"200-step check from job {conf['job']} ({conf['name']}, --known-fit and --known-fail), "
                         "joined here")
        for i, d in enumerate(deep):
            notes.append(f"{'check' if i == len(deep) - 1 else 'an earlier check'} at DeepMind's settings from job "
                         f"{d['job']} ({d['name']}): {STATUS_TEXT.get(d['end'], d['end'])} at {d['N']}")
        if r0["search_steps"] == 200:
            notes.append(f"search at DeepMind's settings: {r0['samples']} samples, {r0['passes']} passes, 200 steps")
        if fails and not fits:
            notes.append("no fit: every probed length failed, so the ceiling lies below the smallest failure")
        if is_xla:
            notes.append("first counter is XLA's in-use peak, second XLA's pool; no ratio to a PyTorch counter")
            if lf and abs(lf["allocated_peak_gib"] - lf["reserved_peak_gib"]) < 1e-6:
                notes.append(f"at {lf['N']} the in-use peak equals the pool")
        rungs = defaultdict(list)
        if r0["arm"] == "S-auto":
            for p in search:
                rungs[p["rung"] or "unknown"].append(str(p["N"]))
        row = dict(
            kind="ceiling", part=g.subs[jobs[0]]["part"],
            queue_line=joined(g.subs[j]["queue_line"] for j in jobs), job=joined(jobs), label=label, configuration=conf_id,
            config_id=config_id, plain_name=plain, input=r0["input"], feature_profile=r0["profile"],
            samples=r0["samples"], trunk_passes=r0["passes"], steps=r0["search_steps"], allocator=allocs.pop(),
            counter_first=COUNTERS[is_xla][0], counter_second=COUNTERS[is_xla][1],
            gpu_buses=" ".join(sorted({p["pci_bus"] for p in ps if p["job"] in jobs})),
            largest_fit=lf["N"] if lf else "", smallest_failure=sf["N"] if sf else "",
            bracket_text=f"[{lf['N']}, {sf['N']})" if closed else (
                f"fit at {lf['N']}, no failure: lower bound" if lf else f"failure at {sf['N']}, no fit: upper bound"),
            bracket_kind="closed" if closed else ("lower bound only" if lf else "upper bound only"),
            lower_bound_only="yes" if lf and not sf else "no", upper_bound_only="yes" if sf and not lf else "no",
            failure_class=("time limit" if sf["end"] == "time limit" else sf.get("failure_class") or "") if sf else "",
            failure_stage=stage_text(sf) if sf else "",
            failure_detail=failed_allocation(sf.get("first_error_line")) if sf else "",
            time_limit_ends=sum(p["end"] == "time limit" for p in ps + later[-1:]),
            slurm_time_limit_markers=sum(g.fact(j)["time_marks"] for j in time_jobs),
            probes_20=len(search), n_probes_fit=len(fits), n_probes_fail=len(fails), monotone=mono,
            first_counter_largest_fit_gib=g4(lf["allocated_peak_gib"]) if lf else "",
            second_counter_largest_fit_gib=g4(lf["reserved_peak_gib"]) if lf else "",
            first_counter_at_failure_gib=g4(sf["allocated_peak_gib"]) if sf else "",
            second_counter_at_failure_gib=g4(sf["reserved_peak_gib"]) if sf else "",
            confirm_200=confirm_text(conf, lf, r0, no_confirm, sweep),
            confirm_N=conf["N"] if conf else "", confirm_steps=conf["steps"] if conf else "",
            confirm_trunk_passes=conf["passes"] if conf else "", confirm_samples=conf["samples"] if conf else "",
            confirm_status=conf["status"] if conf else "",
            confirm_first_counter_gib=g4(conf["allocated_peak_gib"]) if conf else "",
            confirm_second_counter_gib=g4(conf["reserved_peak_gib"]) if conf else "",
            confirm_at_largest_fit=confirm_at(conf, lf), confirm_job=conf["job"] if conf else "",
            confirm_pci_bus=conf["pci_bus"] if conf else "", deepmind_check=deepmind_text(deep[-1] if deep else None,
                                                                                       lf, r0),
            deepmind_check_job=deep[-1]["job"] if deep else "", probed_lengths=joined(p["N"] for p in search),
            peak_phase_at_largest_fit=(lf.get("peak_phase") or "") if lf else "",
            xla_plan_at_largest_fit_gib=g4(lf["plan_gib"]) if lf and is_xla else "",
            xla_plan_at_smallest_failure_gib=g4(sf["plan_gib"]) if sf and is_xla else "",
            auto_rungs="; ".join(f"{k} at {','.join(v)}" for k, v in rungs.items()),
            expandable_rerun="; ".join(rerun_text(x) for x in rerun), **g.provenance(all_jobs, ps + checks),
            notes="; ".join(notes))
        rows.append((g.subs[jobs[0]]["order"], row))
    return [row for _, row in sorted(rows, key=lambda x: (x[0], x[1]["label"]))]


# ---- probes ----------------------------------------------------------------------------------------------------------

def probe_rows(g):
    """One row per probe that ran in a length-search job, in the order of the ceiling rows: by the queue line of the
    search's first job, then the label, the variant, the length and the job."""
    ran = [p for p in g.probes if p["name"].startswith(("bv2a-", "bv2b-")) and p["status"] != "not_run"]
    first = {}   # the label's first job: its search and rerun jobs, as ceiling_rows joins them
    for p in ran:
        if p["variant"] != "200steps":
            first[p["label"]] = min(first.get(p["label"], p["job"]), p["job"], key=int)
    target = {}   # a later check sorts under the search that it joins
    for job, (label, slot, p) in check_targets(g, search_groups(g)).items():
        if p["status"] != "not_run":   # a check that the driver did not start ran nothing
            ran.append(dict(p, variant="check"))
        target[job] = label
    rows = []
    for p in sorted(ran, key=lambda p: (g.subs[first[target.get(p["job"], p["label"])]]["order"],
                                         target.get(p["job"], p["label"]), VARIANT_ORDER[p["variant"]], p["N"],
                                         int(p["job"]))):
        if p["env"] is None:
            raise SystemExit(f"{g.key} job {p['job']} {p['label']}: a probe at {p['N']} ran without a command.json")
        fit, xla = p["status"] == "fit", official(p["env"])
        rows.append(dict(
            gpu=p["gpu"], configuration=configuration(p)[0], label=p["label"], variant=p["variant"],
            input=p["input"], feature_profile=p["profile"], samples=p["samples"], trunk_passes=p["passes"],
            steps=p["steps"], allocator=allocator(p["env"]), N=p["N"], status=STATUS_TEXT.get(p["end"], p["end"]),
            failure_class="" if fit else p.get("failure_class") or "",
            failure_detail="" if fit else failed_allocation(p.get("first_error_line")),
            peak_phase=p.get("peak_phase") or "",
            pytorch_allocated_peak_gib="" if xla else g4(p["allocated_peak_gib"]),
            pytorch_reserved_peak_gib="" if xla else g4(p["reserved_peak_gib"]),
            xla_in_use_peak_gib=g4(p["allocated_peak_gib"]) if xla else "",
            xla_pool_gib=g4(p["reserved_peak_gib"]) if xla else "", xla_plan_gib=g4(p["plan_gib"]) if xla else "",
            device_total_gib=g4(p["device_total"]), rung=p["rung"], job=p["job"], pci_bus=p["pci_bus"],
            node=p["node"], commit=p["commit"],
            modified_tracked_files=joined(n for _, n in g.fact(p["job"])["commits"])))
    return rows


# ---- peak checks -----------------------------------------------------------------------------------------------------

def peak_kind(part):
    return (f"D1 peak check ({part})" if part.endswith("_peak") else
            f"part (e) peak check ({part})" if "_whole_" in part else f"peak check ({part})")


def peak_rows(g):
    peaks = [p for p in g.probes if p["name"].startswith("bv2p-")]
    for p in peaks:
        if p["variant"] or p["status"] == "not_run":
            raise SystemExit(f"{g.key} job {p['job']} {p['label']}: a peak check with variant {p['variant']!r} "
                             f"and status {p['status']}")
    rows = []
    for p in sorted(peaks, key=lambda p: (p["line"], p["arm"], p["phases"], p["input"] == "synthetic", p["label"])):
        fit = p["status"] == "fit"
        is_xla = official(p["env"])
        conf_id, config_id, plain = configuration(p)
        mates = [x for x in peaks if x is not p and x["input"] == "synthetic" and p["input"] != "synthetic"
                 and (x["arm"], x["phases"], x["samples"], x["passes"], x["steps"], x["N"]) ==
                 (p["arm"], p["phases"], p["samples"], p["passes"], p["steps"], p["N"])]
        mates.sort(key=lambda x: (x["job"] != p["job"], int(x["job"])))
        mate = mates[0] if mates else None
        same = ""
        if mate:
            same = ("not recorded" if not (p.get("peak_phase") or mate.get("peak_phase")) else
                    "yes" if p.get("peak_phase") == mate.get("peak_phase") else "no")
        what = "fit" if fit else {"oom": "out of memory"}.get(p["status"], p["end"])
        notes = [f"{peak_kind(p['part'])}: {p['samples']} samples, {p['passes']} passes, {p['steps']} steps, cold, "
                 "at the complex's bucket; one probe at one length is not a bracket"]
        if mate:
            notes.append(f"beside the synthetic chain at {mate['N']} (job {mate['job']})")
        if is_xla:
            notes.append("first counter is XLA's in-use peak, second XLA's pool; no ratio to a PyTorch counter")
        rows.append(dict(
            kind="peak_check", part=p["part"], queue_line=p["line"], job=p["job"], label=p["label"],
            configuration=conf_id, config_id=config_id, plain_name=plain, input=p["input"],
            feature_profile=p["profile"], samples=p["samples"], trunk_passes=p["passes"], steps=p["search_steps"],
            allocator=allocator(p["env"]), counter_first=COUNTERS[is_xla][0], counter_second=COUNTERS[is_xla][1],
            gpu_buses=p["pci_bus"], largest_fit=p["N"] if fit else "", smallest_failure="" if fit else p["N"],
            bracket_text=f"{what} at {p['N']} (one peak-check probe, not a bracket)", bracket_kind="not a bracket",
            lower_bound_only="n/a", upper_bound_only="n/a",
            failure_class="" if fit else ("time limit" if p["end"] == "time limit" else p.get("failure_class") or ""),
            failure_stage="" if fit else stage_text(p),
            failure_detail="" if fit else failed_allocation(p.get("first_error_line")),
            time_limit_ends=int(p["end"] == "time limit"), slurm_time_limit_markers=g.fact(p["job"])["time_marks"],
            probes_20=1, n_probes_fit=int(fit), n_probes_fail=int(not fit), monotone="n/a",
            first_counter_largest_fit_gib=g4(p["allocated_peak_gib"]) if fit else "",
            second_counter_largest_fit_gib=g4(p["reserved_peak_gib"]) if fit else "",
            first_counter_at_failure_gib="" if fit else g4(p["allocated_peak_gib"]),
            second_counter_at_failure_gib="" if fit else g4(p["reserved_peak_gib"]),
            confirm_200="not part of a peak check", confirm_N="", confirm_steps="", confirm_trunk_passes="",
            confirm_samples="", confirm_status="", confirm_first_counter_gib="", confirm_second_counter_gib="",
            confirm_at_largest_fit="n/a", peak_phase=p.get("peak_phase") or "",
            xla_plan_gib=g4(p["plan_gib"]) if is_xla else "", batch_sha256=p.get("batch_sha256") or "",
            synthetic_job=mate["job"] if mate else "",
            complex_minus_synthetic_first_gib=(
                g4(p["allocated_peak_gib"] - mate["allocated_peak_gib"]) if mate and p["allocated_peak_gib"] is not None
                and mate["allocated_peak_gib"] is not None else ""),
            same_peak_phase=same, **g.provenance([p["job"]], [p]), notes="; ".join(notes)))
    return rows


# ---- timing rows -----------------------------------------------------------------------------------------------------

def collector_rows(mirror, rule_a=frozenset()):
    """tier1_queues.py collect on the mirror: its rows by job, input, length, probe label and repeat. The jobs of
    ``rule_a`` count a sample at P2 with 50% use or more as busy (``tier1_queues.rule_a_counts``)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "collect.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            TQ.collect(argparse.Namespace(root=str(mirror), out=str(out), rule_a=set(rule_a)))
        rows = {}
        for path in (out, out.with_name("collect_rejected.csv")):
            for r in csv.DictReader(open(path, newline="")):
                key = (r["job"], r["input"], r["N"], r["arm"], r["repeat"])
                if key in rows:
                    raise SystemExit(f"two collector rows of {key}")
                rows[key] = r
    return rows


def is_busy(r, p2=False):
    """A busy sample: P0 at 50% use or more, as the stage's link lines count it. Under rule A, which ``p2`` turns
    on for the RTX 4090's jobs of the second stage, a sample at P2 at 50% use or more is busy too."""
    return r["pstate"].strip() in (("P0", "P2") if p2 else ("P0",)) and float(r["utilization.gpu"]) >= 50


def span(values, prefix=""):
    return f"{prefix}{min(values)}-{prefix}{max(values)}" if values else ""


def isolation_lines(troot):
    out = []
    for log in sorted(troot.glob("rep*/isolation.log")):
        for line in log.read_text(errors="replace").splitlines():
            m = ISOLATION.match(line)
            if m:
                out.append(dict(repeat=log.parent.name[3:], job=m.group(2), args=m.group(3) + " ",
                                user=m.group(4), node=m.group(5), others=m.group(6).strip().rstrip(";")))
    return out


def other_users(node_log):
    """The other users with a running job on the node at any sample of the job's node log."""
    if node_log is None:
        return "no node log"
    users = sorted({ln.split()[1] for ln in node_log.read_text(errors="replace").splitlines()
                    if re.match(r"^\d+ \S+ \S+ RUNNING", ln) and ln.split()[1] != USER})
    return ", ".join(users) if users else "none"


def timing_rows(g):
    """One row per timed run of a peak check (``bv2p-*``) or of a time job of its GPU (``TIME_KINDS``).

    A time job runs one repeat of decision rule 5 at 5 samples, 11 trunk passes and 200 steps. With TIMING_RUNS=both
    one process folds twice, so its one row gives the cold run in ``cold_s`` and the warm run in ``execute_s``
    (ceiling_probe.py:1285-1301). With TIMING_RUNS=cold it folds once and the row has no warm run: ``cold_s`` is the
    run, and ``execute_s`` the driver's execution, which for official AF3 leaves out the compilation. Its ``repeat``
    is its TIMING_FIRST_REPEAT, or one of the REPEATS that follow it, and a run of another repeat stops the script.
    Its row takes the rules of a peak check.
    The link that its link line expects must also be the card of record's (``LINK_OF_RECORD``), as
    af3_complex_time.py:75-77 asks for the H100. Where sacct lists the jobs, as on ja, the job must also end
    COMPLETED 0:0. On fuse, which keeps no sacct, a job of the rest of the second stage (``NODE_RULE_PARTS``) must
    not end with exit 3, 4, 6 or 69 by its Slurm log, and it must have ended (``stopped_early``). Such a job other
    than a length of a search must also be the latest job of its -J name (``ran_again``), as for the later checks,
    the guard and ``search_rows``. ``queue_line`` names a chained job's queue file."""
    collected = collector_rows(g.mirror, {j for j, s in g.subs.items() if s.get("rule_a")})
    rows, driver = [], TQ.load_driver(REPO)   # the driver gives each configuration's own phases (TQ.own_phases)
    for tsv in sorted(g.mirror.rglob("runs_*.tsv")):
        job, troot = tsv.stem.split("_", 1)[1], tsv.parent
        if job not in g.subs:   # a job of the other queue of a shared run folder
            continue
        s = g.subs[job]
        lstar = "first_repeat" in s   # a time job of the GPU (TIME_KINDS)
        if not (s["name"].startswith("bv2p-") or lstar):   # another job kind: counted in main()
            continue
        first, repeats = int(s.get("first_repeat", 1)), s.get("repeats", 1)
        end = ""   # a time job that sacct lists must end COMPLETED 0:0
        if lstar and g.sacct:
            acct = g.sacct.get(job)
            end = ("the job is not in sacct" if acct is None else "" if (acct["state"], acct["exit"]) == (
                "COMPLETED", "0:0") else f"sacct gives the job {acct['state']} {acct['exit']}, not COMPLETED 0:0")
        elif lstar and s.get("node_rule"):
            end = stopped_early(g, job)
            if not end and s.get("kind") != "search" and ran_again(g, job):   # the latest job gives the rows
                end = f"its line ran again as job {ran_again(g, job)}, which gives the rows"
        mon = g.file("gpu", job, "csv")
        samples = list(csv.DictReader(open(mon, newline=""), skipinitialspace=True)) if mon else []
        iso = isolation_lines(troot)
        users = other_users(g.file("node", job, "log"))
        blocks = node_blocks(g.file("node", job, "log")) if s.get("node_rule") else []
        shared, allowed = s.get("kind") == "shared", s.get("allowed_others", set())
        for run in csv.DictReader(open(tsv, newline=""), delimiter="\t"):
            if lstar and not first <= int(run["repeat"]) < first + repeats:
                raise SystemExit(f"{tsv}: run {run['id']} is repeat {run['repeat']}, but the sbatch line of job {job} "
                                 f"sets TIMING_FIRST_REPEAT={s['first_repeat']}"
                                 + (f" and {repeats} repeats" if repeats > 1 else ""))
            rep = troot / f"rep{run['repeat']}"
            recs = [p for p in g.probes if p["job"] == job and p["summary"].parent.parent == rep
                    and p["arm"] == run["id"] and p["input"] == run["input"] and str(p["N"]) == run["N"]
                    and TQ.same_phases(run.get("phases"), p["phases_raw"], TQ.own_phases(driver, run["id"]))]
            if len(recs) != 1:
                raise SystemExit(f"{tsv}: run {run['id']} {run['input']} {run['N']} has {len(recs)} probe records")
            p = recs[0]
            c = collected.get((job, run["input"], run["N"], p["probe_arm"], run["repeat"]))
            if c is None:
                raise SystemExit(f"{tsv}: the collector gave no row of run {run['id']} {run['input']} {run['N']}")
            win = samples[int(run["samples_from"]):int(run["samples_to"])]   # job_monitor.sh's rows (from, to]
            link = TQ.LINK_RE.search(run.get("link", ""))
            gen, width = (link.group(3), link.group(4)) if link else ("", "")
            known = gen.isdigit() and width.isdigit()
            rule_a = s.get("rule_a", False)

            def below(busy):
                return [r for r in busy if not known or int(r["pcie.link.gen.current"]) < int(gen)
                        or int(r["pcie.link.width.current"]) < int(width)]
            p0 = [r for r in win if is_busy(r)]   # the link line counts P0 only, or P0 to P2 (job_monitor.sh:128)
            p2 = p0 + [r for r in win if r["pstate"].strip() in ("P1", "P2") and float(r["utilization.gpu"]) >= 50]
            if link and tuple(map(int, link.group(1, 2, 5))) not in {(len(win), len(b), len(below(b))) for b in (p0, p2)}:
                raise SystemExit(f"{tsv}: run {run['id']} {run['input']}: the link line {run['link']!r} and the "
                                 f"{len(win)} monitor samples disagree")
            busy = [r for r in win if is_busy(r, rule_a)]
            low = below(busy)
            loaded = [r for r in win if float(r["utilization.gpu"]) >= 50]
            card = CARD[g.key]
            buses = sorted({r["pci.bus_id"] for r in win})
            on_card = "no pin" if card is None else (
                "yes" if buses and all(b.lower().endswith(card.lower()) for b in buses) else "no")
            mine = [x for x in iso if x["job"] == job and x["repeat"] == run["repeat"]
                    and x["args"].startswith(f"{run['id']} --lengths {run['N']} ")
                    and (f"--input-name {run['input']} " in x["args"] if run["input"] != "synthetic"
                         else "--input-name " not in x["args"])
                    and (f"--offload-whole-phases {run['phases'].replace('.', ',')} " in x["args"]   # old spelling, kept for the check across the rename
                         if run.get("phases") else "--offload-whole-phases " not in x["args"])]   # old spelling, kept for the check across the rename
            expected = f"generation {gen} x{width}" if known else ""
            off_link = lstar and expected != LINK_OF_RECORD[g.key]   # a time job's card must expect its own link
            link_ok = bool(busy) and known and not low and on_card != "no" and not off_link
            timed = c["status"] == "fit" and run["exit"] == "0"
            reasons = []
            if not timed and p["end"] == "time limit":   # as its status says
                reasons.append(f"no time: the run reached its time limit after {p.get('wall_s')} s, a lower bound")
            elif not timed:
                reasons.append(f"no time: the run ended {c['status']} with exit {run['exit']}")
            if c["accepted"] != "yes":
                reasons.append(f"the collector rejected it: {c['reason']}")
            if not busy:
                reasons.append(f"no busy sample ({'P0 or P2' if rule_a else 'P0'} at 50% use or more); "
                               f"{len(loaded)} loaded samples at "
                               f"{' '.join(sorted({r['pstate'].strip() for r in loaded})) or 'none'}")
            elif low:
                reasons.append(f"{len(low)} busy samples below the expected link, generation {gen} x{width}")
            if off_link:
                reasons.append(f"the run expected {expected or 'no link'}, not {LINK_OF_RECORD[g.key]}")
            if on_card == "no":
                reasons.append(f"ran on bus {' '.join(buses)}, not on the card of record {card}")
            others = [o.strip() for x in mine for o in x["others"].split(";") if o.strip()]
            seen = [o for o in run_jobs(blocks, run, job) if o not in others]   # the node log's other jobs of ours
            beside = [o for o in others + seen if shared and o.split()[0] in allowed]
            alone_ok = not (others or seen) or shared and not [o for o in others + seen if o not in beside]
            if shared and not s.get("allow_shared"):
                alone_ok = False
                reasons.append("its line does not set TIMING_ALLOW_SHARED=1")
            if shared and (others or seen) and not alone_ok:
                reasons.append("another job of ours: " + "; ".join(o for o in others + seen if o not in beside))
            elif mine and not shared:
                reasons.append(f"other jobs of ours ran on {mine[0]['node']}: {mine[0]['others']}")
            if seen and not shared:
                reasons.append(f"other jobs of ours ran on the node during the run (node log): {'; '.join(seen)}")
            if end:
                reasons.append(end)
            if not reasons:
                reasons.append(f"{len(busy)} busy samples, all at generation {gen} x{width}"
                               + (f" on bus {buses[0]}" if card else ""))
            if beside and alone_ok:
                reasons.append(f"beside {'; '.join(beside)}, the H100 search's length that the overlap record names")
            if lstar:
                reasons.append(f"{time_text(g.key, s)}: repeat {run['repeat']}, "
                               + ("cold and warm in one process" if run["kind"] == "both" else f"one {run['kind']} run")
                               + f" at {count(p['samples'], 'sample')}, {p['passes']} passes and {p['steps']} steps")
            else:
                reasons.append(f"a peak check: one {run['kind']} run at {p['samples']} samples, {p['passes']} passes "
                               f"and {p['steps']} steps, so no speed claim")
            rows.append((g.subs[job]["order"], dict(
                gpu=p["gpu"], job=job, queue_line=g.subs[job]["queue_line"], part=p["part"], run_id=run["id"],
                configuration=configuration(p)[0], input=run["input"], N=run["N"], repeat=run["repeat"],
                run_kind=run["kind"], samples=p["samples"], trunk_passes=p["passes"], steps=p["steps"],
                run_exit=run["exit"], status="time limit" if p["end"] == "time limit" else c["status"],   # end_class
                compile_s=c["compile s"], execute_s=c["execute s"], cold_s=c["cold s"], link_text=run["link"],
                expected_link=expected,
                window_samples=len(win), busy_samples=len(busy),
                busy_gen=span([int(r["pcie.link.gen.current"]) for r in busy]),
                busy_width=span([int(r["pcie.link.width.current"]) for r in busy], "x"), busy_below_link=len(low),
                loaded_samples=len(loaded),
                loaded_pstates=" ".join(f"{s}:{sum(r['pstate'].strip() == s for r in loaded)}"
                                        for s in sorted({r["pstate"].strip() for r in loaded})),
                loaded_gen=span([int(r["pcie.link.gen.current"]) for r in loaded]),
                loaded_width=span([int(r["pcie.link.width.current"]) for r in loaded], "x"),
                card_of_record=card or "", on_card_of_record=on_card,
                other_jobs_of_ours=("; ".join(others + [f"{o} (node log)" for o in seen]) or "none") if
                s.get("node_rule") else mine[0]["others"] if mine else "none", other_users_on_node=users,
                collector_accepted=c["accepted"], collector_reason=c["reason"],
                link_accepted="yes" if link_ok else "no",
                accepted="yes" if timed and link_ok and c["accepted"] == "yes" and (
                    alone_ok if s.get("node_rule") else not mine) and not end else "no",
                reasons=" | ".join(reasons), pci_bus=" ".join(buses) or p["pci_bus"], gpu_uuid=p["gpu_uuid"],
                **run_peaks(p), **{k: v for k, v in g.provenance([job], [p]).items() if k != "gpu"},
                **run_phases(p), **ran_bucket(p), **run_progress(p), **run_input(p))))
    # by the job's queue and line, which for the Tier 1 queue is its line number, then by the repeat and the run
    rows.sort(key=lambda x: (x[0], int(x[1]["repeat"]), x[1]["run_id"], x[1]["input"] == "synthetic", x[1]["input"]))
    return [row for _, row in rows]


# ---- main ------------------------------------------------------------------------------------------------------------

def write(path, columns, rows):
    """Write ``rows`` under the configuration IDs of the offload list."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run"))
    import configuration_ids  # benchmarks/run/configuration_ids.py: the records keep their old IDs

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(configuration_ids.map_rows(rows))


def rerun_kind(g, s):
    """A job kind of a later queue that may stop early and run again under its -J name: a check or a time job."""
    return s["order"][0] > 0 and (s["name"].startswith(CHECK_JOBS) or "first_repeat" in s)


def ran_again(g, job):
    """The latest later job of the GPU with the same -J name, when the job's kind may run again (``rerun_kind``)."""
    s = g.subs[job]
    if not rerun_kind(g, s):
        return None
    return max((x for x, t in g.subs.items() if t["name"] == s["name"] and int(x) > int(job)), key=int, default=None)


def coverage(g):
    """Each Tier 1 sbatch line has one submitted job, and each job other than a bit check has a record.

    A bit check of a later queue needs no job, as no chain holds one, and nor does a line of a later queue that ``Gpu``
    excuses: one that a job ran under its -J name or its other form, or a length of a search. A job of a later queue
    that stopped early, with no record, without COMPLETED 0:0 in sacct or, on fuse, with an end of its Slurm log that
    gives no record (``stopped_early``), is no problem when a later job of its GPU ran again under its -J name
    (``rerun_kind``): the notes name it. The rows of such a job stay unaccepted where sacct or the Slurm log gives its
    end (``timing_rows``). A fuse time job that ended, other than a length of a search, and ran again gets a note too,
    as the latest job gives the rows. A length of a search that stopped early is ``search_rows``' problem. Nor is a
    length of a search without a record or a Slurm log above a length of its search that ended with exit 7 or at its
    time limit: Slurm cancelled it, as it waits for the length before it with afterok (``search_cancelled``)."""
    tier1 = {j: s for j, s in g.subs.items() if not s["name"].startswith("g11r")}
    probed = {p["job"] for p in g.probes}
    missing = sorted(j for j, s in tier1.items() if not s["name"].startswith("bv2bits") and j not in probed)
    problems = [f"sbatch line {i}{'' if k == 0 else ' of ' + name} has no submitted job"
                for k, (name, parts, subs) in enumerate(g.queues)
                for i in sorted(set(parts) - {s["line"] for s in subs.values()}) if (k, i) not in g.excused]
    ended = [j for j in tier1 if g.sacct and (j not in g.sacct or (g.sacct[j]["state"], g.sacct[j]["exit"]) != (
        "COMPLETED", "0:0"))]
    # a fuse time job by its Slurm log; search_rows names a length of a search, and a job without a record is missing
    stopped = {j: stopped_early(g, j) for j, s in tier1.items() if s.get("node_rule") and "first_repeat" in s
               and s.get("kind") != "search" and j not in missing}
    done = {j for j, x in stopped.items() if not x}   # it ended, as the part expects
    stopped = {j: x for j, x in stopped.items() if x}
    again = {j: ran_again(g, j) for j in set(missing) | set(ended) | set(stopped) | done}
    notes = [f"job {j} ({tier1[j]['name']}) " + (f"ended {end_words(log_end(g, j))}" if j in done else "stopped early")
             + f" and ran again as job {again[j]}" + (", which gives the rows" if j in done else "")
             for j in sorted(again, key=int) if again[j]]
    cancelled = {j: no_record_why(g, j) for j in missing if not again.get(j)}   # a search or the card guard
    notes += [f"job {j} ({tier1[j]['name']}) has no probe record: {cancelled[j]}" for j in sorted(missing, key=int)
              if cancelled.get(j)]
    problems += [f"job {j} ({tier1[j]['name']}) has no probe record" for j in missing
                 if not again.get(j) and not cancelled.get(j)]
    problems += [f"job {j}: sacct {g.sacct[j]['state']} {g.sacct[j]['exit']}" if j in g.sacct else
                 f"job {j}: not in sacct" for j in ended if not again.get(j)]
    problems += [f"job {j} ({tier1[j]['name']}): {stopped[j]}" for j in sorted(stopped, key=int) if not again.get(j)]
    return len(tier1), problems, notes, {j for j, x in again.items() if x}


def unjoined_time_probes(g, timing, noted):
    """The probes of time jobs that no row of runs_<job>.tsv joins: Slurm stopped the run before tier1_timing.sh wrote
    its line (benchmarks/fuse/tier1_timing.sh:201-203), so the run would drop out unseen. Such a probe of a job that ran again under
    its -J name (``ran_again``) gives a note, not a problem. So does a probe of a D5 run or a length of a search that
    ended at its time limit, in a job whose Slurm log ends at the time limit: that length's result is the time limit
    (stop rule 5 of the rest of the second stage). ``coverage`` already notes the jobs of ``noted``. Returns the
    problems and the notes."""
    rows = {(r["job"], r["configuration"], r["input"], r["N"], r["repeat"]) for r in timing}
    problems, notes = [], []
    for p in g.probes:
        if "first_repeat" not in g.subs[p["job"]] or (p["job"], configuration(p)[0], p["input"], str(p["N"]),
                                                      p["summary"].parent.parent.name[3:]) in rows:
            continue
        text = (f"job {p['job']} ({p['name']}): the run of {p['arm']} {p['input']} at {p['N']} has a probe record but "
                f"no line in runs_{p['job']}.tsv")
        later = ran_again(g, p["job"])
        if later is None and g.subs[p["job"]].get("kind") in ("d5", "search") and p["end"] == "time limit" and \
                log_end(g, p["job"]) == "time limit":
            notes.append(f"{text}; Slurm stopped the job at its time limit, so the run's result is the time limit")
        elif later is None:
            problems.append(text)
        elif p["job"] not in noted:
            notes.append(f"{text}; it ran again as job {later}")
    return problems, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in GPUS:
        ap.add_argument(f"--{key}", nargs=3, metavar=("RUNS", "QUEUE", "SUBMITTED"),
                        help=f"the {key} run folder's mirror, its queue file and the queue's .submitted record")
        ap.add_argument(f"--{key}-chain", nargs=2, action="append", default=[], metavar=("QUEUE", "RECORD"),
                        help=f"a later queue of the {key} run folder and its record: a chain record of "
                             "queue_to_chain.sh or a throttle's .submitted record; repeatable. It may also hold the "
                             "time jobs of the GPU (TIME_KINDS). A record of fuse may name jobs of both fuse GPUs: "
                             "give it to both, and each takes the lines of its --gres type")
    ap.add_argument("--a100-sacct", help="the A100 jobs' sacct listing (fields in the docstring)")
    ap.add_argument("--overlap", action="append", default=[], metavar="RECORD",
                    help="the record of the RTX 4090 jobs that ran beside the H100 search, "
                         "fuse_unified.txt.overlap_<stamp>.tsv; repeatable")
    ap.add_argument("--out", default=str(OUT), help="the folder of the five CSV files (default: %(default)s)")
    a = ap.parse_args(argv)
    if a.a100 and not a.a100_sacct:
        ap.error("--a100 needs --a100-sacct")
    if not any(getattr(a, k) for k in GPUS):
        ap.error("name at least one GPU")
    for key in GPUS:
        if getattr(a, f"{key}_chain") and not getattr(a, key):
            ap.error(f"--{key}-chain needs --{key}")
    ceil, peak, timing, probes, searches, problems, notes = [], [], [], [], [], [], []
    gpus = unified_checked(gap_checked([Gpu(key, *getattr(a, key), sacct=a.a100_sacct if key == "a100" else None,
                chains=getattr(a, f"{key}_chain")) for key in GPUS if getattr(a, key)]))
    shared_with, o_problems = apply_overlap(gpus, [row for path in a.overlap for row in read_overlap(path)])
    problems += o_problems
    for g in gpus:
        key = g.key
        jobs, found, again, noted = coverage(g)
        c, p, t, s = ceiling_rows(g), peak_rows(g), timing_rows(g), probe_rows(g)
        lost, lost_notes = unjoined_time_probes(g, t, noted)
        found += lost
        again += lost_notes
        u, u_problems, u_notes = search_rows(g, shared_with)
        searches += u
        found += u_problems
        again += u_notes
        verdict = guard(g, t)   # the guard of the shared runs (answer 31) decides each shared row of the RTX 4090
        if verdict is not None:
            if verdict[0] != "pass":
                again.append(f"the guard {'failed' if verdict[0] == 'fail' else 'has no result'}: {verdict[1]}; no "
                             "shared row is accepted")
            apply_guard(g, t, verdict)
        ceil += c
        peak += p
        timing += t
        probes += s
        kinds = ", ".join(f"{sum(r['bracket_kind'] == k for r in c)} {k}" for k in
                          ("closed", "lower bound only", "upper bound only"))
        kinds_out = {x["job"] for x in g.probes if not x["name"].startswith(
            ("bv2a-", "bv2b-", "bv2p-", *CHECK_JOBS, *(k[0] for k in TIME_KINDS if k[1] == key)))}
        print(f"{key}: {jobs} Tier 1 jobs, {len(g.probes)} probes; {len(c)} ceilings ({kinds}), with {len(s)} probes "
              f"that ran; {len(p)} peak checks; {len(t)} timing rows, {sum(r['accepted'] == 'yes' for r in t)} accepted"
              + (f"; {len(u)} searches with unified memory" if u else "")
              + (f"; left out {len(g.other_jobs)} jobs of other queues" if g.other_jobs else "")
              + (f"; left out {len(kinds_out)} jobs of other kinds" if kinds_out else ""))
        if verdict is not None:
            print(f"GUARD {key}: {verdict[0]}: {verdict[1]}")
        problems += [f"{key}: {x}" for x in found]
        notes += [f"{key}: {x}" for x in again]
    # A summary of a job that no record names would drop out unseen, such as a chained job without its --*-chain pair.
    # Jobs of the other fuse GPU share its mirror, so any GPU's record may name a job.
    named = {j for g in gpus for j in g.subs}
    unnamed = defaultdict(list)
    for g in gpus:
        for j in g.other_jobs - named:
            unnamed[j].append(g.key)
    problems += [f"{', '.join(keys)}: job {j} has a summary but no record" for j, keys in sorted(
        unnamed.items(), key=lambda x: int(x[0]))]
    seen = {}
    for r in ceil:   # one ceiling per GPU, configuration, sample count, trunk passes, steps, allocator and input
        key = tuple(r[k] for k in CEILING_KEY)
        if key in seen:
            raise SystemExit(f"two searches give a ceiling of {key}: {seen[key]} and {r['label']}")
        seen[key] = r["label"]
    out = Path(a.out)
    tables = ((CEILING_COLUMNS, ceil), (PEAK_COLUMNS, peak), (TIMING_COLUMNS, timing), (PROBE_COLUMNS, probes),
              (SEARCH_COLUMNS, searches))
    assert len(tables) == len(FILES)
    for name, (columns, rows) in zip(FILES, tables):
        for path, count in write_split(out, name, columns, rows):
            print(f"{count} rows into {path}")
    for line in notes:
        print(f"NOTE {line}")
    for line in problems:
        print(f"PROBLEM {line}")
    return 1 if problems else 0


# ---- the rest of the second stage: job ends and the searches with unified memory --------------------------------------

# The FAIL lines that stop a job early: squeue failed (benchmarks/fuse/tier1_timing.sh:157,:181-183), another job of ours on the node
# (benchmarks/fuse/tier1_timing.sh:166) and a busy sample below the card's link (benchmarks/fuse/tier1_timing.sh:211). The card guard stops with exit 69
# (card_guard.sh:120,:124,:132). Such an end gives no result (stop rules 3, 5 and 11 of the rest of the second stage).
END_FAIL = ((r"FAIL: squeue failed|squeue failed, so the node's other jobs are unknown", "exit 4"),
            (r"FAIL: a timing run needs the node free", "exit 3"), (r"FAIL: a busy sample of this run fell below", "exit 6"))
NO_RESULT = ("exit 3", "exit 4", "exit 6", "exit 69")
LENGTH_STEP, MAX_LENGTHS = 1024, 3   # stop rule 5 of the rest of the second stage
SEARCH_COLUMNS = [
    "gpu", "configuration", "part", "queue_line", "label", "input", "samples", "trunk_passes", "steps", "allocator",
    "lengths", "length_classes", "auto_mode", "largest_fit", "first_failure", "failure_class", "failure_detail",
    "result", "base", "first_length_shared_with", "xla_in_use_peak_largest_fit_gib", "xla_pool_largest_fit_gib",
    "xla_in_use_peak_first_failure_gib", "xla_pool_first_failure_gib", "job", "job_end_classes", "pci_bus", "node",
    "commit", "modified_tracked_files", "job_end", "notes"]


def log_end(g, job):
    """The end of a job of tier1_timing.sh by its Slurm log, as fuse keeps no Slurm accounting. A log of a job that
    Slurm requeued holds each try, so the last try's lines, from its last "== job <id> on" line
    (benchmarks/fuse/tier1_timing.sh:144), give the end. The card guard runs before that line (benchmarks/fuse/tier1_timing.sh:136), so its stop counts
    anywhere after the last try's line or in a log without one.

    The ends are "time limit" (Slurm's DUE TO TIME LIMIT), "exit 7" (a run of TIMING_REQUIRE_FIT did not fit,
    benchmarks/fuse/tier1_timing.sh:220-223: the driver's legend "7 --require-fit" on its own exit lines does not count), "exit 3",
    "exit 4", "exit 6" and "exit 69" (``END_FAIL``), "failed: <line>" for another FAIL line, "exit 0" ("== done",
    benchmarks/fuse/tier1_timing.sh:219), and "no end yet" or "no log"."""
    path = g.file("slurm", job, "out")
    if path is None:
        return "no log"
    text = path.read_text(errors="replace")
    i = text.rfind(f"== job {job} on ")
    tail = text[i:] if i >= 0 else text
    if "FAIL: card guard:" in tail:
        return "exit 69"
    if "DUE TO TIME LIMIT" in tail:
        return "time limit"
    if re.search(r"^== exit 7:", tail, re.M):
        return "exit 7"
    for pattern, end in END_FAIL:
        if re.search(pattern, tail):
            return end
    m = re.search(r"^FAIL: (.*)$", tail, re.M)
    if m:
        return f"failed: {m.group(1)[:60]}"
    return "exit 0" if re.search(r"^== done ", tail, re.M) else "no end yet"


def stopped_early(g, job):
    """Why a job of tier1_timing.sh in a fuse part of the rest of the second stage gives no record by its Slurm log
    (``log_end``), or "". Exit 3, 4, 6 or 69 or another FAIL line gives no record (stop rule 11 of the part). A job
    that has not ended may still stop early, so its runs wait. Exit 7 and a time limit end a length of a search or a
    D5 run as the part expects, and their runs keep their own rules."""
    end = log_end(g, job)
    if end in NO_RESULT or end.startswith("failed:"):
        return f"the job ended with {end}, so it gives no record (stop rule 11 of the rest of the second stage)"
    if end in ("no end yet", "no log"):
        return f"the job has not ended ({end}), so it may still stop early"
    return ""


def end_words(end):
    """An end of ``log_end`` after "ended": "at its time limit" or "with <end>"."""
    return "at its time limit" if end == "time limit" else f"with {end}"


def search_cancelled(g, job):
    """Why a length of a search has no record: a lower length of its GPU's search ended with exit 7 or at its time
    limit, and the job has no Slurm log, as Slurm cancelled it before it started. Else None."""
    s = g.subs[job]
    if s.get("kind") != "search" or g.file("slurm", job, "out") is not None or not s.get("length"):
        return None
    for x, t in sorted(g.subs.items(), key=lambda x: int(x[1].get("length") or 0)):
        if t.get("kind") == "search" and int(t["length"]) < int(s["length"]) and log_end(g, x) in ("exit 7",
                                                                                                    "time limit"):
            return f"the search's length {t['length']} (job {x}) ended with {log_end(g, x)}"
    return None


def official_id(ids):
    """The run of official AF3 with unified memory among a job's IDs (tier1_queues.UNIFIED_IDS), or ""."""
    return next((i.split("@")[0] for i in ids if i.split("@")[0] in TQ.UNIFIED_IDS), "")


def search_rows(g, shared_with=None):
    """One row per search with unified memory of the GPU: its lengths of kind ``search``, each of its latest job.

    A length's class is the end of its official run's probe: fit, out of memory or time limit (``end_class``), with
    the Slurm log's end beside it (``log_end``). A length without that probe takes "time limit" from a log that ends
    at the time limit, and no result from exit 3, 4, 6 or 69. The search climbs from its first length and stops at the
    first one that does not fit. The result reads "fits at least X" without a failure, or the bracket [X, F) of the
    largest fit below the first failure F. A search that fails at its first length takes the largest 5-sample fit of
    the same official configuration on the GPU below F as its lower end, the base, from any probe of the collection
    (stop rule 6): of several fits at that length, the one of the earliest job, and in one job a complex before the
    synthetic chain, as the gate names 7SUC as the RTX 4090's base. The notes name every fit at that length. Without
    one it reads "below F". ``shared_with`` maps a search job to the jobs of ours that ran beside it (the overlap record).
    Returns the rows, the problems and the notes."""
    shared_with = shared_with or {}
    latest = {}
    for job, s in g.subs.items():
        if s.get("kind") == "search" and (s["name"] not in latest or int(job) > int(latest[s["name"]])):
            latest[s["name"]] = job
    searches = defaultdict(list)
    for job in latest.values():
        searches[official_id(g.subs[job]["ids"])].append(job)
    rows, problems, notes = [], [], []
    for oid, jobs in sorted(searches.items()):
        jobs.sort(key=lambda j: int(g.subs[j]["length"]))
        lengths = [int(g.subs[j]["length"]) for j in jobs]
        where, (step, cap) = f"the {GPU_TEXT[g.key]} search of {oid}", search_step(g.subs[jobs[0]]["name"])
        if len(lengths) > cap or any(b - a != step for a, b in zip(lengths, lengths[1:])):
            problems.append(f"{where} ran {', '.join(map(str, lengths))}: more than {cap} lengths or a step "
                            f"other than {step}")
        classes, autos, ends, lf, ff, stop, off_at, waiting, cls_at = [], [], [], None, None, None, {}, False, {}
        for job, n in zip(jobs, lengths):
            end = log_end(g, job)
            ps = [p for p in g.probes if p["job"] == job and p["N"] == n]
            off = [p for p in ps if p["arm"] == oid]
            auto = [p for p in ps if p["arm"] != oid]
            cls = (failure_name(off[-1]) if off else "time limit" if end == "time limit"
                   else "no result" if end in NO_RESULT else "not ended" if end in ("no end yet", "no log")
                   else "no official run")
            if off:
                off_at[n] = off[-1]
            cls_at[n] = cls
            classes.append(f"{n}: {cls} (log: {end})")
            autos.append(f"{n}: " + (", ".join(f"{p['arm']} {STATUS_TEXT.get(p['end'], p['end'])}" for p in auto)
                                     or "no run"))
            ends.append(f"{n}: {end}")
            if stop is not None:
                if ps or end != "no log":
                    problems.append(f"{where}: length {n} (job {job}) ran after the search stopped at {stop}")
                continue
            if cls == "fit":
                lf = n
            elif cls in FIRST_FAILURES:
                ff = stop = n
            else:
                stop = n
                if cls == "not ended":
                    waiting = True
                    notes.append(f"{where}: length {n} (job {job}) has not ended ({end})")
                else:
                    problems.append(f"{where}: length {n} (job {job}) gives no result: "
                                    + (f"it ended with {end}" if cls == "no result" else f"{cls}, log: {end}")
                                    + "; the owner decides a rerun")
        base = None
        if ff is not None and lf is None:
            fits = [p for p in g.probes if p["arm"] == oid and p["samples"] == 5 and p["end"] == "fit" and p["N"] < ff]
            top = [p for p in fits if p["N"] == max((x["N"] for x in fits), default=None)]
            top.sort(key=lambda p: (int(p["job"]), p["input"] == "synthetic"))
            base = top[0] if top else None
            if len(top) > 1:
                notes.append(f"{where}: {len(top)} fits at its base {top[0]['N']}: "
                             + ", ".join(f"job {p['job']} ({p['name']}, {p['input']})" for p in top))
        if ff is not None:
            low = lf if lf is not None else base["N"] if base else None
            result = f"[{low}, {ff})" if low is not None else f"below {ff}"
        elif stop is not None:
            result = (f"{'not ended' if waiting else 'no result'} at {stop}"
                      + (f"; fits at least {lf}" if lf is not None else ""))
        else:
            result = f"fits at least {lf}" if lf is not None else "no result yet"
        first = shared_with.get(jobs[0], [])
        if first and ff == lengths[0] and cls_at.get(ff, "").startswith("time limit"):   # stop rule 8 of the part
            result += ("; the first length shared the node with other jobs of ours, so the upper end holds for a "
                       "shared node only")
        top_fit = off_at.get(lf) if lf is not None else base
        fail = off_at.get(ff) if ff is not None else None
        r0 = next(iter(off_at.values()), None) or next((p for p in g.probes if p["job"] in jobs), None)
        ps = [p for p in g.probes if p["job"] in jobs]
        row = dict(
            configuration=oid, part=g.subs[jobs[0]]["part"], queue_line=joined(g.subs[j]["queue_line"] for j in jobs),
            job=joined(jobs),
            label=r0["label"] if r0 else "", input=r0["input"] if r0 else "", samples=r0["samples"] if r0 else "",
            trunk_passes=r0["passes"] if r0 else "", steps=r0["steps"] if r0 else "",
            allocator=allocator(r0["env"]) if r0 and r0["env"] else "", lengths=joined(lengths, " "),
            length_classes="; ".join(classes), auto_mode="; ".join(autos),
            largest_fit="" if lf is None else lf, first_failure="" if ff is None else ff,
            failure_class=failure_name(fail) if fail else "time limit" if ff else "",
            failure_detail=failed_allocation(fail.get("first_error_line")) if fail else "",
            result=result, base=(f"{base['N']}: job {base['job']} ({base['name']}), {base['input']} at "
                                 f"{count(base['samples'], 'sample')}, {base['passes']} passes and {base['steps']} "
                                 "steps") if base else "",
            first_length_shared_with="; ".join(first),
            xla_in_use_peak_largest_fit_gib=g4(top_fit["allocated_peak_gib"]) if top_fit else "",
            xla_pool_largest_fit_gib=g4(top_fit["reserved_peak_gib"]) if top_fit else "",
            xla_in_use_peak_first_failure_gib=g4(fail["allocated_peak_gib"]) if fail else "",
            xla_pool_first_failure_gib=g4(fail["reserved_peak_gib"]) if fail else "",
            job_end_classes="; ".join(ends), pci_bus=joined((p["pci_bus"] for p in ps), " "),
            **g.provenance(jobs, ps),
            notes="; ".join(["first counter is XLA's in-use peak, second XLA's pool; no ratio to a PyTorch counter"]
                            + ([f"the lower end is the base, a {base['samples']}-sample fit"] if base and lf is None
                               else [])))
        rows.append(dict(row, **search_progress(top_fit, fail)))
    return rows, problems, notes


# ---- the rest of the second stage: the shared runs, the overlap record and the guard ----------------------------------

GUARD_NAME = "bv2t-4090-1024"   # the RTX 4090's guard: its alone job and, as GUARD_NAME + SHARED, its shared job
H100_TIME_FLOOR = 0.0197   # the spread of store mode's three H100 runs at 2048 tokens (02-results/03-time.md:90)
NODE_JOB = re.compile(r"^(\d+) (\S+) \S+ RUNNING \S+ \S+ \S+ (\S+)", re.M)   # squeue -o "%i %u %P %T %M %b %C %j"


def node_blocks(path):
    """The samples of a job's node log (job_monitor.sh:75-83): each sample's time and the running jobs of ours, as
    "ID NAME". A sample whose time does not parse is left out."""
    if path is None:
        return []
    parts = re.split(r"^== (\S+)$", path.read_text(errors="replace"), flags=re.M)
    out = []
    for when, body in zip(parts[1::2], parts[2::2]):
        with contextlib.suppress(ValueError):
            out.append((datetime.fromisoformat(when), [f"{m.group(1)} {m.group(3)}" for m in NODE_JOB.finditer(body)
                                                       if m.group(2) == USER]))
    return out


def run_jobs(blocks, run, job):
    """The other jobs of ours that the node log shows running during a run: in a sample from the run's start to its
    end (runs_<job>.tsv). ``isolation.log`` names only the jobs that ran at a run's start (benchmarks/fuse/tier1_timing.sh:185-188)."""
    try:
        start, end = datetime.fromisoformat(run["start"]), datetime.fromisoformat(run["end"])
    except ValueError:
        return []
    return list(dict.fromkeys(o for when, jobs in blocks if start <= when <= end for o in jobs
                              if o.split()[0] != job))


def read_overlap(path):
    """The overlap record of the H100 search: one row per RTX 4090 job that ran beside it, with the search's job ID
    and -J name, the shared job's ID and -J name, and its start and end. A header row is left out."""
    rows = [r for r in csv.reader(open(path, newline=""), delimiter="\t") if len(r) >= 6 and r[0].isdigit()]
    return [dict(search=r[0], search_name=r[1], shared=r[2], shared_name=r[3], start=r[4], end=r[5]) for r in rows]


def apply_overlap(gpus, overlap):
    """Joins the overlap record to the jobs. Each shared job may run beside the search job that the record names
    (``allowed_others``), and each length of a search gets the jobs that ran beside it. The record must name every
    shared job, and each length's node log and isolation.log must show the jobs that it names, no more and no fewer.
    Returns the map of a search job to the shared jobs beside it, and the problems."""
    subs = {j: (g, s) for g in gpus for j, s in g.subs.items()}
    shared_with, problems = defaultdict(list), []
    for r in overlap:
        if r["shared"] not in subs or subs[r["shared"]][1].get("kind") != "shared":
            problems.append(f"the overlap record names job {r['shared']} ({r['shared_name']}), which no record names as "
                            "a shared time job")
            continue
        if r["search"] not in subs or subs[r["search"]][1].get("kind") != "search":
            problems.append(f"the overlap record names job {r['search']} ({r['search_name']}), which no record names as "
                            "a length of a search")
            continue
        subs[r["shared"]][1].setdefault("allowed_others", set()).add(r["search"])
        shared_with[r["search"]].append(f"{r['shared']} {r['shared_name']}")
    named = {r["shared"] for r in overlap}
    lost = sorted((j for j, (g, s) in subs.items() if s.get("kind") == "shared" and j not in named), key=int)
    if lost:
        problems.append(f"no overlap record names the shared jobs {', '.join(lost)}" + (
            "" if overlap else ": the command names no --overlap record"))
    for job, (g, s) in sorted(subs.items(), key=lambda x: int(x[0])):
        if s.get("kind") != "search":
            continue
        want = {o.split()[0] for o in shared_with.get(job, [])}
        log = g.file("node", job, "log")
        seen = {o.split()[0] for when, jobs in node_blocks(log) for o in jobs if o.split()[0] != job}
        troot = log.parent.parent if log else None
        iso = {o.split()[0] for x in (isolation_lines(troot) if troot else []) if x["job"] == job
               for o in x["others"].split(";") if o.strip()}
        if log is not None and seen != want:
            problems.append(f"job {job} ({s['name']}): its node log shows the jobs of ours {sorted(seen) or 'none'} "
                            f"beside it, the overlap record {sorted(want) or 'none'}")
        if not iso <= want:
            problems.append(f"job {job} ({s['name']}): its isolation.log names the jobs of ours {sorted(iso)}, which "
                            "the overlap record does not name")
    return shared_with, problems


def guard(g, rows):
    """The guard of the shared runs (answer 31, stop rule 3 of the rest of the second stage), or None on a GPU
    without shared jobs. Its data are the rows of the latest job of GUARD_NAME, which ran alone, and of the latest
    job of its shared copy. For each program and for cold (``cold_s``) and warm (``execute_s``), the floor is the
    larger of H100_TIME_FLOOR and the spread of the three alone runs, (max - min) / median. The guard passes when the
    median of the three shared runs lies within that floor of the median of the three alone runs, for all four.

    The guard has no result when its shared job ended with exit 3, 4, 6 or 69 or has not ended, or when an alone run
    is not accepted. It fails when a shared run did not end with exit 0 and fit, or its link fails rule A. Returns
    ("pass", "fail" or "no result", the text)."""
    names = {j: s["name"] for j, s in g.subs.items()}
    if not any(s.get("kind") == "shared" for s in g.subs.values()):
        return None
    alone = max((j for j, n in names.items() if n == GUARD_NAME), key=int, default=None)
    copy = max((j for j, n in names.items() if n == GUARD_NAME + SHARED), key=int, default=None)
    if copy is None or alone is None:
        return "no result", f"no job of {GUARD_NAME + SHARED if copy is None else GUARD_NAME}"
    end = log_end(g, copy)
    if end in NO_RESULT or end in ("no end yet", "no log"):
        return "no result", f"the shared job {copy} ended with {end}" if end in NO_RESULT else \
            f"the shared job {copy} has not ended ({end})"
    a = [r for r in rows if r["job"] == alone]
    b = [r for r in rows if r["job"] == copy]
    ids = g.subs[alone]["ids"]
    want = len(ids) * g.subs[alone].get("repeats", 1)
    if len(a) != want or any(r["accepted"] != "yes" for r in a):
        return "no result", (f"{sum(r['accepted'] == 'yes' for r in a)} of the {want} alone runs of job {alone} are "
                             "accepted")
    bad = [r for r in b if (r["run_exit"], r["status"], r["link_accepted"]) != ("0", "fit", "yes")]
    if len(b) != want or bad:
        return "fail", (f"{len(b) - len(bad)} of the {want} shared runs of job {copy} ended with exit 0, fit and passed "
                        "rule A's link")
    texts, ok = [], True
    for run_id in ids:
        for kind, col in (("cold", "cold_s"), ("warm", "execute_s")):
            x = [float(r[col]) for r in a if r["run_id"] == run_id]
            y = [float(r[col]) for r in b if r["run_id"] == run_id]
            mx = statistics.median(x)
            floor = max(H100_TIME_FLOOR, (max(x) - min(x)) / mx)
            diff = abs(statistics.median(y) - mx) / mx
            ok = ok and diff <= floor
            texts.append(f"{run_id} {kind} {100 * diff:.2f}% (floor {100 * floor:.2f}%)")
    return ("pass" if ok else "fail"), f"alone job {alone}, shared job {copy}: " + ", ".join(texts)


def apply_guard(g, rows, verdict):
    """Puts the guard's verdict into the reasons of each shared row, before the words of its kind. A shared row is
    accepted only when the guard passed."""
    state, text = verdict
    words = {"pass": "the guard passed", "fail": "the guard failed", "no result": "the guard has no result"}[state]
    for r in rows:
        if g.subs[r["job"]].get("kind") != "shared":
            continue
        reasons = r["reasons"].split(" | ")
        r["reasons"] = " | ".join(reasons[:-1] + [f"{words}: {text}"] + reasons[-1:])
        if state != "pass":
            r["accepted"] = "no"


# ---- the peaks of the timed runs -------------------------------------------------------------------------------------
# Added 2026-10-09 below every function, so that the line numbers that the gate, .omp/AGENTS.md, the READMEs and the notes
# cite in this file stay right. For the same reason the module docstring does not name these columns. The benchmark's
# how-to-reproduce note gives them.

RUN_PEAK_COLUMNS = ["pytorch_allocated_peak_gib", "pytorch_reserved_peak_gib", "xla_in_use_peak_gib", "xla_pool_gib",
                    "rung"]
TIMING_COLUMNS += RUN_PEAK_COLUMNS


def run_peaks(p):
    """The peak columns of one timed run, from its probe record ``p`` (``load_probes``), one counter per column as in
    tier1_probes.csv. No ratio joins the two kinds of counter.

    - StreamFold fills ``pytorch_allocated_peak_gib`` and ``pytorch_reserved_peak_gib``: the larger of the timed
      forward's peaks (``allocated_peak_gib`` and ``reserved_peak_gib``, benchmarks/run/official_model.py:674-678) and the first
      forward's (``first_forward_allocated_gib`` and ``first_forward_reserved_gib``, benchmarks/run/official_model.py:351-358). The
      driver copies both from the status file (ceiling_probe.py:1027-1035). With TIMING_RUNS=both the timed forward is
      the warm one (benchmarks/run/official_model.py:538-553), so the columns give the peak of the process, as the time runs of Tier 2
      do (tools/tier2_reference/measurement.py:82-83). With TIMING_RUNS=cold the run has no first forward of its own,
      and the columns give its one forward. ``rung`` is the rung that the run's memory prediction names
      (``status.json``, ``mode_prediction``, ``load_probes``). On an auto-mode row, auto mode ran it.
    - Official AF3 fills ``xla_in_use_peak_gib`` and ``xla_pool_gib``: XLA's ``peak_bytes_in_use`` and
      ``peak_pool_bytes`` after the last execution (official_af3_memory.py:1247-1266 and :1575-1577,1642-1656). XLA
      never resets its peak (official_af3_memory.py:1549), so it is the peak of the process, cold and warm.

    A run without a value, such as one that failed before it wrote its status file, leaves its columns empty."""
    row = dict.fromkeys(RUN_PEAK_COLUMNS, "")
    if p.get("env") is not None and official(p["env"]):
        row.update(xla_in_use_peak_gib=g4(p.get("allocated_peak_gib")), xla_pool_gib=g4(p.get("reserved_peak_gib")))
        return row

    def larger(*keys):
        values = [p[k] for k in keys if p.get(k) is not None]
        return max(values) if values else None
    row.update(pytorch_allocated_peak_gib=g4(larger("allocated_peak_gib", "first_forward_allocated_gib")),
               pytorch_reserved_peak_gib=g4(larger("reserved_peak_gib", "first_forward_reserved_gib")),
               rung=p.get("rung") or "")
    return row


# ---- the phase times of the timed runs -------------------------------------------------------------------------------
# Added 2026-10-14 below every function, for the reason of the peak columns above.

RUN_PHASE_COLUMNS = ["cold_trunk_s", "cold_diffusion_s", "cold_confidence_s", "warm_trunk_s", "warm_diffusion_s",
                     "warm_confidence_s"]
TIMING_COLUMNS += RUN_PHASE_COLUMNS


def run_phases(p):
    """The seconds of the trunk, the diffusion and the confidence phases of one StreamFold time run, from the status
    file beside its probe record ``p``. official_model.py synchronises the device at each phase boundary
    (benchmarks/run/official_model.py:226-247) and writes the timed phases as ``phase_seconds`` (:678) and the first
    forward's as ``first_forward_phase_seconds`` (:356), None without a first forward. With TIMING_RUNS=both the
    first forward is the cold run and the timed one the warm run (benchmarks/run/official_model.py:538-553); with TIMING_RUNS=cold the
    timed forward is the cold run. Official AF3 records no phases, and a run without them leaves the columns empty."""
    row = dict.fromkeys(RUN_PHASE_COLUMNS, "")
    path = p["summary"].parent / Path(p["dir"]).name / "status.json" if p.get("dir") else None
    if path is None or not path.is_file() or (p.get("env") is not None and official(p["env"])):
        return row
    status = json.loads(path.read_text())
    first, timed = status.get("first_forward_phase_seconds"), status.get("phase_seconds")
    cold, warm = (first, timed) if first else (timed, None)
    for kind, seconds in (("cold", cold), ("warm", warm)):
        for phase in ("trunk", "diffusion", "confidence"):
            row[f"{kind}_{phase}_s"] = g4((seconds or {}).get(phase))
    return row


# ---- the time jobs of the gap gate -----------------------------------------------------------------------------------
# Added 2026-10-14 below every function, for the reason of the peak columns above. The gap gate's time jobs (-J gap-...,
# rows S5, S8 and S10) run tier1_timing.sh on the H100 of record with the node rule. Their part comes from the table, as
# for the largest common length, so the part comment of a gap queue file, such as '# gap_t1: ...', does not change
# it. Their rows go to gap_timing_h100.csv with the phase columns. tier1_timing_rows.csv keeps its committed columns,
# without the phases, so a rebuild of the Tier 1 file gives its committed bytes again. Configuration IDs pass unchanged.

GAP_PREFIX, GAP_PART, GAP_FILE = "gap-", "gap_timing", "gap_timing_h100.csv"
TIME_KINDS += ((GAP_PREFIX, "h100", GAP_PART, "time", True),)
LATER_TIME_PARTS = LATER_TIME_PARTS | {GAP_PART}
NODE_RULE_PARTS += (GAP_PART,)
TIER1_TIMING_COLUMNS = [c for c in TIMING_COLUMNS if c not in RUN_PHASE_COLUMNS]


def gap_checked(gpus):
    """The GPUs, after a check that each gap job runs tier1_timing.sh. Its name makes a gap job a time job of the
    H100 (``TIME_KINDS``), so a gap job of another kind, such as the bit check of row S6 or a search of row S12, would
    otherwise pass as one."""
    for g in gpus:
        for job, s in g.subs.items():
            if s["name"].startswith(GAP_PREFIX) and "first_repeat" in s and not s["ids"]:
                raise SystemExit(f"{g.key}: job {job} ({s['name']}) runs no tier1_timing.sh: the collector takes the "
                                 "gap gate's time jobs only")
    return gpus


def write_split(out, name, columns, rows):
    """Write one output file and give (path, rows) of each file written. The gap gate's time rows leave
    tier1_timing_rows.csv for gap_timing_h100.csv, which holds every column and is written only when it has a row."""
    if name != "tier1_timing_rows.csv":
        write(out / name, columns, rows)
        return [(out / name, len(rows))]
    tier1 = [{c: r[c] for c in TIER1_TIMING_COLUMNS if c in r} for r in rows if r.get("part") not in OWN_FILE_PARTS]
    gap = [r for r in rows if r.get("part") == GAP_PART]
    write(out / name, TIER1_TIMING_COLUMNS, tier1)
    done = [(out / name, len(tier1))]
    if gap:
        write(out / GAP_FILE, columns + GAP_INPUT_COLUMNS, gap)
        done.append((out / GAP_FILE, len(gap)))
    return done + write_unified(out, columns, rows)


# ---- the bucket that each StreamFold time run ran at -----------------------------------------------------------------
# Added 2026-10-15 below every function, for the reason of the peak columns above. A StreamFold driver runs a bucket
# above 5120 tokens at the next multiple of 128 and writes that bucket as run_bucket into its status file
# (official_model.py padded_batch). The gap gate's file takes it as its last column, so a row of row S10 shows a
# padded run. tier1_timing_rows.csv keeps its committed columns without it (TIER1_TIMING_COLUMNS).

RUN_BUCKET_COLUMNS = ["run_bucket"]
TIMING_COLUMNS += RUN_BUCKET_COLUMNS


def ran_bucket(p):
    """``run_bucket`` of one StreamFold time run, from the status file beside its probe record ``p``, as
    ``run_phases`` finds it. A status without the key, a run without a status file and official AF3 leave it
    empty."""
    path = p["summary"].parent / Path(p["dir"]).name / "status.json" if p.get("dir") else None
    if path is None or not path.is_file() or (p.get("env") is not None and official(p["env"])):
        return {"run_bucket": ""}
    bucket = json.loads(path.read_text()).get("run_bucket")
    return {"run_bucket": "" if bucket is None else str(bucket)}


# ---- the v jobs of the multi-GPU gate --------------------------------------------------------------------------------
# Added 2026-10-15 below every function, for the reason of the peak columns above. The multi-GPU gate's v jobs (A2 and
# A3, -J mgpu-s1-v-h100 and mgpu-s1-v-4090) run tier1_timing.sh with the node rule (stop rule 1), one on the H100 of
# record and one on the RTX 4090 at bus 98:00.0 (stop rule 3). Their part comes from the table. Their rows go to
# v_timing_rows.csv in --v-out (default the gate's figures folder), with the phase columns, and leave the Tier 1 file.
# Block A's chain record also names the NCCL job, whose line asks for two GPU types and runs no tier1_timing.sh: its line
# and job belong to no GPU of this script (line_gpu). A run whose --out is the default and whose base queues hold no
# sbatch line would rewrite the committed Tier 1 files without their rows, so it stops.

V_PREFIX, V_PART, V_FILE = "mgpu-s1-v-", "mgpu_v", "v_timing_rows.csv"
V_OUT = REPO / "benchmarks/figures/data/multigpu-pcie"
V_CARD = {"h100": TQ.H100_BUS, "rtx4090": "98:00.0"}
TIME_KINDS += ((f"{V_PREFIX}h100", "h100", V_PART, "time", True), (f"{V_PREFIX}4090", "rtx4090", V_PART, "time", True))
LATER_TIME_PARTS = LATER_TIME_PARTS | {V_PART}
NODE_RULE_PARTS += (V_PART,)
OTHER_JOBS = ("mgpu-s1-nccl-",)   # jobs of a chain record that no GPU of this script collects
_tier1_line_gpu, _tier1_gap_checked = line_gpu, gap_checked
_tier1_timing_rows, _tier1_write_split, _tier1_main = timing_rows, write_split, main


def line_gpu(key, text):
    """As before, with the lines of OTHER_JOBS given to no GPU of this script."""
    if any(f" -J {p}" in text for p in OTHER_JOBS):
        return "other"
    return _tier1_line_gpu(key, text)


def gap_checked(gpus):
    """As before, and each v job must run tier1_timing.sh."""
    for g in gpus:
        for job, s in g.subs.items():
            if s["name"].startswith(V_PREFIX) and "first_repeat" in s and not s["ids"]:
                raise SystemExit(f"{g.key}: job {job} ({s['name']}) runs no tier1_timing.sh: the collector takes the "
                                 "multi-GPU gate's time jobs only")
    return _tier1_gap_checked(gpus)


def timing_rows(g):
    """As before, with the card of record of the v jobs: the RTX 4090's v job must run on bus 98:00.0."""
    rows = _tier1_timing_rows(g)
    for r in rows:
        if r.get("part") != V_PART:
            continue
        card = V_CARD[g.key]
        buses = r["pci_bus"].split()
        on = "yes" if buses and all(b.lower().endswith(card.lower()) for b in buses) else "no"
        r.update(card_of_record=card, on_card_of_record=on)
        if on == "no" and r["accepted"] == "yes":
            r["accepted"] = "no"
            r["reasons"] = " | ".join(x for x in (r["reasons"], f"not on the card of record {card}") if x)
    return rows


def write_split(out, name, columns, rows):
    """As before, with the v jobs' rows in V_OUT/v_timing_rows.csv, written only when it has a row."""
    if name != "tier1_timing_rows.csv":
        return _tier1_write_split(out, name, columns, rows)
    v = [r for r in rows if r.get("part") == V_PART]
    done = _tier1_write_split(out, name, columns, [r for r in rows if r.get("part") != V_PART])
    if v:
        V_OUT.mkdir(parents=True, exist_ok=True)
        write(V_OUT / V_FILE, columns, v)
        done.append((V_OUT / V_FILE, len(v)))
    return done


def main(argv=None):
    """As before, with --v-out, and a stop for a default --out over empty base queues."""
    global V_OUT
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, x in enumerate(argv):
        if x.startswith("--v-out="):
            V_OUT, argv = Path(x.split("=", 1)[1]), argv[:i] + argv[i + 1:]
            break
        if x == "--v-out" and i + 1 < len(argv):
            V_OUT, argv = Path(argv[i + 1]), argv[:i] + argv[i + 2:]
            break
    if not any(x == "--out" or x.startswith("--out=") for x in argv):
        bases = [argv[i + 2] for i, x in enumerate(argv) if x in tuple(f"--{k}" for k in GPUS) and i + 2 < len(argv)]
        if bases and not any(line.startswith("sbatch") for q in bases for line in Path(q).read_text().splitlines()):
            raise SystemExit("the base queues hold no Tier 1 line, so the default --out would rewrite the committed "
                             "Tier 1 files without their rows; name a scratch --out")
    return _tier1_main(argv)


# ---- the H100 climb of gate part 8 -----------------------------------------------------------------------------------
# Added 2026-10-15 below every function, for the reason of the peak columns above. The climb of official AF3 with
# unified memory on the H100 (bv2u-E-docker-) takes steps of 512 tokens and at most 5 lengths. Every other search keeps
# 1024 and 3 (LENGTH_STEP and MAX_LENGTHS). Each failure of a length gets one of six names (stop rule 5 of the gate):
# out of memory in XLA's allocator, a time limit with the plan in use or before it, a cancel, a kernel OOM kill and
# another failure. The probe's progress record says whether the plan was in use (ceiling_probe.py progress_fields). A
# refusal of the host check (stop rule 6) and a held plan are no failures of the climb either. Out of memory and both
# time limits end a climb with a bracket; every other name ends it with no result. Only the search rows use these names:
# end_class keeps its words, so the other Tier 1 files rebuild as they were.

SEARCH_STEP = {"bv2u-E-docker-": (512, 5)}
FIRST_FAILURES = ("out of memory", "time limit, plan in use", "time limit, plan not in use", "time limit")
SEARCH_COLUMNS += ["progress_stage_first_failure", "compile_s_first_failure", "xla_polled_in_use_first_failure_gib",
                   "xla_plan_first_failure_gib", "xla_plan_largest_fit_gib"]


def search_step(name):
    """(step, length cap) of the search whose first job has -J ``name``: the longest prefix of ``SEARCH_STEP``."""
    hits = [k for k in SEARCH_STEP if name.startswith(k)]
    return SEARCH_STEP[max(hits, key=len)] if hits else (LENGTH_STEP, MAX_LENGTHS)


def failure_name(p):
    """The class of one length's official run: fit, one of the six failure names, refused, held or not run."""
    cls = p.get("failure_class") or ""
    if p["end"] == "fit":
        return "fit"
    if p["status"] in ("allocated", "not_run"):
        return {"allocated": "held", "not_run": "not run"}[p["status"]]
    if p["status"] == "oom" or cls in ("framework_oom", "outside_allocator"):
        return "out of memory"
    if cls == "time_limit":
        return "time limit, plan in use" if p.get("plan_in_use") else "time limit, plan not in use"
    if cls in ("cancelled", "refused"):
        return cls
    return "kernel OOM kill" if p.get("host_oom") else "other"


def search_progress(top_fit, fail):
    """The progress columns of a search row: the stage, the compile time, the largest polled in-use and the plan of the
    first failure, and the plan of the largest fit (official_af3_memory.py ProgressWatcher)."""
    fail = fail or {}
    polled = fail.get("in_use_max_gib", fail.get("in_use_at_executing_gib"))
    return dict(progress_stage_first_failure=fail.get("progress_stage") or "",
                compile_s_first_failure=g4(fail.get("compile_s")), xla_polled_in_use_first_failure_gib=g4(polled),
                xla_plan_first_failure_gib=g4(fail.get("plan_gib")),
                xla_plan_largest_fit_gib=g4((top_fit or {}).get("plan_gib")))



# ---- the runs of gate part 8 -----------------------------------------------------------------------------------------
# Added 2026-10-15 below every function, for the reason of the peak columns above. The gate's jobs run tier1_timing.sh on
# the H100 of record with the node rule: the climb (-J bv2u-E-docker-N, kind search) and its own lines (-J af3um-...:
# StreamFold at 11392, the memory-only runs, the 200-step check and the conditional runs). Their part, unified_h100,
# comes from the table, as for the gap gate, so the queue's part comment '# fuse_unified: ...' does not change it. Their
# rows go to unified_search_h100.csv with every time column and the progress columns of official AF3. So
# tier1_timing_rows.csv keeps its committed bytes. A held run (status allocated) has no time and is never accepted.

UNIFIED_PREFIX, UNIFIED_PART, UNIFIED_FILE = "af3um-", "unified_h100", "unified_search_h100.csv"
TIME_KINDS = tuple(k for k in TIME_KINDS if k[0] != "bv2u-E-docker-") + (
    ("bv2u-E-docker-", "h100", UNIFIED_PART, "search", True), (UNIFIED_PREFIX, "h100", UNIFIED_PART, "time", True))
LATER_TIME_PARTS = LATER_TIME_PARTS | {UNIFIED_PART}
NODE_RULE_PARTS += (UNIFIED_PART,)
OWN_FILE_PARTS = (GAP_PART, UNIFIED_PART)    # the parts whose time rows leave tier1_timing_rows.csv
STATUS_TEXT["allocated"] = "held"
UNIFIED_RUN_COLUMNS = ["xla_plan_gib", "xla_cap_gib", "progress_stage", "polled_in_use_gib", "held_s",
                       "progress_matches_peak"]
PEAK_MATCH = 0.01   # stop rule 11: the largest polled in-use within 1% of the in-use peak


def unified_checked(gpus):
    """The GPUs, after a check that each job of the gate (-J af3um-...) runs tier1_timing.sh, as ``gap_checked``."""
    for g in gpus:
        for job, s in g.subs.items():
            if s["name"].startswith(UNIFIED_PREFIX) and "first_repeat" in s and not s["ids"]:
                raise SystemExit(f"{g.key}: job {job} ({s['name']}) runs no tier1_timing.sh: the collector takes the "
                                 "unified-memory gate's time jobs only")
    return gpus


def run_progress(p):
    """The progress columns of one run of the gate's part, from its probe record ``p``; none for another part.

    ``xla_plan_gib`` is the compiled plan (``estimated_peak_bytes``) and ``xla_cap_gib`` the pool cap (``bytes_limit``).
    ``progress_stage`` is the watcher's last stage, ``polled_in_use_gib`` its largest polled in-use and ``held_s`` how
    long a memory-only run held its plan (ceiling_probe.py progress_fields). ``progress_matches_peak`` is stop rule 11:
    yes when the largest polled in-use is within 1% of XLA's in-use peak, no when not, empty without both."""
    if p.get("part") != UNIFIED_PART:
        return {}
    row = dict.fromkeys(UNIFIED_RUN_COLUMNS, "")
    if p.get("env") is None or not official(p["env"]):
        return row
    polled, peak = p.get("in_use_max_gib"), p.get("allocated_peak_gib")
    match = "" if polled is None or not peak or p["status"] != "fit" else (
        "yes" if abs(polled - peak) <= PEAK_MATCH * peak else "no")
    row.update(xla_plan_gib=g4(p.get("plan_gib")), xla_cap_gib=g4(p.get("cap_gib")),
               progress_stage=p.get("progress_stage") or "", polled_in_use_gib=g4(polled), held_s=g4(p.get("held_s")),
               progress_matches_peak=match)
    return row


def write_unified(out, columns, rows):
    """Write the gate's time rows to unified_search_h100.csv, only when it has a row, and give (path, rows)."""
    ours = [r for r in rows if r.get("part") == UNIFIED_PART]
    if not ours:
        return []
    write(out / UNIFIED_FILE, columns + UNIFIED_RUN_COLUMNS, ours)
    return [(out / UNIFIED_FILE, len(ours))]


# ---- the input of each time run of the gap gate ----------------------------------------------------------------------
# Added 2026-10-15 below every function, for the reason of the peak columns above. The gap gate's Records rule asks
# each row for the SHA-256 of its input. The driver writes the batch's SHA-256 into each probe record of its summary,
# the same value as the column 'batch sha256' of its ceiling_probes.csv. gap_timing_h100.csv takes it as its last
# column. TIMING_COLUMNS keeps its columns, so every other output file keeps its committed bytes.

GAP_INPUT_COLUMNS = ["input_sha256"]


def run_input(p):
    """``input_sha256`` of one time run of the gap gate: the ``batch_sha256`` of its probe record ``p``
    (``load_probes``), empty when the run recorded none. A run of another part gets no column."""
    if p.get("part") != GAP_PART:
        return {}
    return {"input_sha256": p.get("batch_sha256") or ""}



# ---- a job that the card guard stopped on every try ------------------------------------------------------------------
# Added 2026-10-17 below every function, so the cited lines above keep their numbers. A job of a chain that got a card
# off its allowed bus on each try wrote no record, and its line gives no row.

def never_started(g, job):
    """Whether the card guard stopped the job's last try on a card off its allowed bus, before any work: exit 69 with
    its line of the last try (card_guard.sh:118,124). Slurm requeued each earlier try (card_guard.sh:143)."""
    if log_end(g, job) != "exit 69":
        return False
    fail = [x for x in g.file("slurm", job, "out").read_text(errors="replace").splitlines()
            if x.startswith("FAIL: card guard:")]
    return bool(fail) and "is not on an allowed bus" in fail[-1] and "That was the last try" in fail[-1]


def no_record_why(g, job):
    """Why a job without a record is no problem (``coverage``): Slurm cancelled a length of a search by its afterok
    dependency (``search_cancelled``), or the job never started (``never_started``). Else None."""
    why = search_cancelled(g, job)
    if why:
        return f"Slurm cancelled it by its afterok dependency, as {why}"
    if never_started(g, job):
        return "it never started, as the card guard found a card off its allowed bus on every try (exit 69)"
    return None


if __name__ == "__main__":
    sys.exit(main())
