#!/usr/bin/env python3
"""Collect native/ported timing and ceiling records with acceptance evidence.

Join each queue, submission record, probe and workload. Keep cold/warm runs,
allocator counters, precision, kernel dispatch, source/checkpoint identity and
input hashes explicit. Ratios pair accepted compatible runs from one job/card;
no ratio joins XLA in-use peaks with PyTorch allocated peaks. Failed smokes,
missing records, superseded tries and time limits never become accepted fits.
Commands, supplied mirrors and output options are in README.md.
"""

import argparse
import ast
import contextlib
import csv
import io
import json
import re
import statistics
import sys
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path[1:1] = [str(REPO / "benchmarks"), str(REPO / "benchmarks" / "run")]

import fuse.tier1_stage1 as stage1  # noqa: E402
from fuse.ceiling_probe import ARMS as DRIVER_ARMS  # noqa: E402
from fuse.ceiling_probe import GIB, RNBA_RE, UNIT  # noqa: E402
from fuse.tier1_queues import parse_sbatch  # noqa: E402

from tools.bioir_reference.assets import BOLTZ_SHA256, OPENFOLD3_P2_SHA256  # noqa: E402
from tools.tier2_reference import af3_time, curves  # noqa: E402
from tools.tier2_reference import queues as plan  # noqa: E402

TQ = stage1.TQ
OUT = REPO / "benchmarks/figures/data/streamfold"
FILES = ("tier2_timing_h100.csv", "tier2_ceiling_probes_h100.csv")
USER = stage1.USER
BIOIR = "BioIR-Boltz2"
BIOIR_ARMS = (BIOIR, "BioIR-Boltz2-graph", "BioIR-OF3p2")   # the arms of BioIR's runner, which run its CuTeDSL kernels
OF3_KERNELS = ("cueq.triangle_attention.accelerated", "cueq.triangle_multiplication.accelerated",
               "deepspeed.evoformer_attention")      # native OpenFold3's kernels in every forward (p2.py:62-63)
SAMPLES, TRUNK_PASSES, STEPS, SEED = 5, 4, 200, 1      # every run of every arm (the gate's Settings of this part)
LINK = ("5", "16")                                     # the gen-5 H100 at bus 27:00.0 (job_monitor.sh:109)
CHECKPOINT = BOLTZ_SHA256["checkpoint"]                 # the released boltz2_conf.ckpt
OF3_CHECKPOINT = OPENFOLD3_P2_SHA256["checkpoint"]      # of3-p2-155k.pt, which both OpenFold3 arms load
OF3_CCD = OPENFOLD3_P2_SHA256["ccd"]                    # the approved components.bcif of both OpenFold3 arms
# StreamFold's OpenFold3 port (benchmarks/run/openfold3_model.py): its arms load of3-p2-155k.pt, and BioIR OpenFold3, the
# reference of its time jobs, is the arm of each ratio. Not queues.OF3_ARMS, which is one smoke group of the queue.
OF3_PORT_PROGRAM = "streamfold-openfold3"
OF3_PORT_ARMS = ("OF3p2-S", "OF3p2-S-recompute")
OF3_PORT_REFERENCE = "BioIR-OF3p2"
OF3_MSA_DEPTH = 2                                       # the query row and the file's one row (the gate's Inputs)
GRAPH_ARM = af3_time.GRAPH                              # BioIR Boltz-2 with its default CUDA graph
CONTROLS = (plan.CONTROL, plan.OF3_CONTROL)             # native Boltz-2 and native OpenFold3
MEGAFOLD = "MegaFold-random"                            # MegaFold with random weights (ceiling_probe.py, ARMS)
MEGAFOLD_BATCH = "MegaFold-random-batch5"               # the probe of its command line's batch (ceiling_probe.py)
MEGAFOLD_SEED = DRIVER_ARMS[MEGAFOLD]["weights_seed"]   # the seed of its random weights
SAMPLES_LABEL = re.compile(r"-samples(\d+)(?=-|\+|$)")  # the driver's label of another sample count (ceiling_probe.py)
KIND = {"smoke": "smoke", "ceiling": "search", "bisect": "follow-on", "time": "time"}
ALLOCATOR = {None: "PyTorch default allocator", "": "PyTorch default allocator",
             "expandable_segments:True": "expandable segments",
             "expandable_segments:False": "PyTorch default allocator", "expandable_segments": "expandable segments"}
# The job names of every queue of this layout: t2h, the queue of Tier 2 on the H100 (queues.NAME), t2a, the time
# jobs of StreamFold and official AF3 at Tier 2's settings, t2g, their graph block (af3_time.GRAPH_NAME), t2x, the
# queue of the OpenFold3 part (queues.EXTRAS_NAME), t2m, the jobs of MegaFold and of the diagnostic at 1 sample
# (queues.MEGAFOLD_NAME), and t2p, the queue of the ported models (ports.NAME). A t2x or t2p time job names its
# block (graph, OF3p2 or OpenDDE) and lies in timing/<block>/n<N>/r<r>. The graph job runs one repeat, without -r.
NAME = re.compile(r"(?P<prefix>t2[a-z])-(?:(?P<step>smoke|ceiling|bisect)-(?P<arm>.+)|"
                  r"time-(?:(?P<block>graph|OF3p2|AF3|Boltz2|MegaFold|OpenDDE)-)?n(?P<n>\d+)(?:-r(?P<r>\d+))?)")
AF3_KINDS = ("streamfold", "official")   # the driver's kinds of StreamFold and official AF3
COUNTER = {"official": "XLA allocator: its in-use peak and its pool",
           None: "PyTorch allocator: its allocated and reserved peaks"}

TIMING_COLUMNS = [
    "gpu", "job", "job_name", "queue_line", "arm", "program", "control", "N", "repeat", "order_in_job", "kind",
    "forward", "label", "run_exit", "status", "failure_class", "failure_detail", "execute_s", "allocated_peak_gib",
    "reserved_peak_gib", "memory_counter", "coords_finite", "output_samples", "output_tokens", "samples", "trunk_passes", "steps", "seed",
    "cuda_graph", "precision", "allocator", "kernels", "software", "native_source", "input_file_sha256",
    "sequence_sha256", "msa_sha256", "source_batch_sha256", "checkpoint_sha256", "run_start", "run_end", "link_text",
    "expected_link", "window_samples", "busy_samples", "busy_gen", "busy_width", "busy_below_link", "card_of_record",
    "on_card_of_record", "pci_bus", "gpu_uuid", "node", "driver", "other_jobs_of_ours", "other_users_on_node",
    "other_h100_in_use", "collector_accepted", "collector_reason", "accepted", "reasons", "probe_dir", "job_end",
    "commit"]
# The columns of the OpenFold3 part and the graph, after the earlier ones, so that the earlier header stays a prefix
# of the new one: the chemical component file and the alignment depth of the OpenFold3 arms (stop rule 8 of that
# part), the chunk tuner's caught trials and the control's host offload (decision rules 3 and 5), and the record of
# BioIR's CUDA graph with the peaks before BioIR's resets of the peak counters.
EXTRA_COLUMNS = ["ccd_sha256", "msa_depth", "chunk_trials_caught", "confidence_offload", "graph_record",
                 "allocated_peak_before_resets_gib", "reserved_peak_before_resets_gib"]
TIMING_COLUMNS += EXTRA_COLUMNS
PROBE_COLUMNS = [
    "gpu", "kind", "job", "job_name", "queue_line", "arm", "program", "control", "label", "probe", "N", "steps",
    "variant", "status", "end", "failure_class", "failure_stage", "failure_detail", "reserved_unallocated_gib",
    "allocated_peak_gib",
    "reserved_peak_gib", "execute_s", "cold_s", "wall_s", "forwards", "coords_finite", "output_samples",
    "output_tokens", "samples", "trunk_passes", "seed", "cuda_graph", "precision", "allocator", "kernels", "software",
    "native_source", "input_file_sha256", "sequence_sha256", "msa_sha256", "source_batch_sha256",
    "checkpoint_sha256", "host_max_rss_gib", "host_oom_kills", "killed_by_timeout", "timeout_s", "pci_bus", "gpu_uuid",
    "node", "driver", "card_pinned", "other_users_on_node", "other_h100_in_use", "job_largest_fit",
    "job_smallest_failure", "job_end", "checks", "probe_dir", "commit"] + EXTRA_COLUMNS


def g4(x):
    return stage1.g4(x)


def g1(x):
    return "" if x is None or x == "" else round(float(x), 1)


def reserved_unallocated(line):
    """The memory that PyTorch held reserved but unallocated when an allocation failed, in GiB, from its message, as
    the driver reads it (benchmarks/fuse/ceiling_probe.py:415-416,1332-1342). '' when the message gives none, as when
    Boltz-2 caught the error and skipped its input (benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:1123-1128)."""
    hits = RNBA_RE.findall(line or "")
    if not hits:
        return ""
    value, unit = hits[-1]
    return round(float(value) * UNIT[unit] / GIB, 2)


# ---- the queue and its records -----------------------------------------------------------------------------------

def part_of(name):
    """The part of a job: its name less the length and the repeat of a time job, such as t2h-time, t2x-time-OF3p2,
    t2x-time-graph or t2g-time, or the whole name of any other job."""
    return re.sub(r"-n\d+(?:-r\d+)?$", "", name)


def read_queue(queue, submitted):
    """Every sbatch line of the queue with its job: the name, kind, arm, length, repeat, folder and commit of the line,
    and the job ID of the .submitted record (None before the throttle submits it). Returns (lines, cluster run root)."""
    subs = stage1.read_submitted(submitted, queue if stage1.CHAIN_RECORD.fullmatch(Path(submitted).name) else None)
    by_line = {s["line"]: s for s in subs.values()}
    lines, roots = [], set()
    for i, text in enumerate(Path(queue).read_text().splitlines(), 1):
        if not text.startswith("sbatch "):
            continue
        opts, env, script, argv = parse_sbatch(text)
        name = str(opts.get("-J", ""))
        m = job_name(name)
        if not m:
            raise SystemExit(f"{queue} line {i}: {name!r} is no job of a Tier 2 queue of this layout")
        kind = m["step"] or "time"
        if kind == "time" and m["r"] is None and m["block"] != "graph":
            raise SystemExit(f"{queue} line {i}: {name} names no repeat")
        repeat = int(m["r"]) if m["r"] else 1 if kind == "time" else None   # the graph job runs one repeat
        if kind == "time" and str(env.get("TIMING_FIRST_REPEAT", repeat)) != str(repeat):
            raise SystemExit(f"{queue} line {i}: {name} runs repeat {env['TIMING_FIRST_REPEAT']}, not {repeat}")
        folder = Path(env.get("TIMING_ROOT") or env.get("CEILING_RUN_ROOT") or "")
        if not folder.is_absolute():
            raise SystemExit(f"{queue} line {i}: {name} names no folder")
        # timing/n<N>/r<r>, or timing/<block>/n<N>/r<r> for a time job of the OpenFold3 part
        root = folder.parents[3 if m["block"] else 2] if kind == "time" else folder.parents[1]
        roots.add(root)
        sub = by_line.get(i)
        if sub is not None and sub["name"] != name:
            raise SystemExit(f"{submitted}: line {i} submitted {sub['name']}, but the queue names {name}")
        arms = list(argv[2:]) if kind == "time" else [m["arm"]]
        lines.append(dict(line=i, name=name, prefix=m["prefix"], part=part_of(name), kind=kind, arm=m["arm"] or "",
                          arms=arms, N=int(m["n"]) if m["n"] else None, repeat=repeat,
                          folder=folder, monitor=Path(env.get("SF_MONITOR_DIR") or folder / "monitor"),
                          commit=env.get("CEILING_COMMIT", ""), pin=env.get("SF_REQUIRE_PCI_BUS", ""),
                          gres=str(opts.get("--gres", "")), job=sub["job"] if sub else None))
    if len(roots) != 1:
        raise SystemExit(f"{queue}: the lines name {len(roots)} run folders, not one: {sorted(map(str, roots))}")
    jobs = {x["job"] for x in lines if x["job"]}
    stray = sorted(set(subs) - jobs)
    if stray:
        raise SystemExit(f"{submitted}: jobs {stray} match no sbatch line of {queue}")
    return lines, roots.pop()


def log_facts(path):
    """What a job's Slurm log says about its end."""
    text = path.read_text(errors="replace") if path is not None and path.is_file() else None
    if text is None:
        return dict(present=False, done=False, time_marks=0, skips=[], stops=[], fails=[], notes=[])
    return dict(present=True, done=bool(re.search(r"^== done ", text, re.M)),
                time_marks=len(stage1.TIME_MARK.findall(text)), skips=re.findall(r"^SKIP: (.*)$", text, re.M),
                stops=re.findall(r"^stop reason : (.*)$", text, re.M),
                fails=re.findall(r"^((?:FAIL|STOP): .*)$", text, re.M),
                notes=re.findall(r"^== (bracket .*not needed|no length failed .*)$", text, re.M))


def isotime(text):
    try:
        return datetime.fromisoformat(str(text).strip())
    except ValueError:
        return None


def node_blocks(path):
    """Each sample of a node log (job_monitor.sh:75-81): its time and every running job on the node."""
    if path is None or not path.is_file():
        return None
    blocks = []
    for chunk in re.split(r"^== ", path.read_text(errors="replace"), flags=re.M)[1:]:
        rows = chunk.splitlines()
        when = isotime(rows[0]) if rows else None
        if when is None:
            continue
        jobs = []
        for row in rows[1:]:
            f = row.split(maxsplit=7)
            if len(f) >= 7 and f[0].isdigit() and f[3] == "RUNNING":
                jobs.append(dict(job=f[0], user=f[1], gres=f[5]))
        blocks.append((when, jobs))
    return blocks


def other_users(blocks, start, end):
    """(text, other H100 in use) of the other users' jobs in the window: the most cards of each type that each user
    held at once. The window holds the samples from the last one before its start to its end."""
    if blocks is None:
        return "no node log", ""
    if start is None or end is None:
        return "no time window", ""
    before = [b for b in blocks if b[0] <= start]
    inside = ([before[-1]] if before else []) + [b for b in blocks if start < b[0] <= end]
    if not inside:
        return "no node sample in the window", ""
    most = defaultdict(lambda: defaultdict(int))
    for _, jobs in inside:
        held = defaultdict(lambda: defaultdict(int))
        for j in jobs:
            if j["user"] == USER:
                continue
            cards = held[j["user"]]          # a job without a GPU still names its user
            if "gpu" not in j["gres"]:
                continue
            gres = j["gres"].removeprefix("gres/").removeprefix("gpu:")
            kind, _, count = gres.rpartition(":")
            if not count.isdigit():
                kind, count = gres, "1"
            cards[kind or "gpu"] += int(count)
        for user, cards in held.items():
            top = most[user]
            for kind, n in cards.items():
                top[kind] = max(top[kind], n)
    text = "; ".join(f"{user}: " + (", ".join(f"{k} {n}" for k, n in sorted(c.items())) or "no GPU")
                     for user, c in sorted(most.items()))
    return text or "none", "yes" if any("H100" in k for c in most.values() for k in c) else "no"


# ---- one record ----------------------------------------------------------------------------------------------------

def status_of(summary, probe):
    """The runner's status file of a probe and its folder, or the copy of the status that the driver's record keeps
    (ceiling_probe.py:1038-1039)."""
    if not probe.get("dir"):
        return probe.get("native_status") or {}, None
    pdir = summary.parent / Path(probe["dir"]).name
    path = pdir / "status.json"
    if path.is_file():
        return json.loads(path.read_text()), pdir
    return probe.get("native_status") or {}, pdir


def is_bioir(st):
    """BioIR Boltz-2, with or without its graph, or BioIR OpenFold3 preview2: one runner and one status layout."""
    return st.get("program") in ("bioir-boltz2", "bioir-openfold3-preview2")


def is_of3_control(st):
    """Native OpenFold3 0.4.3, the control of the OpenFold3 part (tools/openfold3_reference/p2.py)."""
    return st.get("program") == "openfold3-p2"


def of3_settings(st):
    """The control's settings from its wrapper's record of the resolved model (tools/openfold3_reference/p2.py:448-458),
    which refuses any count that differs from the request (p2.py:460-463), and its seed from the runner's file, which
    the predict step checks (p2.py:446-447). The wrapper sets no CUDA graph, so a run with a runtime record ran none."""
    run = st.get("runtime") or {}
    seeds = ((st.get("runner_yaml") or {}).get("experiment_settings") or {}).get("seeds") or []
    recycles = run.get("num_recycles")
    return dict(samples=run.get("samples"), trunk_passes=None if recycles is None else recycles + 1,
                steps=run.get("steps"), seed=seeds[0] if len(seeds) == 1 else None,
                warmup=(st.get("requested") or {}).get("warmup"), cuda_graph="no" if run else "")


def is_megafold(st):
    return st.get("program") == "megafold"


def settings_of(st):
    """samples, trunk passes, steps, seed, warm forward and CUDA graph, as the run resolved them."""
    req = st.get("requested") or {}
    if is_of3_control(st):
        return of3_settings(st)
    if is_megafold(st):
        # MegaFold's adapter resolves its own settings (tools/megafold_reference/adapter.py, resolve_settings)
        s = st.get("settings") or {}
        return dict(samples=s.get("samples"), trunk_passes=s.get("trunk_passes"), steps=s.get("num_sample_steps"),
                    seed=s.get("seed"), warmup=req.get("warmup"),
                    cuda_graph="" if not s else "yes" if s.get("cuda_graph") else "no")
    if is_bioir(st):
        s = st.get("settings") or {}
        args = s.get("runtime_args") or {}
        graph = s.get("cuda_graph_requested")
        return dict(samples=args.get("diffusion_samples"), trunk_passes=s.get("trunk_passes"),
                    steps=args.get("num_sampling_steps"), seed=args.get("sampling_seed"), warmup=req.get("warmup"),
                    cuda_graph="" if graph is None else "yes" if graph else "no")
    rs = st.get("resolved_settings") or {}
    run = rs.get("runtime") or {}
    args = run.get("predict_args") or {}
    return dict(samples=args.get("diffusion_samples"), trunk_passes=run.get("trunk_passes"),
                steps=args.get("sampling_steps"), seed=(rs.get("cli") or {}).get("seed"), warmup=req.get("warmup"),
                cuda_graph="no" if run else "")


def bf16_modules(config, path=(), parent=None):
    """The top modules of a BioIR configuration that hold BF16, as paths: a module counts when its parent does not."""
    out = []
    dtype = config.get("dtype")
    if dtype == "bfloat16" and parent != "bfloat16" and path:
        out.append("/".join(path))
    for key, value in config.items():
        if isinstance(value, dict):
            out += bf16_modules(value, path + (key,), dtype or parent)
    return out


def precision_of(st):
    if is_of3_control(st):
        run = st.get("runtime") or {}
        if not run.get("trainer_precision"):
            return ""
        return (f"Lightning {run['trainer_precision']}, autocast {'on' if run.get('autocast_enabled') else 'off'}, "
                f"float32 matmul precision {run.get('float32_matmul_precision')}")
    if is_megafold(st):
        return (st.get("settings") or {}).get("precision", "")
    if is_bioir(st):
        config = st.get("resolved_config") or {}
        if not config:
            return ""
        mods = bf16_modules(config)
        text = f"BF16 in {', '.join(mods)}; float32 elsewhere" if mods else "float32"
        types = ((st.get("dispatch") or {}).get("model") or {}).get("parameter_dtypes") or {}
        if types:
            text += "; parameters " + ", ".join(f"{n} {k.removeprefix('torch.')}" for k, n in sorted(types.items()))
        return text
    rs = st.get("resolved_settings") or {}
    run = rs.get("runtime") or {}
    if not run.get("trainer_precision"):
        return ""
    text = (f"Lightning {run['trainer_precision']}, autocast "
            f"{str(run.get('autocast_dtype')).removeprefix('torch.') if run.get('autocast_enabled') else 'off'}")
    cli = rs.get("cli") or {}
    if "use_bfloat16" in cli:
        text += f", --use_bfloat16 {'on' if cli['use_bfloat16'] else 'off'}"
    return text


def allocator_of(st):
    if "allocator" not in st:
        return ""
    return ALLOCATOR.get(st["allocator"], st["allocator"])


def of3_kernels(st, forward=None):
    """The control's kernel calls in one forward, or over the process when forward is None (p2.py:264-284,421-423,
    489). cuEquivariance counts each call by its path, accelerated or PyTorch's fallback ("torch")."""
    if forward is None:
        counts, scope = st.get("kernel_counts") or {}, "over the process"
    else:
        each = st.get("kernel_forwards") or []
        if forward >= len(each):
            return ""
        counts, scope = each[forward], f"in forward {forward + 1}"
    if not counts:
        return ""
    parts = [f"{plain} {counts.get(f'cueq.{key}.accelerated', 0)} accelerated and "
             f"{counts.get(f'cueq.{key}.torch', 0)} fallback calls"
             for key, plain in (("triangle_attention", "triangle attention"),
                                ("triangle_multiplication", "triangle multiplication"))]
    return (f"cuEquivariance {'; '.join(parts)}; DeepSpeed Evoformer attention "
            f"{counts.get('deepspeed.evoformer_attention', 0)} and PyTorch attention {counts.get('torch.attention', 0)} "
            f"calls ({scope})")


def kernels_of(st, forward=None):
    """The kernel calls of the run: BioIR's per forward (all forwards when forward is None), native OpenFold3's per
    forward, MegaFold's in each model forward of a call (of all calls when forward is None), native Boltz-2's and
    LMI4Boltz's over their process."""
    if is_of3_control(st):
        return of3_kernels(st, forward)
    if is_megafold(st):
        calls = st.get("calls") or []
        chosen = calls if forward is None else calls[forward:forward + 1]
        counts = [f.get("triton_calls", 0) for each in chosen for f in each]
        if not counts:
            return ""
        scope = (f"over {len(calls)} call{'' if len(calls) == 1 else 's'}" if forward is None else
                 f"in call {forward + 1}")
        return (f"MegaFold's Triton attention kernel: {', '.join(map(str, counts))} calls in {len(counts)} model "
                f"forwards ({scope})")
    if is_bioir(st):
        d = st.get("dispatch") or {}
        each = d.get("forwards") or []
        if forward is None:
            counts, scope = d.get("totals") or {}, f"over {len(each)} forward{'' if len(each) == 1 else 's'}"
        elif forward < len(each):
            counts, scope = each[forward], f"in forward {forward + 1}"
        else:
            return ""
        gates = ", ".join(f"{k.split('.', 1)[1]} {v}" for k, v in sorted(counts.items())
                          if k.startswith("dual_gemm_x0_x1."))
        return (f"CuTeDSL triangle attention {counts.get('triangle_attention.cuda', 0)} and pair attention "
                f"{counts.get('pairwise_attention.cuda', 0)} calls on CUDA; fused triangle-multiplication gates "
                f"{gates or 'none'} ({scope})")
    use = st.get("kernel_use") or {}
    counts = st.get("counts") or {}
    if not use and counts:
        # a failed forward keeps the counters but not their summary (tools/boltz2_reference/adapter.py:148-158,403-408)
        use = {k: dict(accelerated_calls=counts.get(f"cueq.{k}.accelerated_dispatches", 0),
                       torch_fallback_calls=counts.get(f"cueq.{k}.torch_fallback", 0))
               for k in ("triangle_attention", "triangle_multiplicative_update")}
    if not use:
        return ""
    n = len(st.get("forwards") or [])
    parts = []
    for key, plain in (("triangle_attention", "triangle attention"),
                       ("triangle_multiplicative_update", "triangle multiplication")):
        u = use.get(key) or {}
        parts.append(f"{plain} {u.get('accelerated_calls', 0)} accelerated and "
                     f"{u.get('torch_fallback_calls', 0)} fallback calls")
    return f"cuEquivariance {'; '.join(parts)} (over the process's {n} forward{'' if n == 1 else 's'})"


def kernel_problem(arm, st, forward):
    """Why the arm's required kernels did not run, or ''. Native Boltz-2 needs both cuEquivariance primitives on their
    accelerated path, and each BioIR arm its CuTeDSL triangle attention on CUDA (the gate's stop rules 4 and 5 of Tier 2
    on the H100). Native OpenFold3 needs both accelerated cuEquivariance primitives and DeepSpeed's Evoformer attention
    in the forward (stop rule 3 of the OpenFold3 part). Its record's gpu_dispatch_verified says nothing, as its
    wrapper always writes it (p2.py:517), so only the counts decide (p2.py:305-312)."""
    if arm == plan.OF3_CONTROL:
        each = st.get("kernel_forwards") or []
        counts = each[forward] if forward < len(each) else {}
        missing = [k for k in OF3_KERNELS if counts.get(k, 0) < 1]
        return f"no {' and no '.join(missing)} call in forward {forward + 1}" if missing else ""
    if arm == plan.CONTROL:
        use = st.get("kernel_use") or {}
        missing = [k for k in ("triangle_attention", "triangle_multiplicative_update")
                   if not (use.get(k) or {}).get("accelerated_calls")]
        return f"no accelerated cuEquivariance call of {' and '.join(missing)}" if missing else ""
    if arm in BIOIR_ARMS:
        each = (st.get("dispatch") or {}).get("forwards") or []
        calls = (each[forward] if forward < len(each) else {}).get("triangle_attention.cuda", 0)
        if st.get("gpu_dispatch_verified") is not True or not calls:
            return f"BioIR's CuTeDSL triangle attention made no CUDA call in forward {forward + 1}"
    if arm in (MEGAFOLD, MEGAFOLD_BATCH):
        # MegaFold's Triton attention kernel in each model forward of the call (the gate's stop rule 2 of its part).
        # A call holds one forward per sample, or one forward of the batch with --one-batch (adapter.py:82-93)
        calls = st.get("calls") or []
        each = calls[forward] if forward < len(calls) else []
        want = (st.get("settings") or {}).get("forwards_per_call") or settings_of(st)["samples"] or SAMPLES
        if len(each) != want or not all(f.get("triton_calls") for f in each):
            return f"MegaFold's Triton attention kernel was not called in each of the {want} forwards of call {forward + 1}"
        # MegaFold's second-order sampler calls its denoiser 2 S - 1 times in S steps, 399 at Tier 2's 200 steps
        # (benchmarks-models/megafold/megafold/model/megafold.py:2959-2974). Each other Tier 2 program calls it once per step.
        steps = settings_of(st)["steps"] or STEPS
        if any(f.get("denoiser_calls") != 2 * steps - 1 for f in each):
            got = ", ".join(str(f.get("denoiser_calls")) for f in each)
            return (f"MegaFold's sampler made {got} denoiser calls in the forwards of call {forward + 1}, not "
                    f"{2 * steps - 1} each for {steps} steps")
    return ""


def software_of(st):
    v = st.get("versions") or {}
    if not v:
        return ""
    if is_megafold(st):
        return (f"PyTorch {v.get('torch')} for CUDA {v.get('torch_cuda')}, Triton {v.get('triton')}, "
                f"DeepSpeed {v.get('deepspeed')}, NumPy {v.get('numpy')}")
    def recorded(*keys):
        # A failed OpenFold3 probe's status holds cuequivariance-torch and no CUDA build or Triton
        found = [v[k] for k in keys if v.get(k) is not None]
        return found[0] if found else None if any(k in v for k in keys) else "not recorded"

    parts = [f"PyTorch {recorded('torch')} for CUDA {recorded('torch_cuda')}", f"Triton {recorded('triton')}",
             f"cuEquivariance {recorded('cuequivariance', 'cuequivariance-torch')}"]
    if v.get("nvidia-cutlass-dsl"):
        parts.append(f"CuTe DSL {v['nvidia-cutlass-dsl']}")
    if v.get("bionemo-ir"):
        parts.append(f"BioIR {v['bionemo-ir']}")
    if v.get("boltz"):
        parts.append(f"boltz {v['boltz']}")
    if v.get("deepspeed"):
        parts.append(f"DeepSpeed {v['deepspeed']}")
    if v.get("openfold3"):
        parts.append(f"OpenFold3 {v['openfold3']}")
    return ", ".join(parts)


def source_of(st):
    s = st.get("native_source") or {}
    return f"{s.get('release') or 'commit'} at {str(s.get('commit', ''))[:12]}" if s else ""   # MegaFold has no release


def npz_shapes(path):
    """The shape of each array of an .npz file, read from its NPY headers alone (format versions 1 to 3)."""
    shapes = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                magic = f.read(8)
                if magic[:6] != b"\x93NUMPY":
                    raise ValueError(f"{path}: {name} is no NPY array")
                size = int.from_bytes(f.read(2 if magic[6] == 1 else 4), "little")
                header = ast.literal_eval(f.read(size).decode("latin1"))
            shapes[name[:-4]] = tuple(header["shape"])
    return shapes


def output_of(st, pdir):
    """(samples, tokens, why unknown) of the run's output: the native status, or the arrays of coords_raw.npz for BioIR
    (tools/bioir_reference/adapter.py:61-107,262-263) and for native OpenFold3, whose wrapper writes the same arrays
    (tools/openfold3_reference/p2.py:512-514). Native OpenFold3 must also name one structure file for each sample."""
    if is_bioir(st) or is_of3_control(st):
        path = pdir / "output" / "coords_raw.npz" if pdir is not None else None
        if path is None or not path.is_file():
            return None, None, "no coords_raw.npz in the mirror"
        shapes = npz_shapes(path)
        coords, tokens = shapes.get("coords") or (), shapes.get("token_residue") or ()
        samples = coords[1] if len(coords) == 4 else None
        files = len(st.get("structures") or [])
        if is_of3_control(st) and files != samples:
            return samples, None, f"coords_raw.npz holds {samples} samples and the record names {files} structures"
        return samples, (tokens[0] if len(tokens) == 1 else None), ""
    out = st.get("output") or {}
    return out.get("samples"), out.get("token_count"), "" if out else "no output record"


def input_of(st, probe):
    ci = st.get("converted_input") or {}
    return dict(input_file_sha256=probe.get("batch_sha256") or ci.get("input_sha256") or "",
                sequence_sha256=ci.get("sequence_sha256", ""), msa_sha256=ci.get("msa_sha256", ""),
                source_batch_sha256=ci.get("source_batch_sha256", ""), input_tokens=ci.get("tokens"))


def expected_checkpoint(arm):
    """The checkpoint of an arm's model: of3-p2-155k.pt for both OpenFold3 arms and the port's, the released
    boltz2_conf.ckpt for the Boltz-2 arms."""
    return OF3_CHECKPOINT if arm in plan.OF3_ARMS + OF3_PORT_ARMS else CHECKPOINT


def checkpoint_name(arm):
    return "of3-p2-155k.pt" if arm in plan.OF3_ARMS + OF3_PORT_ARMS else "boltz2_conf.ckpt"


def checkpoint_of(st):
    """The SHA-256 of the checkpoint that the run loaded. A BioIR run that fails in its forward records no weights, as
    its adapter returns them after the forward only (tools/bioir_reference/adapter.py:264-266). Its status still keeps
    the digest that BioIR checked against the file before it loaded it (tools/bioir_reference/assets.py:31-39,93-94).
    MegaFold loads no checkpoint, so its column holds the SHA-256 of the random weights that it built."""
    if is_megafold(st):
        return (st.get("random_weights") or {}).get("sha256") or ""
    return ((st.get("checkpoint") or {}).get("sha256") or st.get("weights_sha256")
            or ((st.get("assets") or {}).get("checkpoint") or {}).get("sha256") or "")


# ---- the OpenFold3 part and BioIR's CUDA graph ---------------------------------------------------------------------

def of3_input(st):
    """(SHA-256 of the chemical component file, alignment depth) that an OpenFold3 run checked before its forward:
    the control's in its runtime record, BioIR's and the port's at the top of its status
    (tools/bioir_reference/adapter.py:303-314, benchmarks/run/openfold3_model.py:543-544). ('', '') for any other program."""
    where = (st.get("runtime") or {}) if is_of3_control(st) else st
    if not (is_of3_control(st) or st.get("program") in ("bioir-openfold3-preview2", OF3_PORT_PROGRAM)):
        return "", ""
    depth = where.get("msa_depth")
    return (where.get("ccd_in_use") or {}).get("sha256", ""), "" if depth is None else depth


def of3_input_problems(st):
    """Each value of stop rule 8 of the OpenFold3 part that differs from the approved one: the chemical component file
    and the alignment depth of 2 rows. A run that failed before its forward may record neither."""
    ccd, depth = of3_input(st)
    out = []
    if ccd and ccd != OF3_CCD:
        out.append(f"chemical component file {ccd[:12]}, not the approved {OF3_CCD[:12]}")
    if depth != "" and depth != OF3_MSA_DEPTH:
        out.append(f"alignment depth {depth}, not {OF3_MSA_DEPTH}")
    return out


def chunk_trials_caught(st):
    """The trials of native OpenFold3's chunk tuner that failed and that the tuner caught, over the process
    (tools/openfold3_reference/p2.py:286-303). '' for any other program. Decision rule 5 of the OpenFold3 part keeps a
    run with a caught trial out of the memory curve and every memory ratio."""
    if not is_of3_control(st):
        return ""
    return sum(t.get("caught") is not None for c in st.get("chunk_tuning") or [] for t in c.get("trials") or [])


def confidence_offload(st):
    """Whether native OpenFold3 moved its confidence tensors to host memory: OpenFold3 0.4.3 does so when its
    confidence heads take the offload and the input holds more tokens than the cutoff, or no cutoff is set
    (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/projects/of3_all_atom/model.py:152-163,
    config/model_setting_presets.yml:10-21). The control's record holds both settings and its token count. '' for any
    other program or a run without the record."""
    run = (st.get("runtime") or {}) if is_of3_control(st) else {}
    offload = (run.get("memory_eval") or {}).get("offload_inference") or {}
    tokens = run.get("token_count")
    if not offload or tokens is None:
        return ""
    cutoff = offload.get("token_cutoff")
    return "yes" if offload.get("confidence_heads") and (cutoff is None or tokens > cutoff) else "no"


def graph_forwards(st):
    """The guard's record of BioIR's CUDA graph in each forward (tools/bioir_reference/dispatch.py:240-273), or []."""
    return ((st.get("dispatch") or {}).get("graph") or {}).get("per_forward") or []


def graph_text(g):
    return (f"{g.get('calls', 0)} calls, {g.get('eager_calls', 0)} eager, {g.get('replays', 0)} replays, "
            f"{g.get('peak_resets', 0)} peak resets")


def graph_problem(st, forward):
    """Why the forward did not replay BioIR's graph, or '': the guard's record needs a call, no eager call and a replay
    (stop rule 7 of the OpenFold3 part, tools/bioir_reference/dispatch.py:246-262)."""
    each = graph_forwards(st)
    if forward >= len(each):
        return f"no record of the CUDA graph in forward {forward + 1}"
    g = each[forward]
    if g.get("calls", 0) < 1 or g.get("eager_calls", 0) or g.get("replays", 0) < 1:
        return f"forward {forward + 1} did not replay its CUDA graph alone: {graph_text(g)}"
    return ""


def graph_peaks(st, forward, f):
    """(allocated, reserved, before resets) of a forward: the larger of the forward's own peak and the peak before
    BioIR's resets of the peak counters, which its graph's warmup calls make (the gate's results plan of the OpenFold3
    part, dispatch.py:216-220). A forward without that record keeps its own peaks. A forward that made no reset has no
    peak before one: the guard writes 0 there (dispatch.py:247), so its before-resets columns stay empty."""
    each = graph_forwards(st)
    g = each[forward] if forward < len(each) else {}
    if not g or f is None:
        return (f or {}).get("allocated_peak_gib"), (f or {}).get("reserved_peak_gib"), ("", "")
    before = ((g.get("allocated_peak_before_reset_gib"), g.get("reserved_peak_before_reset_gib"))
              if g.get("peak_resets", 0) else (None, None))
    own = (f.get("allocated_peak_gib"), f.get("reserved_peak_gib"))
    peaks = [max(x for x in (a, b) if x is not None) if a is not None or b is not None else None
             for a, b in zip(own, before)]
    return peaks[0], peaks[1], tuple(g4(x) if x is not None else "" for x in before)


def extra_facts(st, forward=None):
    """The columns of EXTRA_COLUMNS that the status gives, for one forward or, when forward is None, the run."""
    ccd, depth = of3_input(st)
    each = graph_forwards(st)
    scope = each if forward is None else each[forward:forward + 1]
    return dict(ccd_sha256=ccd, msa_depth=depth, chunk_trials_caught=chunk_trials_caught(st),
                confidence_offload=confidence_offload(st), graph_record="; ".join(graph_text(g) for g in scope))


def planned_order(line):
    """The order of the arms that the plan gives the time job of a queue line, or None for a part that the collector
    does not know: Tier 2 on the H100 rotates its arms (queues.time_order), the time set and the graph block keep
    af3_time.ORDERS and af3_time.GRAPH_ORDERS, the OpenFold3 jobs queues.EXTRAS_TIME_ORDER, the graph job
    queues.GRAPH_ARMS, a MegaFold time job MegaFold alone, and a curve job the order of its length (curves.py)."""
    r, part = line["repeat"], line["part"]
    return {f"{plan.PREFIX}-time": lambda: plan.time_order(line["arms"], r),
            f"{af3_time.PREFIX}-time": lambda: af3_time.ORDERS.get(r),
            f"{af3_time.GRAPH_PREFIX}-time": lambda: af3_time.GRAPH_ORDERS.get(r),
            f"{plan.EXTRAS_PREFIX}-time-OF3p2": lambda: plan.EXTRAS_TIME_ORDER.get(r),
            f"{plan.EXTRAS_PREFIX}-time-graph": lambda: plan.GRAPH_ARMS,
            f"{plan.MEGAFOLD_PREFIX}-time": lambda: (plan.MEGAFOLD_ARM,)}.get(part, lambda: curves.planned_order(part, line.get("N")))()


def requested_settings(st):
    """samples, trunk passes, steps and seed as the runner requested them (tools/tier2_reference/runner.py:111,182): a
    trunk pass runs once more than the recycles."""
    req = st.get("requested") or {}
    recycles = req.get("recycles")
    return dict(samples=req.get("samples"), trunk_passes=None if recycles is None else recycles + 1,
                steps=req.get("steps"), seed=req.get("seed"))


def setting_problems(s, seed=True, samples=SAMPLES):
    """Each resolved setting that differs from the plan: 5 samples, 4 trunk passes, 200 steps and seed 1. StreamFold
    records no seed, so its rows pass seed=False. The diagnostic's rows pass their own sample count (expected_samples)."""
    want = dict(samples=samples, trunk_passes=TRUNK_PASSES, steps=STEPS, **({"seed": SEED} if seed else {}))
    return [f"{k.replace('_', ' ')} {s[k] if s[k] is not None else 'not resolved'}, not {v}"
            for k, v in want.items() if s[k] != v]


def expected_samples(label):
    """The samples of a run by its driver label: 1 for the diagnostic's labels that end in -samples1, else Tier 2's 5."""
    match = SAMPLES_LABEL.search(label or "")
    return int(match[1]) if match else SAMPLES


def weights_problems(st, reference):
    """Each break of MegaFold's weights rule. MegaFold builds random weights from its arm's seed, and every MegaFold run
    must build the weights of the queue's MegaFold smoke, whose SHA-256 is reference (the gate's stop rule 6 of its
    part). Every other arm loads the checkpoint of its model (expected_checkpoint)."""
    weights = st.get("random_weights") or {}
    problems = []
    if weights.get("seed") != MEGAFOLD_SEED:
        problems.append(f"random weights from seed {weights.get('seed')}, not {MEGAFOLD_SEED}")
    if not reference:
        problems.append("no smoke of MegaFold in this queue names the SHA-256 of its random weights")
    elif weights.get("sha256") != reference:
        problems.append(f"random weights {str(weights.get('sha256'))[:12]}, not the smoke's {reference[:12]}")
    return problems


def chunk_problems(st, fit, flags=True):
    """Each break of the flags rule of LMI4Boltz with the preprint's chunk flags (the gate's stop rule 2 of that
    search). The record must name the flags of the entry, its command line must end in their six words, and LMI4Boltz
    must resolve them (tools/lmi4boltz_reference/chunk.py). Every triangle layer must select cuEquivariance, as its
    use_kernels counts show (tools/boltz2_reference/adapter.py:190-200), so the two triangle flags change no kernel
    (benchmarks-models/lmi4boltz/src/boltz/model/layers/triangular_attention/attention.py:157-174, layers/triangular_mult.py:91-105),
    and a fit must call no fallback (adapter.py:317-323 does not stop on one). flags=False keeps the kernel rule only."""
    from tools.lmi4boltz_reference.chunk import CHUNK_FLAGS, chunk_argv, resolved_problems

    problems = []
    if flags and st.get("lmi_chunk_flags") != CHUNK_FLAGS:
        problems.append(f"the record names the chunk flags {st.get('lmi_chunk_flags')}, not {CHUNK_FLAGS}")
    if flags and (st.get("argv") or [])[-6:] != chunk_argv():
        problems.append("the native command line does not end in the six words of the chunk flags")
    problems += resolved_problems(st, fit) if flags else []
    counts = st.get("counts") or {}
    off = sum(v for k, v in counts.items() if k.endswith(".use_kernels=False"))
    if off:
        problems.append(f"{off} triangle-layer calls without cuEquivariance")
    if fit:
        use = st.get("kernel_use") or {}
        for name in ("triangle_attention", "triangle_multiplicative_update"):
            u = use.get(name) or {}
            if not u.get("accelerated_calls") or u.get("torch_fallback_calls"):
                problems.append(f"cuEquivariance {name}: {u.get('accelerated_calls', 0)} accelerated and "
                                f"{u.get('torch_fallback_calls', 0)} fallback calls")
    return problems


# ---- StreamFold and official AF3 -------------------------------------------------------------------------------------

def arm_kind(arm):
    """The driver's kind of an arm: "rival" for a Tier 2 program, "streamfold" or "official" for StreamFold and official
    AF3 (benchmarks/fuse/ceiling_probe.py, ARMS). An arm that the driver does not know reads as a Tier 2 program."""
    return (DRIVER_ARMS.get(arm) or {}).get("kind", "rival")


def command_of(pdir):
    """The command and environment of a probe, from its command.json, or ([], {}) without one."""
    path = pdir / "command.json" if pdir is not None else None
    if path is None or not path.is_file():
        return [], {}
    data = json.loads(path.read_text())
    return [str(word) for word in data.get("cmd") or []], dict(data.get("env") or {})


def flag(cmd, name):
    """The word after a flag of a command, or None."""
    i = cmd.index(name) + 1 if name in cmd else len(cmd)
    return cmd[i] if i < len(cmd) else None


def af3_settings(kind, cmd):
    """samples, trunk passes, steps, seed, warm forward and CUDA graph of a StreamFold or official AF3 run, from the
    command that the driver built (benchmarks/fuse/ceiling_probe.py:904-925,941-956). A trunk pass runs once more than
    the recycles."""
    def number(name):
        value = flag(cmd, name)
        return int(value) if value is not None and value.isdigit() else None
    recycles = number("--recycles")
    s = dict(samples=number("--samples"), trunk_passes=None if recycles is None else recycles + 1,
             steps=number("--steps"))
    if not cmd:
        return dict(s, seed=None, warmup=None, cuda_graph="")
    if kind == "streamfold":
        return dict(s, seed=None, warmup="--no-warmup" not in cmd, cuda_graph="yes" if "--cuda-graph" in cmd else "no")
    return dict(s, seed=number("--seed"), warmup=number("--executions") == 2, cuda_graph="")


def af3_forwards(kind, st):
    """The cold and the warm forward of a StreamFold or official AF3 run, in the shape of a Tier 2 status's forwards.
    StreamFold's status keeps its first forward apart (benchmarks/run/official_model.py:663-670). Official AF3's cold run
    is its compilation and its first execution, and its warm run its second execution, as the driver counts them
    (benchmarks/fuse/ceiling_probe.py:1286-1301). A failed run gives one failed forward, so its failure goes to the
    cold row."""
    if not st:
        return []
    if st.get("status") != "fit":
        return [dict(allocated_peak_gib=st.get("allocated_peak_gib"), reserved_peak_gib=st.get("reserved_peak_gib"))]
    finite = st.get("coords_finite")
    if kind == "streamfold":
        cold = dict(execute_s=st.get("first_forward_s"), allocated_peak_gib=st.get("first_forward_allocated_gib"),
                    reserved_peak_gib=st.get("first_forward_reserved_gib"), coords_finite=finite)
        warm_s = st.get("execute_s")
    else:
        first, compile_s = (st.get("execute_seconds") or [st.get("execute_s")])[0], st.get("compile_s")
        cold = dict(execute_s=None if first is None or compile_s is None else compile_s + first,
                    allocated_peak_gib=st.get("first_execution_allocated_peak_gib"),
                    reserved_peak_gib=st.get("reserved_peak_gib"), coords_finite=finite)
        warm_s = st.get("warm_execute_s")
    warm = dict(execute_s=warm_s, allocated_peak_gib=st.get("allocated_peak_gib"),
                reserved_peak_gib=st.get("reserved_peak_gib"), coords_finite=finite)
    return [cold, warm]


def af3_facts(kind, st, probe, line, summary, cmd, env):
    """The columns of a StreamFold or official AF3 run, as common_facts gives them for a Tier 2 program, its settings
    and its input. Its input is the Tier 1 batch, which is also the source batch of the Tier 2 programs' inputs
    (tools/tier2_reference/inputs.py:110-132)."""
    s = af3_settings(kind, cmd)
    batch = probe.get("batch_sha256") or ""
    data = json.loads(summary.read_text()) if summary else {}
    if kind == "streamfold":
        allocator = ALLOCATOR.get(st.get("allocator"), st.get("allocator") or "")
        software = f"PyTorch {st['torch']}" if st.get("torch") else ""
        kernels = (f"kernels {flag(cmd, '--kernels')}, triangle-multiplication contraction "
                   f"{st.get('trimul_contraction') or flag(cmd, '--trimul-contraction') or 'not recorded'}") if cmd else ""
        source, tokens = "", st.get("num_tokens")
    else:
        xla = " ".join(f for f in env.get("XLA_FLAGS", "").split() if not f.startswith("--xla_dump"))
        allocator = (f"XLA pool of {env.get('XLA_CLIENT_MEM_FRACTION', 'an unrecorded fraction')} of the card"
                     + (f", XLA_FLAGS {xla}" if xla else "")) if env else ""
        software, kernels = "", f"flash attention {flag(cmd, '--flash-attention')}" if cmd else ""
        source = f"AlphaFold 3 at {str(data.get('af3_revision', ''))[:12]}" if data.get("af3_revision") else ""
        tokens = int(flag(cmd, "--seq-len")) if (flag(cmd, "--seq-len") or "").isdigit() else None
    facts = dict(
        gpu=probe.get("gpu") or st.get("gpu") or "", samples=s["samples"] if s["samples"] is not None else "",
        trunk_passes=s["trunk_passes"] if s["trunk_passes"] is not None else "",
        seed=s["seed"] if s["seed"] is not None else "", cuda_graph=s["cuda_graph"], precision="", allocator=allocator,
        software=software, native_source=source, checkpoint_sha256="", pci_bus=probe.get("pci_bus") or "",
        gpu_uuid=probe.get("gpu_uuid") or "", node=probe.get("node") or "", driver=probe.get("driver") or "",
        commit=line["commit"], input_file_sha256=batch, sequence_sha256="", msa_sha256="", source_batch_sha256=batch)
    return facts, s, dict(source_batch_sha256=batch, input_tokens=tokens), kernels


def common_facts(st, probe, line):
    """The columns that both files take from one probe record and its status file."""
    s = settings_of(st)
    inp = input_of(st, probe)
    return dict(
        gpu=probe.get("gpu") or st.get("gpu") or "", samples=s["samples"] if s["samples"] is not None else "",
        trunk_passes=s["trunk_passes"] if s["trunk_passes"] is not None else "",
        seed=s["seed"] if s["seed"] is not None else "", cuda_graph=s["cuda_graph"], precision=precision_of(st),
        allocator=allocator_of(st), software=software_of(st), native_source=source_of(st),
        checkpoint_sha256=checkpoint_of(st), pci_bus=probe.get("pci_bus") or "", gpu_uuid=probe.get("gpu_uuid") or "",
        node=probe.get("node") or "", driver=probe.get("driver") or "", commit=line["commit"],
        **{k: v for k, v in inp.items() if k != "input_tokens"}), s, inp


# ---- the time rows -------------------------------------------------------------------------------------------------

def collector_rows(root):
    """tier1_queues.py collect on the time folders: its rows by (timing folder, repeat, record label or run ID, N)."""
    rows = {}
    if not root.is_dir():
        return rows
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "collect.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            TQ.collect(argparse.Namespace(root=str(root), out=str(out)))
        for path in (out, out.with_name("collect_rejected.csv")):
            for r in csv.DictReader(open(path, newline="")):
                key = (str(Path(r["timing root"]).resolve()), r["repeat"], r["arm"], r["N"])
                if key in rows:
                    raise SystemExit(f"two collector rows of {key}")
                rows[key] = r
    return rows


def run_summary(troot, run, job):
    """The probe record of one run of a time job, its summary file, or (None, None) when the run left none."""
    hits = []
    for path in sorted((troot / f"rep{run['repeat']}").glob(f"*/summary_*_j{job}.json")):
        data = json.loads(path.read_text())
        if data.get("arm") == run["id"] and data.get("input") == run["input"]:
            hits += [(p, path) for p in data.get("probes", []) if str(p.get("N")) == run["N"]]
    if len(hits) > 1:
        raise SystemExit(f"{troot}: run {run['id']} at {run['N']} in repeat {run['repeat']} has {len(hits)} records")
    return hits[0] if hits else (None, None)


class Collector:
    def __init__(self, mirror, queue, submitted, card="h100"):
        self.mirror, self.card = Path(mirror), card
        self.lines, self.run_root = read_queue(queue, submitted)
        self.problems, self.notes = [], []
        self.logs = {}

    def local(self, folder):
        """The mirror's copy of a cluster folder of the run root."""
        return self.mirror / Path(folder).relative_to(self.run_root)

    def relative(self, path):
        return str(Path(path).relative_to(self.mirror)) if path is not None else ""

    def log(self, line):
        if line["job"] not in self.logs:
            self.logs[line["job"]] = log_facts(self.local(line["folder"]) / f"slurm-{line['job']}.out")
        return self.logs[line["job"]]

    def megafold_weights(self):
        """The SHA-256 of the random weights that the queue's smoke of MegaFold built, or None without such a smoke.
        Two smokes with different weights are a problem."""
        if not hasattr(self, "_megafold_weights"):
            found = set()
            for line in self.lines:
                if line["kind"] != "smoke" or line["arm"] != MEGAFOLD or not line["job"]:
                    continue
                for summary in sorted(self.local(line["folder"]).glob(f"*/summary_*_j{line['job']}.json")):
                    for probe in json.loads(summary.read_text()).get("probes", []):
                        digest = (status_of(summary, probe)[0].get("random_weights") or {}).get("sha256")
                        if digest:
                            found.add(digest)
            if len(found) > 1:
                self.problems.append(f"the smokes of MegaFold built {len(found)} different random weights")
            self._megafold_weights = next(iter(found)) if len(found) == 1 else None
        return self._megafold_weights

    def commit_problem(self, probe, line, where):
        short = str(probe.get("commit") or "")   # git describe: <sha> or <tag>-<n>-g<sha>; -dirty and a bare tag (HEAD on a tag) fail
        if not (sha := re.fullmatch(r"(?:.+-\d+-g)?([0-9a-f]{7,40})", short)) or not line["commit"].startswith(sha[1]):
            text = f"{where}: the record names commit {short or 'none'}, the queue line {line['commit'][:12]}"
            self.problems.append(text)
            return text
        return ""

    def time_rows(self):
        lines = [x for x in self.lines if x["kind"] == "time"]
        collected = collector_rows(self.mirror / "timing")
        rows = []
        for line in lines:
            if line["job"] is None:
                self.notes.append(f"line {line['line']} ({line['name']}): not submitted yet")
                continue
            job, troot = line["job"], self.local(line["folder"])
            tsv = troot / f"runs_{job}.tsv"
            if not tsv.is_file():
                self.notes.append(f"job {job} ({line['name']}): no run record in the mirror; it may still run")
                continue
            runs = list(csv.DictReader(open(tsv, newline=""), delimiter="\t"))
            facts = self.log(line)
            order = [r["id"] for r in runs]
            want = line["arms"]   # the order of the job's arms on its sbatch line, which its runs keep
            planned = planned_order(line)
            if planned is None:
                self.problems.append(f"job {job} ({line['name']}): the part {line['part']} has no planned order")
            elif want != list(planned):
                self.problems.append(f"job {job} ({line['name']}): the line runs {want}, not the order "
                                     f"{list(planned)} of the plan of {line['part']}")
            if order != want[:len(order)]:
                self.problems.append(f"job {job} ({line['name']}): runs {order}, not the plan's order {want}")
            if len(runs) < len(want):
                self.notes.append(f"job {job} ({line['name']}): {len(runs)} of {len(want)} runs recorded")
            end = ("done: tier1_timing.sh wrote its last line" if facts["done"] else
                   "time limit" if facts["time_marks"] else
                   facts["fails"][-1] if facts["fails"] else "no end line in the Slurm log")
            mon = self.local(line["monitor"]) / f"gpu_{job}.csv"
            samples = list(csv.DictReader(open(mon, newline=""), skipinitialspace=True)) if mon.is_file() else []
            blocks = node_blocks(self.local(line["monitor"]) / f"node_{job}.log")
            iso = stage1.isolation_lines(troot)
            records = {}
            for k, run in enumerate(runs, 1):
                probe, summary = run_summary(troot, run, job)
                st, pdir = status_of(summary, probe) if probe else ({}, None)
                records[run["id"]] = (k, run, probe, summary, st, pdir)
            # the job's arms must fold one input: the Tier 2 programs one sequence, one alignment and one source
            # batch, and StreamFold and official AF3 that source batch itself
            inputs, sources = set(), set()
            for _, run, p, _, st, _ in records.values():
                if not (p and st):
                    continue
                if arm_kind(run["id"]) in AF3_KINDS:
                    sources.add(p.get("batch_sha256") or "")
                    continue
                i = input_of(st, p)
                inputs.add((i["sequence_sha256"], i["msa_sha256"], i["source_batch_sha256"], *of3_input(st)))
                sources.add(i["source_batch_sha256"])
            for arm, (k, run, probe, summary, st, pdir) in records.items():
                rows += self.time_run(line, run, k, probe, summary, st, pdir, collected, samples, blocks, iso, end,
                                      facts, len(inputs) > 1 or len(sources) > 1)
        return rows

    def time_run(self, line, run, k, probe, summary, st, pdir, collected, samples, blocks, iso, end, facts,
                 mixed_inputs):
        job, troot = line["job"], self.local(line["folder"])
        n = int(run["N"])
        arm = run["id"]
        win = samples[int(run["samples_from"]):int(run["samples_to"])]   # job_monitor.sh's rows (from, to]
        link = TQ.LINK_RE.search(run.get("link", ""))
        gen, width = (link.group(3), link.group(4)) if link else ("", "")
        busy = [r for r in win if stage1.is_busy(r)]
        wide = busy + [r for r in win if r["pstate"].strip() in ("P1", "P2") and float(r["utilization.gpu"]) >= 50]

        def below(b):
            return [r for r in b if int(r["pcie.link.gen.current"]) < int(LINK[0])
                    or int(r["pcie.link.width.current"]) < int(LINK[1])]
        low = below(busy)
        if link and tuple(map(int, link.group(1, 2, 5))) not in {(len(win), len(b), len(below(b))) for b in (busy, wide)}:
            raise SystemExit(f"{troot}: run {arm}: the link line {run['link']!r} and the {len(win)} monitor samples "
                             "disagree")
        buses = sorted({r["pci.bus_id"] for r in win})
        on_card = "yes" if buses and all(b.lower().endswith(plan.BUS) for b in buses) else "no"
        mine = [x for x in iso if x["job"] == job and x["repeat"] == run["repeat"]
                and x["args"].startswith(f"{arm} --lengths {run['N']} ")]
        users, h100 = other_users(blocks, isotime(run["start"]), isotime(run["end"]))
        label = probe["arm"] if probe else arm
        c = collected.get((str(troot.resolve()), run["repeat"], label, run["N"]))
        if c is None:
            raise SystemExit(f"{troot}: the collector gave no row of run {arm} at {run['N']}")
        base = dict(
            job=job, job_name=line["name"], queue_line=line["line"], arm=arm, control="yes" if arm in CONTROLS
            else "no", N=n, repeat=int(run["repeat"]), order_in_job=k, label=label, run_exit=run["exit"],
            run_start=run["start"], run_end=run["end"], link_text=run.get("link", ""),
            expected_link=f"generation {gen} x{width}" if link else "", window_samples=len(win),
            busy_samples=len(busy), busy_gen=stage1.span([int(r["pcie.link.gen.current"]) for r in busy]),
            busy_width=stage1.span([int(r["pcie.link.width.current"]) for r in busy], "x"),
            busy_below_link=len(low), card_of_record=plan.BUS, on_card_of_record=on_card,
            other_jobs_of_ours=mine[0]["others"] if mine else "none", other_users_on_node=users,
            other_h100_in_use=h100, collector_accepted=c["accepted"], collector_reason=c["reason"],
            probe_dir=self.relative(pdir) if pdir is not None else "", job_end=end, commit=line["commit"])
        # the checks of the run, before its forwards
        reasons = []
        if c["accepted"] != "yes":
            reasons.append(f"the collector rejected it: {c['reason']}")
        if not busy:
            reasons.append("no busy sample (P0 at 50% use or more)")
        elif low:
            reasons.append(f"{len(low)} busy samples below generation {LINK[0]} x{LINK[1]}")
        if on_card == "no":
            reasons.append(f"ran on bus {' '.join(buses) or 'unknown'}, not on the card of record {plan.BUS}")
        if mine:
            reasons.append(f"other jobs of ours ran on {mine[0]['node']}: {mine[0]['others']}")
        if probe is None:
            # a run that exits 0 without a record is an arm that the job left out (benchmarks/tier2/smoke_ok.sh)
            skip = [s for s in facts["skips"] if f" {arm} " in f" {s} "]
            why = (f"left out: {skip[0]}" if skip else "left out: the run exited 0 without a probe record"
                   ) if run["exit"] == "0" else f"no record: the run exited {run['exit']}"
            return [dict(base, kind=kind, forward=i + 1, status="left out" if run["exit"] == "0" else "no record",
                         accepted="no", reasons=" | ".join([why] + reasons), gpu="", program="",
                         **dict.fromkeys(EXTRA_COLUMNS, "")) for i, kind in enumerate(("cold", "warm"))]
        kind_of_arm = arm_kind(arm)
        af3 = kind_of_arm in AF3_KINDS
        if af3:
            # StreamFold and official AF3: their own status files and the command of the probe
            cmd, env = command_of(pdir)
            facts_row, s, inp, af3_kernels = af3_facts(kind_of_arm, st, probe, line, summary, cmd, env)
            out_samples, out_tokens, out_why = None, None, "the status records no output shape"
            forwards = af3_forwards(kind_of_arm, st)
        else:
            facts_row, s, inp = common_facts(st, probe, line)
            out_samples, out_tokens, out_why = output_of(st, pdir)
            forwards = st.get("forwards") or []
        commit = self.commit_problem(probe, line, f"job {job} run {arm}")
        run_checks = list(reasons)
        if commit:
            run_checks.append(commit)
        run_checks += setting_problems(s, seed=kind_of_arm != "streamfold")
        if s["warmup"] is not True:
            run_checks.append("no warm forward was requested")
        graph = "yes" if arm == GRAPH_ARM else "no"   # only the graph arm replays BioIR's CUDA graph
        if not af3 and s["cuda_graph"] != graph:
            run_checks.append(f"CUDA graph {s['cuda_graph'] or 'not resolved'}, not {'none' if graph == 'no' else graph}")
        if not label.endswith("-fresh"):
            run_checks.append("the process did not start with empty compile caches")
        if not af3 and is_megafold(st):
            run_checks += weights_problems(st, self.megafold_weights())
        elif not af3 and checkpoint_of(st) != expected_checkpoint(arm):
            run_checks.append(f"checkpoint {checkpoint_of(st)[:12] or 'unknown'}, not the released "
                              f"{checkpoint_name(arm)} {expected_checkpoint(arm)[:12]}")
        if is_of3_control(st) and (st.get("checkpoint_keys") or {}).get("ok") is not True:
            run_checks.append("the checkpoint's keys were not checked against OpenFold3 0.4.3, or did not match")
        run_checks += of3_input_problems(st)
        if inp["input_tokens"] != n:
            run_checks.append(f"the input holds {inp['input_tokens']} tokens, not {n}")
        if mixed_inputs:
            run_checks.append("the arms of this job read different sequences, alignments or source batches")
        if probe.get("pci_bus") and not probe["pci_bus"].lower().endswith(plan.BUS):
            run_checks.append(f"the record names bus {probe['pci_bus']}, not {plan.BUS}")
        rows = []
        for i, kind in enumerate(("cold", "warm")):
            f = forwards[i] if i < len(forwards) else None
            checks = list(run_checks)
            timed = f is not None and f.get("execute_s") is not None and f.get("coords_finite") is True
            if probe["status"] != "fit" or run["exit"] != "0":
                if f is None:
                    checks.insert(0, "not run: the cold forward failed")
                else:
                    checks.insert(0, f"no time: the run ended {probe['status']} "
                                     f"({probe.get('failure_class') or 'no class'}) with exit {run['exit']}")
            elif not timed:
                checks.insert(0, f"no time: forward {i + 1} did not finish with finite samples")
            if timed and not af3:
                if out_samples != SAMPLES:
                    checks.append(f"output holds {out_samples} samples, not {SAMPLES}" if out_samples is not None
                                  else f"output samples unknown: {out_why}")
                if out_tokens != n:
                    checks.append(f"output holds {out_tokens} tokens, not {n}" if out_tokens is not None
                                  else f"output tokens unknown: {out_why}")
                problem = kernel_problem(arm, st, i)
                if problem:
                    checks.append(problem)
                if arm == GRAPH_ARM:
                    problem = graph_problem(st, i)
                    if problem:
                        checks.append(problem)
            ok = not checks
            if ok:
                checks.append(f"{len(busy)} busy samples, all at generation {gen} x{width} on bus {buses[0]}; "
                              + ("finite samples in its last forward" if af3 else
                                 f"{SAMPLES} finite samples of {n} tokens"))
            failed = probe["status"] != "fit" and i == 0
            allocated, reserved, before = graph_peaks(st, i, f) if not af3 else (
                (f or {}).get("allocated_peak_gib"), (f or {}).get("reserved_peak_gib"), ("", ""))
            rows.append(dict(
                base, **facts_row, program=summary_program(summary), kind=kind, forward=i + 1,
                status=probe["status"] if (failed or probe["status"] == "fit") else "not run",
                failure_class=(probe.get("failure_class") or "") if failed else "",
                failure_detail=stage1.failed_allocation(probe.get("first_error_line")) if failed else "",
                execute_s=g4(f.get("execute_s")) if f else "",   # to 0.1 ms: no time rounds twice in a note
                allocated_peak_gib=g4(allocated) if f else "",
                reserved_peak_gib=g4(reserved) if f else "",
                memory_counter=COUNTER.get(kind_of_arm, COUNTER[None]),
                coords_finite=("yes" if f.get("coords_finite") is True else "no") if f else "",
                output_samples=out_samples if timed and out_samples is not None else "",
                output_tokens=out_tokens if timed and out_tokens is not None else "",
                steps=s["steps"] if s["steps"] is not None else "",
                kernels=af3_kernels if af3 else kernels_of(st, i if is_bioir(st) or is_of3_control(st)
                                                           or is_megafold(st) else None),
                accepted="yes" if ok else "no", reasons=" | ".join(checks),
                **(dict.fromkeys(EXTRA_COLUMNS[:5], "") if af3 else extra_facts(st, i)),
                allocated_peak_before_resets_gib=before[0], reserved_peak_before_resets_gib=before[1]))
        return rows

    # ---- the probe rows ------------------------------------------------------------------------------------------

    def probe_rows(self):
        rows = []
        for line in self.lines:
            if line["kind"] == "time":
                continue
            if line["job"] is None:
                self.notes.append(f"line {line['line']} ({line['name']}): not submitted yet")
                continue
            job, folder = line["job"], self.local(line["folder"])
            summaries = sorted(folder.glob(f"*/summary_*_j{job}.json"))
            if not summaries:
                facts = self.log(line)
                why = (facts["skips"] or facts["notes"] or facts["fails"] or
                       ["no Slurm log and no summary in the mirror; the job may still run" if not facts["present"]
                        else "a Slurm log but no summary"])
                self.notes.append(f"job {job} ({line['name']}): no probe record: {why[0]}")
                continue
            facts = self.log(line)
            blocks = node_blocks(self.local(line["monitor"]) / f"node_{job}.log")
            for summary in summaries:
                data = json.loads(summary.read_text())
                result = data.get("result") or {}
                ended, fit = "stop_reason" in result, result.get("largest_fit") is not None   # no fit: one length
                stop = (result.get("stop_reason") or ("bracket within 128 tokens" if fit else "out of memory at its only length")) if ended else ""
                end = (f"ended: {stop}" if ended else
                       "no end record: the job ran when the mirror was made, or ended without its summary")
                # Slurm's CANCELLED AT line also follows an scancel, which the driver classes as cancelled, not as
                # the time limit (benchmarks/fuse/ceiling_probe.py:492-501, :1768)
                if facts["time_marks"] and "(cancelled)" not in stop:
                    end += "; the Slurm log marks a time limit"
                if not ended:
                    self.notes.append(f"job {job} ({line['name']}): its summary has no end record, so its rows may "
                                      "be part of a search")
                for k, probe in enumerate(data.get("probes", []), 1):
                    rows.append(self.probe_row(line, data, summary, probe, k, result, end, blocks))
        return rows

    def probe_row(self, line, data, summary, probe, k, result, end, blocks):
        st, pdir = status_of(summary, probe)
        fit = probe.get("status") == "fit"
        facts_row, s, inp = common_facts(st, probe, line)
        out_samples, out_tokens, out_why = output_of(st, pdir) if fit else (None, None, "")
        start = isotime(probe.get("started_utc"))
        stop = start + timedelta(seconds=float(probe["wall_s"])) if start and probe.get("wall_s") else start
        users, h100 = other_users(blocks, start, stop)
        checks = []
        commit = self.commit_problem(probe, line, f"job {line['job']} probe {probe.get('arm')} at {probe.get('N')}")
        if commit:
            checks.append(commit)
        asked = requested_settings(st)
        if st and not fit and all(s[k] is None for k in asked) and any(v is not None for v in asked.values()):
            # a run that failed before it resolved its settings: BioIR returns them after its forward only
            # (tools/bioir_reference/adapter.py:264), so the row takes the runner's request and says so
            s = dict(s, **asked)
            facts_row.update({k: s[k] if s[k] is not None else "" for k in ("samples", "trunk_passes", "seed")})
            checks.append("settings as requested: the run failed before it resolved them")
        arm = data.get("arm", "")
        want = expected_samples(data.get("label"))
        if st:
            checks += setting_problems(s, samples=want)
            if is_megafold(st):
                checks += weights_problems(st, self.megafold_weights())
            elif checkpoint_of(st) and checkpoint_of(st) != expected_checkpoint(arm):
                checks.append(f"checkpoint {checkpoint_of(st)[:12]}, not the released {expected_checkpoint(arm)[:12]}")
            if is_of3_control(st) and (st.get("checkpoint_keys") or {}).get("ok") is not True:
                checks.append("the checkpoint's keys were not checked against OpenFold3 0.4.3, or did not match")
            checks += of3_input_problems(st)
            if arm == plan.CHUNK_ARM or (arm == plan.PINNED_ARM and self.card != "h100"):
                checks += chunk_problems(st, fit, flags=arm == plan.CHUNK_ARM)
            if inp["input_tokens"] not in (None, probe.get("N")):
                checks.append(f"the input holds {inp['input_tokens']} tokens, not {probe.get('N')}")
            if s["cuda_graph"] not in ("", "yes" if arm == GRAPH_ARM else "no"):
                checks.append(f"CUDA graph {s['cuda_graph']}")
        if fit:
            if out_why:
                checks.append(f"output not checked: {out_why}")
            elif out_samples != want or out_tokens != probe.get("N"):
                checks.append(f"output holds {out_samples} samples of {out_tokens} tokens")
            problem = kernel_problem(arm, st, 0)
            if problem:
                checks.append(problem)
            if arm == GRAPH_ARM:
                checks += [x for x in (graph_problem(st, i) for i in range(len(st.get("forwards") or []))) if x]
        forwards = st.get("forwards") or []
        end_class = {"fit": "fit", "oom": "out of memory", "not_run": "not run (the driver's time budget)",
                     "refused": "refused"}.get(probe.get("status"), "error")
        if "time" in (probe.get("failure_class") or ""):
            end_class = "time limit"
        elif probe.get("failure_class") == "cancelled":
            end_class = "cancelled"
        # a probe's peak is the largest over its forwards (measurement.py:82-83). The graph arm's forwards also take the
        # peaks before BioIR's resets of the peak counters (graph_peaks)
        peaks = [graph_peaks(st, i, f) for i, f in enumerate(forwards)] if graph_forwards(st) else []
        allocated = max([probe.get("allocated_peak_gib")] + [p[0] for p in peaks if p[0] is not None]) \
            if peaks and probe.get("allocated_peak_gib") is not None else probe.get("allocated_peak_gib")
        reserved = max([probe.get("reserved_peak_gib")] + [p[1] for p in peaks if p[1] is not None]) \
            if peaks and probe.get("reserved_peak_gib") is not None else probe.get("reserved_peak_gib")
        before = [max((g4(p[2][k]) for p in peaks if p[2][k] != ""), default="") for k in (0, 1)]
        return dict(
            facts_row, kind=KIND[line["kind"]], job=line["job"], job_name=line["name"], queue_line=line["line"],
            arm=data.get("arm", ""), program=data.get("program", ""),
            control="yes" if data.get("arm") in CONTROLS else "no", label=data.get("label", ""), probe=k,
            N=probe.get("N"), steps=probe.get("steps"), variant=probe.get("variant") or "", status=probe.get("status"),
            end=end_class, failure_class=probe.get("failure_class") or "",
            failure_stage="" if fit else probe.get("stage") or "",
            failure_detail="" if fit else stage1.failed_allocation(probe.get("first_error_line")),
            reserved_unallocated_gib="" if fit else reserved_unallocated(probe.get("first_error_line")),
            allocated_peak_gib=g4(allocated), reserved_peak_gib=g4(reserved), execute_s=g1(probe.get("execute_s")), cold_s=g1(probe.get("cold_s")), wall_s=g1(probe.get("wall_s")),
            forwards=len(forwards), coords_finite="yes" if probe.get("coords_finite") is True else "no",
            output_samples=out_samples if out_samples is not None else "",
            output_tokens=out_tokens if out_tokens is not None else "", kernels=kernels_of(st),
            host_max_rss_gib=g4(probe.get("host_max_rss_gib")), host_oom_kills=probe.get("host_oom_kills", ""),
            killed_by_timeout="yes" if probe.get("killed_by_timeout") else "no", timeout_s=g1(probe.get("timeout_s")),
            card_pinned=line["pin"] or "no", other_users_on_node=users, other_h100_in_use=h100,
            job_largest_fit=result.get("largest_fit") if result.get("largest_fit") is not None else "",
            job_smallest_failure=result.get("smallest_failure") if result.get("smallest_failure") is not None else "",
            job_end=end, checks="; ".join(checks) or "ok",
            probe_dir=self.relative(pdir) if pdir is not None else "", **extra_facts(st),
            allocated_peak_before_resets_gib=before[0], reserved_peak_before_resets_gib=before[1])

    def coverage(self, jobs=None):
        """Records in the mirror whose job the .submitted record lacks. jobs: the jobs of every queue of this mirror,
        such as a queue and its resume queue on one run folder (default: this queue's jobs)."""
        jobs = jobs if jobs is not None else {x["job"] for x in self.lines if x["job"]}
        for path in sorted(self.mirror.rglob("summary_*_j*.json")) + sorted(self.mirror.rglob("runs_*.tsv")):
            m = re.search(r"_j(\d+)\.json$", path.name) or re.fullmatch(r"runs_(\d+)\.tsv", path.name)
            if m and m.group(1) not in jobs:
                self.problems.append(f"{self.relative(path)}: job {m.group(1)} is not in the .submitted record")


def summary_program(summary):
    return json.loads(summary.read_text()).get("program", "") if summary else ""


# ---- main ----------------------------------------------------------------------------------------------------------

def write(path, columns, rows):
    """Write ``rows`` under the configuration IDs of the offload list."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "run"))
    import configuration_ids  # benchmarks/run/configuration_ids.py: the records keep their old IDs

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(configuration_ids.map_rows(rows))


def spread(values):
    return f"median {statistics.median(values):.1f} s, range {min(values):.1f} to {max(values):.1f} s"


def run_set(row):
    """The run set of a time row: the queue of its job, by the prefix of the job's name, at the commit of that queue.
    benchmarks/figures/plot_benchmark.py keys its run sets the same way."""
    return f"{row['job_name'].split('-', 1)[0]} at {row['commit'][:8]}"


# The references of the ratios, in the order that the report prints them. The control of its model divides by a Tier 2
# program, official AF3 on the card by a StreamFold configuration, BioIR Boltz-2 by StreamFold and official AF3, and
# BioIR without its graph by BioIR with it, the graph's own effect. BioIR OpenFold3 divides by the OpenFold3 port. In
# the graph block, only BioIR Boltz-2 with its graph divides by StreamFold and official AF3 (references). So no ratio
# stands twice, once as the inverse of the other.
REFERENCES = ((plan.CONTROL, "the control"), (plan.OF3_CONTROL, "the OpenFold3 control"),
              ("C-docker", "official AF3 on the card"), (BIOIR, "BioIR Boltz-2"),
              (GRAPH_ARM, "BioIR Boltz-2 with its CUDA graph"), (OF3_PORT_REFERENCE, "BioIR OpenFold3"))


def references(arm, prefix=""):
    """The references of an arm's time ratios, from REFERENCES. In the graph block (job prefix ``prefix``), only BioIR
    with its graph is a reference of StreamFold and official AF3, and only BioIR without it of the graph: the time set
    is the home of their other ratios (point 7 of the graph block's collector)."""
    if prefix == curves.PREFIX:
        return []   # the curves run one repeat: they describe each program and form no ratio (curves.py)
    if prefix == af3_time.GRAPH_PREFIX:
        return [GRAPH_ARM] if arm_kind(arm) in AF3_KINDS else [BIOIR] if arm == GRAPH_ARM else []
    kind = arm_kind(arm)
    if kind in AF3_KINDS:
        refs = (["C-docker"] if kind == "streamfold" else []) + [BIOIR, GRAPH_ARM]
    elif arm in plan.OF3_ARMS:
        refs = [plan.OF3_CONTROL]
    elif arm in OF3_PORT_ARMS:
        refs = [OF3_PORT_REFERENCE]   # the reference arm of its time jobs (tools/tier2_reference/ports.py, REFERENCES)
    else:
        refs = [plan.CONTROL] + ([BIOIR] if arm == GRAPH_ARM else [])
    return [ref for ref in refs if ref != arm]


def report(timing):
    """The median and range of each arm, length and kind over the accepted rows of each run set, and each reference's
    time over the arm's in the same job. A program that ran in two run sets, such as BioIR beside its control and
    beside StreamFold and official AF3, gives one median for each: the runs of two queues never pool. Each peak takes
    the name of its counter (memory_counter): PyTorch's allocated and reserved peaks, or official AF3's XLA in-use
    peak and XLA pool."""
    out = []
    groups = defaultdict(list)
    for r in timing:
        if r["accepted"] == "yes":
            groups[(r["N"], r["arm"], r["kind"], run_set(r))].append(r)
    several = len({key[3] for key in groups}) > 1
    for key in sorted(groups):
        rs = groups[key]
        times = [float(r["execute_s"]) for r in rs]
        (counter,) = {r["memory_counter"] for r in rs}
        first, second = ("XLA in-use", "XLA pool") if counter.startswith("XLA") else ("allocated", "reserved")
        out.append(f"  N={key[0]} {key[1]} {key[2]}{f' in the jobs of {key[3]}' if several else ''}: {len(rs)} "
                   f"accepted, {spread(times)}; {first} "
                   f"{statistics.median(float(r['allocated_peak_gib']) for r in rs):.2f} GiB, {second} "
                   f"{statistics.median(float(r['reserved_peak_gib']) for r in rs):.2f} GiB (medians)")
    ratios = defaultdict(list)
    by_job = {(r["job"], r["arm"], r["kind"]): r for r in timing if r["accepted"] == "yes"}
    texts = dict(REFERENCES)
    order = [ref for ref, _ in REFERENCES]
    for (job, arm, kind), r in by_job.items():
        for ref in references(arm, r["job_name"].split("-", 1)[0]):
            other = by_job.get((job, ref, kind))
            if other is not None:   # each ratio pairs runs of one job, so its run set is the job's
                ratios[(order.index(ref), r["N"], arm, kind, run_set(r))].append(
                    float(other["execute_s"]) / float(r["execute_s"]))
    for key in sorted(ratios):
        v = ratios[key]
        i, n, arm, kind, where = key
        out.append(f"  N={n} {kind}: {texts[order[i]]} over {arm} in the same job: {len(v)} jobs, median "
                   f"{statistics.median(v):.3f}, range {min(v):.3f} to {max(v):.3f}"
                   + (f"; jobs of {where}" if several else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mirror", required=True, action="append",
                    help="the local copy of a run folder, such as /mnt/fuse4_data/tae/run/t2h_<sha8>; one per queue")
    ap.add_argument("--queue", required=True, action="append",
                    help="the queue file of that run folder, in the same order as --mirror")
    ap.add_argument("--submitted", action="append",
                    help="the throttle's record of each queue, in the same order (default: QUEUE.submitted)")
    ap.add_argument("--out", default=str(OUT), help="the folder of the CSV files (default: %(default)s)")
    ap.add_argument("--card", choices=sorted(CARD_FILES), default="h100",
                    help="the card of every queue line, which names the files: h100 writes the two H100 files, and "
                         "rtx4090 the probe file of the RTX 4090 check (default: %(default)s)")
    a = ap.parse_args(argv)
    if len(a.mirror) != len(a.queue) or (a.submitted and len(a.submitted) != len(a.queue)):
        ap.error("give one --queue, and one --submitted when any, for each --mirror")
    for mirror in a.mirror:
        if not Path(mirror).is_dir():
            ap.error(f"no mirror {mirror}")
    collectors = [Collector(m, q, s or f"{q}.submitted", a.card)
                  for m, q, s in zip(a.mirror, a.queue, a.submitted or [None] * len(a.queue))]
    shared = defaultdict(set)    # two queues may write into one run folder, such as a search and its resume
    for c in collectors:
        shared[c.mirror.resolve()] |= {x["job"] for x in c.lines if x["job"]}
    for c, queue in zip(collectors, a.queue):
        card_problem(c.lines, queue, a.card)
    timing, probes = [], []
    for c in collectors:
        c.coverage(shared[c.mirror.resolve()])
        timing += c.time_rows()
        probes += c.probe_rows()
    card_rows(probes, a.card)
    owners = defaultdict(set)    # a job ID belongs to one queue
    for i, c in enumerate(collectors):
        for x in c.lines:
            if x["job"]:
                owners[x["job"]].add(i)
    for job, where in sorted(owners.items()):
        if len(where) > 1:
            collectors[0].problems.append(f"job {job} stands in {len(where)} queues")
    timing.sort(key=lambda r: (r["N"], r["repeat"], int(r["job"]), r["order_in_job"], r["forward"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, columns, rows in zip(CARD_FILES[a.card], (TIMING_COLUMNS, PROBE_COLUMNS), (timing, probes)):
        if name is None:
            continue
        write(out / name, columns, rows)
        print(f"{len(rows)} rows into {out / name}")
    print(f"time rows: {sum(r['accepted'] == 'yes' for r in timing)} accepted, "
          f"{sum(r['accepted'] != 'yes' for r in timing)} rejected")
    for line in report(timing):
        print(line)
    notes = [x for c in collectors for x in c.notes]
    problems = [x for c in collectors for x in c.problems]
    for line in dict.fromkeys(notes):
        print(f"NOTE {line}")
    for line in dict.fromkeys(problems):
        print(f"PROBLEM {line}")
    return 1 if problems else 0


# ---- The RTX 4090 check ---------------------------------------------------------------------------------------------

# The RTX 4090 check (prefix t2r, added 2026-10-08) runs the 1-sample searches of native Boltz-2 and LMI4Boltz on an
# RTX 4090 of fuse1 (queues.plan_card24), with the rules of the diagnostic at 1 sample. Its rows go into a file of their
# own, tier2_ceiling_probes_rtx4090.csv, with the probe file's columns, and never into the H100 files. So --card names
# the card of every queue line (CARD_GRES): h100 by default, which writes the two H100 files, or rtx4090, which writes
# the RTX 4090's probe file only. A line that asks for another card, and in the RTX 4090 mode any time line, stops the
# script. A probe row whose record names another card than the file's (CARD_NAME in nvidia-smi's name) gets a check.
# On the RTX 4090, LMI4Boltz's rows also keep the kernel rule of the chunk search (chunk_problems with flags=False), as
# the native rows keep theirs, so that both arms run cuEquivariance's accelerated path as on the H100.
#
# The data files of each card, the time file first. The RTX 4090 check runs no time job, so its card has a probe file
# only. Each card's queue lines ask for its typed card, and nvidia-smi's name of the card holds CARD_NAME
CARD_FILES = {"h100": FILES, "rtx4090": (None, "tier2_ceiling_probes_rtx4090.csv")}
CARD_GRES = {"h100": plan.OPTIONS["--gres"], "rtx4090": plan.CARD24_GRES}
CARD_NAME = {"h100": "H100", "rtx4090": plan.CARD24_GPU}


def card_problem(lines, queue, card):
    """Stop the script when a queue line asks for another card than the files of --card hold, or when the RTX 4090
    check holds a time line: its rows would join another card's file."""
    for x in lines:
        if x["gres"] != CARD_GRES[card]:
            other = [name for name, gres in CARD_GRES.items() if gres == x["gres"]]
            raise SystemExit(f"{queue} line {x['line']}: {x['name']} asks for --gres={x['gres'] or 'none'}, not "
                             f"{CARD_GRES[card]}, the card of --card {card}. "
                             + (f"Collect its queue with --card {other[0]}, into its own file" if other else
                                "No file of this script holds its card"))
        if card != "h100" and x["kind"] == "time":
            raise SystemExit(f"{queue} line {x['line']}: {x['name']} is a time job, and the files of --card {card} "
                             "hold no time rows")


def card_rows(probes, card):
    """Add a check to each probe row whose record names another card than the files of --card hold."""
    for r in probes:
        if r["gpu"] and CARD_NAME[card] not in r["gpu"]:
            text = f"the record names the card {r['gpu']}, not the {CARD_NAME[card]} of this file"
            r["checks"] = text if r["checks"] == "ok" else f"{r['checks']}; {text}"


# ---- StreamFold's Boltz-2 port ----------------------------------------------------------------------------------------

PORT_PRECISION = {"native": "BF16 pair, float32 single track", "fp32": "float32"}   # src/models/boltz2/model.py:110-114
tier2_precision_of = precision_of


def precision_of(st):
    """The port's precision and kernels as its driver records them (benchmarks/run/boltz2_model.py, run_arm), with float32
    products at matmul precision "highest". Every other program reads as before. The port's status follows native
    Boltz-2's layout, so only its precision needs this branch. The OpenFold3 port records its precision as
    text (benchmarks/run/openfold3_model.py, RESOLVED_PRECISION)."""
    if st.get("program") == OF3_PORT_PROGRAM:
        return st.get("resolved_precision") or ""
    if st.get("program") != "streamfold-boltz2":
        return tier2_precision_of(st)
    if st.get("precision") not in PORT_PRECISION:
        return ""
    return (f"{PORT_PRECISION[st['precision']]}, float32 matmul precision highest; {st.get('kernels')} kernels"
            .replace("triton kernels", "Triton kernels").replace("torch kernels", "PyTorch kernels"))


# ---- Part 4: ported models against their references -------------------------------------------------------------------

# The queue of part 4 (prefix t2p, tools/tier2_reference/ports.py) runs native OpenDDE, the BioIR checks of Tier 2's
# rows and at most one qualifying port. Its rows go into a pair of files of their own, ports_timing_h100.csv and
# ports_ceiling_probes_h100.csv, with the columns of the Tier 2 files. So --part names the files: tier2 by default, which
# writes the Tier 2 files and refuses a t2p line, or ports, which writes the part's files and refuses every other line.
# The Tier 2 files keep every byte. The part adds these rules:
#
# - the planned order of each time job comes from ports.jobs_of for the queue's own port, which the queue's port smokes
#   name. The joint job of a port and the check line of its reference share one name, so the order never comes from
#   the line itself (planned_order);
# - native OpenDDE runs 10 trunk passes, 5 samples, 200 steps and seed 1 (the gate's Settings), with no CUDA graph. It
#   loads opendde.pt (tools/opendde_reference/adapter.py:65-66), and --opendde-sums names a copy of SHA256SUMS of its
#   weights folder, whose five lines must equal OPENDDE_SUMS. Each forward must call both cuEquivariance triangle
#   operations on their accelerated path, with no PyTorch fallback (the gate's stop rule 5). It reads no chemical
#   component file of OpenFold3, so ccd_sha256 and msa_depth stay empty. ``precision`` names its four parts and the
#   residue tokens that set them (adapter.py, precision_record);
# - the switch probe of the follow-on writes into ceilings/OpenDDE-cueq/switch (benchmarks/tier2/switch_next.sh:79-82).
#   The collector reads that folder as a record of its own, with kind "switch probe", so its row never joins the
#   search's bracket. A follow-on without a probe gives a note with the script's own line.
PORT_FILES = ("ports_timing_h100.csv", "ports_ceiling_probes_h100.csv")
OPENDDE_ARM = "OpenDDE-cueq"
OPENDDE_TRUNK_PASSES = 10                 # N_cycle = 10 counts every pass (the gate's Settings)
OPENDDE_SUMS = {                          # SHA256SUMS of /mnt/fuse4_data/tae/weights/bench_v2/opendde (driver spec D1.3)
    "checkpoint/opendde.pt": "7b826620390afad877ee2babc6a4d0df81b94d3a0be030959853d6a7da0807cc",
    "common/components.cif": "bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5",
    "common/components.cif.rdkit_mol.pkl": "d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35",
    "common/release_date_cache.json": "8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142",
    "common/obsolete_to_successor.json": "2bc08348d0efba438c109bb27be6fa25b611d371c60b8a8da3de387a4a0698ad"}
OPENDDE_CHECKPOINT = OPENDDE_SUMS["checkpoint/opendde.pt"]
OPENDDE_KERNELS = ("cueq.triangle_attention", "cueq.triangle_multiplication")   # opendde_reference/adapter.py:76
KIND["switch"] = "switch probe"
PART = {"name": "tier2", "sums": None}    # set by main from --part and --opendde-sums


def is_opendde(st):
    return st.get("program") == "opendde"


def opendde_sums_problems(path):
    """Each line of the copy of SHA256SUMS that differs from OPENDDE_SUMS, or the reason that it cannot be read."""
    if path is None:
        return ["no --opendde-sums: the five SHA-256 of OpenDDE's weights folder were not checked"]
    if not Path(path).is_file():
        return [f"no SHA256SUMS at {path}"]
    got = {}
    for text in Path(path).read_text().splitlines():
        if text.strip():
            digest, name = text.split(maxsplit=1)
            got[name.lstrip("*")] = digest
    out = [f"SHA256SUMS: {name} is {got.get(name, 'missing')[:12]}, not {want[:12]}"
           for name, want in OPENDDE_SUMS.items() if got.get(name) != want]
    out += [f"SHA256SUMS: {name} is not one of the five files" for name in sorted(set(got) - set(OPENDDE_SUMS))]
    return out


tier2_read_queue = read_queue


def read_queue(queue, submitted):
    """The Tier 2 reading, and for a t2p queue each time line's planned arms (planned_arms) from ports.jobs_of. The
    queue's port is the family whose store smoke stands in it. A queue whose names differ from the plan gets none."""
    from tools.tier2_reference import ports
    lines, root = tier2_read_queue(queue, submitted)
    mine = [x for x in lines if x["prefix"] == ports.PREFIX]
    if not mine:
        return lines, root
    names = {x["name"] for x in mine}
    with_port = [f for f, arms in ports.PORTS.items() if ports.smoke_name(arms[0]) in names]
    opendde = any(x["name"].endswith(OPENDDE_ARM) or "-OpenDDE-" in x["name"] for x in mine)
    try:
        jobs = ports.jobs_of(with_port[0] if len(with_port) == 1 else None, opendde) if len(with_port) < 2 else []
    except ValueError:
        jobs = []
    if [j["name"] for j in jobs] == [x["name"] for x in mine]:
        for x, j in zip(mine, jobs):
            if x["kind"] == "time":
                x["planned_arms"] = tuple(j["arms"])
    return lines, root


tier2_planned_order = planned_order


def planned_order(line):
    """A t2p time job's arms in the plan's order (read_queue), or None when its queue differs from the plan. Every
    other part reads as before."""
    if line.get("prefix") == "t2p":
        return line.get("planned_arms")
    return tier2_planned_order(line)


tier2_settings_of = settings_of


def settings_of(st):
    """Native OpenDDE's settings from its runtime record (adapter.py, execute), with its planned 10 trunk passes, which
    setting_problems reads. A row of the OpenDDE port (OPENDDE_PORT_PROGRAM, below) reads its resolved settings as
    before and takes the same 10 planned passes, as it runs native's 9 recycles. Every other program reads as before."""
    if not is_opendde(st):
        s = tier2_settings_of(st)
        return dict(s, planned_trunk_passes=OPENDDE_TRUNK_PASSES) if st.get("program") == OPENDDE_PORT_PROGRAM else s
    run = st.get("runtime") or {}
    req = st.get("requested") or {}
    return dict(samples=run.get("N_sample"), trunk_passes=st.get("trunk_passes") if run else None,
                steps=run.get("N_step"), seed=run.get("inference_seed"), warmup=req.get("warmup"),
                cuda_graph="no" if run else "", planned_trunk_passes=OPENDDE_TRUNK_PASSES)


tier2_setting_problems = setting_problems


def setting_problems(s, seed=True, samples=SAMPLES):
    """Tier 2's rule, or for a row whose settings_of names its own trunk passes (native OpenDDE and its port) the same
    rule with that count."""
    if "planned_trunk_passes" not in s:
        return tier2_setting_problems(s, seed, samples)
    want = dict(samples=samples, trunk_passes=s["planned_trunk_passes"], steps=STEPS,
                **({"seed": SEED} if seed else {}))
    return [f"{k.replace('_', ' ')} {s[k] if s[k] is not None else 'not resolved'}, not {v}"
            for k, v in want.items() if s[k] != v]


tier2_of3_input_problems = of3_input_problems


def of3_input_problems(st):
    """OpenFold3's rule as before. Native OpenDDE must record no chemical component file of OpenFold3: its own
    components.cif is one of the five files of SHA256SUMS."""
    if is_opendde(st):
        return ["native OpenDDE records a chemical component file of OpenFold3"] if any(of3_input(st)) or \
            st.get("ccd_in_use") else []
    return tier2_of3_input_problems(st)


def opendde_counts(st, forward=None):
    if forward is None:
        return st.get("kernel_counts") or {}
    each = st.get("kernel_forwards") or []
    return each[forward] if forward < len(each) else {}


tier2_kernel_problem = kernel_problem


def kernel_problem(arm, st, forward):
    """Native OpenDDE needs both cuEquivariance triangle operations on their accelerated path in the forward, and no
    PyTorch path: cuEquivariance's fallback or OpenDDE's own (the gate's stop rule 5). Every other arm as before."""
    if arm != OPENDDE_ARM:
        return tier2_kernel_problem(arm, st, forward)
    counts = opendde_counts(st, forward)
    missing = [k for k in OPENDDE_KERNELS if counts.get(f"{k}.accelerated", 0) < 1]
    torch = {k: v for k, v in counts.items() if k.endswith((".fallback", ".torch")) and v}
    out = [f"no accelerated {k} call" for k in missing] + [f"{v} {k} calls" for k, v in sorted(torch.items())]
    return f"{'; '.join(out)} in forward {forward + 1}" if out else ""


tier2_kernels_of = kernels_of


def kernels_of(st, forward=None):
    """Native OpenDDE's cuEquivariance calls by path, in one forward or over the process. Every other program as
    before."""
    if not is_opendde(st):
        return tier2_kernels_of(st, forward)
    counts = opendde_counts(st, forward)
    if not counts:
        return ""
    torch = sum(v for k, v in counts.items() if k.endswith((".fallback", ".torch")))
    parts = [f"{k.split('.', 1)[1].replace('_', ' ')} {counts.get(f'{k}.accelerated', 0)} accelerated"
             for k in OPENDDE_KERNELS]
    scope = "over the process" if forward is None else f"in forward {forward + 1}"
    return f"cuEquivariance {' and '.join(parts)} calls; {torch} PyTorch path calls ({scope})"


port_precision_of = precision_of


def precision_of(st):
    """Native OpenDDE's precision in its four parts, with the residue tokens that set them. Every other program as
    before."""
    if not is_opendde(st):
        return port_precision_of(st)
    if not st.get("precision"):
        return ""
    return f"{st['precision']} (set at {st.get('precision_tokens')} {st.get('precision_count') or 'tokens'})"


def is_switch_line(line):
    return line["prefix"] == "t2p" and line["kind"] == "bisect" and line["arm"] == OPENDDE_ARM


tier2_collector = Collector


class Collector(tier2_collector):
    """The Tier 2 collector, which also keeps each queue to the files of --part, checks OpenDDE's SHA256SUMS once per
    queue and reads the follow-on's switch probe as a record of its own."""

    def __init__(self, mirror, queue, submitted, card="h100"):
        super().__init__(mirror, queue, submitted, card)
        ports_lines = [x["name"] for x in self.lines if x["prefix"] == "t2p"]
        if PART["name"] == "ports" and len(ports_lines) != len(self.lines):
            raise SystemExit(f"{queue}: --part ports holds t2p lines only, and the queue names others")
        if PART["name"] != "ports" and ports_lines:
            raise SystemExit(f"{queue}: {ports_lines[0]} is a line of part 4, whose rows never join the Tier 2 "
                             "files. Collect it with --part ports")
        if any(OPENDDE_ARM in x["arms"] for x in self.lines):
            self.problems += opendde_sums_problems(PART["sums"])

    def probe_rows(self):
        rows = super().probe_rows()
        for line in [x for x in self.lines if is_switch_line(x) and x["job"]]:
            folder = line["folder"] / "switch"
            if not any(self.local(folder).glob(f"*/summary_*_j{line['job']}.json")):
                path = self.local(line["folder"]) / f"slurm-{line['job']}.out"
                said = re.findall(r"^== switch: (.*)$", path.read_text(errors="replace"), re.M) if path.is_file() \
                    else []
                self.notes.append(f"job {line['job']} ({line['name']}): no switch probe: "
                                  f"{said[-1] if said else 'no switch line in the Slurm log'}")
                continue
            lines, self.lines = self.lines, [dict(line, kind="switch", folder=folder, monitor=folder / "monitor")]
            try:
                rows += super().probe_rows()
            finally:
                self.lines = lines
        return rows


# Each port arm's time divides by the BioIR arm of its model in the same job (ports.REFERENCES). The other arms of part
# 4, BioIR's checks and native OpenDDE, form no ratio: native Boltz-2 never runs in a t2p job, and no ratio joins two
# models (the gate's rule 1). BioIR OpenFold3 is already the last of the Tier 2 REFERENCES, as the reference of the
# OpenFold3 port, so the Tier 2 ratios keep their order.
tier2_references = references


def references(arm, prefix=""):
    if prefix != "t2p":
        return tier2_references(arm, prefix)
    from tools.tier2_reference import ports
    return [ports.REFERENCES[family] for family, arms in ports.PORTS.items() if arm in arms]


tier2_software_of = software_of


def software_of(st):
    """The ports and native OpenDDE name only the versions that their records hold. The Boltz-2 port's records of part 4
    hold PyTorch and Triton only, as its driver records torch_cuda since (benchmarks/run/boltz2_model.py:595-596). The
    OpenDDE port records PyTorch, its CUDA build and Triton (benchmarks/run/opendde_model.py:464-465). The OpenFold3
    port records the runner's packages and Triton, with no CUDA build (benchmarks/run/openfold3_model.py:573-574). A
    failed OpenDDE probe records PyTorch and cuequivariance-torch only. Every other program reads as before."""
    if st.get("program") not in ("streamfold-boltz2", "opendde", OPENDDE_PORT_PROGRAM, OF3_PORT_PROGRAM):
        return tier2_software_of(st)
    v = st.get("versions") or {}
    cueq = v.get("cuequivariance") or v.get("cuequivariance-torch")
    parts = [f"PyTorch {v['torch']}" + (f" for CUDA {v['torch_cuda']}" if v.get("torch_cuda") else "")
             if v.get("torch") else "", f"Triton {v['triton']}" if v.get("triton") else "",
             f"cuEquivariance {cueq}" if cueq else ""]
    return ", ".join(p for p in parts if p)


port_kernel_problem = kernel_problem


def kernel_problem(arm, st, forward):
    """A port's recorded mode and precision must be those that the driver gives its arm (ceiling_probe.py, ARMS:
    --mode and --precision of entry_args). Store and recompute mode give bit-identical outputs, so only the record tells
    the two arms apart. The Boltz-2, OpenDDE and OpenFold3 ports record both (benchmarks/run/opendde_model.py:421,
    benchmarks/run/openfold3_model.py:526). Every other program as before."""
    if st.get("program") not in ("streamfold-boltz2", OPENDDE_PORT_PROGRAM, OF3_PORT_PROGRAM):
        return port_kernel_problem(arm, st, forward)
    args = list(DRIVER_ARMS.get(arm, {}).get("entry_args", ()))
    out = []
    for key in ("mode", "precision"):
        want = args[args.index(f"--{key}") + 1] if f"--{key}" in args else None
        if want is None:
            out.append(f"the driver gives {arm} no --{key}")
        elif st.get(key) != want:
            out.append(f"{key} {st.get(key) or 'not recorded'}, not the {want} of {arm}")
    other = port_kernel_problem(arm, st, forward)
    return "; ".join(out + ([other] if other else []))


tier2_main = main


def main(argv=None):
    """The Tier 2 script with --part and --opendde-sums. --part ports writes PORT_FILES for the H100."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--part", choices=("tier2", "ports"), default="tier2")
    ap.add_argument("--opendde-sums", help="a copy of SHA256SUMS of OpenDDE's weights folder (part 4)")
    ap.add_argument("--card", choices=sorted(CARD_FILES), default="h100")
    a, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if a.part == "ports" and a.card != "h100":
        raise SystemExit("--part ports runs on the H100 only")
    rest += ["--card", a.card]
    files = CARD_FILES["h100"]
    PART.update(name=a.part, sums=a.opendde_sums)
    if a.part == "ports":
        CARD_FILES["h100"] = PORT_FILES
    try:
        return tier2_main(rest)
    finally:
        CARD_FILES["h100"] = files
        PART.update(name="tier2", sums=None)


# ---- StreamFold's OpenDDE port ----------------------------------------------------------------------------------------
# Its arms load the release opendde.pt that native OpenDDE 1.2.0 loads, and native OpenDDE, the reference of its time
# jobs, is the arm of each ratio. Each function below keeps its own name for the function that it wraps, so that the
# blocks of the other ports, which wrap the same functions, never take its name.

OPENDDE_PORT_PROGRAM = "streamfold-opendde"
OPENDDE_PORT_ARMS = ("OpenDDE-S", "OpenDDE-S-recompute")
OPENDDE_PORT_REFERENCE = OPENDDE_ARM
# All three arms load opendde.pt of 1.2.0, OPENDDE_CHECKPOINT above (src/models/opendde/weights.py:34,
# tools/opendde_reference/adapter.py). The port's 10 trunk passes come from settings_of above.
OPENDDE_ARMS = (OPENDDE_PORT_REFERENCE, *OPENDDE_PORT_ARMS)
_before_opendde_expected_checkpoint = expected_checkpoint
_before_opendde_checkpoint_name = checkpoint_name
_before_opendde_references = references
_before_opendde_precision_of = precision_of


def expected_checkpoint(arm):  # noqa: F811
    """The release opendde.pt for native OpenDDE and the port, else as before."""
    return OPENDDE_CHECKPOINT if arm in OPENDDE_ARMS else _before_opendde_expected_checkpoint(arm)


def checkpoint_name(arm):  # noqa: F811
    return "opendde.pt" if arm in OPENDDE_ARMS else _before_opendde_checkpoint_name(arm)


def references(arm, prefix=""):  # noqa: F811
    """Native OpenDDE for the port's arms in the port's time jobs (tools/tier2_reference/ports.py, REFERENCES), else as
    before. The curves and the graph block form no ratio of the port."""
    if arm in OPENDDE_PORT_ARMS and prefix not in (curves.PREFIX, af3_time.GRAPH_PREFIX):
        return [OPENDDE_PORT_REFERENCE]
    return _before_opendde_references(arm, prefix)


def precision_of(st):  # noqa: F811
    """The port's resolved precision as its driver records it (benchmarks/run/opendde_model.py, precision_record): the four
    parts of the native arm's text and the kernels. Every other program reads as before."""
    if st.get("program") != OPENDDE_PORT_PROGRAM:
        return _before_opendde_precision_of(st)
    return st.get("resolved_precision") or ""


# ---- day 2 of part 4 ----------------------------------------------------------------------------------------------------
# A day-2 queue names its block in its first line (ports.day2_block_of). Each time line runs one repeat, and an even
# repeat runs its arms in the reverse order of its line (ports.run_order), so the order that its runs keep and the plan's
# order both come from the repeat. The night's Boltz-2 port rows stay in the files as superseded rows: the confidence
# fix moves the port's peak, and day 2 runs its smokes and time jobs again (the day-2 gate's Reuse audit). They keep
# their values. accepted reads "superseded" on a time row, and checks starts with the word on a smoke row, so no
# figure, ratio or median reads them. Native OpenDDE is the reference of its port's ratios.
REFERENCES = REFERENCES + ((OPENDDE_ARM, "native OpenDDE"),)
SUPERSEDED = {"1ef824b55fd1eab5f8a73bb5a4df1ea7965bca4a": (
    ("Boltz2-S", "Boltz2-S-recompute"),
    "superseded: the night's Boltz-2 port ran before the confidence fix, which day 2 measures again")}
_before_day2_read_queue = read_queue


def read_queue(queue, submitted):  # noqa: F811
    """As before, and for a day-2 queue each time line's arms in the order its repeat runs them, with the plan's order
    of that repeat (planned_arms)."""
    from tools.tier2_reference import ports
    lines, root = _before_day2_read_queue(queue, submitted)
    block = ports.day2_block_of(queue)
    if block is None:
        return lines, root
    planned = {job["name"]: job for job in ports.day2_jobs(block)}
    rows = Path(queue).read_text().splitlines()
    for x in lines:
        x.pop("planned_arms", None)
        if x["kind"] != "time":
            continue
        _, env, _, argv = parse_sbatch(rows[x["line"] - 1])
        x["arms"] = ports.run_order(dict(argv=argv, env=env))
        if x["name"] in planned:
            x["planned_arms"] = tuple(ports.day2_run_order(planned[x["name"]]))
    return lines, root


def superseded(row, column):
    """The row as before, or marked superseded when SUPERSEDED names its commit and its arm."""
    arms, why = SUPERSEDED.get(row.get("commit"), ((), ""))
    if row.get("arm") not in arms:
        return row
    if column == "accepted":
        return dict(row, accepted="superseded", reasons=" | ".join(x for x in (why, row.get("reasons")) if x))
    return dict(row, checks=why if row.get("checks") in ("ok", "", None) else f"{why}; {row['checks']}")


_before_day2_collector = Collector


class Collector(_before_day2_collector):  # noqa: F811
    """As before, with the night's Boltz-2 port rows superseded in the files of part 4."""

    def time_rows(self):
        rows = super().time_rows()
        return [superseded(r, "accepted") for r in rows] if PART["name"] == "ports" else rows

    def probe_rows(self):
        rows = super().probe_rows()
        return [superseded(r, "checks") for r in rows] if PART["name"] == "ports" else rows


# ---- Store mode against recompute mode in each paired time job -------------------------------------------------------
# The day-2 gate's stop rule 4: a port's store and recompute outputs match bit for bit at each length, in one job on
# one card. Each port run saves its timed forward's outputs as output/outputs.npz in its probe folder
# (benchmarks/fuse/ceiling_probe.py:888, benchmarks/run/boltz2_model.py:628-630,
# benchmarks/run/opendde_model.py:477-479). OpenDDE leaves out pae and pde above 1024 tokens on both sides
# (benchmarks/run/opendde_model.py:311-313,386-390), so its rows above 1024 compare fewer arrays.
# benchmarks/accuracy/compare_outputs.py compares two files, and --part ports writes one row for each port, job and mode
# against store mode, at the job's length, into IDENTITY_FILE. A mirror without the outputs gives a row with no counts
# and a note. Arrays that differ, or that one side lacks, are a problem.
IDENTITY_FILE = "ports_output_identity_h100.csv"
IDENTITY_COLUMNS = ["port", "N", "job", "job_name", "commit", "store", "recompute", "arrays_compared",
                    "arrays_identical", "max_abs_diff", "differing_arrays", "reasons"]
IDENTITY_ROWS = []    # filled by Collector.time_rows under --part ports, written by main


def identity_row(mirror, port, store, recompute):
    """The identity row of one port in one job, from the time rows of its store and recompute runs."""
    from accuracy.compare_outputs import compare
    row = dict(port=port, N=store["N"], job=store["job"], job_name=store["job_name"], commit=store["commit"],
               store=store["arm"], recompute=recompute["arm"], **dict.fromkeys(IDENTITY_COLUMNS[7:], ""))
    paths = {r["arm"]: Path(mirror) / r.get("probe_dir", "") / "output" / "outputs.npz" for r in (store, recompute)}
    missing = [arm for arm, r in zip(paths, (store, recompute)) if not r.get("probe_dir") or not paths[arm].is_file()]
    if missing:
        return dict(row, reasons=f"no outputs.npz in the mirror for {' and '.join(missing)}")
    keys, arrays, identical, worst, _ = compare(*paths.values())
    return dict(row, arrays_compared=len(keys), arrays_identical=identical, max_abs_diff=worst,
                differing_arrays=" ".join(f"{a['array']} ({a['status']})" for a in arrays
                                          if a["status"] != "identical"))


_before_identity_collector = Collector


class Collector(_before_identity_collector):  # noqa: F811
    """As before, and under --part ports one identity row for each other mode of a port against its store mode in each
    paired time job (ports.identity_pairs). A run's configuration is its arm with the phases of its label."""

    def time_rows(self):
        rows = super().time_rows()
        if PART["name"] != "ports":
            return rows
        from tools.tier2_reference import ports
        runs = defaultdict(dict)    # (job, N) -> configuration -> a time row of the run (cold and warm share a folder)
        for r in rows:
            if r.get("accepted") == "superseded":    # the night's Boltz-2 port, which day 2 measures again
                continue
            conf = ports.configuration(r["arm"], r.get("label"))    # the identity columns name the configuration
            if r.get("probe_dir") or conf not in runs[r["job"], r["N"]]:
                runs[r["job"], r["N"]][conf] = dict(r, arm=conf)
        for (job, n), by_conf in runs.items():
            for port, store, other in ports.identity_pairs():
                if store not in by_conf or other not in by_conf:
                    continue
                row = identity_row(self.mirror, port, by_conf[store], by_conf[other])
                IDENTITY_ROWS.append(row)
                if row["reasons"]:
                    self.notes.append(f"job {job} at N={n}: {row['reasons']}, so no identity counts")
                elif row["arrays_identical"] != row["arrays_compared"]:
                    self.problems.append(f"job {job} at N={n}: {row['arrays_identical']}/{row['arrays_compared']} "
                                         f"arrays of {store} and {other} bit identical ({row['differing_arrays']})")
        return rows


_before_identity_main = main


def main(argv=None):  # noqa: F811
    """As before, and --part ports also writes IDENTITY_FILE into --out."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--part", default="tier2")
    ap.add_argument("--out", default=str(OUT))
    a, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    IDENTITY_ROWS.clear()
    code = _before_identity_main(argv)
    if a.part == "ports":
        path = Path(a.out) / IDENTITY_FILE
        write(path, IDENTITY_COLUMNS, sorted(IDENTITY_ROWS, key=lambda r: (r["N"], int(r["job"]), r["port"])))
        print(f"{len(IDENTITY_ROWS)} rows into {path}")
    return code


# ---- Row S12 of the gap gate: the native searches with expandable segments --------------------------------------------
# Added 2026-10-14. Each search runs as -J gap-s12-<ID>-exp from benchmarks/tier2/ceiling.sh with --allocator
# expandable (benchmarks/fuse/ceiling_probe.py, native_allocator) on the H100 of lane 2. --card h100-expandable writes
# their probe rows into a file of their own, so the two H100 files stay byte for byte. The card holds no time rows, so
# the wrapped card_problem refuses a time line. Native Boltz-2 keeps control=yes there, as it is the same program in
# both files. Probe rows take no bus check, so the card at bus 38:00.0 passes.

GAP_S12 = re.compile(r"gap-s12-(?P<arm>.+)-exp")
EXPANDABLE_CARD = "h100-expandable"
CARD_FILES[EXPANDABLE_CARD] = (None, "tier2_ceiling_probes_h100_expandable.csv")
CARD_GRES[EXPANDABLE_CARD] = plan.OPTIONS["--gres"]
CARD_NAME[EXPANDABLE_CARD] = "H100"


def job_name(name):
    """The parts of a job name: the match of NAME, or for a search of row S12 the same keys, or None."""
    m = NAME.fullmatch(name)
    if m is not None:
        return m
    gap = GAP_S12.fullmatch(name)
    return None if gap is None else dict(prefix="gap", step="ceiling", arm=gap["arm"], block=None, n=None, r=None)


_before_gap_card_problem = card_problem
_before_gap_card_rows = card_rows


def card_problem(lines, queue, card):
    """As before, and the searches of row S12 go to --card h100-expandable, which holds nothing else."""
    _before_gap_card_problem(lines, queue, card)
    for x in lines:
        gap = GAP_S12.fullmatch(x["name"]) is not None
        if card == EXPANDABLE_CARD and not gap:
            raise SystemExit(f"{queue} line {x['line']}: {x['name']} is no search of row S12 of the gap gate, and "
                             f"--card {EXPANDABLE_CARD} holds those only")
        if card != EXPANDABLE_CARD and gap:
            raise SystemExit(f"{queue} line {x['line']}: {x['name']} is a search of row S12 of the gap gate. Collect "
                             f"its queue with --card {EXPANDABLE_CARD}, into its own file")


def card_rows(probes, card):
    """As before, and in --card h100-expandable a check on each row whose label or allocator is not expandable
    segments (the runner's setting, tools/tier2_reference/runner.py:183, in the words of ALLOCATOR)."""
    _before_gap_card_rows(probes, card)
    if card != EXPANDABLE_CARD:
        return
    for r in probes:
        texts = []
        if not re.search(r"-expandable(?=-|$)", r["label"]):
            texts.append(f"the label {r['label']} names no expandable segments")
        if r["allocator"] != ALLOCATOR["expandable_segments:True"]:
            texts.append(f"the allocator is {r['allocator'] or 'unknown'}, not expandable segments")
        for text in texts:
            r["checks"] = text if r["checks"] == "ok" else f"{r['checks']}; {text}"



# ---- Gate part 9: OpenFold3's memory pull requests and native v0.5.0 --------------------------------------------------
# Historical of3pr jobs name n2048 points, decide/search probes and bisect follow-ons.
# Codes 318, 321 and 050 select the arm. --card h100-of3pr writes their rows only
# to of3_pr_probes_h100.csv, with seven additional columns.
# Their wrapper, tools/openfold3_reference/pr.py, writes the status layout of native OpenFold3's (p2.py), so the readers
# of the control read them too (is_of3_control). Each row also checks the pinned head, DeepSpeed's calls (stop rule 2), the required
# paths in every forward (stop rule 3), the checkpoint of its arm, the allocator and the card's bus.

OF3PR = re.compile(r"of3pr-(?P<step>n2048|decide|search|bisect)-(?P<code>318|321|050)(?:-\d+)?")
OF3PR_ARMS = {"318": "OF3p2-pr318", "321": "OF3ob-pr321", "050": "OF3ob-cueq"}
OF3PR_STEPS = {"n2048": "smoke", "decide": "ceiling", "search": "ceiling", "bisect": "bisect"}
OF3PR_PROGRAMS = {"openfold3-pr318": "OF3p2-pr318", "openfold3-pr321": "OF3ob-pr321",
                  "openfold3-ob-0.5.0": "OF3ob-cueq"}
OF3PR_CARD = "h100-of3pr"
OF3PR_FILE = "of3_pr_probes_h100.csv"
OF3PR_COLUMNS = ["pull_request", "head_commit", "configuration", "checkpoint", "failure_module", "forward",
                 "forward_kind"]
# Lane 1, the card of record for host copies, runs #318 and native v0.5.0. Only #321 may run on either H100 (read-back
# item 3 of the gate, decision 211)
OF3PR_BUSES = {"OF3p2-pr318": ("27:00.0",), "OF3ob-pr321": ("27:00.0", "38:00.0"), "OF3ob-cueq": ("27:00.0",)}
CARD_FILES[OF3PR_CARD] = (None, OF3PR_FILE)
CARD_GRES[OF3PR_CARD] = plan.OPTIONS["--gres"]
CARD_NAME[OF3PR_CARD] = "H100"
_before_of3pr_job_name = job_name
_before_of3pr_is_of3_control = is_of3_control
_before_of3pr_kernel_problem = kernel_problem
_before_of3pr_expected_checkpoint = expected_checkpoint
_before_of3pr_checkpoint_name = checkpoint_name
_before_of3pr_card_problem = card_problem
_before_of3pr_card_rows = card_rows
_before_of3pr_write = write
_before_of3pr_collector = Collector


def of3pr_profile(arm):
    """The profile of tools/openfold3_reference/pr.py that runs the arm."""
    from tools.openfold3_reference.pr import PROFILES

    return next(profile for profile in PROFILES.values() if profile["arm"] == arm)


def job_name(name):  # noqa: F811
    """As before, and a job of gate part 9 with the keys of NAME."""
    m = _before_of3pr_job_name(name)
    if m is not None:
        return m
    pr = OF3PR.fullmatch(name)
    return None if pr is None else dict(prefix="of3pr", step=OF3PR_STEPS[pr["step"]], arm=OF3PR_ARMS[pr["code"]],
                                        block=None, n=None, r=None)


def is_of3_control(st):  # noqa: F811
    """Native OpenFold3 0.4.3, or a program of gate part 9, whose wrapper writes the same status layout."""
    return _before_of3pr_is_of3_control(st) or st.get("program") in OF3PR_PROGRAMS


def kernel_problem(arm, st, forward):  # noqa: F811
    """As before. An arm of gate part 9 needs every required path of its profile in every forward (stop rule 3), and no
    call of DeepSpeed's or Triton's Evoformer attention (stop rule 2), as its wrapper refuses (pr.py, Counters.check)."""
    if arm not in OF3PR_ARMS.values():
        return _before_of3pr_kernel_problem(arm, st, forward)
    from tools.openfold3_reference.pr import FORBIDDEN

    required = of3pr_profile(arm)["required"]
    each = st.get("kernel_forwards") or []
    texts = []
    for i, counts in enumerate(each or [{}]):
        missing = [k for k in required if counts.get(k, 0) < 1]
        if missing:
            texts.append(f"no {' and no '.join(missing)} call in forward {i + 1} (stop rule 3)")
        ran = [k for k in FORBIDDEN if counts.get(k, 0) > 0]
        if ran:
            texts.append(f"{' and '.join(ran)} ran in forward {i + 1} (stop rule 2)")
    return "; ".join(texts)


def expected_checkpoint(arm):  # noqa: F811
    """As before: #318 loads the control's preview2 checkpoint, #321 and native v0.5.0 the OpenBind one
    (tools/openfold3_reference/release.py:36-38)."""
    if arm in OF3PR_ARMS.values() and of3pr_profile(arm)["checkpoint"] != "of3-p2-155k.pt":
        from tools.openfold3_reference.release import CHECKPOINT_SHA256

        return CHECKPOINT_SHA256
    return OF3_CHECKPOINT if arm in OF3PR_ARMS.values() else _before_of3pr_expected_checkpoint(arm)


def checkpoint_name(arm):  # noqa: F811
    return of3pr_profile(arm)["checkpoint"] if arm in OF3PR_ARMS.values() else _before_of3pr_checkpoint_name(arm)


def card_problem(lines, queue, card):  # noqa: F811
    """As before, and the jobs of gate part 9 go to --card h100-of3pr, which holds nothing else."""
    _before_of3pr_card_problem(lines, queue, card)
    for x in lines:
        ours = x["prefix"] == "of3pr"
        if card == OF3PR_CARD and not ours:
            raise SystemExit(f"{queue} line {x['line']}: {x['name']} is no job of gate part 9, and --card "
                             f"{OF3PR_CARD} holds those only")
        if card != OF3PR_CARD and ours:
            raise SystemExit(f"{queue} line {x['line']}: {x['name']} is a job of gate part 9. Collect its queue with "
                             f"--card {OF3PR_CARD}, into its own file")


def card_rows(probes, card):  # noqa: F811
    """As before, and in --card h100-of3pr a check on each row whose bus is not its arm's lane, or whose allocator is
    not PyTorch's default. Only a label of expandable segments takes those (read-back item 5)."""
    _before_of3pr_card_rows(probes, card)
    if card != OF3PR_CARD:
        return
    for r in probes:
        texts = []
        buses = OF3PR_BUSES.get(r["arm"], ())
        if r["pci_bus"] and not any(r["pci_bus"].endswith(bus) for bus in buses):
            texts.append(f"the bus {r['pci_bus']} is not the lane of {r['arm']} ({' or '.join(buses)})")
        want = "expandable segments" if re.search(r"-expandable(?=-|$)", r["label"]) else ALLOCATOR[None]
        if r["allocator"] != want:
            texts.append(f"the allocator is {r['allocator'] or 'unknown'}, not {want}")
        for text in texts:
            r["checks"] = text if r["checks"] == "ok" else f"{r['checks']}; {text}"


def write(path, columns, rows):  # noqa: F811
    """As before, and the probe file of gate part 9 takes OF3PR_COLUMNS after the probe columns."""
    if Path(path).name == OF3PR_FILE:
        columns = [*columns, *OF3PR_COLUMNS]
    return _before_of3pr_write(path, columns, rows)


class Collector(_before_of3pr_collector):  # noqa: F811
    """As before, and in --card h100-of3pr the five facts of each row, the checks of its record and one row for each
    forward. The gate compares the cold and the warm peaks at 2048 tokens apart (decision rules 1 and 5), and a probe's
    own peak is the largest over its forwards (measurement.py:82-83)."""

    def probe_rows(self):
        rows = super().probe_rows()
        if self.card != OF3PR_CARD:
            return rows
        out = []
        for row in rows:
            forwards = getattr(self, "of3pr_forwards", {}).get((row["job"], row["arm"], row["probe"]), [])
            if not forwards:
                out.append(dict(row, forward="", forward_kind=""))
            for i, f in enumerate(forwards):
                out.append(dict(row, forward=i + 1, forward_kind="cold" if i == 0 else "warm",
                                allocated_peak_gib=g4(f.get("allocated_peak_gib")),
                                reserved_peak_gib=g4(f.get("reserved_peak_gib")), execute_s=g1(f.get("execute_s")),
                                coords_finite="yes" if f.get("coords_finite") is True else "no"))
        return out

    def probe_row(self, line, data, summary, probe, k, result, end, blocks):
        row = super().probe_row(line, data, summary, probe, k, result, end, blocks)
        if self.card != OF3PR_CARD:
            return row
        from tools.openfold3_reference.pr import FORBIDDEN

        st, _ = status_of(summary, probe)
        if not hasattr(self, "of3pr_forwards"):
            self.of3pr_forwards = {}
        self.of3pr_forwards[row["job"], row["arm"], row["probe"]] = list(st.get("forwards") or [])
        arm = data.get("arm", "")
        profile = of3pr_profile(arm)
        row.update(pull_request=st.get("pull_request") or ("none" if st else ""), head_commit=st.get("head_commit", ""),
                   configuration=st.get("configuration", ""), checkpoint=checkpoint_name(arm),
                   failure_module=st.get("failure_module") or "")
        texts = []
        heads = {st.get("head_commit"), (st.get("native_source") or {}).get("commit")} - {None}
        if st and heads != {profile["head"]}:
            texts.append(f"the head {', '.join(sorted(heads)) or 'unknown'}, not the pinned {profile['head'][:12]}")
        ran = {k: (st.get("kernel_counts") or {}).get(k, 0) for k in FORBIDDEN}
        if any(ran.values()):
            texts.append(f"DeepSpeed or Triton attention ran in the process: {ran} (stop rule 2)")
        if st and st.get("program") != profile["program"]:
            texts.append(f"the program {st.get('program')}, not {profile['program']}")
        for text in texts:
            row["checks"] = text if row["checks"] == "ok" else f"{row['checks']}; {text}"
        return row


# ---- The ports' whole-run offload (gate 11, owner decisions 419 to 422, added 2026-10-19) -----------------------------
# Each port adds two arms with --offload-whole (benchmarks/fuse/ceiling_probe.py, _port_offload_arms), and store mode
# with the offload after the trunk is its store arm with some phases, named by the run's label. ports.PORT_ARMS names
# every configuration. The offload arms load their model's checkpoint and divide by the reference of their mode's arm.
# A port's driver records offload_whole and offload_whole_phases as official_model.py did before the offload list, and
# the list as offload since (benchmarks/run/boltz2_model.py, offload_settings). kernel_problem checks that the record
# holds the offload of its arm and phases of one of its configurations, or the list of its arm, and the wrapped time_run
# and probe_row check that the phases are the label's. An arm without the offload must record none: the earlier records
# hold no key, which reads as none.
from tools.tier2_reference import ports as port_registry  # noqa: E402

PORT_PROGRAMS = ("streamfold-boltz2", OF3_PORT_PROGRAM, OPENDDE_PORT_PROGRAM)
PORT_IDS = tuple(dict.fromkeys(port_registry.arm_of(conf) for conf in port_registry.PORT_ARMS))
OF3_PORT_ARMS = tuple(a for a in PORT_IDS if port_registry.PORT_ARMS[a][0] == "OF3p2")
OPENDDE_PORT_ARMS = tuple(a for a in PORT_IDS if port_registry.PORT_ARMS[a][0] == "OpenDDE")
OPENDDE_ARMS = (OPENDDE_PORT_REFERENCE, *OPENDDE_PORT_ARMS)
_before_offload_references = references
_before_offload_kernel_problem = kernel_problem
_before_offload_collector = Collector


def references(arm, prefix=""):  # noqa: F811
    """An offload arm divides by the reference of its mode's arm, else as before."""
    return _before_offload_references(arm.split("-offload-")[0] if arm in PORT_IDS else arm, prefix)


def recorded_phases(st):
    """The phases of the whole-run offload that a port's record names, in its order: a list or a comma text."""
    phases = st.get("offload_whole_phases") or ()
    return tuple(x.strip() for x in (phases.split(",") if isinstance(phases, str) else phases) if x.strip())


def kernel_problem(arm, st, forward):  # noqa: F811
    """As before, and for a port's arm the offload of its entry_args (ceiling_probe.py, ARMS) and phases of one of its
    configurations (ports.PORT_ARMS)."""
    problem = _before_offload_kernel_problem(arm, st, forward)
    if arm not in PORT_IDS or st.get("program") not in PORT_PROGRAMS:
        return problem
    out = [problem] if problem else []
    entry = DRIVER_ARMS[arm].get("entry_args", ())
    if "--offload" in entry:   # a configuration of the offload list: the record names its list
        want, got = entry[entry.index("--offload") + 1], st.get("offload")
        if got != want:
            out.append(f"offload {'not recorded' if got is None else got}, not the list {want} of {arm}")
        return "; ".join(out)
    want = "--offload-whole" in entry   # old spelling, kept for the check across the rename
    got = st.get("offload_whole")
    if want and got is not True:
        out.append(f"offload_whole {'not recorded' if got is None else got}, not the whole-run offload of {arm}")
    elif not want and got:
        out.append(f"offload_whole {got}, but {arm} runs without the whole-run offload")
    if want:
        phases = recorded_phases(st)
        allowed = [p for conf, (_, _, p) in port_registry.PORT_ARMS.items() if port_registry.arm_of(conf) == arm]
        if phases not in allowed:
            out.append(f"offload phases {','.join(phases) or 'not recorded'}, not those of a configuration of {arm}: "
                       + " or ".join(",".join(p) for p in allowed))
    return "; ".join(out)


def offload_label_problem(arm, label, st):
    """A port's offload run whose record names other phases than its label: the label's -phases<names>, or without
    them every phase of the arm. "" for any other run, and for a run without a record."""
    if arm not in PORT_IDS or not st or not st.get("offload_whole"):
        return ""
    conf = port_registry.configuration(arm, label)
    want = port_registry.PORT_ARMS.get(conf, (None, None, None))[2]
    if want is None:
        return f"the label {label} names no configuration of {arm}"
    got = recorded_phases(st)
    if got == want:
        return ""
    return f"the record names the phases {','.join(got) or 'none'}, not the {','.join(want)} of its label"


class Collector(_before_offload_collector):  # noqa: F811
    """As before, and each port offload run's label must name the phases of its record (offload_label_problem)."""

    def time_run(self, line, run, k, probe, summary, st, pdir, *rest):
        rows = super().time_run(line, run, k, probe, summary, st, pdir, *rest)
        problem = offload_label_problem(run["id"], probe["arm"] if probe else "", st) if probe else ""
        if not problem:
            return rows
        return [dict(r, accepted="no", reasons=problem if r["accepted"] == "yes" else f"{r['reasons']} | {problem}")
                for r in rows]

    def probe_row(self, line, data, summary, probe, k, result, end, blocks):
        row = super().probe_row(line, data, summary, probe, k, result, end, blocks)
        st, _ = status_of(summary, probe)
        problem = offload_label_problem(data.get("arm", ""), data.get("label", ""), st)
        if problem:
            row["checks"] = problem if row["checks"] == "ok" else f"{row['checks']}; {problem}"
        return row


# ---- The ports' real inputs (gate 11, block D, owner decision 503 b, added 2026-10-20) ------------------------------
# A port folds a real complex through its driver's smoke interface (benchmarks/fuse/ceiling_probe.py, REAL_INPUT_FORMS),
# whose status has a layout of its own. The probe record names the input and holds R1's facts, real_input. status_of
# reads such a run's status through ceiling_probe.smoke_fields and takes each field that only the runner contract
# writes from another source: the program from the port's folder of R1, the seed and the warm form from command.json,
# the checkpoint and the input from real_input, and the output's samples and tokens from the shapes of outputs.npz.
# The smokes record no software versions, and Boltz-2's records no kernels, so those columns stay empty. The port
# drivers run no CUDA graph. Boltz-2's and OpenDDE's smokes drop the outputs of their first forward, so a cold row reads
# "not accepted" with that reason and keeps its values. OpenFold3's first forward is finite when its repeats are bit
# identical and its last is finite (ceiling_probe.smoke_fields). Under --part ports the time, probe and identity rows
# gain INPUT_COLUMNS at the end, so the Tier 2 headers stay byte for byte. A real row's label ends in -<input>, which the
# -fresh check leaves out, and the token check reads the port's own count. report() keys its medians by the input. A
# real input is exempt from the alignment depth of 2 rows, a rule of the OpenFold3 part's synthetic chain.
from fuse.ceiling_probe import smoke_fields  # noqa: E402

REAL_PROGRAMS = {"boltz2": "streamfold-boltz2", "openfold3": OF3_PORT_PROGRAM, "opendde": OPENDDE_PORT_PROGRAM}
# the array of each port's outputs.npz that holds its tokens, and its axis: Boltz-2's single track s, OpenFold3's
# si_trunk and OpenDDE's [N, N] contact_probs (src/models/opendde/model.py:152)
REAL_TOKEN_ARRAYS = {"boltz2": ("s", -2), "openfold3": ("si_trunk", -2), "opendde": ("contact_probs", -1)}
POSITIONS = "diffusion_samples/atom_positions"   # [samples, atoms, 3] in each port's outputs (compare_outputs.py:20)
INPUT_COLUMNS = ["input", "input_tokens"]
NO_COLD_CHECK = {
    "boltz2": "no finite check of the cold forward: the smoke drops its outputs (benchmarks/run/boltz2_model.py:428)",
    "opendde": "no finite check of the cold forward: the smoke drops its outputs (benchmarks/run/opendde_model.py:265)",
    "openfold3": "no finite check of the cold forward: the repeats are not bit identical"}
_before_real_status_of = status_of
_before_real_settings_of = settings_of
_before_real_input_of = input_of
_before_real_output_of = output_of
_before_real_precision_of = precision_of
_before_real_of3_input_problems = of3_input_problems
_before_real_report = report
_before_real_write = write
_before_real_identity_row = identity_row
_before_real_collector = Collector


def real_family(record):
    """R1's folder of the port, boltz2, openfold3 or opendde, of a real input's probe record or status, else None."""
    facts = (record or {}).get("real_input")
    return Path(facts["folder"]).name if facts and facts.get("folder") else None


def status_of(summary, probe):  # noqa: F811
    """As before, and a real input's status through smoke_fields with the fields of real_input and command.json."""
    st, pdir = _before_real_status_of(summary, probe)
    family = real_family(probe)
    if family is None:
        return st, pdir
    path = pdir / "status.json" if pdir is not None else None
    raw = json.loads(path.read_text()) if path is not None and path.is_file() else None
    # without the driver's file the record's copy holds the mapped fields (ceiling_probe.py, Runner.read_status)
    fields = smoke_fields(family, raw) if raw is not None else st if st.get("interface") == "batch" else None
    cmd, _ = command_of(pdir)
    seed = (fields or {}).get("seed")
    if seed is None and (flag(cmd, "--seed") or "").isdigit():
        seed = int(flag(cmd, "--seed"))
    warm = None if not cmd else flag(cmd, "--repeat") == "2" if family == "openfold3" else "--no-warmup" not in cmd
    facts = probe["real_input"]
    return dict(fields or {}, program=REAL_PROGRAMS[family], interface="batch", real_input=facts, seed=seed,
                warmup=warm, weights_sha256=facts.get("weights_sha256"), checkpoint=facts.get("checkpoint")), pdir


def settings_of(st):  # noqa: F811
    """A real input's settings as its smoke recorded them, with the seed and the warm form of its command, and no CUDA
    graph. The OpenDDE port keeps its planned 10 trunk passes. Every other status reads as before."""
    if st.get("interface") != "batch":
        return _before_real_settings_of(st)
    s = dict(samples=st.get("samples"), trunk_passes=st.get("trunk_passes"), steps=st.get("steps"),
             seed=st.get("seed"), warmup=st.get("warmup"), cuda_graph="no")
    return dict(s, planned_trunk_passes=OPENDDE_TRUNK_PASSES) if st.get("program") == OPENDDE_PORT_PROGRAM else s


def input_of(st, probe):  # noqa: F811
    """A real input's converted input and alignments, the batch it folds as the source batch and the port's own token
    count, from R1's facts. Every other run reads as before."""
    facts = st.get("real_input") or (probe or {}).get("real_input")
    if not facts:
        return _before_real_input_of(st, probe)
    return dict(input_file_sha256=facts.get("input_sha256") or "", sequence_sha256="",
                msa_sha256=facts.get("msa_sha256") or "", source_batch_sha256=facts.get("batch_sha256") or "",
                input_tokens=facts.get("tokens"))


def output_of(st, pdir):  # noqa: F811
    """A real input's samples and tokens from the shapes of its outputs.npz. Every other run reads as before."""
    family = real_family(st)
    if family is None:
        return _before_real_output_of(st, pdir)
    path = pdir / "output" / "outputs.npz" if pdir is not None else None
    if path is None or not path.is_file():
        return None, None, "no outputs.npz in the mirror"
    shapes = npz_shapes(path)
    name, axis = REAL_TOKEN_ARRAYS[family]
    positions, tokens = shapes.get(POSITIONS) or (), shapes.get(name) or ()
    return (positions[-3] if len(positions) >= 3 else None), (tokens[axis] if tokens else None), ""


def precision_of(st):  # noqa: F811
    """Empty for the Boltz-2 smoke, which records no kernels (benchmarks/run/boltz2_model.py:416-420), else as before."""
    if st.get("interface") == "batch" and st.get("program") == "streamfold-boltz2" and not st.get("kernels"):
        return ""
    return _before_real_precision_of(st)


def of3_input_problems(st):  # noqa: F811
    """None for a real input, whose alignment is its own. Every other run as before."""
    return [] if st.get("real_input") else _before_real_of3_input_problems(st)


def report(timing):  # noqa: F811
    """As before for each input apart: the synthetic chain's lines as they were, then each real input's, whose lines
    name it."""
    names = sorted({r.get("input") or "synthetic" for r in timing}, key=lambda x: (x != "synthetic", x))
    if names in ([], ["synthetic"]):
        return _before_real_report(timing)
    out = []
    for name in names:
        lines = _before_real_report([r for r in timing if (r.get("input") or "synthetic") == name])
        out += lines if name == "synthetic" else [line.replace("  N=", f"  {name} N=", 1) for line in lines]
    return out


def write(path, columns, rows):  # noqa: F811
    """As before, and the files of part 4 take INPUT_COLUMNS at the end."""
    if Path(path).name in (*PORT_FILES, IDENTITY_FILE):
        columns = [*columns, *INPUT_COLUMNS]
    return _before_real_write(path, columns, rows)


def identity_row(mirror, port, store, recompute):  # noqa: F811
    """As before, with the input of the store run's time row."""
    row = _before_real_identity_row(mirror, port, store, recompute)
    return dict(row, input=store.get("input") or "synthetic", input_tokens=store.get("input_tokens", ""))


def real_cold_row(row, family, st, label):
    """A real run's time row with its label, and a forward whose finiteness the smoke did not record named so."""
    row = dict(row, label=label)
    i = int(row["forward"]) - 1
    forwards = st.get("forwards") or []
    f = forwards[i] if i < len(forwards) else None
    if f is None or f.get("coords_finite") is not None or f.get("execute_s") is None:
        return row
    old = f"no time: forward {i + 1} did not finish with finite samples"
    reasons = [NO_COLD_CHECK[family] if x == old else x for x in row["reasons"].split(" | ")]
    return dict(row, coords_finite="", reasons=" | ".join(reasons))


class Collector(_before_real_collector):  # noqa: F811
    """As before, and a real input's run reads as the module's comment above says. Under --part ports each time and
    probe row names its input."""

    def time_run(self, line, run, k, probe, summary, st, pdir, *rest):
        family = real_family(probe)
        if family is None:
            rows = super().time_run(line, run, k, probe, summary, st, pdir, *rest)
        else:
            collected, *rest = rest
            label = probe["arm"]
            bare = label.removesuffix(f"-{run['input']}")    # the label's -fresh comes before its input
            key = (str(self.local(line["folder"]).resolve()), run["repeat"], label, run["N"])
            if key in collected:
                collected = {**collected, (*key[:2], bare, key[3]): collected[key]}
            rows = super().time_run(line, run, k, dict(probe, arm=bare), summary, st, pdir, collected, *rest)
            rows = [real_cold_row(r, family, st, label) for r in rows]
        if PART["name"] != "ports":
            return rows
        tokens = input_of(st, probe or {})["input_tokens"]
        return [dict(r, input=run["input"], input_tokens="" if tokens is None else tokens) for r in rows]

    def probe_row(self, line, data, summary, probe, k, result, end, blocks):
        row = super().probe_row(line, data, summary, probe, k, result, end, blocks)
        if PART["name"] == "ports":
            st, _ = status_of(summary, probe)
            tokens = input_of(st, probe)["input_tokens"]
            row.update(input=probe.get("input") or "synthetic", input_tokens="" if tokens is None else tokens)
        return row


# ---- The bit rule of a real input (gate 11, block D, added 2026-10-20) ------------------------------------------------
# Store mode and every other mode of a port give the same bits on one GPU only when the token count is a multiple of
# 16 (src/runtime/pair_stream.py:14-25). OpenDDE's structural count M needs no multiple: every mode runs the refiner's
# updates in the same bands, and a GPU test checks its bits (benchmarks/run/opendde_model.py:194-201). A real input
# holds the port's own count, so its bit_promise reads yes or no by that count, and stays empty while the count is
# unknown, as for a run with no record. An identity row takes its promise from its own two runs: no when either run
# reads no, yes when both read yes, else empty. A real input's identity row whose promise reads no is a description:
# its reasons say so, and a differing array gives a note, not a problem. Every synthetic row keeps the rule of the
# day-2 gate's stop rule 4: its bit_promise reads yes, and a differing array is a problem. Under --part ports the time,
# probe and identity rows take BIT_COLUMNS before INPUT_COLUMNS.
BIT_COLUMNS = ["bit_promise"]
BIT_MULTIPLE = 16
_before_bit_write = write
_before_bit_collector = Collector


def bit_promise(name, tokens):
    """("yes", "no" or "" for an unknown count, and why not) of a run of input NAME: yes for the synthetic chain, else by
    the port's token count."""
    if (name or "synthetic") == "synthetic":
        return "yes", ""
    if not isinstance(tokens, int):
        return "", "the port's token count is unknown"
    if tokens % BIT_MULTIPLE:
        return "no", f"{tokens} tokens, no multiple of {BIT_MULTIPLE}"
    return "yes", ""


def identity_problem(row):
    """The problem of an identity row whose arrays differ (Collector.time_rows of the store and recompute block)."""
    return (f"job {row['job']} at N={row['N']}: {row['arrays_identical']}/{row['arrays_compared']} arrays of "
            f"{row['store']} and {row['recompute']} bit identical ({row['differing_arrays']})")


def pair_promise(store, other):
    """The bit promise of an identity row and why not, from the (promise, why) of its store run and its other run."""
    marks = [store, other]
    for promise, why in marks:
        if promise == "no":
            return promise, why
    for promise, why in marks:
        if promise != "yes":
            return "", why
    return "yes", ""


def write(path, columns, rows):  # noqa: F811
    """As before, and the files of part 4 take BIT_COLUMNS at the end."""
    if Path(path).name in (*PORT_FILES, IDENTITY_FILE):
        return _before_bit_write(path, [*columns, *BIT_COLUMNS], rows)   # INPUT_COLUMNS go after it
    return _before_bit_write(path, columns, rows)


class Collector(_before_bit_collector):  # noqa: F811
    """As before, and under --part ports each time, probe and identity row names its bit promise. A real input's
    identity row without the promise is a description, whose differing arrays give a note, not a problem."""

    def promise(self, name, st, probe):
        return bit_promise(name, input_of(st, probe or {})["input_tokens"])

    def time_run(self, line, run, k, probe, summary, st, pdir, *rest):
        rows = super().time_run(line, run, k, probe, summary, st, pdir, *rest)
        if PART["name"] != "ports":
            return rows
        from tools.tier2_reference import ports
        mark = self.promise(run["input"], st, probe)
        marks = self.__dict__.setdefault("bit_runs", {})
        for r in rows:    # each run's own mark, by its job, N and configuration as the identity rows name them
            marks[r["job"], r["N"], ports.configuration(r["arm"], r.get("label"))] = mark
        return [dict(r, bit_promise=mark[0]) for r in rows]

    def probe_row(self, line, data, summary, probe, k, result, end, blocks):
        row = super().probe_row(line, data, summary, probe, k, result, end, blocks)
        if PART["name"] == "ports":
            row["bit_promise"] = self.promise(probe.get("input"), status_of(summary, probe)[0], probe)[0]
        return row

    def time_rows(self):
        start = len(IDENTITY_ROWS)
        rows = super().time_rows()
        if PART["name"] != "ports":
            return rows
        for row in IDENTITY_ROWS[start:]:
            self.bit_rule(row)
        return rows

    def bit_rule(self, row):
        """The identity row's bit promise from its two runs. A row that promises no bits is a description."""
        marks = self.__dict__.get("bit_runs", {})
        unknown = ("yes", "") if (row.get("input") or "synthetic") == "synthetic" else ("", "no time row of the run")
        promise, why = pair_promise(marks.get((row["job"], row["N"], row["store"]), unknown),
                                    marks.get((row.get("recompute_job", row["job"]), row["N"], row["recompute"]),
                                              unknown))
        row["bit_promise"] = promise
        if promise != "no":
            return
        text = identity_problem(row)
        if text in self.problems:
            self.problems.remove(text)
            self.notes.append(f"{text}: a description, as {why}")
        if not row["reasons"]:
            row["reasons"] = f"description: {why}; the modes need not match bit for bit"


# ---- The split jobs of a real input (gate 11, block D, added 2026-10-20) ---------------------------------------------
# Block D gives some repeats of a port two jobs: store mode and store + offload in one, recompute mode and recompute +
# offload in the other (OpenDDE on 8AQL, OpenFold3 on 7SUC). Bit identity needs one GPU, not one job. So a real input's
# other mode in a job without its port's store mode pairs with the store run of the same port, input, N, repeat, commit
# and card (bus and UUID) in another job. With no such run, or with more than one, it gets a note and no identity row.
# Each identity row names the job of its other run in PAIR_COLUMNS, before BIT_COLUMNS, and a row across two jobs names
# both in its problem. The synthetic chain pairs within one job only, as before.
PAIR_COLUMNS = ["recompute_job"]
PAIR_SAME = ("input", "repeat", "commit", "pci_bus", "gpu_uuid")    # the time row's fields that two jobs must share
_before_pair_write = write
_before_pair_identity_row = identity_row
_before_pair_identity_problem = identity_problem
_before_pair_collector = Collector


def identity_row(mirror, port, store, recompute):  # noqa: F811
    """As before, with the job of the other run."""
    return dict(_before_pair_identity_row(mirror, port, store, recompute), recompute_job=recompute["job"])


def identity_problem(row):  # noqa: F811
    """As before, and a row across two jobs names both."""
    text = _before_pair_identity_problem(row)
    other = row.get("recompute_job", row["job"])
    return text if other == row["job"] else text.replace(f"job {row['job']}", f"jobs {row['job']} and {other}", 1)


def write(path, columns, rows):  # noqa: F811
    """As before, and the identity file takes PAIR_COLUMNS after its own columns."""
    if Path(path).name == IDENTITY_FILE:
        return _before_pair_write(path, [*columns, *PAIR_COLUMNS], rows)
    return _before_pair_write(path, columns, rows)


class Collector(_before_pair_collector):  # noqa: F811
    """As before, and under --part ports the identity rows of a real input's split jobs, as the module's comment above
    says."""

    def time_rows(self):
        rows = super().time_rows()
        if PART["name"] != "ports":
            return rows
        from tools.tier2_reference import ports
        runs = defaultdict(dict)    # (job, N) -> configuration -> a time row of a real input's run
        for r in rows:
            if r.get("accepted") == "superseded" or (r.get("input") or "synthetic") == "synthetic":
                continue
            conf = ports.configuration(r["arm"], r.get("label"))
            if r.get("probe_dir") or conf not in runs[r["job"], r["N"]]:
                runs[r["job"], r["N"]][conf] = dict(r, arm=conf)
        for (job, n), by_conf in runs.items():
            for port, store, other in ports.identity_pairs():
                if store in by_conf or other not in by_conf:
                    continue
                run = by_conf[other]
                found = [c[store] for (j, m), c in runs.items() if j != job and m == n and store in c
                         and all(c[store].get(k) == run.get(k) for k in PAIR_SAME)]
                if len(found) != 1:
                    self.notes.append(f"job {job} at N={n}: {len(found)} store runs of {port} on {run['input']} in "
                                      f"repeat {run['repeat']} on its card, so {other} has no identity row")
                    continue
                row = identity_row(self.mirror, port, found[0], run)
                IDENTITY_ROWS.append(row)
                if row["reasons"]:
                    self.notes.append(f"jobs {row['job']} and {job} at N={n}: {row['reasons']}, so no identity counts")
                elif row["arrays_identical"] != row["arrays_compared"]:
                    self.problems.append(identity_problem(row))
                self.bit_rule(row)
        return rows


# ---- Gate 11's blocks A and C (owner decisions 682 and 683, added 2026-10-20) -----------------------------------------
# A gate-11 queue names its block in its first line (ports.gate11_block_of), and its time lines name each run by a token
# ID[:PHASES][@INPUT][=N] (benchmarks/fuse/tier1_timing.sh:12). Each run records its bare ID, its phases, its input and
# its length in runs_<job>.tsv (benchmarks/fuse/tier1_timing.sh:192-202), so a t2p line's arms read as the IDs of its tokens in the
# order its repeat runs them, and each run must record the parts of its token (time_run). A gate-11 line's planned
# order comes from ports.gate11_jobs, and a line whose tokens differ from the plan's is a problem. Under --part ports
# each time row names the phase of its forward's largest allocated peak, and each probe row the phase of the probe's
# peak over its forwards (peak_phase, PEAK_COLUMNS). The day-2 port rows read superseded (the gate's Reuse audit): the
# whole-run offload build changed the ports' bits and lifetimes (decision 419), and gate 11 measures each mode again.
# The rows of the references stay valid. The identity rows of the day-2 jobs stay in the identity file with the same
# mark in reasons, so no figure or note reads them as current.
GATE11_WHY = ("superseded: the whole-run offload build changed the port's bits and lifetimes (decision 419), and gate "
              "11 measures its modes again")
GATE11_SUPERSEDED = {
    "1b882900076578a809156d25c79171eb31fecafd": (("Boltz2-S", "Boltz2-S-recompute", "OpenDDE-S", "OpenDDE-S-recompute"),
                                                 GATE11_WHY),
    "b93d4a3b9fa5bc59c20c851dceebff1818c6d797": (("OF3p2-S", "OF3p2-S-recompute"), GATE11_WHY)}
SUPERSEDED.update(GATE11_SUPERSEDED)
PEAK_COLUMNS = ["peak_phase"]
_before_gate11_read_queue = read_queue
_before_gate11_write = write
_before_gate11_collector = Collector


def read_queue(queue, submitted):  # noqa: F811
    """As before, and each t2p time line's tokens in the order its repeat runs them (tokens) and their IDs (arms). A
    gate-11 queue's time lines take the plan's order of their block (planned_arms) and its tokens (planned_tokens)."""
    from tools.tier2_reference import ports
    lines, root = _before_gate11_read_queue(queue, submitted)
    named = ports.gate11_block_of(queue)
    planned = {job["name"]: job for job in ports.gate11_jobs(named[0])} if named else {}
    rows = Path(queue).read_text().splitlines()
    for x in lines:
        if x["prefix"] != ports.PREFIX or x["kind"] != "time":
            continue
        _, env, _, argv = parse_sbatch(rows[x["line"] - 1])
        x["tokens"] = ports.run_order(dict(argv=argv, env=env))
        x["arms"] = [ports.split_token(token)[0] for token in x["tokens"]]
        if not named:
            continue
        x.pop("planned_arms", None)
        if x["name"] in planned:
            order = ports.gate11_run_order(planned[x["name"]])
            x["planned_arms"] = tuple(ports.split_token(token)[0] for token in order)
            x["planned_tokens"] = list(order)
    return lines, root


def peak_phase(st, forward=None):
    """The phase of the largest allocated peak in forward FORWARD (0 is the first) of a status, or over all its forwards
    when FORWARD is None. A status without phase rows gives its recorded peak_phase for its last forward, else ""."""
    forwards = st.get("forwards") or []
    peaks = {}
    for f in forwards if forward is None else forwards[forward:forward + 1]:
        for name, row in (f.get("phases") or {}).items():
            value = row.get("allocated_gib", row.get("allocated_peak_gib"))
            if value is not None:
                peaks[name] = max(value, peaks.get(name, value))
    if peaks:
        return max(peaks, key=peaks.get)
    return (st.get("peak_phase") or "") if forward is None or forward >= len(forwards) - 1 else ""


def write(path, columns, rows):  # noqa: F811
    """As before, and the time and probe files of part 4 take PEAK_COLUMNS after their own columns."""
    if Path(path).name in PORT_FILES:
        columns = [*columns, *PEAK_COLUMNS]
    return _before_gate11_write(path, columns, rows)


class Collector(_before_gate11_collector):  # noqa: F811
    """As before, and each run must record its token, a gate-11 line must run the plan's tokens, the rows of part 4 name
    their peak phase, and the day-2 jobs keep identity rows marked superseded."""

    def time_rows(self):
        for x in getattr(self, "lines", ()):    # a test's collector may hold no queue
            if x["job"] and x.get("planned_tokens") is not None and x["tokens"] != x["planned_tokens"]:
                self.problems.append(f"job {x['job']} ({x['name']}): the line runs {x['tokens']}, not the tokens "
                                     f"{x['planned_tokens']} of gate 11's plan")
        rows = super().time_rows()
        if PART["name"] == "ports":
            self.superseded_identity(rows)
        return rows

    def time_run(self, line, run, k, probe, summary, st, pdir, *rest):
        rows = super().time_run(line, run, k, probe, summary, st, pdir, *rest)
        from tools.tier2_reference import ports
        tokens = (line or {}).get("tokens") or []    # a test may pass no line
        if k <= len(tokens):
            arm, phases, name, n = ports.split_token(tokens[k - 1])
            got = (run["id"], run.get("phases") or "", run.get("input") or "synthetic", int(run["N"]))
            want = (arm, phases, name, n or line["N"])
            if got != want:
                text = f"{got[0]} with the phases {got[1] or 'of its own'}"
                if got[2:] != want[2:]:
                    text += f" on {got[2]} at {got[3]} tokens"
                self.problems.append(f"job {line['job']} ({line['name']}): run {k} records {text}, not the token "
                                     f"{tokens[k - 1]}")
        if PART["name"] != "ports":
            return rows
        return [dict(r, peak_phase=peak_phase(st or {}, int(r["forward"]) - 1)) for r in rows]

    def probe_row(self, line, data, summary, probe, k, result, end, blocks):
        row = super().probe_row(line, data, summary, probe, k, result, end, blocks)
        if PART["name"] == "ports":
            row["peak_phase"] = peak_phase(status_of(summary, probe)[0])
        return row

    def superseded_identity(self, rows):
        """The identity rows of the jobs of GATE11_SUPERSEDED, as the identity rows of other jobs, marked superseded in
        their reasons, with no problem and no note."""
        from tools.tier2_reference import ports
        runs = defaultdict(dict)    # (job, N) -> configuration -> a time row of the run
        for r in rows:
            if r.get("accepted") != "superseded" or r.get("commit") not in GATE11_SUPERSEDED:
                continue
            conf = ports.configuration(r["arm"], r.get("label"))
            if r.get("probe_dir") or conf not in runs[r["job"], r["N"]]:
                runs[r["job"], r["N"]][conf] = dict(r, arm=conf)
        for (job, n), by_conf in runs.items():
            for port, store, other in ports.identity_pairs():
                if store in by_conf and other in by_conf:
                    row = identity_row(self.mirror, port, by_conf[store], by_conf[other])
                    row["reasons"] = "; ".join(x for x in (GATE11_SUPERSEDED[by_conf[store]["commit"]][1],
                                                           row["reasons"]) if x)
                    IDENTITY_ROWS.append(row)
                    self.bit_rule(row)


if __name__ == "__main__":
    sys.exit(main())
