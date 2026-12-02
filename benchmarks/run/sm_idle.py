#!/usr/bin/env python3
"""Estimate idle SM time from diffusion and trunk profiles, retaining acceptance checks.

Replay windows include eager sampler work; active-SM estimates distinguish gaps, narrow grids and tails.
The reader keeps trace-inflation bounds, whole-graph lower bounds and tool/counter checks separate.
Profiled seconds describe the traced workload, not an unprofiled deployment speed.

See README.md for report layout and the read command.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import difflib
import importlib.util
import json
import math
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

READ = "read"
STEPS_OF_RECORD = 200
WARM_FIRST = 3
FLOOR = 0.0197   # the H100 time floor
GRAPH_SHARE = 0.02   # rule 7: a kernel-free trunk share above it points to a CUDA graph
# The runs of the bars (the gate's "The bars"): store mode, 5 samples, 4 trunk passes, 200 steps, fuse1's 27:00.0.
# Each time is the median of the runs' status files, one time at a time, to 10 ms. The read writes them as rows.
OF_RECORD = {1024: {"run_s": 26.87, "diffusion_s": 19.79, "trunk_s": 6.35,
                    "job": "18306;18309;18312;18370;18374;18375;18418", "commit": "99401fff1;05530a09b;7c486fa64"},
             4096: {"run_s": 408.65, "diffusion_s": 103.38, "trunk_s": 278.69, "job": "18436", "commit": "7c486fa64"}}
RECORD_CARD = {"node": "fuse1", "pci_bus": "00000000:27:00.0"}
PHASE_TOLERANCE, INFLATION_LIMIT, MATCH_SHARE = 0.05, 0.02, 0.99   # P16, stop rule 6 and stop rule 5
BLOCKS_PER_PASS = 48
BLOCK, TRACK = "sf::block:pairformer", "sf::track:"
TRACKS = ("pair", "single_logits", "single_attention", "single_transition")
TOOL_VERSIONS = {"nsys": "2025.1.3", "ncu": "2025.2.0"}
COUNTER_ERRORS = ("ERR_NVGPUCTRPERM", "RmProfilingAdminOnly")
SM_SHARE, ENGINE_SHARE = re.compile(r"^SMs? Active", re.I), re.compile(r"^GR Active", re.I)
# The card when an export names none: the H100 PCIe of record. A CTA holds 1 KiB of shared memory for the system, and
# registers go to a warp in units of 256.
CARD = {"smCount": 114, "maxWarpsPerSm": 64, "maxBlocksPerSm": 32, "maxRegistersPerSm": 65536,
        "maxShmemPerSm": 233472, "threadsPerWarp": 32}
RESERVED_SHARED, REGISTER_UNIT = 1024, 256
ROW_FIELDS = ("name", "tokens", "quantity", "value", "unit", "sources", "job", "commit", "node", "pci_bus",
              "tool_version", "checks")


def load_module(repo, relative):
    path = Path(repo) / relative
    spec = importlib.util.spec_from_file_location(f"sm_idle_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cuda_tool(repo, name):
    """The path of ``name`` that ``cuda_tool.sh`` prints, or None."""
    done = subprocess.run(["bash", str(Path(repo) / "benchmarks/cluster/cuda_tool.sh"), name], capture_output=True,
                          text=True)
    return done.stdout.strip() or None if done.returncode == 0 else None


def base_name(name):
    """A kernel's function name without namespace, template and arguments, as nsys's ``shortName`` gives it."""
    depth, kept = 0, []
    for ch in str(name):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(depth - 1, 0)
        elif depth == 0:
            kept.append(ch)
    text = "".join(kept).split("(", 1)[0].strip().removeprefix("void ").strip()
    return text.rsplit("::", 1)[-1] or str(name)


def ctas_per_sm(threads, registers, shared, carveout, card):
    warps = max(1, -(-threads // card["threadsPerWarp"]))
    limits = [card["maxBlocksPerSm"], card["maxWarpsPerSm"] // warps]
    if registers:
        per_warp = -(-registers * card["threadsPerWarp"] // REGISTER_UNIT) * REGISTER_UNIT
        limits.append(card["maxRegistersPerSm"] // (per_warp * warps))
    limits.append((carveout or card["maxShmemPerSm"]) // (shared + RESERVED_SHARED))
    return max(1, min(limits))


def waves(grid, per_sm, sms):
    """The waves of a grid and its active-SM fraction: every full wave busy, min(CTAs, SMs) of the last one."""
    full, rest = divmod(grid, per_sm * sms)
    rounds = full + (rest > 0)
    if rounds == 0:
        return 0.0, 1.0
    return grid / (per_sm * sms), (full + min(rest, sms) / sms) / rounds


# ---- the exports -------------------------------------------------------------------------------------------------

def read_nsys(path, ta):
    """The card, the kernels, the launch calls, the NVTX ranges, the graph records and the GPU metric samples."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = ta.tables(con)
    strings = dict(con.execute("SELECT id, value FROM StringIds")) if "StringIds" in tables else {}
    card = dict(CARD)
    if "TARGET_INFO_GPU" in tables:
        keys = [k for k in CARD if k in ta.columns(con, "TARGET_INFO_GPU")]
        row = con.execute(f"SELECT {', '.join(keys)} FROM TARGET_INFO_GPU").fetchone() if keys else None
        card.update({k: int(v) for k, v in zip(keys, row or ()) if v})
    kernels = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        cols = ta.columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
        pick = [c if c in cols else d for c, d in (
            ("gridX", "1"), ("gridY", "1"), ("gridZ", "1"), ("blockX", "1"), ("blockY", "1"), ("blockZ", "1"),
            ("registersPerThread", "0"), ("staticSharedMemory", "0"), ("dynamicSharedMemory", "0"),
            ("sharedMemoryExecuted", "0"), ("graphNodeId", "NULL"))]
        name = "shortName" if "shortName" in cols else "demangledName"
        for row in con.execute(f"SELECT start, end, correlationId, {name}, {', '.join(pick)} "
                               "FROM CUPTI_ACTIVITY_KIND_KERNEL"):
            start, end, corr, text, gx, gy, gz, bx, by, bz, regs, static, dynamic, carveout, node = row
            kernels.append({"start": int(start), "end": int(end), "corr": corr,
                            "name": base_name(strings.get(text, text)), "grid": gx * gy * gz,
                            "threads": bx * by * bz, "registers": regs or 0, "shared": (static or 0) + (dynamic or 0),
                            "carveout": carveout or 0, "graph": node is not None})
    kernels.sort(key=lambda k: k["start"])
    launches = {}
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for start, tid, corr in con.execute(f"SELECT start, globalTid, correlationId FROM {table}"):
                launches[corr] = (tid, int(start))
    ranges = []
    if "NVTX_EVENTS" in tables:
        cols = ta.columns(con, "NVTX_EVENTS")
        text_id = "textId" if "textId" in cols else "NULL"
        for start, end, text, tid_text, tid in con.execute(f"SELECT start, end, text, {text_id}, globalTid FROM "
                                                           "NVTX_EVENTS WHERE end IS NOT NULL AND end > start"):
            text = text if text is not None else strings.get(tid_text)
            if text is not None:
                ranges.append({"start": int(start), "end": int(end), "name": text, "tid": tid})
    ranges.sort(key=lambda r: r["start"])
    graphs = []
    for table in sorted(t for t in tables if "GRAPH_TRACE" in t):
        corr = "correlationId" if "correlationId" in ta.columns(con, table) else "NULL"
        graphs += [(int(s), int(e), c) for s, e, c in con.execute(f"SELECT start, end, {corr} FROM {table}")]
    metrics, devices, names = defaultdict(list), defaultdict(set), {}
    if {"GPU_METRICS", "TARGET_INFO_GPU_METRICS"} <= tables:   # only the SM and engine shares: 20 kHz fills memory
        query = "SELECT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS"
        names = {(t, m): n for t, m, n in con.execute(query)}
        by_metric = {m: n for (_, m), n in names.items()}   # for samples whose typeId the table does not name
        wanted = sorted({m for (_, m), n in names.items() if SM_SHARE.search(n) or ENGINE_SHARE.search(n)})
        if wanted:
            for ts, t, m, value in con.execute("SELECT timestamp, typeId, metricId, value FROM GPU_METRICS WHERE "
                                               f"metricId IN ({', '.join(map(str, wanted))})"):
                name = names.get((t, m)) or by_metric.get(m, f"metric {m}")
                metrics[name].append((int(ts), float(value)))
                devices[name].add(t)
    con.close()
    for samples in metrics.values():
        samples.sort()
    return {"card": card, "kernels": kernels, "launches": launches, "ranges": ranges, "graphs": sorted(graphs),
            "metrics": dict(metrics), "metric_devices": max((len(d) for d in devices.values()), default=0),
            "metric_names": sorted(set(names.values())), "tables": sorted(tables)}


def number(cell):
    try:
        return float(str(cell).replace(",", ""))
    except ValueError:
        return None


def read_raw(path):
    """The launches of an ncu raw CSV page, in launch order: name, time, a, occupancy and the launch's limits."""
    lines = Path(path).read_text().splitlines()
    first = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if first is None:
        return []
    reader = csv.reader(lines[first:])
    header = next(reader)
    next(reader, None)   # the units
    out = []
    for cells in reader:
        cell = dict(zip(header, cells))
        get = {k: number(v) for k, v in cell.items()}
        active, elapsed = get.get("sm__cycles_active.avg"), get.get("sm__cycles_elapsed.avg")
        limits = [get.get(f"launch__occupancy_limit_{k}") for k in ("blocks", "registers", "shared_mem", "warps")]
        out.append({"name": base_name(cell.get("Kernel Name", "")), "ns": get.get("gpu__time_duration.sum"),
                    "a": active / elapsed if active is not None and elapsed else None,
                    "occupancy": get.get("sm__warps_active.avg.pct_of_peak_sustained_active"),
                    "grid": int(get.get("launch__grid_size") or 0), "threads": int(get.get("launch__block_size") or 0),
                    "registers": int(get.get("launch__registers_per_thread") or 0),
                    "shared": int((get.get("launch__shared_mem_per_block_static") or 0)
                                  + (get.get("launch__shared_mem_per_block_dynamic") or 0)),
                    "ctas_per_sm": int(min(limits)) if None not in limits else None})
    return out


# ---- the measures -------------------------------------------------------------------------------------------------

class Model:
    """The active-SM fraction of each kernel: ncu's a by position in a replay, else the waves model with δ."""

    def __init__(self, card, delta=0.0, by_position=None, source=None):
        self.card, self.delta, self.by_position, self.source = card, delta, by_position or {}, source

    def waves(self, k):
        per_sm = k.get("ctas_per_sm") or ctas_per_sm(k["threads"], k["registers"], k["shared"], k.get("carveout", 0),
                                                     self.card)
        return waves(k["grid"], per_sm, self.card["smCount"])

    def idle(self, k):
        """The idle fraction of kernel ``k`` and its kind, narrow or tail."""
        count, active = self.waves(k)
        kind = "narrow" if count < 1 else "tail"
        if k.get("position") in self.by_position:
            return 1 - self.by_position[k["position"]], kind
        d = k["end"] - k["start"]
        return (min(d, d * (1 - active) + self.delta * active) / d if d > 0 else 0.0), kind


def fit_delta(kernels, card):
    """The start and drain time per kernel that fits ncu's idle time ``d (1 - a)`` to ``d (1 - w) + δ w``."""
    model, num, den = Model(card), 0.0, 0.0
    for k in kernels:
        if k["ns"] and k["a"] is not None and k["grid"] and k["threads"]:
            w = model.waves(k)[1]
            num, den = num + w * k["ns"] * (w - k["a"]), den + w * w
    return max(num / den, 0.0) if den else 0.0


def match_replay(replay, ncu):
    """Map each kernel position of one replay to ncu's launch with its name, in order. Returns the map and the share
    of the replay's time that it covers."""
    names = [k["name"] for k in replay]
    blocks = difflib.SequenceMatcher(None, names, [k["name"] for k in ncu], autojunk=False).get_matching_blocks()
    mapped = {i + n: ncu[j + n]["a"] for i, j, size in blocks for n in range(size) if ncu[j + n]["a"] is not None}
    total = sum(k["end"] - k["start"] for k in replay)
    covered = sum(replay[i]["end"] - replay[i]["start"] for i in mapped)
    return mapped, covered / total if total else 0.0


def samples_in(samples, a, b):
    starts = [s for s, _ in samples]
    return [v for _, v in samples[bisect.bisect_left(starts, a):bisect.bisect_left(starts, b)]]


def shares(window, busy, kernels, starts, longest, model, sm_samples):
    """The idle shares of one window: gaps, narrow kernels, tails, E2 and E1."""
    a, b = window
    span = b - a
    out = {"ns": span, "gap": (span - busy.total(a, b)) / span, "narrow": 0.0, "tail": 0.0}
    for k in kernels[bisect.bisect_left(starts, a - longest):bisect.bisect_left(starts, b)]:
        part = min(k["end"], b) - max(k["start"], a)
        if part > 0:
            fraction, kind = model.idle(k)
            out[kind] += part * fraction / span
    out["e2"] = out["gap"] + out["narrow"] + out["tail"]
    seen = samples_in(sm_samples, a, b) if sm_samples is not None else []
    out["e1"] = 1 - statistics.fmean(seen) / 100 if seen else None
    out["e1_samples"] = len(seen)
    return out


def rebuild(once, step, key):
    """R at 200 steps from the one-time window and the median warm step."""
    if once.get(key) is None or step.get(key) is None:
        return None
    t1, ts = once["ns"], step["ns"]
    return (STEPS_OF_RECORD * step[key] * ts + once[key] * t1) / (STEPS_OF_RECORD * ts + t1)


def phase_window(data, name):
    found = [r for r in data["ranges"] if r["name"] == f"sf::phase:{name}"]
    return (found[-1]["start"], found[-1]["end"]) if found else None


def holder(ranges, starts, tid, t):
    """The index of the range of ``ranges`` (sorted, apart, with ``starts``) that holds time ``t`` on thread
    ``tid``, or None."""
    i = bisect.bisect_right(starts, t) - 1
    return i if i >= 0 and t < ranges[i]["end"] and ranges[i]["tid"] == tid else None


def measure_trunk(data, window, passes, ta):
    """The block's shares in the trunk phase: s_L, the logits and the pair track over each block's span, their
    medians, f and the kernel-free share. ``check_blocks`` is stop rule 5's block check."""
    a, b = window
    blocks = [r for r in data["ranges"] if r["name"] == BLOCK and a <= r["start"] < b]
    tracks = [r for r in data["ranges"] if r["name"].startswith(TRACK) and a <= r["start"] < b]
    block_starts, track_starts = [r["start"] for r in blocks], [r["start"] for r in tracks]
    held = defaultdict(list)
    for track in tracks:
        i = holder(blocks, block_starts, track["tid"], track["start"])
        if i is not None:
            held[i].append(track["name"][len(TRACK):])
    per_block = [defaultdict(float) for _ in blocks]
    edges = [[None, None] for _ in blocks]
    inside = [k for k in data["kernels"] if a <= k["start"] < b]
    for k in inside:
        tid, t = data["launches"].get(k["corr"], (None, None))
        i = holder(blocks, block_starts, tid, t) if t is not None else None
        if i is None:
            continue
        first, last = edges[i]
        edges[i] = [k["start"] if first is None else min(first, k["start"]), max(last or 0, k["end"])]
        j = holder(tracks, track_starts, tid, t)
        per_block[i][tracks[j]["name"][len(TRACK):] if j is not None else "other"] += k["end"] - k["start"]
    spans = [0 if first is None else last - first for first, last in edges]
    good = [i for i, span in enumerate(spans) if span > 0]

    def median_share(*names):
        return statistics.median(sum(per_block[i][n] for n in names) / spans[i] for i in good) if good else None
    busy = ta.Union([(k["start"], k["end"]) for k in inside]).total(a, b)
    return {"blocks": len(blocks), "s_L": median_share("single_attention", "single_transition"),
            "logits": median_share("single_logits"), "pair": median_share("pair"),
            "f": sum(spans) / (b - a) if b > a else None, "kernel_free": 1 - busy / (b - a) if b > a else None,
            "check_blocks": len(blocks) == BLOCKS_PER_PASS * passes and len(good) == len(blocks)
            and all(sorted(held[i]) == sorted(TRACKS) for i in range(len(blocks)))}


def measure_nsys(run, data, ta, model_of):
    """The diffusion phase's windows, idle shares and R, the inflation, the block shares and the checks of one nsys
    run. ``model_of(tokens, card, replay)`` gives the a of each kernel (:class:`Model`)."""
    rec, config = run["record"], run["record"].get("configuration", {})
    out = {"diffusion": None, "trunk": None, "checks": {}}
    phase = phase_window(data, "diffusion")
    if phase is None:
        out["checks"]["phases"] = "no sf::phase:diffusion range"
        return out
    a, b = phase
    groups = defaultdict(list)
    for k in data["kernels"]:
        if k["graph"] and a <= k["start"] < b:
            groups[k["corr"]].append(k)
    if groups:
        mode = "node"
        replays = sorted(({"start": ks[0]["start"], "end": max(k["end"] for k in ks), "kernels": ks}
                          for ks in (sorted(g, key=lambda k: k["start"]) for g in groups.values())),
                         key=lambda r: r["start"])
        for r in replays:
            for i, k in enumerate(r["kernels"]):
                k["position"] = i
    else:
        mode = "graph"
        replays = [{"start": s, "end": e, "kernels": None} for s, e, _ in data["graphs"] if a <= s < b]
    out["graph_trace"] = mode
    steps = config.get("steps")
    warm = replays[WARM_FIRST - 1:-1]
    sequences = {tuple(k["name"] for k in r["kernels"]) for r in warm} if mode == "node" else set()
    out["checks"]["replays"] = None if len(replays) == steps else f"{len(replays)} replays, not {steps}"
    if mode == "node" and len(sequences) != 1:
        out["checks"]["replays"] = f"the warm replays hold {len(sequences)} kernel sequences, not one"
    if not warm:
        out["checks"]["replays"] = f"{len(replays)} replays leave no warm step" + (
            "" if replays else f"; no graph kernel or graph record in the export's tables {', '.join(data['tables'])}")
        return out
    model = model_of(run["tokens"], data["card"], warm[0]["kernels"])
    out["a_source"] = model.source
    busy = ta.Union([(k["start"], k["end"]) for k in data["kernels"]] + [(s, e) for s, e, _ in data["graphs"]])
    eager = [k for k in data["kernels"] if not k["graph"]]
    seen = data["kernels"] if mode == "node" else eager
    starts = [k["start"] for k in seen]
    longest = max((k["end"] - k["start"] for k in seen), default=0)
    sm = next((v for n, v in data["metrics"].items() if SM_SHARE.search(n)), None)
    engine = next((v for n, v in data["metrics"].items() if ENGINE_SHARE.search(n)), None)
    if sm is not None and data["metric_devices"] > 1:
        out["checks"]["gpu_metrics"] = f"the GPU metrics hold {data['metric_devices']} devices"
        sm = None
    windows = [(r["start"], nxt["start"]) for r, nxt in zip(replays, replays[1:])][WARM_FIRST - 1:]
    each = [shares(w, busy, seen, starts, longest, model, sm) for w in windows]
    once = shares((a, replays[0]["start"]), busy, seen, starts, longest, model, sm)
    if mode == "graph":   # the kernels of a whole graph are not in the trace
        for row in (*each, once):
            row["e2"] = row["narrow"] = row["tail"] = None
    step = {key: statistics.median(row[key] for row in each) if each[0][key] is not None else None
            for key in ("ns", "gap", "narrow", "tail", "e2")}
    step["e1"] = statistics.median(row["e1"] for row in each) if all(r["e1"] is not None for r in each) else None
    engine_seen = all(samples_in(engine, *w) for w in windows) if engine else False
    if sm is None or step["e1"] is None or not engine_seen:
        out["checks"].setdefault("gpu_metrics", "no SM share or engine share samples in every warm step; the "
                                 f"export's GPU metrics: {', '.join(data['metric_names']) or 'none'}")
    out["diffusion"] = {
        "phase_ns": [a, b], "replays": len(replays), "kernels_per_replay": sorted({len(r["kernels"]) for r in warm})
        if mode == "node" else None, "step": step, "once": {k: v for k, v in once.items() if k != "e1_samples"},
        "warm_steps": each,
        "R_e1": rebuild(once, step, "e1"), "R_e2": rebuild(once, step, "e2"),
        "rebuilt_phase_s": (once["ns"] + STEPS_OF_RECORD * step["ns"]) / 1e9}
    status = rec.get("runner_status") or {}

    def inflation(phase):   # the traced phase over that of the untraced timed forward, less one
        timed = (status.get("phase_seconds") or {}).get(phase)
        traced = ((status.get("nsys_capture") or {}).get("phase_seconds") or {}).get(phase)
        return traced / timed - 1 if config.get("warmup") == 1 and timed and traced else None
    out["inflation"] = inflation("diffusion")
    trunk = phase_window(data, "trunk")
    if trunk is not None:   # the trunk runs eagerly, so either trace of the graphs sees its kernels
        out["trunk"] = measure_trunk(data, trunk, config.get("trunk_passes") or 1, ta)
        out["trunk"]["inflation"] = inflation("trunk")
        if not out["trunk"].pop("check_blocks"):
            out["checks"]["blocks"] = (f"{out['trunk']['blocks']} block ranges, not {BLOCKS_PER_PASS} per pass each "
                                       "with kernels and one range of each track")
    return out


def measure_ncu(run, launches):
    """The pass checks of one ncu run, the time-weighted free warp slots and active-SM fraction of its kernels."""
    log = run["dir"] / "run.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    passes = [int(p) for p in re.findall(r"- (\d+) pass(?:es)?\b", text)]
    bad = [line for line in text.splitlines() if "not supported" in line or "ERR_" in line]
    checks = {"passes": None if passes and set(passes) == {1} else f"passes per kernel {sorted(set(passes))}",
              "errors": None if not bad else bad[0][:200]}
    timed = [k for k in launches if k["ns"]]   # fsum rounds the same in every order and Python, unlike sum
    total = math.fsum(k["ns"] for k in timed)
    free = [(k["ns"], 1 - k["occupancy"] / 100) for k in timed if k["occupancy"] is not None]
    return {"kernels": len(launches), "checks": checks,
            "free_warp_slots": math.fsum(d * f for d, f in free) / math.fsum(d for d, _ in free) if free else None,
            "active_fraction": math.fsum(k["ns"] * k["a"] for k in timed if k["a"] is not None) / total
            if total else None}


def decide(tokens, e1, e1_traced, e2, inflation, rebuilt_s):
    """The verdict of decision rules 2 and 3 at one length, with stop rule 6 and P16."""
    record = OF_RECORD.get(tokens)
    if record is None:
        return {"verdict": "unresolved", "why": [f"no run of record at {tokens} tokens"]}
    bar = FLOOR / (record["diffusion_s"] / record["run_s"])
    values = [(v, traced) for v, traced in ((e1, e1_traced), (e2, True)) if v is not None]
    out = {"bar": bar, "R_plus": None, "R_minus": None, "verdict": "unresolved", "why": []}
    if not values:
        out["why"].append("no estimator")
        return out
    low, low_traced = min(values)
    out["R_plus"] = max(v for v, _ in values)
    out["R_minus"] = max(low - (inflation or 0.0), 0.0) if low_traced else low
    out["verdict"] = "refuted" if out["R_plus"] < bar else "holds" if out["R_minus"] >= bar else "unresolved"
    miss = rebuilt_s / record["diffusion_s"] - 1 if rebuilt_s else None
    out["phase_miss"] = miss
    if miss is None or abs(miss) > PHASE_TOLERANCE:
        out["verdict"] = "unresolved"
        out["why"].append(f"the phase rebuilt at {STEPS_OF_RECORD} steps misses the phase of record by {miss}")
    untraced_hold = e1 is not None and not e1_traced and e1 >= bar
    if out["verdict"] == "holds" and inflation is not None and inflation > INFLATION_LIMIT and not untraced_hold:
        out["verdict"] = "unresolved"
        out["why"].append(f"inflation {inflation:.4f} above {INFLATION_LIMIT}, and no untraced E1 holds")
    if inflation is None and low_traced:
        out["why"].append("no inflation measure: R- keeps the traced value")
    return out


def kernel_free_low(free, added):
    """A traced kernel-free share less all of the time ``added`` that the trace adds to its phase, or None."""
    return None if free is None or added is None else min(free, max(free * (1 + added) - added, 0.0))


def decide_trunk(tokens, trunk):
    record = OF_RECORD.get(tokens)
    if record is None or trunk is None or trunk["s_L"] is None:
        return None
    t = record["trunk_s"] / record["run_s"]
    bar = FLOOR / t
    hold = trunk["f"] is not None and trunk["s_L"] * t * trunk["f"] >= FLOOR
    # Rule 7 on a bound: the traced kernel-free share from above, and from below the share when all of the time that
    # the trace adds to the trunk is kernel-free. A traced share alone never points to a graph.
    free, added = trunk["kernel_free"], trunk.get("inflation")
    low = kernel_free_low(free, added)
    graph = "unresolved" if free is None else "no" if free <= GRAPH_SHARE else (
        "yes" if low is not None and low > GRAPH_SHARE else "unresolved")
    hide = trunk["s_L"] * t * trunk["f"] if trunk["f"] is not None else None   # the most of the run an overlap hides
    return {"bar": bar, "t": t, "hide": hide,
            "verdict": "refuted" if trunk["s_L"] < bar else "holds" if hold else "unresolved",
            "kernel_free_bound": [low, free], "points_to_graph": graph}


def record_rows(tokens):
    """The rows of the runs of record that set the bars at one length: their times and the phases' shares of the run."""
    record = OF_RECORD.get(tokens)
    if record is None:
        return []
    found = [("run", record["run_s"], "s"), ("diffusion", record["diffusion_s"], "s"),
             ("trunk", record["trunk_s"], "s"), ("diffusion_share", record["diffusion_s"] / record["run_s"], "share"),
             ("trunk_share", record["trunk_s"] / record["run_s"], "share")]
    name = f"record_{tokens}"
    return [{"name": name, "tokens": tokens, "quantity": quantity, "value": value, "unit": unit, "sources": name,
             "job": record["job"], "commit": record["commit"], **RECORD_CARD, "tool_version": None, "checks": "pass"}
            for quantity, value, unit in found]


# ---- the read -----------------------------------------------------------------------------------------------------

def find_runs(root):
    runs = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name != READ):
        records = sorted(folder.glob("r*/*/record.json"))
        for i, path in enumerate(records):
            rec = json.loads(path.read_text())
            inputs = rec.get("input", {})
            runs.append({"name": folder.name if len(records) == 1 else f"{folder.name}_{i + 1}", "dir": path.parent,
                         "record": rec, "profiled": rec.get("run", {}).get("profiled"),
                         "tokens": inputs.get("run_bucket") or inputs.get("padded_tokens") or inputs.get("tokens")})
    return runs


def tool_problem(run, tools):
    found = run["record"].get("provenance", {})
    want = TOOL_VERSIONS.get(run["profiled"])
    if want is None:
        return f"profiled {run['profiled']!r}, not nsys or ncu"
    if not tools.get(run["profiled"]) or found.get("tool_path") != tools[run["profiled"]]:
        return (f"tool {found.get('tool_path')} is not the {run['profiled']} of cuda_tool.sh "
                f"({tools.get(run['profiled'])})")
    if want not in str(found.get("tool_version")):
        return f"tool version {found.get('tool_version')!r} is not {want}"
    return None


def export(run, tools, out):
    """The export of one run in ``out``, made now when it does not exist. Returns its path and a problem or None."""
    nsys = run["profiled"] == "nsys"
    target = out / f"{run['name']}{'.sqlite' if nsys else '.raw.csv'}"
    if target.is_file():
        return target, None
    report = run["dir"] / (run["record"]["run"].get("report") or "")
    if not report.is_file():
        return None, f"no report {report}"
    # nsys keeps an output name that ends in .sqlite, and may add .sqlite to another
    part = out / f"{run['name']}{'.part.sqlite' if nsys else '.raw.csv.part'}"
    log = out / f"{run['name']}.export.log"
    with open(log, "w") as errors:
        if nsys:
            cmd = [tools["nsys"], "export", "--type=sqlite", "--force-overwrite=true", f"--output={part}", str(report)]
            done = subprocess.run(cmd, stdout=errors, stderr=subprocess.STDOUT)
            part = next((p for p in (part, part.with_name(part.name + ".sqlite")) if p.is_file()), part)
        else:
            cmd = [tools["ncu"], "--import", str(report), "--page", "raw", "--csv", "--print-units", "base"]
            with open(part, "w") as page:
                done = subprocess.run(cmd, stdout=page, stderr=errors)
    if done.returncode != 0 or not part.is_file() or part.stat().st_size == 0:
        part.unlink(missing_ok=True)
        return None, f"{Path(cmd[0]).name} exit {done.returncode} (log {log})"
    part.rename(target)
    return target, None


def provenance(run):
    found = run["record"].get("provenance", {})
    return {k: found.get(k) for k in ("job", "commit", "node", "pci_bus", "tool_version")}


def joined_provenance(runs):
    """The provenance of the rows that several runs give: each field lists the distinct values of ``runs`` in their
    order, joined by ``;``."""
    found = [provenance(r) for r in runs]
    return {k: ";".join(dict.fromkeys(str(p[k]) for p in found if p[k] is not None)) or None for k in found[0]}


def read(args):
    """Export, measure and write the read of the module docstring. Returns the exit code."""
    root, repo = Path(args.root), Path(args.repo)
    out = root / READ
    out.mkdir(parents=True, exist_ok=True)
    ta = load_module(repo, "benchmarks/fuse/trace_analyze.py")
    tools = {name: cuda_tool(repo, name) for name in TOOL_VERSIONS}
    runs = find_runs(root)
    failed = 0
    logs = "".join((r["dir"] / "run.log").read_text(errors="replace") for r in runs if (r["dir"] / "run.log").is_file())
    counters_void = next((e for e in COUNTER_ERRORS if e in logs), None)
    for run in runs:
        run["problem"] = tool_problem(run, tools)
        if run["problem"] is None and (not args.only or run["name"] in args.only):
            run["export"], problem = export(run, tools, out)
            failed += problem is not None
            run["problem"] = problem
        else:
            run["export"] = None
        if run["export"] is None and run["problem"] is None:
            found = out / f"{run['name']}{'.sqlite' if run['profiled'] == 'nsys' else '.raw.csv'}"
            run["export"] = found if found.is_file() else None
        print(f"{run['name']}: {run['problem'] or run['export'] or 'not exported'}")
    results, ncu = {}, {}
    for run in runs:
        if run["problem"] is None and run["export"] is not None and run["profiled"] == "ncu":
            launches = read_raw(run["export"])
            results[run["name"]] = measure_ncu(run, launches)
            if counters_void:
                results[run["name"]]["checks"]["counters"] = counters_void
            if not any(results[run["name"]]["checks"].values()):   # stop rule 5: no number from a failed check
                ncu[run["tokens"]] = (run, launches)

    def model_of(tokens, card, replay):
        """ncu's a at this length where its kernels match the replay, and the waves model with the δ that ncu's
        kernels at this length, else at 1,024 tokens, fit on this card."""
        fit = ncu.get(tokens) or ncu.get(1024)
        model = Model(card, fit_delta(fit[1], card) if fit else 0.0,
                      source=f"waves model, delta of {fit[0]['name']}" if fit else "waves model, no ncu run: delta 0")
        if fit:
            results[fit[0]["name"]].setdefault("delta_ns", model.delta)
        if tokens in ncu and replay:
            mapped, share = match_replay(replay, ncu[tokens][1])
            results[ncu[tokens][0]["name"]]["replay_match_share"] = share
            if share >= MATCH_SHARE:
                model.by_position, model.source = mapped, f"ncu {ncu[tokens][0]['name']}, {model.source} elsewhere"
        return model

    inflation = {}   # by tokens: a trace inflates only the phase of its own length
    for run in runs:
        if run["problem"] is None and run["export"] is not None and run["profiled"] == "nsys":
            data = read_nsys(run["export"], ta)
            results[run["name"]] = measure_nsys(run, data, ta, model_of)
            if counters_void:
                results[run["name"]]["checks"]["gpu_metrics"] = f"void: {counters_void}"
            if results[run["name"]].get("inflation") is not None:
                inflation[run["tokens"]] = (results[run["name"]]["inflation"], run["name"])
    rows = []
    for run in runs:
        result = results.get(run["name"], {"problem": run["problem"]})
        result.update(run=run["name"], tokens=run["tokens"], profiled=run["profiled"], provenance=provenance(run))
        (out / f"sm_idle_{run['name']}.json").write_text(json.dumps(result, indent=1, default=str))
        rows += rows_of(run, result)
    for tokens in sorted({r["tokens"] for r in runs if r["profiled"] == "nsys" and r["name"] in results}):
        mine = [r for r in runs if r["tokens"] == tokens and r["name"] in results and r["profiled"] == "nsys"]
        rows += decide_length(tokens, mine, results, inflation.get(tokens), out)
    with open(out / "sm_idle_rows.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return 1 if failed else 0


def decide_length(tokens, runs, results, found, out):
    """The verdicts at one length and their rows: E1 from a run of whole graphs when one holds it, else from a run of
    graph nodes, and E2 from a run of graph nodes."""
    def clean(run, key):
        result = results[run["name"]]
        return result.get("diffusion") and not result["checks"].get("replays") and not (
            key == "e1" and result["checks"].get("gpu_metrics"))
    graph = [r for r in runs if results[r["name"]].get("graph_trace") == "graph" and clean(r, "e1")]
    node = [r for r in runs if results[r["name"]].get("graph_trace") == "node"]
    e1_run = (graph or [r for r in node if clean(r, "e1")] or [None])[0]
    e2_run = next((r for r in node if clean(r, "e2")), None)
    e1 = results[e1_run["name"]]["diffusion"]["R_e1"] if e1_run else None
    e2 = results[e2_run["name"]]["diffusion"]["R_e2"] if e2_run else None
    timing = (e1_run if e1_run in graph else e2_run) or e1_run
    rebuilt = results[timing["name"]]["diffusion"]["rebuilt_phase_s"] if timing else None
    inflation, inflation_run = found or (None, None)
    verdict = decide(tokens, e1, e1_run is not None and e1_run not in graph, e2, inflation, rebuilt)
    trunk_run = next((r for r in node if results[r["name"]].get("trunk")
                      and not results[r["name"]]["checks"].get("blocks")), None)   # stop rule 5
    trunk = results[trunk_run["name"]]["trunk"] if trunk_run else None
    summary = {"tokens": tokens, "E1": e1, "E1_run": e1_run and e1_run["name"], "E2": e2,
               "E2_run": e2_run and e2_run["name"], "inflation": inflation, "inflation_run": inflation_run,
               "rebuilt_phase_s": rebuilt,
               **verdict, "trunk": trunk, "trunk_verdict": decide_trunk(tokens, trunk)}
    (out / f"sm_idle_n{tokens}.json").write_text(json.dumps(summary, indent=1, default=str))
    sources = [r for r in (e1_run, e2_run) if r]
    rows = [{**row(timing, {}, key, verdict.get(key), "rule" if key == "verdict" else "share", name=f"n{tokens}",
                   sources=",".join(r["name"] for r in sources), checks="; ".join(verdict["why"])),
             **joined_provenance(sources)}
            for key in ("R_plus", "R_minus", "bar", "verdict") if timing is not None and verdict.get(key) is not None]
    trunk_verdict = summary["trunk_verdict"]
    if trunk_run is not None and trunk_verdict is not None:
        rows += [row(trunk_run, results[trunk_run["name"]], f"trunk_{key}", trunk_verdict[key],
                     "rule" if key == "verdict" else "share", name=f"n{tokens}")
                 for key in ("verdict", "bar", "hide") if trunk_verdict[key] is not None]
    # The bars take s and t from the runs of record, and trunk_hide takes t, so their rows name those runs too.
    return [with_record(r, tokens) if r["quantity"] in ("bar", "trunk_bar", "trunk_hide") else r for r in rows] + \
        record_rows(tokens)


def with_record(found, tokens):
    """The row ``found`` with ``record_<tokens>`` added to its sources, and the jobs and commits of the runs of record
    added to its own, each value once."""
    record = OF_RECORD[tokens]
    joined = {k: ";".join(dict.fromkeys(p for v in (found[k], record[k]) if v for p in str(v).split(";")))
              for k in ("job", "commit")}
    return {**found, "sources": f"{found['sources']},record_{tokens}", **joined}


def row(run, result, quantity, value, unit, *, name=None, sources=None, checks=None, bound=None):
    """One row of ``sm_idle_rows.csv``, with the provenance of ``run``, the checks of its ``result`` and ``bound``, a
    value that only bounds its quantity."""
    if checks is None:
        checks = "; ".join(f"{k}: {v}" for k, v in result.get("checks", {}).items() if v)
        checks = checks or (f"refused: {result['problem']}" if result.get("problem") else "")
    checks = "; ".join(c for c in (checks, bound) if c)
    return {"name": name or run["name"], "tokens": run["tokens"], "quantity": quantity, "value": value, "unit": unit,
            "sources": sources or run["name"], **provenance(run), "checks": checks or "pass"}


def bounds_of(result):
    """The rows of one run whose values only bound their quantity: the idle shares of a trace of graph nodes that stop
    rule 6 makes upper bounds, the step gap of a trace of whole graphs, and a traced kernel-free trunk share."""
    out, inflation = {}, result.get("inflation")
    if result.get("graph_trace") == "node" and inflation is not None and inflation > INFLATION_LIMIT:
        text = f"upper bound: trace inflation {inflation:.4f} above {INFLATION_LIMIT} (stop rule 6)"
        out.update({f"{part}_{key}": text for part in ("step", "once") for key in ("gap", "e2", "e1")})
        out.update(R_e1=text, R_e2=text)
    if result.get("graph_trace") == "graph":
        out["step_gap"] = "lower bound: a trace of whole graphs sees no gap inside a graph"
    trunk = result.get("trunk") or {}
    free, added = trunk.get("kernel_free"), trunk.get("inflation")
    low = kernel_free_low(free, added)
    if free is not None:   # every trace sees the eager trunk and adds its own time, as decide_trunk reads it
        out["trunk_kernel_free"] = ("upper bound: no untraced trunk in this run measures the time that the trace adds"
                                    if low is None else f"upper bound: the trace adds {added:.4f} to the trunk, and "
                                    f"the share less that time is {low:.4f}")
    return out


def rows_of(run, result):
    """The rows of one run: each share, time and count of it that a figure of the results note may draw."""
    diffusion, trunk = result.get("diffusion") or {}, result.get("trunk") or {}
    found = [(f"{part}_{key}", (diffusion.get(part) or {}).get(key), "share")
             for part in ("step", "once") for key in ("gap", "narrow", "tail", "e2", "e1")]
    found += [("R_e1", diffusion.get("R_e1"), "share"), ("R_e2", diffusion.get("R_e2"), "share"),
              ("T_step", diffusion and diffusion["step"]["ns"] / 1e9, "s"),
              ("T_once", diffusion and diffusion["once"]["ns"] / 1e9, "s"),
              ("rebuilt_phase", diffusion.get("rebuilt_phase_s"), "s"),
              ("kernels_per_replay", ",".join(map(str, diffusion.get("kernels_per_replay") or [])) or None, "kernels"),
              ("inflation", result.get("inflation"), "share")]
    found += [(f"trunk_{key}", trunk.get(key), "share")
              for key in ("s_L", "logits", "pair", "f", "kernel_free", "inflation")]
    found += [("trunk_blocks", trunk.get("blocks"), "ranges"),
              ("free_warp_slots", result.get("free_warp_slots"), "share"),
              ("active_fraction", result.get("active_fraction"), "share"), ("delta", result.get("delta_ns"), "ns"),
              ("replay_match_share", result.get("replay_match_share"), "share")]
    bounds = bounds_of(result)
    return [row(run, result, quantity, value, unit, bound=bounds.get(quantity))
            for quantity, value, unit in found if value not in (None, {})]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("read", help="export each report, then measure every run with an export")
    one.add_argument("--repo", required=True, help="the job checkout, which holds cuda_tool.sh and trace_analyze.py")
    one.add_argument("--root", required=True, help="the run root of the gate's jobs")
    one.add_argument("--only", action="append", metavar="NAME", help="export only this folder of the root")
    args = parser.parse_args(argv)
    if not Path(args.root).is_dir() or not (Path(args.repo) / "benchmarks/fuse/trace_analyze.py").is_file():
        parser.error("--root must be a folder and --repo a checkout")
    return read(args)


if __name__ == "__main__":
    sys.exit(main())
