#!/usr/bin/env python3
"""Join an official AF3 XLA memory plan to GPU operation times from Nsight.

The trace and plan must be from the same compile, with command buffers disabled
so every operation has its instruction range. Resolve fusion copies through
their HLO caller; reject missing ownership or disagreeing loop counts/order.
Commands and output files are in README.md.
"""
import argparse
import csv
import gzip
import json
import os
import re
import sqlite3
from collections import Counter

GIB = 2**30
PHASES = ("input", "trunk", "diffusion", "confidence")
NAMED = ("input preparation", "template module", "MSA module", "pairformer",
         "diffusion module", "confidence")


def forward_range(c, strings):
    """The host NVTX range of the jit_apply_fn execution, and the module it ran."""
    rows = c.execute("select start, end, globalTid, coalesce(text, ''), textId from NVTX_EVENTS")
    mods = []
    for s, e, t, x, tid in rows:
        text = x or strings.get(tid, "")
        if "XlaModule" in text and "hlo_module=jit_apply_fn" in text:
            pid = re.search(r"program_id=(\d+)", text)
            mods.append((s, e, t, pid.group(1) if pid else None))
    if len(mods) != 1:
        raise SystemExit(f"expected one jit_apply_fn execution in the trace, found {len(mods)}")
    return mods[0]


def gpu_operations(c, lo, hi):
    """Kernels, copies and memsets whose launch call happened inside the forward range."""
    ops = []
    for table, kind, name in (("CUPTI_ACTIVITY_KIND_KERNEL", "kernel", "g.shortName"),
                              ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy", "NULL"),
                              ("CUPTI_ACTIVITY_KIND_MEMSET", "memset", "NULL")):
        q = (f"select r.start, r.globalTid, g.start, g.end, {name} from {table} g "
             "join CUPTI_ACTIVITY_KIND_RUNTIME r on g.correlationId = r.correlationId "
             "where r.start >= ? and r.start <= ?")
        ops += [(launch, tid, s, e, kind, n) for launch, tid, s, e, n in c.execute(q, (lo, hi))]
    return ops


def enclosing_instruction(ops, thunks):
    """The innermost thunk range around each launch. Ranges nest on the launching thread."""
    by_thread = {}
    for s, e, tid, text in thunks:
        by_thread.setdefault(tid, []).append((s, e, text))
    out = [None] * len(ops)
    for tid, ranges in by_thread.items():
        ranges.sort()
        idx = sorted((op[0], i) for i, op in enumerate(ops) if op[1] == tid)
        events = [(s, 0, k) for k, (s, e, _) in enumerate(ranges)] + [(t, 1, i) for t, i in idx]
        events.sort()
        stack = []
        for t, kind, k in events:
            while stack and ranges[stack[-1]][1] < t:
                stack.pop()
            if kind == 0:
                stack.append(k)
            elif stack:
                out[k] = ranges[stack[-1]][2]
    return out


def fusion_callers(hlo_path):
    """For each instruction inside a called computation, the instruction that calls it."""
    where, caller, comp = {}, {}, None
    for line in open(hlo_path):
        head = re.match(r"^(?:ENTRY )?%?([\w.\-]+) \(", line)
        if head:
            comp = head.group(1)
            continue
        m = re.match(r"^\s+(?:ROOT )?%?([\w.\-]+) = ", line)
        if not m:
            continue
        where[m.group(1)] = comp
        for called in re.findall(r"calls=%?([\w.\-]+)", line):
            caller[called] = m.group(1)
    return where, caller


def module_spans(times, bands):
    """Shaded spans, one per contiguous run of a named module, as a forward hook would give.

    Work with no named module that sits between two runs of the same module belongs to that
    module's span, the way everything between a PyTorch module's entry and exit belongs to it.
    Work between two different modules stays unshaded.
    """
    runs = []                               # (band, start, end)
    for (s, e), b in zip(times, bands):
        if runs and runs[-1][0] == b:
            runs[-1][2] = e
        else:
            runs.append([b, s, e])
    spans = []
    for b, s, e in runs:
        if b not in NAMED:
            continue
        if spans and spans[-1][0] == b:
            spans[-1][2] = e        # only unnamed work lies between, so it joins the span
        else:
            spans.append([b, s, e])
    return [tuple(x) for x in spans]


def busy_time(spans):
    """Length of the union of the given (start, end) intervals.

    Operations can overlap on the GPU, so a plain sum of their durations counts the overlap
    twice and can exceed the wall span.
    """
    total, hi = 0, None
    for s, e in sorted(spans):
        if hi is None or s > hi:
            total += e - s
            hi = e
        elif e > hi:
            total += e - hi
            hi = e
    return total


def executions(rows, positions):
    """Start times of each execution of the given positions.

    One instruction can launch several operations in a row. A new execution starts when the
    operation before belongs to a different position.
    """
    out, prev = [], None
    for r in rows:
        if r[2] in positions and r[2] != prev:
            out.append(r[0])
        prev = r[2]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sqlite", required=True, help="nsys export --type=sqlite of the run")
    p.add_argument("--hlo", required=True, help="the dump's gpu_after_optimizations.txt")
    p.add_argument("--live-range-csv", required=True)
    p.add_argument("--live-range-json", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default="official_af3")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    plan = list(csv.DictReader(open(a.live_range_csv)))
    with open(a.live_range_json) as f:
        summary = json.load(f)
    pos_of = {r["instruction"]: int(r["position"]) for r in plan if r["instruction"]}
    live = [int(r["live_bytes"]) for r in plan]
    params = [int(r["parameter_bytes"]) for r in plan]
    loops = summary["loops"]
    t_lo, d_lo, d_hi = loops["trunk_body"][0], loops["diffusion_body"][0], loops["diffusion_body"][1]

    def phase_of(pos):
        return 0 if pos < t_lo else 1 if pos < d_lo else 2 if pos <= d_hi else 3

    c = sqlite3.connect(a.sqlite)
    strings = dict(c.execute("select id, value from StringIds"))
    lo, hi, fwd_tid, program_id = forward_range(c, strings)
    # The trace and the plan must come from the same compile. XLA names the dump after the
    # module it compiled, and the trace names the module it ran.
    dumped = re.search(r"module_(\d+)\.", os.path.basename(a.hlo))
    if program_id and dumped and program_id != dumped.group(1):
        raise SystemExit(f"the trace ran module {program_id} and the dump is module "
                         f"{dumped.group(1)}: they are different compiles")
    thunks = [(s, e, tid, x or strings.get(t, ""))
              for s, e, tid, x, t in c.execute(
                  "select start, end, globalTid, text, textId from NVTX_EVENTS "
                  "where start >= ? and end <= ?", (lo, hi))]
    thunks = [t for t in thunks if "Thunk:" in t[3]]
    ops = gpu_operations(c, lo, hi)
    owner = enclosing_instruction(ops, thunks)
    where, caller = fusion_callers(a.hlo)

    def planned(inst):
        """The instruction itself, or the fusion that calls the computation holding it."""
        seen = set()
        while inst not in pos_of and inst in where and inst not in seen:
            seen.add(inst)
            inst = caller.get(where[inst], inst)
        return inst if inst in pos_of else None

    rows, unowned, unplanned, graphs = [], Counter(), Counter(), 0
    for op, text in zip(ops, owner):
        m = re.search(r"hlo_op=([^#,]+)", text or "")
        inst = m.group(1) if m else None
        if inst is None:
            unowned[op[4]] += 1
            continue
        if inst.startswith("command_buffer"):
            graphs += 1
            continue
        owner_inst = planned(inst)
        if owner_inst is None:
            unplanned[inst] += 1
            continue
        # the plan's label, which follows the loop structure, not the range's scope name
        pos = pos_of[owner_inst]
        rows.append((op[2], op[3], pos, owner_inst, op[4], plan[pos]["band"]))
    if graphs:
        raise SystemExit(f"{graphs} operations ran inside command buffers; rerun with "
                         "--xla_gpu_enable_command_buffer= so every kernel has its own range")
    if unowned or unplanned:
        raise SystemExit(f"operations without an instruction: {dict(unowned)}; "
                         f"instructions missing from the plan: {dict(unplanned.most_common(10))}")
    rows.sort()
    t0 = rows[0][0]

    # Phases follow the schedule, so the phase index must never go back in time.
    ph = [phase_of(r[2]) for r in rows]
    backwards = sum(1 for x, y in zip(ph, ph[1:]) if y < x)
    starts = {}
    for r, k in zip(rows, ph):
        starts.setdefault(k, r[0])
    end = max(r[1] for r in rows)
    cuts = {}
    for k, name in enumerate(PHASES):
        s = starts.get(k)
        nxt = next((starts[j] for j in range(k + 1, len(PHASES)) if j in starts), end)
        cuts[name] = ((s - t0) / 1e9, (nxt - t0) / 1e9)
    spans_by_phase = {}
    for r, k in zip(rows, ph):
        spans_by_phase.setdefault(PHASES[k], []).append((r[0], r[1]))
    busy = {k: busy_time(v) for k, v in spans_by_phase.items()}

    # Every loop trip must show up: the first position of each loop body runs once per trip.
    trips, trip_starts = {}, {}
    for name, (b_lo, b_hi) in (("trunk", loops["trunk_body"]),
                               ("diffusion", loops["diffusion_body"])):
        first = min(r[2] for r in rows if b_lo <= r[2] <= b_hi)
        trip_starts[name] = executions(rows, {first})
        trips[name] = len(trip_starts[name])
    # A transition starts at its atom encoder, and the plan marks where each one of a loop body
    # starts. That position can hold bookkeeping with no GPU work, so take the first executed
    # position at or after it.
    # The encoder holds a nested loop, so that position can run several times per transition:
    # after marking transition k, wait for transition k+1's position before marking again.
    ran = sorted({r[2] for r in rows})
    order = [next(q for q in ran if q >= p) for p in loops.get("transition_starts") or []]
    marks, k, prev = [], 0, None
    for r in rows:
        if order and r[2] == order[k] and r[2] != prev:
            marks.append((r[0] - t0) / 1e9)
            k = (k + 1) % len(order)
        prev = r[2]

    if backwards:
        raise SystemExit(f"the phase index steps backwards {backwards} times, so the schedule "
                         "and the trace disagree on the order")
    for name, seen in trips.items():
        planned = summary["config"].get(f"{name}_trips")
        if planned and seen != planned:
            raise SystemExit(f"{name}: the trace ran the loop {seen} times, the plan declares "
                             f"{planned}")

    peak_row = max(rows, key=lambda r: live[r[2]])
    spans = module_spans([((r[0] - t0) / 1e9, (r[1] - t0) / 1e9) for r in rows],
                         [r[5] for r in rows])
    phase_max = {}
    for r, k in zip(rows, ph):
        phase_max[PHASES[k]] = max(phase_max.get(PHASES[k], 0), live[r[2]])

    csv_path = os.path.join(a.out_dir, f"timed_{a.tag}.csv.gz")
    with gzip.open(csv_path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "end_s", "position", "live_gib", "parameter_gib", "kind", "band"])
        for s, e, pos, inst, kind, band in rows:
            w.writerow([f"{(s - t0) / 1e9:.6f}", f"{(e - t0) / 1e9:.6f}", pos,
                        f"{live[pos] / GIB:.6f}", f"{params[pos] / GIB:.6f}", kind, band])
    out = dict(
        source=dict(sqlite=os.path.abspath(a.sqlite), live_range_csv=a.live_range_csv),
        operations=dict(Counter(r[4] for r in rows)),
        forward_host_range_s=(hi - lo) / 1e9,
        gpu_span_s=(end - t0) / 1e9,
        gpu_busy_s=busy_time([(r[0], r[1]) for r in rows]) / 1e9,
        phase_cuts_s=cuts,
        phase_span_s={k: round(v[1] - v[0], 6) for k, v in cuts.items()},
        phase_busy_s={k: round(busy.get(k, 0) / 1e9, 6) for k in PHASES},
        phase_max_gib={k: round(v / GIB, 4) for k, v in phase_max.items()},
        peak=dict(gib=round(live[peak_row[2]] / GIB, 4), position=peak_row[2],
                  instruction=peak_row[3], time_s=round((peak_row[0] - t0) / 1e9, 6)),
        checks=dict(phase_steps_backwards=backwards, trips_seen=trips,
                    trips_planned=dict(trunk=summary["config"].get("trunk_trips"),
                                       diffusion=summary["config"].get("diffusion_trips")),
                    plan_peak_gib=summary["peak"]["gib"],
                    positions_executed=len({r[2] for r in rows}), positions=len(plan)),
        transition_starts_s=marks,
        # a diffusion loop trip opens with the pair conditioning, before its first step's encoder
        diffusion_trip_starts_s=[(t - t0) / 1e9 for t in trip_starts["diffusion"]],
        spans=[(b, round(s, 6), round(e, 6)) for b, s, e in spans],
        time_origin="GPU start of the first operation of the forward",
    )
    json_path = os.path.join(a.out_dir, f"timed_{a.tag}.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"operations      : {out['operations']}")
    print(f"GPU span        : {out['gpu_span_s']:.4f} s, busy {out['gpu_busy_s']:.4f} s "
          f"(union of operation intervals)")
    print(f"phase span (s)  : {out['phase_span_s']}")
    print(f"phase busy (s)  : {out['phase_busy_s']}")
    print(f"phase max (GiB) : {out['phase_max_gib']}")
    print(f"peak            : {out['peak']}")
    print(f"checks          : {out['checks']}")
    print(f"transitions     : {len(marks)}")
    print(f"wrote {csv_path}\nwrote {json_path}")


if __name__ == "__main__":
    main()
