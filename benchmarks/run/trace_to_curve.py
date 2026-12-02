"""Convert allocator traces to event curves, phase bounds and optional peak-frame groups.

Requested bytes count blocks until free_completed; allocated bytes drop at free_requested.
Allocated replay uses 512-byte rounding, exact only with expandable segments and default rounding.
Clock, completeness and requested-byte checks affect the exit code; allocated comparisons do not.
Confidence marks add nested stage peaks, intervals and retry counts without resetting counters.
Traced time describes the run's shape, not its unprofiled speed.

See README.md for trace inputs and output filenames.
"""

import argparse
import bisect
import gzip
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

GIB = 2**30
TOLERANCE_US = 1000
PHASE_ORDER = ("trunk", "diffusion", "confidence")
LAYERS = ("kernels/", "ops/", "runtime/", "stacks/", "models/")   # the folders of the package under src/
RELEASES = ("segment_unmap", "segment_free")   # the allocator gives memory back to the driver
COUNTED = ("alloc", "free_requested", "free_completed", "oom")   # the events of the replay's curve points
BLOCK = 512   # the caching allocator rounds each request up to a multiple of this many bytes
VERDICT = {True: "pass", False: "FAIL", None: "not checked"}
TIME_ORIGIN = ("the trunk start of the timed forward, time.time_ns() after a synchronize; event times are "
               "the allocator trace time_us on the same Unix clock")


def block_size(size):
    """The bytes that the allocated counter adds for a request of ``size``: the request rounded up to :data:`BLOCK`."""
    return max(BLOCK, -(-size // BLOCK) * BLOCK)


def replay(trace, base_bytes, base_allocated, origin_us):
    """The live bytes after every :data:`COUNTED` event of ``trace``, requested from ``base_bytes`` and allocated from
    ``base_allocated`` (the module docstring).

    Returns the curve points ``(allocations so far, seconds from origin_us, requested bytes, allocated bytes)`` with
    the bases as the first point, the time of each allocation (``alloc_us[k]`` is the k-th, 1-based), and the counts
    of anything unusual. A time that steps backwards is held at the previous time and counted.
    """
    live, blocks, total, allocated, allocations = {}, {}, base_bytes, base_allocated, 0
    points, alloc_us = [(0, 0.0, base_bytes, base_allocated)], [None]
    counts = Counter()
    last_s = 0.0
    for event in trace:
        action = event.get("action")
        if action not in COUNTED:
            continue
        if "time_us" not in event:
            raise ValueError("the allocator trace has no time_us, so it cannot give a time axis")
        addr, size = event.get("addr"), event.get("size", 0)
        if action == "alloc":
            if addr in live:
                counts["live_address_reused"] += 1
            live[addr], blocks[addr] = size, block_size(size)
            total += size
            allocated += blocks[addr]
            allocations += 1
            alloc_us.append(event["time_us"])
        elif action == "free_requested":   # the allocated counter drops here, the requested one at free_completed
            allocated -= blocks.pop(addr) if addr in blocks else block_size(size)
        elif action == "free_completed":
            if addr in live:
                total -= live.pop(addr)
            else:  # a block allocated before recording started, so it is in the base
                total -= size
                counts["frees_before_recording"] += 1
        else:
            counts["oom_events"] += 1
        if total < 0:
            counts["negative_totals"] += 1
        if allocated < 0:
            counts["negative_allocated"] += 1
        seconds = (event["time_us"] - origin_us) / 1e6
        if seconds < last_s:
            counts["time_steps_backwards"] += 1
            seconds = last_s
        last_s = seconds
        points.append((allocations, seconds, total, allocated))
    return points, alloc_us, counts


def phase_levels(points, bounds_s, actions, column=2):
    """The maximum and the typical live GiB of each phase, over the curve points inside its seconds. ``column`` 2 reads
    the requested sense, 3 the allocated sense. ``actions`` gives the event of each point. Each sense leaves out the
    points of the free event that moves only the other sense, so its p10 and median weigh its own events."""
    other = "free_requested" if column == 2 else "free_completed"
    points = [p for p, action in zip(points, actions) if action != other]
    times = [p[1] for p in points]
    out = {}
    for phase, lo, hi in bounds_s:
        values = sorted(p[column] / GIB for p in points[bisect.bisect_left(times, lo):bisect.bisect_right(times, hi)])
        if values:
            out[phase] = dict(max_gib=round(values[-1], 4), p10_gib=round(values[len(values) // 10], 4),
                              median_gib=round(values[len(values) // 2], 4), span_max_gib=[round(values[-1], 4)])
    return out


def locate(seconds, bounds_s):
    """The phase that holds a time, or the phases it sits between."""
    for phase, lo, hi in bounds_s:
        if lo <= seconds <= hi:
            return phase
    before = [b for b in bounds_s if b[2] < seconds]
    after = [b for b in bounds_s if b[1] > seconds]
    if not before:
        return "before the first phase"
    if not after:
        return f"after the last phase ({before[-1][0]})"
    return f"between {before[-1][0]} and {after[0][0]}"


def base_level(base):
    """The live bytes at recording start, and their counter: requested bytes, else the allocated bytes of a pickle
    from before requested_bytes was saved, whose block sizes are rounded, so the level is approximate."""
    if base.get("requested_bytes") is not None:
        return base["requested_bytes"], "requested_bytes"
    return base.get("allocated_bytes", 0), "allocated_bytes"


def history_base_bytes(snapshot):
    return base_level(snapshot.get("streamfold_history_base") or {})[0]


def convert(snapshot, device=0):
    """The curve points and the phases dict of one snapshot (see the module docstring)."""
    base = snapshot.get("streamfold_history_base") or {}
    record = snapshot.get("streamfold_history_phases") or {}
    marks = record.get("marks") or []
    stage_marks = record.get("stage_marks") or []
    config = record.get("config") or {}
    traces = snapshot.get("device_traces") or []
    if device >= len(traces):
        raise ValueError(f"the snapshot has no trace for device {device}")
    trace = traces[device]
    base_bytes, base_kind = base_level(base)
    base_allocated = base.get("allocated_bytes", 0)
    timed = [e["time_us"] for e in trace if "time_us" in e]
    first_us = stage_marks[0]["time_us"] if stage_marks else (timed[0] if timed else 0)
    origin_us = record.get("origin_us") or (marks[0]["start_us"] if marks else first_us)
    points, alloc_us, counts = replay(trace, base_bytes, base_allocated, origin_us)
    actions = [None] + [e.get("action") for e in trace if e.get("action") in COUNTED]   # replay's one point per event
    allocations = len(alloc_us) - 1
    end_s = points[-1][1]

    base_allocations = base.get("allocations")
    bounds, bounds_s = [], []
    checked, worst_us = 0, 0
    for mark in marks:
        start_us, stop_us = mark["start_us"], mark.get("stop_us")
        lo_s = (start_us - origin_us) / 1e6
        hi_s = (stop_us - origin_us) / 1e6 if stop_us is not None else end_s  # a failed phase ends at its last event
        bounds_s.append([mark["phase"], round(lo_s, 6), round(hi_s, 6)])
        if base_allocations is None:
            continue
        lo = mark["start_allocations"] - base_allocations
        hi = mark["stop_allocations"] - base_allocations if stop_us is not None else allocations
        bounds.append([mark["phase"], lo, hi])
        for k, t_us in ((lo, start_us), (hi, stop_us)):
            if t_us is None:
                continue
            sides = clock_sides(k, t_us, alloc_us)
            if sides:
                checked += 1
                worst_us = max([worst_us] + sides)
    clock_ok = bool(checked) and worst_us <= TOLERANCE_US

    starts = {}
    for phase, lo_s, _ in bounds_s:
        starts.setdefault(phase, lo_s)
    end = max([end_s] + [hi for _, _, hi in bounds_s])
    order = [p for p in PHASE_ORDER if p in starts]
    cuts = {"input": [0.0, starts[order[0]]]} if order else {}
    for i, phase in enumerate(order):
        cuts[phase] = [starts[phase], starts[order[i + 1]] if i + 1 < len(order) else round(end, 6)]

    peak = max(range(len(points)), key=lambda i: points[i][2])
    peak_index, peak_s, peak_bytes, _ = points[peak]
    allocated_index, allocated_s, _, allocated_peak = points[max(range(len(points)), key=lambda i: points[i][3])]
    closed = [m for m in marks if m.get("stop_us") is not None]
    end_counts = record.get("end") or {}
    counter_peaks = [m["requested_peak_bytes"] for m in closed if "requested_peak_bytes" in m]
    if end_counts.get("requested_peak_bytes") is not None:
        counter_peaks.append(end_counts["requested_peak_bytes"])
    counter_peak = max(counter_peaks) if counter_peaks else None
    counted = (end_counts["allocations"] - base_allocations
               if end_counts.get("allocations") is not None and base_allocations is not None else None)
    check = dict(
        allocations_replayed=allocations, allocations_counted=counted,
        complete=counted == allocations if counted is not None else None,
        final_requested_bytes_replay=points[-1][2], final_requested_bytes_counter=end_counts.get("requested_bytes"),
        final_ok=(points[-1][2] == end_counts["requested_bytes"]
                  if end_counts.get("requested_bytes") is not None else None),
        peak_requested_bytes_replay=peak_bytes, peak_requested_bytes_counter=counter_peak,
        peak_ok=peak_bytes == counter_peak if counter_peak is not None else None,
        **{key: counts.get(key, 0) for key in ("frees_before_recording", "live_address_reused", "negative_totals",
                                               "time_steps_backwards", "oom_events")})
    check["ok"] = (all(check[k] is not False for k in ("complete", "final_ok", "peak_ok"))
                   and not check["live_address_reused"] and not check["negative_totals"])
    # The allocated sense against the counters: the last stage mark's allocated bytes, and the largest allocated
    # peak of the closed phase marks and the stage marks. Not in the exit code (the module docstring).
    last_mark = stage_marks[-1].get("allocated_bytes") if stage_marks else None
    allocated_peaks = [m["allocated_peak_bytes"] for m in closed + stage_marks if m.get("allocated_peak_bytes") is not None]
    allocated_counter = max(allocated_peaks) if allocated_peaks else None
    allocated_check = dict(
        final_allocated_bytes_replay=points[-1][3], final_allocated_bytes_last_mark=last_mark,
        final_ok=points[-1][3] == last_mark if last_mark is not None else None,
        peak_allocated_bytes_replay=allocated_peak, peak_allocated_bytes_counter=allocated_counter,
        peak_ok=allocated_peak == allocated_counter if allocated_counter is not None else None,
        negative_allocated=counts.get("negative_allocated", 0))
    compared = [allocated_check[k] for k in ("final_ok", "peak_ok") if allocated_check[k] is not None]
    allocated_check["ok"] = False if allocated_check["negative_allocated"] else all(compared) if compared else None

    steps, recycles = config.get("steps"), config.get("recycles")

    def peak_gib(key):
        values = [m[key] for m in closed if key in m]
        return max(values) / GIB if values else None

    phases = dict(
        backend="streamfold", mode=run_mode(config),
        seq_len=config.get("num_tokens"), sample_steps=steps, recycles=recycles,
        trunk_passes=recycles + 1 if recycles is not None else None, samples=config.get("samples"),
        # the sampler's denoiser calls: one per step, over all samples at once; a CUDA graph adds 2 warm-up
        # calls and 1 capture before them
        denoiser_evals=steps,
        bounds=bounds, bounds_s=bounds_s, phase_cuts_s=cuts,
        peak_alloc_index=peak_index, peak_time_s=round(peak_s, 6), time_origin=TIME_ORIGIN,
        clock_check=dict(boundaries=checked, worst_ms=round(max(worst_us, 0) / 1000, 3),
                         tolerance_ms=TOLERANCE_US / 1000, ok=clock_ok),
        warmup_forwards=(1 if config.get("warmup") else 0) if "warmup" in config else None,
        replay_requested_peak_gib=peak_bytes / GIB,
        replay_allocated_peak_gib=allocated_peak / GIB, allocated_peak_alloc_index=allocated_index,
        allocated_peak_time_s=round(allocated_s, 6),
        measured_peak_requested_gib=counter_peak / GIB if counter_peak is not None else None,
        measured_peak_allocated_gib=peak_gib("allocated_peak_bytes"),
        measured_peak_reserved_gib=peak_gib("reserved_peak_bytes"),
        initial_requested_gib=base_bytes / GIB, initial_kind=base_kind,
        initial_allocated_gib=base_allocated / GIB,
        initial_reserved_gib=base.get("reserved_bytes", 0) / GIB,
        final_requested_gib=points[-1][2] / GIB, final_allocated_gib=points[-1][3] / GIB,
        trigger=locate(peak_s, bounds_s), phase_requested=phase_levels(points, bounds_s, actions),
        phase_allocated=phase_levels(points, bounds_s, actions, column=3),
        phase_seconds={m["phase"]: round((m["stop_us"] - m["start_us"]) / 1e6, 6) for m in closed},
        failed_phase=next((m["phase"] for m in marks if m.get("stop_us") is None), None),
        replay_check=check, allocated_check=allocated_check, n_events=len(points), wall_s=round(end, 3),
        config=config)
    bursts = unmap_bursts(trace, origin_us)
    if stage_marks:
        phases.update(stage_windows(stage_marks, base_allocations or 0, points, alloc_us, origin_us, peak_index))
        for burst in bursts:
            if burst["next"] is not None and burst["next"]["alloc_index"] is not None:
                holding = innermost(phases["stages"], burst["next"]["alloc_index"])
                burst["next"]["stage"] = holding["label"] if holding else None
    phases["unmap_bursts"] = bursts
    return points, phases


def clock_sides(k, t_us, alloc_us):
    """How far a mark read at Unix time ``t_us`` after ``k`` allocations sits from its place in the trace. The k-th
    allocation of ``alloc_us`` (:func:`replay`) must come before the mark and the next one after it, so each side is
    at most 0 when the mark is in place."""
    allocations = len(alloc_us) - 1
    sides = []
    if 1 <= k <= allocations:
        sides.append(alloc_us[k] - t_us)          # the k-th allocation came before the mark
    if 0 <= k < allocations:
        sides.append(t_us - alloc_us[k + 1])      # the next one came after it
    return sides


def alloc_levels(points, column=2):
    """The live bytes right after each allocation of :func:`replay`'s ``points``: index k is the k-th, 0 the base.
    ``column`` 2 reads the requested sense, 3 the allocated sense."""
    levels = [points[0][column]]
    for point in points[1:]:
        if point[0] == len(levels):   # an allocation moves the count by one, and frees keep it
            levels.append(point[column])
    return levels


def window_peak(levels, lo, hi):
    """The largest live bytes after an allocation k with ``lo < k <= hi``, and that k. (None, None) without one."""
    if lo is None or hi is None or hi <= lo:
        return None, None
    k = max(range(lo + 1, hi + 1), key=levels.__getitem__)
    return levels[k], k


def allocated_window_peak(allocated, lo, hi, start):
    """:func:`window_peak` of the allocated sense, and its source: ``replay``, or ``start mark`` for a window without an
    allocation, which can only free, so its peak is the allocated bytes of the mark ``start`` that opens it."""
    held, at = window_peak(allocated, lo, hi)
    if held is not None:
        return held, at, "replay"
    if lo is not None and hi is not None and start.get("allocated_bytes") is not None:
        return start["allocated_bytes"], None, "start mark"
    return None, None, None


def mark_label(mark):
    """A stage mark in words, such as ``start triangle_multiplication outgoing block 1``."""
    return " ".join(str(part) for part in (mark["edge"], stage_label(mark)) if part)


def stage_label(stage):
    """A stage in words, such as ``triangle_multiplication outgoing block 1``."""
    block = stage.get("block")
    return " ".join(str(part) for part in (stage["stage"], stage.get("detail"), block and f"block {block}") if part)


def innermost(stages, k):
    """The innermost row of ``stages`` that holds allocation ``k``, or None."""
    holding = [s for s in stages if s["alloc_lo"] is not None and s["alloc_hi"] is not None
               and s["alloc_lo"] < k <= s["alloc_hi"]]
    return max(holding, key=lambda s: s["depth"] or 0) if holding else None


def stage_windows(stage_marks, base_allocations, points, alloc_us, origin_us, peak_index):
    """The ``stages``, ``intervals``, ``peak_stage``, ``peak_interval``, ``stage_clock_check`` and ``retries`` of a
    trace with stage marks (the module docstring). A mark's place is its allocation count less ``base_allocations``,
    held inside the trace; a mark whose counters failed to read has none."""
    levels, allocated = alloc_levels(points), alloc_levels(points, column=3)

    def place(mark):
        if mark.get("allocations") is None:
            return None
        return min(max(mark["allocations"] - base_allocations, 0), len(levels) - 1)

    def gib(value):
        return round(value / GIB, 4) if value is not None else None

    def seconds(mark):
        return round((mark["time_us"] - origin_us) / 1e6, 6)

    def counters(mark, edge):
        return {f"allocated_gib_{edge}": gib(mark.get("allocated_bytes")),
                f"reserved_gib_{edge}": gib(mark.get("reserved_bytes")),
                f"outside_gib_{edge}": gib(mark.get("outside_bytes")), f"retries_{edge}": mark.get("num_alloc_retries")}

    stages, starts, open_stages, intervals = [], [], [], []
    checked, worst_us = 0, 0
    for i, mark in enumerate(stage_marks):
        k = place(mark)
        sides = clock_sides(k, mark["time_us"], alloc_us) if k is not None else []
        if sides:
            checked += 1
            worst_us = max([worst_us] + sides)
        if mark["edge"] == "start":
            row = dict(label=stage_label(mark), stage=mark["stage"], detail=mark.get("detail"), block=mark.get("block"),
                       depth=mark.get("depth"), start_mark=mark["index"], end_mark=None, alloc_lo=k, alloc_hi=None,
                       start_s=seconds(mark), end_s=None, **counters(mark, "start"))
            stages.append(row)
            starts.append(mark)
            open_stages.append(row)
        elif open_stages and open_stages[-1]["stage"] == mark["stage"]:
            row = open_stages.pop()
            row.update(end_mark=mark["index"], alloc_hi=k, end_s=seconds(mark), error=mark.get("error"),
                       **counters(mark, "end"))
        if i + 1 < len(stage_marks):
            after = stage_marks[i + 1]
            live, at = window_peak(levels, k, place(after))
            held, held_at, source = allocated_window_peak(allocated, k, place(after), mark)
            intervals.append(dict(after=mark_label(mark), before=mark_label(after),
                                  inside=open_stages[-1]["label"] if open_stages else None, alloc_lo=k,
                                  alloc_hi=place(after), max_live_gib=gib(live), max_alloc_index=at,
                                  max_allocated_gib=gib(held), max_allocated_alloc_index=held_at,
                                  max_allocated_source=source, outside_gib_after=gib(mark.get("outside_bytes")),
                                  outside_gib_before=gib(after.get("outside_bytes"))))
    for row, start in zip(stages, starts):
        if row["end_mark"] is None:   # no end mark: the stage holds the rest of the trace
            row["alloc_hi"] = len(levels) - 1
        live, at = window_peak(levels, row["alloc_lo"], row["alloc_hi"])
        held, held_at, source = allocated_window_peak(allocated, row["alloc_lo"], row["alloc_hi"], start)
        row.update(max_live_gib=gib(live), max_alloc_index=at, max_allocated_gib=gib(held),
                   max_allocated_alloc_index=held_at, max_allocated_source=source, allocations=(
                       row["alloc_hi"] - row["alloc_lo"] if row["alloc_lo"] is not None else None))
        if row.get("retries_end") is not None and row["retries_start"] is not None:
            row["retries"] = row["retries_end"] - row["retries_start"]
    peak = innermost(stages, peak_index)
    retries = [m["num_alloc_retries"] for m in stage_marks if m.get("num_alloc_retries") is not None]
    return dict(
        stages=stages, intervals=intervals,
        peak_stage=peak and dict(label=peak["label"], start_mark=peak["start_mark"], end_mark=peak["end_mark"],
                                 depth=peak["depth"]),
        peak_interval=next((dict(after=r["after"], before=r["before"], inside=r["inside"]) for r in intervals
                            if r["alloc_lo"] is not None and r["alloc_hi"] is not None
                            and r["alloc_lo"] < peak_index <= r["alloc_hi"]), None),
        stage_clock_check=dict(marks=checked, worst_ms=round(max(worst_us, 0) / 1000, 3),
                               tolerance_ms=TOLERANCE_US / 1000, ok=bool(checked) and worst_us <= TOLERANCE_US),
        retries=retries[-1] - retries[0] if retries else None)


def unmap_bursts(trace, origin_us):
    """Each run of segment releases (:data:`RELEASES`) of ``trace`` up to the next alloc or oom event, with that event
    (the module docstring). ``after_alloc_index`` counts the allocations before the burst."""
    bursts, burst, allocations = [], None, 0
    for event in trace:
        action = event.get("action")
        seconds = round((event.get("time_us", origin_us) - origin_us) / 1e6, 6)
        if action in RELEASES:
            if burst is None:
                burst = dict(after_alloc_index=allocations, start_s=seconds, releases=0, released_bytes=0)
            burst["releases"] += 1
            burst["released_bytes"] += event.get("size", 0)
            continue
        allocations += action == "alloc"
        if burst is not None and action in ("alloc", "oom"):
            frames = event.get("frames")
            burst["next"] = dict(action=action, alloc_index=allocations if action == "alloc" else None,
                                 gib=round(event.get("size", 0) / GIB, 4), time_s=seconds,
                                 package_frame=package_frame(frames), python_frames=python_frames(frames))
            bursts.append(burst)
            burst = None
    if burst is not None:
        burst["next"] = None
        bursts.append(burst)
    for burst in bursts:
        burst["released_gib"] = round(burst.pop("released_bytes") / GIB, 4)
    return bursts


def live_at(trace, stop):
    """The state after the first ``stop`` events that :func:`replay` counts: the blocks allocated in the trace that are
    still live, ``{addr: alloc event}``, the bytes of the blocks from before the trace that it freed, and the last
    event counted."""
    live, freed_before, counted, last = {}, 0, 0, None
    for event in trace:
        if counted == stop:
            break
        action = event.get("action")
        if action not in COUNTED:
            continue
        counted, last = counted + 1, event
        if action == "alloc":
            live[event.get("addr")] = event
        elif action == "free_completed" and live.pop(event.get("addr"), None) is None:
            freed_before += event.get("size", 0)
    return live, freed_before, last


def short_path(filename):
    """``filename`` from the folder ``src``, ``benchmarks`` or ``site-packages`` on, the last one it names."""
    for marker in ("/src/", "/benchmarks/", "/site-packages/"):
        head, sep, tail = filename.rpartition(marker)
        if sep:
            return tail if marker == "/site-packages/" else marker.strip("/") + "/" + tail
    return filename


def package_frame(frames):
    """The innermost frame of ``frames`` (innermost first, as the trace stores them) in the package under ``src/``,
    as ``src/<path>:<line> <function>``, or None."""
    for frame in frames or ():
        _, sep, tail = frame.get("filename", "").rpartition("/src/")
        if sep and tail.startswith(LAYERS):
            return f"src/{tail}:{frame.get('line')} {frame.get('name')}"
    return None


def python_frames(frames):
    """The Python frames of ``frames``, innermost first, as ``path:line name`` (:func:`short_path`)."""
    return [f"{short_path(f.get('filename', ''))}:{f.get('line')} {f.get('name')}"
            for f in frames or () if f.get("filename", "").endswith(".py")]


def peak_frames(trace, base_bytes, points):
    """The live blocks at the peak of ``points`` (:func:`replay`), grouped by :func:`package_frame`, and the frames of
    the allocation that reaches the peak (the module docstring)."""
    peak = max(range(len(points)), key=lambda i: points[i][2])
    live, freed_before, last = live_at(trace, peak)
    groups = {}
    for event in live.values():
        key = package_frame(event.get("frames")) or "no frame in src/"
        size, count = groups.get(key, (0, 0))
        groups[key] = (size + event.get("size", 0), count + 1)
    if base_bytes - freed_before:
        groups["held from before the trace"] = (base_bytes - freed_before, None)
    rows = [dict(frame=key, gib=round(size / GIB, 4), count=count)
            for key, (size, count) in sorted(groups.items(), key=lambda item: -item[1][0])]
    frames = python_frames((last or {}).get("frames"))
    return dict(events=len(trace), counted_events=len(points) - 1, peak_event=peak,
                peak_alloc_index=points[peak][0], peak_time_s=round(points[peak][1], 6),
                peak_requested_gib=round(points[peak][2] / GIB, 4),
                live_sum_gib=round(sum(size for size, _ in groups.values()) / GIB, 4), groups=rows,
                peak_allocation=dict(action=(last or {}).get("action"), gib=round((last or {}).get("size", 0) / GIB, 4),
                                     package_frame=package_frame((last or {}).get("frames")), python_frames=frames))


def run_mode(config):
    """``store`` or ``recompute``: ``config['mode']``, else the ``lean`` key of a trace from before ``--mode``."""
    if not config:
        return None
    if config.get("mode"):
        return config["mode"]
    return "recompute" if config.get("lean") else "store"


def default_tag(phases):
    mode = phases.get("mode") or "trace"
    if (phases.get("config") or {}).get("offload_pair"):
        mode += "-offload-diffusion"
    n = phases.get("seq_len")
    return f"streamfold-{mode}" + (f"_n{n}" if n else "")


def write_curve(path, points):
    with gzip.open(path, "wt") as handle:
        handle.write("alloc_index,time_s,requested_gib,allocated_gib\n")
        for index, seconds, live, allocated in points:
            handle.write(f"{index},{seconds:.6f},{live / GIB:.6f},{allocated / GIB:.6f}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("history", help="the pickle of official_model.py --memory-history-phase all")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", help="the file tag; default streamfold-<store|recompute>[-offload-diffusion]_n<N>")
    parser.add_argument("--device", type=int, help="the trace's device index; default the recorded device, else 0")
    parser.add_argument("--peak-frames", action="store_true",
                        help="also write peak_frames_<TAG>.json: the live blocks at the peak by their frame in src/")
    args = parser.parse_args(argv)
    with open(args.history, "rb") as handle:
        snapshot = pickle.load(handle)
    record = snapshot.get("streamfold_history_phases") or {}
    if not record:
        print("WARNING: no streamfold_history_phases in the pickle, so no phase bounds (not a trace of phase all)")
    device = args.device if args.device is not None else (record.get("config") or {}).get("device") or 0
    points, phases = convert(snapshot, device=device)
    tag = args.tag or default_tag(phases)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    curve_path, phases_path = out / f"curve_{tag}.csv.gz", out / f"phases_{tag}.json"
    write_curve(curve_path, points)
    phases_path.write_text(json.dumps(phases, indent=2) + "\n")

    check, clock = phases["replay_check"], phases["clock_check"]
    print(f"events plotted : {len(points)}  allocations {check['allocations_replayed']} "
          f"(allocator counted {check['allocations_counted']})")
    print(f"initial        : {phases['initial_requested_gib']:.4f} GiB {phases['initial_kind']}")
    print(f"requested peak : {phases['replay_requested_peak_gib']:.4f} GiB at {phases['peak_time_s']:.3f} s, "
          f"allocation {phases['peak_alloc_index']}, in {phases['trigger']} (replay, pending frees live)")
    print(f"allocated sense: {phases['replay_allocated_peak_gib']:.4f} GiB at {phases['allocated_peak_time_s']:.3f} s, "
          f"allocation {phases['allocated_peak_alloc_index']} (replay, frees count when requested)")
    if phases["measured_peak_allocated_gib"] is not None:
        print(f"allocated peak : {phases['measured_peak_allocated_gib']:.4f} GiB, reserved peak "
              f"{phases['measured_peak_reserved_gib']:.4f} GiB (allocator counters)")
    for phase, lo, hi in phases["bounds_s"]:
        print(f"phase {phase:11s}: {lo:9.3f} s to {hi:9.3f} s, max "
              f"{phases['phase_requested'].get(phase, {}).get('max_gib')} GiB requested, "
              f"{phases['phase_allocated'].get(phase, {}).get('max_gib')} GiB allocated")
    if phases["bounds_s"]:
        print(f"clock check    : {clock['boundaries']} boundaries, worst {clock['worst_ms']:.3f} ms "
              f"({'pass' if clock['ok'] else 'FAIL'})")
    else:
        print("clock check    : no phase marks to check")
    print(f"replay check   : {'pass' if check['ok'] else 'FAIL'} (complete {check['complete']}, final "
          f"{check['final_ok']}, peak {check['peak_ok']}, reused addresses {check['live_address_reused']}, "
          f"time steps backwards {check['time_steps_backwards']}, oom events {check['oom_events']})")
    held = phases["allocated_check"]
    print(f"allocated check: {VERDICT[held['ok']]} (final at the last mark {held['final_ok']}, peak "
          f"{held['peak_ok']}; not in the exit code)")
    if "stages" in phases:
        stage_clock, peak = phases["stage_clock_check"], phases["peak_stage"]
        print(f"stage marks    : {len(phases['stages'])} stages, clock {stage_clock['marks']} marks, worst "
              f"{stage_clock['worst_ms']:.3f} ms ({'pass' if stage_clock['ok'] else 'FAIL'}), retries "
              f"{phases['retries']}")
        print(f"stage at peak  : {peak['label'] if peak else None}, between "
              f"{(phases['peak_interval'] or {}).get('after')} and {(phases['peak_interval'] or {}).get('before')}")
        for row in phases["stages"]:
            print(f"  {'  ' * (row['depth'] or 0)}{row['label']:42s} max {row['max_live_gib']} GiB requested, "
                  f"{row['max_allocated_gib']} GiB allocated"
                  f"{' (start mark, no allocation)' if row['max_allocated_source'] == 'start mark' else ''}, outside "
                  f"{row['outside_gib_start']} to "
                  f"{row['outside_gib_end']} GiB, retries {row.get('retries')}")
    for burst in phases["unmap_bursts"]:
        after = burst["next"] or {}
        print(f"unmap burst    : {burst['releases']} releases of {burst['released_gib']:.4f} GiB at "
              f"{burst['start_s']:.3f} s, then {after.get('action')} of {after.get('gib')} GiB at allocation "
              f"{after.get('alloc_index')} in {after.get('stage')} by {after.get('package_frame')}")
    print(f"curve          : {curve_path}\nphases         : {phases_path}")
    if args.peak_frames:
        found = peak_frames(snapshot["device_traces"][device], history_base_bytes(snapshot), points)
        frames_path = out / f"peak_frames_{tag}.json"
        frames_path.write_text(json.dumps(found, indent=2) + "\n")
        print(f"trace events   : {found['events']} ({found['counted_events']} change the live bytes)")
        print(f"peak stage     : {found['peak_requested_gib']:.4f} GiB live at allocation {found['peak_alloc_index']}, "
              f"reached by {found['peak_allocation']['package_frame']}")
        for row in found["groups"][:10]:
            print(f"  {row['gib']:9.4f} GiB {row['count'] if row['count'] is not None else '-':>6} {row['frame']}")
        print(f"peak frames    : {frames_path}")
    failed = (not check["ok"] or (phases["bounds_s"] and not clock["ok"])
              or ("stage_clock_check" in phases and not phases["stage_clock_check"]["ok"]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
