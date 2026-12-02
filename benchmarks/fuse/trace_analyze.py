#!/usr/bin/env python3
"""Measure kernel/copy overlap in Nsight SQLite layer or NVTX phase windows.

Missing kernels/copies fail explicitly. Synchronized phase ranges bound GPU
work; their cut bypasses layer inference. Commands and options: README.md.

The whole-run offload. A band copy moves one band of the pair grid: S1 = 128 rows (--band) and S2 = 256 rows
(--trimul-band), N * C * 2 bytes per row, C = 128 channels in bfloat16. The row layout of the host grid moves
each band in one copy record: a row band in one plain copy, a column band in one pitched copy
(streamfold/runtime/host_grid.py:17-19, :499-502). N must be a multiple of both band sizes. A tail band has other
bytes, so no layer would match. In a pairformer layer of the chained schedule
(src/stacks/host.py:12-22) the loads run, in order:
    R      the read-only pass of incoming triangle multiplication: N/128 loads of S1, rows, no store
    U_in   incoming triangle multiplication's update: N/256 loads of S2, columns
    U_a1   the starting-node attention's update: N/128 loads of S1, rows
    U_a2   the ending-node attention's update: N/128 loads of S1, columns. Each band also runs the pair transition
           and builds its shares of the single track's pair logits and of the next layer's operand. The single
           track's attention and transition then run with no band copy, so they belong to this pass too
           (src/stacks/host.py:209-217).
    U_out  the next layer's outgoing triangle multiplication: N/256 loads of S2, rows
A run of N/128 loads of S1 between two runs of N/256 loads of S2 is R. One whole layer runs from the first load
of one R to the first load of the next (stop rule 5). Each pass runs from its first load to the next pass's
first load, so the five passes tile the layer.

The diffusion offload (the control) keeps the pair grid on the GPU in the trunk, so no band copy marks its layers
or its passes. A marker kernel that runs once per layer cuts the layers: --marker REGEX, or else the name whose
gaps vary least. --op REGEX[#K]=NAME (repeatable) cuts the passes. The cut of NAME is the first launch of the K-th
run of launches whose names match REGEX, counted from the layer's marker. A run is a sequence of consecutive
matching launches, in start order, and K is 1 when the #K is absent. The two triangle multiplications share their
kernels, and so do the two triangle attentions, so their cuts need K. Each pass runs from its cut to the next cut.
The last pass of a layer runs to the first cut after the next marker, so the passes tile the layers wherever the
marker lies. A layer that lacks a cut gives no pass. A pass of zero length is skipped: of two cuts at one launch, the first --op
keeps the pass. --names lists the
kernels of one layer with the run index of each name, from which to read each K. At N = 8192, with the marker just
before the single track's attention, the five passes are:
    --op '_project_kernel#1=U_out' --op '_project_kernel#33=R' --op '_contract_kernel#33=U_in'
    --op '_flash_fwd#2=U_a1' --op '_flash_fwd#66=U_a2'
In the control, U_out also builds the outgoing operand, and U_a2 holds the pair transition and the single track.
The operand projection of incoming triangle multiplication and its first band's projection run back to back, as
one run of _project_kernel. So the control's R ends at the first contraction, and it holds that one projection.

Measures, for one layer and for each kind of pass: the time, and the kernel-busy share, the part of the time in
which at least one kernel runs. The time with any copy between host and device, and the part of it that overlaps
a kernel. The same two for the loads alone and for the stores alone, and the time with both directions at once.
Copies of other kinds, such as device to device, count apart, as other_copy_ms. Then the count, the bytes and the
rate of the loads and of the stores that start in the window: the band copies in the whole-run offload, and every
copy of that direction in the control. Rates are bytes over the summed copy durations, in GiB/s.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

GIB = 2**30
MS = 1e6  # nanoseconds


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


class Union:
    """Merged intervals with fast clipping to a window."""

    def __init__(self, iv):
        self.iv = merge(iv)
        self.starts = [s for s, _ in self.iv]

    def clip(self, a, b):
        i = max(bisect.bisect_right(self.starts, a) - 1, 0)
        out = []
        while i < len(self.iv) and self.iv[i][0] < b:
            s, e = self.iv[i]
            if e > a:
                out.append((max(s, a), min(e, b)))
            i += 1
        return out

    def total(self, a, b):
        return sum(e - s for s, e in self.clip(a, b))


def intersect_total(x, y):
    i = j = tot = 0
    while i < len(x) and j < len(y):
        s, e = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if e > s:
            tot += e - s
        if x[i][1] <= y[j][1]:
            i += 1
        else:
            j += 1
    return tot


def tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def columns(con, t):
    return {r[1] for r in con.execute(f'PRAGMA table_info("{t}")')}


def load(con):
    tl = tables(con)
    strings = {}
    if "StringIds" in tl:
        strings = dict(con.execute("SELECT id, value FROM StringIds"))
    kinds = {}
    if "ENUM_CUDA_MEMCPY_OPER" in tl:
        kinds = {int(i): str(n) for i, n in con.execute("SELECT id, name FROM ENUM_CUDA_MEMCPY_OPER")}
    kernels = []
    graph_kernels = 0
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tl:
        kc = columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
        name_col = "shortName" if "shortName" in kc else "demangledName"
        gcol = "graphId" if "graphId" in kc else ("graphNodeId" if "graphNodeId" in kc else None)
        sel = f"SELECT start, end, streamId, {name_col}" + (f", {gcol}" if gcol else "") + \
            " FROM CUPTI_ACTIVITY_KIND_KERNEL"
        for row in con.execute(sel):
            name = strings.get(row[3], str(row[3]))
            g = row[4] if gcol else None
            if g:
                graph_kernels += 1
            kernels.append((int(row[0]), int(row[1]), int(row[2]), name, bool(g)))
    kernels.sort()
    copies = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tl:
        for s, e, b, k, st in con.execute(
                "SELECT start, end, bytes, copyKind, streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
            copies.append((int(s), int(e), int(b), kinds.get(int(k), str(k)), int(st)))
    copies.sort()
    memsets = []
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tl:
        memsets = sorted((int(s), int(e)) for s, e in con.execute(
            "SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET"))
    api = Counter()
    for t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if t in tl and "nameId" in columns(con, t):
            for nid, cnt in con.execute(f"SELECT nameId, count(*) FROM {t} GROUP BY nameId"):
                api[strings.get(nid, str(nid))] += cnt
    details = None
    if "ANALYSIS_DETAILS" in tl:
        cols = columns(con, "ANALYSIS_DETAILS")
        want = [c for c in ("startTime", "stopTime", "duration") if c in cols]
        if want:
            details = dict(zip(want, con.execute(f"SELECT {', '.join(want)} FROM ANALYSIS_DETAILS").fetchone()))
    return dict(kernels=kernels, copies=copies, memsets=memsets, api=api, kinds=kinds, details=details,
                graph_kernels=graph_kernels)


PHASE_RANGE = "sf::phase:"   # the NVTX ranges of official_model.py's phases (SF_NVTX_PHASES)


def nvtx_phase_ranges(con):
    """``(start, end, phase)`` of each NVTX range of a phase in the export, in start order. A range's text sits in
    NVTX_EVENTS.text or, by textId, in StringIds. A range without an end is left out."""
    tl = tables(con)
    if "NVTX_EVENTS" not in tl:
        return []
    cols = columns(con, "NVTX_EVENTS")
    strings = dict(con.execute("SELECT id, value FROM StringIds")) if "StringIds" in tl else {}
    text_col = "text" if "text" in cols else "NULL"
    id_col = "textId" if "textId" in cols else "NULL"
    out = []
    for start, end, text, text_id in con.execute(f"SELECT start, end, {text_col}, {id_col} FROM NVTX_EVENTS"):
        text = text if text is not None else strings.get(text_id)
        if end is None or start is None or end <= start or not str(text or "").startswith(PHASE_RANGE):
            continue
        out.append((int(start), int(end), text[len(PHASE_RANGE):]))
    return sorted(out)


def is_h2d(kind):
    return kind in ("CUDA_MEMCPY_KIND_HTOD", "HtoD", "1") or kind.upper().endswith("HTOD")


def is_d2h(kind):
    return kind in ("CUDA_MEMCPY_KIND_DTOH", "DtoH", "2") or kind.upper().endswith("DTOH")


class Timeline:
    """The merged intervals of an export: kernels, loads (host to device), stores (device to host), copies
    between host and device, and copies of every other kind."""

    def __init__(self, kernels, copies):
        def union(keep):
            return Union([(c[0], c[1]) for c in copies if keep(c[3])])

        self.kern = Union([(k[0], k[1]) for k in kernels])
        self.load = union(is_h2d)
        self.store = union(is_d2h)
        self.copy = union(lambda k: is_h2d(k) or is_d2h(k))
        self.other = union(lambda k: not (is_h2d(k) or is_d2h(k)))


def share(part, whole):
    return part / whole if whole else None


def measure(a, b, tl, loads, stores):
    """The measures of the window [a, b): times in ms, shares, bytes and rates. ``tl`` is the export's
    :class:`Timeline`. ``loads`` and ``stores`` are the copy records whose count, bytes and rate the window
    reports, each counted in the window where it starts."""
    dur = b - a
    kc, cc, lc, sc = (u.clip(a, b) for u in (tl.kern, tl.copy, tl.load, tl.store))
    k_ns, c_ns, l_ns, s_ns = (sum(e - s for s, e in iv) for iv in (kc, cc, lc, sc))
    ov, l_ov, s_ov = (intersect_total(iv, kc) for iv in (cc, lc, sc))

    def direction(rows):
        sel = [r for r in rows if a <= r[0] < b]
        nbytes = sum(r[2] for r in sel)
        summed = sum(r[1] - r[0] for r in sel)
        return dict(count=len(sel), gib=nbytes / GIB, summed_ms=summed / MS,
                    rate_gibs=(nbytes / GIB) / (summed / 1e9) if summed else None)

    return dict(time_ms=dur / MS, kernel_ms=k_ns / MS, kernel_busy_share=share(k_ns, dur), idle_ms=(dur - k_ns) / MS,
                copy_ms=c_ns / MS, copy_overlap_ms=ov / MS, copy_overlap_share=share(ov, c_ns),
                copy_only_ms=(c_ns - ov) / MS, both_directions_ms=intersect_total(lc, sc) / MS,
                load_ms=l_ns / MS, load_overlap_ms=l_ov / MS, load_overlap_share=share(l_ov, l_ns),
                store_ms=s_ns / MS, store_overlap_ms=s_ov / MS, store_overlap_share=share(s_ov, s_ns),
                other_copy_ms=tl.other.total(a, b) / MS, load=direction(loads), store=direction(stores))


def runs_of(rows, sizes):
    out = []
    for i, r in enumerate(rows):
        if r[2] not in sizes:
            continue
        if out and out[-1][0] == r[2] and out[-1][1][-1] == i - 1:
            out[-1][1].append(i)
        else:
            out.append([r[2], [i]])
    return out


PASS_AXIS = {"R": "rows", "U_in": "columns", "U_a1": "rows", "U_a2": "columns", "U_out": "rows"}
PASS_NAME = {"R": "incoming triangle multiplication, read-only pass",
             "U_in": "incoming triangle multiplication, update pass",
             "U_a1": "starting-node attention, update pass",
             "U_a2": "ending-node attention, update pass with the pair transition and the shares of the single "
                     "track's pair logits and of the next layer's operand, then the single track's attention and "
                     "transition",
             "U_out": "the next layer's outgoing triangle multiplication, update pass"}


def whole_offload_layers(d, n, band, trimul_band, channels, itemsize):
    s1, s2 = band * n * channels * itemsize, trimul_band * n * channels * itemsize
    b, t = -(-n // band), -(-n // trimul_band)
    loads = [c for c in d["copies"] if is_h2d(c[3])]
    stores = [c for c in d["copies"] if is_d2h(c[3])]
    band_loads = [c for c in loads if c[2] in (s1, s2)]
    band_stores = [c for c in stores if c[2] in (s1, s2)]
    runs = runs_of(band_loads, {s1, s2})
    layers = []
    for j in range(len(runs) - 4):
        r, ui, att, uo, r2 = runs[j:j + 5]
        if not (r[0] == s1 and len(r[1]) == b and ui[0] == s2 and len(ui[1]) == t and att[0] == s1
                and len(att[1]) == 2 * b and uo[0] == s2 and len(uo[1]) == t and r2[0] == s1):
            continue
        first = lambda idx: band_loads[idx][0]  # noqa: E731
        starts = {"R": first(r[1][0]), "U_in": first(ui[1][0]), "U_a1": first(att[1][0]),
                  "U_a2": first(att[1][b]), "U_out": first(uo[1][0]), "end": first(r2[1][0])}
        layers.append(starts)
    return layers, band_loads, band_stores, dict(s1=s1, s2=s2, b=b, t=t, load_runs=[(r[0], len(r[1])) for r in runs])


def find_marker(kernels, a, b, regex=None):
    names = defaultdict(list)
    for s, e, st, name, g in kernels:
        if a <= s < b:
            names[name].append(s)
    if regex:
        rx = re.compile(regex)
        cand = {k: v for k, v in names.items() if rx.search(k)}
        if not cand:
            return None, []
        name = max(cand, key=lambda k: len(cand[k]))
        return name, cand[name]
    best = None
    for name, ts in names.items():
        if len(ts) < 3:
            continue
        gaps = [y - x for x, y in zip(ts, ts[1:])]
        med = statistics.median(gaps)
        if med <= 0 or med < (b - a) / 50:
            continue
        cv = statistics.pstdev(gaps) / statistics.mean(gaps)
        key = (round(cv, 3), -med)
        if best is None or key < best[0]:
            best = (key, name, ts)
    if best is None:
        return None, []
    return best[1], best[2]


def parse_op(spec):
    """``REGEX[#K]=NAME`` -> (compiled REGEX, K, NAME). NAME holds no '='. K is 1 when the #K is absent."""
    left, sep, name = spec.rpartition("=")
    if not sep or not left or not name:
        raise ValueError(f"--op {spec!r} is not REGEX[#K]=NAME")
    m = re.fullmatch(r"(.+)#([1-9][0-9]*)", left, re.S)
    rx, k = (m.group(1), int(m.group(2))) if m else (left, 1)
    return re.compile(rx), k, name


def run_start(seq, rx, k):
    """The start of the first launch of the K-th run of launches in ``seq`` whose names match ``rx``. A run is a
    sequence of consecutive matching launches. None when ``seq`` holds fewer than K runs."""
    count, inside = 0, False
    for kern in seq:
        hit = rx.search(kern[3]) is not None
        if hit and not inside:
            count += 1
            if count == k:
                return kern[0]
        inside = hit
    return None


def op_cuts(seq, ops):
    """The cuts that ``ops`` find in ``seq``, the kernels from one marker on: (start, name) in time order. Of two
    cuts at one launch, the later --op comes first, so its pass has zero length and the earlier --op keeps it."""
    cuts = [(run_start(seq, rx, k), -i, name) for i, (rx, k, name) in enumerate(ops)]
    return [(s, name) for s, _, name in sorted(c for c in cuts if c[0] is not None)]


def kernel_order(kernels, a, b, limit):
    """The kernels that start in [a, b), with consecutive launches of one name as one entry. ``run`` is the index
    of the entry among the entries of its name: the K of ``--op NAME#K`` for a regex that matches that name only."""
    comp, runs = [], Counter()
    for s, e, _, name, _ in kernels:
        if not a <= s < b:
            continue
        if comp and comp[-1]["name"] == name:
            comp[-1]["launches"] += 1
            comp[-1]["end"] = max(comp[-1]["end"], e)
        else:
            runs[name] += 1
            comp.append(dict(name=name, run=runs[name], launches=1, start=s, end=e))
    return [dict(name=c["name"], run=c["run"], launches=c["launches"], start_ms=round((c["start"] - a) / MS, 3),
                 end_ms=round((c["end"] - a) / MS, 3)) for c in comp[:limit]]


def summarize(rows):
    """Median and range of each numeric field over the layers."""
    out = {}
    keys = rows[0].keys()
    for k in keys:
        vals = [r[k] for r in rows]
        if isinstance(vals[0], dict):
            out[k] = summarize(vals)
        elif all(isinstance(v, (int, float)) for v in vals):
            out[k] = dict(median=statistics.median(vals), min=min(vals), max=max(vals))
        else:
            out[k] = vals[0] if len(set(map(str, vals))) == 1 else vals
    return out


def med(v):
    """The median of a summarized field, or the field itself when it is not a number on every layer."""
    return v.get("median") if isinstance(v, dict) else v


def fmt(x, spec):
    """A number in ``spec``, n/a for a missing value, or the values of a field that varies between layers."""
    return format(x, spec) if isinstance(x, (int, float)) else "n/a" if x is None else str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sqlite", type=Path)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--band", type=int, default=128)
    ap.add_argument("--trimul-band", type=int, default=256)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--itemsize", type=int, default=2)
    ap.add_argument("--marker", help="regex of the control's marker kernel, one launch per layer")
    ap.add_argument("--op", action="append", default=[],
                    help="REGEX[#K]=NAME: the control's pass NAME starts at the K-th run of matching launches")
    ap.add_argument("--names", type=int, default=0, help="list the kernel order of one layer, this many entries")
    ap.add_argument("--meta", action="append", default=[], help="KEY=VALUE: provenance copied into the JSON")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--cut", choices=("layers", "nvtx"), default="layers",
                    help="layers: the pairformer layers (the default); nvtx: the NVTX ranges of the phases")
    args = ap.parse_args()
    try:
        ops = [parse_op(spec) for spec in args.op]
    except (ValueError, re.error) as exc:
        ap.error(str(exc))
    if len({name for _, _, name in ops}) < len(ops):
        ap.error("two --op name one pass")
    meta = {}
    for spec in args.meta:
        key, sep, value = spec.partition("=")
        if not sep or not key:
            ap.error(f"--meta {spec!r} is not KEY=VALUE")
        meta[key] = value
    # the pair in host memory in the trunk: a record's ID from before the offload list, or of its list
    whole = "offload-whole" in args.config or "offload-pair-trunk" in args.config

    con = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    d = load(con)
    kernels, copies = d["kernels"], d["copies"]
    res = dict(sqlite=str(args.sqlite), config=args.config, n=args.n, meta=meta, kernel_records=len(kernels),
               copy_records=len(copies), memset_records=len(d["memsets"]), graph_kernels=d["graph_kernels"],
               copy_kinds=dict(Counter(c[3] for c in copies)), analysis_details=d["details"],
               api_top=d["api"].most_common(25))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    if not kernels or (not copies and whole):
        res["stop_rule_4"] = dict(passed=False, detail=(
            "the export holds no kernel records" if not kernels else
            "the export of the whole-run offload holds no copy records"))
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
        raise SystemExit(4)
    res["stop_rule_4"] = dict(passed=True, detail=f"{len(kernels)} kernel records, {len(copies)} copy records")
    act = [(k[0], k[1]) for k in kernels] + [(c[0], c[1]) for c in copies]
    g0, g1 = min(s for s, _ in act), max(e for _, e in act)
    res["gpu_span_s"] = (g1 - g0) / 1e9
    tl = Timeline(kernels, copies)
    loads = [c for c in copies if is_h2d(c[3])]
    stores = [c for c in copies if is_d2h(c[3])]
    res["copy_streams"] = {f"{k} stream {s}": cnt for (k, s), cnt in Counter((c[3], c[4]) for c in copies).items()}
    res["whole_trace"] = measure(g0, g1, tl, loads, stores)
    if args.cut == "nvtx":
        nvtx_cut(res, con, tl, loads, stores, g0, args.out_json)
        return

    layer_rows, pass_rows = [], defaultdict(list)
    if whole:
        layers, band_loads, band_stores, info = whole_offload_layers(
            d, args.n, args.band, args.trimul_band, args.channels, args.itemsize)
        res["band"] = {k: v for k, v in info.items() if k != "load_runs"}
        res["band_load_runs"] = info["load_runs"][:60]
        res["band_loads"], res["band_stores"] = len(band_loads), len(band_stores)
        order = ["R", "U_in", "U_a1", "U_a2", "U_out", "end"]
        for L in layers:
            a, b = L["R"], L["end"]
            row = measure(a, b, tl, band_loads, band_stores)
            row["start_s"] = (a - g0) / 1e9
            layer_rows.append(row)
            for p, q in zip(order, order[1:]):
                pass_rows[p].append(measure(L[p], L[q], tl, band_loads, band_stores))
        if layers:
            first, last = layers[0]["R"], layers[-1]["end"]
            res["layers_span_s"] = [(first - g0) / 1e9, (last - g0) / 1e9]
            res["after_last_band_load_s"] = (g1 - band_loads[-1][0]) / 1e9
            if args.names:
                res["layer_kernel_order"] = kernel_order(kernels, first, layers[0]["end"], args.names)
        res["stop_rule_5"] = dict(passed=bool(layers), detail=f"{len(layers)} whole layers, at least 1 needed")
    else:
        name, ts = find_marker(kernels, g0, g1, args.marker)
        res["marker"] = name
        res["marker_launches"] = len(ts)
        if ts:
            gaps = [y - x for x, y in zip(ts, ts[1:])]
            res["marker_gaps_s"] = [round(x / 1e9, 4) for x in gaps]
            res["layers_span_s"] = [(ts[0] - g0) / 1e9, (ts[-1] - g0) / 1e9]
        for a, b in zip(ts, ts[1:]):
            row = measure(a, b, tl, loads, stores)
            row["start_s"] = (a - g0) / 1e9
            layer_rows.append(row)
        if ops and ts:
            starts = [k[0] for k in kernels]
            bounds = ts + [g1 + 1]  # the kernels after the last marker hold the end of the last layer's last pass

            def seq(a, b):
                return kernels[bisect.bisect_left(starts, a):bisect.bisect_left(starts, b)]

            cuts = [op_cuts(seq(a, b), ops) for a, b in zip(bounds, bounds[1:])]
            skipped = dict(layers_without_every_cut=0, passes_of_zero_length=0, passes_without_an_end=0)
            for c, after in zip(cuts, cuts[1:]):
                if len(c) < len(ops):
                    skipped["layers_without_every_cut"] += 1
                    continue
                last_end = after[0][0] if after and after[0][1] == c[0][1] else None
                for (s, nm), e in zip(c, [s for s, _ in c[1:]] + [last_end]):
                    if e is None:
                        skipped["passes_without_an_end"] += 1
                    elif e <= s:
                        skipped["passes_of_zero_length"] += 1
                    else:
                        pass_rows[nm].append(measure(s, e, tl, loads, stores))
            res["ops"] = list(args.op)
            res["pass_cuts_skipped"] = skipped
            pass_rows = {nm: pass_rows[nm] for _, _, nm in ops if nm in pass_rows}
        if args.names and len(ts) >= 2:
            res["layer_kernel_order"] = kernel_order(kernels, ts[0], ts[1], args.names)
        res["stop_rule_5"] = dict(passed=len(ts) >= 2,
                                  detail=f"{len(ts)} launches of the marker {name}, at least 2 needed")
    res["stop_rule_5"]["unchecked"] = "no diffusion kernel in the window: read the kernel names and layers_span_s"
    res["whole_layers"] = len(layer_rows)
    if layer_rows:
        res["layer"] = summarize(layer_rows)
        res["layer_rows"] = layer_rows
    res["passes"] = {p: dict(name=PASS_NAME.get(p, p), axis=PASS_AXIS.get(p), layers=len(v), **summarize(v))
                     for p, v in pass_rows.items()}
    res["kernel_names_top"] = Counter(k[3] for k in kernels).most_common(40)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n")

    brief = {k: res.get(k) for k in ("config", "meta", "kernel_records", "copy_records", "copy_kinds",
                                     "graph_kernels", "gpu_span_s", "whole_layers", "marker", "marker_launches",
                                     "band", "layers_span_s", "stop_rule_4", "stop_rule_5")}
    print(json.dumps(brief, indent=2))
    if layer_rows:
        lay = res["layer"]
        print(f"layer: time {fmt(med(lay['time_ms']), '.1f')} ms, "
              f"kernel-busy {fmt(med(lay['kernel_busy_share']), '.4f')}, copy {fmt(med(lay['copy_ms']), '.1f')} ms, "
              f"overlap share {fmt(med(lay['copy_overlap_share']), '.4f')} (loads "
              f"{fmt(med(lay['load_overlap_share']), '.4f')}, stores {fmt(med(lay['store_overlap_share']), '.4f')}), "
              f"both directions {fmt(med(lay['both_directions_ms']), '.1f')} ms")
    for p, v in res["passes"].items():
        print(f"  {p:6s} time {fmt(med(v['time_ms']), '9.1f')} ms  busy {fmt(med(v['kernel_busy_share']), '.4f')}  "
              f"copy {fmt(med(v['copy_ms']), '8.1f')} ms  idle {fmt(med(v['idle_ms']), '8.1f')} ms")
    if not res["stop_rule_5"]["passed"]:
        print(f"STOP: stop rule 5: {res['stop_rule_5']['detail']}")
        raise SystemExit(5)


def nvtx_cut(res, con, tl, loads, stores, g0, out_json):
    """--cut nvtx: one row of measures per NVTX range of a phase. Exits 6 when the export holds none."""
    rows = []
    for a, b, phase in nvtx_phase_ranges(con):
        row = dict(phase=phase, start_ns=a, end_ns=b, start_s=(a - g0) / 1e9)
        row.update(measure(a, b, tl, loads, stores))
        rows.append(row)
    res["cut"] = "nvtx"
    res["nvtx_phases"] = rows
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res.get(k) for k in ("config", "meta", "kernel_records", "copy_records", "gpu_span_s")},
                     indent=2))
    for r in rows:
        print(f"  {r['phase']:12s} time {r['time_ms']:10.1f} ms  busy {fmt(r['kernel_busy_share'], '.4f')}  "
              f"copy {r['copy_ms']:9.1f} ms  overlap {r['copy_overlap_ms']:9.1f} ms  copy-only {r['copy_only_ms']:9.1f} ms")
    if not rows:
        print(f"STOP: the export holds no NVTX range named {PHASE_RANGE}<phase>")
        raise SystemExit(6)


if __name__ == "__main__":
    main()
