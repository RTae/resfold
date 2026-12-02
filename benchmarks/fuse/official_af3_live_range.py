#!/usr/bin/env python3
"""Read official AF3's scheduled buffer lifetimes from an XLA memory plan.

The x axis is schedule position, not time; loop bodies appear once and reuse
their buffers. official_af3_timed_curve.py joins the same compile to a GPU
trace with every loop trip. Commands and required dump files: README.md.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

GIB = 2**30

TRUNK_OTHER = "trunk, other"      # trunk work outside the named modules, such as recycling

# the four rows of the PyTorch phase table, so the official numbers line up with them
TABLE_ROW = {
    "input preparation": "1 input preparation",
    "template module": "2 representation, the trunk",
    "MSA module": "2 representation, the trunk",
    "pairformer": "2 representation, the trunk",
    TRUNK_OTHER: "2 representation, the trunk",
    "diffusion module": "3 structure prediction",
    "confidence": "4 confidence",
}


def find(dump, suffix):
    hits = sorted(glob.glob(os.path.join(dump, f"*jit_apply_fn*{suffix}")))
    if not hits:
        raise SystemExit(f"no *jit_apply_fn*{suffix} in {dump}")
    return max(hits, key=os.path.getsize)


def band_of(op_name):
    """Map an op_name to one of the bands the PyTorch figures use.

    The harness wraps each phase in a jax.named_scope called af3_profile/<phase>. Inside the trunk
    the Haiku module names split it further into the same parts as the PyTorch phase hooks.
    """
    m = re.search(r"af3_profile/(trunk|diffusion|confidence|distogram)(/.*)?", op_name or "")
    if not m:
        return None
    phase, rest = m.group(1), m.group(2) or ""
    if phase == "diffusion":
        return "diffusion module"
    if phase in ("confidence", "distogram"):
        return "confidence"
    if "template_embedding" in rest:
        return "template module"
    if "msa_stack" in rest:
        return "MSA module"
    if "trunk_pairformer" in rest:
        return "pairformer"
    # the atom-level input embedding, which AF3 PyTorch runs inside its input embedder
    if "evoformer_conditioning" in rest or "_relative_encoding" in rest:
        return "input preparation"
    return TRUNK_OTHER


def module_of(op_name, depth=3):
    """A short module path below the phase scope, for naming what holds the peak."""
    m = re.search(r"af3_profile/(\w+)(/.*)?", op_name or "")
    if not m:
        return "(no phase scope)"
    parts = [p for p in (m.group(2) or "").split("/")
             if p and p not in ("while", "body", "cond", "closed_call")
             and not p.startswith(("jit(", "checkpoint", "remat", "vmap("))]
    return "/".join([m.group(1)] + parts[:depth])


def parse_live_range(path):
    seq, ranges, peak_live = {}, {}, {}
    max_pos = peak_pos = peak_bytes = None
    section = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("HloLiveRange"):
                max_pos = int(re.search(r"max (\d+)", s).group(1))
                continue
            if s == "InstructionSequence:":
                section = "seq"
                continue
            if s == "BufferLiveRange:":
                section = "buf"
                continue
            m = re.match(r"Live ranges at (\d+) \(peak\):", s)
            if m:
                section, peak_pos = "peak", int(m.group(1))
                continue
            m = re.match(r"Stack trace breakdown for peak usage: ([\d ]+) bytes", s)
            if m:
                peak_bytes = int(m.group(1).replace(" ", ""))
                section = None
                continue
            if section == "seq":
                m = re.match(r"(\d+):(\S+)$", s)
                if m:
                    seq[int(m.group(1))] = m.group(2)
            elif section == "buf":
                m = re.match(r"(\S+):(\d+)-(\d+)$", s)
                if m:
                    ranges[m.group(1)] = (int(m.group(2)), int(m.group(3)))
            elif section == "peak":
                m = re.match(r"(\S+): (\d+) bytes", s)
                if m:
                    peak_live[m.group(1)] = int(m.group(2))
    return dict(max_pos=max_pos, seq=seq, ranges=ranges, peak_pos=peak_pos,
                peak_bytes=peak_bytes, peak_live=peak_live)


def parse_buffer_assignment(path):
    """Size, allocation kind, and placement of every value, keyed as the live-range file names it.

    A loop-state value is printed with a " (phi)" tag, as in "while.308{3} (phi)". The tag is
    not part of the name the live-range file uses.
    """
    sizes, kinds, alloc_sizes, shape_text, place = {}, {}, defaultdict(int), {}, {}
    kind = alloc = None
    value = re.compile(r"\s*value: <\d+ (\S+)(?: \(phi\))? @\d+> "
                       r"\(size=(\d+),offset=(\d+)\): (\S+)")
    with open(path) as f:
        for line in f:
            m = re.match(r"allocation (\d+): size (\d+), ([a-z-]+)", line)
            if m:
                alloc, kind = int(m.group(1)), m.group(3)
                alloc_sizes[kind] += int(m.group(2))
                continue
            m = value.match(line)
            if m and kind:
                name = m.group(1)
                if "{" not in name:            # the live-range file writes a top-level index as {}
                    name += "{}"
                sizes[name], kinds[name] = int(m.group(2)), kind
                place[name] = (alloc, int(m.group(3)))
                shape_text[name] = re.sub(r"\{[\d,]*\}$", "", m.group(4))
    return sizes, kinds, dict(alloc_sizes), shape_text, place


DTYPE_BYTES = {"pred": 1, "s8": 1, "u8": 1, "s16": 2, "u16": 2, "f16": 2, "bf16": 2,
               "s32": 4, "u32": 4, "f32": 4, "s64": 8, "u64": 8, "f64": 8, "c64": 8,
               "c128": 16, "f8e4m3fn": 1, "f8e5m2": 1, "f8e4m3fnuz": 1, "f8e5m2fnuz": 1,
               "f8e4m3b11fnuz": 1, "token": 0}


def parse_shape(text, i=0):
    """Parse one HLO shape starting at text[i]. Returns (tree, next index).

    An array is ("array", bytes). A tuple is ("tuple", [children]).
    """
    if text[i] == "(":
        kids, i = [], i + 1
        while text[i] != ")":
            kid, i = parse_shape(text, i)
            kids.append(kid)
            while text[i] in ", ":
                i += 1
        return ("tuple", kids), i + 1
    m = re.compile(r"([a-z0-9]+)\[([^\]]*)\](\{[^}]*\})?").match(text, i)
    if not m:
        raise ValueError(f"cannot parse shape at {text[i:i + 40]!r}")
    n = 1
    for d in filter(None, m.group(2).split(",")):
        n *= int(d.replace("<=", ""))
    return ("array", n * DTYPE_BYTES.get(m.group(1), 4)), m.end()


def size_at(tree, index):
    """Bytes XLA assigns to one position in a shape tree.

    A tuple buffer holds a table of element pointers, 8 bytes each, which is what XLA
    counts for a tuple at its own index.
    """
    for k in index:
        tree = tree[1][k]
    return tree[1] if tree[0] == "array" else 8 * len(tree[1])


def parse_op_names(path):
    """The op_name and result shape of every instruction in the optimized module.

    Also the trip count of every while loop, keyed by the loop's op_name.
    """
    op, shapes, loops = {}, {}, []
    head = re.compile(r"^\s*(?:ROOT\s+)?%?([\w.\-]+) = ")
    with open(path) as f:
        for line in f:
            # a long tuple shape carries /*index=5*/ markers, which are not part of the shape
            line = re.sub(r"/\*.*?\*/", "", line)
            m = head.match(line)
            if not m:
                continue
            name = m.group(1)
            n = re.search(r'op_name="([^"]+)"', line)
            if n:
                op[name] = n.group(1)
            t = re.search(r'known_trip_count":\{"n":"(\d+)"', line)
            if t and " while(" in line:
                loops.append((op.get(name, ""), int(t.group(1))))
            try:
                shapes[name] = parse_shape(line, m.end())[0]
            except (ValueError, IndexError):
                pass
    return op, shapes, loops


def stack_loops(hlo_path, lr, op):
    """The schedule span of each trunk block stack: template module, MSA module, pairformer.

    Labels from op_name fail inside the trunk. JAX reuses the trace of a function it already
    traced with the same shapes, and the reused ops keep the scope of the first trace. The
    pairformer's triangle attention was first traced in the MSA stack, so its ops say msa_stack.
    The while instructions keep their own names, though. So a stack is found as a while loop, it
    is named by the nested loops it holds, and its body takes that name as a whole, the way a
    PyTorch hook covers everything inside one module call.
    """
    where, comp, whiles = {}, None, {}
    with open(hlo_path) as f:
        for line in f:
            head = re.match(r"^(?:ENTRY )?%?([\w.\-]+) \(", line)
            if head:
                comp = head.group(1)
                continue
            m = re.match(r"^\s+(?:ROOT )?%?([\w.\-]+) = ", line)
            if not m:
                continue
            where[m.group(1)] = comp
            w = re.search(r" while\(.*condition=%?([\w.\-]+), body=%?([\w.\-]+)", line)
            if w:
                whiles[m.group(1)] = (w.group(1), w.group(2))
    pos_of = {name: i for i, name in lr["seq"].items()}
    members = defaultdict(list)
    for name, c in where.items():
        if name in pos_of:
            members[c].append(pos_of[name])
    spans = []
    for name, (cond, body) in whiles.items():
        o = op.get(name, "")
        if name not in pos_of or "af3_profile/trunk/" not in o:
            continue
        inner = members[cond] + members[body]
        if not inner:
            continue
        lo, hi = min(inner), pos_of[name]
        nested = [op.get(n, "") for n in whiles if n != name and n in pos_of
                  and lo <= pos_of[n] < hi]
        if o.endswith("single_template_embedding/while"):
            band = "template module"
        elif o.endswith("evoformer/while") and any("/trunk_pairformer/" in x for x in nested):
            band = "pairformer"
        elif o.endswith("evoformer/while") and any("/msa_stack/" in x for x in nested):
            band = "MSA module"
        else:
            continue
        spans.append((band, lo, hi))
    spans.sort(key=lambda x: x[1])
    for (b1, lo1, hi1), (b2, lo2, hi2) in zip(spans, spans[1:]):
        if lo2 <= hi1:
            raise RuntimeError(f"stack loops overlap: {b1} {lo1}-{hi1} and {b2} {lo2}-{hi2}")
    found = {b for b, lo, hi in spans}
    want = {"template module", "MSA module", "pairformer"}
    if found != want:
        # Falling back to scope names would silently mislabel the trunk, so stop instead.
        raise RuntimeError(f"expected the three trunk block stacks, found {sorted(found)}")
    return spans


def outer_trips(loops, phase):
    """Trip count of the outermost loop of one phase, such as af3_profile/diffusion/while."""
    hits = [n for o, n in loops if o.endswith(f"af3_profile/{phase}/while")]
    return hits[0] if hits else None


def fill_sizes(names, sizes, shapes):
    """Give a size to every live-range name the buffer assignment does not list.

    A loop state or argument tuple shares memory with another value, so the buffer assignment
    lists it under that value's name. Its size still follows from its own shape.
    """
    filled = 0
    for name in names:
        if name in sizes:
            continue
        instr, _, idx = name.partition("{")
        tree = shapes.get(instr)
        if tree is None:
            continue
        index = [int(k) for k in idx.rstrip("}").split(",") if k.strip()]
        try:
            sizes[name] = size_at(tree, index)
            filled += 1
        except (IndexError, TypeError):
            pass
    return filled


def analyse(lr, sizes, kinds, op, place, stacks=()):
    """The live curve, counting every device byte once.

    XLA hands one buffer from value to value, for example into a while loop's state. The live
    ranges of such a pair meet at one shared position (HloLiveRange::NormalizeAliasedBuffers sets
    end1 = start2), so a plain sum over values counts those bytes twice there. The curve is
    therefore the union of occupied [offset, offset + size) in each allocation. The plain sum is
    kept as "naive", because XLA's own printed peak is that sum.
    """
    n = lr["max_pos"] + 1
    naive, params = [0] * (n + 1), [0] * (n + 1)
    missing = []
    starts, ends = defaultdict(list), defaultdict(list)
    for name, (s, e) in lr["ranges"].items():
        size = sizes.get(name)
        if size is None:
            missing.append(name)
            continue
        # a difference array, so 3,000 ranges cost one pass rather than one per position
        naive[s] += size
        naive[e + 1] -= size
        if kinds.get(name) in ("parameter", "constant"):
            params[s] += size
            params[e + 1] -= size
        starts[s].append(name)
        ends[e + 1].append(name)
    for i in range(1, n):
        naive[i] += naive[i - 1]
        params[i] += params[i - 1]
    naive, params = naive[:n], params[:n]

    active = defaultdict(dict)                 # allocation -> {value: (offset, size)}
    union_of = {}                              # allocation -> occupied bytes, cached
    total, double = [0] * n, 0
    for i in range(n):
        touched = set()
        for name in ends.get(i, ()):
            a = place.get(name, ("unplaced", name))[0]
            active[a].pop(name, None)
            touched.add(a)
        for name in starts.get(i, ()):
            a, off = place.get(name, (("unplaced", name), 0))
            active[a][name] = (off, sizes[name])
            touched.add(a)
        for a in touched:
            spans = sorted(active[a].values())
            occupied, hi = 0, -1
            for off, size in spans:
                lo2, hi2 = max(off, hi), off + size
                if hi2 > lo2:
                    occupied += hi2 - lo2
                hi = max(hi, hi2)
            union_of[a] = occupied
        total[i] = sum(union_of.values())
        double = max(double, naive[i] - total[i])

    # One band per position, from the instruction scheduled there. Instructions with no phase
    # scope, such as get-tuple-element, take the band of the nearest labelled instruction before.
    direct = [band_of(op.get(lr["seq"].get(i, ""))) for i in range(n)]
    labelled = sum(b is not None for b in direct)
    for band, lo, hi in stacks:
        for i in range(lo, hi + 1):
            direct[i] = band
    bands, last = [], None
    for b in direct:
        last = b or last
        bands.append(last)
    first = next((b for b in bands if b), TRUNK_OTHER)
    bands = [b or first for b in bands]
    return dict(n=n, total=total, naive=naive, params=params, bands=bands, labelled=labelled,
                missing=missing, largest_double_count=double)


def xla_peak_moment(lr, sizes, shapes):
    """The peak position as XLA's HloLiveRange::ComputePeakMemoryMoment picks it.

    XLA sorts (time, is_end, value) events with each end placed at end + 1, so at one time the
    starts are added before the ends are removed, and it records the peak after every event. A
    position can therefore win on a transient that holds the values ending just before it and
    the values starting at it together. That is why XLA prints 1618 on the N=32 module, where
    the settled maximum is 1617. XLA also sizes a value by its instruction's whole shape, which
    this copies, though at N=32 the event order alone moves the position. XLA then lists the
    values live at that position at their true size, and the parser must match that list.
    """
    events = []
    for name, (s, e) in lr["ranges"].items():
        tree = shapes.get(name.split("{")[0])
        size = size_at(tree, []) if tree is not None else sizes.get(name, 0)
        events += [(s, False, size), (e + 1, True, size)]
    events.sort()
    use = best = 0
    moment = None
    for t, is_end, size in events:
        use += -size if is_end else size
        if use > best:
            best, moment = use, t
    return moment


def loop_body(lr, op, phase):
    """First and last schedule position of one phase's outer while loop, condition included.

    The flattened schedule places the loop's condition and body before the while instruction.
    Work outside that span runs once. Work inside it runs once per trip.
    """
    inside = [i for i, name in lr["seq"].items()
              if f"af3_profile/{phase}/while/" in op.get(name, "")]
    closing = [i for i, name in lr["seq"].items()
               if re.fullmatch(r"while\.\d+", name)
               and op.get(name, "").endswith(f"af3_profile/{phase}/while")]
    if not inside or not closing:
        return None
    return (min(inside), max(closing))


def transition_starts(lr, op, body, count):
    """Where each unrolled sampling transition's atom encoder begins.

    The unrolled transitions share their op_names, so they are told apart by the while loops
    that close each part. Transition k's atom encoder runs after decoder k-1's loop closes and
    up to encoder k's loop instruction. The mark is its first instruction in that window.
    """
    if not body or not count:
        return []
    def closers(part):
        return sorted(i for i, name in lr["seq"].items()
                      if body[0] <= i <= body[1] and re.fullmatch(r"while\.\d+", name)
                      and op.get(name, "").endswith(f"vmap(diffusion_head)/{part}/while"))
    enc = closers("diffusion_atom_transformer_encoder")
    dec = closers("diffusion_atom_transformer_decoder")
    if len(enc) != count or len(dec) != count:
        return []
    marks = []
    for k, e in enumerate(enc):
        lo = dec[k - 1] if k else body[0]
        hits = [i for i, name in lr["seq"].items() if lo < i <= e
                and "vmap(diffusion_head)/diffusion_atom_transformer_encoder" in op.get(name, "")]
        marks.append(min(hits) if hits else e)
    return marks


def attribute_peak(lr, sizes, kinds, op, pos, shape_text=None):
    """Every buffer live at the peak, grouped by the phase of the instruction that made it."""
    by_band, by_module, buffers = defaultdict(int), defaultdict(int), []
    for name, (s, e) in lr["ranges"].items():
        if not (s <= pos <= e) or name not in sizes:
            continue
        size, instr = sizes[name], name.split("{")[0]
        if kinds.get(name) in ("parameter", "constant"):
            band = module = "parameters, resident whole run"
        else:
            band = band_of(op.get(instr)) or "(no phase scope)"
            module = module_of(op.get(instr))
        by_band[band] += size
        by_module[module] += size
        buffers.append(dict(buffer=name, bytes=size, kind=kinds.get(name), band=band,
                            module=module, shape=(shape_text or {}).get(name, ""),
                            live=[s, e], op_name=op.get(instr, "")))
    buffers.sort(key=lambda b: -b["bytes"])
    return dict(by_band=dict(sorted(by_band.items(), key=lambda kv: -kv[1])),
                by_module=dict(sorted(by_module.items(), key=lambda kv: -kv[1])),
                buffers=buffers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dump", required=True, help="the --xla_dump_to directory")
    p.add_argument("--full-json", help="the harness result, for the run configuration")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default="official_af3")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    lr = parse_live_range(find(a.dump, "after_optimizations-live-range.txt"))
    sizes, kinds, alloc, shape_text, place = parse_buffer_assignment(
        find(a.dump, "after_optimizations-buffer-assignment.txt"))
    op, shapes, loops = parse_op_names(find(a.dump, "gpu_after_optimizations.txt"))
    filled = fill_sizes(lr["ranges"], sizes, shapes)
    meta = {}
    if a.full_json:
        with open(a.full_json) as f:
            meta = json.load(f)
    # A loop body appears once in the schedule. The sampler scan is unrolled
    # (diffusion_head.py:376, unroll=4), so one diffusion body holds several transitions.
    meta["trunk_trips"] = outer_trips(loops, "trunk")
    meta["diffusion_trips"] = outer_trips(loops, "diffusion")
    steps, trips = meta.get("diffusion_steps"), meta["diffusion_trips"]
    meta["transitions_per_body"] = steps // trips if steps and trips else None
    meta["trunk_body"] = loop_body(lr, op, "trunk")
    meta["diffusion_body"] = loop_body(lr, op, "diffusion")
    meta["transition_marks"] = transition_starts(lr, op, meta["diffusion_body"],
                                                 meta["transitions_per_body"])
    fp = (meta.get("compiler_memory") or {}).get("estimated_peak_bytes")
    meta["device_footprint_bytes"] = fp
    stacks = stack_loops(find(a.dump, "gpu_after_optimizations.txt"), lr, op)
    res = analyse(lr, sizes, kinds, op, place, stacks)

    peak_pos = max(range(res["n"]), key=lambda i: res["total"][i])
    peak_bytes = res["total"][peak_pos]
    # XLA reports its own peak. The parser is right only if it lands on the same byte count at
    # that position, and if XLA's own rule for choosing the position gives the same position.
    xla_list = sum(lr["peak_live"].values())
    moment = xla_peak_moment(lr, sizes, shapes)
    checks = dict(
        xla_peak_position=lr["peak_pos"], our_peak_position=peak_pos,
        xla_rule_reproduced_position=moment,
        xla_rule_reproduced=(moment == lr["peak_pos"]),
        xla_peak_bytes=lr["peak_bytes"], our_peak_bytes=peak_bytes,
        our_bytes_at_xla_peak=res["naive"][lr["peak_pos"]] if lr["peak_pos"] is not None else None,
        xla_peak_list_bytes=xla_list,
        bytes_match=(res["naive"][lr["peak_pos"]] == lr["peak_bytes"]
                     if lr["peak_pos"] is not None else None),
        naive_peak_bytes=max(res["naive"]),
        largest_double_count_bytes=res["largest_double_count"],
        values_without_placement=sum(1 for k in lr["ranges"] if k not in place),
        ranges_without_size=len(res["missing"]),
        sizes_from_shape=filled,
        positions_labelled_directly=res["labelled"], positions=res["n"],
    )
    peak_band = res["bands"][peak_pos]
    meta["peak_what"] = module_of(op.get(lr["seq"].get(peak_pos, ""), ""), depth=1)

    band_peak = {}
    for i, b in enumerate(res["bands"]):
        if res["total"][i] > band_peak.get(b, (-1, -1))[1]:
            band_peak[b] = (i, res["total"][i])
    row_peak = {}
    for b, (i, v) in band_peak.items():
        r = TABLE_ROW.get(b, b)
        if v > row_peak.get(r, (-1, -1))[1]:
            row_peak[r] = (i, v)

    attr = attribute_peak(lr, sizes, kinds, op, peak_pos, shape_text)
    # what holds each phase's own maximum, the counterpart of the PyTorch per-phase attribution
    band_detail = {}
    for b, (i, v) in band_peak.items():
        at = attribute_peak(lr, sizes, kinds, op, i, shape_text)
        band_detail[b] = dict(
            position=i, gib=round(v / GIB, 4), instruction=lr["seq"].get(i),
            by_band_gib={k: round(x / GIB, 4) for k, x in at["by_band"].items()},
            largest=[x for x in at["buffers"] if x["kind"] not in ("parameter", "constant")][:8])
    summary = dict(
        config={k: meta.get(k) for k in ("seq_len", "trunk_passes", "diffusion_steps",
                                         "samples", "feature_profile", "flash_attention",
                                         "af3_revision", "jax_version", "trunk_trips",
                                         "diffusion_trips", "transitions_per_body")},
        loop_trips=[dict(op_name=o.split("af3_profile/")[-1], trips=n) for o, n in loops],
        compiler_memory=meta.get("compiler_memory"),
        allocation_bytes_by_kind=alloc,
        checks=checks,
        peak=dict(position=peak_pos, bytes=peak_bytes, gib=round(peak_bytes / GIB, 4),
                  band=peak_band, instruction=lr["seq"].get(peak_pos),
                  op_name=op.get(lr["seq"].get(peak_pos, ""), "")),
        parameter_bytes_at_peak=res["params"][peak_pos],
        phase_table_gib={r: round(v / GIB, 4) for r, (i, v) in sorted(row_peak.items())},
        band_peak_gib={b: round(v / GIB, 4) for b, (i, v) in
                       sorted(band_peak.items(), key=lambda kv: -kv[1][1])},
        peak_by_band_gib={k: round(v / GIB, 4) for k, v in attr["by_band"].items()},
        peak_by_module_gib={k: round(v / GIB, 4) for k, v in list(attr["by_module"].items())[:15]},
        largest_buffers_at_peak=attr["buffers"][:25],
        loops=dict(trunk_body=meta.get("trunk_body"), diffusion_body=meta.get("diffusion_body"),
                   transition_starts=meta.get("transition_marks"),
                   trunk_stacks=[list(x) for x in stacks]),
        device_footprint_bytes=meta.get("device_footprint_bytes"),
        phase_peak_detail=band_detail,
    )
    json_path = os.path.join(a.out_dir, f"live_range_{a.tag}.json")
    csv_path = os.path.join(a.out_dir, f"live_range_{a.tag}.csv")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "instruction", "band", "live_bytes", "parameter_bytes"])
        for i in range(res["n"]):
            w.writerow([i, lr["seq"].get(i, ""), res["bands"][i], res["total"][i],
                        res["params"][i]])

    print(f"positions              : {res['n']}  ({res['labelled']} labelled directly)")
    print(f"trunk stack loops      : {stacks}")
    print(f"ranges without a size  : {len(res['missing'])}")
    print(f"XLA peak               : position {lr['peak_pos']}, {lr['peak_bytes']} bytes")
    print(f"parser at that position: {checks['our_bytes_at_xla_peak']} bytes  "
          f"-> {'MATCH' if checks['bytes_match'] else 'MISMATCH'}")
    print(f"double count removed   : up to {res['largest_double_count'] / GIB:.4f} GiB at one "
          f"position; naive peak {max(res['naive']) / GIB:.4f} GiB")
    print(f"XLA's position rule    : position {moment}  "
          f"-> {'REPRODUCED' if checks['xla_rule_reproduced'] else 'NOT REPRODUCED'}")
    print(f"parser peak            : position {peak_pos}, {peak_bytes} bytes "
          f"({peak_bytes / GIB:.4f} GiB), during {peak_band}")
    print(f"arguments at the peak  : {res['params'][peak_pos] / GIB:.4f} GiB "
          f"(parameters and input features)")
    print("phase table (GiB)      :")
    for r, (i, v) in sorted(row_peak.items()):
        print(f"    {r:32s} {v / GIB:9.4f}  at position {i}")
    print("live at the peak, by the phase that made each buffer (GiB):")
    for k, v in attr["by_band"].items():
        print(f"    {k:34s} {v / GIB:9.4f}")


if __name__ == "__main__":
    main()
