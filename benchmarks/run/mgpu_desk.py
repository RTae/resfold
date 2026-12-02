"""Estimate multi-GPU efficiency from measured compute, operation splits and link rates.

The desk retains report, payload and wire byte counts and the per-operation/per-block overlap models.
Rank compute scales with N**2.86; off-grid link sizes interpolate between measured log2 neighbours.
Every input identifies its source. Report-only and absent-profile stand-ins remain explicitly labelled.

See README.md for supplied datasets, profile selection and optional cell output.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SF_FIG = REPO / "benchmarks" / "figures" / "data" / "streamfold"
PROF_FIG = REPO / "benchmarks" / "figures" / "data" / "profiling"
GATE_FIG = REPO / "benchmarks" / "figures" / "data" / "multigpu-pcie"
BLOCKS = 144            # 48 pairformer blocks x 3 trunk passes
EXPONENT = 2.86         # the block time's growth with N (the gate's Formulas)
PAIR = 128 * 2          # bytes of one pair entry: 128 channels of bf16
COUNTS = {   # bytes per rank per block over f: (total, triangle multiplications, transposes) as functions of P
    "report": (lambda p: 2 + 3 / p + 1 / 16, lambda p: 2 + 1 / p, lambda p: 2 / p),
    "payload": (lambda p: 2 + 4 / p + 1 / 16, lambda p: 2 + 2 / p, lambda p: 2 / p),
    "wire": (lambda p: 4 + 4 / p + 1 / 16, lambda p: 4 + 2 / p, lambda p: 2 / p),
}
M_ONE, M_TWO, M_GEN2 = 1.0489, 1.098, 1.039   # one A100 floor, two A100 floors, two H100 floors
L_RANGE = (2176, 2560)        # P13's range of L
REPORT_RATES = (10.6, 13.2)   # octave: Fold-CP's pattern and one ring step (04-nccl-a2a-vs-ring.md lines 81 and 96)
GEN2_RATES = (5.0, 7.2)       # the gen-2 H100 pair (P2)
DRIFT = 0.02                  # stop rule 7
V_RANGE = (0.22, 0.77)        # decision rules, step 1
KIT_CARD, KIT_LENGTH = "NVIDIA_H100_PCIe", 4096   # B3's card and length (the gate's Settings)
KIT_TM, KIT_ATT = ("trimul_out", "trimul_in"), ("triatt_start", "triatt_end")
KIT_BLOCK_OPS = KIT_TM + KIT_ATT + ("pair_transition", "single_attention", "single_transition")   # kit_hook/kit_op_profile.py:15-24
SCAN = [x / 20 for x in range(20, 2001)]   # octave rates of the least-rate lookup: 1 to 100 GB/s in steps of 0.05


# ---- inputs ----------------------------------------------------------------------------------------------------------

def csv_line(path, line):
    """The row at a 1-based line of a CSV file whose line 1 is the header."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[line - 2]


def inputs():
    """StreamFold's H100 block at 4096 tokens, the A100 factor, and the four splits, each with its source."""
    h100 = csv_line(SF_FIG / "timing_of_record_h100.csv", 10)
    a100 = csv_line(SF_FIG / "timing_of_record_a100.csv", 9)
    assert h100["configuration"] == a100["configuration"] == "S-recompute-offload-pair-diffusion"
    assert int(h100["tokens"]) == int(a100["N"]) == 4096
    trunk_h100, trunk_a100 = float(h100["trunk_s"]), float(a100["trunk s"])
    out = {"B4096": trunk_h100 / BLOCKS, "c": trunk_a100 / trunk_h100,
           "sources": {"B4096": f"timing_of_record_h100.csv:10 over {BLOCKS} blocks", "c": "timing_of_record_a100.csv:9 over :10 of H100"}}
    splits = {}
    for name, fname in (("AF3 PyTorch", "roofline_mfu_af3.csv"), ("MegaFold", "roofline_mfu_evo-triton_fusion-on.csv"),
                        ("official AF3", "roofline_mfu_official_af3.csv")):
        with open(PROF_FIG / fname, newline="") as f:
            ms = {r["op"]: float(r["ms"]) for r in csv.DictReader(f) if r["N"] == "1024"}
        block = ms["pairformer_block"]
        a, att = 2 * ms["triangle_mult_outgoing"] / block, 2 * ms["triangle_attn_starting"] / block
        splits[name] = (a, att, 1 - a - att, f"{fname}, N=1024")
    ops = {}
    for k in range(2, 11):
        r = csv_line(SF_FIG / "trunk_operation_times_h100.csv", k)
        ops[r["operation"]] = float(r["value"])
    whole = ops.pop("whole iteration")
    a = (ops["trimul out"] + ops["trimul in"]) / whole
    att = (ops["attn start"] + ops["attn end"]) / whole
    rest = sum(v for k, v in ops.items() if k not in ("trimul out", "trimul in", "attn start", "attn end")) / whole
    splits["StreamFold"] = (a, att, rest, "trunk_operation_times_h100.csv:2-10")
    out["splits"] = splits
    out["h_split"] = "StreamFold"
    return out


def kit_compute(path, card=KIT_CARD, length=KIT_LENGTH):
    """The kit's block and its split from a profile on ``card`` at ``length`` tokens: the warm medians of the hooked
    items. The block is the trunk span (the first pairformer block to the last, kit_hook/kit_op_profile.py:86) over the blocks of
    an item. ``B4096`` scales it to 4096 tokens by N^2.86, so that ``block_time(length)`` gives the measured block back.
    An item enters when it fit or when it failed after its trunk span closed (``after_trunk=1``, decision 273): its trunk
    rows stand. An item that failed before stays out. A file without the ``status`` column (collected before
    kit_collect.py wrote it) counts every item as fit, and ``no_status`` says so. None when the file holds no such item."""
    if not Path(path).exists():
        return None
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        no_status = "status" not in (reader.fieldnames or ())
        rows = [r for r in reader if r["card"] == card and int(r["length"]) == length
                and r["cold_warm"] == "warm" and r["hooks"] == "1"]
    failed = {r["item"]: r.get("failure_class") or "?" for r in rows if not no_status and r["status"] != "fit"}
    dropped = sorted({r["item"] for r in rows if r["item"] in failed and r.get("after_trunk") != "1"})
    rows = [r for r in rows if r["item"] not in dropped]
    by_op = {}
    for r in rows:
        by_op.setdefault(r["op"], []).append(r)
    if not all(op in by_op for op in ("trunk", *KIT_BLOCK_OPS)):
        return None
    med = {op: statistics.median(float(r["summed_ms"]) for r in by_op[op]) for op in ("trunk", *KIT_BLOCK_OPS)}
    blocks = {int(r["blocks"]) for r in by_op[KIT_TM[0]]}
    assert len(blocks) == 1, f"items with {sorted(blocks)} blocks in {path}"
    ops = sum(med[op] for op in KIT_BLOCK_OPS)
    a, att = sum(med[op] for op in KIT_TM) / ops, sum(med[op] for op in KIT_ATT) / ops
    items = len(by_op["trunk"])
    block = med["trunk"] / 1000 / blocks.pop()
    taken = sorted({r["item"] for r in rows})
    return {"B4096": block / (length / 4096) ** EXPONENT, "block": block, "card": card, "length": length,
            "items": items, "split": (a, att, 1 - a - att, f"{Path(path).name}, warm medians of {items} items"),
            "taken": taken, "failed_after_trunk": {i: failed[i] for i in taken if i in failed},
            "dropped": {i: failed[i] for i in dropped}, "no_status": no_status}


def kit_inputs(sf, kit, path):
    """The desk's inputs with the kit's compute: its block and its one split. A profile on the H100 takes StreamFold's
    A100 factor. A profile on another card, the A100 at L, enters directly: c = 1 (the gate's Formulas)."""
    span = f"{path}, warm median of {kit['items']} items' trunk span over its blocks"
    if kit["card"] == KIT_CARD:
        c, c_src = sf["c"], f"{sf['sources']['c']}, StreamFold's: the kit's waits for O2 or S5a"
    else:
        c, c_src = 1.0, f"1, the profile's own card {kit['card']}"
    if kit["length"] != 4096:
        span += f", {kit['block']:.4f} s at {kit['length']} tokens scaled by N^{EXPONENT}"
    return {"B4096": kit["B4096"], "c": c, "splits": {"kit": kit["split"]}, "h_split": "kit",
            "sources": {"B4096": span, "c": c_src}}


# ---- the formulas ----------------------------------------------------------------------------------------------------

def grid_bytes(n):
    return n * n * PAIR


def exchange(n, p, count):
    """(total, triangle multiplications, transposes) bytes per rank per block."""
    f = (p - 1) / p * grid_bytes(n)
    return tuple(f * term(p) for term in COUNTS[count])


def block_time(n, b4096, slow=1.0):
    """The H100 block time at n tokens, scaled from 4096 by N^2.86; ``slow`` scales a kit slower than StreamFold."""
    return slow * b4096 * (n / 4096) ** EXPONENT


def per_operation(C, split, x_tm, x_tr, serial=False):
    a, att, rest = split[:3]
    second = (att / 2) * C + x_tr if serial else max((att / 2) * C, x_tr)
    return max(a * C, x_tm) + (att / 2) * C + second + rest * C


def forms(n, p, c, rate_gbs, count, splits, b4096, slow=1.0):
    """{"block": e of the per-block form, "op": {(split, variant): e of the per-operation form}} at one rate."""
    C = c * block_time(n, b4096, slow) / p
    total, tm, tr = (b / (rate_gbs * 1e9) for b in exchange(n, p, count))
    ops = {(name, variant): C / per_operation(C, s, tm, tr, variant == "serial")
           for name, s in splits.items() for variant in ("overlapped", "serial")}
    return {"block": C / max(C, total), "op": ops}


def threshold(n, p, c, count, h, b4096):
    """GB/s above which the multiplications' exchange hides behind h of the block."""
    C = c * block_time(n, b4096) / p
    return exchange(n, p, count)[1] / (h * C) / 1e9


def band(values):
    values = list(values)
    return min(values), max(values)


def e4_cells(inp, lengths, rates, count="wire", slow=1.0, rates2=None):
    """The step-3 cells of e(4) and e(4|2) on octave (the A100 factor) over the lengths and rates. rates2 gives P=2 its
    own rate (octave's two transports); by default P=2 runs at the P=4 rate."""
    rows = []
    for n in lengths:
        for k, r4 in enumerate(rates):
            r2 = (rates2 or rates)[k]
            f4 = forms(n, 4, inp["c"], r4, count, inp["splits"], inp["B4096"], slow)
            f2 = forms(n, 2, inp["c"], r2, count, inp["splits"], inp["B4096"], slow)
            op_max = max(f4["op"].values())
            rows.append(dict(n=n, rate4=r4, rate2=r2, e4_block=f4["block"], e4_op=band(f4["op"].values()),
                             ratio=f4["block"] / op_max, e42_block=f4["block"] / f2["block"],
                             e42_op=band(f4["op"][key] / f2["op"][key] for key in f4["op"])))
    return rows


def gen2_cells(inp, rates, count="wire"):
    """The gen-2 H100 pair at 4096 tokens: the speed against the gen-5 card alone (P x e, per-operation form and
    per-block form) and the ratio of the forms, at each rate."""
    rows = []
    for r in rates:
        f = forms(4096, 2, 1.0, r, count, inp["splits"], inp["B4096"])
        rows.append(dict(rate=r, speed=band(2 * e for e in f["op"].values()), speed_block=2 * f["block"],
                         ratio=f["block"] / max(f["op"].values())))
    return rows


def least_rate(inp, n, m, count="wire"):
    """The least octave P=4 rate of SCAN at which e_blk / e_op,max >= m at L = n, or None."""
    return next((r for r in SCAN if e4_cells(inp, (n,), (r,), count)[0]["ratio"] >= m), None)


# ---- the measured inputs ---------------------------------------------------------------------------------------------

RATE_COLUMNS = ("busbw_gbps", "busbw_lo_gbps", "busbw_hi_gbps")   # the median, 75th- and 25th-percentile-time busbw


def rate_at(rows, size, columns=RATE_COLUMNS):
    """busbw (median, lo, hi) at ``size`` bytes from rows of one group, arm and operation, interpolated in log2(size)
    between the measured neighbours when the size is off the grid; None outside the measured sizes. ``columns`` names
    the three columns to read, such as the median, minimum and maximum for a figure's whiskers."""
    pts = sorted((int(r["message_bytes"]), *(float(r[c]) for c in columns)) for r in rows)
    for s, *v in pts:
        if s == size:
            return tuple(v)
    below = [p for p in pts if p[0] < size]
    above = [p for p in pts if p[0] > size]
    if not below or not above:
        return None
    (s0, *v0), (s1, *v1) = below[-1], above[0]
    t = (math.log2(size) - math.log2(s0)) / (math.log2(s1) - math.log2(s0))
    return tuple(x0 + t * (x1 - x0) for x0, x1 in zip(v0, v1))


def nccl_rows(path, cluster, pair, arm, operation="sendrecv"):
    """The rows of one group, arm and operation. A row whose busy sample fell below the link (``link_ok=no``,
    nccl_collect.py) is no record (stop rule 3): it is dropped and printed with its job."""
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r["cluster"], r["pair"], r["arm"], r["operation"]) ==
                (cluster, pair, arm, operation)]
    for r in rows:
        if r.get("link_ok") == "no":
            show(f"  dropped: {cluster} {pair} arm {arm} {operation} at {r['message_bytes']} bytes, job "
                 f"{r.get('job') or '?'}: link_ok=no ({r.get('link_detail') or 'no detail'})")
    return [r for r in rows if r.get("link_ok") != "no"]


def transport_rule(path, size):
    """Octave's transport rule (1), (2) or (3) from the four-rank send/recv rows at ``size`` bytes."""
    a, b = nccl_rows(path, "ja", "four", "A"), nccl_rows(path, "ja", "four", "B")
    if not a:
        return None, "no octave row in the data file"
    transport = {r["transport"] for r in a}
    if "P2P" in "+".join(transport):
        return 3, f"arm A logs {'+'.join(sorted(transport))}: compare arm C with arm A"
    ra, rb = rate_at(a, size), rate_at(b, size) if b else None
    if ra is None or rb is None:
        return None, f"no arm A and arm B rate at {size} bytes"
    if rb[1] > ra[2]:
        return 1, f"arm A logs SHM; arm B {rb[0]:.2f} GB/s beyond arm A {ra[0]:.2f} (B's 75th-percentile rate " \
                  f"{rb[1]:.2f} above A's 25th {ra[2]:.2f}): the default transport is an artifact"
    return 2, f"arm A logs SHM; arm B {rb[0]:.2f} GB/s is not beyond arm A {ra[0]:.2f}: the path through the CPU limits"


def arm_b_cells(inp, path, lengths, rates2, count="wire"):
    """The e(4) and e(4|2) cells at octave's four-rank arm-B rate at the ring step of each L, P=2 at ``rates2[n]`` (the
    arm-A rates of the main cells, or None for the P=4 rate). They print beside rule (a2) and do not decide it."""
    b = nccl_rows(path, "ja", "four", "B")
    rows = []
    for n in lengths:
        rb = rate_at(b, 512 * n * PAIR) if b else None
        if rb:
            rows += e4_cells(inp, (n,), (rb[0],), count, rates2=rates2[n])
    return rows


# ---- the cells file -------------------------------------------------------------------------------------------------

CELL_COLUMNS = ["section", "n", "p", "profile", "count", "rate_gbs", "rate_source", "form", "variant", "e", "speed",
                "block_s"]
FRONTIER = [2 ** (k / 8) for k in range(0, 65)]   # P=2 rates of the frontier: 1 to 256 GB/s, eight steps per octave


def num(x, fmt):
    return "" if x is None else format(x, fmt)


def cell(section, n, p, profile, count, rate, source, form, variant="", e=None, speed=None, block=None):
    return dict(section=section, n=n, p=p, profile=profile, count=count, rate_gbs=num(rate, ".4f"), rate_source=source,
                form=form, variant=variant, e=num(e, ".6f"), speed=num(speed, ".6f"), block_s=num(block, ".6f"))


def form_cells(section, inp, n, p, rate, count, profile, source, c=None):
    """One row per form at P ranks: the per-block form, then the per-operation form for each split and variant. ``e``
    is C/T, ``speed`` one card's block over the P ranks' (P x e), ``block_s`` T, the block time at P. ``c`` is the
    A100 factor of ``inp`` unless given: 1 for the H100 sections."""
    c = inp["c"] if c is None else c
    f = forms(n, p, c, rate, count, inp["splits"], inp["B4096"])
    C = c * block_time(n, inp["B4096"]) / p
    rows = [cell(section, n, p, profile, count, rate, source, "block", "", f["block"], p * f["block"], C / f["block"])]
    rows += [cell(section, n, p, profile, count, rate, source, "operation", f"{k[0]} {k[1]}", e, p * e, C / e)
             for k, e in f["op"].items()]
    return rows


def ratio_cells(inp, n, rate4, rate2, count, profile, source):
    """e(4|2) = e(4)/e(2) per form, and per split and variant for the per-operation form (``band`` runs over these)."""
    f4 = forms(n, 4, inp["c"], rate4, count, inp["splits"], inp["B4096"])
    f2 = forms(n, 2, inp["c"], rate2, count, inp["splits"], inp["B4096"])
    rows = [cell("e_at_L", n, "4|2", profile, count, rate4, source, "block", "", f4["block"] / f2["block"])]
    rows += [cell("e_at_L", n, "4|2", profile, count, rate4, source, "operation", f"{k[0]} {k[1]}",
                  f4["op"][k] / f2["op"][k]) for k in f4["op"]]
    return rows


def parity_rate(inp, key=None, n=4096, p=2, count="wire"):
    """The rate at which P H100 cards run as fast as one (speed 1, e = 1/P): the per-block form, or the per-operation
    form of one (split, variant). Bisection in the log of the rate."""
    def speed(r):
        f = forms(n, p, 1.0, r, count, inp["splits"], inp["B4096"])
        return p * (f["block"] if key is None else f["op"][key])
    lo, hi = 1e-3, 1e4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if speed(mid) >= 1 else (mid, hi)
    return hi


def write_cells(path, rows):
    """Replace this call's profile in ``path`` and keep the other profiles' rows, sorted by profile (a stable sort), so
    the calls give the same file in either order."""
    profiles = {r["profile"] for r in rows}
    keep = []
    if Path(path).exists():
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != CELL_COLUMNS:
                raise SystemExit(f"{path}: columns {reader.fieldnames}, not {CELL_COLUMNS}")
            keep = [r for r in reader if r["profile"] not in profiles]
    out = sorted(keep + [{k: str(v) for k, v in r.items()} for r in rows], key=lambda r: r["profile"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, CELL_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    show(f"\n== cells: {len(rows)} rows of {', '.join(sorted(profiles))} written to {path} ({len(keep)} rows of other "
         "profiles kept)")


# ---- printing --------------------------------------------------------------------------------------------------------

def show(text):
    print(text)


# ---- the channel switch on eight cards -------------------------------------------------------------------------------
#
# ``--channel-switch`` prints a desk estimate of a whole run at 8192 tokens on octave's eight A100 cards, and nothing else:
# a split of each triangle multiplication by its channels, against one card and against the 1D row split. Nothing has run
# it, so its byte count is the access floor, three all-to-alls per multiplication.

SWITCH_N, SWITCH_P = 8192, 8   # at this length the switch's message per peer is the eight-card probe's 268,435,456 B
SWITCH_BAR = 0.27              # the research's bar: a run without 27.0% of its time is 1.37 times as fast
SWITCH_RECORD = 60             # line of timing_of_record_a100.csv: StreamFold at 6400 tokens, 1 trunk pass, 200 steps
SWITCH_TRACE = range(3, 8)     # lines of offload_trace_layer_h100.csv: the five passes of one layer at 8192 tokens
SWITCH_KIT = ("NVIDIA_A100-PCIE-40GB", 2944)   # the kit's A100 profile
# Three readings of a ring step on the same links. Shift +1 runs send/recv's pattern (nccl_probe.py:102-104,326-334), and
# shift +7 runs it in the other direction. The comparator takes the first: its runs spread less than send/recv's, and it
# does not favor the switch. One launch's spread of about 10% leaves no reading sure, so each one prints.
SWITCH_RINGS = (("shift", "+1"), ("sendrecv", ""), ("shift", "+7"))


def switch_compute(kit_profile=None):
    """One A100 at SWITCH_N tokens: the block by N^2.86, its split (the multiplications, the starting attention, the
    ending attention, the rest) and the part of the run outside the trunk by N^2. StreamFold's compute takes its A100
    record and the H100 trace's split, as no A100 trace exists. With ``kit_profile``, the kit's A100 profile gives the
    block and the split, and the part outside the trunk stays StreamFold's."""
    rec = csv_line(SF_FIG / "timing_of_record_a100.csv", SWITCH_RECORD)
    assert (rec["configuration"], rec["N"], rec["trunk passes"], rec["steps"], rec["samples"]) == \
        ("S-recompute-offload-pair-diffusion", "6400", "1", "200", "1")
    outside = (float(rec["whole run s"]) - float(rec["trunk s"])) * (SWITCH_N / 6400) ** 2
    if kit_profile:
        kit = kit_compute(kit_profile, *SWITCH_KIT)
        block = kit["block"] * (SWITCH_N / SWITCH_KIT[1]) ** EXPONENT
        a, att, rest = kit["split"][:3]
        return {"block": block, "split": (a, att / 2, att / 2, rest), "outside": outside}
    ms = {r["pass_id"]: float(r["kernel_ms_median"])
          for r in (csv_line(SF_FIG / "offload_trace_layer_h100.csv", k) for k in SWITCH_TRACE)}
    total = sum(ms.values())
    return {"block": float(rec["trunk s"]) / 48 * (SWITCH_N / 6400) ** EXPONENT, "outside": outside,
            "split": ((ms["R"] + ms["U_in"] + ms["U_out"]) / total, ms["U_a1"] / total, ms["U_a2"] / total, 0.0)}


def switch_block(t_tm, compute, ring, a2a):
    """A block's seconds per GPU from ``t_tm``, the seconds of both multiplications. Each transpose hides behind its own
    attention, and the bias gathers add to the block."""
    f = (SWITCH_P - 1) / SWITCH_P * grid_bytes(SWITCH_N)
    C = compute["block"] / SWITCH_P
    _, start, end, rest = compute["split"]
    half = f / SWITCH_P / (a2a * 1e9)
    return t_tm + max(start * C, half) + max(end * C, half) + rest * C + f / 16 / (ring * 1e9)


def switch_run(t_tm, compute, ring, a2a, split_outside=True):
    """A whole run's seconds: 144 blocks, then the part outside the trunk, split ideally over the cards or on one card."""
    outside = compute["outside"] / SWITCH_P if split_outside else compute["outside"]
    return BLOCKS * switch_block(t_tm, compute, ring, a2a) + outside


def row_split_run(compute, ring, a2a, count="floor", split_outside=True):
    """A whole run of a row shard, each exchange of the multiplications overlapping their compute. ``floor`` is the 1D
    row split: an all-gather for outgoing and a reduce-scatter for incoming, 2f per block at the ring's rate. ``payload``
    and ``wire`` are the kit's counts (``COUNTS``)."""
    f = (SWITCH_P - 1) / SWITCH_P * grid_bytes(SWITCH_N)
    tm = 2 * f if count == "floor" else f * COUNTS[count][1](SWITCH_P)
    C = compute["block"] / SWITCH_P
    return switch_run(max(compute["split"][0] * C, tm / (ring * 1e9)), compute, ring, a2a, split_outside)


def switch_cells(compute, ring, a2a, best_ring, best_a2a):
    """The channel switch at the rates ``ring`` and ``a2a`` against the 1D row split at ``best_ring`` and ``best_a2a``.
    ``limit`` is the largest time of both multiplications that still removes SWITCH_BAR, and ``rate`` is the all-to-all
    rate at which the exchange alone takes that time. ``no`` and ``all`` are the two ends of the overlap of their exchange
    with their compute: the sum and the larger one."""
    bytes_ = 6 * (SWITCH_P - 1) / SWITCH_P * grid_bytes(SWITCH_N) / SWITCH_P
    floor = bytes_ / (a2a * 1e9)
    work = compute["split"][0] * compute["block"] / SWITCH_P
    best = row_split_run(compute, best_ring, best_a2a)
    bar = (1 - SWITCH_BAR) * best
    limit = (bar - switch_run(0.0, compute, ring, a2a)) / BLOCKS
    times = {"no": floor + work, "all": max(floor, work)}
    runs = {k: switch_run(t, compute, ring, a2a) for k, t in times.items()}
    best_one = row_split_run(compute, best_ring, best_a2a, split_outside=False)
    return {"bytes": bytes_, "floor": floor, "work": work, "best": best, "bar": bar, "limit": limit,
            "rate": bytes_ / limit / 1e9, "hide": (times["no"] - limit) / work, "run": runs,
            "one": BLOCKS * compute["block"] + compute["outside"],
            "removed": {k: 1 - v / best for k, v in runs.items()}, "below_bar": {k: 1 - v / bar for k, v in runs.items()},
            "removed_outside_one": {k: 1 - switch_run(t, compute, ring, a2a, split_outside=False) / best_one
                                    for k, t in times.items()}}


def switch_crossover(compute, a2a):
    """The ring rate, on both sides, at which the switch with all overlap removes exactly SWITCH_BAR."""
    lo, hi = 5.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if switch_cells(compute, mid, a2a, mid, a2a)["removed"]["all"] > SWITCH_BAR else (lo, mid)
    return lo


def eight_card_row(path, arm, operation, direction=""):
    rows = [r for r in nccl_rows(path, "ja", "eight", arm, operation) if r["direction"] == direction]
    assert len(rows) == 1, f"{len(rows)} rows of eight cards, setting {arm}, {operation} {direction}"
    return rows[0]


def eight_card_rate(path, arm, operation, direction=""):
    return float(eight_card_row(path, arm, operation, direction)["busbw_gbps"])


def show_switch_cells(label, r):
    show(f"  {label}:")
    show(f"    the switch's bytes per GPU per block {r['bytes'] / 1e9:.3f} GB; one card {r['one']:.1f} s; "
         f"1D row split {r['best']:.1f} s; the bar {r['bar']:.1f} s")
    show(f"    exchange alone {r['floor']:.3f} s per block; the multiplications' compute {r['work']:.4f} s; "
         f"T* {r['limit']:.3f} s; overlap must hide {100 * r['hide']:.0f}% of the compute")
    show(f"    run: no overlap {r['run']['no']:.1f} s, all overlap {r['run']['all']:.1f} s")
    show(f"    removed: no overlap {100 * r['removed']['no']:.1f}%, all overlap {100 * r['removed']['all']:.1f}%; "
         f"time over the 1D row split {r['run']['no'] / r['best']:.2f} and {r['run']['all'] / r['best']:.2f}")
    show(f"    below the bar: no overlap {100 * r['below_bar']['no']:.1f}%, all overlap {100 * r['below_bar']['all']:.1f}%")
    show(f"    outside the trunk on one card: removed {100 * r['removed_outside_one']['no']:.1f}%, "
         f"{100 * r['removed_outside_one']['all']:.1f}%")


def print_channel_switch(nccl, kit_profile):
    setting = {"A": "NCCL default", "B": "P2P across sockets allowed"}
    shifted = {arm: eight_card_rate(nccl, arm, "shifted_all_to_all") for arm in "AB"}
    ring = {arm: eight_card_rate(nccl, arm, *SWITCH_RINGS[0]) for arm in "AB"}
    nccl_a2a = eight_card_rate(nccl, "A", "all_to_all")
    show(f"== the channel switch at {SWITCH_N} tokens on {SWITCH_P} A100 cards, desk estimate: 1 sample, 3 trunk passes, 200 steps")
    for arm in "BA":
        readings = [eight_card_row(nccl, arm, *reading) for reading in SWITCH_RINGS]
        show(f"  {setting[arm]}: shifted all-to-all {shifted[arm]:.2f} GB/s; a ring step, median (min to max): " + ", ".join(
            f"{r['operation']} {r['direction']} {float(r['busbw_gbps']):.2f} ({float(r['busbw_min_gbps']):.2f} to "
            f"{float(r['busbw_max_gbps']):.2f})" for r in readings))
    for name, profile in (("StreamFold", None), ("the kit", kit_profile)):
        compute = switch_compute(profile)
        show(f"\n== {name}'s compute: one A100's block {compute['block']:.3f} s, split "
             + " ".join(f"{s:.3f}" for s in compute["split"]) + f", outside the trunk {compute['outside']:.1f} s")
        show("  the row shards at the comparator's rates: " + ", ".join(
            f"{k} {row_split_run(compute, ring['B'], shifted['B'], k):.1f} s" for k in ("floor", "payload", "wire")))
        for arm in "BA":
            for reading in SWITCH_RINGS:
                r0 = eight_card_rate(nccl, arm, *reading)
                show_switch_cells(f"{setting[arm]} on both sides, ring {reading[0]} {reading[1]} {r0:.2f} GB/s",
                                  switch_cells(compute, r0, shifted[arm], r0, shifted[arm]))
            show(f"  {setting[arm]}: the bar's crossover, with all overlap, at a ring of "
                 f"{switch_crossover(compute, shifted[arm]):.2f} GB/s")
        show_switch_cells(f"the switch at NCCL default against the row split at P2P across sockets, ring {ring['B']:.2f} GB/s",
                          switch_cells(compute, ring["A"], shifted["A"], ring["B"], shifted["B"]))
        show_switch_cells(f"NCCL's all-to-all {nccl_a2a:.2f} GB/s, NCCL default on both sides, ring {ring['A']:.2f} GB/s",
                          switch_cells(compute, ring["A"], nccl_a2a, ring["A"], shifted["A"]))
        old = switch_cells(compute, 12.84, 12.84, 12.84, 2.47)
        show(f"  check at the earlier rates, ring 12.84 and NCCL's all-to-all 2.47 GB/s: T* {old['limit']:.3f} s, or {old['rate']:.2f} GB/s")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true", help="the report's inputs only")
    ap.add_argument("--L", type=int, help="L from O2's bracket (default: P13's range, 2176 to 2560)")
    ap.add_argument("--nccl", default=str(GATE_FIG / "nccl_pair_rates.csv"))
    ap.add_argument("--v", default=str(GATE_FIG / "v_timing_rows.csv"))
    ap.add_argument("--kit-profile", default=str(GATE_FIG / "kit_op_profile.csv"))
    ap.add_argument("--compute", choices=("kit", "streamfold"), default="kit",
                    help="the block time and split: the kit's (B3) or StreamFold's with the four splits")
    ap.add_argument("--profile-card", default=KIT_CARD, help=f"the profile's card (default {KIT_CARD}, B3)")
    ap.add_argument("--profile-length", type=int, default=KIT_LENGTH,
                    help=f"the profile's length in tokens (default {KIT_LENGTH}, B3)")
    ap.add_argument("--cells-out", help="write this call's cells to a CSV (desk_cells.csv); other profiles' rows stay")
    ap.add_argument("--channel-switch", action="store_true",
                    help="print only the desk estimate of the channel switch on eight A100 cards")
    a = ap.parse_args(argv)
    if a.channel_switch:
        return print_channel_switch(a.nccl, a.kit_profile)
    sf = inputs()
    kit = (None if a.report or a.compute == "streamfold"
           else kit_compute(a.kit_profile, a.profile_card, a.profile_length))
    inp = kit_inputs(sf, kit, a.kit_profile) if kit else sf
    on_h100 = kit is None or kit["card"] == KIT_CARD   # the H100 sections need an H100 block
    off_h100 = f"not with a profile on {a.profile_card}: the H100 cells need the H100 profile"
    profile = "report" if a.report else f"kit {kit['card']} {kit['length']}" if kit else "streamfold"
    out_cells = []
    lengths = (a.L,) if a.L else L_RANGE
    show("== inputs")
    show(f"  B_N at 4096 tokens: {inp['B4096']:.4f} s per block ({inp['sources']['B4096']})")
    show(f"  c, the A100 factor: {inp['c']:.4f} ({inp['sources']['c']})")
    for name, (s_a, s_att, s_rest, src) in inp["splits"].items():
        show(f"  split {name}: a {s_a:.3f}, att {s_att:.3f}, rest {s_rest:.3f} ({src})")
    if kit:
        show(f"  the profile's items taken: {len(kit['taken'])} ({', '.join(kit['taken'])})")
        late = kit["failed_after_trunk"]
        show("  of these, failed after the trunk span (their trunk rows stand, decision 273): "
             + (", ".join(f"{i} ({c})" for i, c in late.items()) if late else "none"))
        show("  failed before the trunk span closed, left out: "
             + (", ".join(f"{i} ({c})" for i, c in kit["dropped"].items()) if kit["dropped"] else "none"))
        if kit["no_status"]:
            show(f"  {a.kit_profile} has no status column: every item counts as fit")
    if kit and on_h100:
        show(f"  the kit's block is {inp['B4096'] / sf['B4096']:.3f} of StreamFold's {sf['B4096']:.4f} s "
             f"({sf['sources']['B4096']})")
    elif kit:
        show(f"  the kit's block at {kit['length']} tokens on {kit['card']}: {kit['block']:.4f} s")
    elif a.report:
        show("  the kit's block time and split: StreamFold's compute and the four splits stand in (report)")
    elif a.compute == "streamfold":
        show("  the kit's block time and split: not used (--compute streamfold)")
    else:
        where = "the H100" if a.profile_card == KIT_CARD else a.profile_card
        show(f"  the kit's block time and split: no warm hooked item on {where} at {a.profile_length} tokens in "
             f"{a.kit_profile}; StreamFold's compute and the four splits stand in")
    hs = inp["splits"][inp["h_split"]]
    h = {"pipeline across operations": hs[0] + hs[2], "inside the operation": hs[0]}

    show("\n== thresholds, GB/s: P=2 at 4096 tokens on the H100 (the multiplications' bytes over h x C)")
    reach = None
    if on_h100:
        for count in ("wire", "payload", "report"):
            cells = ", ".join(f"{k} (h {v:.3f}) {threshold(4096, 2, 1.0, count, v, inp['B4096']):.1f}"
                              for k, v in h.items())
            show(f"  {count} count: {cells}")
            out_cells += [cell("thresholds", 4096, 2, profile, count, threshold(4096, 2, 1.0, count, v, inp["B4096"]),
                               "threshold", "threshold", f"{k}, h {v:.4f}") for k, v in h.items()]
        h_rows = [] if a.report else nccl_rows(a.nccl, "fuse", "h100", "A")
        reach = rate_at(h_rows, 512 * 4096 * PAIR) if h_rows else None
        show("  what the test bed reaches, the H100 pair, arm A, ring step at 4096: "
             + (f"{reach[0]:.2f} GB/s ({a.nccl})" if reach else "not measured yet"))
    else:
        show(f"  {off_h100}")

    show("\n== the bound of an exact pipeline across operations, 1 + rest")
    for name, s in inp["splits"].items():
        show(f"  {name}: {1 + s[2]:.3f}")
    show(f"  largest: {max(1 + s[2] for s in inp['splits'].values()):.2f}")

    per_length, source = {n: (REPORT_RATES, None) for n in lengths}, "report"   # L: (P=4 rates, P=2 rates)
    if not a.report:
        four, two = nccl_rows(a.nccl, "ja", "four", "A"), nccl_rows(a.nccl, "ja", "two", "A")
        if four and two:
            r4 = [rate_at(four, 512 * n * PAIR) for n in lengths]
            r2 = [rate_at(two, 512 * n * PAIR) for n in lengths]
            if all(r4) and all(r2):   # each length at the rate of its own ring step
                per_length = {n: ((x4[0],), (x2[0],)) for n, x4, x2 in zip(lengths, r4, r2)}
                source = f"{a.nccl}, arm A send/recv at the ring step of each L"

    def cells(count="wire"):
        return [r for n in lengths for r in e4_cells(inp, (n,), per_length[n][0], count, rates2=per_length[n][1])]

    show(f"\n== e(4) and e(4|2) on octave at L, the kit's wire count, rates ({source})")
    rows = cells()
    for r in rows:
        show(f"  L {r['n']}, {r['rate4']:.2f} GB/s at P=4, {r['rate2']:.2f} at P=2: e(4) per-operation "
             f"{r['e4_op'][0]:.3f} to {r['e4_op'][1]:.3f}, per-block {r['e4_block']:.3f}; e_blk / e_op,max "
             f"{r['ratio']:.3f}; e(4|2) per-operation {r['e42_op'][0]:.3f} to {r['e42_op'][1]:.3f}, per-block "
             f"{r['e42_block']:.3f}; four cards {4 * r['e4_op'][0]:.2f} to {4 * r['e4_block']:.2f} times one")
    payload = cells("payload")
    src4 = "report" if source == "report" else f"{Path(a.nccl).name}: ja four A"
    src2 = "report" if source == "report" else f"{Path(a.nccl).name}: ja two A"
    for n in lengths:
        for k, r4 in enumerate(per_length[n][0]):
            r2, s2 = (per_length[n][1][k], src2) if per_length[n][1] else (r4, src4)
            for count in ("wire", "payload"):
                out_cells += form_cells("e_at_L", inp, n, 4, r4, count, profile, src4)
                out_cells += form_cells("e_at_L", inp, n, 2, r2, count, profile, s2)
                out_cells += ratio_cells(inp, n, r4, r2, count, profile, f"{src4} over {s2}")
    show("  payload count, e_blk / e_op,max: " + ", ".join(f"{r['ratio']:.3f}" for r in payload) + " (does not decide)")

    show("\n== gen-2 H100 pair at 4096 tokens: speed against the gen-5 card alone, per-operation form")
    g_rates, g_src = GEN2_RATES, "report"
    if reach:
        g_rates, g_src = (reach[0],), a.nccl
    for count in ("wire", "report") if on_h100 else ():
        for r in gen2_cells(inp, g_rates, count):
            show(f"  {count} count at {r['rate']:.2f} GB/s ({g_src}): {r['speed'][0]:.3f} to {r['speed'][1]:.3f}; "
                 f"per-block form {r['speed_block']:.3f}; e_blk / e_op,max {r['ratio']:.3f}")
    if not on_h100:
        show(f"  {off_h100}")
    else:
        for count in ("wire", "report"):
            out_cells += [r for g in g_rates for r in form_cells("gen2", inp, 4096, 2, g, count, profile,
                                                                 g_src if g_src == "report" else
                                                                 f"{Path(a.nccl).name}: fuse h100 A", c=1.0)]
        for r in FRONTIER:
            out_cells += form_cells("frontier", inp, 4096, 2, r, "wire", profile, "grid", c=1.0)
        keys = forms(4096, 2, 1.0, 1.0, "wire", inp["splits"], inp["B4096"])["op"]
        out_cells += [cell("frontier", 4096, 2, profile, "wire", parity_rate(inp, key), "parity, speed 1",
                           "block" if key is None else "operation", "" if key is None else f"{key[0]} {key[1]}",
                           0.5, 1.0) for key in (None, *keys)]
        b1_rows = [] if a.report else nccl_rows(a.nccl, "fuse", "h100", "A")
        r2048 = rate_at(b1_rows, 512 * 2048 * PAIR) if b1_rows else None
        if r2048:   # B1's P=2 run on the H100 pair at 2048 tokens; mgpu_readings.py sets its block timer beside these
            out_cells += form_cells("p2_check", inp, 2048, 2, r2048[0], "wire", profile,
                                    f"{Path(a.nccl).name}: fuse h100 A", c=1.0)

    show("\n== the weighted share: the gate gives no formula yet, so no table")
    if not a.report and Path(a.v).exists():
        with open(a.v, newline="") as f:
            v = [r for r in csv.DictReader(f) if r["accepted"] == "yes"]
        h100 = [float(r["warm_trunk_s"]) for r in v if "H100" in r["gpu"] and r["warm_trunk_s"]]
        rtx = [float(r["warm_trunk_s"]) for r in v if "4090" in r["gpu"] and r["warm_trunk_s"]]
        if h100:
            drift = h100[0] / (sf["B4096"] * BLOCKS) - 1   # A2 runs StreamFold: its record, not the kit's block
            show(f"  A2's warm trunk {h100[0]:.2f} s, {100 * drift:+.2f}% from {sf['B4096'] * BLOCKS:.2f} s "
                 f"(stop rule 7: {'within' if abs(drift) <= DRIFT else 'outside'} 2%)")
        if h100 and rtx:
            vv = h100[0] / rtx[0]
            show(f"  v = {vv:.3f} (A2's warm trunk over A3's, two jobs on two cards; {a.v}); "
                 f"{'inside' if V_RANGE[0] <= vv <= V_RANGE[1] else 'outside'} 0.22 to 0.77")

    if not a.report:
        rule, why = transport_rule(a.nccl, 512 * lengths[0] * PAIR)
        show(f"\n== octave's transport rule: {rule or 'not decided'}: {why}")
        beside = arm_b_cells(inp, a.nccl, lengths, {n: per_length[n][1] for n in lengths}) if rule == 1 else []
        bsrc = f"{Path(a.nccl).name}: ja four B, beside, does not decide"
        for r in beside:
            out_cells += form_cells("e_at_L", inp, r["n"], 4, r["rate4"], "wire", profile, bsrc)
            out_cells += ratio_cells(inp, r["n"], r["rate4"], r["rate2"], "wire", profile, bsrc)
        for r in beside:   # rule (a2) reads arm A only (the gate's Decision rules, step 3)
            show(f"  beside, does not decide: arm B, L {r['n']}, {r['rate4']:.2f} GB/s at P=4, {r['rate2']:.2f} at P=2: "
                 f"e(4) per-operation {r['e4_op'][0]:.3f} to {r['e4_op'][1]:.3f}, per-block {r['e4_block']:.3f}; "
                 f"e_blk / e_op,max {r['ratio']:.4f}; e(4|2) per-operation {r['e42_op'][0]:.3f} to "
                 f"{r['e42_op'][1]:.3f}, per-block {r['e42_block']:.3f}")

    show("\n== verdicts")
    worst = min(r["ratio"] for r in rows)
    # Rule (a2) reads octave's rate (O1) at L (O2) and, as step 4 does, the kit's compute (B3); the report's inputs
    # give the gate's prediction instead
    own_b3 = "the kit's compute (--compute streamfold)" if a.compute == "streamfold" else "B3 profile"
    own_wait = ("the kit's compute is used (--compute kit)" if a.compute == "streamfold"
                else "the kit's B3 profile lands")
    missing = [] if a.report else [w for w, have in (("octave's rates (O1)", source != "report"), ("L (O2, --L)", a.L),
                                                     (own_b3, kit)) if not have]
    lacks = " and ".join(w if w.startswith("the ") else "no " + w for w in missing)
    waits = " and ".join(w for w, wait in (("octave's O1 and O2 land", source == "report" or not a.L),
                                           (own_wait, not kit)) if wait)
    for m, what in ((M_ONE, "one A100 floor, the default (decision 201)"), (M_TWO, "two A100 floors, the option")):
        if missing:
            least = [(n, least_rate(inp, n, m)) for n in lengths]
            show(f"  rule (a2) at m = {m} ({what}): not triggered until {waits} ({lacks}); at the stand-ins e_blk / e_op,max {worst:.3f} at the least; the forms "
                 "stay apart from " + ", ".join(f"{r:.2f} GB/s at L {n}" if r else f"no rate up to {SCAN[-1]:.0f} "
                                                f"GB/s at L {n}" for n, r in least))
        else:
            show(f"  rule (a2) at m = {m} ({what}): e_blk / e_op,max {worst:.3f} at the least: "
                 + ("the forms stay apart, step 5 runs" if worst >= m else "the forms do not stay apart"))
    gen2 = min(r["ratio"] for r in gen2_cells(inp, g_rates))
    if not on_h100:
        show(f"  step 4, the gen-2 pair at m = {M_GEN2}: {off_h100}")
    elif kit or a.report:
        show(f"  step 4, the gen-2 pair at m = {M_GEN2}: e_blk / e_op,max {gen2:.3f}: "
             + ("the forms stay apart; the owner decides on step 4" if gen2 >= M_GEN2 else "the forms do not stay apart"))
    else:   # step 2 replaces StreamFold's compute with the kit's (the gate's Formulas)
        show(f"  step 4, the gen-2 pair at m = {M_GEN2}: not decided without the kit's compute (B3); at StreamFold's "
             f"stand-ins e_blk / e_op,max {gen2:.3f}")
    if a.cells_out:
        write_cells(a.cells_out, out_cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
