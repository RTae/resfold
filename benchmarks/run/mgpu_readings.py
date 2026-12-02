"""Compare paired multi-GPU time records with the desk model's efficiency bands.

Each job contributes one time row per GPU count and transport setting.
The reader retains trunk and block efficiency formulas, measured floor and transport screen.
Communication counters describe whole-process call scope, not isolated timed forwards.

See README.md for kit_runs.csv, desk_cells.csv and optional readings output.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import statistics
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("mgpu_desk", Path(__file__).resolve().parent / "mgpu_desk.py")
desk = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(desk)

FLOOR = desk.M_ONE - 1          # one A100 floor (decision 201)
P2P_ENV = "NCCL_P2P_LEVEL=SYS"  # the screen's arm (queue line 13)
OUT_COLUMNS = ["row", "job", "t1_s", "t2_s", "t4_s", "e4", "e42", "e2", "t2_over_t1", "t4_over_t1", "speed_p2",
               "speed_p4", "block_p2_s", "block_p4_s", "block_e42", "screen_p2p_over_default", "verdict_screen", "verdict_e4",
               "verdict_e42"]


def show(text):
    print(text)


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if "time_record" not in (reader.fieldnames or ()):
            raise SystemExit(f"{path} has no time_record column: collect it with kit_collect.py, which marks the time "
                             "records")
        return list(reader)


def block_mean(row):
    return statistics.mean(float(x) for x in row["block_s_mean_ranks"].split("+"))


def time_jobs(rows):
    """{job: {(P, call_env): [rows]}} over the time records."""
    jobs = {}
    for r in rows:
        if r["time_record"] == "yes":
            jobs.setdefault(r["slurm_job"], {}).setdefault((int(r["n_gpu"]), r["call_env"]), []).append(r)
    return jobs


def one_each(job, slot, keys):
    """{key: row} for a job that the reader pairs. Two time rows at one P and one setting stop the script."""
    for k in keys:
        if len(slot[k]) != 1:
            raise SystemExit(f"job {job}: two time rows at P={k[0]}, env '{k[1]}' "
                             f"({', '.join(r['item'] for r in slot[k])})")
    return {k: slot[k][0] for k in keys}


def s5b_reading(slot):
    """The readings of one S5b job from its P=1, P=2 and P=4 rows under the default transport."""
    r1, r2, r4 = (slot[(p, "")] for p in (1, 2, 4))
    t1, t2, t4 = (float(r["trunk_s"]) for r in (r1, r2, r4))
    b2, b4 = block_mean(r2), block_mean(r4)
    return dict(t1_s=t1, t2_s=t2, t4_s=t4, e4=t1 / (4 * t4), e42=2 * t2 / (4 * t4), e2=t1 / (2 * t2),
                t2_over_t1=t2 / t1, t4_over_t1=t4 / t1, speed_p2=t1 / t2, speed_p4=t1 / t4, block_p2_s=b2,
                block_p4_s=b4, block_e42=2 * b2 / (4 * b4), length=int(r1["length"]), card=r1["card"])


def bands(cells, n, card):
    """{p: (per-operation band, per-block value)} for p in 4, 2 and 4|2, from the e_at_L cells at n, the wire count and
    arm A, of the one profile on ``card``."""
    rows = [r for r in cells if r["section"] == "e_at_L" and int(r["n"]) == n and r["count"] == "wire"
            and card in r["profile"] and "beside" not in r["rate_source"]]
    profiles = {r["profile"] for r in rows}
    if len(profiles) != 1:
        raise SystemExit(f"desk cells at L {n} on {card}: profiles {sorted(profiles)}, need exactly one")
    out = {}
    for p in ("4", "2", "4|2"):
        op = [float(r["e"]) for r in rows if r["p"] == p and r["form"] == "operation"]
        blk = [float(r["e"]) for r in rows if r["p"] == p and r["form"] == "block"]
        if len(blk) != 1:
            raise SystemExit(f"desk cells at L {n}, p {p}: {len(blk)} per-block rows (one rate pair expected)")
        out[p] = ((min(op), max(op)), blk[0])
    return out, profiles.pop()


def distance(x, band):
    """0 inside the band, else the relative distance to its nearer edge."""
    lo, hi = band
    return 0.0 if lo <= x <= hi else (lo / x - 1 if x < lo else x / hi - 1)


def verdict(x, op, blk, measure):
    """The gate's step-5 reading of one value against the per-operation band and the per-block value."""
    d_op, d_blk = distance(x, op), distance(x, (blk, blk))
    if d_op == 0 and d_blk >= FLOOR:
        word = "supports the per-operation form"
    elif d_blk == 0 and d_op >= FLOOR:
        word = "supports the per-block form"
    else:
        word = "unresolved"
    if measure == "e4":
        if x <= op[0]:
            word += "; at or below the per-operation band: confirms the exposure"
        if x >= blk:
            word += "; at or above the per-block value: refutes the per-operation form"
    return word


def fmt(v):
    return format(v, ".6f") if isinstance(v, float) else str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(desk.GATE_FIG / "kit_runs.csv"))
    ap.add_argument("--cells", default=str(desk.GATE_FIG / "desk_cells.csv"))
    ap.add_argument("--out", help="write step5_readings.csv")
    a = ap.parse_args(argv)
    rows = read_rows(a.runs)
    with open(a.cells, newline="") as f:
        cells = list(csv.DictReader(f))
    jobs = time_jobs(rows)
    s5b_keys, screen_keys = [(p, "") for p in (1, 2, 4)], [(4, ""), (4, P2P_ENV)]
    paired = {j: one_each(j, s, s5b_keys) for j, s in sorted(jobs.items()) if all(k in s for k in s5b_keys)}
    s5b = {j: s5b_reading(s) for j, s in paired.items()}
    screens = {j: one_each(j, s, screen_keys) for j, s in sorted(jobs.items())
               if all(k in s for k in screen_keys) and j not in s5b}
    for j, s in sorted(jobs.items()):
        if j not in s5b and j not in screens:
            show(f"  job {j}: {sum(map(len, s.values()))} time rows at P={sorted({p for p, _ in s})}: not an S5b job "
                 "or a screen, not read")
    if not s5b:
        raise SystemExit(f"{a.runs}: no job with time rows at P=1, P=2 and P=4")
    lengths, cards = {r["length"] for r in s5b.values()}, {r["card"] for r in s5b.values()}
    if len(lengths) != 1 or len(cards) != 1:
        raise SystemExit(f"S5b jobs at lengths {sorted(lengths)} on cards {sorted(cards)}: need one of each")
    n, card = lengths.pop(), cards.pop()
    out = []

    show(f"== S5b: warm phase trunk times at L {n} on {card}, one job per row (time records of {a.runs})")
    show("  e(4) = T1/(4 T4) pairs two code paths: the one-GPU composition (sharding=none) at P=1 and the row shard "
         "(rowpair) at P=4. e(4|2) = 2 T2/(4 T4) is the row shard alone")
    keys = ("t1_s", "t2_s", "t4_s", "e4", "e42", "e2", "t2_over_t1", "t4_over_t1", "block_p2_s", "block_p4_s",
            "block_e42")
    for j, r in s5b.items():
        show(f"  {j}: T1 {r['t1_s']:.3f}, T2 {r['t2_s']:.3f}, T4 {r['t4_s']:.3f} s; e(4) {r['e4']:.4f}, e(4|2) "
             f"{r['e42']:.4f}, e(2) {r['e2']:.4f}; T2/T1 {r['t2_over_t1']:.3f}, T4/T1 {r['t4_over_t1']:.3f}; block "
             f"P=2 {r['block_p2_s']:.4f}, P=4 {r['block_p4_s']:.4f} s, block-timer e(4|2) {r['block_e42']:.4f}")
        out.append(dict(row="job", job=j, **{k: r[k] for k in (*keys, "speed_p2", "speed_p4")}))
    stat = {}
    for name, how in (("median", statistics.median), ("min", min), ("max", max)):
        stat[name] = {k: how(r[k] for r in s5b.values()) for k in (*keys, "speed_p2", "speed_p4")}
    med = stat["median"]
    for k, label in (("e4", "e(4)"), ("e42", "e(4|2)"), ("e2", "e(2)"), ("block_e42", "block-timer e(4|2)")):
        show(f"  {label}: median {med[k]:.4f} ({stat['min'][k]:.4f} to {stat['max'][k]:.4f}) over {len(s5b)} jobs")
    show(f"  two cards run {med['speed_p2']:.2f} times as fast as one, four cards {med['speed_p4']:.2f} times "
         f"(T1/T2 and T1/T4, medians)")

    b, profile = bands(cells, n, card)
    show(f"\n== the desk's bands at L {n} ({a.cells}, profile {profile}, wire count, arm A)")
    for p, (op, blk) in b.items():
        show(f"  e({p}): per-operation {op[0]:.4f} to {op[1]:.4f}, per-block {blk:.4f}")
    show(f"\n== verdicts (the gate's step 5; one A100 floor {100 * FLOOR:.2f}%)")
    verdicts = {}
    for k, p in (("e42", "4|2"), ("e4", "4")):
        op, blk = b[p]
        verdicts[k] = verdict(med[k], op, blk, k)
        show(f"  e({p}) = {med[k]:.4f}: {verdicts[k]} ({100 * (med[k] / blk - 1):+.1f}% from the per-block value)")
    op, blk = b["4|2"]
    show(f"  block-timer e(4|2) = {med['block_e42']:.4f}: {verdict(med['block_e42'], op, blk, 'e42')}")
    op, blk = b["2"]
    show(f"  e(2) = {med['e2']:.4f}: {verdict(med['e2'], op, blk, 'e2')} (beside)")
    for name in ("median", "min", "max"):
        out.append(dict(row=name, job="+".join(s5b), **stat[name],
                        **({"verdict_e4": verdicts["e4"], "verdict_e42": verdicts["e42"]} if name == "median" else {})))

    for j, s in screens.items():
        dft, p2p = float(s[(4, "")]["trunk_s"]), float(s[(4, P2P_ENV)]["trunk_s"])
        runs = dft / p2p > desk.M_TWO
        show(f"\n== the S5c screen, job {j}: warm trunk default {dft:.3f} s, {P2P_ENV} {p2p:.3f} s; P2P takes "
             f"{p2p / dft:.3f} times the default's time")
        show(f"  stop rule 11: default over P2P {dft / p2p:.3f} against {desk.M_TWO} (two A100 floors): lines 14 and 15 "
             + ("run" if runs else "do not run"))
        out.append(dict(row="screen", job=j, screen_p2p_over_default=p2p / dft,
                        verdict_screen=f"stop rule 11: lines 14 and 15 {'run' if runs else 'do not run'}"))

    check = [r for r in cells if r["section"] == "p2_check"]
    if check:
        n2 = int(check[0]["n"])
        b1 = [r for r in rows if r["n_gpu"] == "2" and int(r["length"]) == n2 and r["status"] == "fit"
              and all("H100" in c for c in r["card"].split("+"))]
        blk = [float(r["block_s"]) for r in check if r["form"] == "block"]
        op = [float(r["block_s"]) for r in check if r["form"] == "operation"]
        show(f"\n== the P=2 check on the H100 pair at {n2} tokens against the desk ({check[0]['profile']}, "
             f"{check[0]['rate_gbs']} GB/s)")
        for r in b1:
            m = block_mean(r)
            item = "first item of its process" if r["cold_warm"] == "cold" else "warm item"
            show(f"  job {r['slurm_job']} {r['item']} ({item}, time_record={r['time_record']}): block timer {m:.4f} s; "
                 f"desk per-block {blk[0]:.4f} s, per-operation {min(op):.4f} to {max(op):.4f} s; measured over desk "
                 f"{m / blk[0]:.3f} (per-block), {m / max(op):.3f} to {m / min(op):.3f} (per-operation)")
        if not b1:
            show("  no P=2 row on the H100 pair at that length")

    show("\n== comm counters per item against the desk's wire count per block (call scope, whole process: indicative)")
    for j, s in s5b.items():
        for p in (2, 4):
            r = paired[j][(p, "")]
            per_item = float(r["comm_gib_ranks"].split("+")[0]) / int(r["items_in_call"])
            wire = desk.exchange(n, p, "wire")[0] / 2 ** 30
            show(f"  job {j} P={p}: {per_item:.2f} GiB per item and rank; wire count {wire:.3f} GiB per block; "
                 f"{per_item / wire:.1f} blocks' worth")

    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, OUT_COLUMNS, lineterminator="\n")
            w.writeheader()
            for r in out:
                w.writerow({k: fmt(r[k]) if k in r else "" for k in OUT_COLUMNS})
        show(f"\n== {len(out)} rows written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
