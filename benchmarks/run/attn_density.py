"""Fit attention density against length, target kind and confidence from accepted probe rows.

The statistic uses pass 3's pooled row oracle at K=N/4; targets bootstrap together with their cores.
Fits retain their confidence adjustment, singular-draw exclusion and declared decision margins.
The shared sparse-attention collector enforces run, restart, commit and card acceptance.

See README.md for supplied metadata and optional CSV output.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
for _path in (REPO, REPO / "benchmarks" / "figures"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import plot_sparse_attention as sparse  # noqa: E402

from benchmarks.accuracy import seed_statistics  # noqa: E402

DATA = REPO / "benchmarks" / "figures" / "data" / "streamfold"
TARGETS, FOLDS, SUMMARY = DATA / "bench_v2_targets.csv", DATA / "tier3_folds.csv", DATA / sparse.FILE
INPUTS = DATA / "sparse_attention_density_inputs.csv"   # the kinds and confidences of the long-input complexes

# The gate's inputs (its Method, "The complexes"). J0 to J2 run the frozen set. The long-input wholes and the cores
# need B2 and a row in INPUTS each.
FROZEN = ("8APQ", "7TSF", "8EYE", "8SVA", "8DC2", "9W26", "7WDT", "8SNK", "8ON5", "9C53", "32QA", "8IYQ", "8TYZ",
          "9LJH", "7NTN", "7XSR", "7VF5", "8XR4", "22QV", "21RS", "9JM0", "9RVY", "7PIK", "9JXS", "8FFI", "8W7V",
          "9LAY", "8WET", "9Q1E", "9TRC", "9MUW")
LONG_INPUT = ("7N5D", "9OT1", "9CAP", "8ZSH", "9Z6Z", "7N5D_core", "9OT1_core", "8ZSH_core", "9Z6Z_core")
COMPLEXES = FROZEN + LONG_INPUT

PROTEIN, NUCLEIC, LIGAND = "protein", "nucleic acid", "ligand-heavy"
KINDS = (PROTEIN, NUCLEIC, LIGAND)
LIGAND_SHARE = 0.30          # ligand and ion tokens at or above this share: ligand-heavy
CLASH_PENALTY, CLASH_BELOW = 100.0, -50.0   # benchmarks/accuracy/verdict.py:713-716

# The rule (the gate's Decision rule). The statistic: trunk pass 3, the row oracle, K of N/4.
PASS, SELECTOR, K_FRACTION = "3", "row_oracle", "1/4"
NODES = ("all", "starting", "ending")
MARGIN = 0.02                # one-sided, per doubling of N
MARGIN_POOLED = 0.05         # two-sided, the confidence effect and the kind terms
CONF_LOW, CONF_HIGH = 0.5, 0.9   # the confidence effect: d at 0.5 less d at 0.9
SPREAD_H2 = 0.04             # hold point H2: J2 follows when the pooled residual spread of d is at most this
DRAWS, SEED = 20000, 0       # benchmarks/accuracy/verdict.py:238

# Commit pairs whose rows pool, each with its reason. A row names its commit by a prefix of the hash (git describe).
SAME_PROBE = {
    ("39dc5712b41f9c560d2e380bdde9437cf17889b3", "d2eb0698b69a17c2e2feb72f05ca93682836e1f7"):
        "B2 adds the long-input names, their token record and comments only",
}

DATA_COLUMNS = ["complex", "target", "kind", "tokens", "bucket", "confidence", "node", "k97", "d", "s", "pass",
                "selector", "k_fraction", "gpu", "pci_bus", "commit", "job", "restart"]


class Refused(Exception):
    """The inputs cannot give the rule's numbers."""


@dataclass(frozen=True)
class Input:
    """A complex's target, kind and confidence (None when no fold gives one)."""

    target: str
    kind: str
    confidence: float | None


# ------------------------------------------------------------------ inputs


def nucleotides(chains: str) -> int:
    """The nucleotides of a ``chains`` cell of bench_v2_targets.csv, such as ``rna e2 40 nt x2``."""
    return sum(int(m[1]) * int(m[2] or 1) for m in re.finditer(r"(?:dna|rna) e\d+ (\d+) nt(?: x(\d+))?", chains))


def kind_of(nt: int, ligand: int, tokens: int) -> str:
    """Nucleic acid with any nucleotide, ligand-heavy at 30% or more ligand and ion tokens, protein otherwise."""
    if nt:
        return NUCLEIC
    return LIGAND if ligand / tokens >= LIGAND_SHARE else PROTEIN


def confidence(score: float) -> float:
    """The ranking score without its clash term."""
    return score + CLASH_PENALTY if score < CLASH_BELOW else score


def frozen_inputs(targets: Path = TARGETS, folds: Path = FOLDS) -> dict[str, Input]:
    """The kind and the seed-1 confidence of each frozen target, from the committed data files."""
    seed1: dict[str, float] = {}
    with folds.open(newline="") as handle:
        for r in csv.DictReader(handle):
            if (r["set"] == "A" and r["program"].startswith("StreamFold") and r["seed"] == "1"
                    and r["top_ranked"] == "True" and r["status"] == "scored" and r["tm_score"]):
                if r["target"] in seed1:
                    raise Refused(f"{r['target']}: more than one top-ranked StreamFold sample of seed 1 in {folds.name}")
                seed1[r["target"]] = confidence(float(r["ranking_score"]))
    out = {}
    with targets.open(newline="") as handle:
        for r in csv.DictReader(handle):
            t = r["pdb_id"]
            out[t] = Input(t, kind_of(nucleotides(r["chains"]), int(r["tokens_ligand"]), int(r["tokens"])), seed1.get(t))
    return out


def extra_inputs(path: Path = INPUTS) -> dict[str, Input]:
    """The rows of ``INPUTS`` or of ``--extra``: ``complex``, ``target``, ``kind`` and ``confidence``."""
    out = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"complex", "target", "kind", "confidence"} - set(reader.fieldnames or ())
        if missing:
            raise Refused(f"{path} lacks the columns {' '.join(sorted(missing))}")
        for r in reader:
            if r["kind"] not in KINDS:
                raise Refused(f"{path}: {r['complex']} has the kind {r['kind']!r}, not one of {', '.join(KINDS)}")
            if r["complex"] in out:
                raise Refused(f"{path}: {r['complex']} appears twice")
            value = r["confidence"].strip()
            out[r["complex"]] = Input(r["target"], r["kind"], confidence(float(value)) if value else None)
    return out


# ------------------------------------------------------------------ rows


def run_complexes(folder: Path) -> list[str]:
    """The complexes that the run folder holds rows of, in the gate's order. A complex outside the gate is refused."""
    found = {r["complex"] for r in sparse.read_rows(folder, "mass", sparse.MASS_KEY)}
    if not found:
        raise Refused(f"no mass rows in {folder}")
    unknown = sorted(found - set(COMPLEXES))
    if unknown:
        raise Refused(f"rows of complexes outside the gate: {' '.join(unknown)}")
    return [c for c in COMPLEXES if c in found]


def same_probe(commits) -> str | None:
    """The reason of the ``SAME_PROBE`` pair whose two hashes the two ``commits`` name, one each, or None."""
    commits = sorted(set(commits))
    for pair, reason in SAME_PROBE.items():
        named = [[full for full in pair if re.fullmatch(r"[0-9a-f]{7,40}", c) and full.startswith(c)]
                 for c in commits]
        if len(commits) == 2 and all(len(n) == 1 for n in named) and {n[0] for n in named} == set(pair):
            return reason
    return None


def pool(folders: list[Path]) -> tuple[list[dict], str | None]:
    """The mass rows of the run folders, each through the collector's ``load``, and the reason of their commit pair
    (None for one commit). A complex in two folders, two card buses or two commits outside ``SAME_PROBE`` are refused."""
    mass: list[dict] = []
    home: dict[str, Path] = {}
    for folder in folders:
        rows, _, _ = sparse.load(folder, run_complexes(folder))
        for name in sorted({r["complex"] for r in rows}):
            if name in home:
                raise Refused(f"{name} has rows in {home[name]} and {folder}")
            home[name] = folder
        mass += rows
    buses = sorted({r["pci_bus"] for r in mass})
    if len(buses) != 1:
        raise Refused(f"rows of {len(buses)} buses: {' '.join(buses)}")
    commits = sorted({r["commit"] for r in mass})
    reason = same_probe(commits) if len(commits) > 1 else None
    if len(commits) > 1 and reason is None:
        raise Refused(f"rows of {len(commits)} commits that no SAME_PROBE pair names: {' '.join(commits)}")
    return mass, reason


def points(mass: list[dict], inputs: dict[str, Input]) -> list[dict]:
    """One point for each complex and node: ``d``, ``s`` and the provenance of its pooled row."""
    pooled = {(r["complex"], r["node"]): r for r in mass
              if r["pass"] == PASS and r["layer"] == "all" and r["head"] == "all" and r["selector"] == SELECTOR
              and r["k_fraction"] == K_FRACTION}
    out = []
    for name in sorted({r["complex"] for r in mass}, key=lambda c: (COMPLEXES.index(c) if c in COMPLEXES else 99, c)):
        if name not in inputs:
            raise Refused(f"{name}: no kind and confidence; a complex outside the frozen set needs a row in "
                          f"{INPUTS.name} or --extra")
        for node in NODES:
            r = pooled.get((name, node))
            if r is None:
                raise Refused(f"{name}: no pooled row oracle row at pass {PASS}, node {node}, K {K_FRACTION}")
            tokens = int(r["tokens"])
            k97 = sparse._f(r, "k97_median")
            out.append({"complex": name, "target": inputs[name].target, "kind": inputs[name].kind, "tokens": tokens,
                        "bucket": int(r["bucket"]), "confidence": inputs[name].confidence, "node": node, "k97": k97,
                        "d": k97 / tokens, "s": sparse._f(r, "share_90"), "pass": PASS, "selector": SELECTOR,
                        "k_fraction": K_FRACTION, "gpu": r["gpu"], "pci_bus": r["pci_bus"], "commit": r["commit"],
                        "job": r["job"], "restart": r["restart"]})
    return out


def reruns(mass: list[dict], summary: Path = SUMMARY) -> dict[str, tuple[int, list[str]]]:
    """``{complex: (equal, differences)}`` for each complex of the summary that the run holds: each pooled M1 value
    (layer and head ``all``) of the run against the summary's row of the same pass, node, selector, ``K`` and
    quantity. Equal means the same float, bit for bit. A row that only one side holds is a difference."""
    with summary.open(newline="") as handle:
        old = {(r["complex"], r["pass"], r["node"], r["selector"], r["k_fraction"], r["quantity"]): r["value"]
               for r in csv.DictReader(handle) if r["measure"] == "M1" and r["layer"] == "all"}
    names = {key[0] for key in old} & {r["complex"] for r in mass}
    new = {}
    for r in mass:
        if r["complex"] in names and r["layer"] == "all" and r["head"] == "all":
            for q in sparse.POOLED:
                if r[q] != "":
                    new[(r["complex"], r["pass"], r["node"], r["selector"], r["k_fraction"], q)] = r[q]
    out = {}
    for name in sorted(names):
        keys = sorted(k for k in old.keys() | new.keys() if k[0] == name)
        differ = [" ".join(k[1:]) + f": {old.get(k, 'none')} -> {new.get(k, 'none')}" for k in keys
                  if k not in old or k not in new or float(old[k]) != float(new[k])]
        out[name] = (len(keys) - len(differ), differ)
    return out


# ------------------------------------------------------------------ the rule


def bootstrap_terms(X, y, clusters, strata=None, draws=DRAWS, seed=SEED):
    """``(beta, terms)``: the least-squares terms of ``y`` on ``X`` and the terms of each kept draw of a bootstrap over
    the clusters, one row per draw. Each draw takes as many clusters as each stratum holds, with replacement. A draw
    whose design matrix is singular is dropped. The figure ``benchmarks/figures/plot_attention_density.py`` reads the
    draws for its band."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    clusters = np.asarray(clusters)
    strata = np.zeros(len(y), int) if strata is None else np.asarray(strata)
    keys = list(dict.fromkeys(clusters.tolist()))
    xtx = np.stack([X[clusters == k].T @ X[clusters == k] for k in keys])
    xty = np.stack([X[clusters == k].T @ y[clusters == k] for k in keys])
    key_strata = np.array([strata[clusters == k][0] for k in keys])
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, len(keys)))
    for g in dict.fromkeys(key_strata.tolist()):
        members = np.flatnonzero(key_strata == g)
        counts[:, members] = rng.multinomial(len(members), [1 / len(members)] * len(members), size=draws)
    XtX, Xty = np.einsum("dk,kij->dij", counts, xtx), np.einsum("dk,ki->di", counts, xty)
    ok = np.linalg.matrix_rank(XtX) == X.shape[1]
    terms = np.linalg.solve(XtX[ok], Xty[ok][..., None])[..., 0]
    return np.linalg.lstsq(X, y, rcond=None)[0], terms


def bootstrap(X, y, cols, clusters, strata=None, draws=DRAWS, seed=SEED):
    """``({col: (term, lo, hi)}, kept)``: the least-squares terms ``cols`` of ``y`` on ``X`` and the middle 95% of
    :func:`bootstrap_terms`'s draws."""
    beta, terms = bootstrap_terms(X, y, clusters, strata, draws, seed)
    out = {}
    for c in cols:
        lo, hi = seed_statistics.interval(sorted(terms[:, c].tolist())) if len(terms) else (math.nan, math.nan)
        out[c] = (float(beta[c]), float(lo), float(hi))
    return out, len(terms)


def one_sided(lo, hi, sign, margin=MARGIN):
    """Sign +1: a larger value is denser (``d``); -1: a smaller one is (``s``). Denser when the whole interval passes
    the margin in the denser direction, not denser when the whole interval stays short of it, else unresolved."""
    lo, hi = (lo, hi) if sign > 0 else (-hi, -lo)
    if lo > margin:
        return "denser"
    if hi < margin:
        return "not denser"
    return "unresolved"


def two_sided(lo, hi, margin=MARGIN_POOLED):
    """Differ when the whole interval lies beyond the margin, no effect when it lies inside it, else unresolved."""
    if lo > margin or hi < -margin:
        return "differ"
    if -margin < lo and hi < margin:
        return "no effect"
    return "unresolved"


def spread(X, y) -> float:
    """The residual spread: the root of the residual sum of squares over the degrees of freedom."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return math.sqrt(float(resid @ resid) / (len(y) - X.shape[1]))


def kind_fit(pts, kind, node, value, with_confidence, draws, seed):
    """The length term of one kind's fit of ``value`` (``d`` or ``s``) at ``node``: ``{n, term, lo, hi, class,
    kept}``, or ``{n, class: "too few"}`` when the points cannot fix the terms."""
    use = [p for p in pts if p["kind"] == kind and p["node"] == node
           and (p["confidence"] is not None or not with_confidence)]
    columns = 3 if with_confidence else 2
    if len({p["target"] for p in use}) <= columns:
        return {"n": len(use), "class": "too few"}
    X = [[1.0, math.log2(p["tokens"])] + ([p["confidence"]] if with_confidence else []) for p in use]
    terms, kept = bootstrap(X, [p[value] for p in use], [1], [p["target"] for p in use], draws=draws, seed=seed)
    term, lo, hi = terms[1]
    return {"n": len(use), "term": term, "lo": lo, "hi": hi, "kept": kept,
            "class": one_sided(lo, hi, 1 if value == "d" else -1)}


def pooled_fit(pts, draws, seed):
    """``d = a + b log2 N + c confidence + t_NA + t_LH`` over every complex with a confidence, both nodes pooled,
    with a bootstrap within each kind. A kind term enters when its kind holds a point. Returns the confidence effect
    (``d`` at 0.5 less ``d`` at 0.9), the kind terms, their classes and the residual spread of ``d``."""
    use = [p for p in pts if p["node"] == "all" and p["confidence"] is not None]
    kinds = [k for k in (NUCLEIC, LIGAND) if any(p["kind"] == k for p in use)]
    if len({p["target"] for p in use}) <= 3 + len(kinds):
        return {"n": len(use), "class": "too few"}
    X = [[1.0, math.log2(p["tokens"]), p["confidence"]] + [float(p["kind"] == k) for k in kinds] for p in use]
    y = [p["d"] for p in use]
    terms, kept = bootstrap(X, y, [2] + [3 + i for i in range(len(kinds))], [p["target"] for p in use],
                            strata=[p["kind"] for p in use], draws=draws, seed=seed)
    c, lo, hi = terms[2]
    scale = CONF_LOW - CONF_HIGH
    effect = (scale * c, scale * hi, scale * lo)
    out = {"n": len(use), "kept": kept, "spread": spread(X, y), "confidence": effect + (two_sided(*effect[1:]),)}
    for i, k in enumerate(kinds):
        out[k] = terms[3 + i] + (two_sided(*terms[3 + i][1:]),)
    return out


def outcome(rule) -> str:
    """The gate's outcome from the protein classes of ``d`` and ``s`` with confidence in the fit."""
    d, s = rule[(PROTEIN, "all", "d", True)]["class"], rule[(PROTEIN, "all", "s", True)]["class"]
    if d == "denser":
        return "A1, confirmed"
    if d == "not denser" and s == "denser":
        return "A2, refuted for the median, confirmed for the tail"
    if d == "not denser" and s == "not denser":
        return "A3, refuted"
    return "A4, unresolved"


def read_rule(pts, draws=DRAWS, seed=SEED) -> dict:
    """Every fit of the gate's rule: ``{(kind, node, value, with_confidence): fit}``, ``"pooled"`` and ``"outcome"``."""
    rule = {}
    for kind in (PROTEIN, NUCLEIC):
        for node in NODES:
            for value in ("d", "s"):
                for with_confidence in (True, False):
                    if node == "all" or with_confidence:
                        rule[(kind, node, value, with_confidence)] = kind_fit(pts, kind, node, value, with_confidence,
                                                                             draws, seed)
    rule["pooled"] = pooled_fit(pts, draws, seed)
    rule["outcome"] = outcome(rule)
    return rule


def pairs(pts) -> dict[str, float]:
    """``{core: per doubling}``: ``d`` of the whole less ``d`` of its core, over the doublings between them."""
    d = {p["complex"]: p for p in pts if p["node"] == "all"}
    return {c: (d[w]["d"] - d[c]["d"]) / math.log2(d[w]["tokens"] / d[c]["tokens"])
            for c in d if c.endswith("_core") and (w := c[:-len("_core")]) in d}


# ------------------------------------------------------------------ report


def _fit_line(label, f) -> str:
    if f["class"] == "too few":
        return f"{label}: {f['n']} points, too few for a fit"
    return (f"{label}: {f['term']:+.4f} per doubling, 95% [{f['lo']:+.4f}, {f['hi']:+.4f}], {f['class']} "
            f"({f['n']} points, {f['kept']} draws)")


def report(rerun, pts, rule, pair) -> list[str]:
    lines = ["reruns against " + SUMMARY.name + " (H1, P12):"]
    if not rerun:
        lines.append("   no rerun complex in this run")
    for name, (equal, differ) in rerun.items():
        lines.append(f"   {name}: {equal} values equal, {len(differ)} differ" + "".join(f"\n      {x}" for x in differ))
    lines.append("points, trunk pass 3, row oracle, K of N/4 (d = K97/N; s = share at 90%):")
    for p in pts:
        if p["node"] == "all":
            nodes = {q["node"]: q for q in pts if q["complex"] == p["complex"]}
            conf = "none" if p["confidence"] is None else f"{p['confidence']:.3f}"
            lines.append(f"   {p['complex']:9s} {p['kind']:12s} N {p['tokens']:5d} confidence {conf:5s} d "
                         f"{p['d']:.3f} s {p['s']:.3f} | starting d {nodes['starting']['d']:.3f} s "
                         f"{nodes['starting']['s']:.3f} | ending d {nodes['ending']['d']:.3f} s {nodes['ending']['s']:.3f}")
    lines.append("the rule, both nodes pooled:")
    for kind in (PROTEIN, NUCLEIC):
        for value in ("d", "s"):
            lines.append(_fit_line(f"   {kind}, length term of {value} with confidence",
                                   rule[(kind, "all", value, True)]))
            lines.append(_fit_line(f"   {kind}, raw slope of {value}", rule[(kind, "all", value, False)]))
    pooled = rule["pooled"]
    if "class" in pooled:
        lines.append(f"   pooled fit: {pooled['n']} points, too few for a fit")
    else:
        e = pooled["confidence"]
        lines.append(f"   pooled, confidence effect on d (0.5 less 0.9): {e[0]:+.4f}, 95% [{e[1]:+.4f}, {e[2]:+.4f}], "
                     f"{e[3]} ({pooled['n']} points, {pooled['kept']} draws)")
        for k in (NUCLEIC, LIGAND):
            if k in pooled:
                t = pooled[k]
                lines.append(f"   pooled, kind term {k} against protein: {t[0]:+.4f}, 95% [{t[1]:+.4f}, {t[2]:+.4f}], "
                             f"{t[3]}")
        verdict = "J2 follows" if pooled["spread"] <= SPREAD_H2 else "above 0.04: the owner chooses"
        lines.append(f"   residual spread of d in the pooled fit (H2): {pooled['spread']:.4f}, {verdict}")
    lines.append(f"outcome: {rule['outcome']}")
    lines.append("each node, length term with confidence (P8):")
    for kind in (PROTEIN, NUCLEIC):
        for node in ("starting", "ending"):
            for value in ("d", "s"):
                lines.append(_fit_line(f"   {kind}, {node} node, {value}", rule[(kind, node, value, True)]))
    lines.append("pairs, d of the whole less d of the core, per doubling (P10):")
    lines += [f"   {c}: {v:+.4f}" for c, v in pair.items()] or ["   no core and whole pair in this run"]
    return lines


def write_data(path: Path, pts) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, DATA_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for p in pts:
            writer.writerow({k: ("" if p[k] is None else repr(p[k]) if isinstance(p[k], float) else p[k])
                             for k in DATA_COLUMNS})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, nargs="+", help="the run folders of the gate's jobs, or local copies")
    parser.add_argument("--extra", type=Path, default=INPUTS,
                        help=f"kinds and confidences of the complexes outside the frozen set (default {INPUTS.name})")
    parser.add_argument("--data", type=Path, help="write the points here, the data file of the gate's figure")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    if args.draws < 1000:
        parser.error("--draws must be 1000 or more")
    for folder in args.run:
        if not folder.is_dir():
            parser.error(f"{folder} is not a folder")
    try:
        inputs = frozen_inputs()
        inputs.update(extra_inputs(args.extra))
        mass, reason = pool(args.run)
        pts = points(mass, inputs)
        rule = read_rule(pts, args.draws, args.seed)
        lines = report(reruns(mass), pts, rule, pairs(pts))
        if reason:
            lines.insert(0, f"commits {' and '.join(sorted({r['commit'] for r in mass}))} pooled: {reason}")
    except (Refused, sparse.Refused) as exc:
        print(f"REFUSED: {exc}")
        return 1
    print("\n".join(lines))
    if args.data:
        write_data(args.data, pts)
        print(f"wrote {len(pts)} rows to {args.data}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
