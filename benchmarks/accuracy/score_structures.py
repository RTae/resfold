"""Score each seed's top-ranked prediction against its experimental polymer structure.

Ranking ties keep the first sample, as the official writer does. US-align supplies
reference-normalised TM-score, including protein and nucleic-acid polymer chains.
CA lDDT uses reference polymer residues without superposition, including HETATM MSE as MET
but excluding ligands. Missing predicted CAs lose their reference pairs. Ordered reference
CA pairs below 15 angstrom count at strict distance-error thresholds 0.5, 1, 2 and 4 angstrom.
Complete unpaired US-align chains by sequence; release mismatched pairs only below
SAME_SEQUENCE identity. Preserve genuine within-entity mutations and reject excessive
residue-name mismatches. Number matching is the default; global alignment is explicit.
The floor is each target's official-seed TM-score range. Mean rows compare seed means.
All-sample scoring reports neither the floor nor paired program differences.
Inputs, output layout and options: benchmarks/accuracy/README.md.
"""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import itertools
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REFERENCE_LABELS = ("official AF3", "native Boltz-2", "native OpenFold3", "native OpenDDE")  # of the folder official
REFERENCE = os.environ.get("SCORE_REFERENCE_LABEL") or REFERENCE_LABELS[0]   # port_accuracy.sh, step score
if REFERENCE not in REFERENCE_LABELS:
    raise SystemExit(f"SCORE_REFERENCE_LABEL={REFERENCE!r} is none of {', '.join(REFERENCE_LABELS)}")
PROGRAMS = ((REFERENCE, "official"), ("StreamFold", "streamfold"),
            ("StreamFold recompute", "streamfold-recompute"),
            # the long-input gate: the whole fold cut to the core chains (benchmarks/accuracy/long_input/make_cores.py)
            ("StreamFold whole fold, core chains", "streamfold-whole-core"),
            # gate 30 (benchmarks/accuracy/four_passes_record.sh): the control with its records, and four passes
            ("StreamFold control", "streamfold-control"), ("StreamFold four passes", "streamfold-four-passes"))
DEFAULT_USALIGN = "/mnt/fuse4_data/tae/tools/USalign/USalign"
LDDT_RADIUS = 15.0
LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
SAME_SEQUENCE = 0.9       # identity for an unpaired predicted chain to stand in for a reference chain
MAX_ASSIGNMENTS = 120     # chain assignments tried for the lDDT, 5! for five identical chains
TABLE_4B = ("target", "program", "seed", "ranking_score", "tm_score", "lddt", "floor",
            "streamfold_minus_official", "job")
EXTRA = ("sample", "tm_score_by_prediction", "rmsd", "aligned_residues", "reference_residues",
         "predicted_residues", "lddt_residues", "lddt_pairs", "resname_mismatches", "reference_mse",
         "top_ranked", "residue_match", "chain_map", "lddt_chain_map", "chain_pairs_added", "usalign_options",
         "model_cif", "reference_cif")
# official AF3 reads selenomethionine as methionine
CANONICAL = {"MSE": "MET"}
# the one HETATM residue the lDDT keeps
HETATM_POLYMER = frozenset(CANONICAL)
TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'|"(?:[^"]|"(?=\S))*"|\S+""")


# ------------------------------------------------------------------ mmCIF


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return handle.read()
    if path.suffix == ".zst":
        import zstandard

        with zstandard.open(path, "rt") as handle:
            return handle.read()
    return path.read_text()


def atom_site(text: str) -> tuple[list[str], list[list[str]]]:
    """The ``_atom_site`` loop: its column names and rows. A row may run over several lines."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith("_atom_site."):
            break
        i += 1
    else:
        raise ValueError("no _atom_site loop")
    i += 1
    columns = []
    while i < len(lines) and lines[i].startswith("_atom_site."):
        columns.append(lines[i].split()[0][len("_atom_site."):])
        i += 1
    rows, tokens = [], []
    while i < len(lines):
        line = lines[i]
        if line.startswith(("_", "loop_", "#", "data_")):
            break
        for token in TOKEN.findall(line):
            if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
                token = token[1:-1]
            tokens.append(token)
            if len(tokens) == len(columns):
                rows.append(tokens)
                tokens = []
        i += 1
    return columns, rows


def polymer_ca(path: Path, numbering: str = "label") -> dict:
    """``{(model, chain): {number: (residue name, CA xyz, stored name)}}`` for polymer residues.

    The residue name reads MSE as MET. The stored name is the file's own.

    A row counts when it is an ATOM record, or a HETATM record of MSE. That is US-align's residue
    set (ATOM only, ``basic_fun.h:544-550``) plus MSE. A row with no ``label_seq_id`` is skipped
    as well. A ligand's rows may carry a ``label_seq_id``, so that test alone does not exclude
    ligands. The chain is ``auth_asym_id`` when present, as US-align reads it
    (``basic_fun.h:586-588``). The number is ``label_seq_id``, or ``auth_seq_id`` with
    ``numbering='auth'``. The first alternate location wins.
    """
    columns, rows = atom_site(read_text(path))
    col = {name: k for k, name in enumerate(columns)}

    def get(row, *names, default=None):
        for name in names:
            if name in col:
                return row[col[name]]
        return default

    out: dict = {}
    for row in rows:
        if get(row, "label_atom_id", "auth_atom_id") != "CA":
            continue
        group = get(row, "group_PDB", default="ATOM")
        if group != "ATOM" and not (group == "HETATM"
                                    and get(row, "label_comp_id", "auth_comp_id") in HETATM_POLYMER):
            continue  # a ligand or an ion, for example calcium, whose atom is also named CA
        label_seq = get(row, "label_seq_id", default=".")
        if label_seq in (".", "?"):
            continue
        number = label_seq if numbering == "label" else get(row, "auth_seq_id") + get(
            row, "pdbx_PDB_ins_code", default="").strip(".?")
        model = get(row, "pdbx_PDB_model_num", default="1")
        chain = get(row, "auth_asym_id", "label_asym_id")
        residues = out.setdefault((model, chain), {})
        if number in residues:
            continue
        xyz = np.array([float(get(row, f"Cartn_{axis}")) for axis in "xyz"])
        name = get(row, "label_comp_id", "auth_comp_id")
        residues[number] = (CANONICAL.get(name, name), xyz, name)
    return out


def ordered(residues: dict) -> list:
    """Residue numbers in chain order."""
    def key(number):
        digits = re.match(r"-?\d+", number)
        return (int(digits.group()) if digits else 0, number)
    return sorted(residues, key=key)


# ------------------------------------------------------------------ US-align


def usalign(binary: str, pred: Path, ref: Path, multichain: bool, *, fast: bool = False) -> dict:
    options = ["-mm", "1", "-ter", "0"] if multichain else []
    if fast:
        options.append("-fast")
    cmd = [binary, str(pred), str(ref), "-outfmt", "2", *options]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    rows = [line.split("\t") for line in proc.stdout.splitlines() if line and not line.startswith("#")]
    if proc.returncode != 0 or not rows or len(rows[0]) < 11:
        raise RuntimeError(f"US-align failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    row = rows[0]

    def chains(name: str, path: Path) -> list:
        # "<path>:1,A:1,B" with -ter 0, "<path>:A" without it
        rest = name[len(str(path)) + 1:] if name.startswith(f"{path}:") else name.split(":", 1)[-1]
        out = []
        for token in rest.split(":"):
            model, chain = token.split(",", 1) if "," in token else (None, token)
            out.append((model, chain))
        return out

    return {
        "tm_pred": float(row[2]), "tm_ref": float(row[3]), "rmsd": float(row[4]),
        "len_pred": int(row[8]), "len_ref": int(row[9]), "aligned": int(row[10]),
        "chain_map": list(zip(chains(row[0], pred), chains(row[1], ref), strict=False)),
        "options": " ".join(options) or "(default)",
    }


# ------------------------------------------------------------------ lDDT


def resolve(structure: dict, model, chain):
    if model is not None:
        return structure.get((model, chain), {})
    for (m, c), residues in structure.items():
        if c == chain:
            return residues  # first model with this chain
    return {}


def align_numbers(pred_res: dict, ref_res: dict) -> list:
    """(reference number, predicted number) pairs from a global alignment of the two sequences."""
    a, b = ordered(ref_res), ordered(pred_res)
    sa, sb = tuple(ref_res[n][0] for n in a), tuple(pred_res[n][0] for n in b)
    return [(a[i], b[j]) for i, j in align_indices(sa, sb)]


@functools.lru_cache(maxsize=4096)
def align_indices(sa: tuple, sb: tuple) -> tuple:
    """(i, j) index pairs of a global alignment of two residue-name sequences. The lDDT search aligns
    the same chains for every assignment it tries, so the result is cached."""
    n, m = len(sa), len(sb)
    score = np.zeros((n + 1, m + 1))
    score[:, 0] = -np.arange(n + 1)
    score[0, :] = -np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score[i, j] = max(score[i - 1, j - 1] + (1 if sa[i - 1] == sb[j - 1] else -1),
                              score[i - 1, j] - 1, score[i, j - 1] - 1)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if score[i, j] == score[i - 1, j - 1] + (1 if sa[i - 1] == sb[j - 1] else -1):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif score[i, j] == score[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return tuple(pairs[::-1])


def matched_numbers(pred_res: dict, ref_res: dict, match: str) -> list:
    """(reference number, predicted number or None) for every residue of the reference chain."""
    if match == "number":
        return [(number, number) for number in ordered(ref_res)]
    pairs = dict(align_numbers(pred_res, ref_res))
    return [(number, pairs.get(number)) for number in ordered(ref_res)]


def name_mismatches(pred_res: dict, ref_res: dict, match: str) -> int:
    """Matched residues of one chain pair whose names differ, as ``lddt`` counts them."""
    return sum(pred_res[p][0] != ref_res[r][0] for r, p in matched_numbers(pred_res, ref_res, match)
               if p in pred_res)


def lddt(pred: dict, ref: dict, chain_map: list, match: str) -> dict:
    ref_xyz, pred_xyz, mismatches = [], [], 0
    for pred_key, ref_key in chain_map:
        pred_res = resolve(pred, *pred_key) if pred_key else {}
        ref_res = resolve(ref, *ref_key) if ref_key else {}
        for ref_number, pred_number in matched_numbers(pred_res, ref_res, match):
            name, xyz, _ = ref_res[ref_number]
            ref_xyz.append(xyz)
            if pred_number in pred_res:
                pred_xyz.append(pred_res[pred_number][1])
                mismatches += pred_res[pred_number][0] != name
            else:
                pred_xyz.append(np.full(3, np.nan))
    ref_xyz = np.asarray(ref_xyz, dtype=np.float64)
    pred_xyz = np.asarray(pred_xyz, dtype=np.float64)
    n = len(ref_xyz)
    if n < 2:
        return {"lddt": math.nan, "residues": n, "pairs": 0, "mismatches": mismatches, "matched": 0}
    matched = int(np.isfinite(pred_xyz).all(axis=1).sum())
    valid_idx = np.flatnonzero(np.isfinite(ref_xyz).all(axis=1))
    if len(valid_idx) < 2:
        return {"lddt": math.nan, "residues": n, "pairs": 0, "mismatches": mismatches, "matched": matched}
    width = LDDT_RADIUS * (1.0 + 1e-6)
    cell_coords = np.floor(ref_xyz[valid_idx] / width).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for pos, key in zip(valid_idx.tolist(), map(tuple, cell_coords.tolist())):
        buckets.setdefault(key, []).append(pos)
    cells = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}
    offsets = tuple(
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) > (0, 0, 0)
    )
    thresh = np.asarray(LDDT_THRESHOLDS, dtype=np.float64)[None, :]
    total = 0
    preserved = np.zeros(len(LDDT_THRESHOLDS), dtype=np.int64)
    chunk = 512

    def _accum(ia: np.ndarray, ib: np.ndarray, *, upper_only: bool) -> None:
        nonlocal total
        ra, pa = ref_xyz[ia], pred_xyz[ia]
        rb, pb = ref_xyz[ib], pred_xyz[ib]
        for s in range(0, len(ia), chunk):
            e = s + chunk
            cs = s if upper_only else 0
            for t0 in range(cs, len(ib), chunk):
                t1 = t0 + chunk
                d_ref = np.linalg.norm(ra[s:e, None] - rb[None, t0:t1], axis=-1)
                mask = d_ref < LDDT_RADIUS
                if upper_only and t0 == s:
                    rows = d_ref.shape[0]
                    mask &= np.triu(np.ones((rows, rows), dtype=bool), k=1)
                if not mask.any():
                    continue
                d_pred = np.linalg.norm(pa[s:e, None] - pb[None, t0:t1], axis=-1)
                err = np.abs(d_pred - d_ref)[mask]  # NaN where the prediction lacks a CA: never preserved
                total += 2 * int(err.size)
                preserved[:] += 2 * (err[:, None] < thresh).sum(axis=0)

    for key, idx_a in cells.items():
        if len(idx_a) > 1:
            _accum(idx_a, idx_a, upper_only=True)
        cx, cy, cz = key
        for dx, dy, dz in offsets:
            idx_b = cells.get((cx + dx, cy + dy, cz + dz))
            if idx_b is not None:
                _accum(idx_a, idx_b, upper_only=False)

    score = float(np.mean(preserved / total)) if total else math.nan
    return {"lddt": score, "residues": n, "pairs": total, "mismatches": mismatches, "matched": matched}


def structure_key(structure: dict, model, chain):
    """The ``(model, chain)`` key of ``structure`` that US-align's chain name means, or None."""
    if not chain:
        return None  # US-align's empty slot: a chain it left without a partner
    if model is not None and (model, chain) in structure:
        return (model, chain)
    return next((key for key in structure if key[1] == chain), None)


def sequence_identity(pred_res: dict, ref_res: dict) -> float:
    """Identical residues after a global alignment, over the reference chain's length."""
    pairs = align_numbers(pred_res, ref_res)
    same = sum(pred_res[p][0] == ref_res[r][0] for r, p in pairs)
    return same / max(len(ref_res), 1)


def complete_chain_map(pred: dict, ref: dict, chain_map: list, match: str) -> tuple[list, int]:
    """US-align's chain pairs, with like chains for crossed pairs and for the reference chains it left unpaired.

    Returns the pairs for the lDDT, as keys of ``pred`` and ``ref`` (None for no chain), and the
    number of them that are not US-align's. A pair of US-align is released when some of its matched
    residues differ in name and its identity is below ``SAME_SEQUENCE``. The released reference
    chain takes a free predicted chain of the same sequence, or US-align's partner when none
    exists. A reference chain that US-align left unpaired takes a free predicted chain of the same
    sequence, or stays unpaired, so its residues count as missing.
    """
    pairs = []
    for pred_key, ref_key in chain_map:
        p, r = structure_key(pred, *pred_key), structure_key(ref, *ref_key)
        if p is not None and r is not None:
            pairs.append((p, r))
    released = [k for k, (p, r) in enumerate(pairs)
                if name_mismatches(pred[p], ref[r], match) and sequence_identity(pred[p], ref[r]) < SAME_SEQUENCE]
    kept = {p for k, (p, _) in enumerate(pairs) if k not in released}
    free_pred = [k for k in pred if k not in kept]
    free_ref = [k for k in ref if k not in {r for _, r in pairs}]
    if not free_ref and not released:
        return pairs, 0
    fits = {r: [p for p in free_pred if sequence_identity(pred[p], ref[r]) >= SAME_SEQUENCE] or [None]
            for r in free_ref}
    for k in released:
        p, r = pairs[k]
        fits[r] = [q for q in free_pred if sequence_identity(pred[q], ref[r]) >= SAME_SEQUENCE] or [p]
    slots = [pairs[k][1] for k in released] + free_ref

    def assemble(choice):
        fill = dict(zip(slots, choice, strict=True))
        return ([(fill[r], r) if k in released else (p, r) for k, (p, r) in enumerate(pairs)]
                + [(fill[r], r) for r in free_ref])

    best, best_score, tried = None, -math.inf, 0
    for choice in itertools.product(*(fits[r] for r in slots)):
        used = [p for p in choice if p is not None]
        if len(used) != len(set(used)):
            continue
        trial = assemble(choice)
        score = lddt(pred, ref, trial, match)["lddt"]
        if best is None or score > best_score:
            best, best_score = trial, score
        tried += 1
        if tried >= MAX_ASSIGNMENTS:
            break
    if best is None:  # every choice reused a chain: keep US-align's pairs and leave the rest unpaired
        best = pairs + [(None, r) for r in free_ref]
    return best, sum(p is not None and (p, r) not in pairs for p, r in best)


def format_map(chain_map: list) -> str:
    def name(key):
        return "" if not key else key[1]
    return " ".join(f"{name(p)}>{name(r)}" for p, r in chain_map)


# ------------------------------------------------------------------ the gate's layout


def read_targets(path: Path) -> list[tuple[str, Path]]:
    targets = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) < 3:
            raise SystemExit(f"{path}: need 'id fold_input reference', got {line!r}")
        targets.append((fields[0], Path(fields[2])))
    return targets


def ranking_csv(program_dir: Path) -> Path | None:
    found = sorted(program_dir.glob("*/*_ranking_scores.csv"))
    if len(found) > 1:
        raise SystemExit(f"{program_dir} holds {len(found)} runs: {found}. Keep one.")
    return found[0] if found else None


def top_samples(path: Path) -> dict[int, tuple[int, float]]:
    """``{seed: (sample, ranking score)}``, the first highest score of each seed."""
    best: dict[int, tuple[int, float]] = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            seed, sample, score = int(row["seed"]), int(row["sample"]), float(row["ranking_score"])
            if seed not in best or score > best[seed][1]:
                best[seed] = (sample, score)
    return best


def every_sample(path: Path) -> list[tuple[int, int, float]]:
    """``(seed, sample, ranking score)`` for every row of a ranking CSV."""
    with path.open() as handle:
        return sorted((int(r["seed"]), int(r["sample"]), float(r["ranking_score"])) for r in csv.DictReader(handle))


def job_of(program_dir: Path) -> str:
    """Every Slurm job of the run, joined by ``+``. A resumed StreamFold run spans several jobs."""
    path = program_dir / "job.txt"
    if not path.exists():
        return ""
    jobs = []
    for line in path.read_text().splitlines():
        if line.startswith("slurm_job="):
            job = line.split("=", 1)[1].strip()
            if job not in jobs:
                jobs.append(job)
    return "+".join(jobs)


def model_cif(run_dir: Path, name: str, seed: int, sample: int) -> Path:
    stem = run_dir / f"seed-{seed}_sample-{sample}" / f"{name}_seed-{seed}_sample-{sample}_model.cif"
    for path in (stem, stem.with_suffix(".cif.zst")):
        if path.exists():
            return path
    raise SystemExit(f"no model file {stem}")


def fmt(value, digits=4) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="the gate's run folder")
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--csv", type=Path, help="default: <root>/accuracy.csv")
    parser.add_argument("--usalign", default=DEFAULT_USALIGN)
    parser.add_argument("--usalign-fast", action="store_true",
                        help="pass -fast to US-align for large multi-chain complexes")
    parser.add_argument("--programs", nargs="+", choices=[d for _, d in PROGRAMS], default=[d for _, d in PROGRAMS])
    parser.add_argument("--residue-match", choices=["number", "align"], default="number")
    parser.add_argument("--reference-numbering", choices=["label", "auth"], default="label",
                        help="the reference's residue number column (the prediction always uses label_seq_id)")
    parser.add_argument("--max-mismatch", type=float, default=0.05,
                        help="the largest fraction of matched residues whose names may differ")
    parser.add_argument("--all-samples", action="store_true",
                        help="score every sample into accuracy_all_samples.csv; no floor, no difference")
    args = parser.parse_args()
    out_csv = args.csv or args.root / ("accuracy_all_samples.csv" if args.all_samples else "accuracy.csv")
    if out_csv.exists() or out_csv.is_symlink():
        raise SystemExit(f"{out_csv} already exists; preserve it and choose a new --csv path")

    rows = []
    for target, reference in read_targets(args.targets):
        ref = polymer_ca(reference, args.reference_numbering)
        reference_mse = sum(res[2] == "MSE" for residues in ref.values() for res in residues.values())
        per_program: dict[str, dict[int, dict]] = {}
        for label, folder in PROGRAMS:
            if folder not in args.programs:
                continue
            program_dir = args.root / folder / target
            csv_path = ranking_csv(program_dir) if program_dir.exists() else None
            if csv_path is None:
                print(f"{target} {label}: no ranking_scores.csv under {program_dir}, skipped")
                continue
            name = csv_path.name[: -len("_ranking_scores.csv")]
            job = job_of(program_dir)
            top = top_samples(csv_path)
            chosen = (every_sample(csv_path) if args.all_samples
                      else [(seed, sample, score) for seed, (sample, score) in sorted(top.items())])
            for seed, sample, score in chosen:
                path = model_cif(csv_path.parent, name, seed, sample)
                if path.suffix == ".zst":
                    raise SystemExit(f"{path} is compressed; rerun without --compress_large_output_files")
                pred = polymer_ca(path)
                multichain = max(len(pred), len(ref)) > 1
                tm = usalign(args.usalign, path, reference, multichain, fast=args.usalign_fast)
                if not pred or not ref:
                    chain_map = []
                elif multichain:
                    chain_map = tm["chain_map"]
                else:
                    chain_map = [(next(iter(pred)), next(iter(ref)))]
                lddt_map, added = (complete_chain_map(pred, ref, chain_map, args.residue_match) if multichain
                                   else (chain_map, 0))
                result = lddt(pred, ref, lddt_map, args.residue_match)
                if result["matched"] and result["mismatches"] > args.max_mismatch * result["matched"]:
                    raise SystemExit(
                        f"{target} {label} seed {seed}: {result['mismatches']} of {result['matched']} matched "
                        f"residues differ in name, so the residue numbers do not agree. Check the fold input's "
                        f"sequences against {reference}, or pass --residue-match align.")
                row = {
                    "target": target, "program": label, "seed": seed, "ranking_score": score,
                    "tm_score": tm["tm_ref"], "lddt": result["lddt"], "floor": "", "streamfold_minus_official": "",
                    "job": job, "sample": sample, "tm_score_by_prediction": tm["tm_pred"], "rmsd": tm["rmsd"],
                    "aligned_residues": tm["aligned"], "reference_residues": tm["len_ref"],
                    "predicted_residues": tm["len_pred"], "lddt_residues": result["residues"],
                    "lddt_pairs": result["pairs"], "resname_mismatches": result["mismatches"],
                    "reference_mse": reference_mse, "top_ranked": sample == top[seed][0],
                    "residue_match": args.residue_match,
                    "chain_map": format_map(chain_map), "lddt_chain_map": format_map(lddt_map),
                    "chain_pairs_added": added,
                    "usalign_options": tm["options"], "model_cif": str(path), "reference_cif": str(reference),
                }
                rows.append(row)
                if args.all_samples:
                    per_program.setdefault(label, {})[(seed, sample)] = row
                    continue
                per_program.setdefault(label, {})[seed] = row
                print(f"{target} {label} seed {seed} sample {sample}: ranking {score:.4f}  "
                      f"TM {tm['tm_ref']:.4f}  lDDT {result['lddt']:.4f}  chains {row['chain_map']}"
                      + (f"  (lDDT chains {row['lddt_chain_map']}, {added} added)" if added else ""))

        if not per_program:
            raise SystemExit(f"{target}: no scored samples from the selected programs")

        if args.all_samples:
            for label, by_sample in per_program.items():
                tms = sorted(r["tm_score"] for r in by_sample.values())
                print(f"{target} {label}: {len(tms)} samples, TM mean {np.mean(tms):.4f}, median "
                      f"{np.median(tms):.4f}, min {tms[0]:.4f}, max {tms[-1]:.4f}; sorted "
                      + " ".join(f"{t:.3f}" for t in tms))
            continue
        official = per_program.get(REFERENCE, {})
        floor = (max(r["tm_score"] for r in official.values()) - min(r["tm_score"] for r in official.values())
                 if len(official) >= 2 else "")
        for label, by_seed in per_program.items():
            for seed, row in by_seed.items():
                row["floor"] = floor
                if label.startswith("StreamFold") and seed in official:
                    row["streamfold_minus_official"] = row["tm_score"] - official[seed]["tm_score"]
            if by_seed:
                mean = {key: "" for key in TABLE_4B + EXTRA}
                mean.update({"target": target, "program": label, "seed": "mean", "floor": floor,
                             "job": next(iter(by_seed.values()))["job"]})
                for key in ("ranking_score", "tm_score", "lddt"):
                    mean[key] = float(np.mean([r[key] for r in by_seed.values()]))
                rows.append(mean)
                by_seed["mean"] = mean
        for label, by_seed in per_program.items():
            if official and by_seed and label.startswith("StreamFold"):
                by_seed["mean"]["streamfold_minus_official"] = (by_seed["mean"]["tm_score"]
                                                                - official["mean"]["tm_score"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TABLE_4B + EXTRA))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key, "")) for key in TABLE_4B + EXTRA})
    print(f"wrote {len(rows)} rows to {out_csv}")
    print("\n| " + " | ".join(TABLE_4B) + " |\n|" + "---|" * len(TABLE_4B))
    for row in rows:
        print("| " + " | ".join(fmt(row.get(key, "")) for key in TABLE_4B) + " |")


if __name__ == "__main__":
    sys.exit(main())
