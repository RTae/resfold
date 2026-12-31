#!/usr/bin/env python3
"""0-GPU OpenStructure (``ost compare-structures``) + CCP4 MonLib oligomer scorer CLI.

Scores each seed's top-ranked saved structure under a benchmark run directory against an
experimental mmCIF assembly reference (e.g., ``16k_8wht``, ``32k_9e7z``), writing per-seed
OpenStructure and geometry JSON files alongside ``ost_score_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.accuracy import score_structures  # noqa: E402
from tools.official_baseline import score_baseline  # noqa: E402

DEFAULT_OST_BIN = "/mnt/fuse4_data/tae/envs/openstructure/bin/ost"

OST_NUMERIC_KEYS: tuple[str, ...] = (
    "lddt",
    "bb_lddt",
    "qs_global",
    "qs_best",
    "dockq_wave",
    "dockq_ave",
    "tm_score",
    "rmsd",
)

SUMMARY_OST_KEYS: tuple[str, ...] = (
    "tm_score",
    "lddt",
    "bb_lddt",
    "qs_global",
    "qs_best",
    "dockq_wave",
    "dockq_ave",
    "rmsd",
)

SUMMARY_GEOM_KEYS: tuple[str, ...] = (
    "clashes_top",
    "bond_outliers_top",
    "angle_outliers_top",
)

SUMMARY_USALIGN_KEYS: tuple[str, ...] = (
    "usalign_tm_score",
    "usalign_rmsd",
    "usalign_ca_lddt",
)


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short=7", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _maybe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return None


def _maybe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    return None


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _resolve_ost_bin(ost_bin: str) -> str:
    path = Path(ost_bin)
    if path.is_file():
        return str(path)
    found = shutil.which(ost_bin)
    if found is not None:
        return found
    raise FileNotFoundError(f"OpenStructure executable not found: {ost_bin!r}")


def _parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"invalid integer seed {tok!r} in --seeds={raw!r}") from exc
        if val not in seeds:
            seeds.append(val)
    if not seeds:
        raise ValueError(f"--seeds must contain at least one integer seed, got {raw!r}")
    return seeds


def _locate_struct_root(run_dir: Path, model: str, arm: str, case: str, seed: int) -> tuple[Path, Path]:
    """Return ``(struct_root, ranking_csv)`` for ``seed``, trying ``structures/<case>`` then single child."""
    seed_dir = run_dir / model / arm / case / f"seed-{seed}"
    structures_parent = seed_dir / "structures"
    preferred = structures_parent / case
    if preferred.is_dir():
        csvs = sorted(preferred.glob("*_ranking_scores.csv"))
        if len(csvs) == 1:
            return preferred, csvs[0]
        if len(csvs) > 1:
            raise FileNotFoundError(f"multiple *_ranking_scores.csv files under {preferred}: {csvs}")

    if structures_parent.is_dir():
        csvs = sorted(structures_parent.glob("*/*_ranking_scores.csv"))
        if len(csvs) == 1:
            return csvs[0].parent, csvs[0]
        if len(csvs) > 1:
            raise FileNotFoundError(f"multiple *_ranking_scores.csv directories under {structures_parent}: {csvs}")

    raise FileNotFoundError(
        f"no *_ranking_scores.csv found under {preferred} or single child of {structures_parent}"
    )


def _select_top_sample(csv_path: Path, seed: int) -> tuple[int, float]:
    """Select highest ``ranking_score`` sample for ``seed`` (ties keep first sample)."""
    best_sample: int | None = None
    best_score = -math.inf
    for row_seed, sample_idx, r_score in score_structures.every_sample(csv_path):
        if row_seed != seed:
            continue
        if best_sample is None or r_score > best_score:
            best_sample = sample_idx
            best_score = float(r_score)
    if best_sample is None:
        raise KeyError(f"seed {seed} missing in {csv_path}")
    return best_sample, best_score


def _resolve_model_cif(struct_root: Path, name: str, seed: int, sample: int) -> Path:
    try:
        return score_structures.model_cif(struct_root, name, seed, sample)
    except SystemExit as exc:
        raise FileNotFoundError(str(exc)) from exc


def _list_len_or_none(value: Any) -> int | None:
    if isinstance(value, list):
        return len(value)
    return None


def parse_ost_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract OpenStructure ``compare-structures`` JSON metrics defensively."""
    block: Mapping[str, Any] = payload
    res = payload.get("result")
    if isinstance(res, Mapping) and res:
        first_model = next(iter(res.values()))
        if isinstance(first_model, Mapping) and first_model:
            first_ref = next(iter(first_model.values()))
            if isinstance(first_ref, Mapping):
                block = first_ref

    raw_status = block.get("status")
    if raw_status is None:
        raw_status = payload.get("status")

    raw_lddt = block.get("lddt")
    lddt_val = _maybe_float(raw_lddt.get("lddt") if isinstance(raw_lddt, Mapping) else raw_lddt)
    raw_bb_lddt = block.get("bb_lddt")
    bb_lddt_val = _maybe_float(raw_bb_lddt.get("lddt") if isinstance(raw_bb_lddt, Mapping) else raw_bb_lddt)

    chain_mapping = block.get("chain_mapping")
    if chain_mapping is None:
        chain_mapping = payload.get("chain_mapping")

    return {
        "status": str(raw_status) if raw_status is not None else None,
        "lddt": lddt_val,
        "bb_lddt": bb_lddt_val,
        "qs_global": _maybe_float(block.get("qs_global")),
        "qs_best": _maybe_float(block.get("qs_best")),
        "dockq_wave": _maybe_float(block.get("dockq_wave")),
        "dockq_ave": _maybe_float(block.get("dockq_ave")),
        "tm_score": _maybe_float(block.get("tm_score")),
        "rmsd": _maybe_float(block.get("rmsd")),
        "chain_mapping": chain_mapping,
        "ost_model_clashes": _list_len_or_none(block.get("model_clashes")),
        "ost_model_bad_bonds": _list_len_or_none(block.get("model_bad_bonds")),
        "ost_model_bad_angles": _list_len_or_none(block.get("model_bad_angles")),
    }


def _is_ost_error_status(raw_status: Any) -> bool:
    return raw_status is not None and str(raw_status).strip().upper() == "ERROR"


def _has_parsed_ost_metrics(parsed: Mapping[str, Any]) -> bool:
    return any(parsed.get(key) is not None for key in OST_NUMERIC_KEYS)


def _try_load_cached_ost(ost_json_path: Path, *, stereochecks: bool | None = None) -> dict[str, Any] | None:
    if not ost_json_path.is_file():
        return None
    try:
        payload = json.loads(ost_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    if _is_ost_error_status(payload.get("status")):
        return None
    if stereochecks is not None:
        raw_args = payload.get("arguments")
        if isinstance(raw_args, Mapping) and isinstance(raw_args.get("lddt_no_stereochecks"), bool):
            if raw_args["lddt_no_stereochecks"] != (not stereochecks):
                return None
    parsed = parse_ost_payload(payload)
    if _is_ost_error_status(parsed.get("status")) or not _has_parsed_ost_metrics(parsed):
        return None
    return parsed


def _try_load_cached_usalign(usalign_json_path: Path) -> dict[str, Any] | None:
    if not usalign_json_path.is_file():
        return None
    try:
        payload = json.loads(usalign_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    if payload.get("usalign_status") != "ok":
        return None
    if not isinstance(payload.get("ost_chain_mapping_args"), list):
        return None
    return dict(payload)


def _chain_residue_seq(residues: Mapping[str, tuple[str, Any, str]]) -> tuple[str, ...]:
    return tuple(residues[num][0] for num in score_structures.ordered(dict(residues)))


def _complete_chain_map_scalable(
    pred_ca: Mapping[Any, Any],
    ref_ca: Mapping[Any, Any],
    raw_chain_map: Sequence[tuple[Any, Any]],
    residue_match: str,
) -> tuple[list[tuple[Any, Any]], int]:
    """Complete unpaired chains without factorial blow-up on large homo-oligomers."""
    pairs: list[tuple[Any, Any]] = []
    for pred_key, ref_key in raw_chain_map:
        p = score_structures.structure_key(pred_ca, *pred_key)
        r = score_structures.structure_key(ref_ca, *ref_key)
        if p is not None and r is not None:
            pairs.append((p, r))

    pred_seqs = {k: _chain_residue_seq(v) for k, v in pred_ca.items()}
    ref_seqs = {k: _chain_residue_seq(v) for k, v in ref_ca.items()}

    def _same_seq(p_key: Any, r_key: Any) -> bool:
        if pred_seqs[p_key] == ref_seqs[r_key]:
            return True
        return score_structures.sequence_identity(pred_ca[p_key], ref_ca[r_key]) >= score_structures.SAME_SEQUENCE

    released = [
        idx
        for idx, (p, r) in enumerate(pairs)
        if pred_seqs[p] != ref_seqs[r]
        and score_structures.name_mismatches(pred_ca[p], ref_ca[r], residue_match)
        and not _same_seq(p, r)
    ]
    kept_pred = {p for idx, (p, _) in enumerate(pairs) if idx not in released}
    free_pred = [k for k in pred_ca if k not in kept_pred]
    free_ref = [k for k in ref_ca if k not in {r for _, r in pairs}]
    if not free_ref and not released:
        return pairs, 0
    if len(released) + len(free_ref) <= 5:
        return score_structures.complete_chain_map(dict(pred_ca), dict(ref_ca), list(raw_chain_map), residue_match)

    # Greedy 1-to-1 sequence-compatible pairing avoids O(k^k) Cartesian scans on 60-mers.
    available = list(free_pred)
    out_pairs = list(pairs)
    added = 0
    for idx in released:
        orig_p, r = pairs[idx]
        match_p = next((q for q in available if _same_seq(q, r)), None)
        if match_p is not None:
            available.remove(match_p)
            out_pairs[idx] = (match_p, r)
            if match_p != orig_p:
                added += 1
    for r in free_ref:
        match_p = next((q for q in available if _same_seq(q, r)), None)
        if match_p is not None:
            available.remove(match_p)
            out_pairs.append((match_p, r))
            added += 1
        else:
            out_pairs.append((None, r))
    return out_pairs, added


def _run_usalign_chain_map(
    *,
    usalign_bin: str,
    top_cif: Path,
    ref_cif: Path,
    usalign_fast: bool,
    timeout_s: float,
    residue_match: str,
    reference_numbering: str,
) -> dict[str, Any]:
    pred_ca = score_structures.polymer_ca(top_cif, "label")
    ref_ca = score_structures.polymer_ca(ref_cif, reference_numbering)
    multichain = max(len(pred_ca), len(ref_ca)) > 1
    options = ["-mm", "1", "-ter", "0"] if multichain else []
    if usalign_fast:
        options.append("-fast")
    cmd = [usalign_bin, str(top_cif), str(ref_cif), "-outfmt", "2", *options]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    elapsed_s = round(time.monotonic() - t0, 3)
    rows = [line.split("\t") for line in proc.stdout.splitlines() if line and not line.startswith("#")]
    if proc.returncode != 0 or not rows or len(rows[0]) < 11:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        snippet = detail[0][:300] if detail else "no output"
        raise RuntimeError(f"US-align failed (rc={proc.returncode}): {snippet}")
    first = rows[0]

    def _chains(name: str, path: Path) -> list[tuple[str | None, str]]:
        rest = name[len(str(path)) + 1 :] if name.startswith(f"{path}:") else name.split(":", 1)[-1]
        out: list[tuple[str | None, str]] = []
        for token in rest.split(":"):
            model_id, chain_id = token.split(",", 1) if "," in token else (None, token)
            out.append((model_id, chain_id))
        return out

    raw_chain_map = list(zip(_chains(first[0], top_cif), _chains(first[1], ref_cif), strict=False))
    if not pred_ca or not ref_ca:
        lddt_map: list[tuple[Any, Any]] = []
        added = 0
    elif multichain:
        lddt_map, added = _complete_chain_map_scalable(pred_ca, ref_ca, raw_chain_map, residue_match)
    else:
        lddt_map = [(next(iter(pred_ca)), next(iter(ref_ca)))]
        added = 0
    l_stats = score_structures.lddt(pred_ca, ref_ca, lddt_map, residue_match)

    # Deduplicate 1-to-1 ref:mdl pairs for OpenStructure -c injection.
    seen_ref: set[str] = set()
    seen_mdl: set[str] = set()
    ost_pairs: list[str] = []
    for pred_key, ref_key in lddt_map:
        if pred_key is None or ref_key is None:
            continue
        mdl_c = str(pred_key[1])
        ref_c = str(ref_key[1])
        if not mdl_c or not ref_c or ref_c in seen_ref or mdl_c in seen_mdl:
            continue
        seen_ref.add(ref_c)
        seen_mdl.add(mdl_c)
        ost_pairs.append(f"{ref_c}:{mdl_c}")

    return {
        "usalign_status": "ok",
        "usalign_elapsed_s": elapsed_s,
        "usalign_options": " ".join(options) or "(default)",
        "usalign_tm_score": float(first[3]),
        "usalign_tm_score_by_prediction": float(first[2]),
        "usalign_rmsd": float(first[4]),
        "usalign_aligned_residues": int(first[10]),
        "usalign_reference_residues": int(first[9]),
        "usalign_predicted_residues": int(first[8]),
        "usalign_ca_lddt": _maybe_float(l_stats["lddt"]),
        "usalign_lddt_matched_residues": int(l_stats["matched"]),
        "usalign_lddt_reference_residues": int(l_stats["residues"]),
        "usalign_lddt_mismatches": int(l_stats["mismatches"]),
        "usalign_chain_pairs_added": int(added),
        "usalign_mapped_chains": len(ost_pairs),
        "ost_chain_mapping_args": ost_pairs,
    }


def _try_load_cached_geom(geom_json_path: Path) -> dict[str, Any] | None:
    if not geom_json_path.is_file():
        return None
    try:
        payload = json.loads(geom_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        return None
    if payload.get("geometry_status") != "ok":
        return None
    return dict(payload)


def _print_ost_help(ost_bin: str, *, timeout_s: float) -> bool:
    exe = _resolve_ost_bin(ost_bin)
    proc = subprocess.run(
        [exe, "compare-structures", "--help"],
        capture_output=True,
        text=True,
        timeout=min(timeout_s, 60.0),
        check=False,
    )
    print(f"=== {exe} compare-structures --help (rc={proc.returncode}) ===", flush=True)
    if proc.stdout:
        print(proc.stdout.rstrip("\n"), flush=True)
    if proc.stderr:
        print(proc.stderr.rstrip("\n"), flush=True)
    print("=== end ost compare-structures --help ===", flush=True)
    return proc.returncode == 0


def _aggregate_stats(values: Sequence[float | int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None or isinstance(val, bool):
        return "-"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return "nan" if math.isnan(val) else f"{val:.{digits}f}"
    return str(val)


def _format_table(rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]) -> str:
    lines = [
        "| seed | sample | rank | status | TM | lDDT | bb-lDDT | QS-glob | DockQ-w | geom (clash/bond/ang) |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        if r.get("geometry_status") == "ok":
            geom_str = (
                f"{_fmt_num(r.get('clashes_top'), 0)}/"
                f"{_fmt_num(r.get('bond_outliers_top'), 0)}/"
                f"{_fmt_num(r.get('angle_outliers_top'), 0)}"
            )
        else:
            geom_str = str(r.get("geometry_status") or "-")
        lines.append(
            f"| {r['seed']} | {_fmt_num(r.get('top_sample'), 0)} | {_fmt_num(r.get('top_ranking_score'))} | "
            f"{r['status']} | {_fmt_num(r.get('tm_score'))} | {_fmt_num(r.get('lddt'))} | "
            f"{_fmt_num(r.get('bb_lddt'))} | {_fmt_num(r.get('qs_global'))} | "
            f"{_fmt_num(r.get('dockq_wave'))} | {geom_str} |"
        )
    metrics = summary["metrics"]
    lines.append(
        f"Summary: {summary['n_ok']}/{summary['n_seeds']} ok ({summary['n_failed']} failed) | "
        f"TM med={_fmt_num(metrics['tm_score']['median'])} "
        f"[{_fmt_num(metrics['tm_score']['min'])}, {_fmt_num(metrics['tm_score']['max'])}] | "
        f"lDDT med={_fmt_num(metrics['lddt']['median'])} | "
        f"bb-lDDT med={_fmt_num(metrics['bb_lddt']['median'])} | "
        f"QS-glob med={_fmt_num(metrics['qs_global']['median'])} | "
        f"DockQ-w med={_fmt_num(metrics['dockq_wave']['median'])}"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="0-GPU OpenStructure (ost compare-structures) + CCP4 MonLib oligomer scorer CLI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Run output root directory")
    parser.add_argument("--model", default="af3", help="Model subfolder under --run-dir")
    parser.add_argument("--arm", default="virtualfold_bf16_force_ooc", help="Arm subfolder under --model")
    parser.add_argument("--case", default=None, help="Case folder name (e.g. 16k_8wht, 32k_9e7z)")
    parser.add_argument("--seeds", default="1,2,3", help="Comma-separated integer seed list")
    parser.add_argument("--reference-cif", type=Path, default=None, help="Experimental reference assembly mmCIF")
    parser.add_argument("--ost-bin", default=DEFAULT_OST_BIN, help="Path or command name for OpenStructure ost CLI")
    parser.add_argument("--monlib", type=Path, default=None, help="Optional pinned CCP4 MonLib directory")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <run-dir>/ost_score)")
    parser.add_argument("--ost-timeout-s", type=float, default=1800.0, help="Per-seed ost subprocess timeout in seconds")
    parser.add_argument(
        "--ost-extra-args",
        default="",
        help="Optional whitespace-separated extra flags appended to ost compare-structures",
    )
    parser.add_argument(
        "--stereochecks",
        action="store_true",
        help="Run OpenStructure default stereochecked global lDDT (omit --lddt-no-stereochecks)",
    )
    parser.add_argument(
        "--skip-ost-tm-score",
        action="store_true",
        help="Omit --tm-score from ost compare-structures (avoids slow un-fast internal USalign on large oligomers)",
    )
    parser.add_argument(
        "--usalign-chain-map",
        action="store_true",
        help="Run external USalign first for TM-score + CA lDDT and inject its 1-to-1 chain mapping into ost via -c",
    )
    parser.add_argument(
        "--usalign-bin",
        default=score_structures.DEFAULT_USALIGN,
        help="Path or command name for external USalign when --usalign-chain-map is enabled",
    )
    parser.add_argument(
        "--usalign-fast",
        action="store_true",
        help="Pass -fast to external USalign when --usalign-chain-map is enabled",
    )
    parser.add_argument(
        "--usalign-timeout-s",
        type=float,
        default=1800.0,
        help="Per-seed external USalign timeout in seconds",
    )
    parser.add_argument(
        "--residue-match",
        choices=("number", "align"),
        default="number",
        help="Residue matching mode for external USalign CA lDDT",
    )
    parser.add_argument(
        "--reference-numbering",
        choices=("label", "auth"),
        default="label",
        help="Reference residue numbering column for external USalign CA lDDT",
    )
    parser.add_argument(
        "--allow-broken-polymer-links",
        action="store_true",
        help="Repair stretched consecutive polymer links from pinned CCP4 links_and_mods.cif so geometry counts them as outliers",
    )
    parser.add_argument(
        "--print-ost-help",
        action="store_true",
        help="Run 'ost compare-structures --help' and print output before scoring",
    )
    parser.add_argument(
        "--print-ost-help-only",
        action="store_true",
        help="Run 'ost compare-structures --help', print output, and exit without scoring",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing valid seed-<N>_ost.json and geometry_status=='ok' seed-<N>_geom.json",
    )
    return parser


def _score_one_seed(
    *,
    seed: int,
    run_dir: Path,
    model: str,
    arm: str,
    case: str,
    ref_cif: Path,
    ost_bin: str,
    monlib: Path | None,
    out_dir: Path,
    ost_timeout_s: float,
    extra_args: Sequence[str],
    resume: bool,
    stereochecks: bool = False,
    skip_ost_tm_score: bool = False,
    usalign_chain_map: bool = False,
    usalign_bin: str = score_structures.DEFAULT_USALIGN,
    usalign_fast: bool = False,
    usalign_timeout_s: float = 1800.0,
    residue_match: str = "number",
    reference_numbering: str = "label",
    allow_broken_polymer_links: bool = False,
) -> dict[str, Any]:
    ost_json_path = out_dir / f"seed-{seed}_ost.json"
    usalign_json_path = out_dir / f"seed-{seed}_usalign.json"
    geom_json_path = out_dir / f"seed-{seed}_geom.json"
    row: dict[str, Any] = {
        "seed": seed,
        "status": "error",
        "error": None,
        "struct_root": None,
        "ranking_csv": None,
        "top_sample": None,
        "top_ranking_score": None,
        "model_cif": None,
        "reference_cif": str(ref_cif),
        "ost_json": str(ost_json_path),
        "ost_stereochecks": bool(stereochecks),
        "ost_status": "skipped",
        "ost_raw_status": None,
        "ost_returncode": None,
        "ost_resumed": False,
        "ost_elapsed_s": None,
        "lddt": None,
        "bb_lddt": None,
        "qs_global": None,
        "qs_best": None,
        "dockq_wave": None,
        "dockq_ave": None,
        "tm_score": None,
        "rmsd": None,
        "chain_mapping": None,
        "ost_model_clashes": None,
        "ost_model_bad_bonds": None,
        "ost_model_bad_angles": None,
        "usalign_json": str(usalign_json_path) if usalign_chain_map else None,
        "usalign_status": "not_requested" if not usalign_chain_map else "skipped",
        "usalign_resumed": False,
        "usalign_elapsed_s": None,
        "usalign_options": None,
        "usalign_tm_score": None,
        "usalign_rmsd": None,
        "usalign_ca_lddt": None,
        "usalign_mapped_chains": None,
        "geom_json": str(geom_json_path) if monlib is not None else None,
        "geom_resumed": False,
        "geometry_status": "not_requested" if monlib is None else "skipped",
        "repaired_polymer_links": None,
        "clashes_top": None,
        "bond_outliers_top": None,
        "angle_outliers_top": None,
        "clashes_max": None,
        "bond_outliers_max": None,
        "angle_outliers_max": None,
    }

    errors: list[str] = []
    try:
        struct_root, csv_path = _locate_struct_root(run_dir, model, arm, case, seed)
        row["struct_root"] = str(struct_root)
        row["ranking_csv"] = str(csv_path)
        name = csv_path.name.removesuffix("_ranking_scores.csv")
        top_sample, top_score = _select_top_sample(csv_path, seed)
        row["top_sample"] = int(top_sample)
        row["top_ranking_score"] = float(top_score)
        top_cif = _resolve_model_cif(struct_root, name, seed, top_sample)
        row["model_cif"] = str(top_cif)
    except Exception as exc:
        row["error"] = f"structure discovery failed: {exc}"
        return row

    # 0. Optional external USalign pre-alignment + 1-to-1 chain mapping for large oligomers
    usalign_ok = True
    injected_chain_args: list[str] = []
    if usalign_chain_map:
        usalign_ok = False
        cached_usalign = _try_load_cached_usalign(usalign_json_path) if resume else None
        if cached_usalign is not None:
            usalign_doc = cached_usalign
            row["usalign_resumed"] = True
            usalign_ok = True
        else:
            try:
                usalign_doc = _run_usalign_chain_map(
                    usalign_bin=usalign_bin,
                    top_cif=top_cif,
                    ref_cif=ref_cif,
                    usalign_fast=usalign_fast,
                    timeout_s=usalign_timeout_s,
                    residue_match=residue_match,
                    reference_numbering=reference_numbering,
                )
                usalign_ok = True
            except subprocess.TimeoutExpired:
                usalign_doc = {
                    "usalign_status": "timeout",
                    "usalign_elapsed_s": round(usalign_timeout_s, 3),
                    "ost_chain_mapping_args": [],
                }
                errors.append(f"US-align timed out after {usalign_timeout_s}s")
            except Exception as exc:
                usalign_doc = {
                    "usalign_status": f"error: {exc}",
                    "ost_chain_mapping_args": [],
                }
                errors.append(f"US-align failed: {exc}")
            _write_json_atomic(
                usalign_json_path,
                {
                    "seed": seed,
                    "top_sample": int(top_sample),
                    "model_cif": str(top_cif),
                    "reference_cif": str(ref_cif),
                    **usalign_doc,
                },
            )
        row["usalign_status"] = str(usalign_doc.get("usalign_status") or "error")
        row["usalign_elapsed_s"] = _maybe_float(usalign_doc.get("usalign_elapsed_s"))
        row["usalign_options"] = usalign_doc.get("usalign_options")
        row["usalign_tm_score"] = _maybe_float(usalign_doc.get("usalign_tm_score"))
        row["usalign_rmsd"] = _maybe_float(usalign_doc.get("usalign_rmsd"))
        row["usalign_ca_lddt"] = _maybe_float(usalign_doc.get("usalign_ca_lddt"))
        row["usalign_mapped_chains"] = _maybe_int(usalign_doc.get("usalign_mapped_chains"))
        if usalign_ok:
            injected_chain_args = [str(item) for item in usalign_doc.get("ost_chain_mapping_args") or []]

    # 1. OpenStructure compare-structures
    ost_ok = False
    cached_ost = _try_load_cached_ost(ost_json_path, stereochecks=stereochecks) if resume else None
    if cached_ost is not None:
        row["ost_resumed"] = True
        row["ost_status"] = "ok"
        row["ost_returncode"] = 0
        row["ost_raw_status"] = cached_ost["status"]
        for key in OST_NUMERIC_KEYS:
            row[key] = cached_ost[key]
        row["chain_mapping"] = cached_ost["chain_mapping"]
        row["ost_model_clashes"] = cached_ost["ost_model_clashes"]
        row["ost_model_bad_bonds"] = cached_ost["ost_model_bad_bonds"]
        row["ost_model_bad_angles"] = cached_ost["ost_model_bad_angles"]
        ost_ok = True
    elif usalign_chain_map and not usalign_ok:
        row["ost_status"] = "skipped_after_usalign_error"
    else:
        try:
            ost_exe = _resolve_ost_bin(ost_bin)
        except FileNotFoundError as exc:
            row["ost_status"] = "error"
            errors.append(str(exc))
            ost_exe = None

        if ost_exe is not None:
            cmd = [
                ost_exe,
                "compare-structures",
                "-m",
                str(top_cif),
                "-r",
                str(ref_cif),
                "--fault-tolerant",
                "--lddt",
            ]
            if not stereochecks:
                cmd.append("--lddt-no-stereochecks")
            cmd.extend([
                "--bb-lddt",
                "--qs-score",
                "--dockq",
            ])
            if not skip_ost_tm_score:
                cmd.append("--tm-score")
            if injected_chain_args:
                cmd.extend(["-c", *injected_chain_args])
            cmd.extend([
                "-o",
                str(ost_json_path),
                *extra_args,
            ])
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=ost_timeout_s,
                    check=False,
                )
                row["ost_elapsed_s"] = round(time.monotonic() - t0, 3)
                row["ost_returncode"] = int(proc.returncode)
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip().splitlines()
                    snippet = detail[0][:300] if detail else "no output"
                    row["ost_status"] = "error"
                    errors.append(f"ost exited {proc.returncode}: {snippet}")
                elif not ost_json_path.is_file():
                    row["ost_status"] = "error"
                    errors.append(f"ost exited 0 without writing {ost_json_path}")
                else:
                    try:
                        payload = json.loads(ost_json_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        row["ost_status"] = "error"
                        errors.append(f"invalid JSON in {ost_json_path}: {exc}")
                    else:
                        if not isinstance(payload, Mapping):
                            row["ost_status"] = "error"
                            errors.append(f"expected JSON object in {ost_json_path}, got {type(payload).__name__}")
                        else:
                            parsed = parse_ost_payload(payload)
                            row["ost_raw_status"] = parsed["status"]
                            for key in OST_NUMERIC_KEYS:
                                row[key] = parsed[key]
                            row["chain_mapping"] = parsed["chain_mapping"]
                            row["ost_model_clashes"] = parsed["ost_model_clashes"]
                            row["ost_model_bad_bonds"] = parsed["ost_model_bad_bonds"]
                            row["ost_model_bad_angles"] = parsed["ost_model_bad_angles"]
                            if _is_ost_error_status(payload.get("status")) or _is_ost_error_status(parsed["status"]):
                                row["ost_status"] = "error"
                                errors.append(f"ost JSON reported status={parsed['status']!r}")
                            elif not _has_parsed_ost_metrics(parsed):
                                row["ost_status"] = "empty_metrics"
                                errors.append(f"ost JSON contained no finite metrics: {ost_json_path}")
                            else:
                                row["ost_status"] = "ok"
                                ost_ok = True
            except subprocess.TimeoutExpired as exc:
                row["ost_elapsed_s"] = round(time.monotonic() - t0, 3)
                row["ost_status"] = "timeout"
                raw_err = exc.stderr or exc.stdout or ""
                if isinstance(raw_err, bytes):
                    raw_err = raw_err.decode("utf-8", errors="replace")
                first = raw_err.strip().splitlines()[0][:200] if raw_err.strip() else "timed out"
                errors.append(f"ost timed out after {ost_timeout_s}s: {first}")

    # 2. CCP4 MonLib geometry scoring
    geom_ok = True
    if monlib is not None:
        cached_geom = _try_load_cached_geom(geom_json_path) if resume else None
        if cached_geom is not None:
            geom = cached_geom
            row["geom_resumed"] = True
        else:
            try:
                if allow_broken_polymer_links:
                    geom = score_baseline._score_geometry_for_seed(
                        struct_root,
                        seed,
                        top_sample,
                        monlib,
                        allow_broken_polymer_links=True,
                    )
                else:
                    geom = score_baseline._score_geometry_for_seed(struct_root, seed, top_sample, monlib)
            except (Exception, SystemExit) as exc:
                geom = {
                    "geometry_status": f"error: {exc}",
                    "clashes_top": None,
                    "bond_outliers_top": None,
                    "angle_outliers_top": None,
                    "clashes_max": None,
                    "bond_outliers_max": None,
                    "angle_outliers_max": None,
                }
            _write_json_atomic(
                geom_json_path,
                {
                    "seed": seed,
                    "top_sample": int(top_sample),
                    "struct_root": str(struct_root),
                    "monlib": str(monlib),
                    "allow_broken_polymer_links": bool(allow_broken_polymer_links),
                    **geom,
                },
            )
        row["geometry_status"] = str(geom.get("geometry_status") or "error")
        row["repaired_polymer_links"] = _maybe_int(geom.get("repaired_polymer_links"))
        row["clashes_top"] = _maybe_int(geom.get("clashes_top"))
        row["bond_outliers_top"] = _maybe_int(geom.get("bond_outliers_top"))
        row["angle_outliers_top"] = _maybe_int(geom.get("angle_outliers_top"))
        row["clashes_max"] = _maybe_int(geom.get("clashes_max"))
        row["bond_outliers_max"] = _maybe_int(geom.get("bond_outliers_max"))
        row["angle_outliers_max"] = _maybe_int(geom.get("angle_outliers_max"))
        geom_ok = row["geometry_status"] == "ok"
        if not geom_ok:
            errors.append(f"geometry_status={row['geometry_status']!r}")

    if usalign_ok and ost_ok and geom_ok:
        row["status"] = "ok"
    else:
        row["status"] = "error"
        row["error"] = "; ".join(errors) if errors else "seed scoring failed"
    return row


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ost_timeout_s <= 0:
        parser.error(f"--ost-timeout-s must be > 0, got {args.ost_timeout_s}")
    if args.usalign_timeout_s <= 0:
        parser.error(f"--usalign-timeout-s must be > 0, got {args.usalign_timeout_s}")

    if args.print_ost_help or args.print_ost_help_only:
        try:
            help_ok = _print_ost_help(args.ost_bin, timeout_s=float(args.ost_timeout_s))
        except Exception as exc:
            print(f"ERROR: failed to run ost compare-structures --help: {exc}", file=sys.stderr)
            if args.print_ost_help_only:
                return 1
        else:
            if args.print_ost_help_only:
                return 0 if help_ok else 1

    missing = [
        flag
        for flag, val in (
            ("--run-dir", args.run_dir),
            ("--case", args.case),
            ("--reference-cif", args.reference_cif),
        )
        if val is None or (isinstance(val, str) and not val.strip())
    ]
    if missing:
        parser.error(f"missing required argument(s): {', '.join(missing)}")

    seeds = _parse_seeds(args.seeds)
    run_dir = Path(args.run_dir)
    ref_cif = Path(args.reference_cif)
    if not ref_cif.is_file():
        print(f"ERROR: --reference-cif not found: {ref_cif}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir is not None else (run_dir / "ost_score")
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_args = shlex.split(args.ost_extra_args) if args.ost_extra_args else []
    monlib = Path(args.monlib) if args.monlib is not None else None

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        print(
            f"[score_oligomer_ost] START case={args.case} model={args.model} arm={args.arm} seed={seed}",
            flush=True,
        )
        row = _score_one_seed(
            seed=seed,
            run_dir=run_dir,
            model=args.model,
            arm=args.arm,
            case=args.case,
            ref_cif=ref_cif,
            ost_bin=args.ost_bin,
            monlib=monlib,
            out_dir=out_dir,
            ost_timeout_s=float(args.ost_timeout_s),
            extra_args=extra_args,
            resume=bool(args.resume),
            stereochecks=bool(args.stereochecks),
            skip_ost_tm_score=bool(args.skip_ost_tm_score),
            usalign_chain_map=bool(args.usalign_chain_map),
            usalign_bin=args.usalign_bin,
            usalign_fast=bool(args.usalign_fast),
            usalign_timeout_s=float(args.usalign_timeout_s),
            residue_match=args.residue_match,
            reference_numbering=args.reference_numbering,
            allow_broken_polymer_links=bool(args.allow_broken_polymer_links),
        )
        rows.append(row)
        print(
            f"[score_oligomer_ost] DONE seed={seed} status={row['status']} "
            f"ost={row['ost_status']}(resumed={row['ost_resumed']}) "
            f"usalign={row['usalign_status']} geom={row['geometry_status']} "
            f"tm={_fmt_num(row['tm_score'])} usalign_tm={_fmt_num(row['usalign_tm_score'])} "
            f"lddt={_fmt_num(row['lddt'])} qs={_fmt_num(row['qs_global'])}",
            flush=True,
        )

    n_ok = sum(1 for r in rows if r["status"] == "ok")
    n_failed = len(rows) - n_ok
    metrics_agg: dict[str, dict[str, Any]] = {}
    for key in SUMMARY_OST_KEYS:
        vals = [float(r[key]) for r in rows if r["ost_status"] == "ok" and r.get(key) is not None]
        metrics_agg[key] = _aggregate_stats(vals)
    if args.usalign_chain_map:
        for key in SUMMARY_USALIGN_KEYS:
            vals = [float(r[key]) for r in rows if r["usalign_status"] == "ok" and r.get(key) is not None]
            metrics_agg[key] = _aggregate_stats(vals)
    for key in SUMMARY_GEOM_KEYS:
        vals = [int(r[key]) for r in rows if r["geometry_status"] == "ok" and r.get(key) is not None]
        metrics_agg[key] = _aggregate_stats(vals)

    summary_block: dict[str, Any] = {
        "n_seeds": len(rows),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "all_ok": n_failed == 0 and len(rows) > 0,
        "metrics": metrics_agg,
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "scorer": "score_oligomer_ost",
        "commit": _git_commit(),
        "hostname": socket.gethostname(),
        "run_dir": str(run_dir),
        "model": args.model,
        "arm": args.arm,
        "case": args.case,
        "seeds": seeds,
        "reference_cif": str(ref_cif),
        "ost_bin": args.ost_bin,
        "ost_extra_args": extra_args,
        "ost_timeout_s": float(args.ost_timeout_s),
        "ost_stereochecks": bool(args.stereochecks),
        "skip_ost_tm_score": bool(args.skip_ost_tm_score),
        "usalign_chain_map": bool(args.usalign_chain_map),
        "usalign_bin": args.usalign_bin if args.usalign_chain_map else None,
        "usalign_fast": bool(args.usalign_fast) if args.usalign_chain_map else None,
        "allow_broken_polymer_links": bool(args.allow_broken_polymer_links),
        "monlib": str(monlib) if monlib is not None else None,
        "resume": bool(args.resume),
        "out_dir": str(out_dir),
        "summary": summary_block,
        "per_seed": rows,
    }
    summary_path = out_dir / "ost_score_summary.json"
    _write_json_atomic(summary_path, payload)

    print(_format_table(rows, summary_block), flush=True)
    print(f"Wrote {summary_path}", flush=True)
    return 0 if summary_block["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
