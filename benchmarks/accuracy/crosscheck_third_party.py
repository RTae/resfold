#!/usr/bin/env python3
"""Independent third-party structure cross-check for saved fold predictions.

Evaluates all samples (or top-1) of saved model directories against experimental mmCIF references using:
- US-align (TM-score, RMSD) and residue-aligned CA lDDT (``score_baseline`` / ``score_structures``);
- Third-party ``DockQ`` v2 CLI (``--dockq-bin``: ``GlobalDockQ``, mean DockQ/fnat/iRMSD/LRMSD, interface pass rate);
- Pinned CCP4 ``monlib`` + Gemmi ``0.7.5`` local covalent geometry (``--monlib``);
- Optional CASP16 OpenStructure ``ost compare-structures`` CLI (``--ost-cmd``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.accuracy import geometry_resources, score_interfaces_ligands, score_structures  # noqa: E402
from tools.official_baseline import score_baseline  # noqa: E402
from tools.official_baseline._common import write_json_atomic  # noqa: E402

DOCKQ_PASS_THRESHOLD = score_interfaces_ligands.DOCKQ_SUCCESS

CSV_COLUMNS = (
    "label",
    "group",
    "seed",
    "sample",
    "top_ranked",
    "ranking_score",
    "tm_score",
    "rmsd",
    "ca_lddt",
    "lddt_matched_residues",
    "lddt_reference_residues",
    "dockq_status",
    "dockq_global",
    "dockq_mean",
    "dockq_min",
    "fnat_mean",
    "irmsd_mean",
    "lrmsd_mean",
    "interfaces_total",
    "interfaces_pass",
    "dockq_pass_rate",
    "ost_status",
    "ost_lddt",
    "ost_bb_lddt",
    "ost_qs_global",
    "ost_qs_best",
    "ost_dockq_wave",
    "ost_dockq_ave",
    "ost_tm_score",
    "geometry_status",
    "clashes_top",
    "clashes_max",
    "bond_outliers_top",
    "bond_outliers_max",
    "angle_outliers_top",
    "angle_outliers_max",
    "model_cif",
    "reference_cif",
)


@dataclass(frozen=True)
class EntrySpec:
    """One saved model folder and reference mmCIF target for third-party scoring."""

    label: str
    struct_root: Path
    reference_cif: Path
    seed: int = 1
    group: str = "default"


def _maybe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return None if not math.isfinite(v) else v
    return None


def _first_present(row: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in row and row[key] is not None:
            return _maybe_float(row[key])
    return None


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def _log_progress(msg: str) -> None:
    print(f"[crosscheck] {msg}", flush=True)


def parse_entry_spec(text: str, *, default_seed: int = 1) -> EntrySpec:
    """Parse ``LABEL:STRUCT_ROOT:REFERENCE_CIF[:GROUP[:SEED]]`` and verify paths exist."""
    parts = text.split(":")
    if len(parts) not in (3, 4, 5):
        raise ValueError(
            f"entry must be LABEL:STRUCT_ROOT:REFERENCE_CIF[:GROUP[:SEED]], got {text!r}"
        )
    label = parts[0].strip()
    struct_root = Path(parts[1].strip())
    reference_cif = Path(parts[2].strip())
    group = parts[3].strip() if len(parts) >= 4 and parts[3].strip() else "default"
    seed = int(parts[4].strip()) if len(parts) == 5 and parts[4].strip() else int(default_seed)
    if not label:
        raise ValueError(f"entry label cannot be empty: {text!r}")
    if not struct_root.is_dir():
        raise FileNotFoundError(f"struct_root directory not found for {label!r}: {struct_root}")
    if not reference_cif.is_file():
        raise FileNotFoundError(f"reference_cif file not found for {label!r}: {reference_cif}")
    return EntrySpec(label=label, struct_root=struct_root, reference_cif=reference_cif, seed=seed, group=group)


def load_manifest(path: Path, *, default_seed: int = 1) -> list[EntrySpec]:
    """Load entries from a JSON manifest (list of dicts or ``{"entries": [...]}``)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload["entries"] if isinstance(payload, dict) and "entries" in payload else payload
    if not isinstance(items, list) or not items:
        raise ValueError(f"manifest {path} must contain a non-empty list of entry objects")
    out: list[EntrySpec] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"manifest {path} entries must be JSON objects, got {type(item).__name__}")
        label = str(item["label"]).strip()
        struct_root = Path(str(item["struct_root"]))
        reference_cif = Path(str(item["reference_cif"]))
        group = str(item.get("group") or "default").strip()
        seed = int(item.get("seed", default_seed))
        if not struct_root.is_dir():
            raise FileNotFoundError(f"struct_root directory not found for {label!r}: {struct_root}")
        if not reference_cif.is_file():
            raise FileNotFoundError(f"reference_cif file not found for {label!r}: {reference_cif}")
        out.append(EntrySpec(label=label, struct_root=struct_root, reference_cif=reference_cif, seed=seed, group=group))
    return out


def parse_dockq_json(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract global and per-interface metrics from DockQ v2 ``--json`` output."""
    dockq_global = _maybe_float(payload.get("GlobalDockQ"))
    best_results = payload.get("best_result") if payload.get("best_result") is not None else payload.get("best_results")
    if isinstance(best_results, Mapping):
        ifaces = [v for v in best_results.values() if isinstance(v, Mapping)]
    elif isinstance(best_results, list):
        ifaces = [v for v in best_results if isinstance(v, Mapping)]
    else:
        ifaces = []

    dockqs = [v for row in ifaces if (v := _first_present(row, "DockQ", "dockq")) is not None]
    fnats = [v for row in ifaces if (v := _first_present(row, "fnat")) is not None]
    irmsds = [v for row in ifaces if (v := _first_present(row, "iRMSD", "irmsd")) is not None]
    lrmsds = [v for row in ifaces if (v := _first_present(row, "LRMSD", "lrmsd")) is not None]
    total = len(dockqs)
    passed = sum(1 for v in dockqs if v >= DOCKQ_PASS_THRESHOLD)
    return {
        "dockq_status": "ok" if total > 0 or dockq_global is not None else "no_interface",
        "dockq_global": dockq_global,
        "dockq_mean": float(statistics.fmean(dockqs)) if dockqs else dockq_global,
        "dockq_min": float(min(dockqs)) if dockqs else None,
        "fnat_mean": float(statistics.fmean(fnats)) if fnats else None,
        "irmsd_mean": float(statistics.fmean(irmsds)) if irmsds else None,
        "lrmsd_mean": float(statistics.fmean(lrmsds)) if lrmsds else None,
        "interfaces_total": total,
        "interfaces_pass": passed,
        "dockq_pass_rate": (float(passed) / float(total)) if total > 0 else None,
        "best_mapping": payload.get("best_mapping"),
    }


def parse_ost_json(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract CASP16 OpenStructure ``compare-structures`` JSON metrics (flat or nested under ``result``)."""
    block: Mapping[str, Any] = payload
    res = payload.get("result")
    if isinstance(res, Mapping) and res:
        first_model = next(iter(res.values()))
        if isinstance(first_model, Mapping) and first_model:
            first_ref = next(iter(first_model.values()))
            if isinstance(first_ref, Mapping):
                block = first_ref

    raw_lddt = block.get("lddt")
    ost_lddt = _maybe_float(raw_lddt.get("lddt") if isinstance(raw_lddt, Mapping) else raw_lddt)
    raw_bb = block.get("bb_lddt")
    ost_bb = _maybe_float(raw_bb.get("lddt") if isinstance(raw_bb, Mapping) else raw_bb)
    return {
        "ost_status": "ok",
        "ost_lddt": ost_lddt,
        "ost_bb_lddt": ost_bb,
        "ost_qs_global": _maybe_float(block.get("qs_global")),
        "ost_qs_best": _maybe_float(block.get("qs_best")),
        "ost_dockq_wave": _maybe_float(block.get("dockq_wave")),
        "ost_dockq_ave": _maybe_float(block.get("dockq_ave")),
        "ost_tm_score": _maybe_float(block.get("tm_score")),
    }


def _resolve_exec(executable: str, *, label: str) -> str:
    path = Path(executable)
    if path.is_file():
        return str(path)
    found = shutil.which(executable)
    if found is None:
        raise FileNotFoundError(f"{label} executable not found: {executable!r}")
    return found


def run_dockq_cli(
    dockq_bin: str,
    model_cif: Path,
    reference_cif: Path,
    work_dir: Path,
    n_cpu: int | None = None,
) -> dict[str, Any]:
    """Run external ``DockQ`` v2 CLI on an occupancy-normalized temporary mmCIF copy."""
    if n_cpu is not None and n_cpu < 1:
        raise ValueError(f"--dockq-n-cpu must be >= 1, got {n_cpu}")
    exe = _resolve_exec(dockq_bin, label="DockQ")
    if model_cif.suffix == ".zst" or reference_cif.suffix == ".zst":
        raise ValueError(f"DockQ CLI does not accept .zst files: {model_cif}, {reference_cif}")
    pred_text = score_interfaces_ligands.with_occupancy(score_structures.read_text(model_cif))
    tmp_cif = work_dir / f"{model_cif.stem}.dockq.cif"
    tmp_json = work_dir / f"{model_cif.stem}.dockq.json"
    tmp_cif.write_text(pred_text, encoding="utf-8")
    cmd = [exe, str(tmp_cif), str(reference_cif), "--json", str(tmp_json)]
    if n_cpu is not None and n_cpu > 1:
        cmd.extend(["--n_cpu", str(n_cpu)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"DockQ CLI failed (rc={proc.returncode}) on {model_cif}: {msg[:400]}")
    if not tmp_json.is_file():
        raise RuntimeError(f"DockQ CLI succeeded without writing JSON output: {tmp_json}")
    return parse_dockq_json(json.loads(tmp_json.read_text(encoding="utf-8")))


def run_ost_cli(
    ost_cmd: Sequence[str],
    model_cif: Path,
    reference_cif: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Run CASP16 OpenStructure ``compare-structures`` CLI and parse JSON results."""
    if not ost_cmd:
        raise ValueError("ost_cmd must be non-empty")
    exe = _resolve_exec(ost_cmd[0], label="OpenStructure")
    tmp_json = work_dir / f"{model_cif.stem}.ost.json"
    cmd = [
        exe,
        *ost_cmd[1:],
        "compare-structures",
        "-m",
        str(model_cif),
        "-r",
        str(reference_cif),
        "--fault-tolerant",
        "--lddt",
        "--bb-lddt",
        "--qs-score",
        "--dockq",
        "--tm-score",
        "-o",
        str(tmp_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"ost compare-structures failed (rc={proc.returncode}) on {model_cif}: {msg[:400]}")
    if not tmp_json.is_file():
        raise RuntimeError(f"ost compare-structures succeeded without writing JSON output: {tmp_json}")
    return parse_ost_json(json.loads(tmp_json.read_text(encoding="utf-8")))


def summarize_label_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute top-1 and median/min/max summary stats across one label's scored samples."""
    if not rows:
        raise ValueError("cannot summarize empty row list")
    first = rows[0]
    top_rows = [r for r in rows if r.get("top_ranked")]
    top = top_rows[0] if top_rows else first
    summary: dict[str, Any] = {
        "label": first["label"],
        "group": first["group"],
        "seed": int(first["seed"]),
        "samples_scored": len(rows),
        "top_sample": int(top["sample"]),
        "top_ranking_score": _maybe_float(top.get("ranking_score")),
        "geometry_status": first.get("geometry_status"),
        "clashes_top": first.get("clashes_top"),
        "clashes_max": first.get("clashes_max"),
        "bond_outliers_top": first.get("bond_outliers_top"),
        "bond_outliers_max": first.get("bond_outliers_max"),
        "angle_outliers_top": first.get("angle_outliers_top"),
        "angle_outliers_max": first.get("angle_outliers_max"),
        "dockq_status": top.get("dockq_status"),
        "ost_status": top.get("ost_status"),
        "reference_cif": first["reference_cif"],
    }
    metric_keys = (
        "tm_score",
        "rmsd",
        "ca_lddt",
        "dockq_global",
        "dockq_mean",
        "dockq_pass_rate",
        "fnat_mean",
        "irmsd_mean",
        "lrmsd_mean",
        "ost_lddt",
        "ost_bb_lddt",
        "ost_qs_global",
        "ost_qs_best",
        "ost_dockq_wave",
        "ost_dockq_ave",
        "ost_tm_score",
    )
    metrics: dict[str, Any] = {}
    for key in metric_keys:
        vals = [v for row in rows if (v := _maybe_float(row.get(key))) is not None]
        metrics[key] = {
            "top": _maybe_float(top.get(key)),
            "median": float(statistics.median(vals)) if vals else None,
            "min": float(min(vals)) if vals else None,
            "max": float(max(vals)) if vals else None,
            "n": len(vals),
        }
    summary["metrics"] = metrics
    return summary


def _render_report(summaries: Sequence[Mapping[str, Any]], *, tool_meta: Mapping[str, Any]) -> str:
    lines = [
        "# Third-Party Structural Cross-Check",
        "",
        f"- **USalign:** `{tool_meta['usalign']}`",
        f"- **DockQ CLI:** `{tool_meta['dockq_bin'] or 'not_requested'}`",
        f"- **CCP4 monlib:** `{tool_meta['monlib'] or 'not_requested'}`",
        f"- **OpenStructure CLI:** `{tool_meta['ost_cmd'] or 'not_requested'}`",
        "",
        "| Label | Group | n | Top TM (med) | Top CA lDDT (med) | Top RMSD | Top GlobalDockQ (med) | Interfaces >=0.23 | OST lDDT / QS / DockQ | Geometry (clashes/bonds/angles top) |",
        "| --- | --- | ---: | --- | --- | ---: | --- | ---: | --- | --- |",
    ]
    for s in summaries:
        m = s["metrics"]
        tm_s = f"{_fmt(m['tm_score']['top'])} ({_fmt(m['tm_score']['median'])})"
        ld_s = f"{_fmt(m['ca_lddt']['top'])} ({_fmt(m['ca_lddt']['median'])})"
        dq_s = f"{_fmt(m['dockq_global']['top'])} ({_fmt(m['dockq_global']['median'])})"
        pr_s = _fmt(m["dockq_pass_rate"]["top"], 3) if m["dockq_pass_rate"]["top"] is not None else "—"
        if m["ost_lddt"]["top"] is not None or m["ost_qs_global"]["top"] is not None:
            ost_s = f"{_fmt(m['ost_lddt']['top'])} / {_fmt(m['ost_qs_global']['top'])} / {_fmt(m['ost_dockq_wave']['top'])}"
        else:
            ost_s = str(s["ost_status"])
        if s["geometry_status"] == "ok":
            geom_s = f"{s['clashes_top']} / {s['bond_outliers_top']} / {s['angle_outliers_top']}"
        else:
            geom_s = str(s["geometry_status"])
        lines.append(
            f"| {s['label']} | {s['group']} | {s['samples_scored']} | {tm_s} | {ld_s} | "
            f"{_fmt(m['rmsd']['top'], 2)} | {dq_s} | {pr_s} | {ost_s} | {geom_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", action="append", default=[], help="LABEL:STRUCT_ROOT:REFERENCE_CIF[:GROUP[:SEED]]")
    parser.add_argument("--manifest", type=Path, default=None, help="JSON list (or {'entries': [...]}) of entries")
    parser.add_argument("--seed", type=int, default=1, help="Default seed when omitted by an entry")
    parser.add_argument("--all-samples", dest="all_samples", action="store_true", default=True)
    parser.add_argument("--top-only", dest="all_samples", action="store_false")
    parser.add_argument("--usalign", default=score_baseline.DEFAULT_USALIGN)
    parser.add_argument("--dockq-bin", default=None, help="Path or command name of DockQ v2 CLI binary")
    parser.add_argument("--dockq-n-cpu", type=int, default=None, help="Worker count passed to DockQ --n_cpu (when > 1)")
    parser.add_argument("--monlib", type=Path, default=None, help="Verified CCP4 monomer library directory")
    parser.add_argument("--ost-cmd", default=None, help="Optional OpenStructure CLI prefix (e.g. 'ost' or docker wrapper)")
    parser.add_argument(
        "--ost-workers",
        type=int,
        default=1,
        help="Concurrent worker processes for OpenStructure CLI scoring (default: 1)",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON/CSV/MD reports")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dockq_n_cpu is not None and args.dockq_n_cpu < 1:
        raise ValueError(f"--dockq-n-cpu must be >= 1, got {args.dockq_n_cpu}")
    if args.ost_workers < 1:
        raise ValueError(f"--ost-workers must be >= 1, got {args.ost_workers}")
    entries: list[EntrySpec] = []
    if args.manifest is not None:
        entries.extend(load_manifest(args.manifest, default_seed=args.seed))
    for raw in args.entry:
        entries.append(parse_entry_spec(raw, default_seed=args.seed))
    if not entries:
        raise ValueError("at least one --entry or --manifest is required")

    usalign_exe = _resolve_exec(args.usalign, label="USalign")
    if args.dockq_bin is not None:
        _resolve_exec(args.dockq_bin, label="DockQ")
    ost_parts = shlex.split(args.ost_cmd) if args.ost_cmd else None
    if ost_parts is not None:
        _resolve_exec(ost_parts[0], label="OpenStructure")
    if args.monlib is not None:
        geometry_resources.verify_monlib(args.monlib, score_baseline.MONLIB_SHA256)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = args.out_dir / "crosscheck_summary.json"
    per_sample_csv = args.out_dir / "crosscheck_per_sample.csv"
    report_md = args.out_dir / "crosscheck_report.md"
    if not args.overwrite:
        for path in (summary_json, per_sample_csv, report_md):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"refusing to overwrite existing output file without --overwrite: {path}")

    entry_rows_by_entry: list[list[dict[str, Any]]] = []
    ost_tasks: list[tuple[dict[str, Any], Path, Path, Path]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for entry in entries:
            scope = "all" if args.all_samples else "top-1"
            _log_progress(f"start {entry.label} seed={entry.seed} ({scope}): usalign+ca_lddt")
            t0 = time.monotonic()
            top_m, per_sample = score_baseline._score_tm_lddt(
                entry.struct_root,
                entry.seed,
                entry.reference_cif,
                usalign_exe,
                "align",
                "label",
                0.05,
                all_samples=args.all_samples,
            )
            dt = time.monotonic() - t0
            _log_progress(
                f"done {entry.label} usalign+ca_lddt ({len(per_sample)} samples, "
                f"top={top_m['sample']}, tm={float(top_m['tm_score']):.4f}) in {dt:.1f}s"
            )
            if args.monlib is not None:
                _log_progress(f"start {entry.label} geometry")
            t0 = time.monotonic()
            geom = score_baseline._score_geometry_for_seed(
                entry.struct_root, entry.seed, int(top_m["sample"]), args.monlib
            )
            if args.monlib is not None:
                dt = time.monotonic() - t0
                _log_progress(f"done {entry.label} geometry ({geom.get('geometry_status')}) in {dt:.1f}s")
            entry_rows: list[dict[str, Any]] = []
            for sample_entry in per_sample:
                cif_path = Path(sample_entry["model_cif"])
                sub_dir = tmp_dir / f"{entry.label}_s{entry.seed}_k{sample_entry['sample']}"
                sub_dir.mkdir(parents=True, exist_ok=True)
                if args.dockq_bin is not None:
                    _log_progress(f"start {entry.label} sample={sample_entry['sample']} dockq")
                    t0 = time.monotonic()
                    dockq_metrics: dict[str, Any] = run_dockq_cli(
                        args.dockq_bin, cif_path, entry.reference_cif, sub_dir, n_cpu=args.dockq_n_cpu
                    )
                    dt = time.monotonic() - t0
                    _log_progress(
                        f"done {entry.label} sample={sample_entry['sample']} dockq "
                        f"({dockq_metrics.get('dockq_status')}) in {dt:.1f}s"
                    )
                else:
                    dockq_metrics = {
                        "dockq_status": "not_requested",
                        "dockq_global": None,
                        "dockq_mean": None,
                        "dockq_min": None,
                        "fnat_mean": None,
                        "irmsd_mean": None,
                        "lrmsd_mean": None,
                        "interfaces_total": None,
                        "interfaces_pass": None,
                        "dockq_pass_rate": None,
                    }
                ost_metrics: dict[str, Any] = {
                    "ost_status": "not_requested",
                    "ost_lddt": None,
                    "ost_bb_lddt": None,
                    "ost_qs_global": None,
                    "ost_qs_best": None,
                    "ost_dockq_wave": None,
                    "ost_dockq_ave": None,
                    "ost_tm_score": None,
                }
                row: dict[str, Any] = {
                    "label": entry.label,
                    "group": entry.group,
                    "seed": int(sample_entry["seed"]),
                    "sample": int(sample_entry["sample"]),
                    "top_ranked": bool(sample_entry["top_ranked"]),
                    "ranking_score": float(sample_entry["ranking_score"]),
                    "tm_score": round(float(sample_entry["tm_score"]), 5),
                    "rmsd": round(float(sample_entry["rmsd"]), 4),
                    "ca_lddt": round(float(sample_entry["lddt"]), 5),
                    "lddt_matched_residues": int(sample_entry["lddt_matched_residues"]),
                    "lddt_reference_residues": int(sample_entry["lddt_reference_residues"]),
                    **{k: dockq_metrics[k] for k in CSV_COLUMNS if k in dockq_metrics},
                    **{k: ost_metrics[k] for k in CSV_COLUMNS if k in ost_metrics},
                    "geometry_status": geom.get("geometry_status"),
                    "clashes_top": geom.get("clashes_top"),
                    "clashes_max": geom.get("clashes_max"),
                    "bond_outliers_top": geom.get("bond_outliers_top"),
                    "bond_outliers_max": geom.get("bond_outliers_max"),
                    "angle_outliers_top": geom.get("angle_outliers_top"),
                    "angle_outliers_max": geom.get("angle_outliers_max"),
                    "model_cif": str(cif_path),
                    "reference_cif": str(entry.reference_cif),
                }
                entry_rows.append(row)
                if ost_parts is not None:
                    ost_tasks.append((row, cif_path, entry.reference_cif, sub_dir))
            entry_rows_by_entry.append(entry_rows)

        if ost_parts is not None and ost_tasks:
            def _run_ost_logged(
                target_row: Mapping[str, Any], cif_path: Path, ref_cif: Path, sub_dir: Path
            ) -> dict[str, Any]:
                _log_progress(f"start {target_row['label']} sample={target_row['sample']} ost")
                t0 = time.monotonic()
                ost_metrics = run_ost_cli(ost_parts, cif_path, ref_cif, sub_dir)
                dt = time.monotonic() - t0
                _log_progress(
                    f"done {target_row['label']} sample={target_row['sample']} ost "
                    f"({ost_metrics.get('ost_status')}) in {dt:.1f}s"
                )
                return ost_metrics

            if args.ost_workers == 1:
                results = [_run_ost_logged(target_row, cif_path, ref_cif, sub_dir) for target_row, cif_path, ref_cif, sub_dir in ost_tasks]
            else:
                with ThreadPoolExecutor(max_workers=args.ost_workers) as pool:
                    futs = [
                        pool.submit(_run_ost_logged, target_row, cif_path, ref_cif, sub_dir)
                        for target_row, cif_path, ref_cif, sub_dir in ost_tasks
                    ]
                    results = [fut.result() for fut in futs]
            for (target_row, _, _, _), ost_metrics in zip(ost_tasks, results, strict=True):
                target_row.update({k: ost_metrics[k] for k in CSV_COLUMNS if k in ost_metrics})

    all_rows = [row for entry_rows in entry_rows_by_entry for row in entry_rows]
    summaries = [summarize_label_rows(entry_rows) for entry_rows in entry_rows_by_entry]

    tool_meta = {
        "usalign": usalign_exe,
        "dockq_bin": args.dockq_bin,
        "dockq_n_cpu": args.dockq_n_cpu,
        "monlib": str(args.monlib) if args.monlib is not None else None,
        "ost_cmd": args.ost_cmd,
        "ost_workers": args.ost_workers if ost_parts is not None else None,
        "all_samples": bool(args.all_samples),
        "dockq_pass_threshold": DOCKQ_PASS_THRESHOLD,
    }
    write_json_atomic(
        summary_json,
        {
            "schema_version": 1,
            "tools": tool_meta,
            "entries": [
                {
                    "label": e.label,
                    "struct_root": str(e.struct_root),
                    "reference_cif": str(e.reference_cif),
                    "seed": e.seed,
                    "group": e.group,
                }
                for e in entries
            ],
            "summaries": summaries,
        },
    )
    tmp_csv = per_sample_csv.with_name(f".{per_sample_csv.name}.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k) for k in CSV_COLUMNS})
    tmp_csv.replace(per_sample_csv)
    tmp_md = report_md.with_name(f".{report_md.name}.tmp")
    tmp_md.write_text(_render_report(summaries, tool_meta=tool_meta), encoding="utf-8")
    tmp_md.replace(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
