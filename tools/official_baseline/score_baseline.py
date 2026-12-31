"""CPU structure, stereochemical geometry, and interface/ligand scorer for official baselines."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.accuracy import (  # noqa: E402
    geometry_counts,
    geometry_resources,
    score_structures,
)
from tools.official_baseline._common import (  # noqa: E402
    EXIT_ERROR,
    EXIT_OK,
    OFFICIAL_SOURCES,
    first_line_of,
    write_json_atomic,
)

DEFAULT_USALIGN = "/mnt/fuse4_data/tae/tools/USalign/USalign"
MONLIB_SHA256 = "5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c"

CSV_COLUMNS = (
    "target",
    "model",
    "program",
    "seed",
    "status",
    "failure_class",
    "first_error_line",
    "precision",
    "allocator",
    "memory_counter",
    "tokens",
    "padded_tokens",
    "atoms",
    "cold_s",
    "warm_median_s",
    "warm_spread_pct",
    "peak_allocated_gib",
    "peak_reserved_gib",
    "xla_peak_in_use_gib",
    "top_sample",
    "ranking_score",
    "tm_score",
    "rmsd",
    "lddt",
    "lddt_matched_residues",
    "lddt_reference_residues",
    "usalign_options",
    "geometry_status",
    "clashes_top",
    "bond_outliers_top",
    "angle_outliers_top",
    "clashes_max",
    "bond_outliers_max",
    "angle_outliers_max",
    "coords_finite",
    "record_path",
    "reference_cif",
    "top_model_cif",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, help="Root folder containing <model>/<target>/seed-<s>/")
    parser.add_argument("--targets", type=Path, default=None, help="TSV: id fold_input.json reference.cif")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON target manifest")
    parser.add_argument("--models", default="af3,boltz2,openfold3", help="Comma-separated models or 'all'")
    parser.add_argument("--seeds", default="1", help="Comma-separated integer seeds")
    parser.add_argument("--usalign", default=DEFAULT_USALIGN, help="Path to USalign executable")
    parser.add_argument("--usalign-fast", action="store_true", help="Pass -fast to US-align for large multi-chain complexes")
    parser.add_argument("--monlib", type=Path, default=None, help="Optional verified CCP4 monomer library directory")
    parser.add_argument("--with-interfaces", action="store_true", help="Also run score_interfaces_ligands.py")
    parser.add_argument("--ccd", type=Path, default=None, help="CCD extract required when --with-interfaces is set")
    parser.add_argument("--bench-targets", type=Path, default=None, help="Optional target metadata CSV for score_interfaces_ligands.py")
    parser.add_argument("--chain-maps", type=Path, default=None, help="Optional chain maps JSON for score_interfaces_ligands.py")
    parser.add_argument("--residue-match", choices=("align", "number"), default="align")
    parser.add_argument("--reference-numbering", choices=("label", "auth"), default="label")
    parser.add_argument("--max-mismatch", type=float, default=0.05)
    parser.add_argument("--all-samples", action="store_true", help="Also write all-samples CSV rows")
    parser.add_argument("--allow-partial", action="store_true", help="Exit 0 even if some cells failed or are missing")
    parser.add_argument("--out-dir", type=Path, help="Directory for baseline_summary.{csv,json}")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional Markdown summary path")
    parser.add_argument("--markdown-title", default="Official Baselines", help="Heading for --markdown-out")
    parser.add_argument("--dataset-note", default=None, help="Dataset description shown in --markdown-out")
    parser.add_argument("--overwrite-markdown", action="store_true", help="Allow overwriting existing --markdown-out")
    parser.add_argument("--crop-reference", type=Path, default=None, help="Crop an assembly CIF to --fold-input and write --out-cif")
    parser.add_argument("--fold-input", type=Path, default=None, help="Fold input JSON for --crop-reference")
    parser.add_argument("--out-cif", type=Path, default=None, help="Destination CIF path for --crop-reference")
    args = parser.parse_args(argv)
    if args.crop_reference is not None:
        if args.fold_input is None or args.out_cif is None:
            parser.error("--crop-reference requires --fold-input and --out-cif")
        return args
    if args.baseline_root is None or args.out_dir is None:
        parser.error("--baseline-root and --out-dir are required unless --crop-reference is given")
    if args.with_interfaces and args.ccd is None:
        parser.error("--with-interfaces requires --ccd")
    return args


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def _read_cif_structure(path: Path) -> Any:
    import gemmi

    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            text = handle.read()
        doc = gemmi.cif.read_string(text)
        return gemmi.make_structure_from_block(doc.sole_block())
    return gemmi.read_structure(str(path), merge_chain_parts=False)


def _ordered_fold_chains(fold_input: dict[str, Any]) -> list[tuple[str, str]]:
    chains: list[tuple[str, str]] = []
    for entry in fold_input.get("sequences", []):
        if not isinstance(entry, dict) or "protein" not in entry:
            continue
        p = entry["protein"]
        ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
        seq = str(p["sequence"])
        for cid in ids:
            chains.append((str(cid), seq))
    return chains


def _crop_reference_cif_gemmi(
    gemmi: Any,
    full_cif: Path,
    target_chains: list[tuple[str, str]],
    out_cif: Path,
) -> Path:
    st = _read_cif_structure(full_cif)
    if len(st) == 0:
        raise ValueError(f"{full_cif} contains no models")
    model = st[0]
    for m_idx in range(len(st) - 1, 0, -1):
        del st[m_idx]

    cif_chains = list(model)
    by_name = {c.name: c for c in cif_chains}
    want_names = [cid for cid, _ in target_chains]
    if all(name in by_name for name in want_names):
        chosen = [by_name[name] for name in want_names]
    else:
        polymer_chains = [c for c in cif_chains if len(c.get_polymer()) > 0]
        if len(polymer_chains) < len(target_chains):
            raise ValueError(
                f"{full_cif} has {len(polymer_chains)} polymer chains, fewer than {len(target_chains)} requested"
            )
        chosen = polymer_chains[: len(target_chains)]

    new_st = gemmi.Structure()
    new_st.name = st.name or full_cif.stem
    new_st.cell = st.cell
    new_st.spacegroup_hm = st.spacegroup_hm
    new_model = gemmi.Model("1")

    for src_chain, (target_cid, target_seq) in zip(chosen, target_chains, strict=True):
        want_len = len(target_seq)
        poly = src_chain.get_polymer()
        if not poly:
            raise ValueError(f"Chain {src_chain.name} in {full_cif} has no polymer residues")
        # Map sequential polymer positions (label_seq or 1-based order if label_seq is missing).
        kept = gemmi.Chain(target_cid)
        kept_count = 0
        for idx, res in enumerate(poly, start=1):
            label_pos = res.label_seq if (res.label_seq is not None and res.label_seq > 0) else idx
            if 1 <= label_pos <= want_len:
                res_copy = res.clone()
                if res_copy.label_seq is None or res_copy.label_seq <= 0:
                    res_copy.label_seq = idx
                kept.add_residue(res_copy)
                kept_count += 1
        if kept_count == 0:
            raise ValueError(f"Cropped chain {target_cid} ({want_len} residues) retained 0 residues from {full_cif}")
        new_model.add_chain(kept)

    new_st.add_model(new_model)
    new_st.setup_entities()
    new_st.assign_label_seq_id()
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_cif.with_name(f".{out_cif.name}.tmp")
    new_st.make_mmcif_document().write_file(str(tmp))
    tmp.replace(out_cif)
    return out_cif


def _format_cif_token(token: str) -> str:
    if not token:
        return "."
    if any(ch.isspace() for ch in token) or token[0] in "_#" or ("'" in token and '"' in token):
        if "'" not in token:
            return f"'{token}'"
        if '"' not in token:
            return f'"{token}"'
    elif "'" in token:
        return f'"{token}"'
    elif '"' in token:
        return f"'{token}'"
    return token


def _crop_reference_cif_atomsite(
    full_cif: Path,
    target_chains: list[tuple[str, str]],
    out_cif: Path,
) -> Path:
    columns, rows = score_structures.atom_site(score_structures.read_text(full_cif))
    if not rows:
        raise ValueError(f"{full_cif} contains no _atom_site rows")
    col = {name: i for i, name in enumerate(columns)}

    def col_val(row: list[str], *names: str, default: str = ".") -> str:
        for name in names:
            idx = col.get(name)
            if idx is not None:
                return row[idx]
        return default

    model_idx = col.get("pdbx_PDB_model_num")
    first_model = rows[0][model_idx] if model_idx is not None else None

    chains_rows: dict[str, list[list[str]]] = {}
    for row in rows:
        if first_model is not None and row[model_idx] != first_model:
            continue
        group = col_val(row, "group_PDB", default="ATOM")
        comp = col_val(row, "label_comp_id", "auth_comp_id", default="")
        if group != "ATOM" and not (group == "HETATM" and comp == "MSE"):
            continue
        chain = col_val(row, "auth_asym_id", default=".")
        if chain in (".", "?"):
            chain = col_val(row, "label_asym_id", default=".")
        if chain in (".", "?"):
            continue
        chains_rows.setdefault(chain, []).append(row)

    want_names = [cid for cid, _ in target_chains]
    if all(name in chains_rows for name in want_names):
        chosen = [chains_rows[name] for name in want_names]
    else:
        ordered_chains = list(chains_rows.values())
        if len(ordered_chains) < len(target_chains):
            raise ValueError(
                f"{full_cif} has {len(ordered_chains)} polymer chains, fewer than {len(target_chains)} requested"
            )
        chosen = ordered_chains[: len(target_chains)]

    label_asym_idx = col.get("label_asym_id")
    auth_asym_idx = col.get("auth_asym_id")
    label_seq_idx = col.get("label_seq_id")
    atom_id_idx = col.get("id")

    out_rows: list[list[str]] = []
    for src_rows, (target_cid, target_seq) in zip(chosen, target_chains, strict=True):
        want_len = len(target_seq)
        res_order: dict[tuple[str, str, str], int] = {}
        kept_count = 0
        for row in src_rows:
            raw_lseq = row[label_seq_idx] if label_seq_idx is not None else "."
            if raw_lseq not in (".", "?") and raw_lseq.lstrip("+-").isdigit():
                label_pos = int(raw_lseq)
            else:
                key = (
                    col_val(row, "auth_seq_id", "label_seq_id", default="."),
                    col_val(row, "pdbx_PDB_ins_code", default="."),
                    col_val(row, "label_comp_id", "auth_comp_id", default="."),
                )
                label_pos = res_order.setdefault(key, len(res_order) + 1)
            if 1 <= label_pos <= want_len:
                row_copy = list(row)
                if label_asym_idx is not None:
                    row_copy[label_asym_idx] = target_cid
                if auth_asym_idx is not None:
                    row_copy[auth_asym_idx] = target_cid
                if label_seq_idx is not None and raw_lseq in (".", "?"):
                    row_copy[label_seq_idx] = str(label_pos)
                out_rows.append(row_copy)
                kept_count += 1
        if kept_count == 0:
            raise ValueError(f"Cropped chain {target_cid} ({want_len} residues) retained 0 residues from {full_cif}")

    if atom_id_idx is not None:
        for idx, row in enumerate(out_rows, start=1):
            row[atom_id_idx] = str(idx)

    lines = [f"data_{full_cif.stem}", "#", "loop_"]
    lines.extend(f"_atom_site.{name}" for name in columns)
    lines.extend(" ".join(_format_cif_token(tok) for tok in row) for row in out_rows)
    lines.append("#")

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_cif.with_name(f".{out_cif.name}.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(out_cif)
    return out_cif


def crop_reference_cif(full_cif: Path, fold_input_json: Path, out_cif: Path) -> Path:
    """Crop a protein-only experimental assembly CIF to the chains and residue counts in ``fold_input_json``."""
    fold_doc = json.loads(fold_input_json.read_text(encoding="utf-8"))
    target_chains = _ordered_fold_chains(fold_doc)
    if not target_chains:
        raise ValueError(f"{fold_input_json} contains no protein chains for cropping")

    try:
        import gemmi
    except ImportError:
        return _crop_reference_cif_atomsite(full_cif, target_chains, out_cif)
    return _crop_reference_cif_gemmi(gemmi, full_cif, target_chains, out_cif)


def _load_target_specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    targets_tsv = args.targets
    if targets_tsv is None and args.manifest is None:
        candidate = args.baseline_root / "targets_resolved.tsv"
        if candidate.is_file():
            targets_tsv = candidate
    specs: list[dict[str, Any]] = []
    if args.manifest is not None:
        doc = json.loads(args.manifest.read_text(encoding="utf-8"))
        for item in doc.get("targets", doc if isinstance(doc, list) else []):
            specs.append(
                {
                    "id": str(item["id"]),
                    "fold_input": Path(item["fold_input"]) if item.get("fold_input") else None,
                    "reference": Path(item["reference"]),
                }
            )
        return specs
    if targets_tsv is None:
        raise ValueError("Provide --targets TARGETS.tsv or --manifest JSON (or targets_resolved.tsv under --baseline-root)")
    for raw in targets_tsv.read_text(encoding="utf-8").splitlines():
        fields = raw.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) < 3:
            raise ValueError(f"{targets_tsv}: expected 'id fold_input reference', got {raw!r}")
        specs.append({"id": fields[0], "fold_input": Path(fields[1]), "reference": Path(fields[2])})
    if not specs:
        raise ValueError(f"No targets listed in {targets_tsv}")
    return specs


def _format_cell_float(value: Any, digits: int) -> str:
    if value is None or value == "":
        return "—"
    val = float(value)
    return "nan" if math.isnan(val) else f"{val:.{digits}f}"


def _format_memory_cell(row: dict[str, Any]) -> str:
    if row.get("xla_peak_in_use_gib") is not None:
        return f"{float(row['xla_peak_in_use_gib']):.2f} (XLA in-use)"
    alloc = row.get("peak_allocated_gib")
    resv = row.get("peak_reserved_gib")
    if alloc is not None or resv is not None:
        alloc_s = f"{float(alloc):.2f}" if alloc is not None else "—"
        resv_s = f"{float(resv):.2f}" if resv is not None else "—"
        return f"{alloc_s} alloc / {resv_s} resv"
    return "—"


def _format_status_cell(row: dict[str, Any]) -> str:
    status = str(row.get("status") or "")
    if status == "skipped_after_oom":
        err = str(row.get("first_error_line") or "")
        prefix = "skipped after GPU OOM at "
        if prefix in err:
            target = err.split(prefix, 1)[1].strip()
            return f"`skipped_after_oom` (oom @ `{target}`)"
    return f"`{status}`" if status else "—"


def _render_markdown_summary(
    *,
    title: str,
    dataset_note: str,
    models: list[str],
    seeds: list[int],
    specs: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    records_meta: list[dict[str, Any]],
    csv_out: Path,
    json_out: Path,
) -> str:
    target_order = {spec["id"]: idx for idx, spec in enumerate(specs)}
    model_order = {m: idx for idx, m in enumerate(models)}

    gpu_labels: list[str] = []
    workload_labels: list[str] = []
    resfold_commits: list[str] = []
    upstream_commits: dict[str, str] = {}
    for meta in records_meta:
        gpu = meta.get("gpu") or {}
        if gpu.get("available"):
            name = gpu.get("name") or gpu.get("device_kind") or "unknown GPU"
            bus = gpu.get("pci_bus_id") or "bus unknown"
            label = f"{name} (`{bus}`)"
            if label not in gpu_labels:
                gpu_labels.append(label)
        wl = meta.get("workload") or {}
        if wl:
            w_bits = [f"`{k}={wl[k]}`" for k in ("samples", "steps", "recycles", "warmup", "repeats") if k in wl]
            w_str = f"{meta.get('model')}: {', '.join(w_bits)}"
            if w_str not in workload_labels:
                workload_labels.append(w_str)
        rf_commit = meta.get("resfold_commit")
        if rf_commit:
            short_rf = str(rf_commit)[:12]
            if short_rf not in resfold_commits:
                resfold_commits.append(short_rf)
        off = meta.get("official_repo") or {}
        if off.get("commit") and meta.get("model"):
            upstream_commits[str(meta["model"])] = str(off["commit"])[:12]

    for m in models:
        upstream_commits.setdefault(m, OFFICIAL_SOURCES[m]["commit"][:12])

    hardware_line = ", ".join(gpu_labels) if gpu_labels else "unavailable (CPU/mock or dry record)"
    workload_line = (
        f"seeds {', '.join(str(s) for s in seeds)}; "
        + ("; ".join(workload_labels) if workload_labels else "see record.json")
    )
    commit_bits = [f"resfold {', '.join(resfold_commits) if resfold_commits else 'unknown'}"]
    for m in models:
        commit_bits.append(f"{m} `{upstream_commits[m]}`")

    lines = [
        f"# {title}",
        "",
        f"- **Dataset:** {dataset_note}",
        f"- **Hardware:** {hardware_line}",
        f"- **Workload:** {workload_line}",
        f"- **Commits:** {'; '.join(commit_bits)}",
        "- **Memory note:** AF3 reports XLA `peak_bytes_in_use`; Boltz-2, OpenFold3, "
        "BioIR Boltz-2, and BioIR OpenFold3 report PyTorch `max_memory_allocated` / "
        "`max_memory_reserved`. Do not form ratios across XLA and PyTorch counters.",
        "",
        "## Length Ceiling Summary",
        "",
        "| Model | Program | Precision | Largest fit | Smallest GPU OOM | Ceiling `[fit, OOM)` |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for m in models:
        m_rows = [r for r in summary_rows if r.get("model") == m]
        program = m_rows[0]["program"] if m_rows else OFFICIAL_SOURCES[m]["program"]
        precs = [str(r["precision"]) for r in m_rows if r.get("precision")]
        prec_str = ", ".join(dict.fromkeys(precs)) or OFFICIAL_SOURCES[m]["default_precision"]

        fits = [r for r in m_rows if r.get("status") == "fit"]
        ooms = [r for r in m_rows if r.get("status") == "oom"]

        best_fit = (
            max(fits, key=lambda r: (r["tokens"] if r.get("tokens") is not None else -1, target_order.get(r["target"], -1)))
            if fits
            else None
        )
        first_oom = (
            min(
                ooms,
                key=lambda r: (
                    r["tokens"] if r.get("tokens") is not None else sys.maxsize,
                    target_order.get(r["target"], sys.maxsize),
                ),
            )
            if ooms
            else None
        )

        def fmt_endpoint(row: dict[str, Any] | None) -> str:
            if row is None:
                return "—"
            if row.get("tokens") is not None:
                return f"`{row['target']}` ({row['tokens']})"
            return f"`{row['target']}`"

        fit_c = (
            str(best_fit["tokens"]) if best_fit and best_fit.get("tokens") is not None else (best_fit["target"] if best_fit else None)
        )
        oom_c = (
            str(first_oom["tokens"])
            if first_oom and first_oom.get("tokens") is not None
            else (first_oom["target"] if first_oom else None)
        )
        if fit_c is not None and oom_c is not None:
            ceiling = f"`[{fit_c}, {oom_c})`"
        elif fit_c is not None:
            ceiling = f"`>= {fit_c}` (no OOM)"
        elif oom_c is not None:
            ceiling = f"`< {oom_c}` (no fit)"
        else:
            ceiling = "—"

        lines.append(
            f"| `{m}` | `{program}` | `{prec_str}` | {fmt_endpoint(best_fit)} | {fmt_endpoint(first_oom)} | {ceiling} |"
        )

    lines.extend(
        [
            "",
            "## Per-Length Results (Accuracy, Peak Memory, Compute Time)",
            "",
            "| Target (Tokens) | Model | Precision | Status | TM-score | CA lDDT | RMSD (A) | "
            "Clashes / Bond / Angle | Peak Memory (GiB) | Cold (s) | Warm median (s) |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |",
        ]
    )

    ordered_rows = sorted(
        summary_rows,
        key=lambda r: (target_order.get(str(r.get("target")), sys.maxsize), int(r.get("seed") or 0), model_order.get(str(r.get("model")), 99)),
    )
    for row in ordered_rows:
        tok = row.get("tokens")
        tgt_cell = f"`{row['target']}` ({tok})" if tok is not None else f"`{row['target']}`"
        prec_cell = f"`{row['precision']}`" if row.get("precision") else "—"
        if row.get("geometry_status") == "ok":
            geom_cell = f"{row['clashes_top']} / {row['bond_outliers_top']} / {row['angle_outliers_top']}"
        else:
            geom_cell = "—"
        warm = _format_cell_float(row.get("warm_median_s"), 1)
        if warm != "—" and row.get("warm_spread_pct") is not None:
            warm = f"{warm} ({float(row['warm_spread_pct']):.1f}%)"
        lines.append(
            "| "
            + " | ".join(
                [
                    tgt_cell,
                    f"`{row['model']}`",
                    prec_cell,
                    _format_status_cell(row),
                    _format_cell_float(row.get("tm_score"), 4),
                    _format_cell_float(row.get("lddt"), 4),
                    _format_cell_float(row.get("rmsd"), 2),
                    geom_cell,
                    _format_memory_cell(row),
                    _format_cell_float(row.get("cold_s"), 1),
                    warm,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Source Artifacts",
            "",
            f"- Summary CSV: `{csv_out}`",
            f"- Summary JSON: `{json_out}`",
            "",
        ]
    )
    return "\n".join(lines)


def _find_structure_root(seed_dir: Path) -> Path | None:
    structures_parent = seed_dir / "structures"
    if not structures_parent.is_dir():
        return None
    csvs = sorted(structures_parent.glob("*/*_ranking_scores.csv"))
    if len(csvs) == 1:
        return csvs[0].parent
    return None


def _ranking_csv_in(struct_root: Path) -> Path | None:
    csvs = sorted(struct_root.glob("*_ranking_scores.csv"))
    return csvs[0] if len(csvs) == 1 else None


def _score_tm_lddt(
    struct_root: Path,
    seed: int,
    reference: Path,
    usalign_bin: str,
    residue_match: str,
    ref_numbering: str,
    max_mismatch: float,
    *,
    all_samples: bool = False,
    usalign_fast: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    csv_path = _ranking_csv_in(struct_root)
    if csv_path is None:
        raise FileNotFoundError(f"No ranking_scores.csv under {struct_root}")
    name = csv_path.name.removesuffix("_ranking_scores.csv")
    ref_ca = score_structures.polymer_ca(reference, ref_numbering)
    top_map = score_structures.top_samples(csv_path)
    if seed not in top_map:
        raise KeyError(f"Seed {seed} missing in {csv_path}")
    top_sample, top_rank = top_map[seed]
    samples = score_structures.every_sample(csv_path) if all_samples else [(seed, top_sample, top_rank)]

    per_sample: list[dict[str, Any]] = []
    top_metrics: dict[str, Any] | None = None
    for s_seed, s_idx, r_score in samples:
        if s_seed != seed:
            continue
        cif_path = score_structures.model_cif(struct_root, name, s_seed, s_idx)
        pred_ca = score_structures.polymer_ca(cif_path, "label")
        multichain = len(pred_ca) > 1 or len(ref_ca) > 1
        align = score_structures.usalign(usalign_bin, cif_path, reference, multichain, fast=usalign_fast)
        chain_map, _added = score_structures.complete_chain_map(pred_ca, ref_ca, align["chain_map"], residue_match)
        l_stats = score_structures.lddt(pred_ca, ref_ca, chain_map, residue_match)
        mismatch_frac = l_stats["mismatches"] / l_stats["matched"] if l_stats["matched"] else 0.0
        if mismatch_frac > max_mismatch:
            raise ValueError(
                f"{cif_path}: residue mismatch fraction {mismatch_frac:.3f} exceeds max_mismatch={max_mismatch}"
            )
        entry = {
            "seed": s_seed,
            "sample": s_idx,
            "top_ranked": s_idx == top_sample,
            "ranking_score": float(r_score),
            "tm_score": float(align["tm_ref"]),
            "rmsd": float(align["rmsd"]),
            "lddt": float(l_stats["lddt"]),
            "lddt_matched_residues": int(l_stats["matched"]),
            "lddt_reference_residues": int(l_stats["residues"]),
            "usalign_options": str(align["options"]),
            "model_cif": str(cif_path),
        }
        per_sample.append(entry)
        if s_idx == top_sample:
            top_metrics = entry
    if top_metrics is None:
        raise RuntimeError(f"Failed to score top-ranked sample {top_sample} for seed {seed}")
    return top_metrics, per_sample


def _score_geometry_for_seed(
    struct_root: Path,
    seed: int,
    top_sample: int,
    monlib_dir: Path | None,
    *,
    allow_broken_polymer_links: bool = False,
) -> dict[str, Any]:
    if monlib_dir is None:
        return {
            "geometry_status": "not_requested",
            "clashes_top": None,
            "bond_outliers_top": None,
            "angle_outliers_top": None,
            "clashes_max": None,
            "bond_outliers_max": None,
            "angle_outliers_max": None,
        }
    csv_path = _ranking_csv_in(struct_root)
    if csv_path is None:
        return {"geometry_status": "skipped: missing ranking_scores.csv"}
    name = csv_path.name.removesuffix("_ranking_scores.csv")
    seed_samples = [row for row in score_structures.every_sample(csv_path) if row[0] == seed]
    if not seed_samples:
        return {"geometry_status": f"skipped: seed {seed} missing in ranking CSV"}

    top_cif = score_structures.model_cif(struct_root, name, seed, top_sample)
    try:
        from benchmarks.accuracy import geometry_mapping

        if allow_broken_polymer_links:
            mapping = geometry_mapping.freeze_mapping(
                top_cif,
                monlib_dir,
                allow_broken_polymer_links=True,
            )
        else:
            mapping = geometry_mapping.freeze_mapping(top_cif, monlib_dir)
    except (ImportError, ValueError) as exc:
        return {
            "geometry_status": f"skipped: {first_line_of(str(exc))}",
            "clashes_top": None,
            "bond_outliers_top": None,
            "angle_outliers_top": None,
            "clashes_max": None,
            "bond_outliers_max": None,
            "angle_outliers_max": None,
        }

    clashes: list[int] = []
    bonds: list[int] = []
    angles: list[int] = []
    top_counts: tuple[int, int, int] | None = None
    for _, sample_idx, _ in seed_samples:
        cif_path = score_structures.model_cif(struct_root, name, seed, sample_idx)
        try:
            xyz = mapping.coordinates(cif_path)
            metrics = geometry_counts.score_geometry(xyz, mapping.radii, mapping.bonds, mapping.angles)
        except ValueError as exc:
            return {
                "geometry_status": f"skipped: {first_line_of(str(exc))}",
                "clashes_top": None,
                "bond_outliers_top": None,
                "angle_outliers_top": None,
                "clashes_max": None,
                "bond_outliers_max": None,
                "angle_outliers_max": None,
            }
        c_n = int(metrics["atom_pair_clashes"]["affected"])
        b_n = int(metrics["bond_distance_outliers"]["affected"])
        a_n = int(metrics["bond_angle_outliers"]["affected"])
        clashes.append(c_n)
        bonds.append(b_n)
        angles.append(a_n)
        if sample_idx == top_sample:
            top_counts = (c_n, b_n, a_n)

    c_top, b_top, a_top = top_counts if top_counts is not None else (clashes[0], bonds[0], angles[0])
    result: dict[str, Any] = {
        "geometry_status": "ok",
        "clashes_top": c_top,
        "bond_outliers_top": b_top,
        "angle_outliers_top": a_top,
        "clashes_max": max(clashes),
        "bond_outliers_max": max(bonds),
        "angle_outliers_max": max(angles),
    }
    if allow_broken_polymer_links:
        repaired = getattr(mapping, "repaired_polymer_links", ())
        result["repaired_polymer_links"] = len(repaired)
        result["repaired_polymer_link_details"] = [
            {"left": list(left), "right": list(right), "link_id": link_id}
            for left, right, link_id in repaired
        ]
    return result


def _score_interfaces(
    struct_root: Path,
    target_tsv_row: tuple[str, Path, Path],
    ccd_path: Path,
    out_csv: Path,
    *,
    bench_targets: Path | None = None,
    chain_maps: Path | None = None,
    all_samples: bool = False,
) -> str:
    target, fold_input, ref = target_tsv_row
    with tempfile.TemporaryDirectory(prefix="rf_iface_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tmp_tsv = tmp_dir / "targets.tsv"
        tmp_tsv.write_text(f"{target}\t{fold_input}\t{ref}\n", encoding="utf-8")
        staged_root = tmp_dir / "root"
        target_dir = staged_root / "official" / target
        target_dir.mkdir(parents=True, exist_ok=True)
        # score_interfaces_ligands.py resolves <root>/<folder>/<target>/*/*_ranking_scores.csv via score_structures.ranking_csv.
        (target_dir / struct_root.name).symlink_to(struct_root.resolve())
        cmd = [
            sys.executable,
            str(REPO / "benchmarks/accuracy/score_interfaces_ligands.py"),
            "--root",
            str(staged_root),
            "--programs",
            "official",
            "--targets",
            str(tmp_tsv),
            "--ccd",
            str(ccd_path),
            "--csv",
            str(out_csv),
        ]
        if bench_targets is not None:
            cmd.extend(["--bench-targets", str(bench_targets)])
        if chain_maps is not None:
            cmd.extend(["--chain-maps", str(chain_maps)])
        if all_samples:
            cmd.append("--all-samples")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return f"error: {first_line_of(proc.stderr or proc.stdout)}"
        return "ok"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.crop_reference is not None:
        out = crop_reference_cif(args.crop_reference, args.fold_input, args.out_cif)
        print(f"cropped {out}")
        return EXIT_OK
    raw_models = [m.strip() for m in args.models.split(",") if m.strip()]
    models: list[str] = []
    for m in raw_models:
        if m == "all":
            for known in OFFICIAL_SOURCES:
                if known not in models:
                    models.append(known)
        elif m not in OFFICIAL_SOURCES:
            print(f"ERROR: unknown model {m!r}", file=sys.stderr)
            return EXIT_ERROR
        elif m not in models:
            models.append(m)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not models or not seeds:
        print("ERROR: --models and --seeds must be non-empty", file=sys.stderr)
        return EXIT_ERROR

    if args.with_interfaces and (args.ccd is None or not args.ccd.is_file()):
        print("ERROR: --with-interfaces requires existing --ccd file", file=sys.stderr)
        return EXIT_ERROR

    if args.monlib is not None:
        from benchmarks.accuracy import geometry_mapping

        _ = geometry_mapping
        geometry_resources.verify_monlib(args.monlib, MONLIB_SHA256)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "baseline_summary.csv"
    json_out = args.out_dir / "baseline_summary.json"
    all_samples_out = args.out_dir / "baseline_all_samples.csv"
    for existing in (csv_out, json_out, all_samples_out):
        if existing.exists() or existing.is_symlink():
            print(f"ERROR: refusing to overwrite existing output file: {existing}", file=sys.stderr)
            return EXIT_ERROR
    if args.markdown_out is not None and not args.overwrite_markdown and (
        args.markdown_out.exists() or args.markdown_out.is_symlink()
    ):
        print(f"ERROR: refusing to overwrite existing markdown file: {args.markdown_out}", file=sys.stderr)
        return EXIT_ERROR

    specs = _load_target_specs(args)
    summary_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    records_meta: list[dict[str, Any]] = []
    failures: list[str] = []

    for model_name in models:
        source_meta = OFFICIAL_SOURCES[model_name]
        for spec in specs:
            target = spec["id"]
            reference = Path(spec["reference"])
            for seed in seeds:
                seed_dir = args.baseline_root / model_name / target / f"seed-{seed}"
                record_path = seed_dir / "record.json"
                status_path = seed_dir / "status.json"
                if not record_path.is_file():
                    reason = f"missing record.json at {record_path}"
                    failures.append(f"{model_name}/{target}/seed-{seed}: {reason}")
                    summary_rows.append(
                        {
                            "target": target,
                            "model": model_name,
                            "program": source_meta["program"],
                            "seed": seed,
                            "status": "missing",
                            "failure_class": "missing",
                            "first_error_line": reason,
                            "precision": "",
                            "allocator": "",
                            "memory_counter": "",
                            "tokens": None,
                            "padded_tokens": None,
                            "atoms": None,
                            "cold_s": None,
                            "warm_median_s": None,
                            "warm_spread_pct": None,
                            "peak_allocated_gib": None,
                            "peak_reserved_gib": None,
                            "xla_peak_in_use_gib": None,
                            "top_sample": None,
                            "ranking_score": None,
                            "tm_score": None,
                            "rmsd": None,
                            "lddt": None,
                            "lddt_matched_residues": None,
                            "lddt_reference_residues": None,
                            "usalign_options": "",
                            "geometry_status": "not_scored",
                            "clashes_top": None,
                            "bond_outliers_top": None,
                            "angle_outliers_top": None,
                            "clashes_max": None,
                            "bond_outliers_max": None,
                            "angle_outliers_max": None,
                            "coords_finite": None,
                            "record_path": str(record_path),
                            "reference_cif": str(reference),
                            "top_model_cif": "",
                        }
                    )
                    continue

                rec = json.loads(record_path.read_text(encoding="utf-8"))
                records_meta.append(rec)
                if status_path.is_file():
                    _ = json.loads(status_path.read_text(encoding="utf-8"))
                mem = rec.get("memory_gib") or {}
                ts = rec.get("timing_s") or {}
                row: dict[str, Any] = {
                    "target": target,
                    "model": model_name,
                    "program": rec.get("program") or source_meta["program"],
                    "seed": seed,
                    "status": rec.get("status"),
                    "failure_class": rec.get("failure_class"),
                    "first_error_line": rec.get("first_error_line"),
                    "precision": rec.get("precision"),
                    "allocator": rec.get("allocator"),
                    "memory_counter": rec.get("memory_counter"),
                    "tokens": rec.get("tokens"),
                    "padded_tokens": rec.get("padded_tokens"),
                    "atoms": rec.get("atoms"),
                    "cold_s": ts.get("cold_s"),
                    "warm_median_s": ts.get("warm_median_s"),
                    "warm_spread_pct": ts.get("warm_spread_pct"),
                    "peak_allocated_gib": mem.get("peak_allocated_gib"),
                    "peak_reserved_gib": mem.get("peak_reserved_gib"),
                    "xla_peak_in_use_gib": mem.get("xla_peak_in_use_gib"),
                    "top_sample": None,
                    "ranking_score": None,
                    "tm_score": None,
                    "rmsd": None,
                    "lddt": None,
                    "lddt_matched_residues": None,
                    "lddt_reference_residues": None,
                    "usalign_options": "",
                    "geometry_status": "not_scored",
                    "clashes_top": None,
                    "bond_outliers_top": None,
                    "angle_outliers_top": None,
                    "clashes_max": None,
                    "bond_outliers_max": None,
                    "angle_outliers_max": None,
                    "coords_finite": rec.get("coords_finite"),
                    "record_path": str(record_path),
                    "reference_cif": str(reference),
                    "top_model_cif": "",
                }

                if rec.get("status") != "fit":
                    failures.append(
                        f"{model_name}/{target}/seed-{seed}: status={rec.get('status')} "
                        f"({rec.get('failure_class')}: {rec.get('first_error_line')})"
                    )
                    summary_rows.append(row)
                    continue

                struct_root = _find_structure_root(seed_dir)
                if struct_root is None:
                    reason = f"no relayout structure folder under {seed_dir / 'structures'}"
                    row["status"] = "error"
                    row["failure_class"] = "missing_structures"
                    row["first_error_line"] = reason
                    failures.append(f"{model_name}/{target}/seed-{seed}: {reason}")
                    summary_rows.append(row)
                    continue

                if not reference.is_file():
                    reason = f"missing reference CIF {reference}"
                    row["status"] = "error"
                    row["failure_class"] = "missing_reference"
                    row["first_error_line"] = reason
                    failures.append(f"{model_name}/{target}/seed-{seed}: {reason}")
                    summary_rows.append(row)
                    continue

                top_metrics, per_sample = _score_tm_lddt(
                    struct_root,
                    seed,
                    reference,
                    args.usalign,
                    args.residue_match,
                    args.reference_numbering,
                    args.max_mismatch,
                    all_samples=args.all_samples,
                    usalign_fast=args.usalign_fast,
                )
                geom = _score_geometry_for_seed(struct_root, seed, int(top_metrics["sample"]), args.monlib)
                row.update(
                    {
                        "top_sample": top_metrics["sample"],
                        "ranking_score": top_metrics["ranking_score"],
                        "tm_score": top_metrics["tm_score"],
                        "rmsd": top_metrics["rmsd"],
                        "lddt": top_metrics["lddt"],
                        "lddt_matched_residues": top_metrics["lddt_matched_residues"],
                        "lddt_reference_residues": top_metrics["lddt_reference_residues"],
                        "usalign_options": top_metrics["usalign_options"],
                        "top_model_cif": top_metrics["model_cif"],
                        **geom,
                    }
                )
                if args.all_samples:
                    for item in per_sample:
                        sample_rows.append({"target": target, "model": model_name, "program": row["program"], **item})
                if args.with_interfaces and spec.get("fold_input") is not None:
                    iface_csv = args.out_dir / f"interfaces_{model_name}_{target}_seed-{seed}.csv"
                    row["interfaces_status"] = _score_interfaces(
                        struct_root,
                        (target, Path(spec["fold_input"]), reference),
                        args.ccd,
                        iface_csv,
                        bench_targets=args.bench_targets,
                        chain_maps=args.chain_maps,
                        all_samples=args.all_samples,
                    )
                summary_rows.append(row)

    with csv_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: _fmt(row.get(k)) if isinstance(row.get(k), float) else ("" if row.get(k) is None else row.get(k)) for k in CSV_COLUMNS})

    if args.all_samples and sample_rows:
        sample_cols = (
            "target",
            "model",
            "program",
            "seed",
            "sample",
            "top_ranked",
            "ranking_score",
            "tm_score",
            "rmsd",
            "lddt",
            "lddt_matched_residues",
            "lddt_reference_residues",
            "usalign_options",
            "model_cif",
        )
        with all_samples_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sample_cols))
            writer.writeheader()
            for item in sample_rows:
                writer.writerow({k: _fmt(item.get(k)) if isinstance(item.get(k), float) else item.get(k) for k in sample_cols})

    payload = {
        "schema_version": 1,
        "baseline_root": str(args.baseline_root),
        "models": models,
        "seeds": seeds,
        "residue_match": args.residue_match,
        "reference_numbering": args.reference_numbering,
        "usalign_fast": bool(args.usalign_fast),
        "monlib_dir": str(args.monlib) if args.monlib else None,
        "failures": failures,
        "rows": summary_rows,
    }
    write_json_atomic(json_out, payload)
    if args.markdown_out is not None:
        dataset_note = args.dataset_note or str(args.targets or args.manifest or args.baseline_root)
        md_text = _render_markdown_summary(
            title=args.markdown_title,
            dataset_note=dataset_note,
            models=models,
            seeds=seeds,
            specs=specs,
            summary_rows=summary_rows,
            records_meta=records_meta,
            csv_out=csv_out,
            json_out=json_out,
        )
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_md = args.markdown_out.with_name(f".{args.markdown_out.name}.{os.getpid()}.tmp")
        tmp_md.write_text(md_text, encoding="utf-8")
        tmp_md.replace(args.markdown_out)
        print(f"wrote {args.markdown_out}")
    print(f"wrote {csv_out} ({len(summary_rows)} rows, {len(failures)} failures)")
    if failures and not args.allow_partial:
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
