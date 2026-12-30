"""Plot the RCSB PDB biological-assembly symmetry, stoichiometry, FLOP-waste, and memory-cliff figures.

Reads ONLY from committed RCSB PDB census, public-benchmark, molecule-type, and
memory-cliff CSVs (defaults under ``benchmarks/result-data/``) and writes ten
``figures4papers`` PNG (300 dpi with header) and header-free PDF pairs into ``--out-dir``:

1. ``fig-empirical-virtualfold-pdb-symmetry``:
   - Panel (a): Share of protein-only PDB assemblies with repeated chains (``M >= 2``) vs.
     all unique chains (``M = 1``).
   - Panel (b): Median copy count (``M``) among repeated-chain assemblies.
2. ``fig-empirical-virtualfold-pdb-copy-dist``:
   - Panel (a): Copy-factor mix (6-slice 100% stacked bars splitting ``1 (unique)`` and
     ``Partial`` cleanly so non-gray slices equal total deduplicable share).
   - Panel (b): 3D symmetry vs. sequence deduplication (``3D symmetric``,
     ``Exact A_m (3D C1)``, and ``Partial A_m+B_1 (3D C1)``).
3. ``fig-empirical-virtualfold-pdb-macromol``:
   - Panel (a): Repeated-chain share comparing protein-only vs. all macromolecules (incl. RNA/DNA).
   - Panel (b): Copy-count quantiles (Median, P75, P90) on a log scale for repeated protein assemblies.
4. ``fig-empirical-virtualfold-pdb-modern``:
   - Panel (a): Share with repeated chains across all 6 length bins (``<2k`` to ``≥32k``).
   - Panel (b): Top 8 cellular protein classes (``>=4k``) ranked by assembly count.
5. ``fig-empirical-virtualfold-flop-waste``:
   - Panel (a): Two 100% stacked bars comparing ``Assemblies`` vs. ``Residues`` by length bucket (``<2k``, ``2k–8k``, ``≥8k``).
   - Panel (b): Conservative ``O(N³)`` dense FLOP waste across ``<2k`` to ``≥32k`` (bars for
     FLOP-weighted all-assembly waste, diamonds for median waste among repeated assemblies).
6. ``fig-empirical-virtualfold-memory-cliff``:
   - Single-panel log-scale grouped bar chart of persistent BF16 2D pair and bias state across
     all real ``2k`` to ``32.9k`` PDB assemblies (including low-``M`` ``20.6k`` ``9CGQ``), with
     ``80 GiB (H100)`` and ``288 GiB (B300)`` reference lines.
7. ``fig-empirical-virtualfold-benchmarks``:
   - Single-panel grouped bar chart comparing repeated-chain share across FoldBench, CASP15,
     CASP16, and RCSB PDB (``All targets`` vs. ``Larger targets``).
8. ``fig-empirical-virtualfold-repeat-by-source``:
   - Single-panel grouped bar chart breaking down whole-complex repeat-count regimes
     (``M=1``, ``M=2``, ``M=3–4``, ``M=5–12``, ``M>12``) across all five data sources.
9. ``fig-empirical-virtualfold-protein-dna``:
   - Single-panel bar chart of repeated-chain share across length bins for ``Protein + DNA`` assemblies.
10. ``fig-empirical-virtualfold-protein-rna``:
    - Single-panel bar chart of repeated-chain share across length bins for ``Protein + RNA (incl. DNA)`` assemblies.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_symmetry_census.csv"
DEFAULT_MODERN_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_modern_breakdown.csv"
DEFAULT_CLIFF_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_memory_cliff_2k_32k.csv"
DEFAULT_BENCHMARKS_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_public_benchmarks.csv"
DEFAULT_REPEAT_SOURCE_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_repeat_by_source.csv"
DEFAULT_MOLECULE_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_molecule_type_breakdown.csv"
DEFAULT_OUT_DIR = REPO / "benchmarks" / "figures" / "out"

STEM = "fig-empirical-virtualfold-pdb-symmetry"
STEM_COPY_DIST = "fig-empirical-virtualfold-pdb-copy-dist"
STEM_MACROMOL = "fig-empirical-virtualfold-pdb-macromol"
STEM_MODERN = "fig-empirical-virtualfold-pdb-modern"
STEM_FLOP_WASTE = "fig-empirical-virtualfold-flop-waste"
STEM_MEMORY_CLIFF = "fig-empirical-virtualfold-memory-cliff"
STEM_BENCHMARKS = "fig-empirical-virtualfold-benchmarks"
STEM_REPEAT_SOURCE = "fig-empirical-virtualfold-repeat-by-source"
STEM_PROTEIN_DNA = "fig-empirical-virtualfold-protein-dna"
STEM_PROTEIN_RNA = "fig-empirical-virtualfold-protein-rna"
STEMS: tuple[str, ...] = (
    STEM,
    STEM_COPY_DIST,
    STEM_MACROMOL,
    STEM_MODERN,
    STEM_FLOP_WASTE,
    STEM_MEMORY_CLIFF,
    STEM_BENCHMARKS,
    STEM_REPEAT_SOURCE,
    STEM_PROTEIN_DNA,
    STEM_PROTEIN_RNA,
)

TITLE = "Large protein complexes mostly contain repeated chains"
TITLE_COPY_DIST = "Copy-factor mix and sequence vs. 3D symmetry (Protein-only)"
TITLE_MACROMOL = "All-macromolecule boundary and copy-count quantiles"
TITLE_MODERN = "Repeated Chains in Protein Complexes"
TITLE_FLOP_WASTE = "Large assemblies dominate PDB residues and dense FLOP waste"
TITLE_MEMORY_CLIFF = "AlphaFold 3 Persistent BF16 2D State"
TITLE_BENCHMARKS = "Repeated-Chain Share Across Benchmarks and PDB"
TITLE_REPEAT_SOURCE = "Chain Multiplicity Distribution Across Benchmarks and PDB"
TITLE_PROTEIN_DNA = "Repeated Chains in Protein + DNA Complexes"
TITLE_PROTEIN_RNA = "Repeated Chains in Protein + RNA Complexes"
TITLES: dict[str, str] = {
    STEM: TITLE,
    STEM_COPY_DIST: TITLE_COPY_DIST,
    STEM_MACROMOL: TITLE_MACROMOL,
    STEM_MODERN: TITLE_MODERN,
    STEM_FLOP_WASTE: TITLE_FLOP_WASTE,
    STEM_MEMORY_CLIFF: TITLE_MEMORY_CLIFF,
    STEM_BENCHMARKS: TITLE_BENCHMARKS,
    STEM_REPEAT_SOURCE: TITLE_REPEAT_SOURCE,
    STEM_PROTEIN_DNA: TITLE_PROTEIN_DNA,
    STEM_PROTEIN_RNA: TITLE_PROTEIN_RNA,
}

_INT_COLS = (
    "min_tokens",
    "max_tokens_excl",
    "total_assemblies",
    "inspected_assemblies",
    "c1_3d_full_count",
    "n_exact_am",
    "n_partial_am_b1",
    "n_unique_m1",
)
_FLOAT_COLS = (
    "pct_3d_sym_full",
    "pct_3d_sym_inspected",
    "pct_exact_am",
    "pct_partial_am_b1",
    "pct_dedup_total",
    "pct_unique_m1",
    "pct_seq_dedup_despite_3d_c1",
    "pct_m1",
    "pct_m2",
    "pct_m3_4",
    "pct_m5_12",
    "pct_m_ge13",
    "median_m_given_ge2",
    "p75_m_given_ge2",
    "p90_m_given_ge2",
)

_MODERN_INT_COLS = (
    "min_tokens",
    "max_tokens_excl",
    "bin_total_assemblies",
    "reference_assemblies",
    "cohort_assemblies",
    "n_exact_am",
    "n_partial_am_b1",
    "n_unique_m1",
    "total_tokens_inspected",
)
_MODERN_FLOAT_COLS = (
    "pct_of_reference",
    "pct_exact_am",
    "pct_partial_am_b1",
    "pct_dedup_total",
    "pct_unique_m1",
    "pct_3d_sym",
    "pct_seq_dedup_despite_3d_c1",
    "pct_em",
    "median_m_given_ge2",
    "p75_m_given_ge2",
    "p90_m_given_ge2",
    "median_redundant_frac_given_ge2",
    "mean_redundant_frac_given_ge2",
    "median_redundant_frac_all",
    "mean_redundant_frac_all",
    "mean_tokens",
    "median_tokens",
    "token_weighted_pct_dedup_total",
    "token_weighted_pct_exact_am",
    "token_weighted_redundant_frac_all",
    "pair_mem_weighted_redundant_frac_all",
    "flop_weighted_redundant_frac_all",
    "median_dominant_m_partial",
)

_CLIFF_INT_COLS = ("tokens", "m_copies")
_CLIFF_FLOAT_COLS = (
    "z_dense_gib",
    "l_dense_gib",
    "dense_zl_gib",
    "unique_zl_gib",
    "z_conf_bf16_gib",
    "z_conf_host_2x_gib",
)


def load_census_csv(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load the committed RCSB PDB census CSV grouped by ``subset`` in bin order."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = {
                "subset": str(raw["subset"]),
                "length_bin": str(raw["length_bin"]),
                "sampling_mode": str(raw["sampling_mode"]),
            }
            for col in _INT_COLS:
                row[col] = int(raw[col])
            for col in _FLOAT_COLS:
                row[col] = float(raw[col])
            grouped.setdefault(row["subset"], []).append(row)

    if "protein_only" not in grouped or not grouped["protein_only"]:
        raise ValueError(f"missing subset 'protein_only' in {path}")
    for rows in grouped.values():
        rows.sort(key=lambda r: r["min_tokens"])
    return grouped


def load_modern_csv(path: Path) -> list[dict[str, Any]]:
    """Load the modern cryo-EM, non-viral, and redundancy breakdown CSV."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = {
                "dataset": str(raw["dataset"]),
                "cohort": str(raw["cohort"]),
                "length_bin": str(raw["length_bin"]),
                "sampling_mode": str(raw["sampling_mode"]),
            }
            for col in _MODERN_INT_COLS:
                row[col] = int(raw[col])
            for col in _MODERN_FLOAT_COLS:
                row[col] = float(raw[col])
            rows.append(row)
    if not rows:
        raise ValueError(f"empty modern breakdown CSV: {path}")
    return rows


def load_cliff_csv(path: Path) -> list[dict[str, Any]]:
    """Load the 2k–32k persistent BF16 2D state CSV ordered by token count."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = {
                "case": str(raw["case"]),
                "pdb_id": str(raw["pdb_id"]),
                "label": str(raw["label"]),
            }
            for col in _CLIFF_INT_COLS:
                row[col] = int(raw[col])
            for col in _CLIFF_FLOAT_COLS:
                row[col] = float(raw[col])
            rows.append(row)
    if not rows:
        raise ValueError(f"empty memory cliff CSV: {path}")
    rows.sort(key=lambda r: r["tokens"])
    return rows


def load_benchmarks_csv(path: Path) -> list[dict[str, Any]]:
    """Load the public benchmarks (FoldBench, CASP15, CASP16, RCSB PDB) CSV in row order."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                {
                    "cohort": str(raw["cohort"]),
                    "n_targets": int(raw["n_targets"]),
                    "overall_repeated_pct": float(raw["overall_repeated_pct"]),
                    "large_subset_label": str(raw["large_subset_label"]),
                    "large_repeated_pct": float(raw["large_repeated_pct"]),
                    "source": str(raw["source"]),
                    "doi_or_id": str(raw["doi_or_id"]),
                    "notes": str(raw["notes"]),
                }
            )
    if not rows:
        raise ValueError(f"empty public benchmarks CSV: {path}")
    return rows


_REPEAT_SOURCE_INT_COLS = (
    "n_targets",
    "n_m1_unique",
    "n_partial",
    "n_m2",
    "n_m3_4",
    "n_m5_12",
    "n_m_ge13",
    "n_dedup_total",
    "n_any_repeat",
)
_REPEAT_SOURCE_FLOAT_COLS = (
    "pct_m1_unique",
    "pct_partial",
    "pct_m2",
    "pct_m3_4",
    "pct_m5_12",
    "pct_m_ge13",
    "pct_dedup_total",
    "pct_any_repeat",
    "median_m_given_ge2",
)
_MOLECULE_INT_COLS = (
    "min_tokens",
    "max_tokens_excl",
    "total_assemblies",
    "inspected_assemblies",
    "n_exact_am",
    "n_partial_am_b1",
    "n_unique_m1",
)
_MOLECULE_FLOAT_COLS = (
    "pct_dedup_total",
    "pct_exact_am",
    "pct_partial_am_b1",
    "pct_unique_m1",
    "median_m_given_ge2",
    "p75_m_given_ge2",
    "p90_m_given_ge2",
)


def load_repeat_source_csv(path: Path) -> list[dict[str, Any]]:
    """Load the repeat-count breakdown across data sources CSV in row order."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = {
                "cohort": str(raw["cohort"]),
                "source_provenance": str(raw["source_provenance"]),
            }
            for col in _REPEAT_SOURCE_INT_COLS:
                row[col] = int(raw[col])
            for col in _REPEAT_SOURCE_FLOAT_COLS:
                row[col] = float(raw[col])
            rows.append(row)
    if not rows:
        raise ValueError(f"empty repeat-by-source CSV: {path}")
    return rows


def load_molecule_type_csv(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load the RCSB PDB molecule-type breakdown CSV grouped by ``molecule_type``."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = {
                "molecule_type": str(raw["molecule_type"]),
                "length_bin": str(raw["length_bin"]),
                "sampling_mode": str(raw["sampling_mode"]),
            }
            for col in _MOLECULE_INT_COLS:
                row[col] = int(raw[col])
            for col in _MOLECULE_FLOAT_COLS:
                row[col] = float(raw[col])
            grouped.setdefault(row["molecule_type"], []).append(row)
    if not grouped:
        raise ValueError(f"empty molecule-type breakdown CSV: {path}")
    for rows in grouped.values():
        rows.sort(key=lambda r: r["min_tokens"])
    return grouped


def _fmt_m(val: float) -> str:
    return f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"


def _fmt_gib(val: float) -> str:
    if val >= 1000.0:
        return f"{val:,.0f}"
    if val >= 20.0:
        return f"{val:.0f}"
    if val >= 10.0 and abs(val - round(val)) < 0.05:
        return f"{val:.0f}"
    # Preserve exact quarter-GiB values (e.g., 6.25) instead of half-to-even rounding to 6.2.
    if val < 10.0 and abs(val * 4.0 - round(val * 4.0)) < 1e-6 and abs(val * 2.0 - round(val * 2.0)) > 1e-6:
        return f"{val:.2f}"
    return f"{val:.1f}"


def _cliff_length_label(row: dict[str, Any]) -> str:
    """Format the memory-cliff x-tick length label, reporting 1-decimal k from exact tokens for >=32k."""
    label = str(row["label"])
    tokens = int(row["tokens"])
    if label == "32k" and tokens >= 32000:
        return f"{tokens / 1000.0:.1f}k"
    return label


def _clean_family_name(raw: str) -> str:
    s = raw.strip()
    if s.upper().endswith(" PROTEIN"):
        s = s[: -len(" PROTEIN")].strip()
    return s[:1].upper() + s[1:].lower() if s else s


def _format_bin_label(raw: str) -> str:
    return raw.replace(">=", "≥")


def _build_subtitle(prot_rows: list[dict[str, Any]]) -> str:
    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    return f"RCSB PDB proteins (N = {n_prot:,})"


def _build_macromol_subtitle(
    prot_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
) -> str:
    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    n_all = sum(r["total_assemblies"] for r in all_rows)
    return f"RCSB PDB: {n_prot:,} protein-only vs. {n_all:,} all"


def _build_modern_subtitle(prot_rows: list[dict[str, Any]]) -> str:
    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    return f"RCSB PDB proteins (N = {n_prot:,}, through Dec 2026)"


def _compute_archive_buckets(red_rows: list[dict[str, Any]]) -> tuple[list[str], list[float], list[float], int]:
    """Compute entry-share (%) and token-share (%) across ``<2k``, ``2k–8k``, ``≥8k``."""
    buckets: list[tuple[str, int, int | None]] = [
        ("<2k", 0, 2000),
        ("2k–8k", 2000, 8000),
        ("≥8k", 8000, None),
    ]
    entry_counts: list[int] = []
    token_totals: list[float] = []
    for _, lo, hi in buckets:
        in_bucket = [
            r
            for r in red_rows
            if r["min_tokens"] >= lo and (hi is None or r["min_tokens"] < hi)
        ]
        entries = sum(r["bin_total_assemblies"] for r in in_bucket)
        tokens = sum(
            float(r["total_tokens_inspected"])
            if r["sampling_mode"] == "exhaustive"
            else r["mean_tokens"] * float(r["bin_total_assemblies"])
            for r in in_bucket
        )
        entry_counts.append(entries)
        token_totals.append(tokens)

    total_entries = sum(entry_counts)
    total_tokens = sum(token_totals)
    entry_shares = [100.0 * c / total_entries for c in entry_counts]
    token_shares = [100.0 * t / total_tokens for t in token_totals]
    return [b[0] for b in buckets], entry_shares, token_shares, total_entries


def _build_flop_waste_subtitle(total_entries: int) -> str:
    return f"RCSB PDB proteins (N = {total_entries:,})"


def _build_molecule_subtitle(display_name: str, mol_rows: list[dict[str, Any]]) -> str:
    n_total = sum(r["total_assemblies"] for r in mol_rows)
    return f"RCSB PDB {display_name} assemblies (N = {n_total:,}, through Dec 2026)"


def plot_pdb_census(data_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 1: simplified two-panel RCSB PDB repeated-chain empirical figure."""
    grouped = load_census_csv(data_path)
    prot_rows = grouped["protein_only"]

    bins = [r["length_bin"] for r in prot_rows]
    bin_labels = [_format_bin_label(b) for b in bins]
    xs = list(range(len(bins)))

    repeated_pct = [r["pct_dedup_total"] for r in prot_rows]
    unique_pct = [r["pct_unique_m1"] for r in prot_rows]
    median_m = [r["median_m_given_ge2"] for r in prot_rows]

    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    n_exh_prot = sum(r["inspected_assemblies"] for r in prot_rows if r["sampling_mode"] == "exhaustive")

    print(f"[{STEM}] protein_only N={n_prot:,}, exhaustive_ge4k={n_exh_prot:,}")
    for i, b in enumerate(bins):
        print(
            f"  {b:7s} | repeated={repeated_pct[i]:5.2f}% unique={unique_pct[i]:5.2f}% "
            f"median_M={median_m[i]:4.1f}x"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.55))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.745, bottom=0.135, wspace=0.22)

    col_blue = fs.PALETTE["blue_main"]
    col_light_gray = fs.tint(fs.PALETTE["neutral"], 0.58)
    col_green = fs.PALETTE["green_4"]

    bar_w = 0.60
    ax0.bar(
        xs,
        repeated_pct,
        width=bar_w,
        color=col_blue,
        edgecolor="black",
        linewidth=1.6,
        zorder=2,
        label="Repeated chains (M ≥ 2)",
    )
    ax0.bar(
        xs,
        unique_pct,
        bottom=repeated_pct,
        width=bar_w,
        color=col_light_gray,
        edgecolor="black",
        linewidth=1.6,
        zorder=2,
        label="All unique chains (M = 1)",
    )

    for i, pct in enumerate(repeated_pct):
        lbl = f"{pct:.1f}%"
        if pct >= 14.0:
            ax0.text(
                xs[i],
                pct - 3.6,
                lbl,
                ha="center",
                va="top",
                fontsize=11.5,
                fontweight="bold",
                color="white",
                zorder=5,
            )
        else:
            ax0.text(
                xs[i],
                pct + 2.2,
                lbl,
                ha="center",
                va="bottom",
                fontsize=11.5,
                fontweight="bold",
                color=fs.INK,
                zorder=5,
            )

    ax0.set_xlim(-0.55, len(bins) - 0.45)
    ax0.set_ylim(0.0, 114.0)
    ax0.spines["left"].set_bounds(0.0, 100.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(bin_labels, fontsize=13.0)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_xlabel("Assembly length (residues)", fontsize=14.0, labelpad=8)
    ax0.set_ylabel("Share of assemblies (%)", fontsize=14.0, y=50.0 / 114.0)
    ax0.set_title(
        "(a) Share with repeated chains",
        loc="left",
        fontsize=15.0,
        fontweight="bold",
        pad=26,
    )
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=col_blue, edgecolor="black", linewidth=1.4, label="Repeated chains (M ≥ 2)"),
        Patch(facecolor=col_light_gray, edgecolor="black", linewidth=1.4, label="All unique chains (M = 1)"),
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=11.5,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.45,
    )

    max_m = max(median_m) if median_m else 60.0
    tick_step = 20 if max_m >= 50.0 else max(1, int(round(max_m / 4.0)))
    top_tick = int(((int(max_m) + tick_step - 1) // tick_step) * tick_step)
    y_top = top_tick * 1.14

    ax1.bar(
        xs,
        median_m,
        width=bar_w,
        color=col_green,
        edgecolor="black",
        linewidth=1.6,
        zorder=2,
        label="Median copies when repeated (M ≥ 2)",
    )

    label_pad = y_top * 0.024
    for i, mval in enumerate(median_m):
        ax1.text(
            xs[i],
            mval + label_pad,
            f"{_fmt_m(mval)}×",
            ha="center",
            va="bottom",
            fontsize=12.0,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )

    yticks_b = list(range(0, top_tick + 1, tick_step))
    ax1.set_xlim(-0.55, len(bins) - 0.45)
    ax1.set_ylim(0.0, y_top)
    ax1.spines["left"].set_bounds(0.0, float(top_tick))
    ax1.set_xticks(xs)
    ax1.set_xticklabels(bin_labels, fontsize=13.0)
    ax1.set_yticks(yticks_b)
    ax1.set_xlabel("Assembly length (residues)", fontsize=14.0, labelpad=8)
    ax1.set_ylabel("Median copies per chain (M)", fontsize=14.0, y=(top_tick * 0.5) / y_top)
    ax1.set_title(
        "(b) Median copy count (M) when repeated",
        loc="left",
        fontsize=15.0,
        fontweight="bold",
        pad=26,
    )
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=col_green, edgecolor="black", linewidth=1.4, label="Median copies when repeated (M ≥ 2)"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=1,
        fontsize=11.5,
        frameon=False,
        handletextpad=0.45,
    )

    fs.header(fig, TITLE, _build_subtitle(prot_rows))
    return fs.save(fig, out_dir, STEM)


def plot_copy_dist(data_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 2: 6-slice copy-factor mix and 3-slice 3D vs. sequence deduplication."""
    grouped = load_census_csv(data_path)
    prot_rows = grouped["protein_only"]

    bins = [r["length_bin"] for r in prot_rows]
    bin_labels = [_format_bin_label(b) for b in bins]
    xs = list(range(len(bins)))

    m_ge13 = [r["pct_m_ge13"] for r in prot_rows]
    m_5_12 = [r["pct_m5_12"] for r in prot_rows]
    m_3_4 = [r["pct_m3_4"] for r in prot_rows]
    m_2 = [r["pct_m2"] for r in prot_rows]
    partial_am = [r["pct_partial_am_b1"] for r in prot_rows]
    unique_m1 = [r["pct_unique_m1"] for r in prot_rows]

    sym_3d_insp = [r["pct_3d_sym_inspected"] for r in prot_rows]
    exact_c1 = [max(0.0, r["pct_exact_am"] - r["pct_3d_sym_inspected"]) for r in prot_rows]
    dedup_tot = [r["pct_dedup_total"] for r in prot_rows]

    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    n_exh_prot = sum(r["inspected_assemblies"] for r in prot_rows if r["sampling_mode"] == "exhaustive")

    print(f"[{STEM_COPY_DIST}] protein_only N={n_prot:,}, exhaustive_ge4k={n_exh_prot:,}")
    for i, b in enumerate(bins):
        print(
            f"  {b:7s} | >12={m_ge13[i]:5.2f}% 5-12={m_5_12[i]:5.2f}% 3-4={m_3_4[i]:5.2f}% "
            f"2={m_2[i]:5.2f}% partial={partial_am[i]:5.2f}% unique={unique_m1[i]:5.2f}% | "
            f"3D_sym={sym_3d_insp[i]:5.2f}% +exact_C1={exact_c1[i]:5.2f}% +partial={partial_am[i]:5.2f}% "
            f"tot={dedup_tot[i]:5.2f}%"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.6, 6.25))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.715, bottom=0.135, wspace=0.20)

    col_ge13 = fs.PALETTE["green_4"]
    col_5_12 = fs.PALETTE["blue_main"]
    col_3_4 = fs.PALETTE["blue_secondary"]
    col_2 = fs.tint(fs.PALETTE["blue_secondary"], 0.45)
    col_partial = fs.tint(fs.PALETTE["brown"], 0.46)
    col_unique = fs.tint(fs.PALETTE["neutral"], 0.62)
    col_gold = fs.PALETTE["highlight"]

    # ------------------------------------------------------------------
    # Panel A: 6-slice 100% stacked bars (non-gray sums to pct_dedup_total)
    # ------------------------------------------------------------------
    bar_w = 0.60
    bands: list[tuple[list[float], str, str, str]] = [
        (m_ge13, col_ge13, ">12", "white"),
        (m_5_12, col_5_12, "5–12", "white"),
        (m_3_4, col_3_4, "3–4", "white"),
        (m_2, col_2, "2", fs.INK),
        (partial_am, col_partial, "Partial", fs.INK),
        (unique_m1, col_unique, "1 (unique)", fs.INK),
    ]

    bottoms = [0.0] * len(bins)
    for vals, color, label, txt_color in bands:
        ax0.bar(
            xs,
            vals,
            bottom=bottoms,
            width=bar_w,
            color=color,
            edgecolor="black",
            linewidth=1.35,
            zorder=2,
            label=label,
        )
        for i, (b_lo, val) in enumerate(zip(bottoms, vals)):
            if val >= 10.0:
                ax0.text(
                    xs[i],
                    b_lo + val * 0.5,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=txt_color,
                    zorder=5,
                )
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    ax0.set_xlim(-0.55, len(bins) - 0.45)
    ax0.set_ylim(0.0, 112.0)
    ax0.spines["left"].set_bounds(0.0, 100.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(bin_labels, fontsize=13.0)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_xlabel("Assembly length (residues)", fontsize=14.0, labelpad=8)
    ax0.set_ylabel("Share of assemblies (%)", fontsize=14.0, y=50.0 / 112.0)
    ax0.set_title(
        "(a) Copy-factor mix",
        loc="left",
        fontsize=14.8,
        fontweight="bold",
        pad=46,
    )
    fs.light_grid(ax0, axis="y")

    # Ascending order left-to-right across 2 compact rows (ncol=3 fills column-first):
    # Row 1: 1 (unique), Partial, 2   |   Row 2: 3–4, 5–12, >12
    asc = list(reversed(bands))
    ordered_a = [asc[0], asc[3], asc[1], asc[4], asc[2], asc[5]]
    handles_a = [
        Patch(facecolor=color, edgecolor="black", linewidth=1.3, label=label)
        for _, color, label, _ in ordered_a
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.005),
        ncol=3,
        fontsize=10.6,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    # ------------------------------------------------------------------
    # Panel B: 3-slice 3D symmetry vs. sequence deduplication
    # ------------------------------------------------------------------
    bottom_partial_b = [s + ex for s, ex in zip(sym_3d_insp, exact_c1)]
    ax1.bar(
        xs,
        sym_3d_insp,
        width=bar_w,
        color=col_5_12,
        edgecolor="black",
        linewidth=1.45,
        zorder=2,
        label="3D symmetric",
    )
    ax1.bar(
        xs,
        exact_c1,
        bottom=sym_3d_insp,
        width=bar_w,
        color=col_gold,
        edgecolor="black",
        linewidth=1.45,
        zorder=2,
        label=r"Exact $A_m$ (3D C1)",
    )
    ax1.bar(
        xs,
        partial_am,
        bottom=bottom_partial_b,
        width=bar_w,
        color=col_partial,
        edgecolor="black",
        linewidth=1.45,
        zorder=2,
        label=r"Partial $A_m+B_1$ (3D C1)",
    )

    for i, (base_p, part_v, tot) in enumerate(zip(bottom_partial_b, partial_am, dedup_tot)):
        bar_top = base_p + part_v
        ax1.text(
            xs[i],
            bar_top + 1.8,
            f"{tot:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )
        if part_v >= 10.0:
            ax1.text(
                xs[i],
                base_p + part_v * 0.5,
                f"+{part_v:.1f}%",
                ha="center",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color=fs.INK,
                zorder=5,
            )

    ax1.set_xlim(-0.55, len(bins) - 0.45)
    ax1.set_ylim(0.0, 112.0)
    ax1.spines["left"].set_bounds(0.0, 100.0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(bin_labels, fontsize=13.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Assembly length (residues)", fontsize=14.0, labelpad=8)
    ax1.set_ylabel("Share of assemblies (%)", fontsize=14.0, y=50.0 / 112.0)
    ax1.set_title(
        "(b) 3D symmetry vs. sequence deduplication",
        loc="left",
        fontsize=14.8,
        fontweight="bold",
        pad=46,
    )
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=col_5_12, edgecolor="black", linewidth=1.3, label="3D symmetric"),
        Patch(facecolor=col_partial, edgecolor="black", linewidth=1.3, label=r"Partial $A_m+B_1$ (3D C1)"),
        Patch(facecolor=col_gold, edgecolor="black", linewidth=1.3, label=r"Exact $A_m$ (3D C1)"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.005),
        ncol=2,
        fontsize=10.6,
        frameon=False,
        columnspacing=0.95,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    fs.header(fig, TITLE_COPY_DIST, _build_subtitle(prot_rows))
    return fs.save(fig, out_dir, STEM_COPY_DIST)


def plot_macromol(data_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 3: all-macromolecule boundary and copy-count quantiles."""
    grouped = load_census_csv(data_path)
    if "all_macromol" not in grouped or not grouped["all_macromol"]:
        raise ValueError(f"missing subset 'all_macromol' in {data_path}")
    prot_rows = grouped["protein_only"]
    all_rows = grouped["all_macromol"]

    bins = [r["length_bin"] for r in prot_rows]
    all_bins = [r["length_bin"] for r in all_rows]
    if bins != all_bins:
        raise ValueError(f"bin mismatch between protein_only ({bins}) and all_macromol ({all_bins})")
    bin_labels = [_format_bin_label(b) for b in bins]
    xs = list(range(len(bins)))

    dedup_prot = [r["pct_dedup_total"] for r in prot_rows]
    dedup_all = [r["pct_dedup_total"] for r in all_rows]
    median_m = [r["median_m_given_ge2"] for r in prot_rows]
    p75_m = [r["p75_m_given_ge2"] for r in prot_rows]
    p90_m = [r["p90_m_given_ge2"] for r in prot_rows]

    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    n_all = sum(r["total_assemblies"] for r in all_rows)
    n_exh_all = sum(r["inspected_assemblies"] for r in all_rows if r["sampling_mode"] == "exhaustive")

    print(f"[{STEM_MACROMOL}] protein_only N={n_prot:,}, all_macromol N={n_all:,}, exhaustive_ge4k={n_exh_all:,}")
    for i, b in enumerate(bins):
        print(
            f"  {b:7s} | prot_dedup={dedup_prot[i]:5.2f}% all_dedup={dedup_all[i]:5.2f}% "
            f"| M med={median_m[i]:5.1f}x p75={p75_m[i]:5.1f}x p90={p90_m[i]:5.1f}x"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.6, 5.95))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.750, bottom=0.135, wspace=0.22)

    col_blue = fs.PALETTE["blue_main"]
    col_red = fs.PALETTE["red_strong"]
    col_green = fs.PALETTE["green_4"]
    col_ink = fs.PALETTE["ink"]
    col_band = fs.tint(fs.PALETTE["green_4"], 0.18)

    bar_w = 0.36
    offset = 0.20
    xs_prot = [x - offset for x in xs]
    xs_all = [x + offset for x in xs]

    ax0.bar(
        xs_prot,
        dedup_prot,
        width=bar_w,
        color=col_blue,
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
        label="Protein-only",
    )
    ax0.bar(
        xs_all,
        dedup_all,
        width=bar_w,
        color=col_red,
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
        label="All macromolecules",
    )

    for xp, vp, xa, va in zip(xs_prot, dedup_prot, xs_all, dedup_all):
        ax0.text(
            xp,
            vp + 1.6,
            f"{vp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=col_blue,
            zorder=5,
        )
        ax0.text(
            xa,
            va + 1.6,
            f"{va:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=col_red,
            zorder=5,
        )

    ax0.set_xlim(-0.55, len(bins) - 0.45)
    ax0.set_ylim(0.0, 112.0)
    ax0.spines["left"].set_bounds(0.0, 100.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(bin_labels, fontsize=13.0)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_xlabel("Assembly length (residues / nt)", fontsize=14.0, labelpad=8)
    ax0.set_ylabel("Repeated-chain share (%)", fontsize=14.0, y=50.0 / 112.0)
    ax0.set_title(
        "(a) Repeated-chain share: Protein vs. All",
        loc="left",
        fontsize=14.8,
        fontweight="bold",
        pad=28,
    )
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=col_blue, edgecolor="black", linewidth=1.4, label="Protein-only"),
        Patch(facecolor=col_red, edgecolor="black", linewidth=1.4, label="All macromolecules"),
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.00),
        ncol=2,
        fontsize=11.5,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.45,
    )

    ax1.fill_between(xs, median_m, p90_m, color=col_band, zorder=1)
    ax1.plot(
        xs,
        p90_m,
        color=col_ink,
        linestyle=":",
        linewidth=2.4,
        marker="^",
        markersize=7.5,
        markerfacecolor=col_ink,
        markeredgecolor="white",
        markeredgewidth=1.0,
        zorder=4,
        label="P90",
    )
    ax1.plot(
        xs,
        p75_m,
        color=col_blue,
        linestyle="--",
        linewidth=2.3,
        marker="s",
        markersize=7.0,
        markerfacecolor=col_blue,
        markeredgecolor="white",
        markeredgewidth=1.0,
        zorder=4,
        label="P75",
    )
    ax1.plot(
        xs,
        median_m,
        color=col_green,
        linestyle="-",
        linewidth=2.6,
        marker="o",
        markersize=7.8,
        markerfacecolor=col_green,
        markeredgecolor="white",
        markeredgewidth=1.1,
        zorder=5,
        label="Median",
    )

    ax1.set_yscale("log")
    max_p90 = max(p90_m) if p90_m else 240.0
    base_ticks = [1, 2, 5, 10, 20, 60, 120, 240]
    ticks_b = [t for t in base_ticks if t <= max(max_p90 * 1.15, 240.0)]
    if max_p90 > ticks_b[-1]:
        top_tick_b = int(round(max_p90))
        ticks_b.append(top_tick_b)
    else:
        top_tick_b = ticks_b[-1]
    y_top_b = max(float(top_tick_b) ** (112.0 / 100.0), max_p90 * 1.90)

    for i in range(len(xs)):
        med_v = median_m[i]
        p75_v = p75_m[i]
        p90_v = p90_m[i]

        ax1.text(
            xs[i],
            med_v / 1.24,
            f"{_fmt_m(med_v)}×",
            ha="center",
            va="top",
            fontsize=10.2,
            fontweight="bold",
            color=col_green,
            zorder=6,
        )
        ax1.text(
            xs[i],
            p90_v * 1.24,
            f"{_fmt_m(p90_v)}×",
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
            color=col_ink,
            zorder=6,
        )
        if i == len(xs) - 1 and p75_v > med_v * 1.6:
            ax1.text(
                xs[i] + 0.04,
                p75_v / 1.28,
                f"{_fmt_m(p75_v)}×",
                ha="center",
                va="top",
                fontsize=9.8,
                fontweight="bold",
                color=col_blue,
                zorder=6,
            )
        elif i == len(xs) - 2 and p75_v > med_v * 2.2 and p90_v > p75_v * 1.8:
            ax1.text(
                xs[i] + 0.06,
                p75_v / 1.22,
                f"{_fmt_m(p75_v)}×",
                ha="left",
                va="top",
                fontsize=9.8,
                fontweight="bold",
                color=col_blue,
                zorder=6,
            )

    ax1.set_xlim(-0.45, len(bins) - 0.35)
    ax1.set_ylim(1.0, y_top_b)
    ax1.spines["left"].set_bounds(1.0, float(top_tick_b))
    ax1.yaxis.set_major_locator(FixedLocator(ticks_b))
    ax1.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks_b]))
    ax1.yaxis.set_minor_locator(NullLocator())
    ax1.set_xticks(xs)
    ax1.set_xticklabels(bin_labels, fontsize=13.0)
    ax1.set_xlabel("Assembly length (residues / nt)", fontsize=14.0, labelpad=8)
    ax1.set_ylabel("Copies per chain, M (log scale)", fontsize=14.0, y=50.0 / 112.0)
    ax1.set_title(
        "(b) Copy-count quantiles when repeated (M ≥ 2)",
        loc="left",
        fontsize=14.8,
        fontweight="bold",
        pad=28,
    )
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Line2D([0], [0], color=col_green, lw=2.5, marker="o", markersize=7.0, label="Median"),
        Line2D([0], [0], color=col_blue, lw=2.3, ls="--", marker="s", markersize=6.5, label="P75"),
        Line2D([0], [0], color=col_ink, lw=2.4, ls=":", marker="^", markersize=7.0, label="P90"),
        Patch(facecolor=col_band, edgecolor="none", label="Median–P90 band"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.00),
        ncol=4,
        fontsize=10.5,
        frameon=False,
        columnspacing=0.85,
        handletextpad=0.4,
    )

    fs.header(fig, TITLE_MACROMOL, _build_macromol_subtitle(prot_rows, all_rows))
    return fs.save(fig, out_dir, STEM_MACROMOL)


def plot_modern(
    modern_path: Path,
    out_dir: Path,
    *,
    census_path: Path | None = None,
) -> list[Path]:
    """Render Figure 4: unified single-series repeated-chain share by length and cellular class."""
    resolved_census = _resolve_companion_path(
        census_path, modern_path, "virtualfold_pdb_symmetry_census.csv", DEFAULT_DATA
    )
    prot_rows = load_census_csv(resolved_census)["protein_only"]
    modern_rows = load_modern_csv(modern_path)

    bins = [r["length_bin"] for r in prot_rows]
    bin_labels = [_format_bin_label(b) for b in bins]
    xs = list(range(len(bins)))
    repeated_pct = [r["pct_dedup_total"] for r in prot_rows]

    kw_rows = sorted(
        [r for r in modern_rows if r["dataset"] == "non_viral_top_keywords"],
        key=lambda r: r["cohort_assemblies"],
        reverse=True,
    )[:8]
    if not kw_rows:
        raise ValueError(f"missing dataset 'non_viral_top_keywords' in {modern_path}")

    fam_labels = [f"{_clean_family_name(r['cohort'])} (N={r['cohort_assemblies']:,})" for r in kw_rows]
    fam_pcts = [r["pct_dedup_total"] for r in kw_rows]
    fam_med_m = [r["median_m_given_ge2"] for r in kw_rows]

    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    n_exh_prot = sum(r["inspected_assemblies"] for r in prot_rows if r["sampling_mode"] == "exhaustive")
    print(f"[{STEM_MODERN}] protein_only N={n_prot:,}, exhaustive_ge4k={n_exh_prot:,}")
    for b, pct in zip(bins, repeated_pct):
        print(f"  {b:7s} | repeated={pct:5.2f}%")
    for lbl, pct, med_m in zip(fam_labels, fam_pcts, fam_med_m):
        print(f"  class {lbl:24s} | repeated={pct:5.2f}% median_M={med_m:4.1f}")

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.8, 5.95), gridspec_kw={"width_ratios": [1.06, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.755, bottom=0.135, wspace=0.43)

    col_blue = fs.PALETTE["blue_main"]

    bar_w = 0.60
    ax0.bar(
        xs,
        repeated_pct,
        width=bar_w,
        color=col_blue,
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
    )

    for xpos, val in zip(xs, repeated_pct):
        ax0.text(
            xpos,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.8,
            fontweight="bold",
            color=col_blue,
            zorder=5,
        )

    ax0.set_xlim(-0.55, len(bins) - 0.45)
    ax0.set_ylim(0.0, 114.0)
    ax0.spines["left"].set_bounds(0.0, 100.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(bin_labels, fontsize=13.0)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_xlabel("Assembly length (residues)", fontsize=14.0, labelpad=8)
    ax0.set_ylabel("Share with repeated chains (%)", fontsize=14.0, y=50.0 / 114.0)
    ax0.set_title(
        "(a) By sequence length",
        loc="left",
        fontsize=14.6,
        fontweight="bold",
        pad=22,
    )
    fs.light_grid(ax0, axis="y")

    ys = list(range(len(kw_rows)))
    bars_b = ax1.barh(
        ys,
        fam_pcts,
        height=0.64,
        color=col_blue,
        edgecolor="black",
        linewidth=1.4,
        zorder=2,
    )
    ax1.invert_yaxis()
    ax1.set_yticks(ys)
    ax1.set_yticklabels(fam_labels, fontsize=11.5)
    x_max_b = 138.0
    ax1.set_xlim(0.0, x_max_b)
    ax1.spines["bottom"].set_bounds(0.0, 100.0)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Share with repeated chains (%)", fontsize=14.0, labelpad=8, x=50.0 / x_max_b)
    ax1.set_title(
        "(b) By cellular protein class",
        loc="left",
        fontsize=14.6,
        fontweight="bold",
        pad=22,
    )
    ax1.text(
        0.0,
        1.015,
        "≥4k residues · M = median repeats",
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.0,
        color=fs.MUTED,
    )
    fs.light_grid(ax1, axis="x")

    for bar, pct, med_m in zip(bars_b, fam_pcts, fam_med_m):
        ax1.text(
            pct + 2.0,
            bar.get_y() + bar.get_height() * 0.5,
            f"{pct:.1f}% (M={_fmt_m(med_m)})",
            ha="left",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )

    fs.header(fig, TITLE_MODERN, _build_modern_subtitle(prot_rows))
    return fs.save(fig, out_dir, STEM_MODERN)


def plot_flop_waste(modern_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 5: PDB entry vs. token archive share and conservative O(N^3) FLOP waste."""
    modern_rows = load_modern_csv(modern_path)

    red_rows = sorted(
        [r for r in modern_rows if r["dataset"] == "length_bin_redundancy" and r["length_bin"] != ">=4k_all"],
        key=lambda r: r["min_tokens"],
    )
    if not red_rows:
        raise ValueError(f"missing dataset 'length_bin_redundancy' in {modern_path}")

    bucket_labels, entry_shares, token_shares, total_entries = _compute_archive_buckets(red_rows)

    bins = [r["length_bin"] for r in red_rows]
    bin_labels = [_format_bin_label(b) for b in bins]
    xs_b = list(range(len(bins)))
    flop_waste = [r["flop_weighted_redundant_frac_all"] * 100.0 for r in red_rows]
    med_waste_ge2 = [r["median_redundant_frac_given_ge2"] * 100.0 for r in red_rows]

    print(f"[{STEM_FLOP_WASTE}] protein_only N={total_entries:,}")
    for bl, es, ts in zip(bucket_labels, entry_shares, token_shares):
        print(f"  bucket {bl:5s} | entries={es:5.2f}% tokens={ts:5.2f}%")
    for b, fw, mw in zip(bins, flop_waste, med_waste_ge2):
        print(f"  {b:7s} | flop_weighted_waste={fw:5.2f}% median_waste_ge2={mw:5.2f}%")

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.4, 5.95), gridspec_kw={"width_ratios": [0.78, 1.32]})
    fig.subplots_adjust(left=0.068, right=0.985, top=0.750, bottom=0.135, wspace=0.22)

    col_light_gray = fs.tint(fs.PALETTE["neutral"], 0.62)
    col_blue_sec = fs.PALETTE["blue_secondary"]
    col_blue = fs.PALETTE["blue_main"]
    col_green = fs.PALETTE["green_4"]

    # ------------------------------------------------------------------
    # Panel A: Two 100% stacked bars (Assemblies vs. Tokens by length)
    # ------------------------------------------------------------------
    xs_stack = [0, 1]
    bar_w_a = 0.50
    stack_specs = [
        (bucket_labels[0], [entry_shares[0], token_shares[0]], col_light_gray, fs.INK),
        (bucket_labels[1], [entry_shares[1], token_shares[1]], col_blue_sec, "white"),
        (bucket_labels[2], [entry_shares[2], token_shares[2]], col_blue, "white"),
    ]

    bottoms = [0.0, 0.0]
    for seg_idx, (lbl, vals, color, txt_col) in enumerate(stack_specs):
        ax0.bar(
            xs_stack,
            vals,
            bottom=bottoms,
            width=bar_w_a,
            color=color,
            edgecolor="black",
            linewidth=1.5,
            zorder=2,
            label=lbl,
        )
        for i, (b_lo, val) in enumerate(zip(bottoms, vals)):
            if val >= 5.5:
                ax0.text(
                    xs_stack[i],
                    b_lo + val * 0.5,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10.5 if val >= 10.0 else 9.6,
                    fontweight="bold",
                    color=txt_col,
                    zorder=5,
                )
            elif seg_idx == len(stack_specs) - 1:
                ax0.text(
                    xs_stack[i],
                    b_lo + val + 2.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                    color=col_blue,
                    zorder=5,
                )
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    ax0.set_xlim(-0.62, 1.62)
    ax0.set_ylim(0.0, 114.0)
    ax0.spines["left"].set_bounds(0.0, 100.0)
    ax0.set_xticks(xs_stack)
    ax0.set_xticklabels(["Assemblies", "Residues"], fontsize=13.5)
    ax0.set_yticks([0, 20, 40, 60, 80, 100])
    ax0.set_xlabel("PDB share basis", fontsize=14.0, labelpad=8)
    ax0.set_ylabel("Share of protein PDB (%)", fontsize=14.0, y=50.0 / 114.0)
    ax0.set_title(
        "(a) PDB share by length",
        loc="left",
        fontsize=14.8,
        fontweight="bold",
        pad=28,
    )
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=color, edgecolor="black", linewidth=1.3, label=lbl)
        for lbl, _, color, _ in stack_specs
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.00),
        ncol=3,
        fontsize=10.8,
        frameon=False,
        columnspacing=0.95,
        handletextpad=0.42,
    )

    # ------------------------------------------------------------------
    # Panel B: Conservative O(N^3) dense FLOP waste (bars + diamonds)
    # ------------------------------------------------------------------
    bar_w_b = 0.56
    ax1.bar(
        xs_b,
        flop_waste,
        width=bar_w_b,
        color=col_blue,
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
        label="FLOP-weighted (all, M=1 → 0%)",
    )
    ax1.plot(
        xs_b,
        med_waste_ge2,
        color=col_green,
        linestyle="--",
        linewidth=2.0,
        marker="D",
        markersize=8.2,
        markerfacecolor=col_green,
        markeredgecolor="black",
        markeredgewidth=1.2,
        zorder=5,
        label="Median when repeated (M ≥ 2)",
    )

    for i, (fw, mw) in enumerate(zip(flop_waste, med_waste_ge2)):
        if fw >= 14.0:
            ax1.text(
                xs_b[i],
                fw - 3.6,
                f"{fw:.1f}%",
                ha="center",
                va="top",
                fontsize=10.2,
                fontweight="bold",
                color="white",
                zorder=5,
            )
        else:
            ax1.text(
                xs_b[i],
                fw + 2.0,
                f"{fw:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10.2,
                fontweight="bold",
                color=col_blue,
                zorder=5,
            )
        ax1.text(
            xs_b[i],
            mw + 3.4,
            f"{mw:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color=col_green,
            zorder=6,
        )

    ax1.set_xlim(-0.55, len(bins) - 0.45)
    ax1.set_ylim(0.0, 114.0)
    ax1.spines["left"].set_bounds(0.0, 100.0)
    ax1.set_xticks(xs_b)
    ax1.set_xticklabels(bin_labels, fontsize=13.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Assembly length (residues)", fontsize=14.0, labelpad=8)
    ax1.set_ylabel("Redundant FLOP share, 1 − 1/M (%)", fontsize=14.0, y=50.0 / 114.0)
    ax1.set_title(
        "(b) Conservative O(N³) dense FLOP waste",
        loc="left",
        fontsize=14.8,
        fontweight="bold",
        pad=28,
    )
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=col_blue, edgecolor="black", linewidth=1.3, label="FLOP-weighted (all, M=1 → 0%)"),
        Line2D(
            [0],
            [0],
            color=col_green,
            linestyle="--",
            linewidth=2.0,
            marker="D",
            markersize=7.6,
            markerfacecolor=col_green,
            markeredgecolor="black",
            markeredgewidth=1.1,
            label="Median when repeated (M ≥ 2)",
        ),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.00),
        ncol=2,
        fontsize=10.5,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.45,
    )

    fs.header(
        fig,
        TITLE_FLOP_WASTE,
        _build_flop_waste_subtitle(total_entries),
    )
    return fs.save(fig, out_dir, STEM_FLOP_WASTE)


def plot_memory_cliff(cliff_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 6: single-panel log-scale BF16 2D pair and bias state across 2k–32.9k."""
    cliff_rows = load_cliff_csv(cliff_path)

    xs = list(range(len(cliff_rows)))
    x_labels = [f"{_cliff_length_label(r)}\n{r['pdb_id']} (M={r['m_copies']})" for r in cliff_rows]
    full_grid_zl = [r["dense_zl_gib"] for r in cliff_rows]
    unique_zl = [r["unique_zl_gib"] for r in cliff_rows]
    z_conf = [r["z_conf_bf16_gib"] for r in cliff_rows]

    print(f"[{STEM_MEMORY_CLIFF}] targets={len(cliff_rows)}")
    for r in cliff_rows:
        print(
            f"  {r['case']:10s} ({r['pdb_id']}, {_cliff_length_label(r):5s}, M={r['m_copies']:2d}) | "
            f"full_grid_zl={r['dense_zl_gib']:7.2f} ({_fmt_gib(r['dense_zl_gib'])}) "
            f"unique_zl={r['unique_zl_gib']:6.2f} z_conf={r['z_conf_bf16_gib']:6.2f} GiB"
        )

    fs.apply("compact")
    fig, ax = plt.subplots(1, 1, figsize=(11.4, 5.55))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.805, bottom=0.175)

    col_red = fs.PALETTE["red_strong"]
    col_blue = fs.PALETTE["blue_main"]
    col_green = fs.PALETTE["green_4"]
    col_gray = fs.PALETTE["gray"]

    bar_w = 0.255
    step = 0.275
    xs_d = [x - step for x in xs]
    xs_u = xs
    xs_c = [x + step for x in xs]

    ax.bar(
        xs_d,
        full_grid_zl,
        width=bar_w,
        color=col_red,
        edgecolor="black",
        linewidth=1.45,
        zorder=3,
        label="Full grid (Z + L)",
    )
    ax.bar(
        xs_u,
        unique_zl,
        width=bar_w,
        color=col_blue,
        edgecolor="black",
        linewidth=1.45,
        zorder=3,
        label="Deduplicated",
    )
    ax.bar(
        xs_c,
        z_conf,
        width=bar_w,
        color=col_green,
        edgecolor="black",
        linewidth=1.45,
        zorder=3,
        label="Confidence (t = 0)",
    )

    ax.set_yscale("log")
    max_gib = max(full_grid_zl + unique_zl + z_conf)
    base_ticks = [1, 3, 10, 30, 80, 288, 1000]
    ticks_y = [t for t in base_ticks if t <= max(max_gib * 1.1, 1000.0)]
    if max_gib > ticks_y[-1] * 1.25:
        top_tick = int(round(max_gib))
        ticks_y.append(top_tick)
    else:
        top_tick = ticks_y[-1]
    y_top = max(2500.0, max_gib * 2.45)

    ref_lines = (80.0, 288.0)
    ax.axhline(80.0, color=col_red, linestyle="--", linewidth=1.7, alpha=0.88, zorder=2)
    ax.axhline(288.0, color=col_gray, linestyle="--", linewidth=1.7, alpha=0.92, zorder=2)
    ax.text(
        -0.46,
        80.0 * 1.13,
        "80 GiB (H100)",
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=col_red,
        zorder=6,
    )
    ax.text(
        -0.46,
        288.0 * 1.13,
        "288 GiB (B300)",
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=fs.PALETTE["dark"],
        zorder=6,
    )

    halo = [pe.withStroke(linewidth=3.0, foreground="white"), pe.Normal()]
    for xd, vd, xu, vu, xc, vc in zip(xs_d, full_grid_zl, xs_u, unique_zl, xs_c, z_conf):
        for xpos, val, col in ((xd, vd, col_red), (xu, vu, col_blue), (xc, vc, col_green)):
            collides_ref = any(val < ref and val * 1.48 >= ref for ref in ref_lines)
            if collides_ref and val >= 15.0:
                ax.text(
                    xpos,
                    val / 1.14,
                    _fmt_gib(val),
                    ha="center",
                    va="top",
                    fontsize=9.2,
                    fontweight="bold",
                    color="white",
                    zorder=6,
                )
            else:
                txt = ax.text(
                    xpos,
                    val * 1.13,
                    _fmt_gib(val),
                    ha="center",
                    va="bottom",
                    fontsize=9.2,
                    fontweight="bold",
                    color=col,
                    zorder=6,
                )
                txt.set_path_effects(halo)

    ax.set_xlim(-0.55, len(cliff_rows) - 0.45)
    ax.set_ylim(1.0, y_top)
    ax.spines["left"].set_bounds(1.0, float(top_tick))
    ax.yaxis.set_major_locator(FixedLocator(ticks_y))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks_y]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=11.5)
    ax.set_xlabel("Real PDB assembly (length, PDB ID, M)", fontsize=14.0, labelpad=8)
    ax.set_ylabel("Persistent BF16 state (GiB, log)", fontsize=14.0, y=0.45)
    fs.light_grid(ax, axis="y")

    handles = [
        Patch(facecolor=col_red, edgecolor="black", linewidth=1.3, label="Full grid (Z + L)"),
        Patch(facecolor=col_blue, edgecolor="black", linewidth=1.3, label="Deduplicated"),
        Patch(facecolor=col_green, edgecolor="black", linewidth=1.3, label="Confidence (t = 0)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.01),
        ncol=3,
        fontsize=12.0,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )

    fs.header(fig, TITLE_MEMORY_CLIFF)
    return fs.save(fig, out_dir, STEM_MEMORY_CLIFF)


def plot_benchmarks(benchmarks_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 7: repeated-chain share across FoldBench, CASP15, CASP16, and RCSB PDB."""
    bench_rows = load_benchmarks_csv(benchmarks_path)

    xs = list(range(len(bench_rows)))
    x_labels = [f"{r['cohort']}\n(N={r['n_targets']:,})" for r in bench_rows]
    overall_pct = [r["overall_repeated_pct"] for r in bench_rows]
    large_pct = [r["large_repeated_pct"] for r in bench_rows]
    large_tags = [r["large_subset_label"] for r in bench_rows]

    print(f"[{STEM_BENCHMARKS}] cohorts={len(bench_rows)}")
    for r in bench_rows:
        print(
            f"  {r['cohort']:18s} (N={r['n_targets']:5d}) | all={r['overall_repeated_pct']:5.2f}% "
            f"large({r['large_subset_label']})={r['large_repeated_pct']:5.2f}%"
        )

    fs.apply("compact")
    fig, ax = plt.subplots(1, 1, figsize=(11.4, 5.20))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.805, bottom=0.145)

    col_med_blue = fs.PALETTE["blue_secondary"]
    col_green = fs.PALETTE["green_4"]

    bar_w = 0.34
    offset = 0.19
    xs_all = [x - offset for x in xs]
    xs_large = [x + offset for x in xs]

    ax.bar(
        xs_all,
        overall_pct,
        width=bar_w,
        color=col_med_blue,
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
        label="All targets",
    )
    ax.bar(
        xs_large,
        large_pct,
        width=bar_w,
        color=col_green,
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
        label="Larger targets",
    )

    for xa, va, xl, vl, tag in zip(xs_all, overall_pct, xs_large, large_pct, large_tags):
        ax.text(
            xa,
            va + 1.8,
            f"{va:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=col_med_blue,
            zorder=5,
        )
        ax.text(
            xl,
            vl + 1.8,
            f"{vl:.1f}%\n({tag})",
            ha="center",
            va="bottom",
            fontsize=10.0,
            linespacing=1.08,
            fontweight="bold",
            color=col_green,
            zorder=5,
        )

    ax.set_xlim(-0.55, len(bench_rows) - 0.45)
    ax.set_ylim(0.0, 115.0)
    ax.spines["left"].set_bounds(0.0, 100.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=11.8)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Share with repeated chains (%)", fontsize=14.0, y=50.0 / 115.0)
    fs.light_grid(ax, axis="y")

    handles = [
        Patch(facecolor=col_med_blue, edgecolor="black", linewidth=1.3, label="All targets"),
        Patch(facecolor=col_green, edgecolor="black", linewidth=1.3, label="Larger targets"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.00),
        ncol=2,
        fontsize=12.0,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )

    fs.header(fig, TITLE_BENCHMARKS)
    return fs.save(fig, out_dir, STEM_BENCHMARKS)


def plot_repeat_by_source(repeat_source_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 8: exact whole-complex repeat-count (M) distribution grouped by data source."""
    rows = load_repeat_source_csv(repeat_source_path)

    xs = list(range(len(rows)))
    x_labels = [f"{r['cohort']}\n(N={r['n_targets']:,})" for r in rows]

    series_specs: list[tuple[list[float], str, str, str]] = [
        (
            [r["pct_m1_unique"] + r["pct_partial"] for r in rows],
            "M=1",
            fs.tint(fs.PALETTE["neutral"], 0.62),
            fs.PALETTE["dark"],
        ),
        (
            [r["pct_m2"] for r in rows],
            "M=2",
            fs.tint(fs.PALETTE["blue_secondary"], 0.45),
            fs.PALETTE["blue_secondary"],
        ),
        (
            [r["pct_m3_4"] for r in rows],
            "M=3–4",
            fs.PALETTE["blue_secondary"],
            fs.PALETTE["blue_secondary"],
        ),
        (
            [r["pct_m5_12"] for r in rows],
            "M=5–12",
            fs.PALETTE["blue_main"],
            fs.PALETTE["blue_main"],
        ),
        (
            [r["pct_m_ge13"] for r in rows],
            "M>12",
            fs.PALETTE["green_4"],
            fs.PALETTE["green_4"],
        ),
    ]

    print(f"[{STEM_REPEAT_SOURCE}] cohorts={len(rows)}")
    for r in rows:
        m1_total = r["pct_m1_unique"] + r["pct_partial"]
        print(
            f"  {r['cohort']:18s} (N={r['n_targets']:5d}) | "
            f"M1={m1_total:5.2f}% M2={r['pct_m2']:5.2f}% M3-4={r['pct_m3_4']:5.2f}% "
            f"M5-12={r['pct_m5_12']:5.2f}% M>12={r['pct_m_ge13']:5.2f}%"
        )

    fs.apply("compact")
    fig, ax = plt.subplots(1, 1, figsize=(12.6, 5.15))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.805, bottom=0.155)

    n_series = len(series_specs)
    bar_w = 0.152
    step = 0.160
    center_shift = (n_series - 1) * 0.5

    max_val = 0.0
    for s_idx, (vals, label, face_color, txt_color) in enumerate(series_specs):
        max_val = max(max_val, max(vals) if vals else 0.0)
        bar_xs = [x + (s_idx - center_shift) * step for x in xs]
        ax.bar(
            bar_xs,
            vals,
            width=bar_w,
            color=face_color,
            edgecolor="black",
            linewidth=1.25,
            zorder=2,
            label=label,
        )
        for bx, val in zip(bar_xs, vals):
            if val >= 3.0:
                ax.text(
                    bx,
                    val + 1.3,
                    f"{val:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9.0,
                    fontweight="bold",
                    color=txt_color,
                    zorder=5,
                )

    top_tick = 80 if max_val <= 78.0 else 100
    y_top = top_tick * 1.15
    yticks = list(range(0, top_tick + 1, 20))

    ax.set_xlim(-0.54, len(rows) - 0.46)
    ax.set_ylim(0.0, y_top)
    ax.spines["left"].set_bounds(0.0, float(top_tick))
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=11.5)
    ax.set_yticks(yticks)
    ax.set_ylabel("Share of targets (%)", fontsize=14.0, y=(top_tick * 0.5) / y_top)
    fs.light_grid(ax, axis="y")

    handles = [
        Patch(facecolor=face_color, edgecolor="black", linewidth=1.25, label=label)
        for _, label, face_color, _ in series_specs
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.005),
        ncol=5,
        fontsize=11.2,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )

    fs.header(fig, TITLE_REPEAT_SOURCE)
    return fs.save(fig, out_dir, STEM_REPEAT_SOURCE)


def _plot_molecule_type_bars(
    molecule_path: Path,
    *,
    molecule_type: str,
    display_name: str,
    title: str,
    stem: str,
    out_dir: Path,
    legend_label: str | None = None,
) -> list[Path]:
    """Render a standalone single-panel repeated-chain share bar chart for one molecule class."""
    grouped = load_molecule_type_csv(molecule_path)
    if molecule_type not in grouped or not grouped[molecule_type]:
        raise ValueError(f"missing molecule_type {molecule_type!r} in {molecule_path}")
    mol_rows = grouped[molecule_type]

    bins = [r["length_bin"] for r in mol_rows]
    xs = list(range(len(bins)))
    x_labels = [f"{_format_bin_label(r['length_bin'])}\n(N={r['total_assemblies']:,})" for r in mol_rows]
    repeated_pct = [r["pct_dedup_total"] for r in mol_rows]
    n_total = sum(r["total_assemblies"] for r in mol_rows)

    print(f"[{stem}] molecule_type={molecule_type!r} N={n_total:,}")
    for r in mol_rows:
        print(
            f"  {r['length_bin']:7s} (N={r['total_assemblies']:5d}) | "
            f"repeated={r['pct_dedup_total']:5.2f}%"
        )

    fs.apply("compact")
    fig, ax = plt.subplots(1, 1, figsize=(9.6, 5.45))
    fig.subplots_adjust(left=0.100, right=0.980, top=0.755 if legend_label else 0.790, bottom=0.195)

    col_blue = fs.PALETTE["blue_main"]
    bar_w = 0.56
    ax.bar(
        xs,
        repeated_pct,
        width=bar_w,
        color=col_blue,
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
    )

    for xpos, val in zip(xs, repeated_pct):
        ax.text(
            xpos,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
            color=col_blue,
            zorder=5,
        )

    ax.set_xlim(-0.55, len(bins) - 0.45)
    ax.set_ylim(0.0, 108.0)
    ax.spines["left"].set_bounds(0.0, 100.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=11.5)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Assembly length (residues / nt)", fontsize=14.0, labelpad=8)
    ax.set_ylabel("Share with repeated chains (%)", fontsize=14.0, y=50.0 / 108.0)
    fs.light_grid(ax, axis="y")

    if legend_label is not None:
        ax.legend(
            handles=[Patch(facecolor=col_blue, edgecolor="black", linewidth=1.3, label=legend_label)],
            loc="lower left",
            bbox_to_anchor=(-0.01, 1.005),
            ncol=1,
            fontsize=11.5,
            frameon=False,
            handletextpad=0.45,
        )

    fs.header(fig, title, _build_molecule_subtitle(display_name, mol_rows))
    return fs.save(fig, out_dir, stem)


def plot_protein_dna(molecule_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 9: repeated-chain share in RCSB PDB Protein + DNA complexes."""
    return _plot_molecule_type_bars(
        molecule_path,
        molecule_type="Protein + DNA",
        display_name="Protein + DNA",
        title=TITLE_PROTEIN_DNA,
        stem=STEM_PROTEIN_DNA,
        out_dir=out_dir,
    )


def plot_protein_rna(molecule_path: Path, out_dir: Path) -> list[Path]:
    """Render Figure 10: repeated-chain share in RCSB PDB Protein + RNA (incl. DNA) complexes."""
    return _plot_molecule_type_bars(
        molecule_path,
        molecule_type="Protein + RNA (incl. DNA)",
        display_name="Protein + RNA (incl. DNA)",
        title=TITLE_PROTEIN_RNA,
        stem=STEM_PROTEIN_RNA,
        out_dir=out_dir,
        legend_label="Protein + RNA (incl. DNA)",
    )


def _resolve_companion_path(explicit: Path | None, data_path: Path, filename: str, default: Path) -> Path:
    if explicit is not None:
        return Path(explicit)
    sibling = Path(data_path).parent / filename
    return sibling if sibling.is_file() else default


def plot_all(
    data_path: Path,
    out_dir: Path,
    *,
    modern_data: Path | None = None,
    cliff_data: Path | None = None,
    benchmarks_data: Path | None = None,
    repeat_source_data: Path | None = None,
    molecule_data: Path | None = None,
) -> list[Path]:
    """Render all ten active RCSB PDB census, FLOP-waste, memory-cliff, benchmark, and molecule-type figures."""
    modern_path = _resolve_companion_path(
        modern_data, data_path, "virtualfold_pdb_modern_breakdown.csv", DEFAULT_MODERN_DATA
    )
    cliff_path = _resolve_companion_path(
        cliff_data, data_path, "virtualfold_memory_cliff_2k_32k.csv", DEFAULT_CLIFF_DATA
    )
    benchmarks_path = _resolve_companion_path(
        benchmarks_data, data_path, "virtualfold_public_benchmarks.csv", DEFAULT_BENCHMARKS_DATA
    )
    repeat_source_path = _resolve_companion_path(
        repeat_source_data, data_path, "virtualfold_repeat_by_source.csv", DEFAULT_REPEAT_SOURCE_DATA
    )
    molecule_path = _resolve_companion_path(
        molecule_data, data_path, "virtualfold_molecule_type_breakdown.csv", DEFAULT_MOLECULE_DATA
    )
    out: list[Path] = []
    out.extend(plot_pdb_census(data_path, out_dir))
    out.extend(plot_copy_dist(data_path, out_dir))
    out.extend(plot_macromol(data_path, out_dir))
    out.extend(plot_modern(modern_path, out_dir, census_path=data_path))
    out.extend(plot_flop_waste(modern_path, out_dir))
    out.extend(plot_memory_cliff(cliff_path, out_dir))
    out.extend(plot_benchmarks(benchmarks_path, out_dir))
    out.extend(plot_repeat_by_source(repeat_source_path, out_dir))
    out.extend(plot_protein_dna(molecule_path, out_dir))
    out.extend(plot_protein_rna(molecule_path, out_dir))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render RCSB PDB symmetry, FLOP-waste, memory-cliff, benchmark, and molecule-type figures."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to virtualfold_pdb_symmetry_census.csv.",
    )
    parser.add_argument(
        "--modern-data",
        type=Path,
        default=None,
        help="Path to virtualfold_pdb_modern_breakdown.csv (defaults to sibling of --data or repo CSV).",
    )
    parser.add_argument(
        "--cliff-data",
        type=Path,
        default=None,
        help="Path to virtualfold_memory_cliff_2k_32k.csv (defaults to sibling of --data or repo CSV).",
    )
    parser.add_argument(
        "--benchmarks-data",
        type=Path,
        default=None,
        help="Path to virtualfold_public_benchmarks.csv (defaults to sibling of --data or repo CSV).",
    )
    parser.add_argument(
        "--repeat-source-data",
        type=Path,
        default=None,
        help="Path to virtualfold_repeat_by_source.csv (defaults to sibling of --data or repo CSV).",
    )
    parser.add_argument(
        "--molecule-data",
        type=Path,
        default=None,
        help="Path to virtualfold_molecule_type_breakdown.csv (defaults to sibling of --data or repo CSV).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for PNG and header-free PDF files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plot_all(
        args.data,
        args.out_dir,
        modern_data=args.modern_data,
        cliff_data=args.cliff_data,
        benchmarks_data=args.benchmarks_data,
        repeat_source_data=args.repeat_source_data,
        molecule_data=args.molecule_data,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
