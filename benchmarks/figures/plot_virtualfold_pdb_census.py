"""Plot the simplified VirtualFold RCSB PDB repeated-chain census figure.

Reads ONLY from the committed RCSB PDB census CSV
(default ``benchmarks/result-data/virtualfold_pdb_symmetry_census.csv``; optional sibling
``.json`` metadata is used solely for the ISO date stamp when present) and writes a
two-panel ``figures4papers`` PNG (300 dpi with header and footnote) and header-free PDF pair
(``fig-empirical-virtualfold-pdb-symmetry.{png,pdf}``) into ``--out-dir``:

- Panel (a): Share of protein-only PDB biological assemblies with repeated chains
  (``M >= 2``) vs. all unique chains (``M = 1``) across six assembly-length bins.
- Panel (b): Median copy count (``M``) among repeated-chain assemblies across the same bins.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_symmetry_census.csv"
DEFAULT_OUT_DIR = REPO / "benchmarks" / "figures" / "out"

STEM = "fig-empirical-virtualfold-pdb-symmetry"
TITLE = "Large protein complexes mostly contain repeated chains"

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


def _read_date_stamp(csv_path: Path) -> str | None:
    """Read YYYY-MM-DD from the sibling JSON metadata when available."""
    meta_path = Path(csv_path).with_suffix(".json")
    if not meta_path.is_file():
        return None
    try:
        doc = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    utc = str(doc.get("generated_utc", "")).strip()
    return utc[:10] if len(utc) >= 10 else None


def _fmt_m(val: float) -> str:
    return f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"


def _format_bin_label(raw: str) -> str:
    return raw.replace(">=", "≥")


def _build_subtitle(prot_rows: list[dict[str, Any]]) -> str:
    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    exh_mins = [r["min_tokens"] for r in prot_rows if r["sampling_mode"] == "exhaustive"]
    exh_tag = f"100% exhaustive >={min(exh_mins) // 1000}k" if exh_mins else "sampled census"
    return f"RCSB PDB protein assemblies (N = {n_prot:,}; {exh_tag})."


def _build_footnote(prot_rows: list[dict[str, Any]], date_stamp: str | None) -> str:
    exh_rows = [r for r in prot_rows if r["sampling_mode"] == "exhaustive"]
    samp_rows = [r for r in prot_rows if r["sampling_mode"] != "exhaustive"]
    exh_count = sum(r["inspected_assemblies"] for r in exh_rows)
    exh_min_k = (min(r["min_tokens"] for r in exh_rows) // 1000) if exh_rows else 4
    sample_sizes = sorted({r["inspected_assemblies"] for r in samp_rows})
    sample_str = "/".join(f"{n:,}" for n in sample_sizes) if sample_sizes else "0"
    date_part = f" ({date_stamp})" if date_stamp else ""
    return (
        f"RCSB PDB live API{date_part}: 100% exhaustive >={exh_min_k}k "
        f"({exh_count:,} protein assemblies), {sample_str} strided sample <{exh_min_k}k."
    )


def plot_pdb_census(data_path: Path, out_dir: Path) -> list[Path]:
    """Render the simplified two-panel RCSB PDB repeated-chain empirical figure."""
    grouped = load_census_csv(data_path)
    prot_rows = grouped["protein_only"]
    date_stamp = _read_date_stamp(data_path)

    bins = [r["length_bin"] for r in prot_rows]
    bin_labels = [_format_bin_label(b) for b in bins]
    xs = list(range(len(bins)))

    repeated_pct = [r["pct_dedup_total"] for r in prot_rows]
    unique_pct = [r["pct_unique_m1"] for r in prot_rows]
    median_m = [r["median_m_given_ge2"] for r in prot_rows]

    n_prot = sum(r["total_assemblies"] for r in prot_rows)
    n_exh_prot = sum(r["inspected_assemblies"] for r in prot_rows if r["sampling_mode"] == "exhaustive")

    # Print every plotted value for verification.
    print(f"[{STEM}] protein_only N={n_prot:,}, exhaustive_ge4k={n_exh_prot:,}")
    for i, b in enumerate(bins):
        print(
            f"  {b:7s} | repeated={repeated_pct[i]:5.2f}% unique={unique_pct[i]:5.2f}% "
            f"median_M={median_m[i]:4.1f}x"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.8))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.755, bottom=0.175, wspace=0.22)

    col_blue = fs.PALETTE["blue_main"]
    col_light_gray = fs.tint(fs.PALETTE["neutral"], 0.58)
    col_green = fs.PALETTE["green_4"]

    # ------------------------------------------------------------------
    # Panel A: Simple 2-color stacked bars (Repeated vs. All unique)
    # ------------------------------------------------------------------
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
    ax0.set_xlabel("Assembly length (tokens)", fontsize=14.0, labelpad=8)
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

    # ------------------------------------------------------------------
    # Panel B: Clean single-color bar chart for Median copy count (M)
    # ------------------------------------------------------------------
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
    ax1.set_xlabel("Assembly length (tokens)", fontsize=14.0, labelpad=8)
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
    fs.footnote(fig, _build_footnote(prot_rows, date_stamp))
    return fs.save(fig, out_dir, STEM)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render VirtualFold RCSB PDB repeated-chain census figure.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to virtualfold_pdb_symmetry_census.csv.",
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
    plot_pdb_census(args.data, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
