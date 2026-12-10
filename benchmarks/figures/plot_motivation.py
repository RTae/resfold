"""Plot 14 standalone ResFold motivation figures for Note 01-motivation.

Reuses the audited extractors from ``plot_pair_zl_outlier``,
``plot_split_mantissa_section12``, and ``plot_gate58_motivation`` to render
14 single-panel ``figures4papers`` PNG (300 dpi with header and footnotes) +
header-free PDF pairs under ``--out-dir`` (default ``autoresearch/figures/``):

Section 1.1 (Why LLM quantization rules fail on AF3):
  1. ``fig-mot-llm-trunk-drift``
  2. ``fig-mot-llm-diff-mse``
Section 1.2 (Cooperative GPU-CPU residual quantization):
  3. ``fig-mot-s12-trunk-accuracy``
  4. ``fig-mot-s12-diff-e2e-bonds``
Finding 1 (Cross-model structural laws):
  5. ``fig-mot-f1-trunk-drift``
  6. ``fig-mot-f1-boltz2-diffusion``
Finding 2 (Static |L| vs 3D geometry & bit Pareto):
  7. ``fig-mot-f2-selectors``
  8. ``fig-mot-f2-pareto``
Finding 3 (O(1/N) active 3D tiles & noise-level sensitivity):
  9. ``fig-mot-f3-contact-scaling``
 10. ``fig-mot-f3-noise-bonds``
 11. ``fig-mot-f3-noise-confidence``
Finding 4 (Granularity skew across heads, blocks, and sublayers):
 12. ``fig-mot-f4-head-lorenz``
 13. ``fig-mot-f4-trunk-blocks``
 14. ``fig-mot-f4-trunk-sublayers``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import plot_gate58_motivation as g58  # noqa: E402
import plot_pair_zl_outlier as pzl  # noqa: E402
import plot_split_mantissa_section12 as s12  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "autoresearch"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "figures"

OUTLIER_REL = Path("gate59-outlier-anatomy/pair_zl_outlier_29249.json")

STEMS: tuple[str, ...] = (
    "fig-mot-llm-trunk-drift",
    "fig-mot-llm-diff-mse",
    "fig-mot-s12-trunk-accuracy",
    "fig-mot-s12-diff-e2e-bonds",
    "fig-mot-f1-trunk-drift",
    "fig-mot-f1-boltz2-diffusion",
    "fig-mot-f2-selectors",
    "fig-mot-f2-pareto",
    "fig-mot-f3-contact-scaling",
    "fig-mot-f3-noise-bonds",
    "fig-mot-f3-noise-confidence",
    "fig-mot-f4-head-lorenz",
    "fig-mot-f4-trunk-blocks",
    "fig-mot-f4-trunk-sublayers",
)

TITLES: dict[str, str] = {
    "fig-mot-llm-trunk-drift": "LLM quantization fails on AF3 trunk Z",
    "fig-mot-llm-diff-mse": "LLM quantization fails on AF3 diffusion L",
    "fig-mot-s12-trunk-accuracy": "Residual quantization restores L1 trunk confidence",
    "fig-mot-s12-diff-e2e-bonds": "Residual quantization heals diffusion and E2E bonds",
    "fig-mot-f1-trunk-drift": "Compounding trunk drift repeats across AF3 and Boltz-2",
    "fig-mot-f1-boltz2-diffusion": "Boltz-2 diffusion repeats static |L| failure",
    "fig-mot-f2-selectors": "Static |L| selection loses to random in diffusion",
    "fig-mot-f2-pareto": "Peak-anchored UINT2 + INT4 leads bit Pareto",
    "fig-mot-f3-contact-scaling": "Active 3D contact tiles shrink as O(1/N)",
    "fig-mot-f3-noise-bonds": "Covalent bond loss isolates to t_hat <= 2 A",
    "fig-mot-f3-noise-confidence": "Ranking confidence drops in the 2 to 8 A window",
    "fig-mot-f4-head-lorenz": "Top 20% of 384 diffusion heads carry 87% of MSE",
    "fig-mot-f4-trunk-blocks": "Trunk pair updates concentrate in final blocks",
    "fig-mot-f4-trunk-sublayers": "Pair transition doubles triangle quantization error",
}

COLOR_PRIMARY = fs.PALETTE["blue_main"]
COLOR_SECONDARY = fs.PALETTE["blue_secondary"]
COLOR_GREEN = fs.PALETTE["green_4"]
COLOR_TEAL = fs.PALETTE["teal"]
COLOR_RED = fs.PALETTE["red_strong"]
COLOR_RED_LIGHT = fs.PALETTE["red_2"]
COLOR_ORANGE = fs.PALETTE["orange"]
COLOR_BROWN = fs.PALETTE["brown"]
COLOR_PURPLE = fs.PALETTE["purple"]
COLOR_GRAY = fs.PALETTE["gray"]
COLOR_DARK = fs.PALETTE["dark"]
COLOR_INK = fs.PALETTE["ink"]
COLOR_RED_TINT = fs.PALETTE["red_1"]

WHITE_PILL = {"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0}


def _short_gpu(raw: str) -> str:
    txt = str(raw).strip()
    if txt.startswith("NVIDIA "):
        txt = txt[len("NVIDIA ") :]
    for suffix in (" Server Edition",):
        if txt.endswith(suffix):
            txt = txt[: -len(suffix)]
    return txt


def _new_canvas(
    figsize: tuple[float, float] = (11.2, 6.7),
    *,
    left: float = 0.095,
    right: float = 0.975,
    top: float = 0.72,
    bottom: float = 0.19,
):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    return fig, ax


def extract_all(data_root: Path) -> dict[str, Any]:
    """Load the audited JSON inputs under ``data_root`` and run all pure extractors."""
    root = Path(data_root)
    outlier_doc = pzl.load_json(root / OUTLIER_REL)
    g57a = pzl.load_json(root / s12.GATE57A_REL)
    g52a = pzl.load_json(root / s12.GATE52A_REL)
    g51 = pzl.load_json(root / s12.GATE51_REL)
    g52b = pzl.load_json(root / s12.GATE52B_REL)
    g56 = pzl.load_json(root / s12.GATE56_REL)
    e2e = pzl.load_json(root / s12.E2E_29333_REL)
    g58a1 = pzl.load_json(root / g58.GATE58A1_REL)
    g58a2 = pzl.load_json(root / g58.GATE58A2B3_REL)
    g58c = pzl.load_json(root / g58.GATE58C_REL)

    return {
        "pzl": pzl.extract_baselines_data(outlier_doc, target="L1"),
        "s12": s12.extract_accuracy_all_modes(g57a, g52a, g51, g52b, g56, e2e),
        "selectors": g58.extract_selectors_pareto(g58a2),
        "scaling_noise": g58.extract_scaling_noise(g58a1, g58a2, g58c),
        "trunk_boltz2": g58.extract_trunk_boltz2(g58a1, g58c),
        "granularity": g58.extract_granularity_skew(g58a1, g58a2, g58c),
    }


def _bar_trunk_color(bar: dict[str, Any]) -> str:
    if bar["family"] == "ours":
        return COLOR_PRIMARY
    if bar["key"] == "mxfp8_sparse_abs_5pct":
        return COLOR_SECONDARY
    if bar["pearson_r"] < 0.50:
        return COLOR_RED
    if bar["family"] == "int4":
        return COLOR_ORANGE
    return COLOR_GRAY


def draw_llm_trunk_drift(pzl_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 1: Why INT4 LLM quantization rules collapse on AF3 trunk Z."""
    stem = "fig-mot-llm-trunk-drift"
    fig, ax = _new_canvas((11.6, 6.7), left=0.085, right=0.98, top=0.72, bottom=0.22)
    subtitle = (
        f"{_short_gpu(pzl_data['gpu_name'])}  |  AF3 L1 (N={pzl_data['n_valid']:,}), "
        f"{pzl_data['passes']} passes ({pzl_data['total_blocks']} blocks)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    bars = pzl_data["trunk"]["bars"]
    xs = np.arange(len(bars), dtype=float)
    vals = [float(b["drift"]) for b in bars]
    colors = [_bar_trunk_color(b) for b in bars]

    ax.bar(xs, vals, width=0.66, color=colors, edgecolor="black", linewidth=0.9, zorder=3)
    for x, b in zip(xs, bars):
        drift = float(b["drift"])
        r = float(b["pearson_r"])
        col = COLOR_RED if r < 0.5 else (COLOR_PRIMARY if b["family"] == "ours" else COLOR_INK)
        if b["family"] == "ours":
            txt = f"{drift:.3f}\n(r={r:.4f})"
        elif r < 0.5:
            txt = f"{drift:.2f}\n(r={r:.2f})"
        else:
            txt = f"{drift:.2f}"
        ax.text(
            x,
            drift + 0.14,
            txt,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold" if b["family"] == "ours" or r < 0.5 else "normal",
            color=col,
            bbox=WHITE_PILL,
            zorder=6,
        )

    ax.axvline(3.5, color=COLOR_GRAY, linestyle=":", linewidth=1.2, zorder=2)
    ax.axvline(8.5, color=COLOR_GRAY, linestyle=":", linewidth=1.2, zorder=2)
    ax.axhline(0.15, color=COLOR_GREEN, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)
    ax.annotate(
        "Low-drift target <= 0.15",
        xy=(6.0, 0.15),
        xytext=(6.0, 1.35),
        fontsize=9.3,
        fontweight="bold",
        color=COLOR_GREEN,
        ha="center",
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_GREEN, "lw": 1.2},
        zorder=6,
    )

    labels = [f"{b['label']}\n({'INT4' if b['family'] == 'int4' else ('MXFP8' if b['family'] == 'mxfp8' else 'ResFold')})" for b in bars]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9.4)
    ax.set_ylim(0.0, 8.2)
    ax.set_ylabel("Final trunk Z relative L2 drift (lower is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_RED, edgecolor="black", label="INT4 without residual (collapsed, r <= 0.14)"),
            Patch(facecolor=COLOR_GRAY, edgecolor="black", label="MXFP8 / INT4+5% |Z| sparse baselines (drift 0.37-0.43)"),
            Patch(facecolor=COLOR_SECONDARY, edgecolor="black", label="MXFP8 + 5% |Z| sparse (0.123, r = 0.9996)"),
            Patch(facecolor=COLOR_PRIMARY, edgecolor="black", label="ResFold: MXFP8 GPU + INT4 CPU EF (0.094, r = 0.9998)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.18),
        ncol=2,
        frameon=False,
        fontsize=9.6,
    )
    fs.footnote(fig, "1x32 per-group quantization on persistent Z. SmoothQuant per-channel and QuaRot Hadamard both fail at INT4.")
    return fs.save(fig, out_dir, stem)


def draw_llm_diff_mse(pzl_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 2: Why LLM quantization and static |L| sparse rules fail on AF3 diffusion L."""
    stem = "fig-mot-llm-diff-mse"
    fig, ax = _new_canvas((11.8, 6.7), left=0.09, right=0.98, top=0.72, bottom=0.22)
    subtitle = (
        f"{_short_gpu(pzl_data['gpu_name'])}  |  AF3 L1 (N={pzl_data['n_valid']:,}), "
        f"step {pzl_data['diff_step']} (t_hat = {pzl_data['diff_t_hat']:.3f} A)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    bars = pzl_data["diffusion"]["bars"]
    xs = np.arange(len(bars), dtype=float)
    vals = [float(b["mse"]) for b in bars]

    def _col(b: dict[str, Any]) -> str:
        if b["family"] == "ours":
            return COLOR_PRIMARY
        if "hadamard" in b["key"] or b["key"] in ("mxfp4_plain", "u2_max_plain"):
            return COLOR_RED
        if b["family"] == "bit2":
            return COLOR_ORANGE
        return COLOR_GRAY

    ax.bar(xs, vals, width=0.66, color=[_col(b) for b in bars], edgecolor="black", linewidth=0.9, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(2.0e-4, 6.8e-2)

    for x, b in zip(xs, bars):
        m = float(b["mse"])
        label = f"{m * 1e3:.2f}" if m < 1.5e-3 else f"{m * 1e3:.1f}"
        ax.text(
            x,
            m * 1.13,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold" if b["family"] == "ours" or "hadamard" in b["key"] else "normal",
            color=COLOR_PRIMARY if b["family"] == "ours" else (COLOR_RED if _col(b) == COLOR_RED else COLOR_INK),
            bbox=WHITE_PILL,
            zorder=6,
        )

    for sep in (1.5, 5.5, 8.5):
        ax.axvline(sep, color=COLOR_GRAY, linestyle=":", linewidth=1.2, zorder=2)

    ax.annotate(
        f"QuaRot Hadamard hurts\n{pzl_data['diffusion']['quarot_vs_int4_x']:.1f}x over plain INT4",
        xy=(1.0, bars[1]["mse"]),
        xytext=(2.3, 3.8e-2),
        fontsize=9.4,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.3},
        zorder=6,
    )
    ax.annotate(
        f"Sparse |L| misses peak\nby {pzl_data['diffusion']['sparse_min_vs_ours25_x']:.1f}x-{pzl_data['diffusion']['sparse_max_vs_ours25_x']:.1f}x",
        xy=(8.0, bars[8]["mse"]),
        xytext=(7.6, 2.7e-2),
        fontsize=9.4,
        fontweight="bold",
        color=COLOR_BROWN,
        ha="center",
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_BROWN, "lw": 1.3},
        zorder=6,
    )

    fam_short = {"int4": "INT4", "mxfp4": "MXFP4", "bit2": "UINT2", "ours": "UINT2+INT4"}
    xlabels = [f"{b['label']}\n({fam_short[b['family']]})" for b in bars]
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=9.1)
    ax.yaxis.set_major_locator(FixedLocator([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10", "20", "50"]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Diffusion L MSE (10^-3, log scale)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_RED, edgecolor="black", label="Failed 4b/UINT2 or Hadamard rotation"),
            Patch(facecolor=COLOR_GRAY, edgecolor="black", label="Plain INT4 / MXFP4 + sparse |L|"),
            Patch(facecolor=COLOR_ORANGE, edgecolor="black", label="UINT2 + static |L|"),
            Patch(facecolor=COLOR_PRIMARY, edgecolor="black", label="ResFold: UINT2 + INT4 3D residual"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.18),
        ncol=2,
        frameon=False,
        fontsize=9.6,
    )
    fs.footnote(fig, "Sparse |L| fails because diffusion noise dominates local L magnitude. UINT2 guarantees 0.000 peak MAE.")
    return fs.save(fig, out_dir, stem)


def draw_s12_trunk_accuracy(s12_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 3: L1 trunk residual quantization validation across 7 arms."""
    stem = "fig-mot-s12-trunk-accuracy"
    fig, ax = _new_canvas((11.4, 6.7), left=0.095, right=0.98, top=0.72, bottom=0.22)
    subtitle = (
        f"{_short_gpu(s12_data['gpu_name'])}  |  AF3 L1 (N={s12_data['n_valid']:,}), "
        f"{s12_data['passes']} passes, {s12_data['samples']} samples, {s12_data['steps']} steps"
    )
    fs.header(fig, TITLES[stem], subtitle)

    rows = s12_data["trunk_rows"]
    ctrl = next(r for r in rows if r["role"] == "control")
    xs = np.arange(len(rows), dtype=float)
    role_color = {
        "collapse": COLOR_RED,
        "fail": COLOR_RED_LIGHT,
        "pass": COLOR_PRIMARY,
        "control": COLOR_GRAY,
    }
    ax.axhline(ctrl["rank_conf"], color=COLOR_DARK, linestyle="--", linewidth=1.3, zorder=2)

    floor_y = 0.56
    for x, r in zip(xs, rows):
        rc = float(r["rank_conf"])
        col = role_color[r["role"]]
        if r["role"] == "collapse":
            ax.bar(x, 0.59 - floor_y, bottom=floor_y, width=0.62, color=col, edgecolor="black", linewidth=0.9, hatch="//", zorder=3)
            ax.text(
                x,
                0.596,
                f"Collapse\nrc={rc:.1f}\nTM={r['mean_tm']:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color=COLOR_RED,
                bbox=WHITE_PILL,
                zorder=6,
            )
        else:
            ax.bar(x, rc - floor_y, bottom=floor_y, width=0.62, color=col, edgecolor="black", linewidth=0.9, zorder=3)
            ax.text(
                x,
                rc + 0.004,
                f"{rc:.4f}\nTM {r['mean_tm']:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold" if r["role"] in ("pass", "control") else "normal",
                color=COLOR_PRIMARY if r["role"] == "pass" else (COLOR_RED if r["role"] == "fail" else COLOR_INK),
                bbox=WHITE_PILL,
                zorder=6,
            )

    short_labels = [
        "INT4\nGPU only",
        "MXFP8\nGPU only",
        "INT4 +\nINT4 CPU",
        "INT4 +\nINT8 CPU",
        "MXFP8 +\nINT4 (rest.)",
        "MXFP8 +\nINT4 (EF)",
        "BF16\n(GPU)",
    ]
    ax.set_xticks(xs)
    ax.set_xticklabels(short_labels, fontsize=9.8)
    ax.set_ylim(floor_y, 0.778)
    ax.set_yticks([0.56, 0.60, 0.64, 0.68, 0.72, 0.76])
    ax.set_ylabel("L1 top ranking confidence (higher is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_RED, edgecolor="black", hatch="//", label="Collapsed without host residual (-99.5)"),
            Patch(facecolor=COLOR_RED_LIGHT, edgecolor="black", label="No-EF / 4-bit CPU residual loses ranking (-0.06 to -0.10)"),
            Patch(facecolor=COLOR_PRIMARY, edgecolor="black", label="ResFold host residual matches or beats BF16 (0.7302-0.7363)"),
            Patch(facecolor=COLOR_GRAY, edgecolor="black", label=f"BF16 GPU control ({ctrl['rank_conf']:.4f}, TM {ctrl['mean_tm']:.4f})"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.18),
        ncol=2,
        frameon=False,
        fontsize=9.4,
    )
    fs.footnote(fig, "All passing ResFold trunk arms have 0 bond and 0 angle outliers across all 5 L1 diffusion samples.")
    return fs.save(fig, out_dir, stem)


def draw_s12_diff_e2e_bonds(s12_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 4: Diffusion-only failure vs residual-healed diffusion and E2E geometry."""
    stem = "fig-mot-s12-diff-e2e-bonds"
    fig, ax = _new_canvas((11.6, 7.0), left=0.31, right=0.96, top=0.72, bottom=0.18)
    subtitle = (
        f"{_short_gpu(s12_data['gpu_name'])}  |  AF3 L1 (N={s12_data['n_valid']:,}), "
        f"{s12_data['samples']} samples, {s12_data['steps']} steps"
    )
    fs.header(fig, TITLES[stem], subtitle)

    rows = list(reversed(s12_data["diff_rows"]))
    ys = np.arange(len(rows), dtype=float)
    role_color = {"fail": COLOR_RED, "diff_pass": COLOR_SECONDARY, "e2e_pass": COLOR_PRIMARY, "control": COLOR_GRAY}

    ax.set_xscale("symlog", linthresh=1.0, linscale=0.65)
    ax.set_xlim(-0.35, 650000.0)
    ax.axvline(0.0, color=COLOR_GREEN, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)

    for y, r in zip(ys, rows):
        col = role_color[r["role"]]
        tb = int(r["total_bond"])
        if tb > 0:
            ax.barh(y, tb, height=0.62, color=col, edgecolor="black", linewidth=0.9, zorder=3)
            txt = f"{tb:,} bonds ({int(r['max_angle'])} angles), TM {r['mean_tm']:.3f}"
            ax.text(max(tb * 1.25, 4.5), y, txt, va="center", ha="left", fontsize=9.3, color=COLOR_RED, fontweight="bold", bbox=WHITE_PILL, zorder=6)
        else:
            marker = "s" if r["role"] == "control" else ("o" if r["role"] == "e2e_pass" else "^")
            ax.scatter([0.0], [y], color=col, marker=marker, s=110, edgecolors="black", linewidths=1.0, zorder=4)
            txt = f"0 bonds, 0 angles  |  TM {r['mean_tm']:.4f}, rc {r['rank_conf']:.4f}"
            ax.text(1.4, y, txt, va="center", ha="left", fontsize=9.6, fontweight="bold" if r["role"] != "diff_pass" else "normal", color=COLOR_INK, bbox=WHITE_PILL, zorder=6)

    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"].replace("2-bit", "UINT2").replace("2b+INT4", "UINT2+INT4") for r in rows], fontsize=9.8)
    ax.set_xticks([0, 3, 10, 100, 1000, 10000])
    ax.xaxis.set_major_formatter(FixedFormatter(["0", "3", "10", "100", "1,000", "10,000"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Total covalent bond outliers across 5 samples (symlog scale, 0 required)")
    fs.light_grid(ax, axis="x")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_RED, edgecolor="black", label="Quantized GPU-only failure (>0 covalent bond outliers)"),
            Line2D([0], [0], color="none", marker="^", ms=9, mfc=COLOR_SECONDARY, mec="black", label="Diffusion pass (BF16 trunk)"),
            Line2D([0], [0], color="none", marker="o", ms=9, mfc=COLOR_PRIMARY, mec="black", label="Whole-model E2E pass (Z+L quantized)"),
            Line2D([0], [0], color="none", marker="s", ms=9, mfc=COLOR_GRAY, mec="black", label="BF16 GPU control"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.34, 1.18),
        ncol=2,
        frameon=False,
        fontsize=9.4,
    )
    fs.footnote(fig, "Only INT4 and UINT2 + 3D INT4 residual achieve zero bond and angle outliers while matching BF16 TM-score.")
    return fs.save(fig, out_dir, stem)


def draw_f1_trunk_drift(tb_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 5: Compounding trunk Z drift across AF3 (528 blocks) and Boltz-2 (256 blocks)."""
    stem = "fig-mot-f1-trunk-drift"
    fig, ax = _new_canvas((11.6, 6.7), left=0.09, right=0.78, top=0.73, bottom=0.18)
    subtitle = (
        f"{_short_gpu(tb_data['gpu_name'])}  |  AF3 L1 ({tb_data['af3_passes']}p/{tb_data['af3_blocks']}b) "
        f"& Boltz-2 n1024 ({tb_data['b2_passes']}p/{tb_data['b2_blocks']}b)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    styles = {
        "int4_sub_no_ef": ("INT4 (no EF)", COLOR_RED),
        "mxfp8_sub_no_ef": ("MXFP8 (no EF)", COLOR_ORANGE),
        "mxfp8_i4lo_sub_ef": ("MXFP8+INT4 (EF)", COLOR_PRIMARY),
    }
    label_y = {
        ("b2", "int4_sub_no_ef"): 1.64,
        ("af3", "int4_sub_no_ef"): 1.47,
        ("b2", "mxfp8_sub_no_ef"): 0.61,
        ("af3", "mxfp8_sub_no_ef"): 0.41,
        ("af3", "mxfp8_i4lo_sub_ef"): 0.16,
        ("b2", "mxfp8_i4lo_sub_ef"): 0.04,
    }
    for arm in g58.DRIFT_ARM_ORDER:
        lbl, col = styles[arm]
        a3 = tb_data["af3_drift"][arm]
        b2 = tb_data["b2_drift"][arm]
        ax.plot(a3["pass_x"], a3["pass_y"], color=col, linestyle="-", marker="o", ms=5.5, lw=2.3, zorder=4)
        ax.plot(b2["pass_x"], b2["pass_y"], color=col, linestyle="--", marker="s", mfc="white", ms=6.2, lw=2.1, zorder=4)

        ax.annotate(
            f"AF3 {lbl}: {a3['final_exact_drift']:.3f} (r={a3['final_pearson_r']:.3f})",
            xy=(100.0, a3["final_exact_drift"]),
            xytext=(103.5, label_y[("af3", arm)]),
            fontsize=9.2,
            fontweight="bold" if arm == "mxfp8_i4lo_sub_ef" else "normal",
            color=col,
            va="center",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.7},
        )
        ax.annotate(
            f"B2 {lbl}: {b2['final_exact_drift']:.3f} (r={b2['final_pearson_r']:.3f})",
            xy=(100.0, b2["final_exact_drift"]),
            xytext=(103.5, label_y[("b2", arm)]),
            fontsize=9.2,
            fontweight="bold" if arm == "mxfp8_i4lo_sub_ef" else "normal",
            color=col,
            va="center",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.7},
        )

    ax.set_xlim(0.0, 102.0)
    ax.set_ylim(-0.04, 1.80)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Normalized trunk recycle depth (%)")
    ax.set_ylabel("Exact trunk Z relative L2 drift (lower is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Line2D([0], [0], color=COLOR_DARK, ls="-", marker="o", ms=6, lw=2.2, label="AF3 L1 (solid, 528 blocks)"),
            Line2D([0], [0], color=COLOR_DARK, ls="--", marker="s", mfc="white", ms=6, lw=2.1, label="Boltz-2 n1024 (dashed, 256 blocks)"),
            Line2D([0], [0], color=COLOR_RED, lw=2.4, label="INT4 without EF"),
            Line2D([0], [0], color=COLOR_ORANGE, lw=2.4, label="MXFP8 without EF"),
            Line2D([0], [0], color=COLOR_PRIMARY, lw=2.6, label="ResFold MXFP8 + INT4 EF"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.18),
        ncol=3,
        frameon=False,
        fontsize=9.4,
    )
    fs.footnote(fig, "Both AF3 and Boltz-2 exhibit the same compounding drift slope without EF and stay below 0.095 with EF.")
    return fs.save(fig, out_dir, stem)


def draw_f1_boltz2_diffusion(tb_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 6: Boltz-2 diffusion validates the same |L| failure and 3D rescue law."""
    stem = "fig-mot-f1-boltz2-diffusion"
    fig, ax = _new_canvas((11.4, 6.7), left=0.095, right=0.98, top=0.72, bottom=0.22)
    b2c = tb_data["boltz2_diff"]["complex"]
    b2s = tb_data["boltz2_diff"]["smoke_n1024"]
    subtitle = (
        f"{_short_gpu(tb_data['gpu_name'])}  |  Boltz-2 step {tb_data['b2_capture_step']} "
        f"(t_hat = {tb_data['b2_capture_t_hat']:.4f} A)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    bars_c = b2c["bars"]
    bars_s = b2s["bars"]
    xs = np.arange(len(bars_c), dtype=float)
    w = 0.36

    col_c = [COLOR_PRIMARY if b["key"].endswith("3d_r12") else (COLOR_RED if "mag" in b["key"] else COLOR_DARK) for b in bars_c]
    col_s = [COLOR_SECONDARY if b["key"].endswith("3d_r12") else (COLOR_RED_LIGHT if "mag" in b["key"] else COLOR_GRAY) for b in bars_s]

    ax.bar(xs - w / 2, [b["mse"] for b in bars_c], width=w, color=col_c, edgecolor="black", linewidth=0.9, zorder=3)
    ax.bar(xs + w / 2, [b["mse"] for b in bars_s], width=w, color=col_s, edgecolor="black", linewidth=0.9, hatch="///", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(3.0e-5, 5.5e-2)

    for x, bc, bs in zip(xs, bars_c, bars_s):
        ax.text(x - w / 2, bc["mse"] * 1.15, f"{bc['mse'] * 1e3:.2f}" if bc["mse"] < 1e-3 else f"{bc['mse'] * 1e3:.1f}", ha="center", va="bottom", fontsize=8.4, color=COLOR_INK, bbox=WHITE_PILL, zorder=6)
        ax.text(x + w / 2, bs["mse"] * 1.15, f"{bs['mse'] * 1e3:.2f}" if bs["mse"] < 1e-3 else f"{bs['mse'] * 1e3:.1f}", ha="center", va="bottom", fontsize=8.4, color=COLOR_INK, bbox=WHITE_PILL, zorder=6)

    ax.annotate(
        f"Static |L| hurts by\n{b2c['mag_over_3d_x']:.1f}x / {b2s['mag_over_3d_x']:.1f}x",
        xy=(3.0, bars_s[3]["mse"]),
        xytext=(3.2, 2.2e-2),
        fontsize=9.4,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.3},
        zorder=6,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([b["label"].replace("u2_max", "UINT2") for b in bars_c], fontsize=9.4)
    ax.set_ylabel("Diffusion L MSE (10^-3 labeled above bars, log scale)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_DARK, edgecolor="black", label=f"Boltz-2 complex (N={b2c['n_valid']}, 62.5% r<=12 A tiles)"),
            Patch(facecolor=COLOR_GRAY, edgecolor="black", hatch="///", label=f"Boltz-2 n1024 (N={b2s['n_valid']:,}, 10.9% r<=12 A tiles)"),
            Patch(facecolor=COLOR_RED, edgecolor="black", label="LLM |L| matched selector"),
            Patch(facecolor=COLOR_PRIMARY, edgecolor="black", label="ResFold 3D geometry selector"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.18),
        ncol=2,
        frameon=False,
        fontsize=9.4,
    )
    fs.footnote(fig, "Boltz-2 confirms Finding 2 independently of AF3: 1D sequence diagonal alone tracks 3D within 10% at N<=1024.")
    return fs.save(fig, out_dir, stem)


def draw_f2_selectors(sel_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 7: Diffusion L MSE curve across 0-50% high-precision tile budget."""
    stem = "fig-mot-f2-selectors"
    fig, ax = _new_canvas((11.2, 6.7), left=0.095, right=0.80, top=0.72, bottom=0.18)
    subtitle = (
        f"{_short_gpu(sel_data['gpu_name'])}  |  AF3 L1 (N={sel_data['n_valid']:,}), "
        f"step {sel_data['step']} (t_hat = {sel_data['t_hat']:.4f} A)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    sel_styles = {
        "mag_abs_L": ("LLM |L| magnitude", COLOR_RED, "-", "s", 2.6),
        "random": ("Random tiles", COLOR_GRAY, "--", "D", 2.2),
        "seq_diag": ("1D sequence diagonal", COLOR_TEAL, "-.", "^", 2.3),
        "geom_3d": ("3D distance", COLOR_SECONDARY, "--", "v", 2.3),
        "geom_3d_x_res": ("3D + residual energy", COLOR_PRIMARY, "-", "o", 2.8),
    }
    end_y = {
        "mag_abs_L": 0.0175,
        "random": 0.0092,
        "seq_diag": 0.00084,
        "geom_3d": 0.00021,
        "geom_3d_x_res": 0.00011,
    }
    for key in g58.SELECTOR_ORDER:
        lbl, col, ls, mk, lw = sel_styles[key]
        pts = sel_data["selectors"][key]
        xs = [p["tile_pct"] for p in pts]
        ys = [p["mse"] for p in pts]
        ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, ms=7.0, linewidth=lw, label=lbl, zorder=4)
        ax.annotate(
            f"{lbl}\n@25%: {sel_data['mse_at_25'][key] * 1e3:.2f}e-3",
            xy=(xs[-1], ys[-1]),
            xytext=(52.0, end_y[key]),
            fontsize=8.9,
            fontweight="bold" if key in ("mag_abs_L", "geom_3d_x_res") else "normal",
            color=col,
            va="center",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.7},
        )

    ax.axvline(25.0, color=COLOR_DARK, linestyle=":", linewidth=1.2, alpha=0.8, zorder=2)
    r25 = sel_data["ratios_25"]
    ax.annotate(
        f"At 25% INT4 tiles:\nLLM |L| is {r25['mag_vs_random']:.2f}x worse than Random\nand {r25['mag_vs_3dres']:.1f}x worse than 3D + res",
        xy=(25.0, sel_data["mse_at_25"]["mag_abs_L"]),
        xytext=(15.0, 0.0046),
        fontsize=9.4,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.3},
        zorder=6,
    )

    ax.set_yscale("log")
    ax.set_xlim(-1.5, 51.5)
    ax.set_ylim(8.0e-5, 2.8e-2)
    ax.set_xlabel("High-precision INT4 tile budget (% of N x N L pairs)")
    ax.set_ylabel("Diffusion L MSE vs BF16 (log scale, lower is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=3, frameon=False, fontsize=9.4)
    fs.footnote(fig, "Noise-dominated |L| behaves worse than random sampling; 3D + residual cuts MSE by 53.3x at 25% tiles.")
    return fs.save(fig, out_dir, stem)


def draw_f2_pareto(sel_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 8: Mean bits per element vs diffusion L MSE Pareto frontier."""
    stem = "fig-mot-f2-pareto"
    fig, ax = _new_canvas((11.2, 6.7), left=0.10, right=0.975, top=0.72, bottom=0.18)
    subtitle = (
        f"{_short_gpu(sel_data['gpu_name'])}  |  AF3 L1 (N={sel_data['n_valid']:,}), "
        f"step {sel_data['step']} (t_hat = {sel_data['t_hat']:.4f} A)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    curves = sel_data["pareto_curves"]
    c1 = curves["u2_max_plus_int4"]
    c2 = curves["u2_max_plus_bf16"]
    c3 = curves["mxfp4_plus_int4"]
    ax.plot([p["bits"] for p in c1], [p["mse"] for p in c1], color=COLOR_PRIMARY, ls="-", marker="o", ms=7.8, lw=2.8, label="UINT2 GPU + INT4 3D CPU (0.000 peak MAE)", zorder=5)
    ax.plot([p["bits"] for p in c2], [p["mse"] for p in c2], color=COLOR_TEAL, ls="--", marker="^", ms=7.2, lw=2.2, label="UINT2 GPU + BF16 3D CPU (4x PCIe)", zorder=4)
    ax.plot([p["bits"] for p in c3], [p["mse"] for p in c3], color=COLOR_ORANGE, ls="-.", marker="s", ms=6.8, lw=2.2, label="MXFP4 GPU + INT4 3D CPU (0.06-0.42 peak MAE)", zorder=4)

    st = sel_data["standalone"]
    ax.scatter([st["int2"]["bits"]], [st["int2"]["mse"]], color=COLOR_RED, marker="X", s=115, edgecolors="black", zorder=6)
    ax.scatter([st["mxfp4"]["bits"]], [st["mxfp4"]["mse"]], color=COLOR_RED, marker="D", s=95, edgecolors="black", zorder=6)
    ax.scatter([st["int4"]["bits"]], [st["int4"]["mse"]], color=COLOR_GRAY, marker="P", s=120, edgecolors="black", zorder=6)

    ax.annotate("INT2 (2.5b)", xy=(st["int2"]["bits"], st["int2"]["mse"]), xytext=(2.45, 0.064), fontsize=9.2, color=COLOR_RED, fontweight="bold", bbox=WHITE_PILL)
    ax.annotate("MXFP4 (4.25b)", xy=(st["mxfp4"]["bits"], st["mxfp4"]["mse"]), xytext=(4.42, 0.025), fontsize=9.2, color=COLOR_RED, fontweight="bold", bbox=WHITE_PILL, arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.1})
    ax.annotate("Standalone INT4\n(4.50b, MSE 2.29e-3)", xy=(st["int4"]["bits"], st["int4"]["mse"]), xytext=(5.15, 0.0052), fontsize=9.2, color=COLOR_INK, bbox=WHITE_PILL, arrowprops={"arrowstyle": "->", "color": COLOR_GRAY, "lw": 1.2})

    u25 = sel_data["u2_25"]
    ax.annotate(
        f"25% 3D point ({u25['bits']:.3f} b)\n{sel_data['int4_vs_u2_25_x']:.2f}x lower MSE than 4.5b INT4",
        xy=(u25["bits"], u25["mse"]),
        xytext=(2.65, 0.00018),
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_PRIMARY,
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.5},
        zorder=6,
    )

    ax.set_yscale("log")
    ax.set_xlim(2.2, 7.8)
    ax.set_ylim(6.0e-5, 1.0e-1)
    ax.set_xlabel("Effective storage precision (bits per L element, including 1x32 scales)")
    ax.set_ylabel("Diffusion L MSE vs BF16 (log scale, lower is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=2, frameon=False, fontsize=9.4)
    fs.footnote(fig, "UINT2 + INT4 dominates both UINT2 + BF16 and MXFP4 + INT4 because 3.00 b GPU + 0.45-1.12 b CPU yields strictly lower MSE.")
    return fs.save(fig, out_dir, stem)


def draw_f3_contact_scaling(sn_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 9: Active 3D contact-tile fraction scales as O(1/N) across sequence length."""
    stem = "fig-mot-f3-contact-scaling"
    fig, ax = _new_canvas((11.2, 6.7), left=0.095, right=0.975, top=0.72, bottom=0.18)
    subtitle = (
        f"{_short_gpu(sn_data['gpu_name'])}  |  5 AF3 complexes ({sn_data['passes']}p) "
        f"& 2 Boltz-2 complexes ({sn_data['b2_passes']}p)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    af3_pts = sn_data["af3_points"]
    b2_pts = sn_data["boltz2_points"]
    fit12 = sn_data["fit_r12"]
    fit16 = sn_data["fit_r16"]
    xs_fit = np.geomspace(220.0, 4200.0, 80)

    ax.plot(xs_fit, fit12["coeff"] * 100.0 * xs_fit ** (-fit12["alpha"]), color=COLOR_PRIMARY, ls="-", lw=2.3, label=f"AF3 r=12 A fit (~ N^-{fit12['alpha']:.3f}, R2={fit12['r2']:.2f})", zorder=2)
    ax.plot(xs_fit, fit16["coeff"] * 100.0 * xs_fit ** (-fit16["alpha"]), color=COLOR_SECONDARY, ls="--", lw=2.1, label=f"AF3 r=16 A fit (~ N^-{fit16['alpha']:.3f}, R2={fit16['r2']:.2f})", zorder=2)

    ax.scatter([p["n"] for p in af3_pts], [p["r12_pct"] for p in af3_pts], color=COLOR_PRIMARY, marker="o", s=85, edgecolors="black", label="AF3 complexes (r=12 A)", zorder=4)
    ax.scatter([p["n"] for p in af3_pts], [p["r16_pct"] for p in af3_pts], color=COLOR_SECONDARY, marker="^", s=80, edgecolors="black", label="AF3 complexes (r=16 A)", zorder=4)
    ax.scatter([p["n"] for p in b2_pts], [p["r12_pct"] for p in b2_pts], color=COLOR_ORANGE, marker="s", s=85, edgecolors="black", label="Boltz-2 (r=12 A)", zorder=5)
    ax.scatter([p["n"] for p in b2_pts], [p["r16_pct"] for p in b2_pts], color="white", edgecolors=COLOR_ORANGE, marker="^", s=78, linewidths=2.0, label="Boltz-2 (r=16 A)", zorder=5)

    af3_offsets = {"7NU0": (-10, -2, "right"), "R2": (-10, -14, "right"), "L1": (-10, -14, "right"), "7suc": (10, -2, "left"), "9rvy": (-10, -12, "right")}
    for p in af3_pts:
        dx, dy, ha = af3_offsets[p["target"]]
        ax.annotate(f"{p['target']} ({p['n']:,}): {p['r12_pct']:.1f}%", xy=(p["n"], p["r12_pct"]), xytext=(dx, dy), textcoords="offset points", fontsize=9.1, fontweight="bold", color=COLOR_PRIMARY, ha=ha, va="center", bbox=WHITE_PILL, zorder=6)

    b2_labels = {"complex": (10, -4, "left", "Boltz-2 (253): 61.9%"), "smoke_n1024": (-10, -14, "right", "Boltz-2 (1,024): 10.9%")}
    for p in b2_pts:
        dx, dy, ha, txt = b2_labels[p["target"]]
        ax.annotate(txt, xy=(p["n"], p["r12_pct"]), xytext=(dx, dy), textcoords="offset points", fontsize=9.1, fontweight="bold", color=COLOR_BROWN, ha=ha, va="center", bbox=WHITE_PILL, zorder=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(200, 4800)
    ax.set_ylim(3.0, 105.0)
    ax.xaxis.set_major_locator(FixedLocator([250, 500, 1000, 2000, 4000]))
    ax.xaxis.set_major_formatter(FixedFormatter(["250", "500", "1,000", "2,000", "4,000"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 40, 80]))
    ax.yaxis.set_major_formatter(FixedFormatter(["5%", "10%", "20%", "40%", "80%"]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Valid polymer tokens N (log scale)")
    ax.set_ylabel("3D contact tiles active (% of N x N grid, log scale)")
    fs.light_grid(ax, axis="both")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=3, frameon=False, fontsize=9.2)
    fs.footnote(fig, "Constant protein coordination caps active neighbor tiles per residue at O(1), driving tile fraction from 25% at 918 tokens to 4.5% at 3,708.")
    return fs.save(fig, out_dir, stem)


def draw_f3_noise_bonds(sn_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 10: Covalent bond outliers localize strictly to low noise (t_hat <= 2 A)."""
    stem = "fig-mot-f3-noise-bonds"
    fig, ax = _new_canvas((11.2, 6.7), left=0.095, right=0.975, top=0.72, bottom=0.19)
    subtitle = (
        f"{_short_gpu(sn_data['gpu_name'])}  |  AF3 L1 (N={sn_data['l1_n_valid']:,}), "
        f"{sn_data['samples']} samples, {sn_data['steps']} steps (UINT2 window probe)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    rows = [*sn_data["window_rows"], sn_data["all200_row"]]
    xs = np.arange(len(rows), dtype=float)
    vals = [int(r["bond_outliers"]) for r in rows]
    cols = [COLOR_PRIMARY if v == 0 else COLOR_RED for v in vals]
    ax.bar(xs, vals, width=0.58, color=cols, edgecolor="black", linewidth=0.9, zorder=3)
    zero_xs = [x for x, v in zip(xs, vals) if v == 0]
    if zero_xs:
        ax.scatter(zero_xs, [0.0] * len(zero_xs), color=COLOR_PRIMARY, marker="o", s=90, edgecolors="black", linewidths=1.0, clip_on=False, zorder=5)

    for x, r in zip(xs, rows):
        bo = int(r["bond_outliers"])
        ao = int(r["angle_outliers"])
        hits = r.get("window_hits")
        hits_txt = f"{hits} hits" if hits is not None else "200 steps"
        if bo > 0:
            txt = f"{bo} bonds\n{ao} angles\n({hits_txt})"
        elif ao > 0:
            txt = f"0 bonds\n{ao} angle\n({hits_txt})"
        else:
            txt = f"0 bonds\n({hits_txt})"
        ax.text(
            x,
            bo + 8.0,
            txt,
            ha="center",
            va="bottom",
            fontsize=9.4,
            fontweight="bold" if bo > 0 or r["label"] == "2-8" else "normal",
            color=COLOR_RED if bo > 0 else COLOR_GREEN,
            bbox=WHITE_PILL,
            zorder=6,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['label']} A" if r["label"] != "All 200" else "All 200\n(no residual)" for r in rows], fontsize=9.8)
    ax.set_ylim(0, 225)
    ax.set_xlabel("UINT2 perturbation window t_hat (all other steps run in BF16)")
    ax.set_ylabel("Max covalent bond outliers per sample (0 required)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Line2D([0], [0], color="none", marker="o", ms=9, mfc=COLOR_PRIMARY, mec="black", label="Zero bond outliers at t_hat > 2 A (all 4 upper windows)"),
            Patch(facecolor=COLOR_RED, edgecolor="black", label="Low-noise bond/angle failure strictly inside t_hat <= 2 A"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.16),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fs.footnote(fig, "Over 80% of denoising steps (t_hat > 2 A) never distort covalent bonds under UINT2 without residual.")
    return fs.save(fig, out_dir, stem)


def draw_f3_noise_confidence(sn_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 11: Ranking confidence is uniquely sensitive to the 2 to 8 A folding window."""
    stem = "fig-mot-f3-noise-confidence"
    fig, ax = _new_canvas((11.2, 6.7), left=0.10, right=0.975, top=0.72, bottom=0.19)
    subtitle = (
        f"{_short_gpu(sn_data['gpu_name'])}  |  AF3 L1 (N={sn_data['l1_n_valid']:,}), "
        f"{sn_data['samples']} samples, {sn_data['steps']} steps (UINT2 window probe)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    rows = [*sn_data["window_rows"], sn_data["all200_row"]]
    ctrl = float(sn_data["ctrl_rank_conf"])
    xs = np.arange(len(rows), dtype=float)
    floor_y = 0.675

    ax.axhline(ctrl, color=COLOR_DARK, linestyle="--", linewidth=1.3, zorder=2)
    ax.text(5.38, ctrl + 0.0020, f"BF16 control: {ctrl:.4f}", ha="right", va="bottom", fontsize=9.4, color=COLOR_DARK, fontweight="bold", bbox=WHITE_PILL, zorder=6)

    for x, r in zip(xs, rows):
        rc = float(r["rank_conf"])
        is_drop = r["key"] in ("win_2_8_u2max", "l_u2max_all200_nores")
        col = COLOR_ORANGE if r["key"] == "win_2_8_u2max" else (COLOR_RED if r["key"] == "l_u2max_all200_nores" else (COLOR_SECONDARY if r["key"] == "win_le2_u2max" else COLOR_GREEN))
        ax.bar(x, rc - floor_y, bottom=floor_y, width=0.58, color=col, edgecolor="black", linewidth=0.9, zorder=3)
        delta = rc - ctrl
        ax.text(
            x,
            rc + 0.0018,
            f"{rc:.4f}\n({delta:+.4f})",
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold" if is_drop else "normal",
            color=COLOR_BROWN if r["key"] == "win_2_8_u2max" else (COLOR_RED if r["key"] == "l_u2max_all200_nores" else COLOR_INK),
            bbox=WHITE_PILL,
            zorder=6,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['label']} A" if r["label"] != "All 200" else "All 200\n(no residual)" for r in rows], fontsize=9.8)
    ax.set_ylim(floor_y, 0.742)
    ax.set_ylabel("L1 top ranking confidence (higher is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_GREEN, edgecolor="black", label="High noise (>= 8 A): matches BF16 confidence"),
            Patch(facecolor=COLOR_ORANGE, edgecolor="black", label="2-8 A window: sharpest confidence drop (-0.0155) despite 0 bond errors"),
            Patch(facecolor=COLOR_SECONDARY, edgecolor="black", label="<= 2 A window: loses bonds, keeps 0.7218 confidence"),
            Patch(facecolor=COLOR_RED, edgecolor="black", label="All 200 steps without residual: 0.6905 (-0.0375)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.18),
        ncol=2,
        frameon=False,
        fontsize=9.2,
    )
    fs.footnote(fig, "Different metrics fail in disjoint noise windows: topology/confidence in 2-8 A, covalent geometry in <= 2 A.")
    return fs.save(fig, out_dir, stem)


def draw_f4_head_lorenz(gs_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 12: Lorenz skew of 384 diffusion attention heads vs 48 trunk blocks."""
    stem = "fig-mot-f4-head-lorenz"
    fig, ax = _new_canvas((11.0, 6.7), left=0.095, right=0.975, top=0.72, bottom=0.18)
    subtitle = (
        f"{_short_gpu(gs_data['gpu_name'])}  |  AF3 7NU0, R2, L1 "
        f"(384 diffusion heads vs 48 trunk blocks, {gs_data['samples']} samples)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    ax.plot([0, 100], [0, 100], color=COLOR_GRAY, linestyle=":", linewidth=1.3, label="Uniform share (y = x)", zorder=2)

    hc = gs_data["head_curves"]
    styles = [("7NU0", COLOR_PRIMARY, "-"), ("R2", COLOR_GREEN, "--"), ("L1", COLOR_ORANGE, "-.")]
    for name, col, ls in styles:
        c = hc[name]
        ax.plot(c["x_pct"], c["y_pct"], color=col, linestyle=ls, linewidth=2.5, label=f"384 heads {name} (top 20% = {c['top20_pct']:.1f}%, rho={c['spearman_rho']:.2f})", zorder=4)

    bc = gs_data["block_curves"]["L1"]
    ax.plot(
        bc["x_pct"],
        bc["y_pct"],
        color=COLOR_BROWN,
        linestyle=(0, (4, 2)),
        linewidth=2.3,
        label=f"48 trunk blocks L1 (rho={gs_data['block_rho_min']:.2f}-{gs_data['block_rho_max']:.2f}, diffuse)",
        zorder=3,
    )

    ax.axvline(20.0, color=COLOR_DARK, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)
    ax.scatter([20.0], [hc["L1"]["top20_pct"]], color=COLOR_PRIMARY, s=80, edgecolors="black", zorder=6)
    ax.annotate(
        f"Top 20% heads (77/384): 86.5-87.4% MSE\nCross-target overlap: {gs_data['cross_target_jaccard_20_pct']:.1f}% Jaccard\nr = {gs_data['cross_target_pearson_min']:.3f}-{gs_data['cross_target_pearson_max']:.3f}",
        xy=(20.0, hc["L1"]["top20_pct"]),
        xytext=(43.0, 41.0),
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_PRIMARY,
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.4},
        zorder=6,
    )

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 104.0)
    ax.set_xlabel("Top share of sorted components (%)")
    ax.set_ylabel("Cumulative share of quantization MSE (%)")
    fs.light_grid(ax, axis="both")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=2, frameon=False, fontsize=9.2)
    fs.footnote(fig, "Diffusion head sensitivity is steeply skewed (205x-218x max/median) and target-invariant, unlike uniform trunk blocks.")
    return fs.save(fig, out_dir, stem)


def draw_f4_trunk_blocks(gs_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 13: Final-block pair update amplification across AF3 (48b) and Boltz-2 (64b)."""
    stem = "fig-mot-f4-trunk-blocks"
    fig, ax = _new_canvas((11.2, 6.7), left=0.095, right=0.975, top=0.72, bottom=0.18)
    subtitle = (
        f"{_short_gpu(gs_data['gpu_name'])}  |  AF3 L1 & 9rvy (48 blocks, {gs_data['passes']}p) "
        f"& Boltz-2 n1024 (64 blocks, {gs_data['b2_passes']}p)"
    )
    fs.header(fig, TITLES[stem], subtitle)

    tu = gs_data["trunk_updates"]
    x_af3 = np.linspace(0.0, 100.0, len(tu["af3_l1"]))
    x_b2 = np.linspace(0.0, 100.0, len(tu["boltz2_n1024"]))

    ax.plot(x_af3, tu["af3_9rvy"], color=COLOR_SECONDARY, ls="-", marker="^", ms=4.5, lw=2.2, label=f"AF3 9rvy (N=3,708, final/mid = {tu['rvy_spike_x']:.1f}x)", zorder=4)
    ax.plot(x_af3, tu["af3_l1"], color=COLOR_PRIMARY, ls="-", marker="o", ms=4.5, lw=2.5, label=f"AF3 L1 (N=1,872, final/mid = {tu['l1_spike_x']:.1f}x, r={tu['af3_pearson_r']:.4f})", zorder=5)
    ax.plot(x_b2, tu["boltz2_n1024"], color=COLOR_ORANGE, ls="--", marker="s", ms=4.2, lw=2.2, label=f"Boltz-2 n1024 (final/mid = {tu['b2_spike_x']:.1f}x)", zorder=4)

    ax.set_yscale("log")
    ax.set_xlim(-2.0, 103.0)
    ax.set_ylim(0.025, 5.5)
    ax.annotate(
        f"Last 3 blocks surge to\n{tu['af3_l1'][-1]:.2f}-{tu['af3_9rvy'][-1]:.2f}x |dZ|/|Z|",
        xy=(100.0, tu["af3_9rvy"][-1]),
        xytext=(73.0, 2.3),
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_PRIMARY,
        ha="center",
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.4},
        zorder=6,
    )

    ax.set_xlabel("Normalized trunk block depth (% of 48 AF3 / 64 Boltz-2 blocks)")
    ax.set_ylabel("Mean relative pair update |dZ| / |Z| (log scale)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=2, frameon=False, fontsize=9.4)
    fs.footnote(fig, "Block-depth update profile correlates at r = 0.9997 between L1 and 9rvy, spiking sharply in final blocks.")
    return fs.save(fig, out_dir, stem)


def draw_f4_trunk_sublayers(gs_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot 14: Pair transition causes over 2x larger quantization error than triangle primitives."""
    stem = "fig-mot-f4-trunk-sublayers"
    fig, ax = _new_canvas((11.0, 6.7), left=0.095, right=0.975, top=0.72, bottom=0.19)
    subtitle = (
        f"{_short_gpu(gs_data['gpu_name'])}  |  AF3 L1 ({gs_data['passes']}p) "
        f"& Boltz-2 n1024 ({gs_data['b2_passes']}p) mean block INT4 sublayer error"
    )
    fs.header(fig, TITLES[stem], subtitle)

    rows = gs_data["subop_rows"]
    xs = np.arange(len(rows), dtype=float)
    w = 0.36
    af3_vals = [r["af3_l1"] for r in rows]
    b2_vals = [r["boltz2_n1024"] for r in rows]

    af3_cols = [COLOR_RED if r["key"] == "pair_transition" else COLOR_PRIMARY for r in rows]
    b2_cols = [COLOR_RED_LIGHT if r["key"] == "pair_transition" else COLOR_SECONDARY for r in rows]

    ax.bar(xs - w / 2, af3_vals, width=w, color=af3_cols, edgecolor="black", linewidth=0.9, zorder=3)
    ax.bar(xs + w / 2, b2_vals, width=w, color=b2_cols, edgecolor="black", linewidth=0.9, hatch="///", zorder=3)

    for x, r in zip(xs, rows):
        ax.text(x - w / 2, r["af3_l1"] + 0.002, f"{r['af3_l1']:.3f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold" if r["key"] == "pair_transition" else "normal", color=COLOR_RED if r["key"] == "pair_transition" else COLOR_INK, bbox=WHITE_PILL, zorder=6)
        ax.text(x + w / 2, r["boltz2_n1024"] + 0.002, f"{r['boltz2_n1024']:.3f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold" if r["key"] == "pair_transition" else "normal", color=COLOR_RED if r["key"] == "pair_transition" else COLOR_INK, bbox=WHITE_PILL, zorder=6)

    ax.annotate(
        f"Pair transition spikes\n{gs_data['af3_pt_spike_x']:.2f}x (AF3) / {gs_data['b2_pt_spike_x']:.2f}x (Boltz-2)",
        xy=(4.0 - w / 2, rows[-1]["af3_l1"]),
        xytext=(2.3, 0.104),
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        bbox=WHITE_PILL,
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.4},
        zorder=6,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=10.2)
    ax.set_ylim(0.0, 0.128)
    ax.set_ylabel("Mean sub-op INT4 output rel. L2 error (lower is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_PRIMARY, edgecolor="black", label="AF3 L1 triangle ops"),
            Patch(facecolor=COLOR_SECONDARY, edgecolor="black", hatch="///", label="Boltz-2 n1024 triangle ops"),
            Patch(facecolor=COLOR_RED, edgecolor="black", label="Pair transition MLP (2.11x-2.68x spike)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.17),
        ncol=3,
        frameon=False,
        fontsize=9.4,
    )
    fs.footnote(fig, "SwiGLU PairTransition generates outliers in one shot, motivating sublayer-aware protection over whole-block skipping.")
    return fs.save(fig, out_dir, stem)


def render_all(data_root: Path, out_dir: Path) -> list[Path]:
    data = extract_all(data_root)
    fs.apply()
    paths: list[Path] = []
    paths.extend(draw_llm_trunk_drift(data["pzl"], out_dir))
    paths.extend(draw_llm_diff_mse(data["pzl"], out_dir))
    paths.extend(draw_s12_trunk_accuracy(data["s12"], out_dir))
    paths.extend(draw_s12_diff_e2e_bonds(data["s12"], out_dir))
    paths.extend(draw_f1_trunk_drift(data["trunk_boltz2"], out_dir))
    paths.extend(draw_f1_boltz2_diffusion(data["trunk_boltz2"], out_dir))
    paths.extend(draw_f2_selectors(data["selectors"], out_dir))
    paths.extend(draw_f2_pareto(data["selectors"], out_dir))
    paths.extend(draw_f3_contact_scaling(data["scaling_noise"], out_dir))
    paths.extend(draw_f3_noise_bonds(data["scaling_noise"], out_dir))
    paths.extend(draw_f3_noise_confidence(data["scaling_noise"], out_dir))
    paths.extend(draw_f4_head_lorenz(data["granularity"], out_dir))
    paths.extend(draw_f4_trunk_blocks(data["granularity"], out_dir))
    paths.extend(draw_f4_trunk_sublayers(data["granularity"], out_dir))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    return render_all(args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
