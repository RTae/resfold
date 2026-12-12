"""Plot Gate 68-70 DiagExcised Level-2, Blackwell SM120 tensor-rate, and Level-3 E2E figures.

Reads explicit Gate 68, Gate 69, and Gate 70 JSON inputs passed via CLI flags and writes
three ``figures4papers`` PNG (300 dpi with header and footnotes) and header-free PDF pairs
using ``figstyle.py``:

- ``fig-gate68-69-l2-diag-excised``
- ``fig-gate69-sm120-tensor-rates``
- ``fig-gate70-l3-e2e-accuracy``
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator  # noqa: E402

STEMS: tuple[str, ...] = (
    "fig-gate68-69-l2-diag-excised",
    "fig-gate69-sm120-tensor-rates",
    "fig-gate70-l3-e2e-accuracy",
)

TITLES: dict[str, str] = {
    "fig-gate68-69-l2-diag-excised": "Level-2 worst-case RMSE ratio vs. BF16 floor",
    "fig-gate69-sm120-tensor-rates": "Blackwell SM120 dense tensor throughput rates",
    "fig-gate70-l3-e2e-accuracy": "Level-3 end-to-end accuracy and geometry",
}

# Consistent target-series colors and markers shared across Figures A and C.
TARGET_SERIES: tuple[dict[str, Any], ...] = (
    {
        "model": "af3",
        "case": "2k_30gd",
        "cell": "af3/2k_30gd",
        "label": "AF3 2k_30gd",
        "color": fs.PALETTE["blue_main"],
        "marker": "o",
        "dy_l2": -0.23,
        "dy_l3": -0.27,
    },
    {
        "model": "af3",
        "case": "4k_10fd",
        "cell": "af3/4k_10fd",
        "label": "AF3 4k_10fd",
        "color": fs.PALETTE["teal"],
        "marker": "s",
        "dy_l2": 0.0,
        "dy_l3": 0.0,
    },
    {
        "model": "boltz2",
        "case": "2k_30gd",
        "cell": "boltz2/2k_30gd",
        "label": "Boltz-2 2k_30gd",
        "color": fs.PALETTE["green_4"],
        "marker": "D",
        "dy_l2": 0.23,
        "dy_l3": 0.27,
    },
)

TRIMUL_ARMS: tuple[tuple[str, str], ...] = (
    ("int8_1x64_w1", "DiagExcised INT8"),
    ("r64_int8_1x128", "Rotated R64"),
    ("int8_1x64_raw", "Raw INT8"),
    ("mxfp8_w4", "DiagExcised MXFP8"),
    ("perrow_int8_w4", "Per-row INT8"),
    ("nvfp4_w4", "DiagExcised NVFP4"),
)

# Each entry: (arm_key, display_label, source_gate)
TRIATTN_ARMS: tuple[tuple[str, str, str], ...] = (
    ("qkv_int8_w4", "DiagExcised INT8", "gate68"),
    ("qkv_fp8s_r32qk_w4", "DiagExcised FP8+R32", "gate69"),
    ("qkv_mxfp8_w4_ctrl", "DiagExcised MXFP8", "gate69"),
    ("qkv_fp8s_raw", "Raw FP8", "gate69"),
    ("qkv_nvfp4_w4", "DiagExcised NVFP4", "gate68"),
)

RATE_GROUPS: tuple[tuple[str, str, str], ...] = (
    ("cublas", "8192x8192x8192", "cuBLAS\n8192³"),
    ("cublas", "4096x4096x4096", "cuBLAS\n4096³"),
    ("triton", "triton_dot_4096", "Triton tl.dot\n4096³"),
)

RATE_SERIES: tuple[dict[str, Any], ...] = (
    {
        "label": "BF16",
        "cublas_key": "cublas_bf16",
        "triton_key": "triton_bf16",
        "color": fs.PALETTE["gray"],
    },
    {
        "label": "FP16",
        "cublas_key": "cublas_fp16",
        "triton_key": "triton_fp16",
        "color": fs.tint(fs.PALETTE["blue_secondary"], 0.45),
    },
    {
        "label": "INT8",
        "cublas_key": "cublas_int8",
        "triton_key": "triton_int8",
        "color": fs.PALETTE["teal"],
    },
    {
        "label": "FP8 E4M3",
        "cublas_key": "cublas_fp8_e4m3_tensor_acc",
        "triton_key": "triton_fp8_e4m3",
        "color": fs.PALETTE["blue_main"],
    },
)

GATE70_ARMS: tuple[tuple[str, str], ...] = (
    ("control_bf16", "BF16 control"),
    ("diag_compute_fp8", "DiagExcised FP8"),
    ("diag_compute_int8", "DiagExcised INT8"),
    ("closed_loop_ctrl", "Closed-loop pass ctrl"),
    ("full_gate70_combo", "Full pass-ctrl + FP8"),
    ("z_de4b4b_bf16_compute", "4b+4b Z + BF16 comp"),
    ("z_de4b4b_diag_compute_fp8", "4b+4b Z + DiagFP8"),
    ("z_i4i8_diag_compute_fp8", "4b+8b Z + DiagFP8"),
    ("pos_ctrl_nvfp4_no_diag", "Raw NVFP4 compute"),
    ("full_resfold_de4b4b_cl_fp8", "Per-sublayer 0-host"),
)

GATE70_METRICS: tuple[dict[str, Any], ...] = (
    {
        "field": "tm_score",
        "title": "(a) Heavy-atom TM-score",
        "xlabel": "Heavy-atom TM-score",
        "xlim": (-0.04, 1.05),
        "xticks": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    },
    {
        "field": "lddt",
        "title": "(b) BioIR CA lDDT",
        "xlabel": "BioIR CA lDDT",
        "xlim": (-0.04, 1.05),
        "xticks": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    },
    {
        "field": "dockq_global",
        "title": "(c) GlobalDockQ v2",
        "xlabel": "GlobalDockQ v2",
        "xlim": (-0.04, 0.95),
        "xticks": [0.0, 0.2, 0.4, 0.6, 0.8],
    },
)


def load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _short_gpu(name: str) -> str:
    """Compact NVIDIA GPU marketing names cleanly for figure subtitles."""
    out = name.replace("NVIDIA ", "").replace(" Server Edition", "").strip()
    return out or "GPU"


def _extract_mma_shape(opcodes: list[str]) -> str | None:
    """Extract the first ``m<M>n<N>k<K>`` MMA tile token from PTX opcodes."""
    for op in opcodes:
        m = re.search(r"m\d+n\d+k\d+", op)
        if m:
            return m.group(0)
    return None


def _l2_cell_entry(
    gate68_2k: dict[str, Any],
    gate68_4k: dict[str, Any],
    gate69_2k: dict[str, Any],
    gate69_4k: dict[str, Any],
    *,
    source_gate: str,
    summary_key: str,
    model: str,
    case: str,
    arm: str,
) -> dict[str, Any]:
    if source_gate == "gate68":
        doc = gate68_2k if case == "2k_30gd" else gate68_4k
    elif source_gate == "gate69":
        doc = gate69_2k if case == "2k_30gd" else gate69_4k
    else:
        raise ValueError(f"unsupported source_gate={source_gate!r}")
    return doc["models"][model][summary_key][arm]


def _draw_l2_panel(
    ax: plt.Axes,
    *,
    rows: list[dict[str, Any]],
    rule7_bar: float,
    panel_title: str,
) -> None:
    """Draw one horizontal log-scale lollipop panel with right-aligned Rule-7 pass counts."""
    all_vals = [float(v) for row in rows for v in row["values"].values()]
    max_data = max(all_vals) if all_vals else rule7_bar
    min_data = min(all_vals) if all_vals else 1.0
    x_min = min(0.75, min_data * 0.78)
    # Reserve clean right-hand headroom on the log axis for the aligned pass-count column.
    x_max = max(max_data, rule7_bar) * 3.85

    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.62, len(rows) - 0.38)
    ax.invert_yaxis()

    # Pass zone (<= Rule-7 threshold) and reference vertical guides.
    ax.axvspan(x_min, rule7_bar, color=fs.PALETTE["green_1"], alpha=0.55, zorder=0)
    ax.axvline(1.0, color=fs.PALETTE["gray"], lw=1.4, ls=":", zorder=1)
    ax.axvline(rule7_bar, color=fs.PALETTE["red_strong"], lw=2.4, ls="--", zorder=2)

    for row_idx, row in enumerate(rows):
        if row_idx % 2 == 1:
            ax.axhspan(row_idx - 0.45, row_idx + 0.45, color=fs.PALETTE["neutral"], alpha=0.14, zorder=0)
        for spec in TARGET_SERIES:
            cell = spec["cell"]
            val = float(row["values"][cell])
            y = row_idx + spec["dy_l2"]
            ax.plot(
                [1.0, val],
                [y, y],
                color=spec["color"],
                lw=2.0,
                alpha=0.70,
                zorder=3,
            )
            ax.plot(
                val,
                y,
                marker=spec["marker"],
                color=spec["color"],
                markeredgecolor="black",
                markeredgewidth=0.9,
                markersize=8.6,
                linestyle="None",
                zorder=4,
            )

        passed = int(row["rule7_pass"])
        total = int(row["total"])
        if passed == total and total > 0:
            badge_color = fs.PALETTE["green_4"]
        elif passed == 0:
            badge_color = fs.PALETTE["red_strong"]
        else:
            badge_color = fs.PALETTE["dark"]
        ax.text(
            0.985,
            row_idx,
            f"{passed}/{total}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=13.5,
            fontweight="bold",
            color=badge_color,
            zorder=5,
        )

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["label"] for row in rows], fontsize=14.0)

    cand_ticks = [1, 2, 5, 10, 20, 50, 100, 200]
    ticks = [t for t in cand_ticks if x_min <= t <= max(max_data * 1.45, rule7_bar * 1.5)]
    if not ticks:
        ticks = [1, 10]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}x" for t in ticks]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel("Worst-case RMSE / BF16 floor (log scale, x)", fontsize=15.0)
    ax.set_title(panel_title, loc="left", pad=12, fontsize=16.0, fontweight="bold")
    ax.text(
        0.985,
        1.022,
        "Rule-7 pass",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=13.0,
        fontweight="bold",
        color=fs.MUTED,
    )
    fs.light_grid(ax, axis="x")


def plot_l2_diag_excised(
    gate68_2k: dict[str, Any],
    gate68_4k: dict[str, Any],
    gate69_2k: dict[str, Any],
    gate69_4k: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Render Figure A: Level-2 TriMul & TriAttn worst-case RMSE ratios vs. BF16 floor."""
    stem = STEMS[0]
    rule7_bar = float(gate68_2k.get("rule_7_bar", 10.0))
    seed = int(gate68_2k.get("seed", 1))
    probe_recycle = int(gate68_2k["models"]["af3"].get("probe_recycle", 1))

    gpu_g68_2k = _short_gpu(str(gate68_2k["models"]["af3"].get("gpu_name", "")))
    gpu_g68_4k = _short_gpu(str(gate68_4k["models"]["af3"].get("gpu_name", "")))
    gpu_g69_2k = _short_gpu(str(gate69_2k["models"]["af3"].get("gpu_name", "")))
    gpu_g69_4k = _short_gpu(str(gate69_4k["models"]["af3"].get("gpu_name", "")))
    g69_4k_diff_gpu = gpu_g69_4k != gpu_g68_4k

    trimul_rows: list[dict[str, Any]] = []
    for arm_key, label in TRIMUL_ARMS:
        values: dict[str, float] = {}
        r7_pass = 0
        total = 0
        for spec in TARGET_SERIES:
            entry = _l2_cell_entry(
                gate68_2k,
                gate68_4k,
                gate69_2k,
                gate69_4k,
                source_gate="gate68",
                summary_key="trimul_summary",
                model=spec["model"],
                case=spec["case"],
                arm=arm_key,
            )
            values[spec["cell"]] = float(entry["worst_ratio_med"])
            r7_pass += int(entry["rule7_pass"])
            total += int(entry["total"])
        trimul_rows.append(
            {"arm": arm_key, "label": label, "values": values, "rule7_pass": r7_pass, "total": total}
        )

    triattn_rows: list[dict[str, Any]] = []
    for arm_key, label, src_gate in TRIATTN_ARMS:
        summary_key = "triattn_summary" if src_gate == "gate68" else "triattn_fp8_summary"
        values = {}
        r7_pass = 0
        total = 0
        for spec in TARGET_SERIES:
            entry = _l2_cell_entry(
                gate68_2k,
                gate68_4k,
                gate69_2k,
                gate69_4k,
                source_gate=src_gate,
                summary_key=summary_key,
                model=spec["model"],
                case=spec["case"],
                arm=arm_key,
            )
            values[spec["cell"]] = float(entry["worst_ratio_med"])
            r7_pass += int(entry["rule7_pass"])
            total += int(entry["total"])
        triattn_rows.append(
            {
                "arm": arm_key,
                "label": label,
                "source_gate": src_gate,
                "values": values,
                "rule7_pass": r7_pass,
                "total": total,
            }
        )

    print(f"=== {stem} ===")
    print(f"  rule_7_bar={rule7_bar:g}x gpus=(g68_2k={gpu_g68_2k}, g68_4k={gpu_g68_4k}, g69_2k={gpu_g69_2k}, g69_4k={gpu_g69_4k})")
    for op_name, rows in (("TriMul", trimul_rows), ("TriAttn", triattn_rows)):
        for r in rows:
            vals_s = ", ".join(f"{s['cell']}={r['values'][s['cell']]:.3f}x" for s in TARGET_SERIES)
            print(f"  {op_name:7s} {r['arm']:20s} pass={r['rule7_pass']:2d}/{r['total']:2d} | {vals_s}")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 6.8))
    gpu_clause = (
        f"{gpu_g68_2k} (Gate 69 4k_10fd on {gpu_g69_4k})"
        if g69_4k_diff_gpu
        else gpu_g68_2k
    )
    cells_total = trimul_rows[0]["total"] if trimul_rows else 30
    subtitle = (
        f"{gpu_clause}. Seed {seed}, probe recycle {probe_recycle}, "
        f"{cells_total} sampled cells across 3 targets, Rule-7 threshold {rule7_bar:g}x."
    )
    fs.header(fig, TITLES[stem], subtitle)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=spec["marker"],
            color=spec["color"],
            markeredgecolor="black",
            markeredgewidth=0.9,
            markersize=9.0,
            lw=2.0,
            label=spec["label"],
        )
        for spec in TARGET_SERIES
    ] + [
        Line2D([0], [0], color=fs.PALETTE["red_strong"], lw=2.4, ls="--", label=f"Rule-7 limit ({rule7_bar:g}x)"),
        Patch(facecolor=fs.PALETTE["green_1"], edgecolor="none", alpha=0.75, label=f"Pass zone (≤ {rule7_bar:g}x)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.878),
        ncol=5,
        frameon=False,
        fontsize=13.5,
        columnspacing=1.35,
        handletextpad=0.5,
    )

    fig.subplots_adjust(left=0.175, right=0.985, top=0.745, bottom=0.165, wspace=0.50)

    _draw_l2_panel(ax_l, rows=trimul_rows, rule7_bar=rule7_bar, panel_title="(a) TriMul")
    right_title = f"(b) TriAttn (4k FP8: {gpu_g69_4k})" if g69_4k_diff_gpu else "(b) TriAttn"
    _draw_l2_panel(ax_r, rows=triattn_rows, rule7_bar=rule7_bar, panel_title=right_title)

    fs.footnote(
        fig,
        f"Points show per-target median worst-case RMSE ratio vs. BF16 floor (worst_ratio_med); "
        f"Rule-7 counts cells (out of {cells_total}) with both median and worst ratios <= {rule7_bar:g}x.",
    )
    return fs.save(fig, out_dir, stem)


def plot_sm120_tensor_rates(rate_doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render Figure B: Blackwell SM120 cuBLAS & Triton tl.dot dense tensor throughput rates."""
    stem = STEMS[1]
    res = rate_doc["result"]
    gpu_name = _short_gpu(str(res.get("gpu_name", "GPU")))
    cc = str(res.get("compute_capability", "sm_120"))
    sm_count = int(res.get("sm_count", 0))
    clock_max = float(res.get("baseline_telemetry", {}).get("sm_clock_max_mhz", 0.0))

    matrix: list[list[float]] = []
    clocks: list[float] = []
    cublas_rounds: set[int] = set()
    triton_rounds: set[int] = set()

    print(f"=== {stem} ===")
    print(f"  gpu={gpu_name} cc={cc} sm_count={sm_count} sm_clock_max_mhz={clock_max:.0f}")
    for kind, key, grp_lbl in RATE_GROUPS:
        variants = res["cublas"][key]["variants"] if kind == "cublas" else res[key]["variants"]
        row_vals: list[float] = []
        parts: list[str] = []
        for s in RATE_SERIES:
            vkey = s["cublas_key"] if kind == "cublas" else s["triton_key"]
            entry = variants[vkey]
            ratio = float(entry["ops_per_sm_clock_ratio_proxy_vs_bf16"])
            tops = float(entry.get("tops", 0.0))
            clk = float(entry.get("sm_clock_mhz_med", 0.0))
            rnds = int(entry.get("rounds", 0))
            if clk > 0:
                clocks.append(clk)
            if kind == "cublas":
                cublas_rounds.add(rnds)
            else:
                triton_rounds.add(rnds)
            row_vals.append(ratio)
            parts.append(f"{s['label']}={ratio:.3f}x ({tops:.1f} TOPS, {clk:.0f} MHz)")
        matrix.append(row_vals)
        flat_lbl = grp_lbl.replace("\n", " ")
        print(f"  {flat_lbl:20s}: " + "; ".join(parts))

    triton_vars = res["triton_dot_4096"]["variants"]
    fp8_shape = _extract_mma_shape(list(triton_vars["triton_fp8_e4m3"].get("mma_opcodes", []))) or "m16n8k32"
    int8_shape = _extract_mma_shape(list(triton_vars["triton_int8"].get("mma_opcodes", []))) or "m16n8k32"
    bf16_shape = _extract_mma_shape(list(triton_vars["triton_bf16"].get("mma_opcodes", []))) or "m16n8k16"
    fp16_shape = _extract_mma_shape(list(triton_vars["triton_fp16"].get("mma_opcodes", []))) or "m16n8k16"
    print(f"  triton_mma_shapes: fp8={fp8_shape} int8={int8_shape} bf16={bf16_shape} fp16={fp16_shape}")

    fig, ax = plt.subplots(figsize=(9.8, 6.4))

    clk_lo, clk_hi = (min(clocks), max(clocks)) if clocks else (0.0, 0.0)
    clk_str = f"{clk_lo:.0f}–{clk_hi:.0f} MHz" if clk_lo != clk_hi else f"{clk_lo:.0f} MHz"
    max_clk_str = f", max {clock_max:.0f} MHz" if clock_max > 0 else ""
    rnd_c = sorted(cublas_rounds)[0] if cublas_rounds else 0
    rnd_t = sorted(triton_rounds)[0] if triton_rounds else 0
    subtitle = f"{gpu_name} ({cc}, {sm_count} SMs, {clk_str}{max_clk_str}). cuBLAS n={rnd_c}, Triton n={rnd_t}."
    fs.header(fig, TITLES[stem], subtitle)

    n_groups = len(RATE_GROUPS)
    n_series = len(RATE_SERIES)
    x = np.arange(n_groups, dtype=float)
    bw = 0.19
    offsets = (np.arange(n_series) - 0.5 * (n_series - 1)) * (bw + 0.022)

    all_vals = [v for row in matrix for v in row]
    peak = max(all_vals) if all_vals else 2.0
    ymax = max(2.28, peak * 1.22)

    ax.axhline(1.0, color=fs.PALETTE["dark"], lw=1.6, ls="--", zorder=2)

    for s_idx, s in enumerate(RATE_SERIES):
        vals = [matrix[g_idx][s_idx] for g_idx in range(n_groups)]
        xpos = x + offsets[s_idx]
        ax.bar(
            xpos,
            vals,
            width=bw,
            facecolor=s["color"],
            edgecolor="black",
            linewidth=1.5,
            label=s["label"],
            zorder=3,
        )
        for g_idx, (xp, val) in enumerate(zip(xpos, vals, strict=True)):
            is_best = val >= max(matrix[g_idx]) - 1e-9
            ax.text(
                xp,
                val + ymax * 0.022,
                f"{val:.2f}x",
                ha="center",
                va="bottom",
                fontsize=12.8,
                fontweight="bold" if is_best else "normal",
                color=fs.PALETTE["blue_main"] if is_best else "black",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.92},
                zorder=5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([grp[2] for grp in RATE_GROUPS], fontsize=14.0)
    ax.set_xlim(-0.52, n_groups - 0.48)
    ax.set_ylim(0.0, ymax)
    yticks = [t for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5) if t <= ymax + 1e-6]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.1f}x" for t in yticks], fontsize=14.0)
    ax.set_ylabel("Throughput / SM / clock vs. BF16 (x)", fontsize=15.5)
    fs.light_grid(ax, axis="y")

    legend_handles = [
        Patch(facecolor=s["color"], edgecolor="black", linewidth=1.5, label=s["label"]) for s in RATE_SERIES
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.545, 0.870),
        ncol=4,
        frameon=False,
        fontsize=14.0,
        columnspacing=1.5,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.115, right=0.975, top=0.775, bottom=0.195)

    mma_hi = fp8_shape if fp8_shape == int8_shape else f"{fp8_shape}/{int8_shape}"
    mma_lo = bf16_shape if bf16_shape == fp16_shape else f"{bf16_shape}/{fp16_shape}"
    fs.footnote(
        fig,
        f"Triton PTX MMA: FP8/INT8 emit {mma_hi} vs. BF16/FP16 {mma_lo}; cuBLAS FP8 uses tensor_acc.",
        "Throughput/SM/clock proxy uses sampled nvidia-smi SM clocks (not hardware cycle counters).",
    )
    return fs.save(fig, out_dir, stem)


def _index_gate70(
    doc_2k: dict[str, Any],
    doc_4k: dict[str, Any],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Combine Gate 70 2k and 4k verdict JSONs into indexed arm records and cell controls."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    controls: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {
        "margin_origin": str(doc_2k.get("margin_origin", doc_4k.get("margin_origin", "unknown"))),
        "margins": dict(doc_2k.get("margins", doc_4k.get("margins", {}))),
        "gpus": set(),
        "samples": set(),
        "steps": set(),
        "recycles_by_model": {},
        "seeds": set(),
    }

    for doc in (doc_2k, doc_4k):
        row_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        for row in doc.get("rows", []):
            cell = f"{row['model']}/{row['case']}"
            arm = str(row["arm"])
            row_lookup[(cell, arm)] = row
            if row.get("gpu_name"):
                meta["gpus"].add(_short_gpu(str(row["gpu_name"])))
            if row.get("samples") is not None:
                meta["samples"].add(int(row["samples"]))
            if row.get("steps") is not None:
                meta["steps"].add(int(row["steps"]))
            if row.get("recycles") is not None:
                meta["recycles_by_model"].setdefault(str(row["model"]), set()).add(int(row["recycles"]))
            if row.get("seed") is not None:
                meta["seeds"].add(int(row["seed"]))

        for cell, cell_doc in doc.get("cells", {}).items():
            ctrl = cell_doc["control"]
            controls[cell] = ctrl
            ctrl_row = row_lookup.get((cell, "control_bf16"), {})
            ctrl_geom_status = str(ctrl_row.get("geometry_status", "ok"))
            records[(cell, "control_bf16")] = {
                "tm_score": float(ctrl["tm_score"]),
                "lddt": float(ctrl["lddt"]),
                "dockq_global": float(ctrl["dockq_global"]),
                "geom_ok": ctrl_geom_status == "ok",
                "geometry_status": ctrl_geom_status,
                "clashes_top": ctrl.get("clashes_top"),
                "bond_outliers_top": ctrl.get("bond_outliers_top"),
            }
            for arm_key, arm_doc in cell_doc.get("arms", {}).items():
                r = row_lookup.get((cell, arm_key), {})
                geom_status = str(r.get("geometry_status", "ok"))
                verdict_geom_ok = bool(arm_doc.get("geom_ok", True))
                records[(cell, arm_key)] = {
                    "tm_score": float(arm_doc["tm_score"]),
                    "lddt": float(arm_doc["lddt"]),
                    "dockq_global": float(arm_doc["dockq_global"]),
                    "geom_ok": verdict_geom_ok and (geom_status == "ok"),
                    "geometry_status": geom_status,
                    "clashes_top": arm_doc.get("clashes_top"),
                    "bond_outliers_top": arm_doc.get("bond_outliers_top"),
                }
    return records, controls, meta


def plot_gate70_l3_accuracy(
    gate70_2k: dict[str, Any],
    gate70_4k: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Render Figure C: 3-panel Level-3 E2E accuracy and covalent geometry figure."""
    stem = STEMS[2]
    records, controls, meta = _index_gate70(gate70_2k, gate70_4k)
    margins = meta["margins"]
    clash_ratio = float(margins.get("clash_ratio", 1.25))
    clash_margin = float(margins.get("clash_margin", 10.0))

    print(f"=== {stem} ===")
    print(f"  margin_origin={meta['margin_origin']}")
    geom_fail_notes: list[tuple[str, str]] = []
    clash_callouts: list[tuple[int, dict[str, Any], float, str]] = []
    for row_idx, (arm_key, arm_lbl) in enumerate(GATE70_ARMS):
        parts: list[str] = []
        for spec in TARGET_SERIES:
            cell = spec["cell"]
            rec = records[(cell, arm_key)]
            g_tag = "ok" if rec["geom_ok"] else "GEOM_FAIL"
            parts.append(
                f"{cell}[tm={rec['tm_score']:.4f}, lddt={rec['lddt']:.5f}, "
                f"dockq={rec['dockq_global']:.4f}, geom={g_tag}, clashes={rec['clashes_top']}]"
            )
            if not rec["geom_ok"]:
                if rec["geometry_status"] != "ok":
                    geom_fail_notes.append(
                        ("broken", f"{spec['label']} {arm_lbl} ({rec['geometry_status'].split(':')[0]})")
                    )
                elif (
                    rec["clashes_top"] is not None
                    and controls[cell].get("clashes_top") is not None
                    and float(rec["clashes_top"]) > float(controls[cell]["clashes_top"]) * clash_ratio + clash_margin
                ):
                    cap = float(controls[cell]["clashes_top"]) * clash_ratio + clash_margin
                    geom_fail_notes.append(
                        ("clash", f"{spec['label']} {arm_lbl} ({rec['clashes_top']} clashes > {cap:g} cap)")
                    )
                    clash_callouts.append((row_idx, spec, rec["tm_score"], f"{rec['clashes_top']} clashes (>{cap:g})"))
                else:
                    geom_fail_notes.append(("other", f"{spec['label']} {arm_lbl} (geometry outlier)"))
        print(f"  {arm_key:28s}: " + " | ".join(parts))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 7.6), sharey=True)

    gpus_str = ", ".join(sorted(meta["gpus"])) or "GPU"
    samples_val = sorted(meta["samples"])[0] if meta["samples"] else None
    steps_val = sorted(meta["steps"])[0] if meta["steps"] else None
    rec_af3 = sorted(meta["recycles_by_model"].get("af3", ()))
    rec_b2 = sorted(meta["recycles_by_model"].get("boltz2", ()))
    seed_val = sorted(meta["seeds"])[0] if meta["seeds"] else 1
    rec_clause = (
        f"{rec_af3[0] + 1} AF3 / {rec_b2[0] + 1} Boltz-2 trunk passes"
        if rec_af3 and rec_b2
        else None
    )
    subtitle = fs.settings(
        gpus_str,
        samples_val,
        None,
        steps_val,
        *(part for part in (rec_clause, f"Seed {seed_val}, emulated Level-3") if part),
    )
    fs.header(fig, TITLES[stem], subtitle)

    collapse_idx = len(GATE70_ARMS) - 1

    for ax_idx, (ax, mspec) in enumerate(zip(axes, GATE70_METRICS, strict=True)):
        field = mspec["field"]
        ax.set_xlim(*mspec["xlim"])
        ax.set_ylim(-0.65, len(GATE70_ARMS) - 0.35)
        ax.invert_yaxis()

        # Subtle row guides + light red band highlighting the collapse row.
        for r_idx in range(len(GATE70_ARMS)):
            if r_idx == collapse_idx:
                ax.axhspan(r_idx - 0.48, r_idx + 0.48, color=fs.PALETTE["red_1"], alpha=0.58, zorder=0)
            elif r_idx % 2 == 1:
                ax.axhspan(r_idx - 0.46, r_idx + 0.46, color=fs.PALETTE["neutral"], alpha=0.14, zorder=0)

        # Control BF16 vertical dashed reference lines per target.
        for spec in TARGET_SERIES:
            ctrl_val = float(controls[spec["cell"]][field])
            ax.axvline(ctrl_val, color=spec["color"], lw=1.6, ls="--", alpha=0.45, zorder=1)

        # Horizontal lollipop stems from control baseline + solid/hollow geometry markers.
        for r_idx, (arm_key, _) in enumerate(GATE70_ARMS):
            for spec in TARGET_SERIES:
                cell = spec["cell"]
                rec = records[(cell, arm_key)]
                val = float(rec[field])
                ctrl_val = float(controls[cell][field])
                y = r_idx + spec["dy_l3"]
                ax.plot(
                    [ctrl_val, val],
                    [y, y],
                    color=spec["color"],
                    lw=1.7,
                    alpha=0.62,
                    zorder=2,
                )
                if rec["geom_ok"]:
                    ax.plot(
                        val,
                        y,
                        marker=spec["marker"],
                        color=spec["color"],
                        markeredgecolor="black",
                        markeredgewidth=0.85,
                        markersize=7.8,
                        linestyle="None",
                        zorder=4,
                    )
                else:
                    ax.plot(
                        val,
                        y,
                        marker=spec["marker"],
                        markerfacecolor="white",
                        markeredgecolor=spec["color"],
                        markeredgewidth=2.1,
                        markersize=8.2,
                        linestyle="None",
                        zorder=5,
                    )

        # Direct callout in Panel 1 for clash-cap failure where open space exists on the left.
        if ax_idx == 0:
            for r_idx, spec, x_val, note in clash_callouts:
                y_val = r_idx + spec["dy_l3"]
                if x_val >= 0.42:
                    ax.annotate(
                        note,
                        xy=(x_val - 0.028, y_val),
                        xytext=(x_val - 0.145, y_val),
                        ha="right",
                        va="center",
                        fontsize=12.0,
                        fontweight="bold",
                        color=spec["color"],
                        arrowprops={"arrowstyle": "->", "color": spec["color"], "lw": 1.3},
                        zorder=6,
                    )

        ax.set_xticks(mspec["xticks"])
        ax.set_xticklabels([f"{t:.1f}" for t in mspec["xticks"]], fontsize=13.5)
        ax.set_xlabel(mspec["xlabel"], fontsize=15.0)
        ax.set_title(mspec["title"], loc="left", pad=10, fontsize=15.5, fontweight="bold")
        fs.light_grid(ax, axis="x")

    axes[0].set_yticks(range(len(GATE70_ARMS)))
    axes[0].set_yticklabels([lbl for _, lbl in GATE70_ARMS], fontsize=14.0)
    # Emphasize the collapse row label subtly in red_strong.
    axes[0].get_yticklabels()[collapse_idx].set_color(fs.PALETTE["red_strong"])
    axes[0].get_yticklabels()[collapse_idx].set_fontweight("bold")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=spec["marker"],
            color=spec["color"],
            markeredgecolor="black",
            markeredgewidth=0.85,
            markersize=8.8,
            lw=0,
            label=spec["label"],
        )
        for spec in TARGET_SERIES
    ] + [
        Line2D([0], [0], color=fs.PALETTE["dark"], lw=1.8, ls="--", alpha=0.7, label="BF16 control"),
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=fs.PALETTE["ink"],
            markeredgewidth=2.3,
            markersize=9.2,
            lw=0,
            label="Hollow = geometry fail",
        ),
        Patch(facecolor=fs.PALETTE["red_1"], edgecolor="none", alpha=0.75, label="Collapse (broken bonds)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.57, 0.888),
        ncol=6,
        frameon=False,
        fontsize=13.0,
        columnspacing=1.25,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.168, right=0.985, top=0.772, bottom=0.172, wspace=0.13)

    clash_fail_summary = "; ".join(msg for kind, msg in geom_fail_notes if kind == "clash")
    other_fail_summary = "; ".join(msg for kind, msg in geom_fail_notes if kind == "other")
    broken_count = sum(1 for kind, _ in geom_fail_notes if kind == "broken")
    fail_parts = []
    if clash_fail_summary:
        fail_parts.append(clash_fail_summary)
    if other_fail_summary:
        fail_parts.append(other_fail_summary)
    if broken_count:
        fail_parts.append(f"{broken_count} Per-sublayer 0-host collapse points (missing consecutive polymer bonds)")
    fail_line = (
        f"Hollow markers = geometry failure: {'; '.join(fail_parts)}."
        if fail_parts
        else "All arms passed covalent geometry checks."
    )
    fs.footnote(
        fig,
        f"margin_origin = {meta['margin_origin']} (gate-chosen tolerances, not a measured seed-resolution floor); "
        "Level-3 emulated compute only (no Level-4 VRAM or speed claims).",
        fail_line,
    )
    return fs.save(fig, out_dir, stem)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate68-2k", type=Path, required=True, help="Gate 68 2k_30gd JSON path.")
    parser.add_argument("--gate68-4k", type=Path, required=True, help="Gate 68 4k_10fd JSON path.")
    parser.add_argument("--gate69-rate", type=Path, required=True, help="Gate 69 SM120 rate JSON path.")
    parser.add_argument("--gate69-2k", type=Path, required=True, help="Gate 69 2k_30gd JSON path.")
    parser.add_argument("--gate69-4k", type=Path, required=True, help="Gate 69 4k_10fd JSON path.")
    parser.add_argument("--gate70-2k", type=Path, required=True, help="Gate 70 2k_30gd verdict JSON path.")
    parser.add_argument("--gate70-4k", type=Path, required=True, help="Gate 70 4k_10fd verdict JSON path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG and PDF figures.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fs.apply()
    gate68_2k = load_json(args.gate68_2k)
    gate68_4k = load_json(args.gate68_4k)
    gate69_rate = load_json(args.gate69_rate)
    gate69_2k = load_json(args.gate69_2k)
    gate69_4k = load_json(args.gate69_4k)
    gate70_2k = load_json(args.gate70_2k)
    gate70_4k = load_json(args.gate70_4k)

    plot_l2_diag_excised(gate68_2k, gate68_4k, gate69_2k, gate69_4k, args.out_dir)
    plot_sm120_tensor_rates(gate69_rate, args.out_dir)
    plot_gate70_l3_accuracy(gate70_2k, gate70_4k, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
