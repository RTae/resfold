"""Plot the seven concise audited VirtualFold H100 figures (Gate 107/108 + E2E).

Reads ONLY from the committed audited H100 data files under ``benchmarks/result-data/``
and writes minimal, ``figures4papers``-styled 300 dpi PNG (with 1-line header) and
header-free PDF pairs into ``--out-dir``:

Proof figures (``STEMS``):
1. ``fig-virtualfold-e2e-h100.{png,pdf}``: Peak allocated VRAM + phase runtime (proof runs).
2. ``fig-virtualfold-ooc-pcie-proof.{png,pdf}``: 16k M = 2 out-of-core TriMul PCIe/RAM/time.
3. ``fig-virtualfold-hoststack-overlap.{png,pdf}``: Persistent ``L_orb`` VRAM + step latency.

End-to-end and Batch A figures (``E2E_STEMS``):
4. ``fig-virtualfold-e2e-memory.{png,pdf}``: AF3 (2k–16k) peak GPU memory.
5. ``fig-virtualfold-e2e-speed.{png,pdf}``: AF3 end-to-end wall time & phase breakdown.
6. ``fig-virtualfold-e2e-accuracy.{png,pdf}``: AF3 internal TM-score, CA lDDT, and CCP4 clashes.
7. ``fig-virtualfold-batcha-accuracy.{png,pdf}``: External FoldBench & CASP Batch A accuracy,
   peak VRAM, and CCP4 bond counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO / "benchmarks" / "result-data"
DEFAULT_DATA = DEFAULT_DATA_DIR / "virtualfold_h100_proofs.json"
DEFAULT_OUT_DIR = REPO / "benchmarks" / "figures" / "out"

CSV_OFFICIAL_AF3 = "official_af3_h100_2k_8k.csv"
CSV_BATCHA_OOC_FAST = "virtualfold_h100_batcha_ooc_fast.csv"
CSV_FORCE_OOC_FAST = "virtualfold_h100_force_ooc_fast.csv"
CSV_16K_OOC_FAST = "virtualfold_h100_16k_ooc_fast.csv"
REQUIRED_CSVS = (
    CSV_OFFICIAL_AF3,
    CSV_BATCHA_OOC_FAST,
    CSV_FORCE_OOC_FAST,
    CSV_16K_OOC_FAST,
)

STEM_E2E = "fig-virtualfold-e2e-h100"
STEM_OOC = "fig-virtualfold-ooc-pcie-proof"
STEM_HOSTSTACK = "fig-virtualfold-hoststack-overlap"
STEMS = (STEM_E2E, STEM_OOC, STEM_HOSTSTACK)

STEM_E2E_MEMORY = "fig-virtualfold-e2e-memory"
STEM_E2E_SPEED = "fig-virtualfold-e2e-speed"
STEM_E2E_ACCURACY = "fig-virtualfold-e2e-accuracy"
STEM_BATCHA_ACCURACY = "fig-virtualfold-batcha-accuracy"
E2E_STEMS = (STEM_E2E_MEMORY, STEM_E2E_SPEED, STEM_E2E_ACCURACY, STEM_BATCHA_ACCURACY)
ALL_STEMS = STEMS + E2E_STEMS

TITLES = {
    STEM_E2E: "VirtualFold end-to-end memory and runtime on H100",
    STEM_OOC: "Out-of-core TriMul PCIe and memory proof",
    STEM_HOSTSTACK: "HostStack L_orb VRAM and step latency",
    STEM_E2E_MEMORY: "Peak GPU memory on H100 (AF3)",
    STEM_E2E_SPEED: "End-to-end runtime on H100 (AF3)",
    STEM_E2E_ACCURACY: "Internal accuracy and covalent geometry on H100 (AF3)",
    STEM_BATCHA_ACCURACY: "External accuracy on unseen Batch A targets (AF3)",
}

# Fixed PDB biological-assembly copy counts M for the 6 Batch A targets.
BATCHA_STOICH_M = {
    "n495_8qk8": 3,
    "n944_8qvc": 2,
    "n1464_8h6q": 4,
    "n1596_8uxt": 1,
    "n2624_9h1g": 1,
    "n4592_8fef": 1,
}


def load_proofs_json(path: Path) -> dict[str, Any]:
    """Load and validate the audited VirtualFold H100 proofs JSON."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("hardware_summary", "e2e_h100", "ooc_pcie_16k_m2", "host_l_orb_overlap"):
        if key not in doc:
            raise ValueError(f"missing required top-level section {key!r} in {path}")
    return doc


def _nice_top_tick(val: float, step: float) -> float:
    return float(math.ceil(max(val, step) / step) * step)


def _fmt_num(val: float, decimals: int = 2) -> str:
    """Format a float using standard round-half-up."""
    quant = Decimal("1") if decimals == 0 else Decimal(f"1.{'0' * decimals}")
    return str(Decimal(str(val)).quantize(quant, rounding=ROUND_HALF_UP))


def _short_case_model_label(run: dict[str, Any]) -> str:
    case_prefix = str(run["case"]).split("_", 1)[0]
    model = str(run["model"])
    if model == "af3":
        short_model = "AF3"
    elif model == "boltz2":
        short_model = "B2"
    else:
        short_model = str(run["model_label"])
    return f"{case_prefix}\n{short_model}"


def plot_e2e_h100(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render Figure 1: H100 E2E peak allocated VRAM and stacked phase runtime."""
    hw = doc["hardware_summary"]
    e2e = doc["e2e_h100"]
    runs = list(e2e["runs"])
    if not runs:
        raise ValueError("e2e_h100.runs is empty")

    ceiling_gib = float(hw["gpu_vram_ceiling_gib"])
    common = e2e["common_settings"]
    samples = int(common["samples"])
    steps = int(common["steps"])
    seed = int(common["seed"])

    xs = list(range(len(runs)))
    x_labels = [_short_case_model_label(r) for r in runs]
    allocs = [float(r["peak_allocated_gib"]) for r in runs]
    walls = [float(r["wall_s"]) for r in runs]
    trunks_min = [float(r["trunk_s"]) / 60.0 for r in runs]
    diffs_min = [float(r["diffusion_s"]) / 60.0 for r in runs]
    confs_min = [float(r["confidence_s"]) / 60.0 for r in runs]
    tags = [str(r["provenance_tag"]) for r in runs]

    split_x: float | None = None
    for idx in range(1, len(tags)):
        if tags[idx] != tags[idx - 1]:
            split_x = idx - 0.5
            break

    print(f"[{STEM_E2E}] ceiling={ceiling_gib:.1f} GiB, runs={len(runs)}")
    for r in runs:
        print(
            f"  {r['run_id']:15s} {r['provenance_tag']:8s} ({r['hostname']} {r['pci_bus_id'][-7:]}) | "
            f"alloc={r['peak_allocated_gib']:.2f} ({_fmt_num(float(r['peak_allocated_gib']), 1)}) GiB | "
            f"wall={r['wall_s']:.1f} s ({_fmt_num(float(r['wall_s']) / 60.0, 1)}m; "
            f"trunk={r['trunk_s']:.1f}, diff={r['diffusion_s']:.1f}, conf={r['confidence_s']:.1f})"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.2, 5.5))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.695, bottom=0.145, wspace=0.22)

    col_ring = fs.PALETTE["blue_main"]
    col_bfly = fs.PALETTE["blue_secondary"]
    col_ceiling = fs.PALETTE["red_strong"]
    col_gray = fs.PALETTE["gray"]

    # ------------------------------------------------------------------
    # Panel (a): Peak GPU VRAM (allocated peak bars only)
    # ------------------------------------------------------------------
    bar_w = 0.54
    bar_colors = [col_ring if r["pure_cs"] else col_bfly for r in runs]
    ax0.bar(xs, allocs, width=bar_w, color=bar_colors, edgecolor="black", linewidth=1.6, zorder=3)

    for i, alloc in enumerate(allocs):
        ax0.text(
            xs[i],
            alloc + 2.0,
            _fmt_num(alloc, 1),
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )

    ax0.axhline(ceiling_gib, color=col_ceiling, linestyle="--", linewidth=2.0, zorder=2)
    ax0.text(
        -0.46,
        ceiling_gib + 2.2,
        f"{ceiling_gib:.0f} GB HBM",
        ha="left",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
        color=col_ceiling,
        zorder=5,
    )

    if split_x is not None:
        ax0.plot([split_x, split_x], [0.0, ceiling_gib], color=col_gray, linestyle=":", linewidth=1.6, zorder=2)
        left_cx = (split_x - 0.5) / 2.0
        right_cx = (split_x + len(runs) - 0.5) / 2.0
        left_run = runs[0]
        right_run = runs[-1]
        ax0.text(
            left_cx,
            66.0,
            f"Ring-Window ({left_run['hostname']})",
            ha="center",
            va="center",
            fontsize=11.0,
            fontweight="bold",
            color=col_ring,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=5,
        )
        ax0.text(
            right_cx,
            66.0,
            f"{right_run['provenance_tag']}\n({right_run['hostname']})",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=col_bfly,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
            zorder=5,
        )

    y_top_a = max(ceiling_gib * 1.15, max(allocs) * 1.30)
    ax0.set_xlim(-0.55, len(runs) - 0.45)
    ax0.set_ylim(0.0, y_top_a)
    ax0.spines["left"].set_bounds(0.0, ceiling_gib)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(x_labels, fontsize=12.5)
    ax0.set_yticks([0, 20, 40, 60, 80])
    ax0.set_ylabel("Peak GPU VRAM (GiB)", fontsize=14.0, y=(ceiling_gib * 0.5) / y_top_a)
    ax0.set_title("(a) Peak GPU VRAM (GiB)", loc="left", fontsize=14.5, fontweight="bold", pad=26)
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=col_ring, edgecolor="black", linewidth=1.4, label="Ring-Window (alloc)"),
        Patch(facecolor=col_bfly, edgecolor="black", linewidth=1.4, label="Cyclic FFT/DFT (alloc)"),
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=10.8,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    # ------------------------------------------------------------------
    # Panel (b): Stacked phase runtime (trunk / diffusion / confidence)
    # ------------------------------------------------------------------
    col_trunk = fs.PHASE["trunk"]
    col_diff = fs.PHASE["diffusion"]
    col_conf = fs.PHASE["confidence"]

    diff_bottoms = trunks_min
    conf_bottoms = [t + d for t, d in zip(trunks_min, diffs_min)]
    totals_min = [t + d + c for t, d, c in zip(trunks_min, diffs_min, confs_min)]

    ax1.bar(xs, trunks_min, width=bar_w, color=col_trunk, edgecolor="black", linewidth=1.6, zorder=3)
    ax1.bar(xs, diffs_min, bottom=diff_bottoms, width=bar_w, color=col_diff, edgecolor="black", linewidth=1.6, zorder=3)
    ax1.bar(xs, confs_min, bottom=conf_bottoms, width=bar_w, color=col_conf, edgecolor="black", linewidth=1.6, zorder=3)

    max_min = max(totals_min)
    tick_step = 30.0 if max_min >= 90.0 else 10.0
    top_tick = _nice_top_tick(max_min + tick_step * 0.45, tick_step)
    y_top_b = max(top_tick * 1.04, max_min * 1.18)

    for i, (tot_m, wall_s) in enumerate(zip(totals_min, walls)):
        ax1.text(
            xs[i],
            tot_m + y_top_b * 0.024,
            f"{_fmt_num(wall_s / 60.0, 1)}m",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )

    if split_x is not None:
        ax1.plot([split_x, split_x], [0.0, top_tick], color=col_gray, linestyle=":", linewidth=1.6, zorder=2)

    yticks_b = [int(v) for v in range(0, int(top_tick) + 1, int(tick_step))]
    ax1.set_xlim(-0.55, len(runs) - 0.45)
    ax1.set_ylim(0.0, y_top_b)
    ax1.spines["left"].set_bounds(0.0, float(yticks_b[-1]))
    ax1.set_xticks(xs)
    ax1.set_xticklabels(x_labels, fontsize=12.5)
    ax1.set_yticks(yticks_b)
    ax1.set_ylabel("Wall time (min)", fontsize=14.0, y=(yticks_b[-1] * 0.5) / y_top_b)
    ax1.set_title("(b) Phase runtime (min)", loc="left", fontsize=14.5, fontweight="bold", pad=26)
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=col_trunk, edgecolor="black", linewidth=1.4, label="Trunk"),
        Patch(facecolor=col_diff, edgecolor="black", linewidth=1.4, label="Diffusion"),
        Patch(facecolor=col_conf, edgecolor="black", linewidth=1.4, label="Confidence"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=3,
        fontsize=10.8,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    subtitle = f"H100 {ceiling_gib:.0f} GB. {samples} samples, {steps} steps, seed {seed}."
    fs.header(fig, TITLES[STEM_E2E], subtitle)
    return fs.save(fig, out_dir, STEM_E2E)


def plot_ooc_pcie_proof(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render Figure 2: 16k M=2 out-of-core TriMul PCIe, memory, and wall time proof."""
    ooc = doc["ooc_pcie_16k_m2"]
    ring = ooc["ring_window_ooc"]
    dense = ooc["dense_ooc"]
    shape = ooc["shape"]
    trials = int(ooc["trials"])

    ring_h2d = float(ring["hardware_h2d_gib"])
    ring_d2h = float(ring["hardware_d2h_gib"])
    ring_tot = float(ring["hardware_total_pcie_gib"])
    dense_h2d = float(dense["hardware_h2d_gib"])
    dense_d2h = float(dense["hardware_d2h_gib"])
    dense_tot = float(dense["hardware_total_pcie_gib"])

    ring_host = float(ring["peak_pinned_host_gib"])
    dense_host = float(dense["peak_pinned_host_gib"])
    ring_gpu = float(ring["peak_gpu_alloc_gib"])
    dense_gpu = float(dense["peak_gpu_alloc_gib"])
    ring_wall = float(ring["wall_s"])
    dense_wall = float(dense["wall_s"])

    pcie_ratio = dense_tot / ring_tot
    host_ratio = dense_host / ring_host
    gpu_ratio = dense_gpu / ring_gpu
    speed_ratio = dense_wall / ring_wall

    print(
        f"[{STEM_OOC}] N={shape['n_tokens']} M={shape['m_copies']} L={shape['unit_len']} "
        f"trials={trials} ({ooc['hostname']} {ooc['pci_bus_id'][-7:]})"
    )
    print(
        f"  PCIe GiB | Ring={ring_tot:.1f} (H2D={ring_h2d:.1f}, D2H={ring_d2h:.1f}) vs "
        f"Dense={dense_tot:.1f} (H2D={dense_h2d:.1f}, D2H={dense_d2h:.1f}) -> {pcie_ratio:.2f}x less"
    )
    print(
        f"  Host GiB | Ring={ring_host:.1f} vs Dense={dense_host:.1f} -> {host_ratio:.2f}x less | "
        f"GPU Alloc GiB | Ring={ring_gpu:.2f} vs Dense={dense_gpu:.2f} -> {gpu_ratio:.2f}x less"
    )
    print(
        f"  Wall s   | Ring={ring_wall:.2f} vs Dense={dense_wall:.2f} -> {speed_ratio:.2f}x as fast (n={trials})"
    )

    fs.apply("compact")
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14.4, 5.3))
    fig.subplots_adjust(left=0.066, right=0.985, top=0.690, bottom=0.155, wspace=0.29)

    col_ring = fs.PALETTE["blue_main"]
    col_dense = fs.PALETTE["red_strong"]
    col_ring_d2h = fs.tint(col_ring, 0.40)
    col_dense_d2h = fs.tint(col_dense, 0.40)
    col_gray = fs.PALETTE["gray"]

    ring_ta = int(round(float(ring["t_a_sweeps"])))
    dense_ta = float(dense["t_a_sweeps"])
    dense_ta_lbl = f"{int(round(dense_ta))}" if abs(dense_ta - round(dense_ta)) < 1e-6 else f"{dense_ta:.1f}"
    method_labels = [
        f"Ring-Window\n(T_A = {ring_ta})",
        f"Dense Tiles\n(T_A = {dense_ta_lbl})",
    ]

    # ------------------------------------------------------------------
    # Panel (a): Measured PCIe traffic (H2D + D2H stacked)
    # ------------------------------------------------------------------
    xs2 = [0, 1]
    bar_w = 0.50
    ax0.bar(xs2, [ring_h2d, dense_h2d], width=bar_w, color=[col_ring, col_dense], edgecolor="black", linewidth=1.6, zorder=3)
    ax0.bar(
        xs2,
        [ring_d2h, dense_d2h],
        bottom=[ring_h2d, dense_h2d],
        width=bar_w,
        color=[col_ring_d2h, col_dense_d2h],
        edgecolor="black",
        linewidth=1.6,
        hatch="///",
        zorder=3,
    )

    hatch_bbox = {"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}
    ax0.text(0, ring_h2d * 0.5, f"{ring_h2d:.0f}\nH2D", ha="center", va="center", fontsize=10.5, fontweight="bold", color="white", zorder=5)
    ax0.text(0, ring_h2d + ring_d2h * 0.5, f"{ring_d2h:.0f}\nD2H", ha="center", va="center", fontsize=10.2, fontweight="bold", color=fs.INK, bbox=hatch_bbox, zorder=5)
    ax0.text(1, dense_h2d * 0.5, f"{dense_h2d:.0f}\nH2D", ha="center", va="center", fontsize=10.5, fontweight="bold", color="white", zorder=5)
    ax0.text(1, dense_h2d + dense_d2h * 0.5, f"{dense_d2h:.0f}\nD2H", ha="center", va="center", fontsize=10.2, fontweight="bold", color=fs.INK, bbox=hatch_bbox, zorder=5)

    max_pcie = max(ring_tot, dense_tot)
    top_tick_a = _nice_top_tick(max_pcie + 45.0, 100.0)
    y_top_a = max(top_tick_a * 1.12, max_pcie * 1.24)

    ax0.text(0, ring_tot + y_top_a * 0.022, f"{ring_tot:.0f} GiB", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=fs.INK, zorder=5)
    ax0.text(1, dense_tot + y_top_a * 0.022, f"{dense_tot:.0f} GiB", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=fs.INK, zorder=5)

    ax0.plot([0.0, 0.75], [dense_tot, dense_tot], color=col_gray, linestyle="--", linewidth=1.3, zorder=2)
    ax0.text(
        0.0,
        dense_tot + y_top_a * 0.032,
        f"{pcie_ratio:.2f}× less",
        ha="center",
        va="bottom",
        fontsize=12.0,
        fontweight="bold",
        color=col_ring,
        zorder=5,
    )

    yticks_a = list(range(0, int(top_tick_a) + 1, 100))
    ax0.set_xlim(-0.52, 1.52)
    ax0.set_ylim(0.0, y_top_a)
    ax0.spines["left"].set_bounds(0.0, float(yticks_a[-1]))
    ax0.set_xticks(xs2)
    ax0.set_xticklabels(method_labels, fontsize=11.5)
    ax0.set_yticks(yticks_a)
    ax0.set_ylabel("PCIe traffic (GiB)", fontsize=13.5, y=(yticks_a[-1] * 0.5) / y_top_a)
    ax0.set_title("(a) PCIe traffic", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=col_gray, edgecolor="black", linewidth=1.3, label="H2D"),
        Patch(facecolor=fs.tint(col_gray, 0.35), edgecolor="black", linewidth=1.3, hatch="///", label="D2H"),
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=10.8,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.35,
    )

    # ------------------------------------------------------------------
    # Panel (b): Memory footprint (Pinned Host RAM & GPU Peak Allocated)
    # ------------------------------------------------------------------
    grp_w = 0.34
    grp_off = 0.185
    ax1.bar([x - grp_off for x in xs2], [ring_host, ring_gpu], width=grp_w, color=col_ring, edgecolor="black", linewidth=1.6, zorder=3)
    ax1.bar([x + grp_off for x in xs2], [dense_host, dense_gpu], width=grp_w, color=col_dense, edgecolor="black", linewidth=1.6, zorder=3)

    max_mem = max(ring_host, dense_host, ring_gpu, dense_gpu)
    top_tick_b = _nice_top_tick(max_mem, 32.0)
    y_top_b = max(top_tick_b * 1.32, max_mem * 1.32)

    ax1.text(-grp_off, ring_host + y_top_b * 0.018, _fmt_num(ring_host, 0), ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)
    ax1.text(+grp_off, dense_host + y_top_b * 0.018, _fmt_num(dense_host, 0), ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)
    ax1.text(1 - grp_off, ring_gpu + y_top_b * 0.018, _fmt_num(ring_gpu, 1), ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)
    ax1.text(1 + grp_off, dense_gpu + y_top_b * 0.018, _fmt_num(dense_gpu, 1), ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)

    ax1.text(0.0, max(ring_host, dense_host) + y_top_b * 0.095, f"{host_ratio:.2f}× less", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=col_ring, zorder=5)
    ax1.text(1.0, max(ring_gpu, dense_gpu) + y_top_b * 0.095, f"{gpu_ratio:.2f}× less", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=col_ring, zorder=5)

    yticks_b = list(range(0, int(top_tick_b) + 1, 32))
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(0.0, y_top_b)
    ax1.spines["left"].set_bounds(0.0, float(yticks_b[-1]))
    ax1.set_xticks(xs2)
    ax1.set_xticklabels(["Host RAM", "GPU Alloc"], fontsize=12.0)
    ax1.set_yticks(yticks_b)
    ax1.set_ylabel("Peak memory (GiB)", fontsize=13.5, y=(yticks_b[-1] * 0.5) / y_top_b)
    ax1.set_title("(b) Memory footprint", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=col_ring, edgecolor="black", linewidth=1.3, label="Ring-Window OOC"),
        Patch(facecolor=col_dense, edgecolor="black", linewidth=1.3, label="Dense Tiles"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.05, 0.99),
        ncol=2,
        fontsize=10.4,
        frameon=False,
        columnspacing=0.85,
        handletextpad=0.35,
    )

    # ------------------------------------------------------------------
    # Panel (c): Single-shot wall time (s)
    # ------------------------------------------------------------------
    ax2.bar(xs2, [ring_wall, dense_wall], width=bar_w, color=[col_ring, col_dense], edgecolor="black", linewidth=1.6, zorder=3)

    max_wall = max(ring_wall, dense_wall)
    top_tick_c = _nice_top_tick(max_wall + 1.5, 2.0)
    y_top_c = max(top_tick_c * 1.04, max_wall * 1.24)

    ax2.text(0, ring_wall + y_top_c * 0.022, f"{ring_wall:.2f} s", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=fs.INK, zorder=5)
    ax2.text(1, dense_wall + y_top_c * 0.022, f"{dense_wall:.2f} s", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=fs.INK, zorder=5)

    ax2.plot([0.0, 0.75], [dense_wall, dense_wall], color=col_gray, linestyle="--", linewidth=1.3, zorder=2)
    ax2.text(
        0.0,
        dense_wall + y_top_c * 0.035,
        f"{speed_ratio:.2f}× as fast",
        ha="center",
        va="bottom",
        fontsize=12.0,
        fontweight="bold",
        color=col_ring,
        zorder=5,
    )

    yticks_c = list(range(0, int(top_tick_c) + 1, 2))
    ax2.set_xlim(-0.52, 1.52)
    ax2.set_ylim(0.0, y_top_c)
    ax2.spines["left"].set_bounds(0.0, float(yticks_c[-1]))
    ax2.set_xticks(xs2)
    ax2.set_xticklabels(method_labels, fontsize=11.5)
    ax2.set_yticks(yticks_c)
    ax2.set_ylabel("Wall time (s)", fontsize=13.5, y=(yticks_c[-1] * 0.5) / y_top_c)
    ax2.set_title(f"(c) Wall time (n = {trials})", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax2, axis="y")

    ceiling_gib = float(doc["hardware_summary"]["gpu_vram_ceiling_gib"])
    size_k = int(round(int(shape["n_tokens"]) / 1024))
    subtitle = (
        f"H100 {ceiling_gib:.0f} GB ({ooc['hostname']}). "
        f"{size_k}k M = {shape['m_copies']} BF16 {shape['direction']} TriMul, n = {trials}."
    )
    fs.header(fig, TITLES[STEM_OOC], subtitle)
    return fs.save(fig, out_dir, STEM_OOC)


def plot_hoststack_overlap(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render Figure 3: HostStack L_orb persistent VRAM and paired diffusion step time."""
    p1 = doc["host_l_orb_overlap"]
    mem = p1["persistent_l_orb_memory"]
    models = list(p1["models"])
    if not models:
        raise ValueError("host_l_orb_overlap.models is empty")

    gpu_l_orb_gib = float(mem["logical_l_orb_gib"])
    host_buf_gib = float(mem["gpu_slice_buffers_gib"])
    pinned_after = int(mem["active_pinned_bytes_after"])
    red_gib = gpu_l_orb_gib - host_buf_gib
    red_pct = -100.0 * red_gib / gpu_l_orb_gib if gpu_l_orb_gib > 0 else 0.0

    model_labels = [str(m["model_label"]) for m in models]
    gpu_meds = [float(m["step_timing_gpu_res"]["median_ms"]) for m in models]
    gpu_mins = [float(m["step_timing_gpu_res"]["min_ms"]) for m in models]
    gpu_maxs = [float(m["step_timing_gpu_res"]["max_ms"]) for m in models]
    host_meds = [float(m["step_timing_host_stack"]["median_ms"]) for m in models]
    host_mins = [float(m["step_timing_host_stack"]["min_ms"]) for m in models]
    host_maxs = [float(m["step_timing_host_stack"]["max_ms"]) for m in models]
    overheads_ms = [h - g for g, h in zip(gpu_meds, host_meds)]
    overheads_pct = [100.0 * (h - g) / g for g, h in zip(gpu_meds, host_meds)]
    repeats = int(p1["repeats"])

    print(
        f"[{STEM_HOSTSTACK}] case={p1['case']} ({p1['hostname']} {p1['pci_bus_id'][-7:]}) "
        f"repeats={repeats} | L_orb GPU-Res={gpu_l_orb_gib:.4f} GiB vs HostStack={host_buf_gib:.4f} GiB "
        f"({_fmt_num(red_pct, 1)}%, -{red_gib:.4f} GiB, pinned_after={pinned_after} B)"
    )
    for m, gm, hm, ov_ms, ov_pct in zip(models, gpu_meds, host_meds, overheads_ms, overheads_pct):
        ot = m["overlap_telemetry"]
        print(
            f"  {m['model_label']:8s} | GPU-Res={_fmt_num(gm, 2)} ({_fmt_num(gm, 0)}) ms vs "
            f"HostStack={_fmt_num(hm, 2)} ({_fmt_num(hm, 0)}) ms (+{_fmt_num(ov_ms, 2)} ms, +{_fmt_num(ov_pct, 1)}%) | "
            f"overlap={ot['overlap_pct']:.2f}% h2d={ot['achieved_h2d_gib_per_s']:.2f} GiB/s "
            f"max_abs={m['parity']['max_abs']:.1f}"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.6, 5.3))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.695, bottom=0.140, wspace=0.25)

    col_gpu = fs.PALETTE["red_strong"]
    col_host = fs.PALETTE["blue_main"]
    col_gray = fs.PALETTE["gray"]

    # ------------------------------------------------------------------
    # Panel (a): Persistent L_orb GPU resident VRAM
    # ------------------------------------------------------------------
    xs_a = [0, 1]
    bar_w_a = 0.48
    ax0.bar(
        xs_a,
        [gpu_l_orb_gib, host_buf_gib],
        width=bar_w_a,
        color=[col_gpu, col_host],
        edgecolor="black",
        linewidth=1.6,
        zorder=3,
    )

    max_vram = max(gpu_l_orb_gib, host_buf_gib)
    top_tick_a = _nice_top_tick(max_vram + 1.2, 2.0)
    y_top_a = max(top_tick_a * 1.04, max_vram * 1.26)

    ax0.text(0, gpu_l_orb_gib + y_top_a * 0.025, f"{_fmt_num(gpu_l_orb_gib, 2)} GiB", ha="center", va="bottom", fontsize=12.0, fontweight="bold", color=fs.INK, zorder=5)
    ax0.text(1, host_buf_gib + y_top_a * 0.025, f"{_fmt_num(host_buf_gib, 2)} GiB", ha="center", va="bottom", fontsize=12.0, fontweight="bold", color=fs.INK, zorder=5)

    ax0.plot([0.24, 1.08], [gpu_l_orb_gib, gpu_l_orb_gib], color=col_gray, linestyle="--", linewidth=1.4, zorder=2)
    arrow_bot = host_buf_gib + y_top_a * 0.14
    if gpu_l_orb_gib > arrow_bot + 1.0:
        ax0.annotate(
            "",
            xy=(1.0, arrow_bot),
            xytext=(1.0, gpu_l_orb_gib),
            arrowprops={"arrowstyle": "-|>", "color": col_host, "lw": 2.2, "mutation_scale": 16},
            zorder=4,
        )
    mid_y = (gpu_l_orb_gib + arrow_bot) * 0.52
    ax0.text(
        1.07,
        mid_y,
        f"{_fmt_num(red_pct, 1)}%",
        ha="left",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color=col_host,
        zorder=6,
    )

    yticks_a = list(range(0, int(top_tick_a) + 1, 2))
    ax0.set_xlim(-0.52, 1.58)
    ax0.set_ylim(0.0, y_top_a)
    ax0.spines["left"].set_bounds(0.0, float(yticks_a[-1]))
    ax0.set_xticks(xs_a)
    ax0.set_xticklabels(["GPU-Res", "HostStack"], fontsize=12.5)
    ax0.set_yticks(yticks_a)
    ax0.set_ylabel("Persistent L_orb VRAM (GiB)", fontsize=13.5, y=(yticks_a[-1] * 0.5) / y_top_a)
    ax0.set_title("(a) Persistent L_orb VRAM (GiB)", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax0, axis="y")

    # ------------------------------------------------------------------
    # Panel (b): Paired diffusion step time (AF3 & Boltz-2)
    # ------------------------------------------------------------------
    xs_b = list(range(len(models)))
    grp_w = 0.34
    grp_off = 0.185

    ax1.bar([x - grp_off for x in xs_b], gpu_meds, width=grp_w, color=col_gpu, edgecolor="black", linewidth=1.6, zorder=3)
    ax1.bar([x + grp_off for x in xs_b], host_meds, width=grp_w, color=col_host, edgecolor="black", linewidth=1.6, zorder=3)

    gpu_yerr = [
        [max(0.0, med - mn) for med, mn in zip(gpu_meds, gpu_mins)],
        [max(0.0, mx - med) for med, mx in zip(gpu_meds, gpu_maxs)],
    ]
    host_yerr = [
        [max(0.0, med - mn) for med, mn in zip(host_meds, host_mins)],
        [max(0.0, mx - med) for med, mx in zip(host_meds, host_maxs)],
    ]
    ax1.errorbar(
        [x - grp_off for x in xs_b],
        gpu_meds,
        yerr=gpu_yerr,
        fmt="none",
        ecolor="black",
        elinewidth=1.6,
        capsize=4.5,
        capthick=1.6,
        zorder=5,
    )
    ax1.errorbar(
        [x + grp_off for x in xs_b],
        host_meds,
        yerr=host_yerr,
        fmt="none",
        ecolor="black",
        elinewidth=1.6,
        capsize=4.5,
        capthick=1.6,
        zorder=5,
    )

    max_lat = max(gpu_maxs + host_maxs)
    top_tick_b = _nice_top_tick(max_lat + 140.0, 200.0)
    y_top_b = max(top_tick_b * 1.06, max_lat * 1.24)

    for i in xs_b:
        ax1.text(
            i - grp_off,
            gpu_maxs[i] + y_top_b * 0.020,
            _fmt_num(gpu_meds[i], 0),
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )
        ax1.text(
            i + grp_off,
            host_maxs[i] + y_top_b * 0.020,
            _fmt_num(host_meds[i], 0),
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )
        pair_top = max(gpu_maxs[i], host_maxs[i])
        ax1.text(
            i,
            pair_top + y_top_b * 0.092,
            f"+{_fmt_num(overheads_pct[i], 1)}%",
            ha="center",
            va="bottom",
            fontsize=12.0,
            fontweight="bold",
            color=col_host,
            zorder=5,
        )

    yticks_b = list(range(0, int(top_tick_b) + 1, 200))
    ax1.set_xlim(-0.55, len(models) - 0.45)
    ax1.set_ylim(0.0, y_top_b)
    ax1.spines["left"].set_bounds(0.0, float(yticks_b[-1]))
    ax1.set_xticks(xs_b)
    ax1.set_xticklabels(model_labels, fontsize=12.5)
    ax1.set_yticks(yticks_b)
    ax1.set_ylabel("Step time (ms)", fontsize=13.5, y=(yticks_b[-1] * 0.5) / y_top_b)
    ax1.set_title("(b) Diffusion step time (ms)", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax1, axis="y")

    handles_shared = [
        Patch(facecolor=col_gpu, edgecolor="black", linewidth=1.4, label="GPU-Resident"),
        Patch(facecolor=col_host, edgecolor="black", linewidth=1.4, label="HostStack"),
    ]
    ax1.legend(
        handles=handles_shared,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=11.0,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    ceiling_gib = float(doc["hardware_summary"]["gpu_vram_ceiling_gib"])
    subtitle = (
        f"H100 {ceiling_gib:.0f} GB ({p1['hostname']}). "
        f"{p1['case']}, {p1['samples']} samples, CuTe BF16, n = {repeats} paired repeats."
    )
    fs.header(fig, TITLES[STEM_HOSTSTACK], subtitle)
    return fs.save(fig, out_dir, STEM_HOSTSTACK)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    """Load all rows from an audited benchmark CSV file."""
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _opt_float(row: dict[str, str], key: str) -> float | None:
    raw = str(row.get(key, "")).strip()
    return float(raw) if raw else None


def _median_minmax(vals: list[float]) -> tuple[float, float, float]:
    return (float(statistics.median(vals)), float(min(vals)), float(max(vals)))


def _summarize_official(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Group official AF3 rows by target and compute n-seed median [min, max] or OOM status."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["target"], []).append(row)

    out: dict[str, dict[str, Any]] = {}
    for target, trows in grouped.items():
        fit_rows = [r for r in trows if r.get("status") == "fit"]
        if not fit_rows:
            statuses = {r.get("status", "") for r in trows}
            out[target] = {
                "status": "oom" if "oom" in statuses else next(iter(statuses), "unknown"),
                "n_seeds": len(trows),
            }
            continue
        xla_vals = [v for r in fit_rows if (v := _opt_float(r, "xla_peak_in_use_gib")) is not None]
        cold_vals = [v for r in fit_rows if (v := _opt_float(r, "cold_s")) is not None]
        tm_vals = [v for r in fit_rows if (v := _opt_float(r, "tm_score")) is not None]
        lddt_vals = [v for r in fit_rows if (v := _opt_float(r, "lddt")) is not None]
        clash_vals = [v for r in fit_rows if (v := _opt_float(r, "clashes_top")) is not None]
        bond_vals = [v for r in fit_rows if (v := _opt_float(r, "bond_outliers_top")) is not None]
        out[target] = {
            "status": "fit",
            "n_seeds": len(fit_rows),
            "xla_peak_in_use_gib": _median_minmax(xla_vals),
            "cold_s": _median_minmax(cold_vals),
            "tm_score": _median_minmax(tm_vals),
            "lddt": _median_minmax(lddt_vals),
            "clashes_top": _median_minmax(clash_vals),
            "bond_outliers_top": _median_minmax(bond_vals),
        }
    return out


def _summarize_vf(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Group VirtualFold CSV rows by ``(arm, case)`` and compute n-seed median [min, max]."""
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row["arm"], row["case"]), []).append(row)

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for key, grows in grouped.items():
        fit_rows = [r for r in grows if r.get("status", "fit") == "fit"]
        if not fit_rows:
            statuses = {r.get("status", "") for r in grows}
            out[key] = {
                "status": "oom" if "oom" in statuses else next(iter(statuses), "unknown"),
                "n_seeds": len(grows),
            }
            continue

        def _vals(primary: str, fallback: str | None = None) -> list[float]:
            collected: list[float] = []
            for r in fit_rows:
                v = _opt_float(r, primary)
                if v is None and fallback is not None:
                    v = _opt_float(r, fallback)
                if v is not None:
                    collected.append(v)
            return collected

        bond_vals = _vals("bond_outliers_top")
        ost_bad_vals = _vals("ost_model_bad_bonds")
        out[key] = {
            "status": "fit",
            "n_seeds": len(fit_rows),
            "cold_s": _median_minmax(_vals("cold_s")),
            "trunk_s": _median_minmax(_vals("trunk_s")),
            "diffusion_s": _median_minmax(_vals("diffusion_s")),
            "heads_s": _median_minmax(_vals("heads_s")),
            "peak_allocated_gib": _median_minmax(_vals("peak_allocated_gib")),
            "tm_score": _median_minmax(_vals("tm_score", "ost_tm_score")),
            "lddt": _median_minmax(_vals("lddt", "ost_bb_lddt")),
            "clashes_top": _median_minmax(_vals("clashes_top")),
            "bond_outliers_top": _median_minmax(bond_vals),
            "zero_bond_seeds": sum(1 for v in bond_vals if int(round(v)) == 0),
            "n_bond_seeds": len(bond_vals),
            "ost_model_bad_bonds": _median_minmax(ost_bad_vals) if ost_bad_vals else None,
        }
    return out


def _get_proof_run(doc: dict[str, Any], run_id: str) -> dict[str, Any]:
    for run in doc["e2e_h100"]["runs"]:
        if run["run_id"] == run_id:
            return run
    raise ValueError(f"missing run_id {run_id!r} in proofs JSON")


def _draw_nonfit_marker(
    ax,
    x: float,
    y_marker: float,
    y_text: float,
    status: str = "oom",
    *,
    vertical: bool = False,
    fontsize: float = 9.5,
) -> None:
    is_skip = status == "skipped_after_oom"
    color = fs.PALETTE["gray"] if is_skip else fs.PALETTE["red_strong"]
    marker = "o" if is_skip else "X"
    label = "Skip" if is_skip else "OOM"
    if is_skip:
        ax.scatter([x], [y_marker], marker=marker, s=60, facecolors="white", edgecolors=color, linewidths=1.8, zorder=5)
    else:
        ax.scatter([x], [y_marker], marker=marker, s=95, color=color, zorder=5)
    ax.text(
        x,
        y_text,
        label,
        ha="center",
        va="bottom",
        rotation=90 if vertical else 0,
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        zorder=5,
    )


def plot_e2e_memory(
    proofs_doc: dict[str, Any],
    official_rows: list[dict[str, str]],
    force_ooc_fast_rows: list[dict[str, str]],
    ooc_16k_fast_rows: list[dict[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Render Figure 4: Single-panel AF3 H100 peak GPU memory (Official AF3 vs. Ours)."""
    hw = proofs_doc["hardware_summary"]
    ceiling_gib = float(hw["gpu_vram_ceiling_gib"])
    common = proofs_doc["e2e_h100"]["common_settings"]
    samples = int(common["samples"])
    steps = int(common["steps"])

    off = _summarize_official(official_rows)
    ours = _summarize_vf(force_ooc_fast_rows + ooc_16k_fast_rows)
    arm = "virtualfold_bf16_force_ooc"

    cases = ("2k_30gd", "4k_10fd", "8k_8vb4", "16k_8wht")
    case_labels = ["2k", "4k", "8k", "16k"]
    off_n = int(off["4k_10fd"]["n_seeds"])
    ours_n = int(ours[(arm, "4k_10fd")]["n_seeds"])

    off_vals = [off[c]["xla_peak_in_use_gib"][0] if off[c]["status"] == "fit" else None for c in cases]
    ours_vals = [ours[(arm, c)]["peak_allocated_gib"][0] for c in cases]

    print(f"[{STEM_E2E_MEMORY}] ceiling={ceiling_gib:.0f} GiB | Official(fuse1 n={off_n}) vs Ours(fuse1 n={ours_n})")
    for c, lbl, ov, uv in zip(cases, case_labels, off_vals, ours_vals):
        ov_str = f"{ov:.2f} ({_fmt_num(ov, 1)})" if ov is not None else ("SKIP" if off[c]["status"] == "skipped_after_oom" else "OOM")
        print(f"  AF3 {lbl:3s} | Official_XLA={ov_str} | Ours_alloc={uv:.2f} ({_fmt_num(uv, 1)})")

    fs.apply("compact")
    fig, ax0 = plt.subplots(1, 1, figsize=(11.8, 5.2))
    fig.subplots_adjust(left=0.085, right=0.978, top=0.725, bottom=0.140)

    col_off = fs.PALETTE["red_strong"]
    col_ours = fs.PALETTE["blue_main"]

    xs = [0.0, 1.0, 2.0, 3.0]
    w = 0.34
    slot_off = 0.185

    off_fit = [(x - slot_off, v) for x, v in zip(xs, off_vals) if v is not None]
    ax0.bar(
        [x for x, _ in off_fit],
        [v for _, v in off_fit],
        width=w,
        color=col_off,
        edgecolor="black",
        linewidth=1.5,
        hatch="///",
        zorder=3,
    )
    ax0.bar(
        [x + slot_off for x in xs],
        ours_vals,
        width=w,
        color=col_ours,
        edgecolor="black",
        linewidth=1.5,
        zorder=3,
    )

    for x, v in off_fit:
        ax0.text(x, v + 1.6, _fmt_num(v, 1), ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)
    for x, v in zip(xs, ours_vals):
        ax0.text(x + slot_off, v + 1.6, _fmt_num(v, 1), ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)

    for x, c, v in zip(xs, cases, off_vals):
        if v is None:
            _draw_nonfit_marker(ax0, x - slot_off, 3.6, 8.2, off[c]["status"], vertical=False, fontsize=10.0)

    ax0.axhline(ceiling_gib, color=col_off, linestyle="--", linewidth=1.9, zorder=2)
    ax0.text(-0.48, ceiling_gib + 2.0, f"{ceiling_gib:.0f} GiB (H100)", ha="left", va="bottom", fontsize=10.8, fontweight="bold", color=col_off, zorder=5)

    max_val = max([v for v in off_vals if v is not None] + ours_vals)
    y_top = max(ceiling_gib * 1.15, max_val * 1.25)
    ax0.set_xlim(-0.52, 3.52)
    ax0.set_ylim(0.0, y_top)
    ax0.spines["left"].set_bounds(0.0, ceiling_gib)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(case_labels, fontsize=12.5)
    ax0.set_yticks([0, 20, 40, 60, 80])
    ax0.set_ylabel("Peak GPU memory (GiB)", fontsize=14.0, y=(ceiling_gib * 0.5) / y_top)
    fs.light_grid(ax0, axis="y")

    handles = [
        Patch(facecolor=col_off, edgecolor="black", linewidth=1.3, hatch="///", label=f"Official AF3 (XLA in-use, fuse1 n={off_n})"),
        Patch(facecolor=col_ours, edgecolor="black", linewidth=1.3, label=f"Ours (PyTorch alloc, fuse1 n={ours_n})"),
    ]
    ax0.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        ncol=2,
        fontsize=10.4,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.4,
    )

    n_label = f"n={ours_n}" if off_n == ours_n else f"n={off_n}/{ours_n}"
    subtitle = (
        f"H100 {ceiling_gib:.0f} GB (fuse1 27:00.0), AF3 ({samples} samples, {steps} steps, {n_label}). "
        "Official AF3: XLA in-use; Ours: PyTorch alloc. No XLA/PyTorch ratios."
    )
    fs.header(fig, TITLES[STEM_E2E_MEMORY], subtitle)
    return fs.save(fig, out_dir, STEM_E2E_MEMORY)


def plot_e2e_speed(
    proofs_doc: dict[str, Any],
    official_rows: list[dict[str, str]],
    force_ooc_fast_rows: list[dict[str, str]],
    ooc_16k_fast_rows: list[dict[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Render Figure 5: AF3 E2E wall time (same-card fuse1 Official AF3 vs. Ours) and Ours phases."""
    hw = proofs_doc["hardware_summary"]
    ceiling_gib = float(hw["gpu_vram_ceiling_gib"])
    common = proofs_doc["e2e_h100"]["common_settings"]
    samples = int(common["samples"])
    steps = int(common["steps"])

    off = _summarize_official(official_rows)
    ours = _summarize_vf(force_ooc_fast_rows + ooc_16k_fast_rows)
    arm = "virtualfold_bf16_force_ooc"

    cases_all = ("2k_30gd", "4k_10fd", "8k_8vb4", "16k_8wht")
    labels_all = ["2k", "4k", "8k", "16k"]
    off_n = int(off["4k_10fd"]["n_seeds"])
    ours_n = int(ours[(arm, "4k_10fd")]["n_seeds"])

    off_t = [off[c]["cold_s"] if off[c]["status"] == "fit" else None for c in cases_all]
    ours_stats = [ours[(arm, c)] for c in cases_all]
    ours_t = [s["cold_s"] for s in ours_stats]

    ours_phases = []
    for lbl, s in zip(labels_all, ours_stats):
        t_s, d_s, c_s, w_s = s["trunk_s"][0], s["diffusion_s"][0], s["heads_s"][0], s["cold_s"][0]
        p_sum = t_s + d_s + c_s
        ours_phases.append((lbl, 100.0 * t_s / p_sum, 100.0 * d_s / p_sum, 100.0 * c_s / p_sum, w_s))

    print(f"[{STEM_E2E_SPEED}] Official AF3 (fuse1 n={off_n}) vs. Ours (fuse1 n={ours_n}); separate jobs, no cross-job ratios")
    for c, lbl, ot, s, ph in zip(cases_all, labels_all, off_t, ours_stats, ours_phases):
        ut = s["cold_s"]
        if ot is not None:
            ot_s = f"{ot[0]:.2f} [{ot[1]:.2f}, {ot[2]:.2f}] s"
        else:
            ot_s = "SKIP" if off[c]["status"] == "skipped_after_oom" else "OOM"
        print(
            f"  {lbl:3s} | Official(fuse1)={ot_s} | Ours(fuse1)={ut[0]:.2f} [{ut[1]:.2f}, {ut[2]:.2f}] s "
            f"(Trunk={s['trunk_s'][0]:.0f}, Diff={s['diffusion_s'][0]:.0f}, Confidence={s['heads_s'][0]:.0f}"
            f" | share={int(round(ph[1]))}%/{int(round(ph[2]))}%/{int(round(ph[3]))}%)"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.695, bottom=0.140, wspace=0.22)

    col_off = fs.PALETTE["red_strong"]
    col_ours = fs.PALETTE["blue_main"]

    # ------------------------------------------------------------------
    # Panel (a): End-to-end wall time (2k–16k, log scale; separate jobs, no ratios)
    # ------------------------------------------------------------------
    xs_a = [0.0, 1.0, 2.0, 3.0]
    w_a = 0.34
    off_a = 0.185

    ax0.set_yscale("log")
    off_fit_a = [(x - off_a, t) for x, t in zip(xs_a, off_t) if t is not None]
    ax0.bar([x for x, _ in off_fit_a], [t[0] for _, t in off_fit_a], width=w_a, color=col_off, edgecolor="black", linewidth=1.4, zorder=3)
    ax0.bar([x + off_a for x in xs_a], [ut[0] for ut in ours_t], width=w_a, color=col_ours, edgecolor="black", linewidth=1.4, zorder=3)

    for x, t in off_fit_a:
        ax0.errorbar(
            [x],
            [t[0]],
            yerr=[[max(0.0, t[0] - t[1])], [max(0.0, t[2] - t[0])]],
            fmt="none",
            ecolor="black",
            elinewidth=1.4,
            capsize=3.2,
            capthick=1.4,
            zorder=5,
        )
        ax0.text(x, t[2] * 1.11, f"{int(round(t[0])):,}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=fs.INK, zorder=5)

    for x, ut in zip(xs_a, ours_t):
        ax0.errorbar(
            [x + off_a],
            [ut[0]],
            yerr=[[max(0.0, ut[0] - ut[1])], [max(0.0, ut[2] - ut[0])]],
            fmt="none",
            ecolor="black",
            elinewidth=1.4,
            capsize=3.2,
            capthick=1.4,
            zorder=5,
        )
        ax0.text(x + off_a, ut[2] * 1.11, f"{int(round(ut[0])):,}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=fs.INK, zorder=5)

    for x, c, t in zip(xs_a, cases_all, off_t):
        if t is None:
            _draw_nonfit_marker(ax0, x - off_a, 145.0, 195.0, off[c]["status"], vertical=False, fontsize=9.4)

    max_t = max([t[2] for t in off_t if t is not None] + [ut[2] for ut in ours_t])
    y_hi_a = max(17300.0, max_t * 2.5)
    ax0.set_xlim(-0.55, 3.55)
    ax0.set_ylim(100.0, y_hi_a)
    ax0.spines["left"].set_bounds(100.0, 10000.0)
    ax0.set_xticks(xs_a)
    ax0.set_xticklabels(labels_all, fontsize=12.0)
    ax0.set_yticks([100, 300, 1000, 3000, 10000])
    ax0.set_yticklabels(["100", "300", "1k", "3k", "10k"])
    ax0.minorticks_off()
    ax0.set_ylabel("Wall time (s, log scale)", fontsize=13.5)
    ax0.set_title("(a) End-to-end wall time (2k–16k)", loc="left", fontsize=13.5, fontweight="bold", pad=26)
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=col_off, edgecolor="black", linewidth=1.3, label=f"Official AF3 (fuse1, n={off_n})"),
        Patch(facecolor=col_ours, edgecolor="black", linewidth=1.3, label=f"Ours (fuse1, n={ours_n})"),
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=9.8,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    # ------------------------------------------------------------------
    # Panel (b): Unified 100% stacked phase-share breakdown (Ours, 2k–16k)
    # ------------------------------------------------------------------
    px = [0.0, 1.0, 2.0, 3.0]
    p_w = 0.56
    t_pcts = [e[1] for e in ours_phases]
    d_pcts = [e[2] for e in ours_phases]
    c_pcts = [e[3] for e in ours_phases]
    p_walls = [e[4] for e in ours_phases]
    c_bots = [t + d for t, d in zip(t_pcts, d_pcts)]

    ax1.bar(px, t_pcts, width=p_w, color=fs.PHASE["trunk"], edgecolor="black", linewidth=1.4, zorder=3)
    ax1.bar(px, d_pcts, bottom=t_pcts, width=p_w, color=fs.PHASE["diffusion"], edgecolor="black", linewidth=1.4, zorder=3)
    ax1.bar(px, c_pcts, bottom=c_bots, width=p_w, color=fs.PHASE["confidence"], edgecolor="black", linewidth=1.4, zorder=3)

    for x, tp, dp, cp, wall in zip(px, t_pcts, d_pcts, c_pcts, p_walls):
        if tp >= 6.0:
            ax1.text(x, tp * 0.5, f"{int(round(tp))}%", ha="center", va="center", fontsize=10.0 if tp >= 8.0 else 9.0, fontweight="bold", color="white", zorder=5)
        if dp >= 6.0:
            ax1.text(x, tp + dp * 0.5, f"{int(round(dp))}%", ha="center", va="center", fontsize=10.0 if dp >= 8.0 else 9.0, fontweight="bold", color=fs.INK, zorder=5)
        if cp >= 6.0:
            ax1.text(x, tp + dp + cp * 0.5, f"{int(round(cp))}%", ha="center", va="center", fontsize=10.0 if cp >= 8.0 else 9.0, fontweight="bold", color=fs.INK, zorder=5)
        ax1.text(x, 102.0, f"{int(round(wall)):,} s", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.INK, zorder=5)

    y_top_b = 112.0
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0.0, y_top_b)
    ax1.spines["left"].set_bounds(0.0, 100.0)
    ax1.set_xticks(px)
    ax1.set_xticklabels([e[0] for e in ours_phases], fontsize=12.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Phase time share (%)", fontsize=13.5, y=50.0 / y_top_b)
    ax1.set_title("(b) Phase time share: Ours (2k–16k)", loc="left", fontsize=13.5, fontweight="bold", pad=26)
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=fs.PHASE["trunk"], edgecolor="black", linewidth=1.3, label="Trunk"),
        Patch(facecolor=fs.PHASE["diffusion"], edgecolor="black", linewidth=1.3, label="Diffusion"),
        Patch(facecolor=fs.PHASE["confidence"], edgecolor="black", linewidth=1.3, label="Confidence"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=3,
        fontsize=10.2,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.35,
    )

    n_label = f"n={ours_n}" if off_n == ours_n else f"n={off_n}/{ours_n}"
    subtitle = (
        f"H100 {ceiling_gib:.0f} GB (fuse1 27:00.0, separate jobs), "
        f"AF3 ({samples} samples, {steps} steps, {n_label} median [min, max])."
    )
    fs.header(fig, TITLES[STEM_E2E_SPEED], subtitle)
    return fs.save(fig, out_dir, STEM_E2E_SPEED)


def plot_e2e_accuracy(
    proofs_doc: dict[str, Any],
    official_rows: list[dict[str, str]],
    force_ooc_fast_rows: list[dict[str, str]],
    ooc_16k_fast_rows: list[dict[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Render Figure 6: Clean 2-series AF3 accuracy (Official AF3 vs. Ours) across 2k–16k*."""
    ceiling_gib = float(proofs_doc["hardware_summary"]["gpu_vram_ceiling_gib"])
    off = _summarize_official(official_rows)
    ours = _summarize_vf(force_ooc_fast_rows + ooc_16k_fast_rows)
    arm = "virtualfold_bf16_force_ooc"

    cases_all = ("2k_30gd", "4k_10fd", "8k_8vb4", "16k_8wht")
    labels_all = ["2k", "4k", "8k", "16k*"]
    cases_geom = ("2k_30gd", "4k_10fd", "8k_8vb4")
    labels_geom = ["2k", "4k", "8k"]

    off_n = int(off["4k_10fd"]["n_seeds"])
    ours_n = int(ours[(arm, "4k_10fd")]["n_seeds"])
    off_4k_bonds = int(round(off["4k_10fd"]["bond_outliers_top"][0]))

    ours_zero_bonds = sum(int(ours[(arm, c)]["zero_bond_seeds"]) for c in cases_geom)
    ours_tot_geom = sum(int(ours[(arm, c)]["n_bond_seeds"]) for c in cases_geom)
    ours_geom_med_bonds = max(int(round(ours[(arm, c)]["bond_outliers_top"][0])) for c in cases_geom)

    r16 = ours[(arm, "16k_8wht")]
    ours_16k_clashes = int(round(r16["clashes_top"][0]))
    ours_16k_ccp4_bonds = int(round(r16["bond_outliers_top"][0]))
    ost_bad_stats = r16["ost_model_bad_bonds"]
    ours_16k_ost_bonds = int(round(ost_bad_stats[0])) if ost_bad_stats is not None else 0

    print(
        f"[{STEM_E2E_ACCURACY}] AF3 2k-8k (USalign/CCP4) & 16k* (OST) | "
        f"Official(fuse1 n={off_n}) vs Ours(fuse1 n={ours_n}) | Ours 0-bond={ours_zero_bonds}/{ours_tot_geom}"
    )
    for lbl, c in zip(labels_all, cases_all):
        ov = off[c]
        uv = ours[(arm, c)]
        nonfit_lbl = "SKIP" if ov["status"] == "skipped_after_oom" else "OOM"
        otm = f"{ov['tm_score'][0]:.3f} [{ov['tm_score'][1]:.3f}, {ov['tm_score'][2]:.3f}]" if ov["status"] == "fit" else nonfit_lbl
        old = f"{ov['lddt'][0]:.3f} [{ov['lddt'][1]:.3f}, {ov['lddt'][2]:.3f}]" if ov["status"] == "fit" else nonfit_lbl
        utm = f"{uv['tm_score'][0]:.3f} [{uv['tm_score'][1]:.3f}, {uv['tm_score'][2]:.3f}]"
        uld = f"{uv['lddt'][0]:.3f} [{uv['lddt'][1]:.3f}, {uv['lddt'][2]:.3f}]"
        print(f"  {lbl:4s} | Off TM={otm} lDDT={old} | Ours TM={utm} lDDT={uld}")
    for lbl, c in zip(labels_geom, cases_geom):
        ov = off[c]
        uv = ours[(arm, c)]
        oc = f"{int(round(ov['clashes_top'][0]))} [{int(round(ov['clashes_top'][1]))}, {int(round(ov['clashes_top'][2]))}]" if ov["status"] == "fit" else "OOM"
        uc = f"{int(round(uv['clashes_top'][0]))} [{int(round(uv['clashes_top'][1]))}, {int(round(uv['clashes_top'][2]))}]"
        print(f"  {lbl:4s} clashes | Off={oc} | Ours={uc}")
    print(
        f"  16k* geom    | Ours clashes={ours_16k_clashes} ({round(ours_16k_clashes / 1000)}k) | "
        f"CCP4_bonds={ours_16k_ccp4_bonds} | OST_bad_bonds={ours_16k_ost_bonds}"
    )

    fs.apply("compact")
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15.4, 5.4))
    fig.subplots_adjust(left=0.056, right=0.988, top=0.675, bottom=0.130, wspace=0.26)

    col_off = fs.PALETTE["red_strong"]
    col_ours = fs.PALETTE["blue_main"]
    col_gray = fs.PALETTE["gray"]

    xs4 = [0.0, 1.0, 2.0, 3.0]
    w2 = 0.34
    off2 = 0.185

    # Panels (a) TM-score & (b) CA / bb-lDDT across 2k, 4k, 8k, 16k*
    for ax, key, y_lo, y_hi, yticks, ylabel, title in (
        (ax0, "tm_score", 0.0, 1.08, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "TM-score", "(a) TM-score (16k*: OST TM)"),
        (ax1, "lddt", 0.50, 1.06, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "CA / bb lDDT", "(b) lDDT (16k*: OST bb-lDDT)"),
    ):
        off_fit = [(x - off2, off[c][key]) for x, c in zip(xs4, cases_all) if off[c]["status"] == "fit"]
        ours_pts = [(x + off2, ours[(arm, c)][key]) for x, c in zip(xs4, cases_all)]

        ax.bar([x for x, _ in off_fit], [v[0] for _, v in off_fit], width=w2, color=col_off, edgecolor="black", linewidth=1.4, zorder=3)
        ax.bar([x for x, _ in ours_pts], [v[0] for _, v in ours_pts], width=w2, color=col_ours, edgecolor="black", linewidth=1.4, zorder=3)

        for x, v in off_fit:
            ax.errorbar(
                [x],
                [v[0]],
                yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]],
                fmt="none",
                ecolor="black",
                elinewidth=1.4,
                capsize=3.2,
                capthick=1.4,
                zorder=5,
            )

        for x, v in ours_pts:
            ax.errorbar(
                [x],
                [v[0]],
                yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]],
                fmt="none",
                ecolor="black",
                elinewidth=1.4,
                capsize=3.2,
                capthick=1.4,
                zorder=5,
            )

        for x, c in zip(xs4, cases_all):
            if off[c]["status"] != "fit":
                _draw_nonfit_marker(
                    ax,
                    x - off2,
                    y_lo + (y_hi - y_lo) * 0.055,
                    y_lo + (y_hi - y_lo) * 0.125,
                    off[c]["status"],
                    vertical=True,
                    fontsize=8.8,
                )

        ax.plot([2.5, 2.5], [y_lo, 1.0], color=col_gray, linestyle=":", linewidth=1.5, zorder=2)
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(y_lo, y_hi)
        ax.spines["left"].set_bounds(y_lo, 1.0)
        ax.set_xticks(xs4)
        ax.set_xticklabels(labels_all, fontsize=12.0)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=13.5)
        ax.set_title(title, loc="left", fontsize=13.2, fontweight="bold", pad=12)
        fs.light_grid(ax, axis="y")

    # Panel (c): Linear CCP4 clashes across 2k–8k + explicit 0-bond callout
    xs3 = [0.0, 1.0, 2.0]
    off_cl_fit = [(x - off2, off[c]["clashes_top"]) for x, c in zip(xs3, cases_geom) if off[c]["status"] == "fit"]
    ours_cl = [(x + off2, ours[(arm, c)]["clashes_top"]) for x, c in zip(xs3, cases_geom)]

    max_cl = max([v[2] for _, v in off_cl_fit] + [v[2] for _, v in ours_cl])
    step_c = 100.0 if max_cl >= 220.0 else 50.0
    top_tick_c = _nice_top_tick(max_cl + step_c * 0.55, step_c)
    y_top_c = max(top_tick_c * 1.05, max_cl * 1.35)
    yticks_c = list(range(0, int(top_tick_c) + 1, int(step_c)))
    label_mask = {"boxstyle": "square,pad=0.06", "facecolor": "white", "edgecolor": "none"}

    ax2.bar([x for x, _ in off_cl_fit], [v[0] for _, v in off_cl_fit], width=w2, color=col_off, edgecolor="black", linewidth=1.4, zorder=3)
    ax2.bar([x for x, _ in ours_cl], [v[0] for _, v in ours_cl], width=w2, color=col_ours, edgecolor="black", linewidth=1.4, zorder=3)

    for x, v in off_cl_fit:
        ax2.errorbar(
            [x],
            [v[0]],
            yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]],
            fmt="none",
            ecolor="black",
            elinewidth=1.4,
            capsize=3.2,
            capthick=1.4,
            zorder=5,
        )
        ax2.text(x, v[2] + y_top_c * 0.020, str(int(round(v[0]))), ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=fs.INK, bbox=label_mask, zorder=6)

    for x, v in ours_cl:
        ax2.errorbar(
            [x],
            [v[0]],
            yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]],
            fmt="none",
            ecolor="black",
            elinewidth=1.4,
            capsize=3.2,
            capthick=1.4,
            zorder=5,
        )
        ax2.text(x, v[2] + y_top_c * 0.020, str(int(round(v[0]))), ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=fs.INK, bbox=label_mask, zorder=6)

    for x, c in zip(xs3, cases_geom):
        if off[c]["status"] != "fit":
            _draw_nonfit_marker(ax2, x - off2, y_top_c * 0.05, y_top_c * 0.11, off[c]["status"], vertical=True, fontsize=8.8)

    ax2.text(
        -0.46,
        float(yticks_c[-1]) * 0.94,
        f"0 broken bonds:\nOurs ({ours_zero_bonds}/{ours_tot_geom})",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=col_ours,
        zorder=6,
    )

    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0.0, y_top_c)
    ax2.spines["left"].set_bounds(0.0, float(yticks_c[-1]))
    ax2.set_xticks(xs3)
    ax2.set_xticklabels(labels_geom, fontsize=12.0)
    ax2.set_yticks(yticks_c)
    ax2.set_ylabel("CCP4 clashes (top sample)", fontsize=13.5, y=(yticks_c[-1] * 0.5) / y_top_c)
    ax2.set_title("(c) CCP4 clashes (2k–8k)", loc="left", fontsize=13.2, fontweight="bold", pad=12)
    fs.light_grid(ax2, axis="y")

    handles = [
        Patch(facecolor=col_off, edgecolor="black", linewidth=1.3, label=f"Official AF3 (fuse1, n={off_n})"),
        Patch(facecolor=col_ours, edgecolor="black", linewidth=1.3, label=f"Ours (fuse1, n={ours_n})"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.818),
        ncol=2,
        fontsize=11.0,
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.45,
    )

    n_label = f"n={ours_n}" if off_n == ours_n else f"n={off_n}/{ours_n}"
    off_bond_lbl = f"{off_4k_bonds} bond{'' if off_4k_bonds == 1 else 's'}"
    ours_bond_lbl = f"{ours_geom_med_bonds} bond{'' if ours_geom_med_bonds == 1 else 's'}, {ours_zero_bonds}/{ours_tot_geom}"
    subtitle = (
        f"H100 {ceiling_gib:.0f} GB (fuse1, {n_label} median [min, max]). "
        f"2k–8k: USalign/CCP4 (Official 4k: {off_bond_lbl}; Ours: {ours_bond_lbl}). "
        f"16k*: OST ({round(ours_16k_clashes / 1000)}k clashes, "
        f"{ours_16k_ccp4_bonds} CCP4 / {ours_16k_ost_bonds} OST bonds)."
    )
    fs.header(fig, TITLES[STEM_E2E_ACCURACY], subtitle)
    return fs.save(fig, out_dir, STEM_E2E_ACCURACY)


def plot_batcha_accuracy(batcha_rows: list[dict[str, str]], out_dir: Path) -> list[Path]:
    """Render Figure 7: External FoldBench and CASP Batch A accuracy, peak VRAM, and CCP4 bonds."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in batcha_rows:
        grouped.setdefault(row["case"], []).append(row)

    targets: list[dict[str, Any]] = []
    for case, rows in grouped.items():
        if case not in BATCHA_STOICH_M:
            raise ValueError(f"missing stoichiometry copy count M for Batch A case {case!r}")
        tokens = int(rows[0]["tokens"])
        pdb_id = str(rows[0]["pdb_id"])
        tm_m, tm_lo, tm_hi = _median_minmax([float(r["tm_score"]) for r in rows])
        ld_m, ld_lo, ld_hi = _median_minmax([float(r["lddt"]) for r in rows])
        vram_m, _, _ = _median_minmax([float(r["peak_allocated_gib"]) for r in rows])
        bonds_m, _, _ = _median_minmax([float(r["bond_outliers_top"]) for r in rows])
        m_copies = BATCHA_STOICH_M[case]
        is_dedup = m_copies >= 2
        targets.append(
            {
                "case": case,
                "pdb_id": pdb_id,
                "tokens": tokens,
                "n_seeds": len(rows),
                "is_dedup": is_dedup,
                "m_copies": m_copies,
                "tm": (tm_m, tm_lo, tm_hi),
                "lddt": (ld_m, ld_lo, ld_hi),
                "peak_allocated_gib": vram_m,
                "bonds": int(round(bonds_m)),
            }
        )
    # Order by Dedup (M >= 2) first, then Dense Fallback (M = 1), sorted by length within each group.
    targets.sort(key=lambda t: (0 if t["is_dedup"] else 1, t["tokens"]))

    n_seeds = targets[0]["n_seeds"] if targets else 0
    xs = list(range(len(targets)))
    split_x: float | None = None
    for idx in range(1, len(targets)):
        if targets[idx]["is_dedup"] != targets[idx - 1]["is_dedup"]:
            split_x = idx - 0.5
            break

    print(f"[{STEM_BATCHA_ACCURACY}] targets={len(targets)}, n_seeds={n_seeds}")
    for t in targets:
        regime = "Dedup" if t["is_dedup"] else "Dense"
        print(
            f"  {t['pdb_id']} ({regime:5s}, M={t['m_copies']}) | "
            f"TM={t['tm'][0]:.4f} [{t['tm'][1]:.4f}, {t['tm'][2]:.4f}] | "
            f"lDDT={t['lddt'][0]:.4f} [{t['lddt'][1]:.4f}, {t['lddt'][2]:.4f}] | "
            f"alloc={t['peak_allocated_gib']:.2f} ({_fmt_num(t['peak_allocated_gib'], 1)}) GiB | bonds={t['bonds']}"
        )

    fs.apply("compact")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.2, 5.4))
    fig.subplots_adjust(left=0.066, right=0.985, top=0.695, bottom=0.160, wspace=0.22)

    col_tm = fs.PALETTE["blue_main"]
    col_lddt = fs.PALETTE["blue_secondary"]
    col_dense = fs.PALETTE["gray"]

    # ------------------------------------------------------------------
    # Panel (a): Fold accuracy (TM-score & CA lDDT, n=3 median [min, max])
    # ------------------------------------------------------------------
    grp_w = 0.34
    grp_off = 0.18
    tm_meds = [t["tm"][0] for t in targets]
    ld_meds = [t["lddt"][0] for t in targets]
    tm_yerr = [
        [max(0.0, t["tm"][0] - t["tm"][1]) for t in targets],
        [max(0.0, t["tm"][2] - t["tm"][0]) for t in targets],
    ]
    ld_yerr = [
        [max(0.0, t["lddt"][0] - t["lddt"][1]) for t in targets],
        [max(0.0, t["lddt"][2] - t["lddt"][0]) for t in targets],
    ]

    ax0.bar([x - grp_off for x in xs], tm_meds, width=grp_w, color=col_tm, edgecolor="black", linewidth=1.4, zorder=3)
    ax0.bar([x + grp_off for x in xs], ld_meds, width=grp_w, color=col_lddt, edgecolor="black", linewidth=1.4, zorder=3)
    ax0.errorbar(
        [x - grp_off for x in xs],
        tm_meds,
        yerr=tm_yerr,
        fmt="none",
        ecolor="black",
        elinewidth=1.4,
        capsize=3.2,
        capthick=1.4,
        zorder=5,
    )
    ax0.errorbar(
        [x + grp_off for x in xs],
        ld_meds,
        yerr=ld_yerr,
        fmt="none",
        ecolor="black",
        elinewidth=1.4,
        capsize=3.2,
        capthick=1.4,
        zorder=5,
    )

    if split_x is not None:
        ax0.plot([split_x, split_x], [0.0, 1.08], color=col_dense, linestyle=":", linewidth=1.6, zorder=2)
        ax0.text((split_x - 0.5) / 2.0, 1.07, "Dedup (M ≥ 2)", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=col_tm, zorder=5)
        ax0.text((split_x + len(targets) - 0.5) / 2.0, 1.07, "Dense fallback (M = 1)", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=col_dense, zorder=5)

    ax0.set_xlim(-0.55, len(targets) - 0.45)
    ax0.set_ylim(0.0, 1.18)
    ax0.spines["left"].set_bounds(0.0, 1.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels([f"{t['pdb_id']}\n(M={t['m_copies']})" for t in targets], fontsize=11.0)
    ax0.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax0.set_ylabel("Score", fontsize=13.5, y=0.5 / 1.18)
    ax0.set_title("(a) Fold accuracy", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=col_tm, edgecolor="black", linewidth=1.3, label="TM-score"),
        Patch(facecolor=col_lddt, edgecolor="black", linewidth=1.3, label="CA lDDT"),
    ]
    ax0.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=10.8,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    # ------------------------------------------------------------------
    # Panel (b): Peak GPU VRAM (GiB) & CCP4 bond counts
    # ------------------------------------------------------------------
    vrams = [t["peak_allocated_gib"] for t in targets]
    bar_colors = [col_tm if t["is_dedup"] else col_dense for t in targets]
    ax1.bar(xs, vrams, width=0.56, color=bar_colors, edgecolor="black", linewidth=1.5, zorder=3)

    step_b = 4.0 if max(vrams) <= 24.0 else 8.0
    top_tick_b = _nice_top_tick(max(vrams) + step_b * 0.45, step_b)
    y_top_b = max(top_tick_b * 1.12, max(vrams) * 1.22)

    for x, v in zip(xs, vrams):
        ax1.text(x, v + y_top_b * 0.022, _fmt_num(v, 1), ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=fs.INK, zorder=5)

    if split_x is not None:
        ax1.plot([split_x, split_x], [0.0, top_tick_b], color=col_dense, linestyle=":", linewidth=1.6, zorder=2)

    yticks_b = list(range(0, int(top_tick_b) + 1, int(step_b)))
    ax1.set_xlim(-0.55, len(targets) - 0.45)
    ax1.set_ylim(0.0, y_top_b)
    ax1.spines["left"].set_bounds(0.0, float(yticks_b[-1]))
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{t['pdb_id']}\nM={t['m_copies']} · {t['bonds']}b" for t in targets], fontsize=10.5)
    ax1.set_yticks(yticks_b)
    ax1.set_ylabel("Peak allocated VRAM (GiB)", fontsize=13.5, y=(yticks_b[-1] * 0.5) / y_top_b)
    ax1.set_title("(b) Peak allocated VRAM and CCP4 broken bonds", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=col_tm, edgecolor="black", linewidth=1.3, label="Ours (Dedup, M ≥ 2)"),
        Patch(facecolor=col_dense, edgecolor="black", linewidth=1.3, label="Ours (Dense fallback, M = 1)"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=10.0,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    samples = int(batcha_rows[0]["samples"]) if batcha_rows else 5
    steps = int(batcha_rows[0]["steps"]) if batcha_rows else 200
    subtitle = (
        f"H100 80 GB (fuse1 27:00.0). Ours (AF3, BF16, PyTorch alloc.), n={n_seeds} median [min, max], "
        f"{samples} samples, {steps} steps."
    )
    fs.header(fig, TITLES[STEM_BATCHA_ACCURACY], subtitle)
    return fs.save(fig, out_dir, STEM_BATCHA_ACCURACY)


def _resolve_data_dir(data_path: Path, data_dir: Path | None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    sibling = Path(data_path).parent
    if all((sibling / name).is_file() for name in REQUIRED_CSVS):
        return sibling
    return DEFAULT_DATA_DIR


def plot_all(data_path: Path, out_dir: Path, *, data_dir: Path | None = None) -> list[Path]:
    """Render all seven audited H100 figures (3 proof + 4 E2E/Batch A)."""
    doc = load_proofs_json(data_path)
    out: list[Path] = []
    out.extend(plot_e2e_h100(doc, out_dir))
    out.extend(plot_ooc_pcie_proof(doc, out_dir))
    out.extend(plot_hoststack_overlap(doc, out_dir))

    csv_dir = _resolve_data_dir(data_path, data_dir)
    official_rows = load_csv_rows(csv_dir / CSV_OFFICIAL_AF3)
    batcha_rows = load_csv_rows(csv_dir / CSV_BATCHA_OOC_FAST)
    force_ooc_fast_rows = load_csv_rows(csv_dir / CSV_FORCE_OOC_FAST)
    ooc_16k_fast_rows = load_csv_rows(csv_dir / CSV_16K_OOC_FAST)

    out.extend(plot_e2e_memory(doc, official_rows, force_ooc_fast_rows, ooc_16k_fast_rows, out_dir))
    out.extend(plot_e2e_speed(doc, official_rows, force_ooc_fast_rows, ooc_16k_fast_rows, out_dir))
    out.extend(plot_e2e_accuracy(doc, official_rows, force_ooc_fast_rows, ooc_16k_fast_rows, out_dir))
    out.extend(plot_batcha_accuracy(batcha_rows, out_dir))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render VirtualFold H100 audited proof and E2E figures.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to virtualfold_h100_proofs.json.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory holding the audited H100 CSV files (defaults to --data's parent or benchmarks/result-data).",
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
    plot_all(args.data, args.out_dir, data_dir=args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
