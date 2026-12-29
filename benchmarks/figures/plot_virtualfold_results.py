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
5. ``fig-virtualfold-e2e-speed.{png,pdf}``: AF3 end-to-end wall time & fuse2 phase breakdown.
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO / "benchmarks" / "result-data"
DEFAULT_DATA = DEFAULT_DATA_DIR / "virtualfold_h100_proofs.json"
DEFAULT_OUT_DIR = REPO / "benchmarks" / "figures" / "out"

CSV_OFFICIAL_AF3 = "official_af3_h100_2k_8k.csv"
CSV_STEP2 = "virtualfold_h100_step2_f2a.csv"
CSV_FORCE_OOC = "virtualfold_h100_force_ooc.csv"
CSV_BATCHA = "virtualfold_h100_batcha.csv"
CSV_VF_2K8K = "virtualfold_h100_2k8k.csv"
CSV_VF_16K = "virtualfold_h100_16k.csv"
CSV_FORCE_OOC_FAST = "virtualfold_h100_force_ooc_fast.csv"
CSV_16K_OOC_FAST = "virtualfold_h100_16k_ooc_fast.csv"
REQUIRED_CSVS = (
    CSV_OFFICIAL_AF3,
    CSV_STEP2,
    CSV_FORCE_OOC,
    CSV_BATCHA,
    CSV_VF_2K8K,
    CSV_VF_16K,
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
    STEM_E2E_MEMORY: "VirtualFold peak GPU memory on H100",
    STEM_E2E_SPEED: "VirtualFold end-to-end runtime on H100",
    STEM_E2E_ACCURACY: "VirtualFold internal accuracy and covalent geometry on H100",
    STEM_BATCHA_ACCURACY: "VirtualFold external FoldBench and CASP Batch A on H100",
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
RTX4090_VRAM_GIB = 24.0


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


def _index_vf_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    """Index single-seed VirtualFold CSV rows by ``(arm, case)``."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        out[(row["arm"], row["case"])] = row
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


def _summarize_vf_multi(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Group multi-seed VirtualFold rows by ``case`` and compute median [min, max]."""
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["case"], []).append(row)

    out: dict[str, dict[str, Any]] = {}
    for case, crows in grouped.items():
        fit_rows = [r for r in crows if r.get("status") == "fit"]
        cold_vals = [v for r in fit_rows if (v := _opt_float(r, "cold_s")) is not None]
        alloc_vals = [v for r in fit_rows if (v := _opt_float(r, "peak_allocated_gib")) is not None]
        tm_vals = [
            v
            for r in fit_rows
            if (v := _opt_float(r, "tm_score") if _opt_float(r, "tm_score") is not None else _opt_float(r, "ost_tm_score"))
            is not None
        ]
        lddt_vals = [
            v
            for r in fit_rows
            if (v := _opt_float(r, "lddt") if _opt_float(r, "lddt") is not None else _opt_float(r, "ost_bb_lddt"))
            is not None
        ]
        clash_vals = [v for r in fit_rows if (v := _opt_float(r, "clashes_top")) is not None]
        bond_vals = [v for r in fit_rows if (v := _opt_float(r, "bond_outliers_top")) is not None]
        ost_bad_bonds = [v for r in fit_rows if (v := _opt_float(r, "ost_model_bad_bonds")) is not None]
        out[case] = {
            "n_seeds": len(fit_rows),
            "cold_s": _median_minmax(cold_vals),
            "peak_allocated_gib": _median_minmax(alloc_vals),
            "tm_score": _median_minmax(tm_vals),
            "lddt": _median_minmax(lddt_vals),
            "clashes_top": _median_minmax(clash_vals),
            "bond_outliers_top": _median_minmax(bond_vals),
            "zero_bond_seeds": sum(1 for v in bond_vals if int(round(v)) == 0),
            "ost_model_bad_bonds": _median_minmax(ost_bad_bonds) if ost_bad_bonds else None,
        }
    return out


def plot_e2e_memory(
    proofs_doc: dict[str, Any],
    official_rows: list[dict[str, str]],
    vf_2k8k_rows: list[dict[str, str]],
    vf_16k_rows: list[dict[str, str]],
    force_ooc_fast_rows: list[dict[str, str]],
    ooc_16k_fast_rows: list[dict[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Render Figure 4: Single-panel AF3 H100 E2E peak GPU memory (2k–16k)."""
    hw = proofs_doc["hardware_summary"]
    ceiling_gib = float(hw["gpu_vram_ceiling_gib"])
    common = proofs_doc["e2e_h100"]["common_settings"]
    samples = int(common["samples"])
    steps = int(common["steps"])

    off = _summarize_official(official_rows)
    vf_f1 = _summarize_vf_multi(vf_2k8k_rows + vf_16k_rows)
    ooc_fast = _index_vf_rows(force_ooc_fast_rows + ooc_16k_fast_rows)

    cases = ("2k_30gd", "4k_10fd", "8k_8vb4", "16k_8wht")
    case_labels = ["2k", "4k", "8k", "16k"]

    off_n = int(off["4k_10fd"]["n_seeds"])
    vf_n = int(vf_f1["4k_10fd"]["n_seeds"])

    off_vals = [off[c]["xla_peak_in_use_gib"][0] if off[c]["status"] == "fit" else None for c in cases]
    res_vals = [vf_f1[c]["peak_allocated_gib"][0] for c in cases]
    ooc_vals = [float(ooc_fast[("virtualfold_bf16_force_ooc", c)]["peak_allocated_gib"]) for c in cases]

    print(f"[{STEM_E2E_MEMORY}] ceiling={ceiling_gib:.0f} GiB, rtx4090={RTX4090_VRAM_GIB:.0f} GiB")
    for c, lbl, ov, rv, fv in zip(cases, case_labels, off_vals, res_vals, ooc_vals):
        ov_str = f"{ov:.2f} ({_fmt_num(ov, 1)})" if ov is not None else ("SKIP" if off[c]["status"] == "skipped_after_oom" else "OOM")
        print(
            f"  AF3 {lbl:3s} | Official_XLA={ov_str} | "
            f"ResFirst_fuse1={rv:.2f} ({_fmt_num(rv, 1)}) | "
            f"FastOOC_fuse2={fv:.2f} ({_fmt_num(fv, 1)})"
        )

    fs.apply("compact")
    fig, ax0 = plt.subplots(1, 1, figsize=(10.6, 5.2))
    fig.subplots_adjust(left=0.090, right=0.975, top=0.715, bottom=0.140)

    col_off = fs.PALETTE["red_strong"]
    col_res = fs.PALETTE["blue_main"]
    col_ooc = fs.PALETTE["green_4"]
    col_gray = fs.PALETTE["gray"]

    xs = [0.0, 1.0, 2.0, 3.0]
    w = 0.25
    slot_off = 0.27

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
    ax0.bar(xs, res_vals, width=w, color=col_res, edgecolor="black", linewidth=1.5, zorder=3)
    ax0.bar(
        [x + slot_off for x in xs],
        ooc_vals,
        width=w,
        color=col_ooc,
        edgecolor="black",
        linewidth=1.5,
        zorder=3,
    )

    def _mem_label_y(val: float) -> float:
        if RTX4090_VRAM_GIB - 3.0 <= val <= RTX4090_VRAM_GIB:
            return RTX4090_VRAM_GIB + 1.4
        if RTX4090_VRAM_GIB - 7.5 <= val < RTX4090_VRAM_GIB - 3.0:
            return val + 0.9
        return val + 1.6

    for x, v in off_fit:
        ax0.text(x, _mem_label_y(v), _fmt_num(v, 1), ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=fs.INK, zorder=5)
    for x, v in zip(xs, res_vals):
        ax0.text(x, _mem_label_y(v), _fmt_num(v, 1), ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=fs.INK, zorder=5)
    for x, v in zip(xs, ooc_vals):
        ax0.text(x + slot_off, _mem_label_y(v), _fmt_num(v, 1), ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=fs.INK, zorder=5)

    for x, c, v in zip(xs, cases, off_vals):
        if v is None:
            _draw_nonfit_marker(ax0, x - slot_off, 3.6, 8.2, off[c]["status"], vertical=False, fontsize=9.8)

    ax0.axhline(ceiling_gib, color=col_off, linestyle="--", linewidth=1.9, zorder=2)
    ax0.text(-0.48, ceiling_gib + 2.0, f"{ceiling_gib:.0f} GiB (H100)", ha="left", va="bottom", fontsize=10.8, fontweight="bold", color=col_off, zorder=5)

    ax0.axhline(RTX4090_VRAM_GIB, color=col_gray, linestyle=":", linewidth=1.7, zorder=2)
    ax0.text(-0.48, RTX4090_VRAM_GIB + 2.0, f"{RTX4090_VRAM_GIB:.0f} GiB (RTX 4090)", ha="left", va="bottom", fontsize=10.4, fontweight="bold", color=col_gray, zorder=5)

    max_val = max([v for v in off_vals if v is not None] + res_vals + ooc_vals)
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
        Patch(facecolor=col_res, edgecolor="black", linewidth=1.3, label=f"VF Resident-First (alloc, fuse1 n={vf_n})"),
        Patch(facecolor=col_ooc, edgecolor="black", linewidth=1.3, label="VF Fast Always-Offload (alloc, fuse2 n=1)"),
    ]
    ax0.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        ncol=2,
        fontsize=10.2,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    subtitle = (
        f"H100 {ceiling_gib:.0f} GB, AF3 ({samples} samples, {steps} steps). "
        "Official AF3: XLA in-use; VirtualFold: PyTorch alloc (no XLA/PyTorch ratios)."
    )
    fs.header(fig, TITLES[STEM_E2E_MEMORY], subtitle)
    return fs.save(fig, out_dir, STEM_E2E_MEMORY)


def plot_e2e_speed(
    proofs_doc: dict[str, Any],
    official_rows: list[dict[str, str]],
    vf_2k8k_rows: list[dict[str, str]],
    vf_16k_rows: list[dict[str, str]],
    step2_rows: list[dict[str, str]],
    force_ooc_old_rows: list[dict[str, str]],
    force_ooc_fast_rows: list[dict[str, str]],
    ooc_16k_fast_rows: list[dict[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Render Figure 5: Same-card fuse1 wall time (2k–16k) and same-card fuse2 stacked phases."""
    hw = proofs_doc["hardware_summary"]
    ceiling_gib = float(hw["gpu_vram_ceiling_gib"])
    common = proofs_doc["e2e_h100"]["common_settings"]
    samples = int(common["samples"])
    steps = int(common["steps"])

    off = _summarize_official(official_rows)
    vf_f1 = _summarize_vf_multi(vf_2k8k_rows + vf_16k_rows)
    s2 = _index_vf_rows(step2_rows)
    ooc_old = _index_vf_rows(force_ooc_old_rows)
    ooc_fast = _index_vf_rows(force_ooc_fast_rows + ooc_16k_fast_rows)

    cases_a = ("2k_30gd", "4k_10fd", "8k_8vb4", "16k_8wht")
    labels_a = ["2k", "4k", "8k", "16k"]
    off_n = int(off["4k_10fd"]["n_seeds"])
    vf_n = int(vf_f1["4k_10fd"]["n_seeds"])

    off_t = [off[c]["cold_s"] if off[c]["status"] == "fit" else None for c in cases_a]
    vf_t = [vf_f1[c]["cold_s"] for c in cases_a]
    f1_speedups = [
        (ot[0] / vt[0]) if ot is not None else None
        for ot, vt in zip(off_t, vf_t)
    ]

    # Same-card fuse2 (seed=1) phase breakdowns
    old_4k_r = ooc_old[("virtualfold_bf16_force_ooc", "4k_10fd")]
    fast_4k_r = ooc_fast[("virtualfold_bf16_force_ooc", "4k_10fd")]
    res_4k_r = s2[("virtualfold_bf16", "4k_10fd")]
    old_8k_r = ooc_old[("virtualfold_bf16_force_ooc", "8k_8vb4")]
    fast_8k_r = ooc_fast[("virtualfold_bf16_force_ooc", "8k_8vb4")]
    res_8k_r = s2[("virtualfold_bf16", "8k_8vb4")]
    fast_16k_r = ooc_fast[("virtualfold_bf16_force_ooc", "16k_8wht")]

    f2_4k8k = [
        ("Old\nOOC", float(old_4k_r["trunk_s"]), float(old_4k_r["diffusion_s"]), float(old_4k_r["heads_s"]), float(old_4k_r["cold_s"])),
        ("Fast\nOOC", float(fast_4k_r["trunk_s"]), float(fast_4k_r["diffusion_s"]), float(fast_4k_r["heads_s"]), float(fast_4k_r["cold_s"])),
        ("Res-\nFirst", float(res_4k_r["trunk_s"]), float(res_4k_r["diffusion_s"]), float(res_4k_r["heads_s"]), float(res_4k_r["cold_s"])),
        ("Old\nOOC", float(old_8k_r["trunk_s"]), float(old_8k_r["diffusion_s"]), float(old_8k_r["heads_s"]), float(old_8k_r["cold_s"])),
        ("Fast\nOOC", float(fast_8k_r["trunk_s"]), float(fast_8k_r["diffusion_s"]), float(fast_8k_r["heads_s"]), float(fast_8k_r["cold_s"])),
        ("Res-\nFirst", float(res_8k_r["trunk_s"]), float(res_8k_r["diffusion_s"]), float(res_8k_r["heads_s"]), float(res_8k_r["cold_s"])),
    ]
    f2_16k = (
        "Fast\nOOC",
        float(fast_16k_r["trunk_s"]),
        float(fast_16k_r["diffusion_s"]),
        float(fast_16k_r["heads_s"]),
        float(fast_16k_r["cold_s"]),
    )
    ooc_sp_4k = float(old_4k_r["cold_s"]) / float(fast_4k_r["cold_s"])
    ooc_sp_8k = float(old_8k_r["cold_s"]) / float(fast_8k_r["cold_s"])

    print(f"[{STEM_E2E_SPEED}] Same-card fuse1 (n={vf_n}) & same-card fuse2 (seed=1); zero cross-card ratios")
    for c, lbl, ot, vt, sp in zip(cases_a, labels_a, off_t, vf_t, f1_speedups):
        ot_s = f"{ot[0]:.1f} s" if ot is not None else ("SKIP" if off[c]["status"] == "skipped_after_oom" else "OOM")
        sp_s = f" ({sp:.2f}x)" if sp is not None else ""
        print(f"  fuse1 {lbl:3s} | Official={ot_s} | VF_ResFirst={vt[0]:.1f} s{sp_s}")
    print(
        f"  fuse2 4k  | OldOOC={f2_4k8k[0][4]:.0f} s -> FastOOC={f2_4k8k[1][4]:.0f} s ({ooc_sp_4k:.2f}x) | "
        f"ResFirst={f2_4k8k[2][4]:.0f} s"
    )
    print(
        f"  fuse2 8k  | OldOOC={f2_4k8k[3][4]:.0f} s -> FastOOC={f2_4k8k[4][4]:.0f} s ({ooc_sp_8k:.2f}x) | "
        f"ResFirst={f2_4k8k[5][4]:.0f} s"
    )
    print(
        f"  fuse2 16k | FastOOC={f2_16k[4]:.0f} s "
        f"(Trunk={f2_16k[1]:.0f}, Diff={f2_16k[2]:.0f}, Heads={f2_16k[3]:.0f})"
    )

    fs.apply("compact")
    fig = plt.figure(figsize=(15.4, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.45, 0.44], left=0.068, right=0.985, top=0.695, bottom=0.145, wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    col_off = fs.PALETTE["red_strong"]
    col_res = fs.PALETTE["blue_main"]
    col_ooc = fs.PALETTE["green_4"]
    col_gray = fs.PALETTE["gray"]

    # ------------------------------------------------------------------
    # Panel (a): Same-card fuse1 27:00.0 (n=3) wall time (log scale)
    # ------------------------------------------------------------------
    xs_a = [0.0, 1.0, 2.0, 3.0]
    w_a = 0.34
    off_a = 0.185

    ax0.set_yscale("log")
    off_fit_a = [(x - off_a, t) for x, t in zip(xs_a, off_t) if t is not None]
    ax0.bar([x for x, _ in off_fit_a], [t[0] for _, t in off_fit_a], width=w_a, color=col_off, edgecolor="black", linewidth=1.4, zorder=3)
    ax0.bar([x + off_a for x in xs_a], [t[0] for t in vf_t], width=w_a, color=col_res, edgecolor="black", linewidth=1.4, zorder=3)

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
        ax0.text(x, t[2] * 1.10, f"{int(round(t[0])):,}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.INK, zorder=5)

    for x, t, sp in zip(xs_a, vf_t, f1_speedups):
        bx = x + off_a
        ax0.errorbar(
            [bx],
            [t[0]],
            yerr=[[max(0.0, t[0] - t[1])], [max(0.0, t[2] - t[0])]],
            fmt="none",
            ecolor="black",
            elinewidth=1.4,
            capsize=3.2,
            capthick=1.4,
            zorder=5,
        )
        ax0.text(bx, t[2] * 1.10, f"{int(round(t[0])):,}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.INK, zorder=5)
        if sp is not None:
            ax0.text(bx, t[2] * 1.58, f"{sp:.2f}×", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=col_res, zorder=6)

    for x, c, t in zip(xs_a, cases_a, off_t):
        if t is None:
            _draw_nonfit_marker(ax0, x - off_a, 145.0, 195.0, off[c]["status"], vertical=False, fontsize=9.2)

    y_hi_a = max(14000.0, max(t[2] for t in vf_t) * 2.2)
    ax0.set_xlim(-0.55, 3.55)
    ax0.set_ylim(100.0, y_hi_a)
    ax0.spines["left"].set_bounds(100.0, 10000.0)
    ax0.set_xticks(xs_a)
    ax0.set_xticklabels(labels_a, fontsize=12.0)
    ax0.set_yticks([100, 300, 1000, 3000, 10000])
    ax0.set_yticklabels(["100", "300", "1k", "3k", "10k"])
    ax0.minorticks_off()
    ax0.set_ylabel("Wall time (s, log scale)", fontsize=13.5)
    ax0.set_title("(a) Same-card fuse1 wall time (n=3)", loc="left", fontsize=13.5, fontweight="bold", pad=26)
    fs.light_grid(ax0, axis="y")

    handles_a = [
        Patch(facecolor=col_off, edgecolor="black", linewidth=1.3, label=f"Official AF3 (n={off_n})"),
        Patch(facecolor=col_res, edgecolor="black", linewidth=1.3, label=f"VF Res-First (n={vf_n})"),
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
    # Panel (b1): Same-card fuse2 (seed=1) stacked phases (4k & 8k)
    # ------------------------------------------------------------------
    px = [0.0, 1.0, 2.0, 3.35, 4.35, 5.35]
    p_w = 0.64
    p_trunks = [e[1] for e in f2_4k8k]
    p_diffs = [e[2] for e in f2_4k8k]
    p_confs = [e[3] for e in f2_4k8k]
    p_walls = [e[4] for e in f2_4k8k]
    p_conf_bot = [t + d for t, d in zip(p_trunks, p_diffs)]

    top_tick_b1 = _nice_top_tick(max(p_walls) + 180.0, 400.0)
    y_top_b1 = max(top_tick_b1 * 1.14, max(p_walls) * 1.24)

    ax1.bar(px, p_trunks, width=p_w, color=fs.PHASE["trunk"], edgecolor="black", linewidth=1.4, zorder=3)
    ax1.bar(px, p_diffs, bottom=p_trunks, width=p_w, color=fs.PHASE["diffusion"], edgecolor="black", linewidth=1.4, zorder=3)
    ax1.bar(px, p_confs, bottom=p_conf_bot, width=p_w, color=fs.PHASE["confidence"], edgecolor="black", linewidth=1.4, zorder=3)

    for x, t, d, c, wall in zip(px, p_trunks, p_diffs, p_confs, p_walls):
        ax1.text(x, t + d + c + y_top_b1 * 0.018, f"{int(round(wall)):,}", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=fs.INK, zorder=5)

    # Same-card fuse2 speedup callouts (Old OOC -> Fast OOC)
    ax1.text(px[1], p_walls[1] + y_top_b1 * 0.095, f"{ooc_sp_4k:.2f}×", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=col_ooc, zorder=6)
    ax1.text(px[4], p_walls[4] + y_top_b1 * 0.095, f"{ooc_sp_8k:.2f}×", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=col_ooc, zorder=6)

    split_p = 2.675
    yticks_b1 = list(range(0, int(top_tick_b1) + 1, 400))
    ax1.plot([split_p, split_p], [0.0, float(yticks_b1[-1])], color=col_gray, linestyle=":", linewidth=1.6, zorder=2)
    ax1.text(1.0, float(yticks_b1[-1]) + y_top_b1 * 0.02, "4k (10FD)", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)
    ax1.text(4.35, float(yticks_b1[-1]) + y_top_b1 * 0.02, "8k (8VB4)", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=fs.INK, zorder=5)

    ax1.set_xlim(-0.55, 5.92)
    ax1.set_ylim(0.0, y_top_b1)
    ax1.spines["left"].set_bounds(0.0, float(yticks_b1[-1]))
    ax1.set_xticks(px)
    ax1.set_xticklabels([e[0] for e in f2_4k8k], fontsize=10.2)
    ax1.set_yticks(yticks_b1)
    ax1.set_ylabel("Wall time (s)", fontsize=13.5, y=(yticks_b1[-1] * 0.5) / y_top_b1)
    ax1.set_title("(b) Same-card fuse2 phases (seed=1; × vs Old OOC)", loc="left", fontsize=13.2, fontweight="bold", pad=26)
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=fs.PHASE["trunk"], edgecolor="black", linewidth=1.3, label="Trunk"),
        Patch(facecolor=fs.PHASE["diffusion"], edgecolor="black", linewidth=1.3, label="Diffusion"),
        Patch(facecolor=fs.PHASE["confidence"], edgecolor="black", linewidth=1.3, label="Heads"),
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

    # ------------------------------------------------------------------
    # Panel (b2): Same-card fuse2 (seed=1) 16k Fast OOC stacked phases
    # ------------------------------------------------------------------
    t16, d16, c16, w16 = f2_16k[1], f2_16k[2], f2_16k[3], f2_16k[4]
    top_tick_b2 = _nice_top_tick(w16 + 600.0, 2000.0)
    y_top_b2 = max(top_tick_b2 * 1.12, w16 * 1.24)
    yticks_b2 = list(range(0, int(top_tick_b2) + 1, 2000))

    ax2.bar([0.0], [t16], width=0.52, color=fs.PHASE["trunk"], edgecolor="black", linewidth=1.4, zorder=3)
    ax2.bar([0.0], [d16], bottom=[t16], width=0.52, color=fs.PHASE["diffusion"], edgecolor="black", linewidth=1.4, zorder=3)
    ax2.bar([0.0], [c16], bottom=[t16 + d16], width=0.52, color=fs.PHASE["confidence"], edgecolor="black", linewidth=1.4, zorder=3)

    ax2.text(0.0, t16 * 0.5, f"{int(round(t16)):,}", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", zorder=5)
    ax2.text(0.0, t16 + d16 * 0.5, f"{int(round(d16)):,}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=fs.INK, zorder=5)
    ax2.text(0.0, t16 + d16 + c16 * 0.5, f"{int(round(c16)):,}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=fs.INK, zorder=5)
    ax2.text(0.0, t16 + d16 + c16 + y_top_b2 * 0.02, f"{int(round(w16)):,}", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.INK, zorder=5)

    ax2.set_xlim(-0.55, 0.55)
    ax2.set_ylim(0.0, y_top_b2)
    ax2.spines["left"].set_bounds(0.0, float(yticks_b2[-1]))
    ax2.set_xticks([0.0])
    ax2.set_xticklabels([f2_16k[0]], fontsize=10.5)
    ax2.set_yticks(yticks_b2)
    ax2.set_yticklabels(["0" if v == 0 else f"{v // 1000}k" for v in yticks_b2])
    ax2.set_title("16k (fuse2)", loc="left", fontsize=12.8, fontweight="bold", pad=26)
    fs.light_grid(ax2, axis="y")

    subtitle = (
        f"H100 {ceiling_gib:.0f} GB, AF3 ({samples} samples, {steps} steps). "
        "All speedups are strictly same-card (fuse1 in a; fuse2 in b)."
    )
    fs.header(fig, TITLES[STEM_E2E_SPEED], subtitle)
    return fs.save(fig, out_dir, STEM_E2E_SPEED)


def plot_e2e_accuracy(
    proofs_doc: dict[str, Any],
    official_rows: list[dict[str, str]],
    vf_2k8k_rows: list[dict[str, str]],
    vf_16k_rows: list[dict[str, str]],
    force_ooc_fast_rows: list[dict[str, str]],
    ooc_16k_fast_rows: list[dict[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Render Figure 6: AF3 accuracy (TM, CA/bb lDDT) across 2k–16k* and CCP4 clashes (2k–8k)."""
    _ = proofs_doc
    off = _summarize_official(official_rows)
    vf_f1 = _summarize_vf_multi(vf_2k8k_rows + vf_16k_rows)
    ooc_fast = _index_vf_rows(force_ooc_fast_rows + ooc_16k_fast_rows)

    cases_all = ("2k_30gd", "4k_10fd", "8k_8vb4", "16k_8wht")
    labels_all = ["2k", "4k", "8k", "16k*"]
    cases_geom = ("2k_30gd", "4k_10fd", "8k_8vb4")
    labels_geom = ["2k", "4k", "8k"]

    off_n = int(off["4k_10fd"]["n_seeds"])
    vf_n = int(vf_f1["4k_10fd"]["n_seeds"])
    off_4k_bonds = int(round(off["4k_10fd"]["bond_outliers_top"][0]))

    vf_2k8k_zero = sum(vf_f1[c]["zero_bond_seeds"] for c in cases_geom)
    vf_2k8k_tot = sum(vf_f1[c]["n_seeds"] for c in cases_geom)
    ooc_2k8k_zero = sum(
        1
        for c in cases_geom
        if int(round(float(ooc_fast[("virtualfold_bf16_force_ooc", c)]["bond_outliers_top"]))) == 0
    )
    ooc_2k8k_tot = len(cases_geom)

    vf_16k_clashes = int(round(vf_f1["16k_8wht"]["clashes_top"][0]))
    vf_16k_ccp4_bonds = int(round(vf_f1["16k_8wht"]["bond_outliers_top"][0]))
    vf_16k_ost_bonds = (
        int(round(vf_f1["16k_8wht"]["ost_model_bad_bonds"][0]))
        if vf_f1["16k_8wht"]["ost_model_bad_bonds"] is not None
        else 0
    )

    def _ooc_tm(case: str) -> float:
        r = ooc_fast[("virtualfold_bf16_force_ooc", case)]
        return float(r["tm_score"] if r.get("tm_score") else r["ost_tm_score"])

    def _ooc_lddt(case: str) -> float:
        r = ooc_fast[("virtualfold_bf16_force_ooc", case)]
        return float(r["lddt"] if r.get("lddt") else r["ost_bb_lddt"])

    def _ooc_clashes(case: str) -> float:
        return float(ooc_fast[("virtualfold_bf16_force_ooc", case)]["clashes_top"])

    print(
        f"[{STEM_E2E_ACCURACY}] AF3 2k-8k (USalign/CCP4) & 16k* (OST) | "
        f"VF 0-bond={vf_2k8k_zero}/{vf_2k8k_tot}, FastOOC 0-bond={ooc_2k8k_zero}/{ooc_2k8k_tot}"
    )
    for lbl, c in zip(labels_all, cases_all):
        ov = off[c]
        vv = vf_f1[c]
        nonfit_lbl = "SKIP" if ov["status"] == "skipped_after_oom" else "OOM"
        otm = f"{ov['tm_score'][0]:.3f}" if ov["status"] == "fit" else nonfit_lbl
        old = f"{ov['lddt'][0]:.3f}" if ov["status"] == "fit" else nonfit_lbl
        print(
            f"  {lbl:4s} | Off TM={otm} lDDT={old} | "
            f"VF_f1 TM={vv['tm_score'][0]:.3f} lDDT={vv['lddt'][0]:.3f} | "
            f"FastOOC TM={_ooc_tm(c):.3f} lDDT={_ooc_lddt(c):.3f}"
        )
    for lbl, c in zip(labels_geom, cases_geom):
        ov = off[c]
        oc = str(int(round(ov["clashes_top"][0]))) if ov["status"] == "fit" else "OOM"
        vc = int(round(vf_f1[c]["clashes_top"][0]))
        fc = int(round(_ooc_clashes(c)))
        print(f"  {lbl:4s} clashes | Off={oc} | VF_f1={vc} | FastOOC={fc}")

    fs.apply("compact")
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15.6, 5.5))
    fig.subplots_adjust(left=0.056, right=0.988, top=0.675, bottom=0.130, wspace=0.26)

    col_off = fs.PALETTE["red_strong"]
    col_res = fs.PALETTE["blue_main"]
    col_ooc = fs.PALETTE["green_4"]
    col_gray = fs.PALETTE["gray"]

    xs4 = [0.0, 1.0, 2.0, 3.0]
    w2 = 0.34
    off2 = 0.185

    # Panels (a) TM-score & (b) CA / bb-lDDT across 2k, 4k, 8k, 16k*
    for ax, key, ooc_fn, y_lo, y_hi, yticks, ylabel, title in (
        (ax0, "tm_score", _ooc_tm, 0.0, 1.08, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "TM-score", "(a) TM-score (16k*: OST TM)"),
        (ax1, "lddt", _ooc_lddt, 0.50, 1.06, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "CA / bb lDDT", "(b) lDDT (16k*: OST bb-lDDT)"),
    ):
        off_fit = [(x - off2, off[c][key]) for x, c in zip(xs4, cases_all) if off[c]["status"] == "fit"]
        vf_pts = [(x + off2, vf_f1[c][key]) for x, c in zip(xs4, cases_all)]
        ooc_pts = [(x + off2, ooc_fn(c)) for x, c in zip(xs4, cases_all)]

        ax.bar([x for x, _ in off_fit], [v[0] for _, v in off_fit], width=w2, color=col_off, edgecolor="black", linewidth=1.4, zorder=3)
        ax.bar([x for x, _ in vf_pts], [v[0] for _, v in vf_pts], width=w2, color=col_res, edgecolor="black", linewidth=1.4, zorder=3)

        for x, v in off_fit + vf_pts:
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

        # Open green diamond markers showing Fast Always-Offload exact parity overlap
        ax.scatter(
            [x for x, _ in ooc_pts],
            [v for _, v in ooc_pts],
            marker="D",
            s=62,
            facecolors="white",
            edgecolors=col_ooc,
            linewidths=2.0,
            zorder=6,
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
    w3 = 0.24
    s3 = 0.26

    off_cl_fit = [(x - s3, off[c]["clashes_top"]) for x, c in zip(xs3, cases_geom) if off[c]["status"] == "fit"]
    vf_cl = [(x, vf_f1[c]["clashes_top"]) for x, c in zip(xs3, cases_geom)]
    ooc_cl = [(x + s3, _ooc_clashes(c)) for x, c in zip(xs3, cases_geom)]

    max_cl = max(
        [v[2] for _, v in off_cl_fit]
        + [v[2] for _, v in vf_cl]
        + [v for _, v in ooc_cl]
    )
    top_tick_c = _nice_top_tick(max_cl + 20.0, 100.0)
    y_top_c = max(top_tick_c * 1.12, max_cl * 1.18)

    ax2.bar([x for x, _ in off_cl_fit], [v[0] for _, v in off_cl_fit], width=w3, color=col_off, edgecolor="black", linewidth=1.4, zorder=3)
    ax2.bar([x for x, _ in vf_cl], [v[0] for _, v in vf_cl], width=w3, color=col_res, edgecolor="black", linewidth=1.4, zorder=3)
    ax2.bar([x for x, _ in ooc_cl], [v for _, v in ooc_cl], width=w3, color=col_ooc, edgecolor="black", linewidth=1.4, zorder=3)

    for x, v in off_cl_fit + vf_cl:
        ax2.errorbar(
            [x],
            [v[0]],
            yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]],
            fmt="none",
            ecolor="black",
            elinewidth=1.4,
            capsize=3.0,
            capthick=1.4,
            zorder=5,
        )
        ax2.text(x, v[2] + y_top_c * 0.022, str(int(round(v[0]))), ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.INK, zorder=6)

    for x, v in ooc_cl:
        ax2.text(x, v + y_top_c * 0.022, str(int(round(v))), ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.INK, zorder=6)

    for x, c in zip(xs3, cases_geom):
        if off[c]["status"] != "fit":
            _draw_nonfit_marker(ax2, x - s3, y_top_c * 0.05, y_top_c * 0.11, off[c]["status"], vertical=True, fontsize=8.8)

    ax2.text(
        -0.46,
        y_top_c * 0.855,
        f"0 broken bonds:\nVF Res-First ({vf_2k8k_zero}/{vf_2k8k_tot})\nVF Fast OOC ({ooc_2k8k_zero}/{ooc_2k8k_tot})",
        ha="left",
        va="top",
        fontsize=9.6,
        fontweight="bold",
        color=col_res,
        zorder=6,
    )

    yticks_c = list(range(0, int(top_tick_c) + 1, 100))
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
        Patch(facecolor=col_res, edgecolor="black", linewidth=1.3, label=f"VF Res-First (fuse1, n={vf_n})"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor=col_ooc,
            markeredgewidth=2.0,
            markersize=7.5,
            label="VF Fast OOC (fuse2, n=1; a–b)",
        ),
        Patch(facecolor=col_ooc, edgecolor="black", linewidth=1.3, label="VF Fast OOC (fuse2, n=1; c)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.818),
        ncol=4,
        fontsize=10.2,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    subtitle = (
        f"2k–8k: USalign & CCP4 (Official 4k: {off_4k_bonds} bond; VF: 0 bonds). "
        f"16k*: OST TM/bb-lDDT ({round(vf_16k_clashes / 1000)}k CCP4 med clashes, "
        f"{vf_16k_ccp4_bonds} CCP4 / {vf_16k_ost_bonds} OST bad bonds)."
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
        tokens = int(rows[0]["tokens"])
        pdb_id = str(rows[0]["pdb_id"])
        tm_m, tm_lo, tm_hi = _median_minmax([float(r["tm_score"]) for r in rows])
        ld_m, ld_lo, ld_hi = _median_minmax([float(r["lddt"]) for r in rows])
        vram_m, _, _ = _median_minmax([float(r["peak_allocated_gib"]) for r in rows])
        bonds_m, _, _ = _median_minmax([float(r["bond_outliers_top"]) for r in rows])
        is_dedup = any(float(r.get("comm_d2h_gib", "0") or 0.0) > 0.0 for r in rows)
        m_copies = BATCHA_STOICH_M.get(case, 2 if is_dedup else 1)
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
    # Order by CoW Dedup (M >= 2) first, then Dense Fallback (M = 1), sorted by length within each group.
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
        regime = "CoW" if t["is_dedup"] else "Dense"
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
    col_ref = fs.PALETTE["red_strong"]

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
        ax0.text((split_x - 0.5) / 2.0, 1.07, "CoW Dedup (M ≥ 2)", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=col_tm, zorder=5)
        ax0.text((split_x + len(targets) - 0.5) / 2.0, 1.07, "Dense Fallback (M = 1)", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=col_dense, zorder=5)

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

    top_tick_b = _nice_top_tick(max(max(vrams), RTX4090_VRAM_GIB) + 3.0, 8.0)
    y_top_b = max(top_tick_b * 1.12, max(vrams) * 1.22)

    for x, v in zip(xs, vrams):
        ax1.text(x, v + y_top_b * 0.022, _fmt_num(v, 1), ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=fs.INK, zorder=5)

    ax1.axhline(RTX4090_VRAM_GIB, color=col_ref, linestyle="--", linewidth=1.8, zorder=2)
    ax1.text(-0.46, RTX4090_VRAM_GIB + y_top_b * 0.025, f"{RTX4090_VRAM_GIB:.0f} GB RTX 4090", ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=col_ref, zorder=5)

    if split_x is not None:
        ax1.plot([split_x, split_x], [0.0, top_tick_b], color=col_dense, linestyle=":", linewidth=1.6, zorder=2)

    yticks_b = list(range(0, int(top_tick_b) + 1, 8))
    ax1.set_xlim(-0.55, len(targets) - 0.45)
    ax1.set_ylim(0.0, y_top_b)
    ax1.spines["left"].set_bounds(0.0, float(yticks_b[-1]))
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{t['pdb_id']}\nM={t['m_copies']} · {t['bonds']}b" for t in targets], fontsize=10.5)
    ax1.set_yticks(yticks_b)
    ax1.set_ylabel("Peak GPU VRAM (GiB)", fontsize=13.5, y=(yticks_b[-1] * 0.5) / y_top_b)
    ax1.set_title("(b) Peak GPU VRAM and CCP4 bonds", loc="left", fontsize=14.0, fontweight="bold", pad=26)
    fs.light_grid(ax1, axis="y")

    handles_b = [
        Patch(facecolor=col_tm, edgecolor="black", linewidth=1.3, label="CoW Dedup (M ≥ 2)"),
        Patch(facecolor=col_dense, edgecolor="black", linewidth=1.3, label="Dense Fallback (M = 1)"),
    ]
    ax1.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=10.4,
        frameon=False,
        columnspacing=0.95,
        handletextpad=0.4,
    )

    arm_name = str(batcha_rows[0]["arm"]) if batcha_rows else "virtualfold_bf16"
    samples = int(batcha_rows[0]["samples"]) if batcha_rows else 5
    steps = int(batcha_rows[0]["steps"]) if batcha_rows else 200
    subtitle = (
        f"H100 80 GB (fuse2). {arm_name}, n={n_seeds} seeds median [min, max], "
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
    """Render all seven audited VirtualFold H100 figures (3 proof + 4 E2E/Batch A)."""
    doc = load_proofs_json(data_path)
    out: list[Path] = []
    out.extend(plot_e2e_h100(doc, out_dir))
    out.extend(plot_ooc_pcie_proof(doc, out_dir))
    out.extend(plot_hoststack_overlap(doc, out_dir))

    csv_dir = _resolve_data_dir(data_path, data_dir)
    official_rows = load_csv_rows(csv_dir / CSV_OFFICIAL_AF3)
    step2_rows = load_csv_rows(csv_dir / CSV_STEP2)
    force_ooc_old_rows = load_csv_rows(csv_dir / CSV_FORCE_OOC)
    batcha_rows = load_csv_rows(csv_dir / CSV_BATCHA)
    vf_2k8k_rows = load_csv_rows(csv_dir / CSV_VF_2K8K)
    vf_16k_rows = load_csv_rows(csv_dir / CSV_VF_16K)
    force_ooc_fast_rows = load_csv_rows(csv_dir / CSV_FORCE_OOC_FAST)
    ooc_16k_fast_rows = load_csv_rows(csv_dir / CSV_16K_OOC_FAST)

    out.extend(
        plot_e2e_memory(doc, official_rows, vf_2k8k_rows, vf_16k_rows, force_ooc_fast_rows, ooc_16k_fast_rows, out_dir)
    )
    out.extend(
        plot_e2e_speed(
            doc,
            official_rows,
            vf_2k8k_rows,
            vf_16k_rows,
            step2_rows,
            force_ooc_old_rows,
            force_ooc_fast_rows,
            ooc_16k_fast_rows,
            out_dir,
        )
    )
    out.extend(
        plot_e2e_accuracy(
            doc, official_rows, vf_2k8k_rows, vf_16k_rows, force_ooc_fast_rows, ooc_16k_fast_rows, out_dir
        )
    )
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
