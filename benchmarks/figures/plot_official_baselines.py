"""Plot audited 5-model official baselines on fuse3 RTX PRO 6000 (9 real assemblies).

Reads ``benchmarks/result-data/official_baselines_pro6000_9real.json`` and writes
``fig-official-baselines-pro6000.png`` (300 dpi with header and footnotes) plus
header-free ``fig-official-baselines-pro6000.pdf`` using ``figstyle.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000_9real.json"
STEM = "fig-official-baselines-pro6000"
TITLE = "Official five-model baselines on RTX PRO 6000"

MODELS: tuple[dict[str, Any], ...] = (
    {
        "key": "af3",
        "label": "Official AF3 (BF16, 10 rec.)",
        "color": fs.PALETTE["red_strong"],
        "is_xla": True,
    },
    {
        "key": "boltz2",
        "label": "Native Boltz-2 (bf16-mixed)",
        "color": fs.PALETTE["blue_main"],
        "is_xla": False,
    },
    {
        "key": "bioir_boltz2",
        "label": "BioIR Boltz-2 (bf16-mixed)",
        "color": fs.PALETTE["blue_secondary"],
        "is_xla": False,
    },
    {
        "key": "openfold3",
        "label": "Native OpenFold3 (32-true)",
        "color": fs.PALETTE["green_4"],
        "is_xla": False,
    },
    {
        "key": "bioir_openfold3",
        "label": "BioIR OpenFold3 (bf16-mixed)",
        "color": fs.PALETTE["teal"],
        "is_xla": False,
    },
)


def load_data(path: Path = DEFAULT_DATA) -> dict[str, Any]:
    """Load audited five-model official baseline summary JSON."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _index_rows(doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(r["target"]), str(r["model"])): r for r in doc["rows"]}


def _short_gpu(name: str) -> str:
    s = name.strip().removeprefix("NVIDIA ").removesuffix(" Server Edition")
    return s


def _print_audited_summary(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]]) -> None:
    print("=== Official Five-Model Baselines (RTX PRO 6000, 9 Real Assemblies) ===")
    for t_key in ("2k_30gd", "4k_10fd", "8k_8vb4"):
        for spec in MODELS:
            m_key = spec["key"]
            r = by_tm[(t_key, m_key)]
            st = r["status"]
            mem = (
                f"xla={r['xla_peak_in_use_gib']:.2f}GiB"
                if r.get("xla_peak_in_use_gib") is not None
                else (
                    f"alloc={r['peak_allocated_gib']:.2f}/resv={r['peak_reserved_gib']:.2f}GiB"
                    if r.get("peak_allocated_gib") is not None
                    else "mem=n/a"
                )
            )
            cold = f"{r['cold_s']:.1f}s" if r.get("cold_s") is not None else "n/a"
            tm = f"{r['tm_score']:.4f}" if r.get("tm_score") is not None else "n/a"
            lddt = f"{r['lddt']:.4f}" if r.get("lddt") is not None else "n/a"
            rmsd = f"{r['rmsd']:.2f}A" if r.get("rmsd") is not None else "n/a"
            print(
                f"  {t_key:8s} ({r['tokens']}) {m_key:15s} status={st:4s} {mem:26s} "
                f"cold={cold:7s} tm={tm} lddt={lddt} rmsd={rmsd}"
            )
    b2_2k = by_tm[("2k_30gd", "boltz2")]["cold_s"]
    bb2_2k = by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"]
    of3_2k = by_tm[("2k_30gd", "openfold3")]["cold_s"]
    bof3_2k = by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"]
    print(f"  BioIR Boltz-2 2k speedup vs Native Boltz-2: {b2_2k / bb2_2k:.2f}x")
    print(f"  BioIR OpenFold3 2k speedup vs Native OpenFold3 (bf16 vs 32-true): {of3_2k / bof3_2k:.2f}x")


def draw(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render the four-panel official baselines figure in ``figures4papers`` style."""
    fs.apply()
    by_tm = _index_rows(doc)
    _print_audited_summary(doc, by_tm)

    prov = doc["provenance"]
    hw = prov["hardware"]
    wl = prov["workload"]
    rec = wl["recycles"]
    usable_vram = float(hw["usable_vram_gib"])

    subtitle = (
        f"{hw['node']} {_short_gpu(hw['gpu_name'])} 96 GiB ({usable_vram:.2f} GiB usable, {hw['pci_bus_id']}) · "
        f"Seed {wl['seed']}, {wl['samples']} samples, {wl['steps']} steps, cold run · AF3 {rec['af3']} / others {rec['boltz2']} recycles"
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 11.2))
    ax_mem, ax_time = axes[0, 0], axes[0, 1]
    ax_tm, ax_lddt = axes[1, 0], axes[1, 1]

    fs.header(fig, TITLE, subtitle)
    fs.footnote(
        fig,
        "*Official AF3 reports XLA peak_bytes_in_use (hatched white/red); PyTorch models report allocated (solid) and reserved (cap). Never ratio XLA to PyTorch.",
        "Ceilings [fit, OOM): Native Boltz-2 & Native OpenFold3 [2,248, 3,802); Official AF3, BioIR Boltz-2, & BioIR OpenFold3 [3,802, 8,256). 12k–32k skipped after OOM.",
    )

    # Top legends in two neat single-row tiers to prevent overlap with titles or header.
    model_handles = [
        Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.3, label=spec["label"])
        for spec in MODELS
    ]
    enc_handles = [
        Patch(facecolor=fs.PALETTE["neutral"], edgecolor="black", linewidth=1.3, label="PyTorch allocated (primary)"),
        Patch(facecolor="white", edgecolor="black", linewidth=1.5, label="PyTorch reserved cap (secondary)"),
        Patch(facecolor="white", edgecolor=fs.PALETTE["red_strong"], hatch="///", linewidth=1.6, label="AF3 XLA peak_bytes_in_use*"),
        Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=10, label="GPU OOM"),
    ]
    fig.legend(
        handles=model_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.902),
        ncol=5,
        frameon=False,
        fontsize=12.5,
        columnspacing=1.2,
        handlelength=1.5,
    )
    fig.legend(
        handles=enc_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.868),
        ncol=4,
        frameon=False,
        fontsize=11.8,
        columnspacing=1.5,
        handlelength=1.5,
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.79, bottom=0.125, wspace=0.22, hspace=0.38)

    bar_w = 0.145
    offsets = (np.arange(len(MODELS)) - 2.0) * (bar_w + 0.012)

    # ---------------- Panel (a): Peak GPU memory & length ceiling ----------------
    mem_targets = ("2k_30gd", "4k_10fd", "8k_8vb4")
    x_mem = np.arange(len(mem_targets), dtype=float)
    ax_mem.axhline(usable_vram, color=fs.PALETTE["dark"], ls="--", lw=1.6, zorder=1)
    ax_mem.text(
        x_mem[0] - 0.42,
        usable_vram + 2.0,
        f"Usable VRAM ({usable_vram:.1f} GiB)",
        fontsize=11.0,
        color=fs.PALETTE["dark"],
        ha="left",
        va="bottom",
    )

    for t_idx, t_key in enumerate(mem_targets):
        for m_idx, spec in enumerate(MODELS):
            r = by_tm[(t_key, spec["key"])]
            xp = x_mem[t_idx] + offsets[m_idx]
            st = r["status"]
            if spec["is_xla"]:
                if st == "fit":
                    val = float(r["xla_peak_in_use_gib"])
                    ax_mem.bar(
                        xp,
                        val,
                        width=bar_w,
                        facecolor="white",
                        edgecolor=spec["color"],
                        hatch="///",
                        linewidth=1.8,
                        zorder=3,
                    )
                    ax_mem.text(
                        xp,
                        val + 1.8,
                        f"{val:.1f}*",
                        ha="center",
                        va="bottom",
                        fontsize=10.5,
                        fontweight="bold",
                        color=spec["color"],
                    )
                elif st == "oom":
                    ax_mem.scatter([xp], [usable_vram], marker="X", s=95, color=spec["color"], edgecolor="black", lw=0.8, zorder=5)
                    ax_mem.text(xp, usable_vram + 2.5, "OOM", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=spec["color"])
            else:
                if st == "fit":
                    alloc = float(r["peak_allocated_gib"])
                    resv = float(r["peak_reserved_gib"])
                    ax_mem.bar(xp, resv, width=bar_w, facecolor="none", edgecolor=spec["color"], linewidth=1.6, zorder=2)
                    ax_mem.bar(xp, alloc, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                    txt_y = 0.5 * (alloc + resv) if resv > 80.0 else resv + 1.8
                    txt_va = "center" if resv > 80.0 else "bottom"
                    ax_mem.text(
                        xp,
                        txt_y,
                        f"{alloc:.1f}",
                        ha="center",
                        va=txt_va,
                        fontsize=10.5,
                        color=fs.INK,
                    )
                elif st == "oom":
                    resv = float(r["peak_reserved_gib"]) if r.get("peak_reserved_gib") is not None else usable_vram
                    ax_mem.scatter([xp], [resv], marker="X", s=95, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                    ax_mem.text(xp, usable_vram + 2.5, "OOM", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=fs.PALETTE["red_strong"])

    # Clean callout noting 12k-32k are all skipped_after_oom.
    ax_mem.text(
        0.985,
        0.48,
        "12k–32k (12,150–32,880):\nall 5 models OOM by 8k\nand skip larger inputs",
        transform=ax_mem.transAxes,
        ha="right",
        va="top",
        fontsize=10.6,
        color=fs.MUTED,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": fs.PALETTE["neutral"], "lw": 1.0},
    )
    ax_mem.set_xticks(x_mem)
    ax_mem.set_xticklabels(["2k_30gd\n(2,248)", "4k_10fd\n(3,802)", "8k_8vb4\n(8,256)"])
    ax_mem.set_ylim(0.0, 120.0)
    ax_mem.set_xlim(-0.52, len(mem_targets) - 0.48)
    ax_mem.set_ylabel("Peak GPU memory (GiB)")
    ax_mem.set_title("(a) Peak memory and length ceiling (all 5 OOM by 8k)", pad=10)
    fs.light_grid(ax_mem, "y")

    # ---------------- Panel (b): Cold compute time ----------------
    two_targets = ("2k_30gd", "4k_10fd")
    x_two = np.arange(len(two_targets), dtype=float)

    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(MODELS):
            r = by_tm[(t_key, spec["key"])]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                val = float(r["cold_s"])
                ax_time.bar(xp, val, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                ax_time.text(xp, val + 15.0, f"{val:.1f}", ha="center", va="bottom", fontsize=10.5, color=fs.INK)
            else:
                ax_time.scatter([xp], [28.0], marker="X", s=90, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_time.text(xp, 52.0, "OOM", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=fs.PALETTE["red_strong"])

    # BioIR paired speedup annotations at 2k_30gd.
    b2_2k = float(by_tm[("2k_30gd", "boltz2")]["cold_s"])
    bb2_2k = float(by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"])
    of3_2k = float(by_tm[("2k_30gd", "openfold3")]["cold_s"])
    bof3_2k = float(by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"])
    ax_time.annotate(
        f"{b2_2k / bb2_2k:.2f}× vs B2",
        xy=(x_two[0] + offsets[2], bb2_2k + 62.0),
        xytext=(x_two[0] + offsets[2] - 0.05, 515.0),
        ha="center",
        va="bottom",
        fontsize=10.8,
        fontweight="bold",
        color=fs.PALETTE["blue_secondary"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["blue_secondary"], "lw": 1.4},
    )
    ax_time.annotate(
        f"{of3_2k / bof3_2k:.2f}× vs OF3\n(BF16 / FP32)",
        xy=(x_two[0] + offsets[4], bof3_2k + 62.0),
        xytext=(x_two[0] + offsets[4] + 0.02, 665.0),
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=fs.PALETTE["teal"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["teal"], "lw": 1.4},
    )

    ax_time.set_xticks(x_two)
    ax_time.set_xticklabels(["2k_30gd\n(2,248 tokens)", "4k_10fd\n(3,802 tokens)"])
    ax_time.set_ylim(0.0, 960.0)
    ax_time.set_xlim(-0.52, len(two_targets) - 0.48)
    ax_time.set_ylabel("Cold end-to-end time (s)")
    ax_time.set_title("(b) Cold compute time (includes compile on run 1)", pad=10)
    fs.light_grid(ax_time, "y")

    # ---------------- Panel (c): TM-score ----------------
    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(MODELS):
            r = by_tm[(t_key, spec["key"])]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                val = float(r["tm_score"])
                ax_tm.bar(xp, val, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                ax_tm.text(xp, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=10.2, color=fs.INK)
            else:
                ax_tm.scatter([xp], [0.525], marker="X", s=90, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_tm.text(xp, 0.545, "OOM", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=fs.PALETTE["red_strong"])

    ax_tm.set_xticks(x_two)
    ax_tm.set_xticklabels(["2k_30gd\n(2,248 tokens)", "4k_10fd\n(3,802 tokens)"])
    ax_tm.set_ylim(0.50, 1.07)
    ax_tm.set_xlim(-0.52, len(two_targets) - 0.48)
    ax_tm.set_ylabel("USalign TM-score (top model)")
    ax_tm.set_title("(c) Global fold accuracy (TM-score, higher is better)", pad=10)
    fs.light_grid(ax_tm, "y")

    # ---------------- Panel (d): CA lDDT ----------------
    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(MODELS):
            r = by_tm[(t_key, spec["key"])]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                val = float(r["lddt"])
                rmsd = float(r["rmsd"])
                ax_lddt.bar(xp, val, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                ax_lddt.text(xp, val + 0.006, f"{val:.3f}", ha="center", va="bottom", fontsize=10.2, color=fs.INK)
                ax_lddt.text(xp, val - 0.015, f"{rmsd:.1f}Å", ha="center", va="top", fontsize=9.2, fontweight="bold", color="white")
            else:
                ax_lddt.scatter([xp], [0.672], marker="X", s=90, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_lddt.text(xp, 0.688, "OOM", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=fs.PALETTE["red_strong"])

    ax_lddt.set_xticks(x_two)
    ax_lddt.set_xticklabels(["2k_30gd\n(2,248 tokens)", "4k_10fd\n(3,802 tokens)"])
    ax_lddt.set_ylim(0.65, 1.02)
    ax_lddt.set_xlim(-0.52, len(two_targets) - 0.48)
    ax_lddt.set_ylabel("CA lDDT (bar text: CA RMSD in Å)")
    ax_lddt.set_title("(d) Local accuracy (CA lDDT and RMSD)", pad=10)
    fs.light_grid(ax_lddt, "y")

    return fs.save(fig, out_dir, STEM)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot five-model official baseline figures on RTX PRO 6000.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to audited official_baselines JSON.")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to write PNG and PDF outputs.")
    args = p.parse_args(argv)
    doc = load_data(args.data)
    draw(doc, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
