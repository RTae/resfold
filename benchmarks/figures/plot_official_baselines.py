"""Plot audited 5-model official baselines on fuse3 RTX PRO 6000 (9 real assemblies).

Reads ``benchmarks/result-data/official_baselines_pro6000.json`` and writes
five focused ``figures4papers`` PNG (300 dpi with header and footnotes) and
header-free PDF figures using ``figstyle.py``:

- ``fig-official-baselines-ceilings``
- ``fig-official-baselines-memory``
- ``fig-official-baselines-time``
- ``fig-official-baselines-accuracy``
- ``fig-official-baselines-pareto``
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
from matplotlib.patches import Patch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000.json"
STEMS: tuple[str, ...] = (
    "fig-official-baselines-ceilings",
    "fig-official-baselines-memory",
    "fig-official-baselines-time",
    "fig-official-baselines-accuracy",
    "fig-official-baselines-pareto",
)
TITLES: dict[str, str] = {
    "fig-official-baselines-ceilings": "Official five-model length ceiling map (2k to 32k)",
    "fig-official-baselines-memory": "Official five-model peak GPU memory",
    "fig-official-baselines-time": "Official five-model cold end-to-end time",
    "fig-official-baselines-accuracy": "Official five-model fold accuracy (global vs. local)",
    "fig-official-baselines-pareto": "Official baselines: runtime vs. fold accuracy",
}

MODELS: tuple[dict[str, Any], ...] = (
    {
        "key": "af3",
        "precision": "official",
        "label": "Official AF3 (BF16, 10 rec.)",
        "short": "Official AF3\n(BF16, 10 rec.)",
        "color": fs.PALETTE["red_strong"],
        "is_xla": True,
    },
    {
        "key": "boltz2",
        "precision": "bf16-mixed",
        "label": "Native Boltz-2 (bf16-mixed)",
        "short": "Native Boltz-2\n(bf16-mixed)",
        "color": fs.PALETTE["blue_main"],
        "is_xla": False,
    },
    {
        "key": "bioir_boltz2",
        "precision": "bf16-mixed",
        "label": "BioIR Boltz-2 (bf16-mixed)",
        "short": "BioIR Boltz-2\n(bf16-mixed)",
        "color": fs.PALETTE["blue_secondary"],
        "is_xla": False,
    },
    {
        "key": "openfold3",
        "precision": "32-true",
        "label": "Native OpenFold3 (32-true)",
        "short": "Native OpenFold3\n(32-true)",
        "color": fs.PALETTE["green_4"],
        "is_xla": False,
    },
    {
        "key": "bioir_openfold3",
        "precision": "bf16-mixed",
        "label": "BioIR OpenFold3 (bf16-mixed)",
        "short": "BioIR OpenFold3\n(bf16-mixed)",
        "color": fs.PALETTE["teal"],
        "is_xla": False,
    },
)


def load_data(path: Path = DEFAULT_DATA) -> dict[str, Any]:
    """Load audited five-model official baseline summary JSON."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _index_rows(doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    expected_precision = {spec["key"]: spec["precision"] for spec in MODELS}
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in doc["rows"]:
        if int(row.get("seed", 1)) != 1:
            continue
        model_key = str(row["model"])
        exp_prec = expected_precision.get(model_key)
        if exp_prec is None or str(row.get("precision")) != exp_prec:
            continue
        key = (str(row["target"]), model_key)
        if key in indexed:
            raise ValueError(f"Duplicate seed=1 baseline row for {key}")
        indexed[key] = row
    return indexed


def _fmt_bracket(ceil_entry: dict[str, Any]) -> str:
    fit = ceil_entry.get("largest_fit_tokens")
    oom = ceil_entry.get("smallest_oom_tokens")
    if fit is not None and oom is not None:
        return f"[{int(fit):,}, {int(oom):,})"
    return str(ceil_entry["bracket"])


def _subtitle(doc: dict[str, Any]) -> str:
    prov = doc["provenance"]
    hw = prov["hardware"]
    wl = prov["workload"]
    rec = wl["recycles"]
    usable_vram = float(hw["usable_vram_gib"])
    seed = wl.get("seed", wl.get("seeds", [1])[0])
    return (
        f"{hw['node']} RTX PRO 6000 ({usable_vram:.1f} GiB usable) · "
        f"Seed {seed}, {wl['samples']}x{wl['steps']} steps, cold · "
        f"AF3 {rec['af3']} / others {rec['boltz2']} rec."
    )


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
    b2_2k_mem = float(by_tm[("2k_30gd", "boltz2")]["peak_allocated_gib"])
    bb2_2k_mem = float(by_tm[("2k_30gd", "bioir_boltz2")]["peak_allocated_gib"])
    of3_2k_mem = float(by_tm[("2k_30gd", "openfold3")]["peak_allocated_gib"])
    bof3_2k_mem = float(by_tm[("2k_30gd", "bioir_openfold3")]["peak_allocated_gib"])
    b2_2k = float(by_tm[("2k_30gd", "boltz2")]["cold_s"])
    bb2_2k = float(by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"])
    of3_2k = float(by_tm[("2k_30gd", "openfold3")]["cold_s"])
    bof3_2k = float(by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"])
    print(f"  BioIR Boltz-2 2k alloc reduction vs Native Boltz-2: {(1.0 - bb2_2k_mem / b2_2k_mem) * 100:.1f}%")
    print(f"  BioIR OpenFold3 2k alloc reduction vs Native OpenFold3: {(1.0 - bof3_2k_mem / of3_2k_mem) * 100:.1f}%")
    print(f"  BioIR Boltz-2 2k speedup vs Native Boltz-2: {b2_2k / bb2_2k:.2f}x")
    print(f"  BioIR OpenFold3 2k speedup vs Native OpenFold3 (bf16 vs 32-true): {of3_2k / bof3_2k:.2f}x")


def _draw_ceilings(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-ceilings"
    targets = doc["targets"]
    ceilings = doc["ceilings"]
    usable_vram = float(doc["provenance"]["hardware"]["usable_vram_gib"])

    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    fs.header(fig, TITLES[stem], _subtitle(doc))
    fs.footnote(
        fig,
        f"*AF3 reports XLA peak_bytes_in_use; PyTorch reports alloc (fit) & resv (OOM) inside {usable_vram:.2f} GiB usable VRAM.",
        "Stop-after-OOM ceiling brackets: all 5 baselines fail by 8k_8vb4 (8,256 tokens), leaving 12k to 32k unreachable.",
    )

    legend_handles = [
        Patch(facecolor=fs.tint(fs.PALETTE["blue_main"], 0.25), edgecolor=fs.PALETTE["blue_main"], linewidth=1.6, label="Fit (PyTorch alloc GiB)"),
        Patch(facecolor="white", edgecolor=fs.PALETTE["red_strong"], hatch="///", linewidth=1.6, label="Fit (AF3 XLA in-use*)"),
        Patch(facecolor=fs.PALETTE["red_1"], edgecolor=fs.PALETTE["red_strong"], linewidth=1.6, label="GPU OOM"),
        Patch(facecolor="#F2F2F2", edgecolor=fs.PALETTE["neutral"], hatch="...", linewidth=1.2, label="Skipped after OOM"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.54, 0.875), ncol=4, frameon=False, fontsize=12.0, columnspacing=1.8)
    fig.subplots_adjust(left=0.195, right=0.985, top=0.77, bottom=0.215)

    n_rows = len(MODELS)
    cell_w = 0.86
    cell_h = 0.74
    for r_idx, spec in enumerate(MODELS):
        y = n_rows - 1 - r_idx
        m_key = spec["key"]
        for c_idx, tgt in enumerate(targets):
            t_key = tgt["target"]
            row = by_tm[(t_key, m_key)]
            st = row["status"]
            x0 = c_idx - cell_w / 2.0
            y0 = y - cell_h / 2.0
            if st == "fit":
                if spec["is_xla"]:
                    ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, facecolor="white", edgecolor=spec["color"], hatch="///", linewidth=1.8, zorder=2))
                    label = f"FIT\n{float(row['xla_peak_in_use_gib']):.1f}*"
                    ax.text(
                        c_idx,
                        y,
                        label,
                        ha="center",
                        va="center",
                        fontsize=9.6,
                        fontweight="bold",
                        color=spec["color"],
                        bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.94},
                        zorder=4,
                    )
                else:
                    ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, facecolor=fs.tint(spec["color"], 0.22), edgecolor=spec["color"], linewidth=1.8, zorder=2))
                    label = f"FIT\n{float(row['peak_allocated_gib']):.1f} GiB"
                    ax.text(c_idx, y, label, ha="center", va="center", fontsize=10.0, fontweight="bold", color=fs.INK, zorder=4)
            elif st == "oom":
                ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, facecolor=fs.PALETTE["red_1"], edgecolor=fs.PALETTE["red_strong"], linewidth=1.8, zorder=2))
                if spec["is_xla"]:
                    label = "OOM\nXLA pool"
                else:
                    label = f"OOM\n{float(row['peak_reserved_gib']):.1f} resv"
                ax.text(c_idx, y, label, ha="center", va="center", fontsize=9.8, fontweight="bold", color=fs.PALETTE["red_strong"], zorder=4)
            else:
                ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, facecolor="#F3F3F3", edgecolor=fs.PALETTE["neutral"], hatch="...", linewidth=1.1, zorder=2))
                ax.text(c_idx, y, "Skip", ha="center", va="center", fontsize=10.0, color=fs.MUTED, zorder=4)

        tok_fmt = _fmt_bracket(ceilings[m_key])
        ax.text(len(targets) - 0.30, y, tok_fmt, ha="left", va="center", fontsize=11.0, fontweight="bold", color=spec["color"])

    ax.axvline(2.5, color=fs.PALETTE["dark"], ls="--", lw=1.5, ymin=0.04, ymax=0.90, zorder=3)
    ax.text(1.0, n_rows - 0.36, "Tested fits & OOM wall", ha="center", va="bottom", fontsize=11.2, fontweight="bold", color=fs.INK)
    ax.text(5.5, n_rows - 0.36, "Skipped after OOM (12k to 32k)", ha="center", va="bottom", fontsize=11.2, color=fs.MUTED)
    ax.text(len(targets) - 0.30, n_rows - 0.36, "Ceiling [fit, OOM)", ha="left", va="bottom", fontsize=11.2, fontweight="bold", color=fs.INK)

    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels([f"{t['target']}\n({t['tokens']:,})" for t in targets], fontsize=10.6)
    ax.set_yticks([n_rows - 1 - i for i in range(n_rows)])
    ax.set_yticklabels([spec["short"] for spec in MODELS], fontsize=11.2)
    for tick_label, spec in zip(ax.get_yticklabels(), MODELS, strict=True):
        tick_label.set_color(spec["color"])
        tick_label.set_fontweight("bold")

    ax.set_xlim(-0.55, len(targets) + 1.35)
    ax.set_ylim(-0.55, n_rows - 0.05)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    return fs.save(fig, out_dir, stem)


def _draw_memory(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-memory"
    usable_vram = float(doc["provenance"]["hardware"]["usable_vram_gib"])

    fig, ax = plt.subplots(figsize=(11.4, 7.0))
    fs.header(fig, TITLES[stem], _subtitle(doc))
    fs.footnote(
        fig,
        "*AF3 reports XLA peak_bytes_in_use (hatched); PyTorch reports allocated (solid) & reserved (cap).",
        "Never ratio XLA to PyTorch. Reserved caps near 95 GiB reflect allocator fragmentation.",
    )

    model_handles = [Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.3, label=spec["label"]) for spec in MODELS]
    enc_handles = [
        Patch(facecolor=fs.PALETTE["neutral"], edgecolor="black", linewidth=1.3, label="PyTorch alloc (primary)"),
        Patch(facecolor="white", edgecolor="black", linewidth=1.5, label="PyTorch reserved cap"),
        Patch(facecolor="white", edgecolor=fs.PALETTE["red_strong"], hatch="///", linewidth=1.6, label="AF3 XLA in-use*"),
        Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=10, label="GPU OOM"),
    ]
    fig.legend(handles=model_handles, loc="upper center", bbox_to_anchor=(0.52, 0.865), ncol=3, frameon=False, fontsize=11.4, columnspacing=1.2)
    fig.legend(handles=enc_handles, loc="upper center", bbox_to_anchor=(0.52, 0.785), ncol=4, frameon=False, fontsize=11.0, columnspacing=1.2)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.71, bottom=0.22)

    mem_targets = ("2k_30gd", "4k_10fd", "8k_8vb4")
    x_mem = np.arange(len(mem_targets), dtype=float)
    bar_w = 0.145
    offsets = (np.arange(len(MODELS)) - 2.0) * (bar_w + 0.012)

    ax.axhline(usable_vram, color=fs.PALETTE["dark"], ls="--", lw=1.6, zorder=1)
    ax.text(-0.44, usable_vram + 2.0, f"Usable VRAM ({usable_vram:.1f} GiB)", fontsize=11.0, color=fs.PALETTE["dark"], ha="left", va="bottom")

    for t_idx, t_key in enumerate(mem_targets):
        for m_idx, spec in enumerate(MODELS):
            r = by_tm[(t_key, spec["key"])]
            xp = x_mem[t_idx] + offsets[m_idx]
            st = r["status"]
            if spec["is_xla"]:
                if st == "fit":
                    val = float(r["xla_peak_in_use_gib"])
                    ax.bar(xp, val, width=bar_w, facecolor="white", edgecolor=spec["color"], hatch="///", linewidth=1.8, zorder=3)
                    ax.text(xp, val + 1.8, f"{val:.1f}*", ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=spec["color"])
                elif st == "oom":
                    ax.scatter([xp], [usable_vram], marker="X", s=100, color=spec["color"], edgecolor="black", lw=0.8, zorder=5)
                    ax.text(xp, usable_vram + 2.5, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=spec["color"])
            else:
                if st == "fit":
                    alloc = float(r["peak_allocated_gib"])
                    resv = float(r["peak_reserved_gib"])
                    ax.bar(xp, resv, width=bar_w, facecolor="none", edgecolor=spec["color"], linewidth=1.6, zorder=2)
                    ax.bar(xp, alloc, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                    txt_y = 0.5 * (alloc + resv) if resv > 75.0 else resv + 1.8
                    txt_va = "center" if resv > 75.0 else "bottom"
                    ax.text(xp, txt_y, f"{alloc:.1f}", ha="center", va=txt_va, fontsize=10.8, color=fs.INK)
                elif st == "oom":
                    resv = float(r["peak_reserved_gib"]) if r.get("peak_reserved_gib") is not None else usable_vram
                    ax.scatter([xp], [resv], marker="X", s=100, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                    ax.text(xp, usable_vram + 2.5, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.PALETTE["red_strong"])

    b2_alloc = float(by_tm[("2k_30gd", "boltz2")]["peak_allocated_gib"])
    bb2_alloc = float(by_tm[("2k_30gd", "bioir_boltz2")]["peak_allocated_gib"])
    bb2_resv = float(by_tm[("2k_30gd", "bioir_boltz2")]["peak_reserved_gib"])
    of3_alloc = float(by_tm[("2k_30gd", "openfold3")]["peak_allocated_gib"])
    bof3_alloc = float(by_tm[("2k_30gd", "bioir_openfold3")]["peak_allocated_gib"])
    bof3_resv = float(by_tm[("2k_30gd", "bioir_openfold3")]["peak_reserved_gib"])

    ax.annotate(
        f"-{(1.0 - bb2_alloc / b2_alloc) * 100:.1f}%\nalloc",
        xy=(x_mem[0] + offsets[2], bb2_resv + 10.0),
        xytext=(x_mem[0] + offsets[2], 78.0),
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=fs.PALETTE["blue_secondary"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["blue_secondary"], "lw": 1.3},
    )
    ax.annotate(
        f"-{(1.0 - bof3_alloc / of3_alloc) * 100:.1f}%\nalloc",
        xy=(x_mem[0] + offsets[4], bof3_resv + 10.0),
        xytext=(x_mem[0] + offsets[4], 78.0),
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=fs.PALETTE["teal"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["teal"], "lw": 1.3},
    )

    ax.set_xticks(x_mem)
    ax.set_xticklabels(["2k_30gd\n(2,248 tokens)", "4k_10fd\n(3,802 tokens)", "8k_8vb4\n(8,256 tokens)"])
    ax.set_ylim(0.0, 116.0)
    ax.set_xlim(-0.50, len(mem_targets) - 0.50)
    ax.set_ylabel("Peak GPU memory (GiB)")
    fs.light_grid(ax, "y")
    return fs.save(fig, out_dir, stem)


def _draw_time(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-time"
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fs.header(fig, TITLES[stem], _subtitle(doc))
    tok_ratio = int(by_tm[("4k_10fd", "af3")]["tokens"]) / int(by_tm[("2k_30gd", "af3")]["tokens"])
    growths = [
        float(by_tm[("4k_10fd", spec["key"])]["cold_s"]) / float(by_tm[("2k_30gd", spec["key"])]["cold_s"])
        for spec in MODELS
        if by_tm[("4k_10fd", spec["key"])]["status"] == "fit" and by_tm[("2k_30gd", spec["key"])]["status"] == "fit"
    ]
    fs.footnote(
        fig,
        "All times are single-run cold durations (repeats=1, includes first-run compile).",
        f"From 2k to 4k ({tok_ratio:.2f}x tokens), cold end-to-end time grows {min(growths):.2f}x to {max(growths):.2f}x across fitting models.",
    )

    handles = [Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.3, label=spec["label"]) for spec in MODELS]
    handles.append(Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=10, label="GPU OOM"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.865), ncol=3, frameon=False, fontsize=11.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.755, bottom=0.22)

    two_targets = ("2k_30gd", "4k_10fd")
    x_two = np.arange(len(two_targets), dtype=float)
    bar_w = 0.14
    offsets = (np.arange(len(MODELS)) - 2.0) * (bar_w + 0.015)

    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(MODELS):
            m_key = spec["key"]
            r = by_tm[(t_key, m_key)]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                val = float(r["cold_s"])
                ax.bar(xp, val, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                if t_key == "4k_10fd":
                    val_2k = float(by_tm[("2k_30gd", m_key)]["cold_s"])
                    lbl = f"{val:.1f}\n({val / val_2k:.2f}× 2k)"
                else:
                    lbl = f"{val:.1f}"
                ax.text(xp, val + 16.0, lbl, ha="center", va="bottom", fontsize=10.6, color=fs.INK)
            else:
                ax.scatter([xp], [32.0], marker="X", s=100, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax.text(xp, 58.0, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.PALETTE["red_strong"])

    b2_2k = float(by_tm[("2k_30gd", "boltz2")]["cold_s"])
    bb2_2k = float(by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"])
    of3_2k = float(by_tm[("2k_30gd", "openfold3")]["cold_s"])
    bof3_2k = float(by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"])
    ax.annotate(
        f"{b2_2k / bb2_2k:.2f}× vs B2",
        xy=(x_two[0] + offsets[2], bb2_2k + 65.0),
        xytext=(x_two[0] + offsets[2] - 0.04, 520.0),
        ha="center",
        va="bottom",
        fontsize=11.0,
        fontweight="bold",
        color=fs.PALETTE["blue_secondary"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["blue_secondary"], "lw": 1.4},
    )
    ax.annotate(
        f"{of3_2k / bof3_2k:.2f}× vs OF3\n(BF16 / FP32)",
        xy=(x_two[0] + offsets[4], bof3_2k + 65.0),
        xytext=(x_two[0] + offsets[4] + 0.02, 675.0),
        ha="center",
        va="bottom",
        fontsize=10.8,
        fontweight="bold",
        color=fs.PALETTE["teal"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["teal"], "lw": 1.4},
    )

    ax.set_xticks(x_two)
    ax.set_xticklabels(["2k_30gd\n(2,248 tokens)", "4k_10fd\n(3,802 tokens)"])
    ax.set_ylim(0.0, 990.0)
    ax.set_xlim(-0.52, len(two_targets) - 0.48)
    ax.set_ylabel("Cold end-to-end time (s)")
    fs.light_grid(ax, "y")
    return fs.save(fig, out_dir, stem)


def _draw_accuracy(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-accuracy"
    fig, (ax_tm, ax_lddt) = plt.subplots(1, 2, figsize=(14.0, 6.6))
    fs.header(fig, TITLES[stem], _subtitle(doc))
    fs.footnote(
        fig,
        "Top-ranked model out of 5 samples against experimental biological assembly mmCIF (CCP4 MonLib geometry scored).",
        "Official AF3 runs 10 trunk recycles, compared with 3 recycles on all four open-weight models.",
    )

    handles = [Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.3, label=spec["label"]) for spec in MODELS]
    handles.append(Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=10, label="GPU OOM"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.872), ncol=3, frameon=False, fontsize=11.6, columnspacing=1.5)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.69, bottom=0.22, wspace=0.20)

    two_targets = ("2k_30gd", "4k_10fd")
    x_two = np.arange(len(two_targets), dtype=float)
    bar_w = 0.145
    offsets = (np.arange(len(MODELS)) - 2.0) * (bar_w + 0.012)

    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(MODELS):
            r = by_tm[(t_key, spec["key"])]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                tm = float(r["tm_score"])
                lddt = float(r["lddt"])
                rmsd = float(r["rmsd"])
                ax_tm.bar(xp, tm, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                ax_tm.text(xp, tm + 0.008, f"{tm:.3f}", ha="center", va="bottom", fontsize=10.5, color=fs.INK)

                ax_lddt.bar(xp, lddt, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                ax_lddt.text(xp, lddt + 0.006, f"{lddt:.3f}", ha="center", va="bottom", fontsize=10.5, color=fs.INK)
                ax_lddt.text(xp, lddt - 0.016, f"{rmsd:.1f}Å", ha="center", va="top", fontsize=9.4, fontweight="bold", color="white")
            else:
                ax_tm.scatter([xp], [0.526], marker="X", s=95, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_tm.text(xp, 0.548, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.PALETTE["red_strong"])

                ax_lddt.scatter([xp], [0.672], marker="X", s=95, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_lddt.text(xp, 0.688, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.PALETTE["red_strong"])

    for ax in (ax_tm, ax_lddt):
        ax.set_xticks(x_two)
        ax.set_xticklabels(["2k_30gd\n(2,248 tokens)", "4k_10fd\n(3,802 tokens)"])
        ax.set_xlim(-0.52, len(two_targets) - 0.48)
        fs.light_grid(ax, "y")

    ax_tm.set_ylim(0.50, 1.07)
    ax_tm.set_ylabel("USalign TM-score (top model)")
    ax_tm.set_title("(a) Global fold accuracy (TM-score, higher is better)", pad=10)

    ax_lddt.set_ylim(0.65, 1.02)
    ax_lddt.set_ylabel("CA lDDT (bar text: CA RMSD in Å)")
    ax_lddt.set_title("(b) Local accuracy (CA lDDT and RMSD)", pad=10)
    return fs.save(fig, out_dir, stem)


def _draw_pareto(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-pareto"
    b2_x, b2_y = float(by_tm[("2k_30gd", "boltz2")]["cold_s"]), float(by_tm[("2k_30gd", "boltz2")]["tm_score"])
    bb2_x, bb2_y = float(by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"]), float(by_tm[("2k_30gd", "bioir_boltz2")]["tm_score"])
    of3_x, of3_y = float(by_tm[("2k_30gd", "openfold3")]["cold_s"]), float(by_tm[("2k_30gd", "openfold3")]["tm_score"])
    bof3_x, bof3_y = float(by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"]), float(by_tm[("2k_30gd", "bioir_openfold3")]["tm_score"])
    b2_ratio = b2_x / bb2_x
    of3_ratio = of3_x / bof3_x

    fig, ax = plt.subplots(figsize=(11.4, 6.8))
    fs.header(fig, TITLES[stem], _subtitle(doc))
    fs.footnote(
        fig,
        "Filled circles mark 2k_30gd (2,248); hollow diamonds mark 4k_10fd (3,802). Native models OOM at 4k.",
        f"Dashed paths trace 2k to 4k; BioIR accelerates OF3 by {of3_ratio:.2f}x (BF16 vs. 32-true) and Boltz-2 by {b2_ratio:.2f}x at matching TM-score.",
    )

    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=spec["color"], markeredgecolor="black", markersize=9.5, label=spec["label"])
        for spec in MODELS
    ]
    handles.extend([
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=fs.PALETTE["dark"], markeredgecolor="black", markersize=9.5, label="2k_30gd (2,248)"),
        Line2D([0], [0], marker="D", linestyle="None", markerfacecolor="white", markeredgecolor=fs.PALETTE["dark"], markeredgewidth=2.0, markersize=8.5, label="4k_10fd (3,802)"),
    ])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.862), ncol=3, frameon=False, fontsize=11.0, columnspacing=1.1)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.725, bottom=0.225)

    ax.text(
        0.02,
        0.955,
        "← Faster, higher TM-score ↑",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color=fs.PALETTE["dark"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F7F7", "edgecolor": fs.PALETTE["neutral"], "lw": 1.0},
    )

    offsets_2k = {
        "af3": (-14, -4, "right", "center"),
        "boltz2": (12, 8, "left", "bottom"),
        "bioir_boltz2": (0, 14, "center", "bottom"),
        "openfold3": (14, -4, "left", "center"),
        "bioir_openfold3": (-4, 14, "left", "bottom"),
    }
    offsets_4k = {
        "af3": (0, 14, "center", "bottom"),
        "bioir_boltz2": (12, -10, "left", "top"),
        "bioir_openfold3": (10, -14, "left", "top"),
    }
    short_names = {
        "af3": "Official AF3",
        "boltz2": "Native Boltz-2",
        "bioir_boltz2": "BioIR Boltz-2",
        "openfold3": "Native OpenFold3",
        "bioir_openfold3": "BioIR OpenFold3",
    }

    for spec in MODELS:
        m_key = spec["key"]
        color = spec["color"]
        r2 = by_tm[("2k_30gd", m_key)]
        r4 = by_tm[("4k_10fd", m_key)]
        x2, y2 = float(r2["cold_s"]), float(r2["tm_score"])
        ax.scatter([x2], [y2], marker="o", s=165, facecolor=color, edgecolor="black", linewidth=1.4, zorder=5)
        dx, dy, ha, va = offsets_2k[m_key]
        ax.annotate(
            f"{short_names[m_key]} (2k)\n{x2:.1f} s, {y2:.3f}",
            xy=(x2, y2),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=9.8,
            fontweight="bold",
            color=color,
            zorder=6,
        )
        if r4["status"] == "fit":
            x4, y4 = float(r4["cold_s"]), float(r4["tm_score"])
            ax.scatter([x4], [y4], marker="D", s=145, facecolor="white", edgecolor=color, linewidth=2.3, zorder=5)
            ax.annotate(
                "",
                xy=(x4, y4),
                xytext=(x2, y2),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6, "ls": "--", "shrinkA": 9, "shrinkB": 9},
                zorder=3,
            )
            dx4, dy4, ha4, va4 = offsets_4k[m_key]
            ax.annotate(
                f"{short_names[m_key]} (4k)\n{x4:.1f} s, {y4:.3f}",
                xy=(x4, y4),
                xytext=(dx4, dy4),
                textcoords="offset points",
                ha=ha4,
                va=va4,
                fontsize=9.8,
                color=color,
                zorder=6,
            )

    ax.annotate(
        "",
        xy=(bb2_x, bb2_y),
        xytext=(b2_x, b2_y),
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["blue_secondary"], "lw": 1.8, "shrinkA": 10, "shrinkB": 10},
        zorder=4,
    )
    ax.text(0.5 * (b2_x + bb2_x), 0.5 * (b2_y + bb2_y) + 0.008, f"{b2_ratio:.2f}×", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color=fs.PALETTE["blue_secondary"])

    ax.annotate(
        "",
        xy=(bof3_x, bof3_y),
        xytext=(of3_x, of3_y),
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["teal"], "lw": 1.8, "shrinkA": 10, "shrinkB": 10},
        zorder=4,
    )
    ax.text(0.5 * (of3_x + bof3_x), 0.5 * (of3_y + bof3_y) + 0.008, f"{of3_ratio:.2f}× (BF16/FP32)", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color=fs.PALETTE["teal"])

    ax.set_xlim(0.0, 910.0)
    ax.set_ylim(0.57, 1.05)
    ax.set_xlabel("Cold end-to-end time (s)")
    ax.set_ylabel("USalign TM-score (top model)")
    fs.light_grid(ax, "y")
    ax.grid(axis="x", color=fs.PALETTE["neutral"], lw=0.7, alpha=0.55)
    return fs.save(fig, out_dir, stem)


def draw(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render all five official baseline figures in ``figures4papers`` style."""
    fs.apply()
    by_tm = _index_rows(doc)
    _print_audited_summary(doc, by_tm)
    written: list[Path] = []
    written.extend(_draw_ceilings(doc, by_tm, out_dir))
    written.extend(_draw_memory(doc, by_tm, out_dir))
    written.extend(_draw_time(doc, by_tm, out_dir))
    written.extend(_draw_accuracy(doc, by_tm, out_dir))
    written.extend(_draw_pareto(doc, by_tm, out_dir))
    return written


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
