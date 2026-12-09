"""Plot audited 5-model official baselines on fuse3 RTX PRO 6000 (9 real assemblies).

Reads ``benchmarks/result-data/official_baselines_pro6000.json`` (5 seeds on
``2k_30gd`` and ``4k_10fd``, plus ``8k_8vb4`` to ``32k_9e7z`` stop-after-OOM
ceilings) and writes five focused ``figures4papers`` PNG (300 dpi with header
and footnotes) and header-free PDF figures using ``figstyle.py``:

- ``fig-official-baselines-ceilings``
- ``fig-official-baselines-memory``
- ``fig-official-baselines-time``
- ``fig-official-baselines-accuracy``
- ``fig-official-baselines-pareto``
"""

from __future__ import annotations

import argparse
import json
import statistics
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
    "fig-official-baselines-time": "Official five-model cold end-to-end time (n=5)",
    "fig-official-baselines-accuracy": "Official five-model fold accuracy and covalent geometry (n=5)",
    "fig-official-baselines-pareto": "Official baselines: runtime vs. fold accuracy (n=5)",
}

# Fixed baseline colors from figstyle.PROGRAM / PALETTE (distinct from ResFold blues/greens).
MODELS: tuple[dict[str, Any], ...] = (
    {
        "key": "af3",
        "precision": "official",
        "label": "Official AF3 (BF16, 10 rec.)",
        "short": "Official AF3\n(BF16, 10 rec.)",
        "color": fs.PROGRAM["official AF3"],
        "is_xla": True,
    },
    {
        "key": "boltz2",
        "precision": "bf16-mixed",
        "label": "Native Boltz-2 (bf16-mixed)",
        "short": "Native Boltz-2\n(bf16-mixed)",
        "color": fs.PROGRAM["native Boltz-2"],
        "is_xla": False,
    },
    {
        "key": "bioir_boltz2",
        "precision": "bf16-mixed",
        "label": "BioIR Boltz-2 (bf16-mixed)",
        "short": "BioIR Boltz-2\n(bf16-mixed)",
        "color": fs.PROGRAM["BioIR Boltz-2"],
        "is_xla": False,
    },
    {
        "key": "openfold3",
        "precision": "32-true",
        "label": "Native OpenFold3 (32-true)",
        "short": "Native OpenFold3\n(32-true)",
        "color": fs.PROGRAM["native OpenFold3"],
        "is_xla": False,
    },
    {
        "key": "bioir_openfold3",
        "precision": "bf16-mixed",
        "label": "BioIR OpenFold3 (bf16-mixed)",
        "short": "BioIR OpenFold3\n(bf16-mixed)",
        "color": fs.PALETTE["violet"],
        "is_xla": False,
    },
)


def load_data(path: Path = DEFAULT_DATA) -> dict[str, Any]:
    """Load audited five-model official baseline summary JSON."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _stats(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    return {
        "n": float(len(vals)),
        "median": float(statistics.median(vals)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def _aggregate_groups(doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate all seeds per ``(target, model)`` directly from ``doc['rows']``."""
    expected_precision = {spec["key"]: spec["precision"] for spec in MODELS}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_seeds: dict[tuple[str, str], set[int]] = {}
    for row in doc["rows"]:
        model_key = str(row["model"])
        exp_prec = expected_precision.get(model_key)
        if exp_prec is None or str(row.get("precision")) != exp_prec:
            continue
        key = (str(row["target"]), model_key)
        seed = int(row.get("seed", 1))
        if seed in seen_seeds.setdefault(key, set()):
            raise ValueError(f"Duplicate baseline row for {(key[0], key[1], seed)}")
        seen_seeds[key].add(seed)
        grouped.setdefault(key, []).append(row)

    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for key, rows in grouped.items():
        rows_sorted = sorted(rows, key=lambda r: int(r.get("seed", 1)))
        fit_rows = [r for r in rows_sorted if r.get("status") == "fit"]
        oom_rows = [r for r in rows_sorted if r.get("status") == "oom"]
        if fit_rows:
            status = "fit"
            mem_rows = fit_rows
        elif oom_rows:
            status = "oom"
            mem_rows = oom_rows
        else:
            status = str(rows_sorted[0].get("status", "skipped"))
            mem_rows = []

        agg[key] = {
            "target": key[0],
            "model": key[1],
            "tokens": int(rows_sorted[0]["tokens"]),
            "status": status,
            "n_total": len(rows_sorted),
            "n_fit": len(fit_rows),
            "n_oom": len(oom_rows),
            "cold_s": _stats([float(r["cold_s"]) for r in fit_rows if r.get("cold_s") is not None]),
            "tm_score": _stats([float(r["tm_score"]) for r in fit_rows if r.get("tm_score") is not None]),
            "lddt": _stats([float(r["lddt"]) for r in fit_rows if r.get("lddt") is not None]),
            "rmsd": _stats([float(r["rmsd"]) for r in fit_rows if r.get("rmsd") is not None]),
            "clashes_top": _stats([float(r["clashes_top"]) for r in fit_rows if r.get("clashes_top") is not None]),
            "bond_outliers_top": _stats(
                [float(r["bond_outliers_top"]) for r in fit_rows if r.get("bond_outliers_top") is not None]
            ),
            "peak_allocated_gib": _stats(
                [float(r["peak_allocated_gib"]) for r in mem_rows if r.get("peak_allocated_gib") is not None]
            ),
            "peak_reserved_gib": _stats(
                [float(r["peak_reserved_gib"]) for r in mem_rows if r.get("peak_reserved_gib") is not None]
            ),
            "xla_peak_in_use_gib": _stats(
                [float(r["xla_peak_in_use_gib"]) for r in mem_rows if r.get("xla_peak_in_use_gib") is not None]
            ),
        }
    return agg


def _fmt_bracket(ceil_entry: dict[str, Any]) -> str:
    fit = ceil_entry.get("largest_fit_tokens")
    oom = ceil_entry.get("smallest_oom_tokens")
    if fit is not None and oom is not None:
        return f"[{int(fit):,}, {int(oom):,})"
    return str(ceil_entry["bracket"])


def _seed_count_2k(by_tm: dict[tuple[str, str], dict[str, Any]]) -> int:
    counts = [by_tm[("2k_30gd", spec["key"])]["n_total"] for spec in MODELS if ("2k_30gd", spec["key"]) in by_tm]
    return min(counts) if counts else 1


def _subtitle(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]]) -> str:
    prov = doc["provenance"]
    hw = prov["hardware"]
    wl = prov["workload"]
    rec = wl["recycles"]
    usable_vram = float(hw["usable_vram_gib"])
    n_seeds = _seed_count_2k(by_tm)
    return (
        f"{hw['node']} RTX PRO 6000 ({usable_vram:.1f} GiB usable) · "
        f"n={n_seeds} seeds on 2k/4k, {wl['samples']}x{wl['steps']} steps, cold · "
        f"AF3 {rec['af3']} / others {rec['boltz2']} rec."
    )


def _err_bounds(stat: dict[str, float]) -> tuple[float, float]:
    med = stat["median"]
    return max(0.0, med - stat["min"]), max(0.0, stat["max"] - med)


def _print_audited_summary(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]]) -> None:
    print("=== Official Five-Model Baselines (RTX PRO 6000, 9 Real Assemblies, n=5 medians on 2k/4k) ===")
    for t_key in ("2k_30gd", "4k_10fd", "8k_8vb4"):
        for spec in MODELS:
            m_key = spec["key"]
            r = by_tm[(t_key, m_key)]
            st = r["status"]
            if r["xla_peak_in_use_gib"] is not None:
                mem = f"xla={r['xla_peak_in_use_gib']['median']:.2f}GiB"
            elif r["peak_allocated_gib"] is not None and r["peak_reserved_gib"] is not None:
                mem = f"alloc={r['peak_allocated_gib']['median']:.2f}/resv={r['peak_reserved_gib']['median']:.2f}GiB"
            else:
                mem = "mem=n/a"
            cold = f"{r['cold_s']['median']:.1f}s" if r["cold_s"] is not None else "n/a"
            tm = f"{r['tm_score']['median']:.4f}" if r["tm_score"] is not None else "n/a"
            lddt = f"{r['lddt']['median']:.4f}" if r["lddt"] is not None else "n/a"
            bond = f"{int(round(r['bond_outliers_top']['median']))}" if r["bond_outliers_top"] is not None else "n/a"
            print(
                f"  {t_key:8s} ({r['tokens']}) {m_key:15s} n={r['n_fit']}/{r['n_total']} status={st:4s} "
                f"{mem:26s} cold={cold:7s} tm={tm} lddt={lddt} bond={bond}"
            )
    b2_2k_mem = by_tm[("2k_30gd", "boltz2")]["peak_allocated_gib"]["median"]
    bb2_2k_mem = by_tm[("2k_30gd", "bioir_boltz2")]["peak_allocated_gib"]["median"]
    of3_2k_mem = by_tm[("2k_30gd", "openfold3")]["peak_allocated_gib"]["median"]
    bof3_2k_mem = by_tm[("2k_30gd", "bioir_openfold3")]["peak_allocated_gib"]["median"]
    b2_2k = by_tm[("2k_30gd", "boltz2")]["cold_s"]["median"]
    bb2_2k = by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"]["median"]
    of3_2k = by_tm[("2k_30gd", "openfold3")]["cold_s"]["median"]
    bof3_2k = by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"]["median"]
    print(f"  BioIR Boltz-2 2k alloc reduction vs Native Boltz-2: {(1.0 - bb2_2k_mem / b2_2k_mem) * 100:.1f}%")
    print(f"  BioIR OpenFold3 2k alloc reduction vs Native OpenFold3: {(1.0 - bof3_2k_mem / of3_2k_mem) * 100:.1f}%")
    print(f"  BioIR Boltz-2 2k median speedup vs Native Boltz-2: {b2_2k / bb2_2k:.2f}x")
    print(f"  BioIR OpenFold3 2k median speedup vs Native OpenFold3 (bf16 vs 32-true): {of3_2k / bof3_2k:.2f}x")


def _draw_ceilings(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-ceilings"
    targets = doc["targets"]
    ceilings = doc["ceilings"]
    usable_vram = float(doc["provenance"]["hardware"]["usable_vram_gib"])

    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    fs.header(fig, TITLES[stem], _subtitle(doc, by_tm))
    fs.footnote(
        fig,
        f"*AF3 reports XLA peak_bytes_in_use; PyTorch reports median alloc (fit) & resv (OOM) inside {usable_vram:.2f} GiB VRAM.",
        "All 5 baselines hit GPU OOM by 8k_8vb4 (8,256 tokens); native Boltz-2 and OpenFold3 OOM on 5/5 seeds at 4k_10fd.",
    )

    legend_handles = [
        Patch(facecolor=fs.tint(fs.PALETTE["gray"], 0.25), edgecolor=fs.PALETTE["dark"], linewidth=1.6, label="Fit (PyTorch alloc GiB)"),
        Patch(facecolor="white", edgecolor=fs.PROGRAM["official AF3"], hatch="///", linewidth=1.6, label="Fit (AF3 XLA in-use* GiB)"),
        Patch(facecolor=fs.PALETTE["red_1"], edgecolor=fs.PALETTE["red_strong"], linewidth=1.6, label="GPU OOM (resv GiB)"),
        Patch(facecolor="#F2F2F2", edgecolor=fs.PALETTE["neutral"], hatch="...", linewidth=1.2, label="Skipped after OOM"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.54, 0.875), ncol=4, frameon=False, fontsize=11.8, columnspacing=1.6)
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
                    label = f"FIT ({row['n_fit']}/{row['n_total']})\n{row['xla_peak_in_use_gib']['median']:.1f}* GiB"
                    ax.text(
                        c_idx,
                        y,
                        label,
                        ha="center",
                        va="center",
                        fontsize=8.6,
                        fontweight="bold",
                        color=spec["color"],
                        bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.94},
                        zorder=4,
                    )
                else:
                    ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, facecolor=fs.tint(spec["color"], 0.22), edgecolor=spec["color"], linewidth=1.8, zorder=2))
                    label = f"FIT ({row['n_fit']}/{row['n_total']})\n{row['peak_allocated_gib']['median']:.1f} GiB"
                    ax.text(c_idx, y, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color=fs.INK, zorder=4)
            elif st == "oom":
                ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, facecolor=fs.PALETTE["red_1"], edgecolor=fs.PALETTE["red_strong"], linewidth=1.8, zorder=2))
                if spec["is_xla"]:
                    label = "OOM\nXLA pool"
                elif row["n_total"] > 1:
                    label = f"OOM ({row['n_oom']}/{row['n_total']})\n{row['peak_reserved_gib']['median']:.1f} GiB"
                else:
                    label = f"OOM\n{row['peak_reserved_gib']['median']:.1f} GiB"
                ax.text(c_idx, y, label, ha="center", va="center", fontsize=8.6, fontweight="bold", color=fs.PALETTE["red_strong"], zorder=4)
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

    ax.set_xlim(-0.55, len(targets) + 1.45)
    ax.set_ylim(-0.55, n_rows - 0.05)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    return fs.save(fig, out_dir, stem)


def _draw_memory(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-memory"
    usable_vram = float(doc["provenance"]["hardware"]["usable_vram_gib"])

    fig, ax = plt.subplots(figsize=(11.6, 7.0))
    fs.header(fig, TITLES[stem], _subtitle(doc, by_tm))
    fs.footnote(
        fig,
        "*AF3 reports XLA peak_bytes_in_use (hatched); PyTorch reports allocated (solid) & reserved (cap).",
        "Never ratio XLA to PyTorch. Reserved caps near 95 GiB reflect allocator fragmentation.",
    )

    model_handles = [Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.3, label=spec["label"]) for spec in MODELS]
    enc_handles = [
        Patch(facecolor=fs.PALETTE["neutral"], edgecolor="black", linewidth=1.3, label="PyTorch alloc (primary)"),
        Patch(facecolor="white", edgecolor="black", linewidth=1.5, label="PyTorch reserved cap"),
        Patch(facecolor="white", edgecolor=fs.PROGRAM["official AF3"], hatch="///", linewidth=1.6, label="AF3 XLA in-use*"),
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
                    val = r["xla_peak_in_use_gib"]["median"]
                    ax.bar(xp, val, width=bar_w, facecolor="white", edgecolor=spec["color"], hatch="///", linewidth=1.8, zorder=3)
                    ax.text(xp, val + 1.8, f"{val:.1f}*", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color=spec["color"])
                elif st == "oom":
                    ax.scatter([xp], [usable_vram], marker="X", s=100, color=spec["color"], edgecolor="black", lw=0.8, zorder=5)
                    ax.text(xp, usable_vram + 2.5, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=spec["color"])
            else:
                if st == "fit":
                    alloc = r["peak_allocated_gib"]["median"]
                    resv = r["peak_reserved_gib"]["median"]
                    ax.bar(xp, resv, width=bar_w, facecolor="none", edgecolor=spec["color"], linewidth=1.6, zorder=2)
                    ax.bar(xp, alloc, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                    txt_y = 0.5 * (alloc + resv) if resv > 75.0 else resv + 1.8
                    txt_va = "center" if resv > 75.0 else "bottom"
                    ax.text(xp, txt_y, f"{alloc:.1f}", ha="center", va=txt_va, fontsize=10.6, color=fs.INK)
                elif st == "oom":
                    resv = r["peak_reserved_gib"]["median"] if r["peak_reserved_gib"] is not None else usable_vram
                    ax.scatter([xp], [resv], marker="X", s=100, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                    ax.text(xp, usable_vram + 2.5, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.PALETTE["red_strong"])

    b2_alloc = by_tm[("2k_30gd", "boltz2")]["peak_allocated_gib"]["median"]
    bb2_alloc = by_tm[("2k_30gd", "bioir_boltz2")]["peak_allocated_gib"]["median"]
    bb2_resv = by_tm[("2k_30gd", "bioir_boltz2")]["peak_reserved_gib"]["median"]
    of3_alloc = by_tm[("2k_30gd", "openfold3")]["peak_allocated_gib"]["median"]
    bof3_alloc = by_tm[("2k_30gd", "bioir_openfold3")]["peak_allocated_gib"]["median"]
    bof3_resv = by_tm[("2k_30gd", "bioir_openfold3")]["peak_reserved_gib"]["median"]

    ax.annotate(
        f"-{(1.0 - bb2_alloc / b2_alloc) * 100:.1f}%\nalloc",
        xy=(x_mem[0] + offsets[2], bb2_resv + 10.0),
        xytext=(x_mem[0] + offsets[2], 78.0),
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=fs.PROGRAM["BioIR Boltz-2"],
        arrowprops={"arrowstyle": "->", "color": fs.PROGRAM["BioIR Boltz-2"], "lw": 1.3},
    )
    ax.annotate(
        f"-{(1.0 - bof3_alloc / of3_alloc) * 100:.1f}%\nalloc",
        xy=(x_mem[0] + offsets[4], bof3_resv + 10.0),
        xytext=(x_mem[0] + offsets[4], 78.0),
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=fs.PALETTE["violet"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["violet"], "lw": 1.3},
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
    fig, ax = plt.subplots(figsize=(11.4, 6.8))
    fs.header(fig, TITLES[stem], _subtitle(doc, by_tm))
    tok_ratio = by_tm[("4k_10fd", "af3")]["tokens"] / by_tm[("2k_30gd", "af3")]["tokens"]
    growths = [
        by_tm[("4k_10fd", spec["key"])]["cold_s"]["median"] / by_tm[("2k_30gd", spec["key"])]["cold_s"]["median"]
        for spec in MODELS
        if by_tm[("4k_10fd", spec["key"])]["status"] == "fit" and by_tm[("2k_30gd", spec["key"])]["status"] == "fit"
    ]
    n_seeds = _seed_count_2k(by_tm)
    fs.footnote(
        fig,
        f"Bars show n={n_seeds} seed medians with [min, max] whiskers (isolated cold runs including first-run compile).",
        f"From 2k to 4k ({tok_ratio:.2f}x tokens), median cold time grows {min(growths):.2f}x to {max(growths):.2f}x across fitting models.",
    )

    handles = [Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.3, label=spec["label"]) for spec in MODELS]
    handles.append(Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=10, label="GPU OOM (5/5)"))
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
                stat = r["cold_s"]
                val = stat["median"]
                lo, hi = _err_bounds(stat)
                ax.bar(xp, val, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                if lo > 0.0 or hi > 0.0:
                    ax.errorbar(xp, val, yerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.6, capsize=4, zorder=4)
                top_y = stat["max"]
                if t_key == "4k_10fd":
                    val_2k = by_tm[("2k_30gd", m_key)]["cold_s"]["median"]
                    lbl = f"{val:.1f}\n({val / val_2k:.2f}× 2k)"
                else:
                    lbl = f"{val:.1f}"
                ax.text(xp, top_y + 16.0, lbl, ha="center", va="bottom", fontsize=10.5, color=fs.INK)
            else:
                ax.scatter([xp], [32.0], marker="X", s=100, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax.text(xp, 58.0, "OOM", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=fs.PALETTE["red_strong"])

    b2_2k = by_tm[("2k_30gd", "boltz2")]["cold_s"]["median"]
    bb2_2k = by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"]["median"]
    of3_2k = by_tm[("2k_30gd", "openfold3")]["cold_s"]["median"]
    bof3_2k = by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"]["median"]
    ax.annotate(
        f"{b2_2k / bb2_2k:.2f}× vs B2",
        xy=(x_two[0] + offsets[2], bb2_2k + 65.0),
        xytext=(x_two[0] + offsets[2] - 0.04, 520.0),
        ha="center",
        va="bottom",
        fontsize=11.0,
        fontweight="bold",
        color=fs.PROGRAM["BioIR Boltz-2"],
        arrowprops={"arrowstyle": "->", "color": fs.PROGRAM["BioIR Boltz-2"], "lw": 1.4},
    )
    ax.annotate(
        f"{of3_2k / bof3_2k:.2f}× vs OF3\n(BF16 / FP32)",
        xy=(x_two[0] + offsets[4], bof3_2k + 65.0),
        xytext=(x_two[0] + offsets[4] + 0.02, 675.0),
        ha="center",
        va="bottom",
        fontsize=10.8,
        fontweight="bold",
        color=fs.PALETTE["violet"],
        arrowprops={"arrowstyle": "->", "color": fs.PALETTE["violet"], "lw": 1.4},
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
    fig, (ax_tm, ax_lddt, ax_bond) = plt.subplots(1, 3, figsize=(17.2, 6.8))
    fs.header(fig, TITLES[stem], _subtitle(doc, by_tm))
    n_seeds = _seed_count_2k(by_tm)
    bioir_bonds = [
        int(round(by_tm[(t, m)]["bond_outliers_top"]["median"]))
        for t in ("2k_30gd", "4k_10fd")
        for m in ("bioir_boltz2", "bioir_openfold3")
        if by_tm[(t, m)]["bond_outliers_top"] is not None
    ]
    af3_bonds = [
        int(round(by_tm[(t, "af3")]["bond_outliers_top"]["median"]))
        for t in ("2k_30gd", "4k_10fd")
        if by_tm[(t, "af3")]["bond_outliers_top"] is not None
    ]
    fs.footnote(
        fig,
        f"Bars show n={n_seeds} seed medians with [min, max] whiskers (top-ranked of 5 samples vs. experimental assembly mmCIF).",
        f"BioIR ports match native TM-score but introduce {min(bioir_bonds)} to {max(bioir_bonds)} CCP4 bond outliers, whereas Official AF3 holds {min(af3_bonds)} to {max(af3_bonds)}.",
    )

    handles = [Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.3, label=spec["label"]) for spec in MODELS]
    handles.extend([
        Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=10, label="GPU OOM (5/5)"),
        Line2D([0], [0], color="black", lw=1.6, marker="_", markersize=9, label=f"Whiskers: n={n_seeds} [min, max]"),
    ])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.878), ncol=4, frameon=False, fontsize=11.0, columnspacing=1.2)
    fig.subplots_adjust(left=0.058, right=0.988, top=0.695, bottom=0.22, wspace=0.24)

    two_targets = ("2k_30gd", "4k_10fd")
    x_two = np.arange(len(two_targets), dtype=float)
    bar_w = 0.145
    offsets = (np.arange(len(MODELS)) - 2.0) * (bar_w + 0.020)

    max_bond_val = 10.0
    for t_key in two_targets:
        for spec in MODELS:
            st_b = by_tm[(t_key, spec["key"])]["bond_outliers_top"]
            if st_b is not None:
                max_bond_val = max(max_bond_val, st_b["max"])
    bond_ylim = max(920.0, max_bond_val * 1.16)

    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(MODELS):
            r = by_tm[(t_key, spec["key"])]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                # (a) TM-score
                tm_st = r["tm_score"]
                tm_med = tm_st["median"]
                lo_t, hi_t = _err_bounds(tm_st)
                ax_tm.bar(xp, tm_med, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                if lo_t > 0.0 or hi_t > 0.0:
                    ax_tm.errorbar(xp, tm_med, yerr=[[lo_t], [hi_t]], fmt="none", ecolor="black", elinewidth=1.5, capsize=3.5, zorder=4)
                ax_tm.text(xp, tm_st["max"] + 0.011, f"{tm_med:.3f}", ha="center", va="bottom", fontsize=8.4, color=fs.INK)

                # (b) CA lDDT
                ld_st = r["lddt"]
                ld_med = ld_st["median"]
                lo_l, hi_l = _err_bounds(ld_st)
                ax_lddt.bar(xp, ld_med, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                if lo_l > 0.0 or hi_l > 0.0:
                    ax_lddt.errorbar(xp, ld_med, yerr=[[lo_l], [hi_l]], fmt="none", ecolor="black", elinewidth=1.5, capsize=3.5, zorder=4)
                ax_lddt.text(xp, ld_st["max"] + 0.008, f"{ld_med:.3f}", ha="center", va="bottom", fontsize=8.4, color=fs.INK)

                # (c) CCP4 bond outliers
                bd_st = r["bond_outliers_top"]
                if bd_st is not None:
                    bd_med = bd_st["median"]
                    lo_b, hi_b = _err_bounds(bd_st)
                    ax_bond.bar(xp, bd_med, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.4, zorder=3)
                    if lo_b > 0.0 or hi_b > 0.0:
                        ax_bond.errorbar(xp, bd_med, yerr=[[lo_b], [hi_b]], fmt="none", ecolor="black", elinewidth=1.5, capsize=3.5, zorder=4)
                    ax_bond.text(xp, bd_st["max"] + bond_ylim * 0.016, f"{int(round(bd_med))}", ha="center", va="bottom", fontsize=9.5, fontweight="bold" if bd_med >= 50 else "normal", color=fs.INK)
            else:
                ax_tm.scatter([xp], [0.526], marker="X", s=85, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_tm.text(xp, 0.548, "OOM", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["red_strong"])

                ax_lddt.scatter([xp], [0.672], marker="X", s=85, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_lddt.text(xp, 0.688, "OOM", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["red_strong"])

                ax_bond.scatter([xp], [bond_ylim * 0.04], marker="X", s=85, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_bond.text(xp, bond_ylim * 0.075, "OOM", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["red_strong"])

    for ax in (ax_tm, ax_lddt, ax_bond):
        ax.set_xticks(x_two)
        ax.set_xticklabels(["2k_30gd\n(2,248 tokens)", "4k_10fd\n(3,802 tokens)"])
        ax.set_xlim(-0.52, len(two_targets) - 0.48)
        fs.light_grid(ax, "y")

    ax_tm.set_ylim(0.50, 1.09)
    ax_tm.set_ylabel("USalign TM-score (median, range)")
    ax_tm.set_title("(a) Global fold accuracy (higher is better)", pad=10, fontsize=13.5)

    ax_lddt.set_ylim(0.65, 1.02)
    ax_lddt.set_ylabel("CA lDDT (median, range)")
    ax_lddt.set_title("(b) Local accuracy (higher is better)", pad=10, fontsize=13.5)

    ax_bond.set_ylim(0.0, bond_ylim)
    ax_bond.set_ylabel("CCP4 bond outliers (top model)")
    ax_bond.set_title("(c) Covalent bond outliers (lower is better)", pad=10, fontsize=13.5)
    return fs.save(fig, out_dir, stem)


def _draw_pareto(doc: dict[str, Any], by_tm: dict[tuple[str, str], dict[str, Any]], out_dir: Path) -> list[Path]:
    stem = "fig-official-baselines-pareto"
    b2_x, b2_y = by_tm[("2k_30gd", "boltz2")]["cold_s"]["median"], by_tm[("2k_30gd", "boltz2")]["tm_score"]["median"]
    bb2_x, bb2_y = by_tm[("2k_30gd", "bioir_boltz2")]["cold_s"]["median"], by_tm[("2k_30gd", "bioir_boltz2")]["tm_score"]["median"]
    of3_x, of3_y = by_tm[("2k_30gd", "openfold3")]["cold_s"]["median"], by_tm[("2k_30gd", "openfold3")]["tm_score"]["median"]
    bof3_x, bof3_y = by_tm[("2k_30gd", "bioir_openfold3")]["cold_s"]["median"], by_tm[("2k_30gd", "bioir_openfold3")]["tm_score"]["median"]
    b2_ratio = b2_x / bb2_x
    of3_ratio = of3_x / bof3_x
    n_seeds = _seed_count_2k(by_tm)

    fig, ax = plt.subplots(figsize=(11.6, 7.0))
    fs.header(fig, TITLES[stem], _subtitle(doc, by_tm))
    fs.footnote(
        fig,
        f"Points show n={n_seeds} medians with [min, max] bars. Filled circles: 2k_30gd; hollow diamonds: 4k_10fd.",
        f"BioIR accelerates OF3 by {of3_ratio:.2f}x (BF16 vs. 32-true) and Boltz-2 by {b2_ratio:.2f}x at matching 2k TM-score.",
    )

    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=spec["color"], markeredgecolor="black", markersize=9.5, label=spec["label"])
        for spec in MODELS
    ]
    handles.extend([
        Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=fs.PALETTE["dark"], markeredgecolor="black", markersize=9.5, label="2k_30gd (2,248)"),
        Line2D([0], [0], marker="D", linestyle="None", markerfacecolor="white", markeredgecolor=fs.PALETTE["dark"], markeredgewidth=2.0, markersize=8.5, label="4k_10fd (3,802)"),
        Line2D([0], [0], color=fs.PALETTE["dark"], ls="--", lw=1.7, label="2k -> 4k scaling"),
        Line2D([0], [0], color=fs.PALETTE["dark"], ls="-", lw=1.8, label="Native -> BioIR 2k speedup"),
    ])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.872), ncol=3, frameon=False, fontsize=10.6, columnspacing=1.1)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.715, bottom=0.225)

    ax.text(
        0.02,
        0.955,
        "← Faster, higher TM-score ↑",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.8,
        fontweight="bold",
        color=fs.PALETTE["dark"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F7F7", "edgecolor": fs.PALETTE["neutral"], "lw": 1.0},
    )

    offsets_2k = {
        "af3": (14, 6, "left", "bottom"),
        "boltz2": (12, 8, "left", "bottom"),
        "bioir_boltz2": (-10, -20, "left", "top"),
        "openfold3": (16, -24, "left", "top"),
        "bioir_openfold3": (-18, 96, "left", "bottom"),
    }
    offsets_4k = {
        "af3": (-6, 14, "center", "bottom"),
        "bioir_boltz2": (14, 8, "left", "bottom"),
        "bioir_openfold3": (0, 14, "center", "bottom"),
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
        x2, y2 = r2["cold_s"]["median"], r2["tm_score"]["median"]
        x2_lo, x2_hi = _err_bounds(r2["cold_s"])
        y2_lo, y2_hi = _err_bounds(r2["tm_score"])
        ax.errorbar(
            [x2], [y2], xerr=[[x2_lo], [x2_hi]], yerr=[[y2_lo], [y2_hi]],
            fmt="none", ecolor=color, elinewidth=1.4, capsize=3, alpha=0.65, zorder=4,
        )
        ax.scatter([x2], [y2], marker="o", s=165, facecolor=color, edgecolor="black", linewidth=1.4, zorder=5)
        dx, dy, ha, va = offsets_2k[m_key]
        ax.annotate(
            f"{short_names[m_key]} (2k)\n{x2:.1f} s, {y2:.3f}",
            xy=(x2, y2),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=9.6,
            fontweight="bold",
            color=color,
            zorder=6,
        )
        if r4["status"] == "fit":
            x4, y4 = r4["cold_s"]["median"], r4["tm_score"]["median"]
            x4_lo, x4_hi = _err_bounds(r4["cold_s"])
            y4_lo, y4_hi = _err_bounds(r4["tm_score"])
            ax.errorbar(
                [x4], [y4], xerr=[[x4_lo], [x4_hi]], yerr=[[y4_lo], [y4_hi]],
                fmt="none", ecolor=color, elinewidth=1.4, capsize=3, alpha=0.65, zorder=4,
            )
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
                fontsize=9.6,
                color=color,
                zorder=6,
            )

    ax.annotate(
        "",
        xy=(bb2_x, bb2_y),
        xytext=(b2_x, b2_y),
        arrowprops={
            "arrowstyle": "->",
            "color": fs.PROGRAM["BioIR Boltz-2"],
            "lw": 1.8,
            "shrinkA": 10,
            "shrinkB": 10,
            "connectionstyle": "arc3,rad=-0.16",
        },
        zorder=4,
    )
    ax.text(
        0.5 * (b2_x + bb2_x) + 12.0,
        0.5 * (b2_y + bb2_y) - 0.042,
        f"{b2_ratio:.2f}×",
        ha="center",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=fs.PROGRAM["BioIR Boltz-2"],
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        zorder=6,
    )

    ax.annotate(
        "",
        xy=(bof3_x, bof3_y),
        xytext=(of3_x, of3_y),
        arrowprops={
            "arrowstyle": "->",
            "color": fs.PALETTE["violet"],
            "lw": 1.8,
            "shrinkA": 10,
            "shrinkB": 10,
            "connectionstyle": "arc3,rad=0.14",
        },
        zorder=4,
    )
    ax.text(
        0.5 * (of3_x + bof3_x) + 46.0,
        0.5 * (of3_y + bof3_y) + 0.004,
        f"{of3_ratio:.2f}× (BF16/FP32)",
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=fs.PALETTE["violet"],
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        zorder=6,
    )

    ax.set_xlim(0.0, 920.0)
    ax.set_ylim(0.56, 1.08)
    ax.set_xlabel("Cold end-to-end time (s, n=5 median & [min, max])")
    ax.set_ylabel("USalign TM-score (n=5 median & [min, max])")
    fs.light_grid(ax, "y")
    ax.grid(axis="x", color=fs.PALETTE["neutral"], lw=0.7, alpha=0.55)
    return fs.save(fig, out_dir, stem)


def draw(doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render all five official baseline figures in ``figures4papers`` style."""
    fs.apply()
    by_tm = _aggregate_groups(doc)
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
