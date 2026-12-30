"""Plot the three concise VirtualFold external baseline figures.

Reads two independently audited JSON datasets:

- ``benchmarks/result-data/official_af3_h100_2k_8k.json``: H100 PCIe 80 GB
  (``fuse1 27:00.0``) ``official-af3`` 3-seed baseline with CCP4 geometry
  (``geometry_status = ok``).
- ``benchmarks/result-data/official_baselines_pro6000.json``: ``fuse3`` RTX PRO 6000
  (96 GB, 95.0 GiB usable) 5-model unmodified upstream baseline (``n = 5`` seeds on
  ``2k_30gd`` and ``4k_10fd``, plus ``8k_8vb4`` to ``32k_9e7z`` stop-after-OOM
  ceilings).

Writes three minimal ``figures4papers``-styled 300 dpi PNG (with header) and
header-free PDF pairs into ``--out-dir``:

1. ``fig-virtualfold-baseline-h100-af3.{png,pdf}``:
   Two-panel H100 ``official-af3`` baseline: un-warmed post-AOT forward time and
   XLA ``peak_bytes_in_use`` vs. the 80 GB cap across ``2k``, ``4k``, and ``8k (OOM)``.
2. ``fig-virtualfold-baseline-ceilings.{png,pdf}``:
   Length ceiling matrix across all 9 real PDB assemblies (``2k`` to ``32k``)
   comparing ``Official AF3 (H100 80 GB)`` alongside all 5 unmodified upstream
   models on ``RTX PRO 6000``.
3. ``fig-virtualfold-baseline-pro6000-tradeoff.{png,pdf}``:
   Two-panel same-GPU ``RTX PRO 6000`` comparison of median cold runtime beside
   median CCP4 broken covalent bonds.

Strict measurement invariants enforced by construction:
- Never forms an XLA-to-PyTorch memory ratio.
- Never forms a cross-GPU runtime speedup ratio between H100 and RTX PRO 6000.
- Distinguishes AF3 ``cold_s`` (un-warmed post-AOT forward pass) from PyTorch
  cold end-to-end runtime.
"""

from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_H100_DATA = REPO / "benchmarks" / "result-data" / "official_af3_h100_2k_8k.json"
DEFAULT_PRO6000_DATA = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000.json"

STEM_H100 = "fig-virtualfold-baseline-h100-af3"
STEM_CEILINGS = "fig-virtualfold-baseline-ceilings"
STEM_TRADEOFF = "fig-virtualfold-baseline-pro6000-tradeoff"
STEMS: tuple[str, ...] = (STEM_H100, STEM_CEILINGS, STEM_TRADEOFF)

TITLES: dict[str, str] = {
    STEM_H100: "Official AF3 baseline on H100 PCIe",
    STEM_CEILINGS: "Upstream length ceilings across nine assemblies",
    STEM_TRADEOFF: "RTX PRO 6000 runtime vs. covalent geometry",
}

H100_VRAM_CAP_GIB = 80.0
SKIP_CELL_BG = fs.tint(fs.PALETTE["neutral"], 0.25)

# Fixed upstream model colors from figstyle.PROGRAM / PALETTE (matching plot_official_baselines.py).
PRO6000_MODELS: tuple[dict[str, Any], ...] = (
    {
        "key": "af3",
        "precision": "official",
        "label": "Official AF3",
        "ceiling_label": "Official AF3\n(PRO 6000)",
        "color": fs.PROGRAM["official AF3"],
        "is_xla": True,
    },
    {
        "key": "boltz2",
        "precision": "bf16-mixed",
        "label": "Native Boltz-2",
        "ceiling_label": "Native Boltz-2\n(PRO 6000)",
        "color": fs.PROGRAM["native Boltz-2"],
        "is_xla": False,
    },
    {
        "key": "bioir_boltz2",
        "precision": "bf16-mixed",
        "label": "BioIR Boltz-2",
        "ceiling_label": "BioIR Boltz-2\n(PRO 6000)",
        "color": fs.PROGRAM["BioIR Boltz-2"],
        "is_xla": False,
    },
    {
        "key": "openfold3",
        "precision": "32-true",
        "label": "Native OpenFold3 (32-true)",
        "ceiling_label": "Native OpenFold3\n(PRO 6000, 32-true)",
        "color": fs.PROGRAM["native OpenFold3"],
        "is_xla": False,
    },
    {
        "key": "bioir_openfold3",
        "precision": "bf16-mixed",
        "label": "BioIR OpenFold3",
        "ceiling_label": "BioIR OpenFold3\n(PRO 6000)",
        "color": fs.PALETTE["violet"],
        "is_xla": False,
    },
)


def load_json(path: Path) -> dict[str, Any]:
    """Load an audited baseline JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _stats(vals: list[float]) -> dict[str, Any] | None:
    if not vals:
        return None
    return {
        "n": len(vals),
        "values": list(vals),
        "median": float(statistics.median(vals)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def _err_bounds(stat: dict[str, Any]) -> tuple[float, float]:
    med = float(stat["median"])
    return max(0.0, med - float(stat["min"])), max(0.0, float(stat["max"]) - med)


def _nice_ceil(val: float, step: float) -> float:
    return float(math.ceil(max(val, step) / step) * step)


def _short_target(target: str) -> str:
    """Return short length tag such as ``2k`` from ``2k_30gd``."""
    return target.split("_", 1)[0]


def aggregate_h100(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Aggregate H100 ``official-af3`` rows per target directly from ``doc['rows']``."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    seen_seeds: dict[str, set[int]] = {}
    for row in doc["rows"]:
        if str(row.get("model")) != "af3":
            continue
        target = str(row["target"])
        seed = int(row["seed"])
        if seed in seen_seeds.setdefault(target, set()):
            raise ValueError(f"Duplicate H100 AF3 row for {(target, seed)}")
        seen_seeds[target].add(seed)
        grouped.setdefault(target, []).append(row)

    agg: dict[str, dict[str, Any]] = {}
    for target, rows in grouped.items():
        rows_sorted = sorted(rows, key=lambda r: int(r["seed"]))
        fit_rows = [r for r in rows_sorted if r.get("status") == "fit"]
        oom_rows = [r for r in rows_sorted if r.get("status") == "oom"]
        if fit_rows:
            status = "fit"
            mem_rows = fit_rows
        elif oom_rows:
            status = "oom"
            mem_rows = oom_rows
        else:
            status = str(rows_sorted[0].get("status", "skipped_after_oom"))
            mem_rows = []
        tok_vals = [int(r["tokens"]) for r in rows_sorted if r.get("tokens") is not None]
        agg[target] = {
            "target": target,
            "tokens": tok_vals[0] if tok_vals else None,
            "status": status,
            "n_total": len(rows_sorted),
            "n_fit": len(fit_rows),
            "n_oom": len(oom_rows),
            "cold_s": _stats([float(r["cold_s"]) for r in fit_rows if r.get("cold_s") is not None]),
            "xla_peak_in_use_gib": _stats(
                [float(r["xla_peak_in_use_gib"]) for r in mem_rows if r.get("xla_peak_in_use_gib") is not None]
            ),
            "tm_score": _stats([float(r["tm_score"]) for r in fit_rows if r.get("tm_score") is not None]),
            "lddt": _stats([float(r["lddt"]) for r in fit_rows if r.get("lddt") is not None]),
            "bond_outliers_top": _stats(
                [float(r["bond_outliers_top"]) for r in fit_rows if r.get("bond_outliers_top") is not None]
            ),
            "clashes_top": _stats(
                [float(r["clashes_top"]) for r in fit_rows if r.get("clashes_top") is not None]
            ),
        }
    return agg


def aggregate_pro6000(doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate PRO 6000 rows per ``(target, model)`` for the 5 tracked upstream models."""
    expected_precision = {spec["key"]: spec["precision"] for spec in PRO6000_MODELS}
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
            raise ValueError(f"Duplicate PRO 6000 row for {(key[0], key[1], seed)}")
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
            status = str(rows_sorted[0].get("status", "skipped_after_oom"))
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


def _ceiling_bracket_from_entries(entries: list[dict[str, Any]], token_lookup: dict[str, int]) -> str:
    """Compute ``[largest_fit, smallest_oom)`` directly from per-target entries."""
    fit_tokens = [
        int(e["tokens"] if e.get("tokens") is not None else token_lookup[e["target"]])
        for e in entries
        if e["status"] == "fit"
    ]
    oom_tokens = [
        int(e["tokens"] if e.get("tokens") is not None else token_lookup[e["target"]])
        for e in entries
        if e["status"] == "oom"
    ]
    if not fit_tokens or not oom_tokens:
        raise ValueError("Cannot determine [largest_fit, smallest_oom) ceiling bracket from entries")
    return f"[{max(fit_tokens):,}, {min(oom_tokens):,})"


def _print_audited_summary(
    h100_agg: dict[str, dict[str, Any]],
    pro_doc: dict[str, Any],
    pro_agg: dict[tuple[str, str], dict[str, Any]],
) -> None:
    """Print every plotted summary value for auditability."""
    token_lookup = {str(t["target"]): int(t["tokens"]) for t in pro_doc["targets"]}
    h100_bracket = _ceiling_bracket_from_entries(list(h100_agg.values()), token_lookup)
    t2 = h100_agg["2k_30gd"]
    t8 = h100_agg["8k_8vb4"]

    print(f"[{STEM_H100}] H100 PCIe 80 GB official-af3 (n={t2['n_total']} seeds), ceiling={h100_bracket}")
    for tgt in ("2k_30gd", "4k_10fd"):
        r = h100_agg[tgt]
        print(
            f"  {tgt:8s} ({r['tokens']:,}) fit={r['n_fit']}/{r['n_total']} | "
            f"cold_s={r['cold_s']['median']:.1f} [{r['cold_s']['min']:.1f}, {r['cold_s']['max']:.1f}] | "
            f"xla={r['xla_peak_in_use_gib']['median']:.2f} GiB"
        )
    print(f"  8k_8vb4 ({t8['tokens']:,}) status={t8['status']} ({t8['n_oom']}/{t8['n_total']})")

    print(f"[{STEM_CEILINGS}] Length ceilings across {len(pro_doc['targets'])} assemblies")
    print(f"  H100 official-af3: {h100_bracket}")
    for spec in PRO6000_MODELS:
        m_key = spec["key"]
        m_entries = [pro_agg[(str(t["target"]), m_key)] for t in pro_doc["targets"]]
        bracket = _ceiling_bracket_from_entries(m_entries, token_lookup)
        print(f"  PRO6000 {m_key:15s}: {bracket}")

    print(f"[{STEM_TRADEOFF}] RTX PRO 6000 same-GPU runtime vs. broken covalent bonds")
    for tgt in ("2k_30gd", "4k_10fd"):
        for spec in PRO6000_MODELS:
            m_key = spec["key"]
            r = pro_agg[(tgt, m_key)]
            if r["status"] == "fit":
                print(
                    f"  {tgt:8s} {m_key:15s} n={r['n_fit']}/{r['n_total']} | "
                    f"cold_s={r['cold_s']['median']:.1f} [{r['cold_s']['min']:.1f}, {r['cold_s']['max']:.1f}] | "
                    f"bonds={int(round(r['bond_outliers_top']['median']))} "
                    f"[{int(round(r['bond_outliers_top']['min']))}, {int(round(r['bond_outliers_top']['max']))}]"
                )
            else:
                print(f"  {tgt:8s} {m_key:15s} n={r['n_oom']}/{r['n_total']} status={r['status']}")


def _draw_h100_af3(
    h100_doc: dict[str, Any],
    h100_agg: dict[str, dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Figure 1: Concise two-panel H100 PCIe 80 GB Official AF3 baseline."""
    n_seeds = len(h100_doc["seeds"])
    af3_color = fs.PROGRAM["official AF3"]

    t2 = h100_agg["2k_30gd"]
    t4 = h100_agg["4k_10fd"]
    t8 = h100_agg["8k_8vb4"]
    targets_abc = ("2k_30gd", "4k_10fd", "8k_8vb4")
    x_abc = np.arange(len(targets_abc), dtype=float)
    x_labels = [f"{tgt.split('_', 1)[1].upper()}\n(N={h100_agg[tgt]['tokens']:,})" for tgt in targets_abc]
    bar_w = 0.50

    fig, (ax_time, ax_mem) = plt.subplots(1, 2, figsize=(11.4, 5.1))
    subtitle = fs.settings("H100 80 GB (fuse1 27:00.0)", 5, 11, 200, f"n = {n_seeds} seeds")
    fs.header(fig, TITLES[STEM_H100], subtitle)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.71, bottom=0.16, wspace=0.30)

    # ------------------------------------------------------------------
    # Panel (a): Forward time (s) — post-AOT un-warmed forward pass
    # ------------------------------------------------------------------
    cold_meds = [t2["cold_s"]["median"], t4["cold_s"]["median"]]
    cold_maxes = [t2["cold_s"]["max"], t4["cold_s"]["max"]]
    cold_yerr = [
        [_err_bounds(t2["cold_s"])[0], _err_bounds(t4["cold_s"])[0]],
        [_err_bounds(t2["cold_s"])[1], _err_bounds(t4["cold_s"])[1]],
    ]
    y_top_a = _nice_ceil(max(cold_maxes) * 1.24, 200.0)

    ax_time.bar(x_abc[:2], cold_meds, width=bar_w, facecolor=af3_color, edgecolor="black", linewidth=1.8, zorder=3)
    ax_time.errorbar(
        x_abc[:2], cold_meds, yerr=cold_yerr, fmt="none", ecolor="black", elinewidth=1.6, capsize=4.5, zorder=4
    )
    for idx, (med, mx) in enumerate(zip(cold_meds, cold_maxes, strict=True)):
        ax_time.text(
            x_abc[idx],
            mx + y_top_a * 0.025,
            f"{med:,.0f} s",
            ha="center",
            va="bottom",
            fontsize=12.5,
            fontweight="bold",
            color=fs.INK,
            zorder=5,
        )

    ax_time.scatter([x_abc[2]], [y_top_a * 0.06], marker="X", s=135, color=af3_color, edgecolor="black", lw=1.0, zorder=5)
    ax_time.text(
        x_abc[2],
        y_top_a * 0.13,
        "OOM",
        ha="center",
        va="bottom",
        fontsize=12.0,
        fontweight="bold",
        color=af3_color,
        zorder=5,
    )

    time_ticks = np.arange(0.0, y_top_a + 1.0, 400.0 if y_top_a >= 1200.0 else 200.0)
    time_top_tick = float(time_ticks[-1])
    ax_time.set_xticks(x_abc)
    ax_time.set_xticklabels(x_labels, fontsize=12.0)
    ax_time.set_xlim(-0.55, 2.55)
    ax_time.set_ylim(0.0, y_top_a)
    ax_time.set_yticks(time_ticks)
    ax_time.spines["left"].set_bounds(0.0, time_top_tick)
    ax_time.set_ylabel("Un-warmed forward time (s)", fontsize=14.0, y=(time_top_tick * 0.5) / y_top_a)
    ax_time.set_title("(a) Forward time (s)", loc="left", fontsize=14.2, fontweight="bold", pad=26)
    time_handles = [
        Patch(facecolor=af3_color, edgecolor="black", linewidth=1.4, label=f"Official AF3 (n={n_seeds})"),
        Line2D(
            [0],
            [0],
            marker="X",
            linestyle="None",
            color=af3_color,
            markeredgecolor="black",
            markersize=9,
            label=f"OOM ({t8['n_oom']}/{t8['n_total']})",
        ),
    ]
    ax_time.legend(
        handles=time_handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=10.5,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fs.light_grid(ax_time, "y")

    # ------------------------------------------------------------------
    # Panel (b): XLA peak memory (GiB) vs. 80 GB cap
    # ------------------------------------------------------------------
    mem_meds = [t2["xla_peak_in_use_gib"]["median"], t4["xla_peak_in_use_gib"]["median"]]
    y_top_b = max(98.0, _nice_ceil(max(mem_meds + [H100_VRAM_CAP_GIB]) * 1.22, 10.0))

    ax_mem.bar(
        x_abc[:2],
        mem_meds,
        width=bar_w,
        facecolor="white",
        edgecolor=af3_color,
        hatch="///",
        linewidth=2.0,
        zorder=3,
    )
    for idx, val in enumerate(mem_meds):
        ax_mem.text(
            x_abc[idx],
            val + y_top_b * 0.025,
            f"{val:.1f} GiB",
            ha="center",
            va="bottom",
            fontsize=12.5,
            fontweight="bold",
            color=af3_color,
            zorder=5,
        )

    ax_mem.axhline(H100_VRAM_CAP_GIB, color=fs.PALETTE["dark"], ls="--", lw=1.8, zorder=2)
    ax_mem.text(
        -0.46,
        H100_VRAM_CAP_GIB + 2.4,
        f"{H100_VRAM_CAP_GIB:.0f} GB cap",
        ha="left",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
        color=fs.PALETTE["dark"],
        zorder=5,
    )

    ax_mem.scatter(
        [x_abc[2]], [H100_VRAM_CAP_GIB], marker="X", s=135, color=af3_color, edgecolor="black", lw=1.0, zorder=5
    )
    ax_mem.text(
        x_abc[2],
        H100_VRAM_CAP_GIB + 4.2,
        "OOM",
        ha="center",
        va="bottom",
        fontsize=12.0,
        fontweight="bold",
        color=af3_color,
        zorder=5,
    )

    mem_handles = [
        Patch(facecolor="white", edgecolor=af3_color, hatch="///", linewidth=1.6, label="XLA peak_bytes_in_use"),
        Line2D(
            [0],
            [0],
            marker="X",
            linestyle="None",
            color=af3_color,
            markeredgecolor="black",
            markersize=9,
            label=f"OOM ({t8['n_oom']}/{t8['n_total']})",
        ),
    ]
    ax_mem.legend(
        handles=mem_handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.99),
        ncol=2,
        fontsize=10.5,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    ax_mem.set_xticks(x_abc)
    ax_mem.set_xticklabels(x_labels, fontsize=12.0)
    ax_mem.set_xlim(-0.55, 2.55)
    ax_mem.set_ylim(0.0, y_top_b)
    ax_mem.set_yticks([0, 20, 40, 60, 80])
    ax_mem.spines["left"].set_bounds(0.0, H100_VRAM_CAP_GIB)
    ax_mem.set_ylabel("XLA peak_bytes_in_use (GiB)", fontsize=14.0, y=(H100_VRAM_CAP_GIB * 0.5) / y_top_b)
    ax_mem.set_title("(b) XLA peak memory (GiB)", loc="left", fontsize=14.2, fontweight="bold", pad=26)
    fs.light_grid(ax_mem, "y")

    return fs.save(fig, out_dir, STEM_H100)


def _draw_ceilings(
    h100_doc: dict[str, Any],
    h100_agg: dict[str, dict[str, Any]],
    pro_doc: dict[str, Any],
    pro_agg: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Figure 2: Concise length ceiling matrix across all 9 PDB assemblies."""
    targets = pro_doc["targets"]
    token_lookup = {str(t["target"]): int(t["tokens"]) for t in targets}
    wl = pro_doc["provenance"]["workload"]
    n_h100 = len(h100_doc["seeds"])
    n_pro_2k = min(pro_agg[("2k_30gd", spec["key"])]["n_total"] for spec in PRO6000_MODELS)

    rows_spec: list[dict[str, Any]] = [
        {
            "label": "Official AF3\n(H100 80 GB)",
            "color": fs.PROGRAM["official AF3"],
            "is_xla": True,
            "entries": {str(t["target"]): h100_agg[str(t["target"])] for t in targets},
        }
    ]
    for spec in PRO6000_MODELS:
        m_key = spec["key"]
        rows_spec.append(
            {
                "label": spec["ceiling_label"],
                "color": spec["color"],
                "is_xla": spec["is_xla"],
                "entries": {str(t["target"]): pro_agg[(str(t["target"]), m_key)] for t in targets},
            }
        )

    y_positions = [5.30, 4.0, 3.0, 2.0, 1.0, 0.0]

    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    subtitle = fs.settings(
        f"H100 80 GB (n={n_h100}) & RTX PRO 6000 96 GB (n={n_pro_2k})",
        int(wl["samples"]),
        None,
        int(wl["steps"]),
    )
    fs.header(fig, TITLES[STEM_CEILINGS], subtitle)

    legend_handles = [
        Patch(
            facecolor=fs.tint(fs.PALETTE["gray"], 0.25),
            edgecolor=fs.PALETTE["dark"],
            linewidth=1.6,
            label="Fit (PyTorch alloc GiB)",
        ),
        Patch(
            facecolor="white",
            edgecolor=fs.PROGRAM["official AF3"],
            hatch="///",
            linewidth=1.6,
            label="Fit (AF3 XLA in-use GiB)",
        ),
        Patch(
            facecolor=fs.PALETTE["red_1"],
            edgecolor=fs.PALETTE["red_strong"],
            linewidth=1.6,
            label="GPU OOM (PyTorch resv / XLA)",
        ),
        Patch(
            facecolor=SKIP_CELL_BG,
            edgecolor=fs.PALETTE["neutral"],
            hatch="...",
            linewidth=1.2,
            label="Skipped after OOM",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.545, 0.855),
        ncol=4,
        frameon=False,
        fontsize=11.4,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.195, right=0.985, top=0.745, bottom=0.085)

    cell_w = 0.86
    cell_h = 0.74
    for r_spec, y in zip(rows_spec, y_positions, strict=True):
        color = r_spec["color"]
        entries = r_spec["entries"]
        for c_idx, tgt in enumerate(targets):
            t_key = str(tgt["target"])
            row = entries[t_key]
            st = row["status"]
            x0 = c_idx - cell_w / 2.0
            y0 = y - cell_h / 2.0
            if st == "fit":
                if r_spec["is_xla"]:
                    ax.add_patch(
                        Rectangle(
                            (x0, y0),
                            cell_w,
                            cell_h,
                            facecolor="white",
                            edgecolor=color,
                            hatch="///",
                            linewidth=1.8,
                            zorder=2,
                        )
                    )
                    lbl = f"FIT ({row['n_fit']}/{row['n_total']})\n{row['xla_peak_in_use_gib']['median']:.1f} GiB"
                    ax.text(
                        c_idx,
                        y,
                        lbl,
                        ha="center",
                        va="center",
                        fontsize=8.6,
                        fontweight="bold",
                        color=color,
                        bbox={"boxstyle": "round,pad=0.09", "facecolor": "white", "edgecolor": "none", "alpha": 0.94},
                        zorder=4,
                    )
                else:
                    ax.add_patch(
                        Rectangle(
                            (x0, y0),
                            cell_w,
                            cell_h,
                            facecolor=fs.tint(color, 0.22),
                            edgecolor=color,
                            linewidth=1.8,
                            zorder=2,
                        )
                    )
                    lbl = f"FIT ({row['n_fit']}/{row['n_total']})\n{row['peak_allocated_gib']['median']:.1f} GiB"
                    ax.text(c_idx, y, lbl, ha="center", va="center", fontsize=8.6, fontweight="bold", color=fs.INK, zorder=4)
            elif st == "oom":
                ax.add_patch(
                    Rectangle(
                        (x0, y0),
                        cell_w,
                        cell_h,
                        facecolor=fs.PALETTE["red_1"],
                        edgecolor=fs.PALETTE["red_strong"],
                        linewidth=1.8,
                        zorder=2,
                    )
                )
                if r_spec["is_xla"]:
                    lbl = f"OOM ({row['n_oom']}/{row['n_total']})\nXLA"
                else:
                    lbl = f"OOM ({row['n_oom']}/{row['n_total']})\n{row['peak_reserved_gib']['median']:.1f} GiB"
                ax.text(
                    c_idx,
                    y,
                    lbl,
                    ha="center",
                    va="center",
                    fontsize=8.4,
                    fontweight="bold",
                    color=fs.PALETTE["red_strong"],
                    zorder=4,
                )
            else:
                ax.add_patch(
                    Rectangle(
                        (x0, y0),
                        cell_w,
                        cell_h,
                        facecolor=SKIP_CELL_BG,
                        edgecolor=fs.PALETTE["neutral"],
                        hatch="...",
                        linewidth=1.1,
                        zorder=2,
                    )
                )
                ax.text(c_idx, y, "Skip", ha="center", va="center", fontsize=9.8, color=fs.MUTED, zorder=4)

        bracket = _ceiling_bracket_from_entries(list(entries.values()), token_lookup)
        ax.text(len(targets) - 0.30, y, bracket, ha="left", va="center", fontsize=11.0, fontweight="bold", color=color)

    ax.axhline(4.65, color=fs.PALETTE["gray"], ls=":", lw=1.4, xmin=0.0, xmax=0.99, zorder=3)
    ax.axvline(2.5, color=fs.PALETTE["dark"], ls="--", lw=1.5, ymin=0.03, ymax=0.91, zorder=3)

    header_y = y_positions[0] + 0.56
    ax.text(1.0, header_y, "Tested fits & OOM wall", ha="center", va="bottom", fontsize=11.2, fontweight="bold", color=fs.INK)
    ax.text(5.5, header_y, "Skipped after OOM (12k to 32k)", ha="center", va="bottom", fontsize=11.2, color=fs.MUTED)
    ax.text(len(targets) - 0.30, header_y, "Ceiling [fit, OOM)", ha="left", va="bottom", fontsize=11.2, fontweight="bold", color=fs.INK)

    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels([_short_target(str(t["target"])) for t in targets], fontsize=12.0)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([r["label"] for r in rows_spec], fontsize=10.8)
    for tick_label, r_spec in zip(ax.get_yticklabels(), rows_spec, strict=True):
        tick_label.set_color(r_spec["color"])
        tick_label.set_fontweight("bold")

    ax.set_xlim(-0.55, len(targets) + 1.55)
    ax.set_ylim(-0.55, header_y + 0.38)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    return fs.save(fig, out_dir, STEM_CEILINGS)


def _draw_pro6000_tradeoff(
    pro_doc: dict[str, Any],
    pro_agg: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Figure 3: Concise two-panel RTX PRO 6000 runtime vs. broken covalent bonds."""
    prov = pro_doc["provenance"]
    hw = prov["hardware"]
    wl = prov["workload"]
    n_seeds = min(pro_agg[("2k_30gd", spec["key"])]["n_total"] for spec in PRO6000_MODELS)

    two_targets = ("2k_30gd", "4k_10fd")
    x_two = np.arange(len(two_targets), dtype=float)
    x_labels = [f"{_short_target(t)} ({pro_agg[(t, 'af3')]['tokens']:,})" for t in two_targets]
    bar_w = 0.145
    offsets = (np.arange(len(PRO6000_MODELS)) - 2.0) * (bar_w + 0.018)

    fig, (ax_time, ax_bond) = plt.subplots(1, 2, figsize=(13.6, 5.6))
    subtitle = fs.settings(
        f"RTX PRO 6000 96 GB ({hw['node']})",
        int(wl["samples"]),
        None,
        int(wl["steps"]),
        f"n = {n_seeds} seeds",
    )
    fs.header(fig, TITLES[STEM_TRADEOFF], subtitle)

    legend_handles = [
        Patch(facecolor=spec["color"], edgecolor="black", linewidth=1.4, label=spec["label"])
        for spec in PRO6000_MODELS
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="X",
            linestyle="None",
            color=fs.PALETTE["red_strong"],
            markeredgecolor="black",
            markersize=9.5,
            label=f"GPU OOM ({n_seeds}/{n_seeds})",
        )
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.858),
        ncol=3,
        frameon=False,
        fontsize=11.4,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.67, bottom=0.125, wspace=0.25)

    # ------------------------------------------------------------------
    # Panel (a): Cold runtime (s)
    # ------------------------------------------------------------------
    max_cold = max(
        pro_agg[(t, spec["key"])]["cold_s"]["max"]
        for t in two_targets
        for spec in PRO6000_MODELS
        if pro_agg[(t, spec["key"])]["status"] == "fit"
    )
    y_top_time = max(1000.0, _nice_ceil(max_cold * 1.18, 100.0))

    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(PRO6000_MODELS):
            r = pro_agg[(t_key, spec["key"])]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                st = r["cold_s"]
                med = st["median"]
                lo, hi = _err_bounds(st)
                ax_time.bar(xp, med, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.5, zorder=3)
                if lo > 0.0 or hi > 0.0:
                    ax_time.errorbar(
                        xp, med, yerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.5, capsize=3.5, zorder=4
                    )
                ax_time.text(
                    xp,
                    st["max"] + y_top_time * 0.020,
                    f"{int(round(med))}",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold" if spec["key"].startswith("bioir_") else "normal",
                    color=fs.INK,
                    zorder=5,
                )
            else:
                ax_time.scatter(
                    [xp],
                    [y_top_time * 0.045],
                    marker="X",
                    s=110,
                    color=fs.PALETTE["red_strong"],
                    edgecolor="black",
                    lw=0.9,
                    zorder=5,
                )
                ax_time.text(
                    xp,
                    y_top_time * 0.095,
                    "OOM",
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    fontweight="bold",
                    color=fs.PALETTE["red_strong"],
                    zorder=5,
                )

    time_top_tick = float(math.floor(y_top_time / 200.0) * 200.0)
    ax_time.set_xticks(x_two)
    ax_time.set_xticklabels(x_labels, fontsize=12.5)
    ax_time.set_xlim(-0.52, len(two_targets) - 0.48)
    ax_time.set_ylim(0.0, y_top_time)
    ax_time.set_yticks(np.arange(0.0, time_top_tick + 1.0, 200.0))
    ax_time.spines["left"].set_bounds(0.0, time_top_tick)
    ax_time.set_ylabel("Cold runtime (s)", fontsize=14.0, y=(time_top_tick * 0.5) / y_top_time)
    ax_time.set_title("(a) Cold runtime (s)", loc="left", fontsize=14.0, fontweight="bold", pad=12)
    fs.light_grid(ax_time, "y")

    # ------------------------------------------------------------------
    # Panel (b): Broken covalent bonds (CCP4)
    # ------------------------------------------------------------------
    max_bond = max(
        pro_agg[(t, spec["key"])]["bond_outliers_top"]["max"]
        for t in two_targets
        for spec in PRO6000_MODELS
        if pro_agg[(t, spec["key"])]["bond_outliers_top"] is not None
    )
    y_top_bond = max(1000.0, _nice_ceil(max_bond * 1.15, 100.0))

    for t_idx, t_key in enumerate(two_targets):
        for m_idx, spec in enumerate(PRO6000_MODELS):
            r = pro_agg[(t_key, spec["key"])]
            xp = x_two[t_idx] + offsets[m_idx]
            if r["status"] == "fit":
                st = r["bond_outliers_top"]
                med = st["median"]
                lo, hi = _err_bounds(st)
                ax_bond.bar(xp, med, width=bar_w, facecolor=spec["color"], edgecolor="black", linewidth=1.5, zorder=3)
                if lo > 0.0 or hi > 0.0:
                    ax_bond.errorbar(
                        xp, med, yerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.5, capsize=3.5, zorder=4
                    )
                ax_bond.text(
                    xp,
                    max(med, st["max"]) + y_top_bond * 0.020,
                    f"{int(round(med))}",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold" if spec["key"].startswith("bioir_") else "normal",
                    color=fs.INK,
                    zorder=5,
                )
            else:
                ax_bond.scatter(
                    [xp],
                    [y_top_bond * 0.045],
                    marker="X",
                    s=110,
                    color=fs.PALETTE["red_strong"],
                    edgecolor="black",
                    lw=0.9,
                    zorder=5,
                )
                ax_bond.text(
                    xp,
                    y_top_bond * 0.095,
                    "OOM",
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    fontweight="bold",
                    color=fs.PALETTE["red_strong"],
                    zorder=5,
                )

    bond_top_tick = float(math.floor(y_top_bond / 200.0) * 200.0)
    ax_bond.set_xticks(x_two)
    ax_bond.set_xticklabels(x_labels, fontsize=12.5)
    ax_bond.set_xlim(-0.52, len(two_targets) - 0.48)
    ax_bond.set_ylim(0.0, y_top_bond)
    ax_bond.set_yticks(np.arange(0.0, bond_top_tick + 1.0, 200.0))
    ax_bond.spines["left"].set_bounds(0.0, bond_top_tick)
    ax_bond.set_ylabel("Broken covalent bonds (CCP4)", fontsize=14.0, y=(bond_top_tick * 0.5) / y_top_bond)
    ax_bond.set_title("(b) Broken covalent bonds", loc="left", fontsize=14.0, fontweight="bold", pad=12)
    fs.light_grid(ax_bond, "y")

    return fs.save(fig, out_dir, STEM_TRADEOFF)


def draw(h100_doc: dict[str, Any], pro_doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render all three concise VirtualFold baseline figures in ``figures4papers`` style."""
    fs.apply("compact")
    h100_agg = aggregate_h100(h100_doc)
    pro_agg = aggregate_pro6000(pro_doc)
    _print_audited_summary(h100_agg, pro_doc, pro_agg)
    written: list[Path] = []
    written.extend(_draw_h100_af3(h100_doc, h100_agg, out_dir))
    written.extend(_draw_ceilings(h100_doc, h100_agg, pro_doc, pro_agg, out_dir))
    written.extend(_draw_pro6000_tradeoff(pro_doc, pro_agg, out_dir))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot concise VirtualFold external baseline figures from audited H100 and RTX PRO 6000 JSON datasets."
    )
    parser.add_argument(
        "--h100-data",
        type=Path,
        default=DEFAULT_H100_DATA,
        help="Path to audited H100 official-af3 JSON summary.",
    )
    parser.add_argument(
        "--pro6000-data",
        type=Path,
        default=DEFAULT_PRO6000_DATA,
        help="Path to audited RTX PRO 6000 five-model JSON summary.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for 300 dpi PNG and header-free PDF files.",
    )
    args = parser.parse_args(argv)
    h100_doc = load_json(args.h100_data)
    pro_doc = load_json(args.pro6000_data)
    draw(h100_doc, pro_doc, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
