#!/usr/bin/env python3
"""Plot ResFold benchmark memory ceilings, compute speed, communication, and E2E accuracy in ``figures4papers`` style.

Reads ``benchmark_summary.json`` written by ``benchmarks/run/resfold_benchmark.py`` and optionally overlays
``baseline_summary.json`` from ``tools/official_baseline/score_baseline.py``. Writes up to five 300 dpi PNG +
header-free PDF pairs using ``benchmarks/figures/figstyle.py``:
1. ``fig-benchmark-memory``: Peak GPU memory vs length + OOM ceilings, and trunk vs diffusion peak memory breakdown.
2. ``fig-benchmark-speed``: End-to-end compute time vs length (with speedup callouts) + stacked phase breakdown.
3. ``fig-benchmark-accuracy``: End-to-end TM-score, CA lDDT, and local covalent geometry (or coord RMSD drift).
4. ``fig-benchmark-comm``: Host-GPU transfer volume, achieved fetch rate, and exposed wait-for-data % of wall time.
5. ``fig-benchmark-overview``: Compact 3- or 4-panel summary row across memory, speed, accuracy, and communication.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MODEL_LABELS = {
    "af3": "AlphaFold 3",
    "boltz2": "Boltz-2",
    "openfold3": "OpenFold3",
}

SERIES_STYLE: dict[str, dict[str, Any]] = {
    "resfold_mxfp8_head_mixed": {
        "label": "ResFold MXFP8 + head-mixed",
        "color": fs.PALETTE["blue_main"],
        "marker": "o",
        "ls": "-",
        "hollow": False,
        "zorder": 5,
    },
    "resfold_mxfp8_u2_pruned": {
        "label": "ResFold MXFP8 + u2 pruned",
        "color": fs.PALETTE["blue_secondary"],
        "marker": "^",
        "ls": "--",
        "hollow": False,
        "zorder": 4,
    },
    "resfold_int4_head_mixed": {
        "label": "ResFold INT4 + head-mixed",
        "color": fs.PALETTE["teal"],
        "marker": "D",
        "ls": "-.",
        "hollow": False,
        "zorder": 4,
    },
    "resfold_int4_int4": {
        "label": "ResFold INT4 + INT4",
        "color": fs.PALETTE["violet"],
        "marker": "p",
        "ls": ":",
        "hollow": False,
        "zorder": 3,
    },
    "resfold_int4_u2_only": {
        "label": "ResFold INT4 + u2 only",
        "color": fs.PALETTE["dark"],
        "marker": "d",
        "ls": ":",
        "hollow": True,
        "zorder": 3,
    },
    "resfold_mxfp8_u2_3d": {
        "label": "ResFold MXFP8 + u2+3D",
        "color": fs.PALETTE["green_3"],
        "marker": "h",
        "ls": "-",
        "hollow": False,
        "zorder": 3,
    },
    "resfold_mxfp8_int4": {
        "label": "ResFold MXFP8 + INT4",
        "color": fs.PALETTE["green_2"],
        "marker": "v",
        "ls": ":",
        "hollow": False,
        "zorder": 3,
    },
    "control_bf16": {
        "label": "StreamFold BF16 control",
        "color": fs.PALETTE["green_4"],
        "marker": "s",
        "ls": "--",
        "hollow": False,
        "zorder": 3,
    },
    "official-af3": {
        "label": "Official AF3 (XLA in-use)",
        "color": fs.PROGRAM["official AF3"],
        "marker": "P",
        "ls": "-",
        "hollow": True,
        "zorder": 2,
    },
    "native-boltz2": {
        "label": "Native Boltz-2",
        "color": fs.PROGRAM["native Boltz-2"],
        "marker": "X",
        "ls": "-",
        "hollow": False,
        "zorder": 2,
    },
    "native-openfold3": {
        "label": "Native OpenFold3",
        "color": fs.PROGRAM["native OpenFold3"],
        "marker": "<",
        "ls": "-",
        "hollow": False,
        "zorder": 2,
    },
}

SERIES_ORDER = (
    "resfold_mxfp8_head_mixed",
    "resfold_mxfp8_u2_pruned",
    "resfold_int4_head_mixed",
    "resfold_int4_int4",
    "resfold_int4_u2_only",
    "resfold_mxfp8_u2_3d",
    "resfold_mxfp8_int4",
    "control_bf16",
    "official-af3",
    "native-boltz2",
    "native-openfold3",
)


def _style_for(series_key: str) -> dict[str, Any]:
    if series_key in SERIES_STYLE:
        return SERIES_STYLE[series_key]
    return {
        "label": series_key,
        "color": fs.PALETTE["gray"],
        "marker": "o",
        "ls": "-",
        "hollow": False,
        "zorder": 2,
    }


def _compact_gpu(name: str | None) -> str:
    if not name or name == "cpu":
        return "CPU"
    out = str(name).strip()
    for pfx in ("NVIDIA GeForce ", "NVIDIA "):
        if out.startswith(pfx):
            out = out[len(pfx):]
            break
    out = out.replace(" Blackwell Server Edition", "").replace(" Server Edition", "")
    return out


def _infer_vram_gib(rows: Sequence[Mapping[str, Any]], explicit: float | None) -> float | None:
    if explicit is not None:
        return float(explicit)
    for r in rows:
        tot = r.get("gpu_total_gib")
        if tot is not None and float(tot) > 0:
            return round(float(tot))
        g = str(r.get("gpu_name") or "").upper()
        if "PRO 6000" in g or "PRO6000" in g:
            return 96.0
        if "H100" in g:
            return 80.0
        if "5090" in g:
            return 32.0
        if "A100" in g:
            return 40.0
    return None


def _normalize_official_rows(baseline_doc: Mapping[str, Any], model_filter: str) -> list[dict[str, Any]]:
    raw_rows = baseline_doc.get("rows") or []
    if not raw_rows and isinstance(baseline_doc.get("results"), list):
        raw_rows = baseline_doc["results"]
    out: list[dict[str, Any]] = []
    for r in raw_rows:
        if str(r.get("model")) != model_filter:
            continue
        program = str(r.get("program") or "")
        tokens = r.get("tokens")
        if tokens is None:
            continue
        xla = r.get("xla_peak_in_use_gib")
        alloc = r.get("peak_allocated_gib")
        mem_gib = float(xla) if (program == "official-af3" and xla is not None) else (
            float(alloc) if alloc is not None else None
        )
        c_top = r.get("clashes_top")
        b_top = r.get("bond_outliers_top")
        a_top = r.get("angle_outliers_top")
        out.append({
            "model": model_filter,
            "series": program,
            "is_official": True,
            "is_xla": program == "official-af3",
            "case": str(r.get("target") or f"n{tokens}"),
            "tokens": int(tokens),
            "status": str(r.get("status") or "error"),
            "warm_median_s": r.get("warm_median_s"),
            "warm_spread_pct": r.get("warm_spread_pct"),
            "cold_s": r.get("cold_s"),
            "trunk_s": None,
            "diffusion_s": None,
            "heads_s": None,
            "mem_gib": mem_gib,
            "trunk_mem_gib": None,
            "diffusion_mem_gib": None,
            "heads_mem_gib": None,
            "tm_score": r.get("tm_score"),
            "lddt": r.get("lddt"),
            "geometry_status": r.get("geometry_status"),
            "clashes_top": c_top,
            "bond_outliers_top": b_top,
            "angle_outliers_top": a_top,
            "total_geom_defects": (
                int(c_top) + int(b_top) + int(a_top)
                if r.get("geometry_status") == "ok" and None not in (c_top, b_top, a_top)
                else None
            ),
            "coord_rmsd_vs_control": None,
            "speedup_vs_control": None,
            "comm_total_gib": None,
            "comm_h2d_gib": None,
            "comm_d2h_gib": None,
            "comm_h2d_gib_per_s": None,
            "comm_exposed_wait_s": None,
            "comm_wait_pct": None,
            "comm_overlap_pct": None,
            "comm_traffic_reduction_vs_control": None,
            "gpu_name": r.get("gpu_name"),
            "gpu_total_gib": None,
            "recycles": None,
            "steps": None,
            "samples": None,
            "warmup": 1 if r.get("warm_median_s") is not None else 0,
        })
    return out


def _aggregate_series_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collapse multiple seeds for the same ``(series, case, tokens)`` by mean/median for plotting."""
    grouped: dict[tuple[str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(str(r["series"]), str(r["case"]), int(r["tokens"]))].append(r)

    def _mean(vals: list[float]) -> float | None:
        return round(float(np.mean(vals)), 5) if vals else None

    out: list[dict[str, Any]] = []
    for (series, case, tokens), grp in grouped.items():
        statuses = [str(x["status"]) for x in grp]
        status = "fit" if any(s == "fit" for s in statuses) else ("oom" if "oom" in statuses else statuses[0])
        fit_grp = [x for x in grp if str(x["status"]) == "fit"] or grp
        use_warm = any(x.get("warm_median_s") is not None for x in fit_grp)
        time_vals = [
            float(x["warm_median_s"] if use_warm else x["cold_s"])
            for x in fit_grp
            if (x.get("warm_median_s") if use_warm else x.get("cold_s")) is not None
        ]
        spread_vals = [float(x["warm_spread_pct"]) for x in fit_grp if x.get("warm_spread_pct") is not None]
        first = fit_grp[0]
        out.append({
            "model": first["model"],
            "series": series,
            "is_official": bool(first.get("is_official", False)),
            "is_xla": bool(first.get("is_xla", False)),
            "case": case,
            "tokens": tokens,
            "tokens_k": tokens / 1000.0,
            "status": status,
            "use_warm": use_warm,
            "time_s": _mean(time_vals),
            "time_spread_pct": _mean(spread_vals),
            "trunk_s": _mean([float(x["trunk_s"]) for x in fit_grp if x.get("trunk_s") is not None]),
            "diffusion_s": _mean([float(x["diffusion_s"]) for x in fit_grp if x.get("diffusion_s") is not None]),
            "heads_s": _mean([float(x["heads_s"]) for x in fit_grp if x.get("heads_s") is not None]),
            "mem_gib": _mean([float(x["mem_gib"]) for x in fit_grp if x.get("mem_gib") is not None]),
            "trunk_mem_gib": _mean([float(x["trunk_mem_gib"]) for x in fit_grp if x.get("trunk_mem_gib") is not None]),
            "diffusion_mem_gib": _mean(
                [float(x["diffusion_mem_gib"]) for x in fit_grp if x.get("diffusion_mem_gib") is not None]
            ),
            "heads_mem_gib": _mean([float(x["heads_mem_gib"]) for x in fit_grp if x.get("heads_mem_gib") is not None]),
            "tm_score": _mean([float(x["tm_score"]) for x in fit_grp if x.get("tm_score") is not None]),
            "lddt": _mean([float(x["lddt"]) for x in fit_grp if x.get("lddt") is not None]),
            "total_geom_defects": _mean(
                [float(x["total_geom_defects"]) for x in fit_grp if x.get("total_geom_defects") is not None]
            ),
            "coord_rmsd_vs_control": _mean(
                [float(x["coord_rmsd_vs_control"]) for x in fit_grp if x.get("coord_rmsd_vs_control") is not None]
            ),
            "speedup_vs_control": _mean(
                [float(x["speedup_vs_control"]) for x in fit_grp if x.get("speedup_vs_control") is not None]
            ),
            "comm_total_gib": _mean([float(x["comm_total_gib"]) for x in fit_grp if x.get("comm_total_gib") is not None]),
            "comm_h2d_gib": _mean([float(x["comm_h2d_gib"]) for x in fit_grp if x.get("comm_h2d_gib") is not None]),
            "comm_d2h_gib": _mean([float(x["comm_d2h_gib"]) for x in fit_grp if x.get("comm_d2h_gib") is not None]),
            "comm_h2d_gib_per_s": _mean(
                [float(x["comm_h2d_gib_per_s"]) for x in fit_grp if x.get("comm_h2d_gib_per_s") is not None]
            ),
            "comm_exposed_wait_s": _mean(
                [float(x["comm_exposed_wait_s"]) for x in fit_grp if x.get("comm_exposed_wait_s") is not None]
            ),
            "comm_wait_pct": _mean([float(x["comm_wait_pct"]) for x in fit_grp if x.get("comm_wait_pct") is not None]),
            "comm_overlap_pct": _mean(
                [float(x["comm_overlap_pct"]) for x in fit_grp if x.get("comm_overlap_pct") is not None]
            ),
            "comm_traffic_reduction_vs_control": _mean(
                [
                    float(x["comm_traffic_reduction_vs_control"])
                    for x in fit_grp
                    if x.get("comm_traffic_reduction_vs_control") is not None
                ]
            ),
            "gpu_name": first.get("gpu_name"),
            "gpu_total_gib": first.get("gpu_total_gib"),
            "recycles": first.get("recycles"),
            "steps": first.get("steps"),
            "samples": first.get("samples"),
        })
    return sorted(out, key=lambda d: (SERIES_ORDER.index(d["series"]) if d["series"] in SERIES_ORDER else 99, d["tokens"]))


def _load_model_rows(
    bench_doc: Mapping[str, Any],
    official_doc: Mapping[str, Any] | None,
    model_name: str,
) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    for r in bench_doc.get("rows") or []:
        if str(r.get("model")) != model_name:
            continue
        c_top, b_top, a_top = r.get("clashes_top"), r.get("bond_outliers_top"), r.get("angle_outliers_top")
        geom_tot = (
            int(c_top) + int(b_top) + int(a_top)
            if r.get("geometry_status") == "ok" and None not in (c_top, b_top, a_top)
            else None
        )
        raw.append({
            "model": model_name,
            "series": str(r.get("arm")),
            "is_official": False,
            "is_xla": False,
            "case": str(r.get("case")),
            "tokens": int(r["tokens"]),
            "status": str(r.get("status") or "error"),
            "warm_median_s": r.get("warm_median_s"),
            "warm_spread_pct": r.get("warm_spread_pct"),
            "cold_s": r.get("cold_s"),
            "trunk_s": r.get("trunk_s"),
            "diffusion_s": r.get("diffusion_s"),
            "heads_s": r.get("heads_s"),
            "mem_gib": r.get("peak_allocated_gib"),
            "trunk_mem_gib": r.get("trunk_peak_allocated_gib"),
            "diffusion_mem_gib": r.get("diffusion_peak_allocated_gib"),
            "heads_mem_gib": r.get("heads_peak_allocated_gib"),
            "tm_score": r.get("tm_score"),
            "lddt": r.get("lddt"),
            "geometry_status": r.get("geometry_status"),
            "clashes_top": c_top,
            "bond_outliers_top": b_top,
            "angle_outliers_top": a_top,
            "total_geom_defects": geom_tot,
            "coord_rmsd_vs_control": r.get("coord_rmsd_vs_control"),
            "speedup_vs_control": r.get("speedup_vs_control"),
            "comm_total_gib": r.get("comm_total_gib"),
            "comm_h2d_gib": r.get("comm_h2d_gib"),
            "comm_d2h_gib": r.get("comm_d2h_gib"),
            "comm_h2d_gib_per_s": r.get("comm_h2d_gib_per_s"),
            "comm_exposed_wait_s": r.get("comm_exposed_wait_s"),
            "comm_wait_pct": r.get("comm_wait_pct"),
            "comm_overlap_pct": r.get("comm_overlap_pct"),
            "comm_traffic_reduction_vs_control": r.get("comm_traffic_reduction_vs_control"),
            "gpu_name": r.get("gpu_name"),
            "gpu_total_gib": r.get("gpu_total_gib"),
            "recycles": r.get("recycles"),
            "steps": r.get("steps"),
            "samples": r.get("samples"),
        })
    if official_doc is not None:
        raw.extend(_normalize_official_rows(official_doc, model_name))
    return _aggregate_series_rows(raw)


def _settings_subtitle(rows: Sequence[Mapping[str, Any]], model_name: str) -> str:
    gpus = [str(r["gpu_name"]) for r in rows if r.get("gpu_name") and not r.get("is_official")]
    gpu_str = _compact_gpu(gpus[0]) if gpus else "CPU"
    rec = next((r["recycles"] for r in rows if r.get("recycles") is not None), None)
    steps = next((r["steps"] for r in rows if r.get("steps") is not None), None)
    smp = next((r["samples"] for r in rows if r.get("samples") is not None), None)
    passes = None if rec is None else int(rec) + 1
    model_title = MODEL_LABELS.get(model_name, model_name)
    return fs.settings(gpu_str, smp, passes, steps, f"{model_title}")


def _series_present(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    present = {str(r["series"]) for r in rows}
    ordered = [s for s in SERIES_ORDER if s in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def _series_handles(series_keys: Sequence[str]) -> list[Line2D]:
    handles = []
    for k in series_keys:
        st = _style_for(k)
        handles.append(
            Line2D(
                [0], [0],
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                markersize=8,
                markerfacecolor="white" if st["hollow"] else st["color"],
                markeredgecolor=st["color"],
                markeredgewidth=2.0,
                linewidth=2.4,
                label=st["label"],
            )
        )
    return handles


def _place_top_legend(fig, handles: Sequence[Any], *, ncol: int | None = None, y_anchor: float = 0.875) -> None:
    if not handles:
        return
    n_cols = ncol or min(3, len(handles))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y_anchor),
        ncol=n_cols,
        frameon=False,
        fontsize=12.5,
        columnspacing=1.3,
        handlelength=2.2,
    )


def _plot_line_series(
    ax,
    rows: Sequence[Mapping[str, Any]],
    series_keys: Sequence[str],
    y_key: str,
    *,
    show_oom: bool = False,
    vram_gib: float | None = None,
) -> bool:
    plotted = False
    for s_key in series_keys:
        st = _style_for(s_key)
        s_rows = [r for r in rows if r["series"] == s_key]
        fit_rows = [r for r in s_rows if r["status"] == "fit" and r.get(y_key) is not None]
        if fit_rows:
            xs = [r["tokens_k"] for r in fit_rows]
            ys = [float(r[y_key]) for r in fit_rows]
            ax.plot(
                xs, ys,
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                markerfacecolor="white" if st["hollow"] else st["color"],
                markeredgecolor=st["color"],
                markeredgewidth=2.0,
                linewidth=2.4,
                markersize=8.5,
                zorder=st["zorder"],
            )
            plotted = True
        if show_oom:
            oom_rows = [r for r in s_rows if r["status"] == "oom"]
            if oom_rows:
                first_oom = min(oom_rows, key=lambda r: r["tokens"])
                y_oom = (
                    float(first_oom[y_key])
                    if first_oom.get(y_key) is not None
                    else (float(vram_gib) if vram_gib else 1.0)
                )
                ax.scatter(
                    [first_oom["tokens_k"]], [y_oom],
                    marker="x",
                    s=110,
                    linewidths=2.4,
                    color=st["color"],
                    zorder=6,
                )
                ax.annotate(
                    "OOM",
                    (first_oom["tokens_k"], y_oom),
                    textcoords="offset points",
                    xytext=(4, 5),
                    fontsize=10.5,
                    color=st["color"],
                    fontweight="bold",
                )
                plotted = True
    return plotted


def _pick_bar_lengths(rows: Sequence[Mapping[str, Any]], max_bars: int = 3) -> list[int]:
    """Select up to ``max_bars`` token counts with good coverage of fitted lengths."""
    tok_counts: dict[int, int] = defaultdict(int)
    for r in rows:
        if r["status"] == "fit" and not r["is_official"]:
            tok_counts[int(r["tokens"])] += 1
    if not tok_counts:
        return []
    ordered = sorted(tok_counts)
    if len(ordered) <= max_bars:
        return ordered
    picks = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    return list(dict.fromkeys(picks))


def _set_token_xticks(ax, rows: Sequence[Mapping[str, Any]]) -> None:
    toks = sorted({float(r["tokens_k"]) for r in rows if r["status"] in ("fit", "oom")})
    if not toks:
        return
    max_k = max(toks)
    min_k = min(toks)
    if max_k >= 2.0:
        step = 8 if max_k > 36.0 else (4 if max_k > 12.0 else 2)
        hi = int(math.ceil(max_k / step) * step)
        ticks = [float(v) for v in range(0, hi + 1, step)]
        labels = ["0" if v == 0 else f"{int(v)}k" for v in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.04 * max_k if min_k > 0 else 0.0, max_k * 1.04)
    else:
        ax.set_xticks(toks)
        ax.set_xticklabels([f"{t * 1000:.0f}" for t in toks])


def _print_summary_table(title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    print(f"=== {title} ===")
    for r in rows:
        print(
            f"  {r['series']:24s} case={r['case']:10s} tokens={r['tokens']:6d} status={r['status']:10s} "
            f"mem={r['mem_gib']} GiB time={r['time_s']}s tm={r['tm_score']} lddt={r['lddt']} "
            f"geom={r['total_geom_defects']} rmsd_ctrl={r['coord_rmsd_vs_control']}"
        )


def plot_model_suite(
    *,
    bench_doc: Mapping[str, Any],
    official_doc: Mapping[str, Any] | None,
    model_name: str,
    vram_gib: float | None,
    out_dir: Path,
    suffix: str,
) -> list[Path]:
    rows = _load_model_rows(bench_doc, official_doc, model_name)
    if not rows:
        raise ValueError(f"no plottable benchmark rows for model {model_name!r}")

    _print_summary_table(f"{model_name}{suffix}", rows)
    series_keys = _series_present(rows)
    has_xla = any(r["is_xla"] for r in rows)
    subtitle = _settings_subtitle(rows, model_name)
    vram = _infer_vram_gib(rows, vram_gib)
    use_warm = any(r["use_warm"] for r in rows if not r["is_official"])
    time_kind = "Warm median" if use_warm else "Cold"

    legend_handles = _series_handles(series_keys)
    written: list[Path] = []
    common_foot = []
    if has_xla:
        common_foot.append("Note: Official AF3 reports XLA peak_bytes_in_use (open marker); not ratioed to PyTorch peaks.")

    # ---------------- Figure 1: Memory & Ceilings ----------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 6.8))
    _plot_line_series(ax_l, rows, series_keys, "mem_gib", show_oom=True, vram_gib=vram)
    if vram is not None:
        ax_l.axhline(vram, color=fs.PALETTE["dark"], linestyle=":", linewidth=1.8)
        ax_l.text(
            0.02,
            vram,
            f" {vram:.0f} GiB VRAM",
            transform=ax_l.get_yaxis_transform(),
            fontsize=10.5,
            color=fs.PALETTE["dark"],
            va="bottom",
            ha="left",
        )
    fs.light_grid(ax_l, "y")
    mem_vals = [float(r["mem_gib"]) for r in rows if r.get("mem_gib") is not None]
    mem_top = max(mem_vals + ([float(vram)] if vram is not None else [0.0]), default=1.0)
    ax_l.set_ylim(0.0, mem_top * 1.10)
    ax_l.set_xlabel("Sequence length (k tokens)")
    ax_l.set_ylabel("Peak GPU memory (GiB)")
    ax_l.set_title("Allocated peak vs. sequence length", pad=8)
    _set_token_xticks(ax_l, rows)

    bar_toks = _pick_bar_lengths(rows, max_bars=3)
    resfold_series = [s for s in series_keys if not _style_for(s)["hollow"] and s not in ("native-boltz2", "native-openfold3")]
    has_phase_mem = any(
        any(r.get(k) is not None for k in ("trunk_mem_gib", "diffusion_mem_gib", "heads_mem_gib"))
        for r in rows if r["status"] == "fit" and not r["is_official"]
    )
    max_bar_mem = 0.0
    if bar_toks and resfold_series:
        x_base = np.arange(len(bar_toks), dtype=float)
        width = 0.72 / max(1, len(resfold_series))
        for idx_s, s_key in enumerate(resfold_series):
            st = _style_for(s_key)
            offsets = x_base + (idx_s - (len(resfold_series) - 1) / 2.0) * width
            if has_phase_mem:
                trunk_v = []
                diff_v = []
                for t in bar_toks:
                    hit = next((r for r in rows if r["series"] == s_key and r["tokens"] == t and r["status"] == "fit"), None)
                    tv = float(hit["trunk_mem_gib"] or 0.0) if hit else 0.0
                    dv = float(hit["diffusion_mem_gib"] or 0.0) if hit else 0.0
                    trunk_v.append(tv)
                    diff_v.append(dv)
                    max_bar_mem = max(max_bar_mem, tv, dv)
                half_w = width * 0.44
                ax_r.bar(
                    offsets - half_w * 0.52, trunk_v, width=half_w,
                    color=st["color"], edgecolor="black", linewidth=1.4,
                )
                ax_r.bar(
                    offsets + half_w * 0.52, diff_v, width=half_w,
                    color=fs.tint(st["color"], 0.45), edgecolor="black", linewidth=1.4, hatch="//",
                )
            else:
                vals = []
                for t in bar_toks:
                    hit = next((r for r in rows if r["series"] == s_key and r["tokens"] == t and r["status"] == "fit"), None)
                    v = float(hit["mem_gib"] or 0.0) if hit else 0.0
                    vals.append(v)
                    max_bar_mem = max(max_bar_mem, v)
                ax_r.bar(offsets, vals, width=width * 0.9, color=st["color"], edgecolor="black", linewidth=1.6)
        ax_r.set_xticks(x_base)
        ax_r.set_xticklabels([f"{t / 1000.0:.1f}k" for t in bar_toks])
        if has_phase_mem:
            ax_r.legend(
                handles=[
                    Patch(facecolor=fs.PALETTE["neutral"], edgecolor="black", linewidth=1.4, label="Trunk peak"),
                    Patch(facecolor="white", edgecolor="black", linewidth=1.4, hatch="//", label="Diffusion peak"),
                ],
                loc="upper left", frameon=False, fontsize=11,
            )
    if vram is not None:
        ax_r.axhline(vram, color=fs.PALETTE["dark"], linestyle=":", linewidth=1.8)
    fs.light_grid(ax_r, "y")
    bar_top = max(max_bar_mem * 1.22, (float(vram) * 1.24) if vram is not None else 1.0)
    ax_r.set_ylim(0.0, bar_top)
    ax_r.set_xlabel("Fitted complex size")
    ax_r.set_ylabel("Phase allocated peak (GiB)")
    ax_r.set_title("Trunk vs. diffusion memory", pad=8)

    n_leg_cols = min(3, max(1, len(legend_handles)))
    n_leg_rows = math.ceil(len(legend_handles) / n_leg_cols)
    top_2p = 0.69 if n_leg_rows >= 2 else 0.75
    bottom_2p = 0.165
    fs.header(fig, f"Peak GPU memory and length ceilings ({MODEL_LABELS.get(model_name, model_name)})", subtitle, top_inches=0.18)
    _place_top_legend(fig, legend_handles, ncol=n_leg_cols, y_anchor=0.872)
    fs.footnote(fig, "Crosses mark smallest GPU OOM; primary counter: max_memory_allocated.", *common_foot, bottom_inches=0.08)
    fig.subplots_adjust(left=0.075, right=0.975, top=top_2p, bottom=bottom_2p, wspace=0.24)
    written.extend(fs.save(fig, out_dir, f"fig-benchmark-memory{suffix}"))

    # ---------------- Figure 2: Speed & Phase Breakdown ----------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 6.8))
    _plot_line_series(ax_l, rows, series_keys, "time_s", show_oom=False)
    # Annotate best ResFold speedup vs control_bf16 at largest fitted shared point below the lowest curve.
    shared_ctrl = {r["tokens"]: r for r in rows if r["series"] == "control_bf16" and r["status"] == "fit" and r["time_s"]}
    if shared_ctrl and "resfold_mxfp8_head_mixed" in series_keys:
        best_pts = [
            r for r in rows
            if r["series"] == "resfold_mxfp8_head_mixed" and r["status"] == "fit" and r["tokens"] in shared_ctrl and r["time_s"]
        ]
        if best_pts:
            pt = best_pts[-1]
            sp = pt.get("speedup_vs_control") or (float(shared_ctrl[pt["tokens"]]["time_s"]) / float(pt["time_s"]))
            max_k = max((float(r["tokens_k"]) for r in rows if r["status"] == "fit"), default=pt["tokens_k"])
            at_right = pt["tokens_k"] >= max_k * 0.9
            ax_l.annotate(
                f"{sp:.2f}x vs ctrl",
                (pt["tokens_k"], float(pt["time_s"])),
                textcoords="offset points",
                xytext=(-6, -12) if at_right else (6, -12),
                ha="right" if at_right else "left",
                va="top",
                fontsize=11,
                color=_style_for("resfold_mxfp8_head_mixed")["color"],
                fontweight="bold",
            )
    fs.light_grid(ax_l, "y")
    ax_l.set_ylim(bottom=0.0)
    ax_l.set_xlabel("Sequence length (k tokens)")
    ax_l.set_ylabel(f"{time_kind} compute time (s)")
    ax_l.set_title("End-to-end compute time vs. length", pad=8)
    _set_token_xticks(ax_l, rows)

    if bar_toks and resfold_series:
        x_base = np.arange(len(bar_toks), dtype=float)
        width = 0.72 / max(1, len(resfold_series))
        has_phases = any(
            r.get("trunk_s") is not None or r.get("diffusion_s") is not None
            for r in rows if r["status"] == "fit" and not r["is_official"]
        )
        for idx_s, s_key in enumerate(resfold_series):
            st = _style_for(s_key)
            offsets = x_base + (idx_s - (len(resfold_series) - 1) / 2.0) * width
            if has_phases:
                tr_v, df_v, hd_v = [], [], []
                for t in bar_toks:
                    hit = next((r for r in rows if r["series"] == s_key and r["tokens"] == t and r["status"] == "fit"), None)
                    tr_v.append(float(hit["trunk_s"] or 0.0) if hit else 0.0)
                    df_v.append(float(hit["diffusion_s"] or 0.0) if hit else 0.0)
                    hd_v.append(float(hit["heads_s"] or 0.0) if hit else 0.0)
                tr_a, df_a = np.array(tr_v), np.array(df_v)
                ax_r.bar(offsets, tr_a, width=width * 0.9, color=fs.PHASE["trunk"], edgecolor="black", linewidth=1.6)
                ax_r.bar(offsets, df_a, width=width * 0.9, bottom=tr_a, color=fs.PHASE["diffusion"], edgecolor="black", linewidth=1.6)
                ax_r.bar(offsets, hd_v, width=width * 0.9, bottom=tr_a + df_a, color=fs.PHASE["confidence"], edgecolor="black", linewidth=1.6)
            else:
                tot_v = [
                    float(
                        next(
                            (r["time_s"] or 0.0 for r in rows if r["series"] == s_key and r["tokens"] == t and r["status"] == "fit"),
                            0.0,
                        )
                    )
                    for t in bar_toks
                ]
                ax_r.bar(offsets, tot_v, width=width * 0.9, color=st["color"], edgecolor="black", linewidth=1.6)
        ax_r.set_xticks(x_base)
        ax_r.set_xticklabels([f"{t / 1000.0:.1f}k" for t in bar_toks])
        if has_phases:
            ax_r.legend(
                handles=[
                    Patch(facecolor=fs.PHASE["trunk"], edgecolor="black", linewidth=1.5, label="Trunk"),
                    Patch(facecolor=fs.PHASE["diffusion"], edgecolor="black", linewidth=1.5, label="Diffusion"),
                    Patch(facecolor=fs.PHASE["confidence"], edgecolor="black", linewidth=1.5, label="Heads"),
                ],
                loc="upper left", frameon=False, fontsize=11,
            )
    fs.light_grid(ax_r, "y")
    ax_r.set_ylim(bottom=0.0)
    ax_r.set_xlabel("Fitted complex size")
    ax_r.set_ylabel(f"{time_kind} stage time (s)")
    ax_r.set_title("Trunk, diffusion, and heads breakdown", pad=8)

    fs.header(fig, f"Compute speed and phase breakdown ({MODEL_LABELS.get(model_name, model_name)})", subtitle, top_inches=0.18)
    _place_top_legend(fig, legend_handles, ncol=n_leg_cols, y_anchor=0.872)
    fs.footnote(fig, f"Timers synchronize CUDA before start/stop; metric: {time_kind.lower()} seconds.", bottom_inches=0.08)
    fig.subplots_adjust(left=0.075, right=0.975, top=top_2p, bottom=bottom_2p, wspace=0.24)
    written.extend(fs.save(fig, out_dir, f"fig-benchmark-speed{suffix}"))

    # ---------------- Figure 3: E2E Accuracy (TM, CA lDDT, Local Geometry / Coord RMSD) ----------------
    fig, (ax_tm, ax_ld, ax_gm) = plt.subplots(1, 3, figsize=(15.6, 6.8))
    has_tm = _plot_line_series(ax_tm, rows, series_keys, "tm_score")
    has_ld = _plot_line_series(ax_ld, rows, series_keys, "lddt")
    has_geom = _plot_line_series(ax_gm, rows, series_keys, "total_geom_defects")
    has_drift = False if has_geom else _plot_line_series(ax_gm, rows, [s for s in series_keys if s != "control_bf16"], "coord_rmsd_vs_control")

    for ax_a, title_a, ylabel_a, has_d in (
        (ax_tm, "Global fold (TM-score)", "TM-score", has_tm),
        (ax_ld, "Local distance accuracy (CA lDDT)", "CA lDDT", has_ld),
    ):
        fs.light_grid(ax_a, "y")
        if has_d:
            vals = [float(r["tm_score" if ax_a is ax_tm else "lddt"]) for r in rows if r["status"] == "fit" and r.get("tm_score" if ax_a is ax_tm else "lddt") is not None]
            lo = max(0.0, math.floor((min(vals) - 0.05) * 10) / 10.0) if vals else 0.0
            ax_a.set_ylim(lo, 1.03)
        else:
            ax_a.text(0.5, 0.5, "No experimental ref scored", transform=ax_a.transAxes, ha="center", va="center", color=fs.MUTED)
        ax_a.set_xlabel("Sequence length (k tokens)")
        ax_a.set_ylabel(ylabel_a)
        ax_a.set_title(title_a, pad=8)
        _set_token_xticks(ax_a, rows)

    fs.light_grid(ax_gm, "y")
    if has_geom:
        geom_vals = [float(r["total_geom_defects"]) for r in rows if r["status"] == "fit" and r.get("total_geom_defects") is not None]
        ax_gm.set_ylim(0.0, max(3.6, (max(geom_vals) if geom_vals else 3.0) * 1.18))
        ax_gm.set_ylabel("Covalent defects (clash + bond + angle)")
        ax_gm.set_title("Local covalent geometry", pad=8)
    elif has_drift:
        ax_gm.set_ylim(bottom=0.0)
        ax_gm.set_ylabel("Coord RMSD vs. control_bf16 (A)")
        ax_gm.set_title("Coordinate drift vs. BF16 control", pad=8)
    else:
        ax_gm.text(0.5, 0.5, "Geometry / drift N/A", transform=ax_gm.transAxes, ha="center", va="center", color=fs.MUTED)
        ax_gm.set_ylabel("Local geometry")
        ax_gm.set_title("Local geometry guard", pad=8)
    ax_gm.set_xlabel("Sequence length (k tokens)")
    _set_token_xticks(ax_gm, rows)

    n_leg3_cols = min(4, max(1, len(legend_handles)))
    top_3p = 0.69 if math.ceil(len(legend_handles) / n_leg3_cols) >= 2 else 0.75
    fs.header(fig, f"End-to-end structure accuracy ({MODEL_LABELS.get(model_name, model_name)})", subtitle, top_inches=0.18)
    _place_top_legend(fig, legend_handles, ncol=n_leg3_cols, y_anchor=0.872)
    fs.footnote(fig, "End-to-end top-ranked samples scored with US-align TM-score, CA lDDT, and geometry guard.", bottom_inches=0.08)
    fig.subplots_adjust(left=0.06, right=0.985, top=top_3p, bottom=bottom_2p, wspace=0.28)
    written.extend(fs.save(fig, out_dir, f"fig-benchmark-accuracy{suffix}"))

    # ---------------- Figure 4: Host-GPU Communication & Overlap ----------------
    comm_series = [
        s
        for s in series_keys
        if any(
            r["series"] == s
            and r["status"] == "fit"
            and any(r.get(k) is not None for k in ("comm_total_gib", "comm_h2d_gib_per_s", "comm_wait_pct"))
            for r in rows
        )
    ]
    has_comm = bool(comm_series)
    if has_comm:
        comm_handles = _series_handles(comm_series)
        fig, (ax_tr, ax_bw, ax_wt) = plt.subplots(1, 3, figsize=(15.6, 6.8))
        _plot_line_series(ax_tr, rows, comm_series, "comm_total_gib")
        ctrl_comm = {
            r["tokens"]: r
            for r in rows
            if r["series"] == "control_bf16" and r["status"] == "fit" and r.get("comm_total_gib")
        }
        if ctrl_comm and "resfold_mxfp8_head_mixed" in comm_series:
            pts = [
                r
                for r in rows
                if r["series"] == "resfold_mxfp8_head_mixed"
                and r["status"] == "fit"
                and r["tokens"] in ctrl_comm
                and r.get("comm_total_gib")
            ]
            if pts:
                pt = pts[-1]
                cut = pt.get("comm_traffic_reduction_vs_control") or (
                    float(ctrl_comm[pt["tokens"]]["comm_total_gib"]) / float(pt["comm_total_gib"])
                )
                ax_tr.annotate(
                    f"{cut:.1f}x less PCIe",
                    (pt["tokens_k"], float(pt["comm_total_gib"])),
                    textcoords="offset points",
                    xytext=(-6, 8),
                    ha="right",
                    va="bottom",
                    fontsize=10.5,
                    color=_style_for("resfold_mxfp8_head_mixed")["color"],
                    fontweight="bold",
                )
        fs.light_grid(ax_tr, "y")
        ax_tr.set_ylim(bottom=0.0)
        ax_tr.set_xlabel("Sequence length (k tokens)")
        ax_tr.set_ylabel("Total PCIe traffic (GiB)")
        ax_tr.set_title("Host-GPU transfer volume", pad=8)
        _set_token_xticks(ax_tr, rows)

        has_bw = _plot_line_series(ax_bw, rows, comm_series, "comm_h2d_gib_per_s")
        fs.light_grid(ax_bw, "y")
        ax_bw.set_ylim(bottom=0.0)
        if not has_bw:
            ax_bw.text(0.5, 0.5, "H2D rate N/A", transform=ax_bw.transAxes, ha="center", va="center", color=fs.MUTED)
        ax_bw.set_xlabel("Sequence length (k tokens)")
        ax_bw.set_ylabel("Achieved H2D rate (GiB/s)")
        ax_bw.set_title("Host-to-GPU fetch rate", pad=8)
        _set_token_xticks(ax_bw, rows)

        has_wt = _plot_line_series(ax_wt, rows, comm_series, "comm_wait_pct")
        if has_wt and "resfold_mxfp8_head_mixed" in comm_series:
            wt_pts = [
                r
                for r in rows
                if r["series"] == "resfold_mxfp8_head_mixed"
                and r["status"] == "fit"
                and r.get("comm_wait_pct") is not None
            ]
            if wt_pts and wt_pts[-1].get("comm_overlap_pct") is not None:
                pt = wt_pts[-1]
                ax_wt.annotate(
                    f"{float(pt['comm_overlap_pct']):.0f}% hidden",
                    (pt["tokens_k"], float(pt["comm_wait_pct"])),
                    textcoords="offset points",
                    xytext=(-6, 8),
                    ha="right",
                    va="bottom",
                    fontsize=10.5,
                    color=_style_for("resfold_mxfp8_head_mixed")["color"],
                    fontweight="bold",
                )
        fs.light_grid(ax_wt, "y")
        ax_wt.set_ylim(bottom=0.0)
        if not has_wt:
            ax_wt.text(0.5, 0.5, "Wait stall N/A", transform=ax_wt.transAxes, ha="center", va="center", color=fs.MUTED)
        ax_wt.set_xlabel("Sequence length (k tokens)")
        ax_wt.set_ylabel("Exposed wait (% of wall time)")
        ax_wt.set_title("Wait-for-data overhead", pad=8)
        _set_token_xticks(ax_wt, rows)

        n_leg_c = min(4, max(1, len(comm_handles)))
        top_c = 0.69 if math.ceil(len(comm_handles) / n_leg_c) >= 2 else 0.75
        fs.header(
            fig,
            f"Host-GPU communication and overlap ({MODEL_LABELS.get(model_name, model_name)})",
            subtitle,
            top_inches=0.18,
        )
        _place_top_legend(fig, comm_handles, ncol=n_leg_c, y_anchor=0.872)
        fs.footnote(
            fig,
            "CUDA copy-stream bandwidth (GiB / load_s) and compute-stream stall events (% of wall time) via offload_events.",
            bottom_inches=0.08,
        )
        fig.subplots_adjust(left=0.06, right=0.985, top=top_c, bottom=bottom_2p, wspace=0.28)
        written.extend(fs.save(fig, out_dir, f"fig-benchmark-comm{suffix}"))

    # ---------------- Figure 5: Compact 3- or 4-Panel Overview ----------------
    n_ov = 4 if has_comm else 3
    fig = plt.figure(figsize=(18.6 if has_comm else 15.6, 6.4 if has_comm else 6.8))
    axes_ov = fig.subplots(1, n_ov)
    ax1, ax2, ax3 = axes_ov[0], axes_ov[1], axes_ov[2]
    _plot_line_series(ax1, rows, series_keys, "mem_gib", show_oom=True, vram_gib=vram)
    if vram is not None:
        ax1.axhline(vram, color=fs.PALETTE["dark"], linestyle=":", linewidth=1.8)
    fs.light_grid(ax1, "y")
    ax1.set_ylim(0.0, mem_top * 1.10)
    ax1.set_xlabel("Sequence length (k tokens)")
    ax1.set_ylabel("Peak GPU memory (GiB)")
    ax1.set_title("Memory & ceilings", pad=8)
    _set_token_xticks(ax1, rows)

    _plot_line_series(ax2, rows, series_keys, "time_s")
    fs.light_grid(ax2, "y")
    ax2.set_ylim(bottom=0.0)
    ax2.set_xlabel("Sequence length (k tokens)")
    ax2.set_ylabel(f"{time_kind} compute time (s)")
    ax2.set_title("End-to-end speed", pad=8)
    _set_token_xticks(ax2, rows)

    has_ov_tm = _plot_line_series(ax3, rows, series_keys, "tm_score")
    if has_ov_tm:
        vals = [float(r["tm_score"]) for r in rows if r["status"] == "fit" and r.get("tm_score") is not None]
        lo = max(0.0, math.floor((min(vals) - 0.05) * 10) / 10.0) if vals else 0.0
        ax3.set_ylim(lo, 1.03)
    else:
        ax3.text(0.5, 0.5, "No ref scored", transform=ax3.transAxes, ha="center", va="center", color=fs.MUTED)
    fs.light_grid(ax3, "y")
    ax3.set_xlabel("Sequence length (k tokens)")
    ax3.set_ylabel("Top-ranked TM-score")
    ax3.set_title("Structure accuracy", pad=8)
    _set_token_xticks(ax3, rows)

    if has_comm:
        ax4 = axes_ov[3]
        _plot_line_series(ax4, rows, comm_series, "comm_wait_pct")
        fs.light_grid(ax4, "y")
        ax4.set_ylim(bottom=0.0)
        ax4.set_xlabel("Sequence length (k tokens)")
        ax4.set_ylabel("Exposed wait (% of wall)")
        ax4.set_title("Wait-for-data", pad=8)
        _set_token_xticks(ax4, rows)

    fs.header(fig, f"ResFold E2E benchmark overview ({MODEL_LABELS.get(model_name, model_name)})", subtitle, top_inches=0.18)
    _place_top_legend(fig, legend_handles, ncol=n_leg3_cols, y_anchor=0.872)
    ov_foot = (
        "Memory (max_memory_allocated), compute time, E2E accuracy, and exposed host-GPU wait across fitted lengths."
        if has_comm
        else "Memory (max_memory_allocated), compute time, and E2E accuracy across fitted lengths."
    )
    fs.footnote(fig, ov_foot, *common_foot, bottom_inches=0.08)
    if has_comm:
        fig.subplots_adjust(left=0.048, right=0.988, top=top_3p, bottom=bottom_2p, wspace=0.28)
    else:
        fig.subplots_adjust(left=0.06, right=0.985, top=top_3p, bottom=bottom_2p, wspace=0.28)
    written.extend(fs.save(fig, out_dir, f"fig-benchmark-overview{suffix}"))

    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--summary", type=Path, required=True, help="Path to benchmark_summary.json")
    p.add_argument("--official-summary", type=Path, default=None, help="Optional baseline_summary.json to overlay")
    p.add_argument("--model", choices=sorted(MODEL_LABELS), default=None, help="Filter to a single model")
    p.add_argument("--vram-gib", type=float, default=None, help="GPU VRAM ceiling line (auto-detected if omitted)")
    p.add_argument("--out-dir", type=Path, required=True, help="Destination folder for PNG + PDF outputs")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.summary.is_file():
        print(f"ERROR: summary file not found: {args.summary}", file=sys.stderr)
        return 2
    bench_doc = json.loads(args.summary.read_text(encoding="utf-8"))
    rows = bench_doc.get("rows") or []
    if not rows:
        print(f"ERROR: summary contains zero rows: {args.summary}", file=sys.stderr)
        return 2

    official_doc = None
    if args.official_summary is not None:
        if not args.official_summary.is_file():
            print(f"ERROR: official summary file not found: {args.official_summary}", file=sys.stderr)
            return 2
        official_doc = json.loads(args.official_summary.read_text(encoding="utf-8"))

    models_in_doc = list(dict.fromkeys(str(r.get("model")) for r in rows if r.get("model")))
    if args.model is not None:
        if args.model not in models_in_doc:
            print(f"ERROR: model {args.model!r} missing from {args.summary} (found: {models_in_doc})", file=sys.stderr)
            return 2
        target_models = [args.model]
    else:
        target_models = models_in_doc

    fs.apply()
    all_written: list[Path] = []
    for m in target_models:
        suffix = "" if len(target_models) == 1 else f"-{m}"
        all_written.extend(
            plot_model_suite(
                bench_doc=bench_doc,
                official_doc=official_doc,
                model_name=m,
                vram_gib=args.vram_gib,
                out_dir=args.out_dir,
                suffix=suffix,
            )
        )
    if not all_written:
        print("ERROR: no figures written", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
