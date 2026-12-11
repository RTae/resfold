"""Plot unified ResFold RTX PRO 6000 results by metric, phase, and benchmark split.

Reads committed ``benchmarks/result-data/resfold_pro6000.json`` (325 rows),
``benchmarks/result-data/official_baselines_pro6000.json`` (95 rows), and
``benchmarks/result-data/external_references_batcha.json`` (published FoldBench
and CASP external reference scores) and writes 11 standalone ``figures4papers``
PNG (300 dpi with header and footnotes) and header-free PDF pairs using
``figstyle.py``:

4.1 Memory (Trunk vs. Diffusion, 2k, 4k, & 8k):
  1. ``fig-resfold-pro6000-memory-trunk``
  2. ``fig-resfold-pro6000-memory-diffusion``
4.2 Compute runtime (Trunk vs. Diffusion, 2k, 4k, & 8k):
  3. ``fig-resfold-pro6000-time-trunk``
  4. ``fig-resfold-pro6000-time-diffusion``
4.3 End-to-end comparison vs. official baselines (2k, 4k, & 8k):
  5. ``fig-resfold-pro6000-e2e-memory``
  6. ``fig-resfold-pro6000-e2e-time``
4.4 Host-GPU PCIe communication (Trunk vs. Diffusion, 2k, 4k, & 8k):
  7. ``fig-resfold-pro6000-pcie-trunk``
  8. ``fig-resfold-pro6000-pcie-diffusion``
4.5 Accuracy and covalent geometry (horizontal forest plots, 5 seeds):
  9. ``fig-resfold-pro6000-accuracy-internal-af3``
 10. ``fig-resfold-pro6000-accuracy-internal-boltz2``
 11. ``fig-resfold-pro6000-accuracy-external``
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
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "resfold_pro6000.json"
DEFAULT_OFFICIAL = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000.json"
DEFAULT_EXT_REFS = REPO / "benchmarks" / "result-data" / "external_references_batcha.json"

STEMS: tuple[str, ...] = (
    "fig-resfold-pro6000-memory-trunk",
    "fig-resfold-pro6000-memory-diffusion",
    "fig-resfold-pro6000-time-trunk",
    "fig-resfold-pro6000-time-diffusion",
    "fig-resfold-pro6000-e2e-memory",
    "fig-resfold-pro6000-e2e-time",
    "fig-resfold-pro6000-pcie-trunk",
    "fig-resfold-pro6000-pcie-diffusion",
    "fig-resfold-pro6000-accuracy-internal-af3",
    "fig-resfold-pro6000-accuracy-internal-boltz2",
    "fig-resfold-pro6000-accuracy-external",
)

TITLES: dict[str, str] = {
    "fig-resfold-pro6000-memory-trunk": "Trunk Peak GPU Memory",
    "fig-resfold-pro6000-memory-diffusion": "Diffusion Peak GPU Memory",
    "fig-resfold-pro6000-time-trunk": "Trunk Compute Runtime",
    "fig-resfold-pro6000-time-diffusion": "Diffusion Compute Runtime",
    "fig-resfold-pro6000-e2e-memory": "End-to-End Peak Memory between Official Baselines and Our Work",
    "fig-resfold-pro6000-e2e-time": "End-to-End Runtime between Official Baselines and Our Work",
    "fig-resfold-pro6000-pcie-trunk": "Trunk Host-GPU PCIe Traffic and Wait",
    "fig-resfold-pro6000-pcie-diffusion": "Diffusion Host-GPU PCIe Traffic and Wait",
    "fig-resfold-pro6000-accuracy-internal-af3": "AlphaFold 3 Accuracy between Official AF3 and Our Work",
    "fig-resfold-pro6000-accuracy-internal-boltz2": "Boltz-2 Accuracy between Official Baselines and Our Work",
    "fig-resfold-pro6000-accuracy-external": "External Benchmark Accuracy between Published References and Our Work",
}

# Fixed ResFold palette from figstyle.PALETTE (blues/teal/greens for ResFold, gray for BF16 offload control).
SIX_ARMS: tuple[str, ...] = (
    "control_bf16",
    "resfold_mxfp8_int4",
    "resfold_mxfp8_head_mixed",
    "resfold_int4_int4",
    "resfold_int4_head_mixed",
    "resfold_int4_u2_only",
)

S5_ARMS: tuple[str, ...] = (
    "control_bf16",
    "resfold_mxfp8_int4",
    "resfold_int4_int4",
    "resfold_int4_u2_only",
)

EXT_ARMS: tuple[str, ...] = (
    "control_bf16",
    "resfold_mxfp8_int4",
    "resfold_int4_int4",
)

ARM_STYLE: dict[str, dict[str, Any]] = {
    "control_bf16": {"label": "BF16 offload", "color": fs.PALETTE["gray"], "marker": "D", "hollow": True},
    "resfold_mxfp8_int4": {"label": "MXFP8 + INT4", "color": fs.PALETTE["blue_secondary"], "marker": "s", "hollow": False},
    "resfold_mxfp8_head_mixed": {"label": "MXFP8 + head-mixed", "color": fs.PALETTE["teal"], "marker": "s", "hollow": False},
    "resfold_int4_int4": {"label": "INT4 + INT4", "color": fs.PALETTE["blue_main"], "marker": "s", "hollow": False},
    "resfold_int4_head_mixed": {"label": "INT4 + head-mixed", "color": fs.PALETTE["green_4"], "marker": "s", "hollow": False},
    "resfold_int4_u2_only": {"label": "INT4 + UINT2", "color": fs.PALETTE["green_2"], "marker": "s", "hollow": False},
}

BASELINE_STYLE: dict[str, dict[str, Any]] = {
    "af3": {
        "precision": "official",
        "label": "Official AF3 (XLA*)",
        "plain_label": "Official AF3",
        "color": fs.PROGRAM["official AF3"],
        "marker": "D",
        "hollow": True,
        "is_xla": True,
    },
    "boltz2": {
        "precision": "bf16-mixed",
        "label": "Native Boltz-2",
        "plain_label": "Native Boltz-2",
        "color": fs.PROGRAM["native Boltz-2"],
        "marker": "o",
        "hollow": False,
        "is_xla": False,
    },
    "bioir_boltz2": {
        "precision": "bf16-mixed",
        "label": "NVIDIA BioNeMo Boltz-2",
        "plain_label": "NVIDIA BioNeMo Boltz-2",
        "color": fs.PROGRAM["BioIR Boltz-2"],
        "marker": "o",
        "hollow": False,
        "is_xla": False,
    },
}

TARGETS_INTERNAL: tuple[tuple[str, str], ...] = (
    ("2k_30gd", "30GD\n(N=2,248)"),
    ("4k_10fd", "10FD\n(N=3,802)"),
    ("8k_8vb4", "8VB4\n(N=8,256)"),
)

EXTERNAL_TARGETS: tuple[tuple[str, str], ...] = (
    ("n495_8qk8", "8QK8 (N=495)"),
    ("n944_8qvc", "8QVC (N=944)"),
    ("n1464_8h6q", "8H6Q (N=1,464)"),
    ("n1596_8uxt", "8UXT (N=1,596)"),
    ("n2624_9h1g", "9H1G (N=2,624)"),
    ("n4592_8fef", "8FEF (N=4,592)"),
)

ACC_METRICS: tuple[tuple[str, str, bool, str], ...] = (
    ("tm_score", "TM-score ↑", True, "{:.3f}"),
    ("lddt", "CA lDDT ↑", True, "{:.3f}"),
    ("rmsd", "RMSD (Å) ↓", False, "{:.2f}"),
    ("clashes_top", "Clashes ↓", False, "{:.0f}"),
    ("bond_outliers_top", "Bond outliers ↓", False, "{:.0f}"),
    ("angle_outliers_top", "Angle outliers ↓", False, "{:.0f}"),
)


def load_json(path: Path) -> dict[str, Any]:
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


def _err(stat: dict[str, float]) -> tuple[float, float]:
    m = stat["median"]
    return max(0.0, m - stat["min"]), max(0.0, stat["max"] - m)


def _index_resfold(doc: dict[str, Any]) -> dict[tuple[str, str, str, str], list[dict[str, Any]]]:
    """Group ResFold rows by ``(suite, model, target, arm)`` sorted by seed."""
    out: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in doc["rows"]:
        key = (str(row["suite"]), str(row["model"]), str(row["target"]), str(row["arm"]))
        out.setdefault(key, []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: int(r.get("seed", 1)))
    return out


def _index_official(doc: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate official baseline rows per ``(target, model)`` for AF3 and Boltz-2 comparators."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in doc["rows"]:
        m_key = str(row["model"])
        spec = BASELINE_STYLE.get(m_key)
        if spec is None or str(row.get("precision")) != spec["precision"]:
            continue
        grouped.setdefault((str(row["target"]), m_key), []).append(row)

    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for key, rows in grouped.items():
        fit = [r for r in rows if r.get("status") == "fit"]
        oom = [r for r in rows if r.get("status") == "oom"]
        if fit:
            status = "fit"
            mem_rows = fit
        elif oom:
            status = "oom"
            mem_rows = oom
        else:
            status = str(rows[0].get("status", "skipped"))
            mem_rows = []
        agg[key] = {
            "status": status,
            "n_fit": len(fit),
            "n_total": len(rows),
            "cold_s": _stats([float(r["cold_s"]) for r in fit if r.get("cold_s") is not None]),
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
        for m_field, _, _, _ in ACC_METRICS:
            agg[key][m_field] = _stats([float(r[m_field]) for r in fit if r.get(m_field) is not None])
    return agg


def _rows_stat(rows: list[dict[str, Any]], field: str) -> dict[str, float] | None:
    return _stats([float(r[field]) for r in rows if r.get("status") == "fit" and r.get(field) is not None])


def _trunk_pcie_tib(row: dict[str, Any]) -> float:
    return (float(row["trunk_comm_h2d_gib"]) + float(row["comm_d2h_gib"])) / 1024.0


def _s1_row(
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    model: str,
    target: str,
    arm: str,
    *,
    allow_vram_waiver: bool = False,
) -> dict[str, Any] | None:
    """Return isolated seed=1 row (or dual-GPU VRAM row at 8k only when explicitly allowed)."""
    if target == "8k_8vb4":
        rows = rf.get(("stagea2_8k", model, target, arm))
        if rows:
            return rows[0]
        if allow_vram_waiver:
            rows = rf.get(("stagea2_s5", model, target, arm))
            if rows:
                return rows[0]
        return None
    rows = rf.get(("stagea1_s1", model, target, arm))
    return rows[0] if rows else None


def _s5_rows(
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    model: str,
    target: str,
    arm: str,
) -> list[dict[str, Any]]:
    """Return deduplicated 5-seed rows for internal accuracy/VRAM panels across 2k, 4k, and 8k."""
    if target != "8k_8vb4":
        return rf.get(("stagea1_s5", model, target, arm), [])
    by_seed: dict[int, dict[str, Any]] = {}
    for suite in ("stagea2_8k", "stagea2_s5"):
        for r in rf.get((suite, model, target, arm), ()):
            seed = int(r.get("seed", 1))
            if seed not in by_seed:
                by_seed[seed] = r
    return [by_seed[s] for s in sorted(by_seed)]


def _oom_badge_label(off_entry: dict[str, Any]) -> str:
    if off_entry["status"] == "oom" and int(off_entry["n_total"]) >= 5:
        return f"OOM ({off_entry['n_total']}/{off_entry['n_total']})"
    return "OOM"


def _print_audited_summary(
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
    ext_refs: dict[str, Any],
) -> None:
    print("=== ResFold RTX PRO 6000 Phase, E2E, and Forest Accuracy Summary (2k, 4k, 8k + External) ===")
    for model in ("af3", "boltz2"):
        for target, _ in TARGETS_INTERNAL:
            ctrl = _s1_row(rf, model, target, "control_bf16")
            for arm in SIX_ARMS:
                row = _s1_row(rf, model, target, arm, allow_vram_waiver=False)
                if row is None:
                    vrow = _s1_row(rf, model, target, arm, allow_vram_waiver=True)
                    if vrow is not None:
                        print(
                            f"  S1 {model:6s} {target:7s} {arm:24s} "
                            f"mem(T/D/E)={float(vrow['trunk_peak_allocated_gib']):5.2f}/"
                            f"{float(vrow['diffusion_peak_allocated_gib']):5.2f}/"
                            f"{float(vrow['peak_allocated_gib']):5.2f}GiB (dual-GPU VRAM only)"
                        )
                    continue
                t_mem = float(row["trunk_peak_allocated_gib"])
                d_mem = float(row["diffusion_peak_allocated_gib"])
                e_mem = float(row["peak_allocated_gib"])
                t_s = float(row["trunk_s"])
                d_s = float(row["diffusion_s"])
                e_s = float(row["cold_s"])
                sp = float(ctrl["cold_s"]) / e_s if ctrl is not None else 1.0
                t_tib = _trunk_pcie_tib(row)
                t_w = float(row["trunk_comm_wait_s"])
                d_gib = float(row["diffusion_comm_h2d_gib"])
                d_w = float(row["diffusion_comm_wait_s"])
                print(
                    f"  S1 {model:6s} {target:7s} {arm:24s} "
                    f"mem(T/D/E)={t_mem:5.2f}/{d_mem:5.2f}/{e_mem:5.2f}GiB "
                    f"s(T/D/E)={t_s:6.1f}/{d_s:6.1f}/{e_s:6.1f}s ({sp:.2f}x) "
                    f"pcieT={t_tib:5.2f}TiB({t_w:5.1f}s) pcieD={d_gib:4.1f}GiB({d_w:5.1f}s)"
                )
    print("  -- Official baselines (2k, 4k, & 8k) --")
    for target, _ in TARGETS_INTERNAL:
        for bk in ("af3", "boltz2", "bioir_boltz2"):
            o = off[(target, bk)]
            if o["status"] == "fit":
                mem = o["xla_peak_in_use_gib"]["median"] if bk == "af3" else o["peak_allocated_gib"]["median"]
                print(
                    f"  OFF {bk:12s} {target:7s} mem={mem:5.2f}GiB cold={o['cold_s']['median']:5.1f}s "
                    f"tm={o['tm_score']['median']:.4f} lddt={o['lddt']['median']:.4f} "
                    f"rmsd={o['rmsd']['median']:.2f} bond={o['bond_outliers_top']['median']:.0f}"
                )
            else:
                print(f"  OFF {bk:12s} {target:7s} status={o['status']} ({o['n_fit']}/{o['n_total']})")
    print("  -- Internal 5-seed accuracy (2k, 4k, & 8k) --")
    for model in ("af3", "boltz2"):
        for target, _ in TARGETS_INTERNAL:
            for arm in S5_ARMS:
                rows = _s5_rows(rf, model, target, arm)
                print(
                    f"  S5 {model:6s} {target:7s} {arm:21s} "
                    f"tm={_rows_stat(rows, 'tm_score')['median']:.4f} "
                    f"lddt={_rows_stat(rows, 'lddt')['median']:.4f} "
                    f"rmsd={_rows_stat(rows, 'rmsd')['median']:.2f} "
                    f"clash={_rows_stat(rows, 'clashes_top')['median']:.0f} "
                    f"bond={_rows_stat(rows, 'bond_outliers_top')['median']:.0f} "
                    f"ang={_rows_stat(rows, 'angle_outliers_top')['median']:.0f}"
                )
    print("  -- Published external references (separate OpenStructure/CASP scorers) --")
    ext_targets = ext_refs.get("targets", {})
    for target, _ in EXTERNAL_TARGETS:
        ref = ext_targets.get(target, {})
        parts: list[str] = []
        fb = ref.get("foldbench_paper", {})
        if "af3" in fb:
            a = fb["af3"]
            parts.append(
                "FB_AF3("
                + ", ".join(f"{k}={a[k]:.4f}" for k in ("ost_tm", "ost_lddt") if k in a)
                + ")"
            )
        if "boltz1" in fb:
            b = fb["boltz1"]
            parts.append(
                "FB_Boltz1("
                + ", ".join(f"{k}={b[k]:.4f}" for k in ("ost_tm", "ost_lddt") if k in b)
                + ")"
            )
        of3 = ref.get("of3_v20")
        if of3:
            parts.append(
                f"OF3v20(ost_tm={of3['ost_tm']['median']:.4f}, ost_lddt={of3['ost_lddt']['median']:.4f})"
            )
        c16 = ref.get("casp16_multimers")
        if c16:
            parts.append(
                f"CASP16(af3_dockq={c16['alphafold3']['dockq_ave']['median']:.3f}, "
                f"af3_ilddt={c16['alphafold3']['ilddt']['median']:.3f}, "
                f"protenix_dockq={c16['protenix']['dockq_ave']['median']:.3f})"
            )
        c15 = ref.get("casp15_top")
        if c15:
            parts.append(
                f"CASP15_top(tm~{c15['complex_tm_approx']:.2f}, qs={c15['qs_score_min']:.2f}-{c15['qs_score_max']:.2f})"
            )
        print(f"  EXTREF {target:10s} {' | '.join(parts)}")
    print("  -- External Batch A (5 seeds, 6 targets) --")
    for model in ("af3", "boltz2"):
        for target, _ in EXTERNAL_TARGETS:
            for arm in EXT_ARMS:
                rows = rf[("ext_batcha", model, target, arm)]
                print(
                    f"  EXT {model:6s} {target:10s} {arm:18s} "
                    f"tm={_rows_stat(rows, 'tm_score')['median']:.4f} "
                    f"lddt={_rows_stat(rows, 'lddt')['median']:.4f} "
                    f"rmsd={_rows_stat(rows, 'rmsd')['median']:.2f} "
                    f"clash={_rows_stat(rows, 'clashes_top')['median']:.0f} "
                    f"bond={_rows_stat(rows, 'bond_outliers_top')['median']:.0f} "
                    f"ang={_rows_stat(rows, 'angle_outliers_top')['median']:.0f}"
                )


def _draw_grouped_bars_panel(
    ax: plt.Axes,
    groups: list[str],
    series_vals: list[tuple[str, str, list[float | None], dict[str, Any]]],
    *,
    fmt: str,
    ylabel: str,
    title: str,
    lower_is_better: bool = True,
    y_max: float | None = None,
    y_min: float = 0.0,
    log_y: bool = False,
    log_ticks: list[float] | None = None,
    limit_line: tuple[float, str] | None = None,
    highlight_winner: bool = True,
    oom_slots: dict[tuple[int, int], str] | None = None,
    group_divider_after: int | None = None,
) -> None:
    """Layout A (grouped vertical bars with rotated numeric labels and bold winning value)."""
    n_groups = len(groups)
    n_series = len(series_vals)
    x = np.arange(n_groups, dtype=float)
    total_w = 0.80 if n_series <= 6 else 0.86
    bw = total_w / n_series
    offsets = (np.arange(n_series) - 0.5 * (n_series - 1)) * bw

    finite_vals = [v for _, _, vals, _ in series_vals for v in vals if v is not None]
    peak = max(finite_vals) if finite_vals else 1.0
    if log_y:
        ymin = y_min if y_min > 0.0 else max(0.5, min(v for v in finite_vals if v > 0.0) * 0.45)
        ymax = y_max if y_max is not None else peak * 3.0
    else:
        ymin = y_min
        ymax = y_max if y_max is not None else peak * 1.32

    # Find winning (lowest or highest) finite bar per group among non-XLA bars.
    winners: dict[int, float] = {}
    if highlight_winner:
        for g_idx in range(n_groups):
            cand = [
                vals[g_idx]
                for _, _, vals, meta in series_vals
                if vals[g_idx] is not None and not meta.get("exclude_winner", False)
            ]
            if cand:
                winners[g_idx] = min(cand) if lower_is_better else max(cand)

    lbl_fs = 8.4 if n_groups >= 6 else (9.0 if n_series >= 7 else 9.6)

    for s_idx, (_, color, vals, meta) in enumerate(series_vals):
        is_hatch = bool(meta.get("hatch", False))
        suffix = str(meta.get("label_suffix", ""))
        for g_idx, val in enumerate(vals):
            xp = x[g_idx] + offsets[s_idx]
            if val is None:
                if oom_slots and (s_idx, g_idx) in oom_slots:
                    mark_y = ymin * 1.36 if log_y else ymax * 0.038
                    txt_y = ymin * 1.92 if log_y else ymax * 0.082
                    ax.scatter(
                        [xp],
                        [mark_y],
                        marker="X",
                        s=70 if n_series >= 7 else 80,
                        color=fs.PALETTE["red_strong"],
                        edgecolor="black",
                        linewidth=0.8,
                        zorder=5,
                    )
                    ax.text(
                        xp,
                        txt_y,
                        oom_slots[(s_idx, g_idx)],
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=lbl_fs,
                        fontweight="bold",
                        color=fs.PALETTE["red_strong"],
                        zorder=6,
                    )
                continue

            if is_hatch:
                ax.bar(
                    xp,
                    val,
                    width=bw * 0.90,
                    facecolor="white",
                    edgecolor=color,
                    hatch="///",
                    linewidth=1.6,
                    zorder=3,
                )
            else:
                ax.bar(
                    xp,
                    val,
                    width=bw * 0.90,
                    facecolor=color,
                    edgecolor="black",
                    linewidth=1.1,
                    zorder=3,
                )

            is_win = (
                highlight_winner
                and not meta.get("exclude_winner", False)
                and g_idx in winners
                and fmt.format(val) == fmt.format(winners[g_idx])
            )
            lbl_color = color if (is_win or is_hatch) else fs.INK
            if is_win and color == fs.PALETTE["green_2"]:
                lbl_color = fs.PALETTE["green_4"]
            txt_y = val * 1.14 if log_y else val + ymax * 0.016
            ax.text(
                xp,
                txt_y,
                f"{fmt.format(val)}{suffix}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=lbl_fs,
                fontweight="bold" if (is_win or is_hatch) else "normal",
                color=lbl_color,
                zorder=6,
            )

    if limit_line is not None:
        lim_y, lim_lbl = limit_line
        ax.axhline(lim_y, color=fs.PALETTE["red_strong"], ls="--", lw=1.4, zorder=2)
        ax.text(
            n_groups - 0.50,
            lim_y + ymax * 0.014,
            lim_lbl,
            ha="right",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=fs.PALETTE["red_strong"],
            zorder=5,
        )

    if group_divider_after is not None:
        mid = 0.5 * (x[group_divider_after] + x[group_divider_after + 1])
        ax.axvline(mid, color=fs.PALETTE["neutral"], ls="--", lw=1.4, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.8 if n_groups >= 6 else 11.4)
    ax.set_xlim(-0.52, n_groups - 0.48)
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        if log_ticks:
            ax.yaxis.set_major_locator(FixedLocator(log_ticks))
            ax.yaxis.set_major_formatter(FixedFormatter([f"{int(t):,}" if t >= 1 else f"{t:g}" for t in log_ticks]))
            ax.yaxis.set_minor_locator(FixedLocator([]))
    else:
        ax.set_ylim(ymin, ymax)
    ax.set_ylabel(ylabel, fontsize=13.2)
    ax.set_title(title, pad=10, fontsize=13.6, fontweight="bold")
    fs.light_grid(ax, "y")


def _core_arm_handles(*, prefix: str = "") -> list[Patch]:
    def _lbl(name: str) -> str:
        return f"{prefix} ({name})" if prefix else name

    return [
        Patch(facecolor=ARM_STYLE[a]["color"], edgecolor="black", linewidth=1.3, label=_lbl(ARM_STYLE[a]["label"]))
        for a in S5_ARMS
    ]


def _draw_phase_metric(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
    *,
    stem: str,
    field: str,
    ylabel: str,
    fmt: str,
    phase_label: str,
    subtitle: str,
    share_y: bool = True,
    allow_vram_waiver: bool = False,
    log_y: bool = False,
    y_min: float = 0.0,
    y_max: float | None = None,
    log_ticks: list[float] | None = None,
    limit_line: tuple[float, str] | None = None,
) -> list[Path]:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16.6, 6.4), sharey=share_y)
    fs.header(fig, TITLES[stem], subtitle)
    fig.legend(
        handles=_core_arm_handles(),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.870),
        ncol=4,
        frameon=False,
        fontsize=11.6,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.072, right=0.985, top=0.742, bottom=0.115, wspace=0.14 if share_y else 0.18)

    groups = [lbl for _, lbl in TARGETS_INTERNAL]
    all_vals = [
        float(row[field])
        for m in ("af3", "boltz2")
        for t, _ in TARGETS_INTERNAL
        for a in S5_ARMS
        if (row := _s1_row(rf, m, t, a, allow_vram_waiver=allow_vram_waiver)) is not None
    ]
    shared_ymax = y_max if y_max is not None else (max(all_vals) * (2.9 if log_y else 1.32) if share_y else None)

    for ax, model, panel_title in (
        (ax_a, "af3", f"(a) AlphaFold 3 — {phase_label}"),
        (ax_b, "boltz2", f"(b) Boltz-2 — {phase_label}"),
    ):
        series = [
            (
                ARM_STYLE[a]["label"],
                ARM_STYLE[a]["color"],
                [
                    float(row[field])
                    if (row := _s1_row(rf, model, t, a, allow_vram_waiver=allow_vram_waiver)) is not None
                    else None
                    for t, _ in TARGETS_INTERNAL
                ],
                {},
            )
            for a in S5_ARMS
        ]
        _draw_grouped_bars_panel(
            ax,
            groups,
            series,
            fmt=fmt,
            ylabel=ylabel if (ax is ax_a or not share_y) else "",
            title=panel_title,
            lower_is_better=True,
            y_min=y_min,
            y_max=shared_ymax,
            log_y=log_y,
            log_ticks=log_ticks,
            limit_line=limit_line,
        )

    return fs.save(fig, out_dir, stem)


def _draw_memory_trunk(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    usable = float(rf_doc["provenance"]["hardware"]["usable_vram_gib"])
    return _draw_phase_metric(
        rf_doc,
        rf,
        out_dir,
        stem="fig-resfold-pro6000-memory-trunk",
        field="trunk_peak_allocated_gib",
        ylabel="Trunk peak allocated VRAM (GiB)",
        fmt="{:.2f}",
        phase_label="Trunk phase",
        subtitle=f"RTX PRO 6000 ({usable:.1f} GiB) · 1 GPU, seed=1, 5x200 steps, CuTe · peak allocated VRAM",
        share_y=True,
        allow_vram_waiver=True,
    )


def _draw_memory_diffusion(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    usable = float(rf_doc["provenance"]["hardware"]["usable_vram_gib"])
    return _draw_phase_metric(
        rf_doc,
        rf,
        out_dir,
        stem="fig-resfold-pro6000-memory-diffusion",
        field="diffusion_peak_allocated_gib",
        ylabel="Diffusion peak allocated VRAM (GiB)",
        fmt="{:.2f}",
        phase_label="Diffusion phase",
        subtitle=f"RTX PRO 6000 ({usable:.1f} GiB) · 1 GPU, seed=1, 5x200 steps, CuTe · peak allocated VRAM",
        share_y=True,
        allow_vram_waiver=True,
        y_max=108.0,
        limit_line=(usable, f"{usable:.1f} GiB GPU limit"),
    )


def _draw_time_trunk(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    return _draw_phase_metric(
        rf_doc,
        rf,
        out_dir,
        stem="fig-resfold-pro6000-time-trunk",
        field="trunk_s",
        ylabel="Trunk compute time (s, log scale)",
        fmt="{:.1f}",
        phase_label="Trunk phase",
        subtitle="RTX PRO 6000 · 1 GPU, seed=1, 5x200 steps, CuTe · isolated cold wall time",
        share_y=True,
        allow_vram_waiver=False,
        log_y=True,
        y_min=45.0,
        y_max=12000.0,
        log_ticks=[50, 100, 300, 1000, 3000, 10000],
    )


def _draw_time_diffusion(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    return _draw_phase_metric(
        rf_doc,
        rf,
        out_dir,
        stem="fig-resfold-pro6000-time-diffusion",
        field="diffusion_s",
        ylabel="Diffusion compute time (s, log scale)",
        fmt="{:.1f}",
        phase_label="Diffusion phase",
        subtitle="RTX PRO 6000 · 1 GPU, seed=1, 5x200 steps, CuTe · isolated cold wall time",
        share_y=True,
        allow_vram_waiver=False,
        log_y=True,
        y_min=35.0,
        y_max=5500.0,
        log_ticks=[50, 100, 300, 1000, 3000],
    )


def _draw_e2e_memory(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-e2e-memory"
    usable = float(rf_doc["provenance"]["hardware"]["usable_vram_gib"])
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(17.6, 6.7))
    fs.header(
        fig,
        TITLES[stem],
        f"RTX PRO 6000 ({usable:.1f} GiB) · 1 GPU, 5x200 steps · PyTorch allocated (*AF3: XLA in-use)",
    )

    handles = [
        Patch(facecolor="white", edgecolor=BASELINE_STYLE["af3"]["color"], hatch="///", linewidth=1.7, label="Official AF3 (XLA in-use*)"),
        Patch(facecolor=BASELINE_STYLE["boltz2"]["color"], edgecolor="black", linewidth=1.3, label="Native Boltz-2"),
        Patch(facecolor=BASELINE_STYLE["bioir_boltz2"]["color"], edgecolor="black", linewidth=1.3, label="NVIDIA BioNeMo Boltz-2"),
        *_core_arm_handles(prefix="Our"),
        Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=9.5, label="GPU OOM"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.865), ncol=4, frameon=False, fontsize=10.4, columnspacing=1.35)
    fig.subplots_adjust(left=0.060, right=0.988, top=0.715, bottom=0.115, wspace=0.15)

    groups = [lbl for _, lbl in TARGETS_INTERNAL]

    # Panel (a): AF3 (Official AF3 XLA hatched + 4 core ResFold arms)
    af3_oom: dict[tuple[int, int], str] = {}
    af3_off_vals: list[float | None] = []
    for g_idx, (t, _) in enumerate(TARGETS_INTERNAL):
        o = off[(t, "af3")]
        if o["status"] == "fit":
            af3_off_vals.append(o["xla_peak_in_use_gib"]["median"])
        else:
            af3_off_vals.append(None)
            af3_oom[(0, g_idx)] = _oom_badge_label(o)
    af3_series: list[tuple[str, str, list[float | None], dict[str, Any]]] = [
        (
            BASELINE_STYLE["af3"]["label"],
            BASELINE_STYLE["af3"]["color"],
            af3_off_vals,
            {"hatch": True, "label_suffix": "*", "exclude_winner": True},
        )
    ]
    for arm in S5_ARMS:
        af3_series.append(
            (
                ARM_STYLE[arm]["label"],
                ARM_STYLE[arm]["color"],
                [
                    float(row["peak_allocated_gib"])
                    if (row := _s1_row(rf, "af3", t, arm, allow_vram_waiver=True)) is not None
                    else None
                    for t, _ in TARGETS_INTERNAL
                ],
                {},
            )
        )
    _draw_grouped_bars_panel(
        ax_a,
        groups,
        af3_series,
        fmt="{:.1f}",
        ylabel="Peak GPU memory (GiB)",
        title="(a) AlphaFold 3 — E2E peak memory",
        lower_is_better=True,
        y_max=108.0,
        limit_line=(usable, f"{usable:.1f} GiB GPU limit"),
        oom_slots=af3_oom,
    )

    # Panel (b): Boltz-2 (Native Boltz-2, BioIR Boltz-2 + 4 core ResFold arms)
    b2_oom: dict[tuple[int, int], str] = {}
    b2_series: list[tuple[str, str, list[float | None], dict[str, Any]]] = []
    for b_idx, bk in enumerate(("boltz2", "bioir_boltz2")):
        vals: list[float | None] = []
        for g_idx, (t, _) in enumerate(TARGETS_INTERNAL):
            o = off[(t, bk)]
            if o["status"] == "fit":
                vals.append(o["peak_allocated_gib"]["median"])
            else:
                vals.append(None)
                b2_oom[(b_idx, g_idx)] = _oom_badge_label(o)
        b2_series.append((BASELINE_STYLE[bk]["label"], BASELINE_STYLE[bk]["color"], vals, {}))
    for arm in S5_ARMS:
        b2_series.append(
            (
                ARM_STYLE[arm]["label"],
                ARM_STYLE[arm]["color"],
                [
                    float(row["peak_allocated_gib"])
                    if (row := _s1_row(rf, "boltz2", t, arm, allow_vram_waiver=True)) is not None
                    else None
                    for t, _ in TARGETS_INTERNAL
                ],
                {},
            )
        )
    _draw_grouped_bars_panel(
        ax_b,
        groups,
        b2_series,
        fmt="{:.1f}",
        ylabel="Peak allocated VRAM (GiB)",
        title="(b) Boltz-2 — E2E peak memory",
        lower_is_better=True,
        y_max=108.0,
        limit_line=(usable, f"{usable:.1f} GiB GPU limit"),
        oom_slots=b2_oom,
    )

    return fs.save(fig, out_dir, stem)


def _draw_e2e_time(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-e2e-time"
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(17.6, 6.7))
    fs.header(
        fig,
        TITLES[stem],
        "RTX PRO 6000 · 1 GPU, 5x200 steps · isolated cold wall time",
    )

    handles = [
        Patch(facecolor=BASELINE_STYLE["af3"]["color"], edgecolor="black", linewidth=1.3, label="Official AF3"),
        Patch(facecolor=BASELINE_STYLE["boltz2"]["color"], edgecolor="black", linewidth=1.3, label="Native Boltz-2"),
        Patch(facecolor=BASELINE_STYLE["bioir_boltz2"]["color"], edgecolor="black", linewidth=1.3, label="NVIDIA BioNeMo Boltz-2"),
        *_core_arm_handles(prefix="Our"),
        Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=9.5, label="GPU OOM"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.865), ncol=4, frameon=False, fontsize=10.4, columnspacing=1.35)
    fig.subplots_adjust(left=0.064, right=0.988, top=0.715, bottom=0.115, wspace=0.17)

    groups = [lbl for _, lbl in TARGETS_INTERNAL]

    af3_oom: dict[tuple[int, int], str] = {}
    af3_off_vals: list[float | None] = []
    for g_idx, (t, _) in enumerate(TARGETS_INTERNAL):
        o = off[(t, "af3")]
        if o["status"] == "fit":
            af3_off_vals.append(o["cold_s"]["median"])
        else:
            af3_off_vals.append(None)
            af3_oom[(0, g_idx)] = _oom_badge_label(o)
    af3_series: list[tuple[str, str, list[float | None], dict[str, Any]]] = [
        (
            BASELINE_STYLE["af3"]["plain_label"],
            BASELINE_STYLE["af3"]["color"],
            af3_off_vals,
            {},
        )
    ]
    for arm in S5_ARMS:
        af3_series.append(
            (
                ARM_STYLE[arm]["label"],
                ARM_STYLE[arm]["color"],
                [
                    float(row["cold_s"])
                    if (row := _s1_row(rf, "af3", t, arm, allow_vram_waiver=False)) is not None
                    else None
                    for t, _ in TARGETS_INTERNAL
                ],
                {},
            )
        )
    _draw_grouped_bars_panel(
        ax_a,
        groups,
        af3_series,
        fmt="{:.0f}",
        ylabel="End-to-end cold runtime (s, log scale)",
        title="(a) AlphaFold 3 — E2E cold runtime",
        lower_is_better=True,
        y_min=45.0,
        y_max=15000.0,
        log_y=True,
        log_ticks=[50, 100, 300, 1000, 3000, 10000],
        oom_slots=af3_oom,
    )

    b2_oom: dict[tuple[int, int], str] = {}
    b2_series: list[tuple[str, str, list[float | None], dict[str, Any]]] = []
    for b_idx, bk in enumerate(("boltz2", "bioir_boltz2")):
        vals: list[float | None] = []
        for g_idx, (t, _) in enumerate(TARGETS_INTERNAL):
            o = off[(t, bk)]
            if o["status"] == "fit":
                vals.append(o["cold_s"]["median"])
            else:
                vals.append(None)
                b2_oom[(b_idx, g_idx)] = _oom_badge_label(o)
        b2_series.append((BASELINE_STYLE[bk]["plain_label"], BASELINE_STYLE[bk]["color"], vals, {}))
    for arm in S5_ARMS:
        b2_series.append(
            (
                ARM_STYLE[arm]["label"],
                ARM_STYLE[arm]["color"],
                [
                    float(row["cold_s"])
                    if (row := _s1_row(rf, "boltz2", t, arm, allow_vram_waiver=False)) is not None
                    else None
                    for t, _ in TARGETS_INTERNAL
                ],
                {},
            )
        )
    _draw_grouped_bars_panel(
        ax_b,
        groups,
        b2_series,
        fmt="{:.0f}",
        ylabel="End-to-end cold runtime (s, log scale)",
        title="(b) Boltz-2 — E2E cold runtime",
        lower_is_better=True,
        y_min=45.0,
        y_max=15000.0,
        log_y=True,
        log_ticks=[50, 100, 300, 1000, 3000, 10000],
        oom_slots=b2_oom,
    )

    return fs.save(fig, out_dir, stem)


def _draw_pcie_trunk(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-pcie-trunk"
    fig, (ax_vol, ax_wait) = plt.subplots(1, 2, figsize=(17.8, 6.5))
    fs.header(
        fig,
        TITLES[stem],
        "RTX PRO 6000 (PCIe Gen5) · 1 GPU, seed=1, 5x200 steps, CuTe",
    )

    fig.legend(
        handles=_core_arm_handles(),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.870),
        ncol=4,
        frameon=False,
        fontsize=11.6,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.060, right=0.988, top=0.742, bottom=0.115, wspace=0.16)

    group_specs = (
        ("af3", "2k_30gd", "AF3 · 30GD\n(N=2,248)"),
        ("af3", "4k_10fd", "AF3 · 10FD\n(N=3,802)"),
        ("af3", "8k_8vb4", "AF3 · 8VB4\n(N=8,256)"),
        ("boltz2", "2k_30gd", "Boltz-2 · 30GD\n(N=2,248)"),
        ("boltz2", "4k_10fd", "Boltz-2 · 10FD\n(N=3,802)"),
        ("boltz2", "8k_8vb4", "Boltz-2 · 8VB4\n(N=8,256)"),
    )
    groups = [g[2] for g in group_specs]

    vol_series = [
        (
            ARM_STYLE[a]["label"],
            ARM_STYLE[a]["color"],
            [
                _trunk_pcie_tib(row)
                if (row := _s1_row(rf, m, t, a, allow_vram_waiver=False)) is not None
                else None
                for m, t, _ in group_specs
            ],
            {},
        )
        for a in S5_ARMS
    ]
    wait_series = [
        (
            ARM_STYLE[a]["label"],
            ARM_STYLE[a]["color"],
            [
                float(row["trunk_comm_wait_s"])
                if (row := _s1_row(rf, m, t, a, allow_vram_waiver=False)) is not None
                else None
                for m, t, _ in group_specs
            ],
            {},
        )
        for a in S5_ARMS
    ]

    _draw_grouped_bars_panel(
        ax_vol,
        groups,
        vol_series,
        fmt="{:.1f}",
        ylabel="Trunk PCIe volume (TiB, log scale)",
        title="(a) Trunk H2D + D2H traffic volume",
        lower_is_better=True,
        y_min=0.45,
        y_max=340.0,
        log_y=True,
        log_ticks=[1, 3, 10, 30, 100],
        group_divider_after=2,
    )
    _draw_grouped_bars_panel(
        ax_wait,
        groups,
        wait_series,
        fmt="{:.1f}",
        ylabel="Trunk exposed PCIe wait (s, log scale)",
        title="(b) Trunk exposed PCIe wait",
        lower_is_better=True,
        y_min=1.0,
        y_max=950.0,
        log_y=True,
        log_ticks=[1, 3, 10, 30, 100, 300],
        group_divider_after=2,
    )
    return fs.save(fig, out_dir, stem)


def _draw_pcie_diffusion(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-pcie-diffusion"
    fig, (ax_vol, ax_wait) = plt.subplots(1, 2, figsize=(17.8, 6.5))
    fs.header(
        fig,
        TITLES[stem],
        "RTX PRO 6000 (PCIe Gen5) · 1 GPU, seed=1, 5x200 steps, CuTe",
    )

    fig.legend(
        handles=_core_arm_handles(),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.870),
        ncol=4,
        frameon=False,
        fontsize=11.6,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.060, right=0.988, top=0.742, bottom=0.115, wspace=0.16)

    group_specs = (
        ("af3", "2k_30gd", "AF3 · 30GD\n(N=2,248)"),
        ("af3", "4k_10fd", "AF3 · 10FD\n(N=3,802)"),
        ("af3", "8k_8vb4", "AF3 · 8VB4\n(N=8,256)"),
        ("boltz2", "2k_30gd", "Boltz-2 · 30GD\n(N=2,248)"),
        ("boltz2", "4k_10fd", "Boltz-2 · 10FD\n(N=3,802)"),
        ("boltz2", "8k_8vb4", "Boltz-2 · 8VB4\n(N=8,256)"),
    )
    groups = [g[2] for g in group_specs]

    vol_series = [
        (
            ARM_STYLE[a]["label"],
            ARM_STYLE[a]["color"],
            [
                float(row["diffusion_comm_h2d_gib"])
                if (row := _s1_row(rf, m, t, a, allow_vram_waiver=False)) is not None
                else None
                for m, t, _ in group_specs
            ],
            {},
        )
        for a in S5_ARMS
    ]
    wait_series = [
        (
            ARM_STYLE[a]["label"],
            ARM_STYLE[a]["color"],
            [
                float(row["diffusion_comm_wait_s"])
                if (row := _s1_row(rf, m, t, a, allow_vram_waiver=False)) is not None
                else None
                for m, t, _ in group_specs
            ],
            {},
        )
        for a in S5_ARMS
    ]

    max_vol = max((v for _, _, vs, _ in vol_series for v in vs if v is not None), default=32.5)
    max_wait = max((v for _, _, vs, _ in wait_series for v in vs if v is not None), default=0.0)
    _draw_grouped_bars_panel(
        ax_vol,
        groups,
        vol_series,
        fmt="{:.1f}",
        ylabel="Diffusion H2D volume (GiB)",
        title="(a) Diffusion H2D transfer volume",
        lower_is_better=True,
        y_max=max(42.0, max_vol * 1.32),
        highlight_winner=False,
        group_divider_after=2,
    )
    _draw_grouped_bars_panel(
        ax_wait,
        groups,
        wait_series,
        fmt="{:.1f}",
        ylabel="Diffusion exposed wait (s)",
        title="(b) Diffusion exposed wait",
        lower_is_better=True,
        y_max=max(1.0, max_wait * 1.32),
        highlight_winner=False,
        group_divider_after=2,
    )
    return fs.save(fig, out_dir, stem)


def _apply_forest_xlim(ax: plt.Axes, lows: list[float], highs: list[float], field: str, *, symlog: bool = False) -> None:
    if not lows or not highs:
        return
    lo, hi = min(lows), max(highs)
    if symlog:
        ax.set_xscale("symlog", linthresh=5.0, linscale=0.8)
        top = max(12.0, hi * 1.45)
        ax.set_xlim(-0.8, top)
        if top > 700.0:
            ticks = [0, 2, 10, 50, 250, 1500]
        elif top > 180.0:
            ticks = [0, 2, 10, 50, 250]
        elif top > 60.0:
            ticks = [0, 2, 10, 50, 150]
        else:
            ticks = [0, 2, 5, 20]
        ticks = [t for t in ticks if t <= top * 1.05]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=9.8)
        return

    span = hi - lo
    if field in ("tm_score", "lddt"):
        pad = max(0.008, span * 0.22)
        ax.set_xlim(max(0.0, lo - pad), min(1.015, hi + pad))
    elif field == "rmsd":
        pad = max(0.18, span * 0.22)
        ax.set_xlim(max(0.0, lo - pad), hi + pad)
    else:
        if span <= 1e-9 and hi == 0.0:
            ax.set_xlim(-0.5, 3.5)
            ax.set_xticks([0, 1, 2, 3])
        else:
            pad = max(1.0, span * 0.20)
            ax.set_xlim(max(-0.5, lo - pad * 0.45), hi + pad)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    if field in ("tm_score", "lddt", "rmsd"):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))


def _draw_accuracy_internal_model(
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
    *,
    model: str,
) -> list[Path]:
    stem = f"fig-resfold-pro6000-accuracy-internal-{model}"
    m_title = "AlphaFold 3" if model == "af3" else "Boltz-2"
    base_keys = ("af3",) if model == "af3" else ("boltz2", "bioir_boltz2")

    row_specs: list[tuple[str, str, str, str, bool, bool]] = []
    # (kind, key, display_label, color, is_resfold, is_hollow)
    for bk in base_keys:
        row_specs.append(("off", bk, BASELINE_STYLE[bk]["plain_label"], BASELINE_STYLE[bk]["color"], False, BASELINE_STYLE[bk]["hollow"]))
    row_specs.append(("rf", "control_bf16", "Our (BF16 offload)", ARM_STYLE["control_bf16"]["color"], False, True))
    for arm in ("resfold_mxfp8_int4", "resfold_int4_int4", "resfold_int4_u2_only"):
        row_specs.append(("rf", arm, f"Our ({ARM_STYLE[arm]['label']})", ARM_STYLE[arm]["color"], True, False))

    n_rows = len(row_specs)
    n_base = len(base_keys)  # official/native/bioir baselines above Our rows
    n_tgts = len(TARGETS_INTERNAL)
    fig, axes = plt.subplots(n_tgts, 6, figsize=(18.6, 10.9), sharey=True)
    fs.header(
        fig,
        TITLES[stem],
        f"RTX PRO 6000 · {m_title}, 5 seeds, 5x200 steps · USalign + CCP4",
    )

    if model == "af3":
        legend_handles = [
            Line2D([0], [0], marker="D", color=fs.PALETTE["gray"], markerfacecolor="white", markeredgecolor=fs.PALETTE["gray"], markeredgewidth=1.8, lw=1.8, markersize=8, label="Official AF3 / Our (BF16 offload)"),
            Line2D([0], [0], color="black", lw=1.6, marker="|", markersize=9, label="Whiskers: 5 seeds [min, max]"),
        ]
    else:
        legend_handles = [
            Line2D([0], [0], marker="o", color=BASELINE_STYLE["bioir_boltz2"]["color"], markerfacecolor=BASELINE_STYLE["bioir_boltz2"]["color"], markeredgecolor="black", lw=1.8, markersize=8, label="Native / NVIDIA BioNeMo Boltz-2"),
            Line2D([0], [0], marker="D", color=fs.PALETTE["gray"], markerfacecolor="white", markeredgecolor=fs.PALETTE["gray"], markeredgewidth=1.8, lw=1.8, markersize=8, label="Our (BF16 offload)"),
            Line2D([0], [0], color="black", lw=1.6, marker="|", markersize=9, label="Whiskers: 5 seeds [min, max]"),
        ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.54, 0.905), ncol=len(legend_handles), frameon=False, fontsize=10.8, columnspacing=1.5)
    fig.subplots_adjust(left=0.178 if model == "boltz2" else 0.145, right=0.988, top=0.810, bottom=0.052, wspace=0.16, hspace=0.52)

    y_pos = np.arange(n_rows, dtype=float)

    for t_idx, (t_key, t_lbl) in enumerate(TARGETS_INTERNAL):
        row_tag = t_lbl.replace("\n", " ")
        for m_idx, (field, m_label, _, _) in enumerate(ACC_METRICS):
            ax = axes[t_idx, m_idx]
            ax.axhline(n_base - 0.5, color=fs.PALETTE["neutral"], lw=1.4, zorder=1)
            for yi in y_pos:
                ax.axhline(yi, color=fs.PALETTE["neutral"], lw=0.6, alpha=0.45, zorder=1)

            lows: list[float] = []
            highs: list[float] = []
            oom_rows: list[tuple[int, str]] = []

            for r_idx, (kind, key, _, col, is_rf, is_hollow) in enumerate(row_specs):
                if kind == "off":
                    o = off[(t_key, key)]
                    if o["status"] != "fit":
                        oom_rows.append((r_idx, _oom_badge_label(o)))
                        continue
                    st = o[field]
                    mk = BASELINE_STYLE[key]["marker"]
                else:
                    st = _rows_stat(_s5_rows(rf, model, t_key, key), field)
                    mk = ARM_STYLE[key]["marker"]

                med = st["median"]
                lo_e, hi_e = _err(st)
                lows.append(st["min"])
                highs.append(st["max"])
                ec = fs.PALETTE["green_4"] if col == fs.PALETTE["green_2"] else col
                ax.errorbar(
                    [med],
                    [y_pos[r_idx]],
                    xerr=[[lo_e], [hi_e]],
                    fmt=mk,
                    markersize=7.6 if is_rf else 7.2,
                    markerfacecolor="white" if is_hollow else col,
                    markeredgecolor=ec if is_hollow else "black",
                    markeredgewidth=1.8 if is_hollow else 1.0,
                    ecolor=ec,
                    elinewidth=2.1 if is_rf else 1.7,
                    capsize=3.6,
                    capthick=1.6,
                    zorder=4,
                )

            _apply_forest_xlim(ax, lows, highs, field, symlog=False)
            xlim = ax.get_xlim()
            for r_idx, badge in oom_rows:
                ax.text(
                    0.5 * (xlim[0] + xlim[1]),
                    y_pos[r_idx],
                    badge,
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=fs.PALETTE["red_strong"],
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": fs.PALETTE["red_1"], "edgecolor": fs.PALETTE["red_strong"], "lw": 0.9},
                    zorder=5,
                )

            ax.set_ylim(n_rows - 0.45, -0.55)
            ax.set_yticks(y_pos)
            ax.tick_params(axis="x", labelsize=10.0)
            ax.grid(axis="x", color=fs.PALETTE["neutral"], lw=0.8, alpha=0.65)
            ax.set_axisbelow(True)
            ax.spines["left"].set_visible(m_idx == 0)
            if m_idx > 0:
                ax.tick_params(axis="y", length=0)

            if t_idx == 0:
                ax.set_title(m_label, pad=10, fontsize=12.2, fontweight="bold")
            else:
                ax.set_title(m_label, pad=7, fontsize=11.4, fontweight="bold", color=fs.INK)

            if m_idx == 0:
                ax.set_yticklabels([spec[2] for spec in row_specs], fontsize=10.6)
                for lbl_obj, (_, _, _, col, is_rf, _) in zip(ax.get_yticklabels(), row_specs):
                    if is_rf:
                        lbl_obj.set_fontweight("bold")
                        lbl_obj.set_color(fs.PALETTE["green_4"] if col == fs.PALETTE["green_2"] else col)
                ax.text(
                    -0.02,
                    1.185,
                    f"({chr(ord('a') + t_idx)}) {row_tag}",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=11.8,
                    fontweight="bold",
                    color=fs.INK,
                )

    return fs.save(fig, out_dir, stem)


def _draw_accuracy_external(
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    ext_refs: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-accuracy-external"
    ext_targets = ext_refs.get("targets", {})
    fig, axes = plt.subplots(2, 6, figsize=(19.2, 10.1), sharey=True)
    fs.header(
        fig,
        TITLES[stem],
        "RTX PRO 6000 · 6 FoldBench & CASP targets, 5 seeds, 5x200 steps · USalign + CCP4 (*refs: OST/CASP)",
    )

    # Interleave row 1 (Our runs) and row 2 (Published external refs*) because matplotlib fills ncol=4 column-wise.
    row1_handles = [
        Line2D([0], [0], marker="D", color=ARM_STYLE["control_bf16"]["color"], markerfacecolor="white", markeredgecolor=ARM_STYLE["control_bf16"]["color"], markeredgewidth=1.8, lw=1.8, markersize=7.2, label="Our (BF16 offload)"),
        Line2D([0], [0], marker="s", color=ARM_STYLE["resfold_mxfp8_int4"]["color"], markerfacecolor=ARM_STYLE["resfold_mxfp8_int4"]["color"], markeredgecolor="black", markeredgewidth=0.9, lw=2.0, markersize=7.2, label="Our (MXFP8 + INT4)"),
        Line2D([0], [0], marker="s", color=ARM_STYLE["resfold_int4_int4"]["color"], markerfacecolor=ARM_STYLE["resfold_int4_int4"]["color"], markeredgecolor="black", markeredgewidth=0.9, lw=2.0, markersize=7.2, label="Our (INT4 + INT4)"),
        Line2D([0], [0], color="black", lw=1.6, marker="|", markersize=9, label="Whiskers: [min, max]"),
    ]
    row2_handles = [
        Line2D([0], [0], marker="*", linestyle="None", markerfacecolor=fs.PROGRAM["official AF3"], markeredgecolor="black", markeredgewidth=0.8, markersize=11.0, label="FoldBench AF3* (OST)"),
        Line2D([0], [0], marker="*", linestyle="None", markerfacecolor=fs.PROGRAM["native Boltz-2"], markeredgecolor="black", markeredgewidth=0.8, markersize=11.0, label="FoldBench Boltz-1* (OST)"),
        Line2D([0], [0], marker="^", color=fs.PROGRAM["native OpenFold3"], markerfacecolor=fs.PROGRAM["native OpenFold3"], markeredgecolor="black", markeredgewidth=0.8, lw=1.6, markersize=7.2, label="OF3-v20* (OST, 25 samples)"),
        Line2D([0], [0], marker="P", linestyle="None", markerfacecolor=fs.PALETTE["violet"], markeredgecolor="black", markeredgewidth=0.8, markersize=8.5, label="CASP15 top* (~TM)"),
    ]
    handles = [h for pair in zip(row1_handles, row2_handles) for h in pair]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 0.896), ncol=4, frameon=False, fontsize=10.4, columnspacing=1.35, labelspacing=0.45)
    fig.subplots_adjust(left=0.128, right=0.988, top=0.768, bottom=0.058, wspace=0.16, hspace=0.44)

    n_tgts = len(EXTERNAL_TARGETS)
    y_base = np.arange(n_tgts, dtype=float)
    ref_paper_dy = -0.34
    ref_of3_dy = -0.17
    arm_dy = (+0.04, +0.20, +0.36)

    for m_row, (model, m_name) in enumerate((("af3", "AlphaFold 3"), ("boltz2", "Boltz-2"))):
        fb_model = "af3" if model == "af3" else "boltz1"
        fb_color = fs.PROGRAM["official AF3"] if model == "af3" else fs.PROGRAM["native Boltz-2"]
        c16_model = "alphafold3" if model == "af3" else "protenix"
        c16_tag = "CASP16 AF3*" if model == "af3" else "CASP16 Protenix*"

        for m_idx, (field, m_label, _, _) in enumerate(ACC_METRICS):
            ax = axes[m_row, m_idx]
            use_symlog = field in ("clashes_top", "bond_outliers_top", "angle_outliers_top")

            for t_idx in range(n_tgts):
                if t_idx % 2 == 1:
                    ax.axhspan(t_idx - 0.49, t_idx + 0.49, facecolor=fs.tint(fs.PALETTE["gray"], 0.065), edgecolor="none", zorder=0)
                if t_idx > 0:
                    ax.axhline(t_idx - 0.5, color=fs.PALETTE["neutral"], lw=0.9, alpha=0.8, zorder=1)

            lows: list[float] = []
            highs: list[float] = []
            c16_notes: list[tuple[int, str]] = []

            for t_idx, (t_key, _) in enumerate(EXTERNAL_TARGETS):
                ref = ext_targets.get(t_key, {})

                # Plot published external reference comparators on TM-score and lDDT panels (separate scorers*).
                if field == "tm_score":
                    fb_val = ref.get("foldbench_paper", {}).get(fb_model, {}).get("ost_tm")
                    if fb_val is not None:
                        v = float(fb_val)
                        lows.append(v)
                        highs.append(v)
                        ax.scatter(
                            [v],
                            [y_base[t_idx] + ref_paper_dy],
                            marker="*",
                            s=120,
                            facecolor=fb_color,
                            edgecolor="black",
                            linewidth=0.75,
                            zorder=5,
                        )
                    of3_tm = ref.get("of3_v20", {}).get("ost_tm")
                    if of3_tm is not None:
                        med = float(of3_tm["median"])
                        lo_e = max(0.0, med - float(of3_tm["min"]))
                        hi_e = max(0.0, float(of3_tm["max"]) - med)
                        lows.append(float(of3_tm["min"]))
                        highs.append(float(of3_tm["max"]))
                        ax.errorbar(
                            [med],
                            [y_base[t_idx] + ref_of3_dy],
                            xerr=[[lo_e], [hi_e]],
                            fmt="^",
                            markersize=6.2,
                            markerfacecolor=fs.PROGRAM["native OpenFold3"],
                            markeredgecolor="black",
                            markeredgewidth=0.75,
                            ecolor=fs.PROGRAM["native OpenFold3"],
                            elinewidth=1.4,
                            capsize=2.4,
                            capthick=1.2,
                            zorder=5,
                        )
                    c15_tm = ref.get("casp15_top", {}).get("complex_tm_approx")
                    if c15_tm is not None:
                        v = float(c15_tm)
                        lows.append(v)
                        highs.append(v)
                        ax.scatter(
                            [v],
                            [y_base[t_idx] + ref_paper_dy],
                            marker="P",
                            s=76,
                            facecolor=fs.PALETTE["violet"],
                            edgecolor="black",
                            linewidth=0.75,
                            zorder=5,
                        )
                    c16_entry = ref.get("casp16_multimers", {}).get(c16_model)
                    if c16_entry is not None:
                        dq = float(c16_entry["dockq_ave"]["median"])
                        il = float(c16_entry["ilddt"]["median"])
                        c16_notes.append((t_idx, f"{c16_tag}:\nDockQ {dq:.2f}, iLDDT {il:.2f}"))

                elif field == "lddt":
                    fb_val = ref.get("foldbench_paper", {}).get(fb_model, {}).get("ost_lddt")
                    if fb_val is not None:
                        v = float(fb_val)
                        lows.append(v)
                        highs.append(v)
                        ax.scatter(
                            [v],
                            [y_base[t_idx] + ref_paper_dy],
                            marker="*",
                            s=120,
                            facecolor=fb_color,
                            edgecolor="black",
                            linewidth=0.75,
                            zorder=5,
                        )
                    of3_ld = ref.get("of3_v20", {}).get("ost_lddt")
                    if of3_ld is not None:
                        med = float(of3_ld["median"])
                        lo_e = max(0.0, med - float(of3_ld["min"]))
                        hi_e = max(0.0, float(of3_ld["max"]) - med)
                        lows.append(float(of3_ld["min"]))
                        highs.append(float(of3_ld["max"]))
                        ax.errorbar(
                            [med],
                            [y_base[t_idx] + ref_of3_dy],
                            xerr=[[lo_e], [hi_e]],
                            fmt="^",
                            markersize=6.2,
                            markerfacecolor=fs.PROGRAM["native OpenFold3"],
                            markeredgecolor="black",
                            markeredgewidth=0.75,
                            ecolor=fs.PROGRAM["native OpenFold3"],
                            elinewidth=1.4,
                            capsize=2.4,
                            capthick=1.2,
                            zorder=5,
                        )

                # Plot our three modes (n=5).
                for a_idx, arm in enumerate(EXT_ARMS):
                    st = _rows_stat(rf[("ext_batcha", model, t_key, arm)], field)
                    med = st["median"]
                    lo_e, hi_e = _err(st)
                    lows.append(st["min"])
                    highs.append(st["max"])
                    st_cfg = ARM_STYLE[arm]
                    col = st_cfg["color"]
                    is_hollow = bool(st_cfg["hollow"])
                    ax.errorbar(
                        [med],
                        [y_base[t_idx] + arm_dy[a_idx]],
                        xerr=[[lo_e], [hi_e]],
                        fmt=st_cfg["marker"],
                        markersize=5.8,
                        markerfacecolor="white" if is_hollow else col,
                        markeredgecolor=col if is_hollow else "black",
                        markeredgewidth=1.5 if is_hollow else 0.85,
                        ecolor=col,
                        elinewidth=1.6 if not is_hollow else 1.4,
                        capsize=2.5,
                        capthick=1.3,
                        zorder=4,
                    )

            _apply_forest_xlim(ax, lows, highs, field, symlog=use_symlog)
            xlim = ax.get_xlim()
            for t_idx, note_txt in c16_notes:
                ax.text(
                    xlim[0] + 0.025 * (xlim[1] - xlim[0]),
                    y_base[t_idx] - 0.06,
                    note_txt,
                    ha="left",
                    va="center",
                    fontsize=7.6,
                    color=fs.MUTED,
                    style="italic",
                    linespacing=1.18,
                    zorder=5,
                )

            ax.set_ylim(n_tgts - 0.45, -0.58)
            ax.set_yticks(y_base)
            ax.tick_params(axis="x", labelsize=9.8)
            ax.grid(axis="x", color=fs.PALETTE["neutral"], lw=0.8, alpha=0.65)
            ax.set_axisbelow(True)
            ax.spines["left"].set_visible(m_idx == 0)
            if m_idx > 0:
                ax.tick_params(axis="y", length=0)

            if field == "tm_score":
                col_hdr = "TM-score ↑\n(USalign vs. OST*)"
            elif field == "lddt":
                col_hdr = "lDDT ↑\n(CA vs. all-atom OST*)"
            elif field == "rmsd":
                col_hdr = "RMSD (Å) ↓\n(USalign)"
            else:
                col_hdr = f"{m_label}\n(symlog)"
            ax.set_title(col_hdr, pad=8, fontsize=11.0, fontweight="bold")
            if m_idx == 0:
                ax.set_yticklabels([lbl for _, lbl in EXTERNAL_TARGETS], fontsize=10.6)
                ax.text(
                    -0.02,
                    1.18,
                    f"({chr(ord('a') + m_row)}) {m_name} — External Batch A (5 seeds vs. published refs*)",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=12.0,
                    fontweight="bold",
                    color=fs.INK,
                )

    return fs.save(fig, out_dir, stem)


def draw(
    rf_doc: dict[str, Any],
    off_doc: dict[str, Any],
    out_dir: Path,
    ext_ref_doc: dict[str, Any] | None = None,
) -> list[Path]:
    """Render all 11 ResFold RTX PRO 6000 figures."""
    fs.apply()
    rf = _index_resfold(rf_doc)
    off = _index_official(off_doc)
    ext_refs = ext_ref_doc if ext_ref_doc is not None else load_json(DEFAULT_EXT_REFS)
    _print_audited_summary(rf, off, ext_refs)
    written: list[Path] = []
    written.extend(_draw_memory_trunk(rf_doc, rf, out_dir))
    written.extend(_draw_memory_diffusion(rf_doc, rf, out_dir))
    written.extend(_draw_time_trunk(rf_doc, rf, out_dir))
    written.extend(_draw_time_diffusion(rf_doc, rf, out_dir))
    written.extend(_draw_e2e_memory(rf_doc, rf, off, out_dir))
    written.extend(_draw_e2e_time(rf_doc, rf, off, out_dir))
    written.extend(_draw_pcie_trunk(rf_doc, rf, out_dir))
    written.extend(_draw_pcie_diffusion(rf_doc, rf, out_dir))
    written.extend(_draw_accuracy_internal_model(rf, off, out_dir, model="af3"))
    written.extend(_draw_accuracy_internal_model(rf, off, out_dir, model="boltz2"))
    written.extend(_draw_accuracy_external(rf, ext_refs, out_dir))
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot unified ResFold RTX PRO 6000 phase, E2E, and forest accuracy figures.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to unified resfold_pro6000.json.")
    p.add_argument("--official-data", type=Path, default=DEFAULT_OFFICIAL, help="Path to official_baselines_pro6000.json.")
    p.add_argument("--external-refs", type=Path, default=DEFAULT_EXT_REFS, help="Path to external_references_batcha.json.")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to write PNG and PDF outputs.")
    args = p.parse_args(argv)
    rf_doc = load_json(args.data)
    off_doc = load_json(args.official_data)
    ext_ref_doc = load_json(args.external_refs)
    draw(rf_doc, off_doc, args.out_dir, ext_ref_doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
