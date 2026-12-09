"""Plot unified ResFold RTX PRO 6000 results across four evaluation metrics.

Reads committed ``benchmarks/result-data/resfold_pro6000.json`` (292 rows across
``stagea1_s1``, ``stagea1_s5``, ``stagea2_8k``, and ``ext_batcha``) and
``benchmarks/result-data/official_baselines_pro6000.json`` (95 rows) and writes
five standalone ``figures4papers`` PNG (300 dpi with header and footnotes) and
header-free PDF pairs using ``figstyle.py``:

1. ``fig-resfold-pro6000-memory``: Peak GPU memory (alloc/resv) and 8k length ceiling.
2. ``fig-resfold-pro6000-time``: Isolated single-GPU cold runtime and phase breakdown.
3. ``fig-resfold-pro6000-comm``: Host-GPU PCIe traffic volume, overlap, and exposed wait.
4. ``fig-resfold-pro6000-accuracy-internal``: Multi-seed internal accuracy and CCP4 geometry.
5. ``fig-resfold-pro6000-accuracy-external``: External FoldBench/CASP (n=5) accuracy and VRAM.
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

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "benchmarks" / "result-data" / "resfold_pro6000.json"
DEFAULT_OFFICIAL = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000.json"

STEMS: tuple[str, ...] = (
    "fig-resfold-pro6000-memory",
    "fig-resfold-pro6000-time",
    "fig-resfold-pro6000-comm",
    "fig-resfold-pro6000-accuracy-internal",
    "fig-resfold-pro6000-accuracy-external",
)

TITLES: dict[str, str] = {
    "fig-resfold-pro6000-memory": "ResFold peak GPU memory and 8k ceiling",
    "fig-resfold-pro6000-time": "ResFold single-GPU cold time and phase breakdown",
    "fig-resfold-pro6000-comm": "ResFold host-GPU PCIe traffic and exposed wait",
    "fig-resfold-pro6000-accuracy-internal": "ResFold internal accuracy and covalent geometry (2k to 8k)",
    "fig-resfold-pro6000-accuracy-external": "ResFold external FoldBench and CASP accuracy and VRAM (n=5)",
}

# Fixed ResFold palette (blues/teal/green/gray) separated from official baseline colors (red/brown/purple).
ARM_STYLE: dict[str, dict[str, Any]] = {
    "control_bf16": {"label": "BF16 offload", "short": "BF16\noffload", "color": fs.PALETTE["gray"]},
    "resfold_mxfp8_int4": {"label": "MXFP8 + INT4", "short": "MXFP8\n+ INT4", "color": fs.PALETTE["blue_secondary"]},
    "resfold_int4_int4": {"label": "INT4 + INT4", "short": "INT4\n+ INT4", "color": fs.PALETTE["blue_main"]},
    "resfold_int4_u2_only": {"label": "INT4 + 2-bit", "short": "INT4\n+ 2-bit", "color": fs.PALETTE["teal"]},
    "resfold_mxfp8_head_mixed": {
        "label": "MXFP8 + head-mixed",
        "short": "MXFP8\n+ hmix",
        "color": fs.PALETTE["green_4"],
    },
}

BASELINE_STYLE: dict[str, dict[str, Any]] = {
    "af3": {
        "precision": "official",
        "label": "Official AF3 (XLA in-use*)",
        "time_label": "Official AF3 (sep. run)",
        "color": fs.PROGRAM["official AF3"],
        "is_xla": True,
    },
    "boltz2": {
        "precision": "bf16-mixed",
        "label": "Native Boltz-2",
        "time_label": "Native Boltz-2 (sep. run)",
        "color": fs.PROGRAM["native Boltz-2"],
        "is_xla": False,
    },
    "bioir_boltz2": {
        "precision": "bf16-mixed",
        "label": "BioIR Boltz-2",
        "time_label": "BioIR Boltz-2 (sep. run)",
        "color": fs.PROGRAM["BioIR Boltz-2"],
        "is_xla": False,
    },
}

PHASE_COLORS: dict[str, str] = {
    "trunk": fs.PALETTE["blue_main"],
    "diffusion": fs.PALETTE["teal"],
    "heads": fs.PALETTE["orange"],
}

INTERNAL_TARGETS: tuple[tuple[str, str], ...] = (
    ("2k_30gd", "2k_30gd\n(2,248)"),
    ("4k_10fd", "4k_10fd\n(3,802)"),
    ("8k_8vb4", "8k_8vb4\n(8,256)"),
)

EXTERNAL_TARGETS: tuple[tuple[str, str], ...] = (
    ("n495_8qk8", "8QK8\n(495)"),
    ("n944_8qvc", "8QVC\n(944)"),
    ("n1464_8h6q", "8H6Q\n(1,464)"),
    ("n1596_8uxt", "8UXT\n(1,596)"),
    ("n2624_9h1g", "9H1G\n(2,624)"),
    ("n4592_8fef", "8FEF\n(4,592)"),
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
            "tm_score": _stats([float(r["tm_score"]) for r in fit if r.get("tm_score") is not None]),
            "lddt": _stats([float(r["lddt"]) for r in fit if r.get("lddt") is not None]),
            "bond_outliers_top": _stats(
                [float(r["bond_outliers_top"]) for r in fit if r.get("bond_outliers_top") is not None]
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


def _rows_stat(rows: list[dict[str, Any]], field: str) -> dict[str, float] | None:
    return _stats([float(r[field]) for r in rows if r.get("status") == "fit" and r.get(field) is not None])


def _paired_dtm(
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    suite: str,
    model: str,
    target: str,
    arm: str,
) -> dict[str, float] | None:
    ctrl_by_seed = {
        int(r["seed"]): float(r["tm_score"])
        for r in rf.get((suite, model, target, "control_bf16"), [])
        if r.get("status") == "fit" and r.get("tm_score") is not None
    }
    deltas = []
    for r in rf.get((suite, model, target, arm), []):
        s = int(r["seed"])
        if r.get("status") == "fit" and r.get("tm_score") is not None and s in ctrl_by_seed:
            deltas.append(float(r["tm_score"]) - ctrl_by_seed[s])
    return _stats(deltas)


def _single_gpu_suite(target: str) -> str:
    return "stagea2_8k" if target == "8k_8vb4" else "stagea1_s1"


def _internal_acc_suite(target: str) -> str:
    return "stagea2_8k" if target == "8k_8vb4" else "stagea1_s5"


def _arms_for_internal(model: str, target: str) -> tuple[str, ...]:
    if model == "af3" and target == "8k_8vb4":
        return ("control_bf16", "resfold_mxfp8_int4", "resfold_mxfp8_head_mixed", "resfold_int4_int4")
    return ("control_bf16", "resfold_mxfp8_int4", "resfold_int4_int4", "resfold_int4_u2_only")


def _print_audited_summary(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
) -> None:
    print("=== ResFold RTX PRO 6000 Four-Metric Summary (292 rows) ===")
    for model in ("af3", "boltz2"):
        for target, _ in INTERNAL_TARGETS:
            acc_suite = _internal_acc_suite(target)
            sg_suite = _single_gpu_suite(target)
            ctrl_sg = rf[(sg_suite, model, target, "control_bf16")][0]
            for arm in _arms_for_internal(model, target):
                acc_rows = rf[(acc_suite, model, target, arm)]
                sg_row = rf[(sg_suite, model, target, arm)][0]
                alloc = _rows_stat(acc_rows, "peak_allocated_gib")["median"]
                resv = _rows_stat(acc_rows, "peak_reserved_gib")["median"]
                tm = _rows_stat(acc_rows, "tm_score")["median"]
                lddt = _rows_stat(acc_rows, "lddt")["median"]
                bond = int(round(_rows_stat(acc_rows, "bond_outliers_top")["median"]))
                cold = float(sg_row["cold_s"])
                same_job = (arm == "control_bf16") or (sg_suite == "stagea1_s1") or (arm == "resfold_mxfp8_int4")
                sp_str = f"{float(ctrl_sg['cold_s']) / cold:.2f}x" if same_job else "sep."
                comm_tib = float(sg_row["comm_total_gib"]) / 1024.0
                wait_pct = float(sg_row["comm_wait_pct"])
                ov_pct = float(sg_row["comm_overlap_pct"])
                print(
                    f"  INT {model:6s} {target:7s} {arm:24s} alloc={alloc:5.2f}/{resv:5.2f}GiB "
                    f"cold={cold:6.1f}s ({sp_str:>5s}) pcie={comm_tib:5.2f}TiB wait={wait_pct:4.1f}% ov={ov_pct:4.1f}% "
                    f"tm={tm:.4f} lddt={lddt:.4f} bond={bond}"
                )
    print("  -- External Batch A (n=5, 6 targets, 180 rows) --")
    for model in ("af3", "boltz2"):
        for target, _ in EXTERNAL_TARGETS:
            for arm in ("control_bf16", "resfold_mxfp8_int4", "resfold_int4_int4"):
                rows = rf[("ext_batcha", model, target, arm)]
                tm = _rows_stat(rows, "tm_score")["median"]
                dtm = _paired_dtm(rf, "ext_batcha", model, target, arm)["median"]
                alloc = _rows_stat(rows, "peak_allocated_gib")["median"]
                bond = int(round(_rows_stat(rows, "bond_outliers_top")["median"]))
                print(
                    f"  EXT {model:6s} {target:10s} {arm:18s} tm={tm:.4f} dTM={dtm:+.4f} "
                    f"alloc={alloc:5.2f}GiB bond={bond}"
                )
    af3_8k_ctrl = _rows_stat(rf[("stagea2_8k", "af3", "8k_8vb4", "control_bf16")], "peak_allocated_gib")["median"]
    af3_8k_i4 = _rows_stat(rf[("stagea2_8k", "af3", "8k_8vb4", "resfold_int4_int4")], "peak_allocated_gib")["median"]
    b2_8k_ctrl = _rows_stat(rf[("stagea2_8k", "boltz2", "8k_8vb4", "control_bf16")], "peak_allocated_gib")["median"]
    b2_8k_i4 = _rows_stat(rf[("stagea2_8k", "boltz2", "8k_8vb4", "resfold_int4_int4")], "peak_allocated_gib")["median"]
    print(f"  8k AF3 INT4+INT4 VRAM cut vs BF16 offload: {af3_8k_ctrl / af3_8k_i4:.2f}x")
    print(f"  8k Boltz-2 INT4+INT4 VRAM cut vs BF16 offload: {b2_8k_ctrl / b2_8k_i4:.2f}x")
    b2_4k_bioir_bond = int(round(off[("4k_10fd", "bioir_boltz2")]["bond_outliers_top"]["median"]))
    b2_4k_rf_bond = int(round(_rows_stat(rf[("stagea1_s5", "boltz2", "4k_10fd", "resfold_int4_int4")], "bond_outliers_top")["median"]))
    print(f"  4k Boltz-2 bond outliers: BioIR={b2_4k_bioir_bond} vs ResFold INT4+INT4={b2_4k_rf_bond}")


def _draw_memory(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-memory"
    usable = float(rf_doc["provenance"]["hardware"]["usable_vram_gib"])

    fig, (ax_af3, ax_b2) = plt.subplots(1, 2, figsize=(16.2, 7.2), sharey=True)
    fs.header(
        fig,
        TITLES[stem],
        f"fuse3 RTX PRO 6000 ({usable:.1f} GiB usable) · 5x200 steps, CuTe · AF3 10 / Boltz-2 3 rec.",
    )
    af3_8k_i4_mem = _rows_stat(rf[("stagea2_8k", "af3", "8k_8vb4", "resfold_int4_int4")], "peak_allocated_gib")["median"]
    b2_8k_i4_mem = _rows_stat(rf[("stagea2_8k", "boltz2", "8k_8vb4", "resfold_int4_int4")], "peak_allocated_gib")["median"]
    fs.footnote(
        fig,
        "*Official AF3 reports XLA peak_bytes_in_use (hatched); PyTorch reports allocated (solid) & reserved (outline). Never ratio XLA to PyTorch.",
        f"All official and BioIR baselines hit GPU OOM by 8k_8vb4 (8,256 tokens); ResFold INT4 + INT4 fits at {af3_8k_i4_mem:.2f} GiB (AF3) and {b2_8k_i4_mem:.2f} GiB (Boltz-2).",
    )

    series_handles = [
        Patch(facecolor="white", edgecolor=BASELINE_STYLE["af3"]["color"], hatch="///", linewidth=1.6, label=BASELINE_STYLE["af3"]["label"]),
        Patch(facecolor=BASELINE_STYLE["boltz2"]["color"], edgecolor="black", linewidth=1.3, label=BASELINE_STYLE["boltz2"]["label"]),
        Patch(facecolor=BASELINE_STYLE["bioir_boltz2"]["color"], edgecolor="black", linewidth=1.3, label=BASELINE_STYLE["bioir_boltz2"]["label"]),
        Patch(facecolor=ARM_STYLE["control_bf16"]["color"], edgecolor="black", linewidth=1.3, label="ResFold BF16 offload"),
        Patch(facecolor=ARM_STYLE["resfold_mxfp8_int4"]["color"], edgecolor="black", linewidth=1.3, label="ResFold MXFP8 + INT4"),
        Patch(facecolor=ARM_STYLE["resfold_int4_int4"]["color"], edgecolor="black", linewidth=1.3, label="ResFold INT4 + INT4"),
        Patch(facecolor=ARM_STYLE["resfold_int4_u2_only"]["color"], edgecolor="black", linewidth=1.3, label="ResFold INT4 + 2-bit"),
        Patch(facecolor=ARM_STYLE["resfold_mxfp8_head_mixed"]["color"], edgecolor="black", linewidth=1.3, label="ResFold MXFP8 + head-mixed"),
    ]
    enc_handles = [
        Patch(facecolor=fs.PALETTE["neutral"], edgecolor="black", linewidth=1.3, label="PyTorch alloc (primary)"),
        Patch(facecolor="white", edgecolor="black", linewidth=1.5, label="PyTorch reserved cap"),
        Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=10, label="GPU OOM"),
    ]
    fig.legend(handles=series_handles, loc="upper center", bbox_to_anchor=(0.52, 0.892), ncol=4, frameon=False, fontsize=10.6, columnspacing=1.1)
    fig.legend(handles=enc_handles, loc="upper center", bbox_to_anchor=(0.52, 0.795), ncol=3, frameon=False, fontsize=10.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.068, right=0.988, top=0.690, bottom=0.205, wspace=0.08)

    x = np.arange(len(INTERNAL_TARGETS), dtype=float)

    # Panel (a): AF3 -> 5 bars per target (Official AF3 + 4 ResFold arms)
    bw_a = 0.148
    off_a = (np.arange(5) - 2.0) * (bw_a + 0.014)
    ax_af3.axhline(usable, color=fs.PALETTE["dark"], ls="--", lw=1.5, zorder=1)
    ax_af3.text(-0.46, usable + 2.0, f"Usable VRAM ({usable:.1f} GiB)", fontsize=10.4, color=fs.PALETTE["dark"], ha="left", va="bottom")

    for t_idx, (t_key, _) in enumerate(INTERNAL_TARGETS):
        # Official AF3
        xp0 = x[t_idx] + off_a[0]
        o = off[(t_key, "af3")]
        c_off = BASELINE_STYLE["af3"]["color"]
        if o["status"] == "fit":
            val = o["xla_peak_in_use_gib"]["median"]
            ax_af3.bar(xp0, val, width=bw_a, facecolor="white", edgecolor=c_off, hatch="///", linewidth=1.8, zorder=3)
            ax_af3.text(xp0, val + 1.8, f"{val:.1f}*", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=c_off)
        else:
            ax_af3.scatter([xp0], [usable], marker="X", s=100, color=c_off, edgecolor="black", lw=0.8, zorder=5)
            ax_af3.text(xp0, usable + 2.6, "OOM", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=c_off)

        # ResFold arms
        suite = _internal_acc_suite(t_key)
        for a_idx, arm in enumerate(_arms_for_internal("af3", t_key), start=1):
            rows = rf[(suite, "af3", t_key, arm)]
            alloc = _rows_stat(rows, "peak_allocated_gib")["median"]
            resv = _rows_stat(rows, "peak_reserved_gib")["median"]
            xp = x[t_idx] + off_a[a_idx]
            col = ARM_STYLE[arm]["color"]
            ax_af3.bar(xp, resv, width=bw_a, facecolor="none", edgecolor=col, linewidth=1.5, zorder=2)
            ax_af3.bar(xp, alloc, width=bw_a, facecolor=col, edgecolor="black", linewidth=1.3, zorder=3)
            ax_af3.text(xp, resv + 1.8, f"{alloc:.1f}", ha="center", va="bottom", fontsize=9.6, color=fs.INK)

    af3_8k_ctrl = _rows_stat(rf[("stagea2_8k", "af3", "8k_8vb4", "control_bf16")], "peak_allocated_gib")["median"]
    af3_8k_i4 = _rows_stat(rf[("stagea2_8k", "af3", "8k_8vb4", "resfold_int4_int4")], "peak_allocated_gib")["median"]
    af3_8k_i4_resv = _rows_stat(rf[("stagea2_8k", "af3", "8k_8vb4", "resfold_int4_int4")], "peak_reserved_gib")["median"]
    ax_af3.annotate(
        f"{af3_8k_ctrl / af3_8k_i4:.2f}× less alloc\nvs BF16 offload",
        xy=(x[2] + off_a[4], af3_8k_i4_resv + 8.0),
        xytext=(x[2] + off_a[4] - 0.05, 76.0),
        ha="center",
        va="bottom",
        fontsize=10.0,
        fontweight="bold",
        color=ARM_STYLE["resfold_int4_int4"]["color"],
        arrowprops={"arrowstyle": "->", "color": ARM_STYLE["resfold_int4_int4"]["color"], "lw": 1.4},
    )

    # Panel (b): Boltz-2 -> 6 bars per target (Native Boltz-2, BioIR Boltz-2 + 4 ResFold arms)
    bw_b = 0.125
    off_b = (np.arange(6) - 2.5) * (bw_b + 0.011)
    ax_b2.axhline(usable, color=fs.PALETTE["dark"], ls="--", lw=1.5, zorder=1)

    for t_idx, (t_key, _) in enumerate(INTERNAL_TARGETS):
        for b_idx, b_key in enumerate(("boltz2", "bioir_boltz2")):
            xp = x[t_idx] + off_b[b_idx]
            o = off[(t_key, b_key)]
            col = BASELINE_STYLE[b_key]["color"]
            if o["status"] == "fit":
                alloc = o["peak_allocated_gib"]["median"]
                resv = o["peak_reserved_gib"]["median"]
                ax_b2.bar(xp, resv, width=bw_b, facecolor="none", edgecolor=col, linewidth=1.5, zorder=2)
                ax_b2.bar(xp, alloc, width=bw_b, facecolor=col, edgecolor="black", linewidth=1.3, zorder=3)
                txt_y = 0.5 * (alloc + resv) if resv > 75.0 else resv + 1.8
                txt_va = "center" if resv > 75.0 else "bottom"
                ax_b2.text(xp, txt_y, f"{alloc:.1f}", ha="center", va=txt_va, fontsize=9.2, color=fs.INK)
            elif o["status"] == "oom":
                resv = o["peak_reserved_gib"]["median"] if o["peak_reserved_gib"] is not None else usable
                ax_b2.scatter([xp], [resv], marker="X", s=95, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.8, zorder=5)
                ax_b2.text(xp, usable + 2.6, "OOM", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=fs.PALETTE["red_strong"])
            else:
                ax_b2.text(xp, 5.0, "skip", ha="center", va="bottom", fontsize=8.8, color=fs.MUTED, rotation=90)

        suite = _internal_acc_suite(t_key)
        for a_idx, arm in enumerate(_arms_for_internal("boltz2", t_key), start=2):
            rows = rf[(suite, "boltz2", t_key, arm)]
            alloc = _rows_stat(rows, "peak_allocated_gib")["median"]
            resv = _rows_stat(rows, "peak_reserved_gib")["median"]
            xp = x[t_idx] + off_b[a_idx]
            col = ARM_STYLE[arm]["color"]
            ax_b2.bar(xp, resv, width=bw_b, facecolor="none", edgecolor=col, linewidth=1.5, zorder=2)
            ax_b2.bar(xp, alloc, width=bw_b, facecolor=col, edgecolor="black", linewidth=1.3, zorder=3)
            txt_y = 0.5 * (alloc + resv) if resv > 82.0 else resv + 1.8
            txt_va = "center" if resv > 82.0 else "bottom"
            ax_b2.text(xp, txt_y, f"{alloc:.1f}", ha="center", va=txt_va, fontsize=9.2, color=fs.INK)

    b2_8k_ctrl = _rows_stat(rf[("stagea2_8k", "boltz2", "8k_8vb4", "control_bf16")], "peak_allocated_gib")["median"]
    b2_8k_i4 = _rows_stat(rf[("stagea2_8k", "boltz2", "8k_8vb4", "resfold_int4_int4")], "peak_allocated_gib")["median"]
    b2_8k_i4_resv = _rows_stat(rf[("stagea2_8k", "boltz2", "8k_8vb4", "resfold_int4_int4")], "peak_reserved_gib")["median"]
    ax_b2.annotate(
        f"{b2_8k_ctrl / b2_8k_i4:.2f}× less alloc\nvs BF16 offload",
        xy=(x[2] + off_b[4], b2_8k_i4_resv + 8.0),
        xytext=(x[2] + off_b[4] + 0.09, 77.5),
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=ARM_STYLE["resfold_int4_int4"]["color"],
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": ARM_STYLE["resfold_int4_int4"]["color"], "lw": 1.4},
    )

    for ax, ttl in ((ax_af3, "(a) AlphaFold 3 (2k to 8k)"), (ax_b2, "(b) Boltz-2 (2k to 8k)")):
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in INTERNAL_TARGETS])
        ax.set_xlim(-0.50, len(INTERNAL_TARGETS) - 0.50)
        ax.set_ylim(0.0, 114.0)
        ax.set_title(ttl, pad=10, fontsize=14.0)
        fs.light_grid(ax, "y")

    ax_af3.set_ylabel("Peak GPU memory (GiB)")
    return fs.save(fig, out_dir, stem)


def _draw_time(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-time"
    fig, axes = plt.subplots(2, 3, figsize=(16.6, 8.8))
    fs.header(
        fig,
        TITLES[stem],
        "fuse3 RTX PRO 6000 · isolated single-GPU runs only (seed=1, 5x200 steps, cold) · CuTe",
    )
    fs.footnote(
        fig,
        "Isolated single-GPU runs only (dual-GPU multi-seed sweeps excluded). Dashed lines show separate-run baseline medians (no cross-job ratio).",
        "Same-job speedup labels (× vs. BF16 offload) cover all 2k/4k arms and 8k MXFP8 + INT4; other 8k arms ran in a second isolated job (cold s only).",
    )

    phase_handles = [
        Patch(facecolor=PHASE_COLORS["trunk"], edgecolor="black", linewidth=1.3, label="Trunk (label: cold s, × vs. BF16 offload)"),
        Patch(facecolor=PHASE_COLORS["diffusion"], edgecolor="black", linewidth=1.3, label="Diffusion"),
        Patch(facecolor=PHASE_COLORS["heads"], edgecolor="black", linewidth=1.3, label="Confidence heads"),
        Line2D([0], [0], color=BASELINE_STYLE["af3"]["color"], ls="--", lw=2.0, label="Official AF3 (sep. cold med.)"),
        Line2D([0], [0], color=BASELINE_STYLE["boltz2"]["color"], ls=":", lw=2.2, label="Native Boltz-2 (sep. cold med.)"),
        Line2D([0], [0], color=BASELINE_STYLE["bioir_boltz2"]["color"], ls="-.", lw=2.0, label="BioIR Boltz-2 (sep. cold med.)"),
    ]
    fig.legend(handles=phase_handles, loc="upper center", bbox_to_anchor=(0.52, 0.892), ncol=3, frameon=False, fontsize=11.0, columnspacing=1.5)
    fig.subplots_adjust(left=0.068, right=0.988, top=0.775, bottom=0.145, wspace=0.22, hspace=0.40)

    model_rows = (
        ("af3", "AlphaFold 3", ("af3",)),
        ("boltz2", "Boltz-2", ("boltz2", "bioir_boltz2")),
    )
    ref_ls = {"af3": "--", "boltz2": ":", "bioir_boltz2": "-."}
    ref_short = {"af3": "Official AF3", "boltz2": "Native B2", "bioir_boltz2": "BioIR B2"}

    for r_idx, (model, m_name, ref_keys) in enumerate(model_rows):
        for c_idx, (t_key, t_lbl) in enumerate(INTERNAL_TARGETS):
            ax = axes[r_idx, c_idx]
            suite = _single_gpu_suite(t_key)
            arms = _arms_for_internal(model, t_key)
            x = np.arange(len(arms), dtype=float)
            ctrl_cold = float(rf[(suite, model, t_key, "control_bf16")][0]["cold_s"])

            max_y = ctrl_cold
            # Gather separate-run official baseline reference values first so labels stay clear of ref lines.
            oom_notes = []
            ref_badges = []
            ref_vals: list[float] = []
            for rk in ref_keys:
                o = off[(t_key, rk)]
                col = BASELINE_STYLE[rk]["color"]
                if o["status"] == "fit" and o["cold_s"] is not None:
                    ref_val = o["cold_s"]["median"]
                    ref_vals.append(ref_val)
                    max_y = max(max_y, ref_val)
                    ax.axhline(ref_val, color=col, ls=ref_ls[rk], lw=1.9, zorder=4)
                    ref_badges.append((f"{ref_short[rk]}: {ref_val:.0f}s", col))
                elif o["status"] == "oom":
                    oom_notes.append(f"{ref_short[rk]} OOM")

            bar_data = []
            for a_idx, arm in enumerate(arms):
                row = rf[(suite, model, t_key, arm)][0]
                t_s = float(row["trunk_s"])
                d_s = float(row["diffusion_s"])
                h_s = float(row["heads_s"])
                tot = float(row["cold_s"])
                max_y = max(max_y, tot)
                ax.bar(x[a_idx], t_s, width=0.56, facecolor=PHASE_COLORS["trunk"], edgecolor="black", linewidth=1.2, zorder=3)
                ax.bar(x[a_idx], d_s, bottom=t_s, width=0.56, facecolor=PHASE_COLORS["diffusion"], edgecolor="black", linewidth=1.2, zorder=3)
                ax.bar(x[a_idx], h_s, bottom=t_s + d_s, width=0.56, facecolor=PHASE_COLORS["heads"], edgecolor="black", linewidth=1.2, zorder=3)
                same_job_paired = (arm != "control_bf16") and (suite == "stagea1_s1" or arm == "resfold_mxfp8_int4")
                lbl = f"{tot:.0f}s\n({ctrl_cold / tot:.2f}×)" if same_job_paired else f"{tot:.0f}s"
                bar_data.append((x[a_idx], arm, same_job_paired, t_s, tot, lbl))

            for bx, arm, same_job_paired, t_s, tot, lbl in bar_data:
                collides_ref = any(tot - 0.03 * max_y <= rv <= tot + 0.24 * max_y for rv in ref_vals)
                if collides_ref and t_s >= 0.32 * max_y:
                    # Place inside the dark blue trunk bar so the reference line never bisects the label.
                    ax.text(
                        bx,
                        0.50 * t_s,
                        lbl,
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        fontweight="bold",
                        color="white",
                        zorder=6,
                    )
                else:
                    ax.text(
                        bx,
                        tot + max_y * 0.015,
                        lbl,
                        ha="center",
                        va="bottom",
                        fontsize=9.0,
                        fontweight="bold" if same_job_paired else "normal",
                        color=fs.INK,
                        zorder=6,
                    )

            ax.set_ylim(0.0, max_y * 1.38)
            if ref_badges:
                for b_i, (b_txt, b_col) in enumerate(ref_badges):
                    ax.text(
                        0.02 if b_i == 0 else 0.98,
                        0.965,
                        b_txt,
                        transform=ax.transAxes,
                        ha="left" if b_i == 0 else "right",
                        va="top",
                        fontsize=8.6,
                        fontweight="bold",
                        color=b_col,
                        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": b_col, "lw": 1.0, "alpha": 0.94},
                        zorder=7,
                    )
            if oom_notes:
                ax.text(
                    0.98,
                    0.965,
                    " · ".join(oom_notes),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.8,
                    fontweight="bold",
                    color=fs.PALETTE["red_strong"],
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": fs.PALETTE["red_1"], "edgecolor": fs.PALETTE["red_strong"], "lw": 1.0},
                    zorder=7,
                )

            ax.set_xticks(x)
            ax.set_xticklabels([ARM_STYLE[a]["short"] for a in arms], fontsize=9.6)
            ax.set_xlim(-0.55, len(arms) - 0.45)
            panel_letter = chr(ord("a") + r_idx * 3 + c_idx)
            ax.set_title(f"({panel_letter}) {m_name} — {t_lbl.replace(chr(10), ' ')}", pad=8, fontsize=12.4)
            fs.light_grid(ax, "y")
            if c_idx == 0:
                ax.set_ylabel("Cold end-to-end time (s)")

    return fs.save(fig, out_dir, stem)


def _draw_comm(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-comm"
    fig, (ax_vol, ax_wait) = plt.subplots(1, 2, figsize=(17.2, 6.8))
    fs.header(
        fig,
        TITLES[stem],
        "fuse3 RTX PRO 6000 (PCIe Gen5) · isolated single-GPU runs (seed=1, 5x200 steps) · CuTe",
    )
    af3_8k_c = rf[("stagea2_8k", "af3", "8k_8vb4", "control_bf16")][0]
    af3_8k_m = rf[("stagea2_8k", "af3", "8k_8vb4", "resfold_mxfp8_int4")][0]
    b2_8k_c = rf[("stagea2_8k", "boltz2", "8k_8vb4", "control_bf16")][0]
    b2_8k_m = rf[("stagea2_8k", "boltz2", "8k_8vb4", "resfold_mxfp8_int4")][0]
    af3_cut = float(af3_8k_c["comm_total_gib"]) / float(af3_8k_m["comm_total_gib"])
    b2_cut = float(b2_8k_c["comm_total_gib"]) / float(b2_8k_m["comm_total_gib"])
    ov_lo = min(float(af3_8k_m["comm_overlap_pct"]), float(b2_8k_m["comm_overlap_pct"]))
    ov_hi = max(float(af3_8k_m["comm_overlap_pct"]), float(b2_8k_m["comm_overlap_pct"]))
    wt_lo = min(float(af3_8k_m["comm_wait_pct"]), float(b2_8k_m["comm_wait_pct"]))
    wt_hi = max(float(af3_8k_m["comm_wait_pct"]), float(b2_8k_m["comm_wait_pct"]))
    fs.footnote(
        fig,
        "Measured total E2E H2D + D2H PCIe traffic (TiB, log scale) and exposed PCIe wait (% of wall time; bottom number = async overlap %).",
        f"At 8k_8vb4, MXFP8 + INT4 cuts E2E PCIe traffic {af3_cut:.2f}x (AF3) and {b2_cut:.2f}x (Boltz-2) with {ov_lo:.1f}% to {ov_hi:.1f}% overlap and {wt_lo:.2f}% to {wt_hi:.2f}% wait.",
    )

    comm_arms = ("control_bf16", "resfold_int4_int4", "resfold_mxfp8_int4")
    handles = [Patch(facecolor=ARM_STYLE[a]["color"], edgecolor="black", linewidth=1.3, label=f"ResFold {ARM_STYLE[a]['label']}") for a in comm_arms]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.878), ncol=3, frameon=False, fontsize=11.6, columnspacing=1.8)
    fig.subplots_adjust(left=0.064, right=0.988, top=0.755, bottom=0.22, wspace=0.20)

    groups = (
        ("af3", "2k_30gd", "AF3\n2k"),
        ("af3", "4k_10fd", "AF3\n4k"),
        ("af3", "8k_8vb4", "AF3\n8k"),
        ("boltz2", "2k_30gd", "Boltz-2\n2k"),
        ("boltz2", "4k_10fd", "Boltz-2\n4k"),
        ("boltz2", "8k_8vb4", "Boltz-2\n8k"),
    )
    x = np.arange(len(groups), dtype=float) * 1.12
    bw = 0.28
    offsets = (np.arange(len(comm_arms)) - 1.0) * (bw + 0.02)

    for g_idx, (model, t_key, _) in enumerate(groups):
        suite = _single_gpu_suite(t_key)
        ctrl_gib = float(rf[(suite, model, t_key, "control_bf16")][0]["comm_total_gib"])
        for a_idx, arm in enumerate(comm_arms):
            row = rf[(suite, model, t_key, arm)][0]
            xp = x[g_idx] + offsets[a_idx]
            col = ARM_STYLE[arm]["color"]
            vol_tib = float(row["comm_total_gib"]) / 1024.0
            wait_pct = float(row["comm_wait_pct"])
            ov_pct = float(row["comm_overlap_pct"])

            # Panel (a): Total E2E PCIe volume (TiB, log scale)
            ax_vol.bar(xp, vol_tib, width=bw, facecolor=col, edgecolor="black", linewidth=1.3, zorder=3)
            if arm == "control_bf16":
                lbl = f"{vol_tib:.1f}"
            else:
                cut = ctrl_gib / float(row["comm_total_gib"])
                lbl = f"{vol_tib:.1f}\n({cut:.2f}×)" if t_key == "8k_8vb4" else f"{vol_tib:.1f}"
            ax_vol.text(
                xp,
                vol_tib * 1.13,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.8 if t_key == "8k_8vb4" and arm != "control_bf16" else 8.4,
                fontweight="bold" if t_key == "8k_8vb4" and arm != "control_bf16" else "normal",
                color=fs.INK,
                bbox={"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                zorder=5,
            )

            # Panel (b): Exposed PCIe wait (% of wall time)
            ax_wait.bar(xp, wait_pct, width=bw, facecolor=col, edgecolor="black", linewidth=1.3, zorder=3)
            ax_wait.text(xp, wait_pct + 0.45, f"{wait_pct:.1f}%\n{ov_pct:.0f}%", ha="center", va="bottom", fontsize=7.9, color=fs.INK)

    mid_x = 0.5 * (x[2] + x[3])
    for ax in (ax_vol, ax_wait):
        ax.axvline(mid_x, color=fs.PALETTE["neutral"], ls="--", lw=1.4, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([g[2] for g in groups], fontsize=10.6)
        ax.set_xlim(x[0] - 0.62, x[-1] + 0.62)
        fs.light_grid(ax, "y")

    ax_vol.set_yscale("log")
    ax_vol.set_ylim(0.7, 290.0)
    ax_vol.set_ylabel("Total E2E PCIe volume (TiB, log scale)")
    ax_vol.set_title("(a) Host-GPU PCIe transfer volume (lower is better)", pad=10, fontsize=13.5)

    ax_wait.set_ylim(0.0, 23.5)
    ax_wait.set_ylabel("Exposed PCIe wait (% of wall time)")
    ax_wait.set_title("(b) Exposed PCIe wait % (2nd line: async overlap %)", pad=10, fontsize=13.5)
    return fs.save(fig, out_dir, stem)


def _draw_accuracy_internal(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    off: dict[tuple[str, str], dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-accuracy-internal"
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.0))
    fs.header(
        fig,
        TITLES[stem],
        "fuse3 RTX PRO 6000 · n=5 seeds on 2k/4k, n=1 on 8k · 5x200 steps · USalign + CCP4 MonLib",
    )
    b2_2k_cut = off[("2k_30gd", "bioir_boltz2")]["bond_outliers_top"]["median"] / _rows_stat(
        rf[("stagea1_s5", "boltz2", "2k_30gd", "resfold_int4_int4")], "bond_outliers_top"
    )["median"]
    b2_4k_cut = off[("4k_10fd", "bioir_boltz2")]["bond_outliers_top"]["median"] / _rows_stat(
        rf[("stagea1_s5", "boltz2", "4k_10fd", "resfold_int4_int4")], "bond_outliers_top"
    )["median"]
    cut_lo, cut_hi = min(b2_2k_cut, b2_4k_cut), max(b2_2k_cut, b2_4k_cut)
    fs.footnote(
        fig,
        "Bars show n=5 medians with [min, max] whiskers on 2k_30gd and 4k_10fd, and n=1 on 8k_8vb4. Red X marks official/BioIR GPU OOM.",
        f"ResFold INT4 + INT4 matches BF16 offload TM-score across 2k to 8k while cutting Boltz-2 bond outliers {cut_lo:.1f}x to {cut_hi:.1f}x below BioIR Boltz-2.",
    )

    handles = [
        Patch(facecolor=BASELINE_STYLE["af3"]["color"], edgecolor="black", linewidth=1.3, label="Official AF3"),
        Patch(facecolor=BASELINE_STYLE["boltz2"]["color"], edgecolor="black", linewidth=1.3, label="Native Boltz-2"),
        Patch(facecolor=BASELINE_STYLE["bioir_boltz2"]["color"], edgecolor="black", linewidth=1.3, label="BioIR Boltz-2"),
        Patch(facecolor=ARM_STYLE["control_bf16"]["color"], edgecolor="black", linewidth=1.3, label="ResFold BF16 offload"),
        Patch(facecolor=ARM_STYLE["resfold_mxfp8_int4"]["color"], edgecolor="black", linewidth=1.3, label="ResFold MXFP8 + INT4"),
        Patch(facecolor=ARM_STYLE["resfold_int4_int4"]["color"], edgecolor="black", linewidth=1.3, label="ResFold INT4 + INT4"),
        Patch(facecolor=ARM_STYLE["resfold_int4_u2_only"]["color"], edgecolor="black", linewidth=1.3, label="ResFold INT4 + 2-bit"),
        Patch(facecolor=ARM_STYLE["resfold_mxfp8_head_mixed"]["color"], edgecolor="black", linewidth=1.3, label="ResFold MXFP8 + head-mixed"),
        Line2D([0], [0], marker="X", linestyle="None", color=fs.PALETTE["red_strong"], markersize=9.5, label="GPU OOM"),
        Line2D([0], [0], color="black", lw=1.4, marker="_", markersize=9, label="Whiskers: n=5 [min, max]"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.892), ncol=5, frameon=False, fontsize=10.1, columnspacing=1.0)
    fig.subplots_adjust(left=0.058, right=0.988, top=0.775, bottom=0.14, wspace=0.22, hspace=0.38)

    x = np.arange(len(INTERNAL_TARGETS), dtype=float)
    row_cfg = (
        ("af3", "AlphaFold 3", ("af3",), (0.72, 1.07), (0.68, 1.01), 5.5),
        ("boltz2", "Boltz-2", ("boltz2", "bioir_boltz2"), (0.58, 0.96), (0.58, 0.98), 960.0),
    )

    for r_idx, (model, m_name, base_keys, tm_ylim, lddt_ylim, bond_ymax) in enumerate(row_cfg):
        ax_tm, ax_ld, ax_bd = axes[r_idx]
        n_bars = len(base_keys) + 4
        bw = 0.145 if n_bars == 5 else 0.122
        offsets = (np.arange(n_bars) - 0.5 * (n_bars - 1)) * (bw + 0.010)

        for t_idx, (t_key, _) in enumerate(INTERNAL_TARGETS):
            # Official / BioIR baselines
            for b_idx, b_key in enumerate(base_keys):
                xp = x[t_idx] + offsets[b_idx]
                o = off[(t_key, b_key)]
                col = BASELINE_STYLE[b_key]["color"]
                if o["status"] == "fit":
                    for ax, field, y_off, fmt in (
                        (ax_tm, "tm_score", 0.008, "{:.3f}"),
                        (ax_ld, "lddt", 0.007, "{:.3f}"),
                        (ax_bd, "bond_outliers_top", bond_ymax * 0.02, "{:.0f}"),
                    ):
                        st = o[field]
                        med = st["median"]
                        lo, hi = _err(st)
                        ax.bar(xp, med, width=bw, facecolor=col, edgecolor="black", linewidth=1.2, zorder=3)
                        if lo > 0.0 or hi > 0.0:
                            ax.errorbar(xp, med, yerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.3, capsize=2.8, zorder=4)
                        if field == "bond_outliers_top":
                            ax.text(xp, st["max"] + y_off, fmt.format(med), ha="center", va="bottom", fontsize=8.4, fontweight="bold" if med >= 50 else "normal", color=fs.INK)
                elif o["status"] == "oom":
                    for ax, yl in ((ax_tm, tm_ylim), (ax_ld, lddt_ylim), (ax_bd, (0.0, bond_ymax))):
                        ym = yl[0] + 0.06 * (yl[1] - yl[0])
                        ax.scatter([xp], [ym], marker="X", s=70, color=fs.PALETTE["red_strong"], edgecolor="black", lw=0.7, zorder=5)

            # ResFold arms
            suite = _internal_acc_suite(t_key)
            for a_idx, arm in enumerate(_arms_for_internal(model, t_key), start=len(base_keys)):
                xp = x[t_idx] + offsets[a_idx]
                col = ARM_STYLE[arm]["color"]
                rows = rf[(suite, model, t_key, arm)]
                for ax, field, y_off, fmt in (
                    (ax_tm, "tm_score", 0.008, "{:.3f}"),
                    (ax_ld, "lddt", 0.007, "{:.3f}"),
                    (ax_bd, "bond_outliers_top", bond_ymax * 0.02, "{:.0f}"),
                ):
                    st = _rows_stat(rows, field)
                    med = st["median"]
                    lo, hi = _err(st)
                    ax.bar(xp, med, width=bw, facecolor=col, edgecolor="black", linewidth=1.2, zorder=3)
                    if lo > 0.0 or hi > 0.0:
                        ax.errorbar(xp, med, yerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.3, capsize=2.8, zorder=4)
                    if field == "bond_outliers_top":
                        ax.text(xp, st["max"] + y_off, fmt.format(med), ha="center", va="bottom", fontsize=8.4, color=fs.INK)

        for c_idx, (ax, ylabel, ttl, ylim) in enumerate((
            (ax_tm, "USalign TM-score", f"{m_name} — Global TM-score", tm_ylim),
            (ax_ld, "CA lDDT", f"{m_name} — Local CA lDDT", lddt_ylim),
            (ax_bd, "CCP4 bond outliers", f"{m_name} — Covalent bond outliers", (0.0, bond_ymax)),
        )):
            panel_letter = chr(ord("a") + r_idx * 3 + c_idx)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{k}\n({'n=1' if k == '8k_8vb4' else 'n=5'})" for k, _ in INTERNAL_TARGETS], fontsize=10.0)
            ax.set_xlim(-0.50, len(INTERNAL_TARGETS) - 0.50)
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            ax.set_title(f"({panel_letter}) {ttl}", pad=8, fontsize=12.4)
            fs.light_grid(ax, "y")

    return fs.save(fig, out_dir, stem)


def _draw_accuracy_external(
    rf_doc: dict[str, Any],
    rf: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    out_dir: Path,
) -> list[Path]:
    stem = "fig-resfold-pro6000-accuracy-external"
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.0))
    fs.header(
        fig,
        TITLES[stem],
        "fuse3 RTX PRO 6000 · 6 unseen FoldBench & CASP targets (495 to 4,592 tokens), n=5 seeds (180 runs) · CuTe",
    )
    af3_ext_dtms = [
        float(r["tm_score"]) - float(ctrl["tm_score"])
        for t_key, _ in EXTERNAL_TARGETS
        for r in rf[("ext_batcha", "af3", t_key, "resfold_int4_int4")]
        for ctrl in rf[("ext_batcha", "af3", t_key, "control_bf16")]
        if int(r["seed"]) == int(ctrl["seed"])
    ]
    b2_ext_dtms = [
        float(r["tm_score"]) - float(ctrl["tm_score"])
        for t_key, _ in EXTERNAL_TARGETS
        for r in rf[("ext_batcha", "boltz2", t_key, "resfold_int4_int4")]
        for ctrl in rf[("ext_batcha", "boltz2", t_key, "control_bf16")]
        if int(r["seed"]) == int(ctrl["seed"])
    ]
    max_8fef_cut = max(
        _rows_stat(rf[("ext_batcha", m, "n4592_8fef", "control_bf16")], "peak_allocated_gib")["median"]
        / _rows_stat(rf[("ext_batcha", m, "n4592_8fef", "resfold_int4_int4")], "peak_allocated_gib")["median"]
        for m in ("af3", "boltz2")
    )
    fs.footnote(
        fig,
        "Bars show n=5 seed medians with [min, max] whiskers across 3 arms (dual-GPU accuracy & VRAM sweep; no wall-time claims).",
        f"Across 30 pairs per model, INT4 + INT4 holds {statistics.median(af3_ext_dtms):+.4f} (AF3) and {statistics.median(b2_ext_dtms):+.4f} (Boltz-2) median dTM while cutting 8FEF peak VRAM up to {max_8fef_cut:.2f}x.",
    )

    ext_arms = ("control_bf16", "resfold_mxfp8_int4", "resfold_int4_int4")
    handles = [Patch(facecolor=ARM_STYLE[a]["color"], edgecolor="black", linewidth=1.3, label=f"ResFold {ARM_STYLE[a]['label']}") for a in ext_arms]
    handles.append(Line2D([0], [0], color="black", lw=1.4, marker="_", markersize=9, label="Whiskers: n=5 [min, max]"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.892), ncol=4, frameon=False, fontsize=11.0, columnspacing=1.4)
    fig.subplots_adjust(left=0.058, right=0.988, top=0.795, bottom=0.145, wspace=0.22, hspace=0.40)

    x = np.arange(len(EXTERNAL_TARGETS), dtype=float)
    bw = 0.25
    off3 = (np.arange(3) - 1.0) * (bw + 0.012)
    bw2 = 0.32
    off2 = (np.arange(2) - 0.5) * (bw2 + 0.02)

    for r_idx, (model, m_name) in enumerate((("af3", "AlphaFold 3"), ("boltz2", "Boltz-2"))):
        ax_tm, ax_dtm, ax_mem = axes[r_idx]
        dtm_min_all, dtm_max_all = -0.02, 0.02
        for t_idx, (t_key, _) in enumerate(EXTERNAL_TARGETS):
            for a_idx, arm in enumerate(ext_arms):
                rows = rf[("ext_batcha", model, t_key, arm)]
                col = ARM_STYLE[arm]["color"]
                xp = x[t_idx] + off3[a_idx]

                # (a)/(d) TM-score
                tm_st = _rows_stat(rows, "tm_score")
                lo, hi = _err(tm_st)
                ax_tm.bar(xp, tm_st["median"], width=bw, facecolor=col, edgecolor="black", linewidth=1.2, zorder=3)
                ax_tm.errorbar(xp, tm_st["median"], yerr=[[lo], [hi]], fmt="none", ecolor="black", elinewidth=1.3, capsize=2.8, zorder=4)

                # (c)/(f) Peak allocated VRAM
                mem_st = _rows_stat(rows, "peak_allocated_gib")
                ax_mem.bar(xp, mem_st["median"], width=bw, facecolor=col, edgecolor="black", linewidth=1.2, zorder=3)
                if t_key == "n4592_8fef" and arm != "resfold_mxfp8_int4":
                    ax_mem.text(xp, mem_st["median"] + 0.6, f"{mem_st['median']:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold" if arm == "resfold_int4_int4" else "normal", color=fs.INK)

            # (b)/(e) Paired dTM vs BF16 offload (compressed arms)
            for c_a_idx, arm in enumerate(("resfold_mxfp8_int4", "resfold_int4_int4")):
                dtm_st = _paired_dtm(rf, "ext_batcha", model, t_key, arm)
                dtm_min_all = min(dtm_min_all, dtm_st["min"])
                dtm_max_all = max(dtm_max_all, dtm_st["max"])
                col = ARM_STYLE[arm]["color"]
                xp = x[t_idx] + off2[c_a_idx]
                lo, hi = _err(dtm_st)
                ax_dtm.errorbar(
                    [xp],
                    [dtm_st["median"]],
                    yerr=[[lo], [hi]],
                    fmt="o",
                    markersize=7.0,
                    markerfacecolor=col,
                    markeredgecolor="black",
                    markeredgewidth=1.1,
                    ecolor=col,
                    elinewidth=1.6,
                    capsize=3.2,
                    zorder=4,
                )

        # VRAM cut callout placed in open space to the left of 8FEF
        ctrl_8fef = _rows_stat(rf[("ext_batcha", model, "n4592_8fef", "control_bf16")], "peak_allocated_gib")["median"]
        i4_8fef = _rows_stat(rf[("ext_batcha", model, "n4592_8fef", "resfold_int4_int4")], "peak_allocated_gib")["median"]
        ax_mem.annotate(
            f"{ctrl_8fef / i4_8fef:.2f}× cut\n(8FEF)",
            xy=(x[-1] + off3[2], i4_8fef + 3.0),
            xytext=(x[-2] - 1.15, ctrl_8fef * 0.86),
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=ARM_STYLE["resfold_int4_int4"]["color"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": ARM_STYLE["resfold_int4_int4"]["color"], "lw": 0.9, "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": ARM_STYLE["resfold_int4_int4"]["color"], "lw": 1.3, "connectionstyle": "arc3,rad=-0.15"},
            zorder=6,
        )

        ax_dtm.axhline(0.0, color=fs.PALETTE["dark"], ls="--", lw=1.4, zorder=2)
        dtm_pad = 0.14 * (dtm_max_all - dtm_min_all)
        dtm_ylim = (dtm_min_all - dtm_pad, dtm_max_all + dtm_pad)

        for c_idx, (ax, ylabel, ttl, ylim) in enumerate((
            (ax_tm, "USalign TM-score", f"{m_name} — Global TM-score (n=5)", (0.40, 1.07)),
            (ax_dtm, "Paired dTM vs. BF16 offload", f"{m_name} — Paired dTM (n=5 med, range)", dtm_ylim),
            (ax_mem, "Peak allocated VRAM (GiB)", f"{m_name} — Peak GPU VRAM (n=5)", (0.0, 33.5)),
        )):
            panel_letter = chr(ord("a") + r_idx * 3 + c_idx)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in EXTERNAL_TARGETS], fontsize=9.2)
            ax.set_xlim(-0.52, len(EXTERNAL_TARGETS) - 0.48)
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            ax.set_title(f"({panel_letter}) {ttl}", pad=8, fontsize=12.4)
            fs.light_grid(ax, "y")

    return fs.save(fig, out_dir, stem)


def draw(rf_doc: dict[str, Any], off_doc: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render all five ResFold RTX PRO 6000 four-metric figures."""
    fs.apply()
    rf = _index_resfold(rf_doc)
    off = _index_official(off_doc)
    _print_audited_summary(rf_doc, rf, off)
    written: list[Path] = []
    written.extend(_draw_memory(rf_doc, rf, off, out_dir))
    written.extend(_draw_time(rf_doc, rf, off, out_dir))
    written.extend(_draw_comm(rf_doc, rf, out_dir))
    written.extend(_draw_accuracy_internal(rf_doc, rf, off, out_dir))
    written.extend(_draw_accuracy_external(rf_doc, rf, out_dir))
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot unified ResFold RTX PRO 6000 four-metric figures.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to unified resfold_pro6000.json.")
    p.add_argument("--official-data", type=Path, default=DEFAULT_OFFICIAL, help="Path to official_baselines_pro6000.json.")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to write PNG and PDF outputs.")
    args = p.parse_args(argv)
    rf_doc = load_json(args.data)
    off_doc = load_json(args.official_data)
    draw(rf_doc, off_doc, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
