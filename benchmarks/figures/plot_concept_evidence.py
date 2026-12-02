"""Plot Gate 42 and Gate 58 concept-evidence figures for Section 1.1 and Sections 3.1-3.2.

Reads the five audited Gate 42A/42B and Gate 58 JSON files under ``--data-root`` (default
``autoresearch/``) and writes two 300 dpi PNG + header-free PDF pairs into ``--out-dir``
(default ``autoresearch/figures/``) using the shared ``figstyle.py`` house style:
1. ``fig-gate42-outlier-smoothquant-fail``: Sparse outlier isolation on AF3 L1/starting and
   SmoothQuant/SmoothV/Hadamard p999 error multiples across all 6 real AF3 cells.
2. ``fig-gate58-adaptive-screening-refutations``: Level-3 adaptive diffusion pruning on L1 &
   7NU0 (58-B3), causal trunk ``delta_z`` noise-floor refutation (58-B1), and trunk spatial
   partial ``Z_lo`` refutation on L1 (58-B2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "autoresearch"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "figures"

GATE42A_REL = Path("gate42-pair-outlier/gate42_gateA_outliers_26449.json")
GATE42B_REL = Path("gate42-pair-outlier/gate42b_scaling_26452.json")
GATE58A2B3_REL = Path("gate58-motivation-adaptive/gate58a2b3_diff_28837.json")
GATE58B1_REL = Path("gate58-motivation-adaptive/gate58b1_trunk_28839.json")
GATE58B2_REL = Path("gate58-motivation-adaptive/gate58b2_trunk_28840.json")

STEM_GATE42_FAIL = "fig-gate42-outlier-smoothquant-fail"
STEM_GATE58_ADAPTIVE = "fig-gate58-adaptive-screening-refutations"

TITLE_GATE42_FAIL = "LLM outlier methods fail on 2D pairs"
TITLE_GATE58_ADAPTIVE = "Adaptive diffusion pruning and trunk refutations"

# Fixed series colors drawn exclusively from fs.PALETTE.
COLOR_PRIMARY = fs.PALETTE["blue_main"]
COLOR_SECONDARY = fs.PALETTE["blue_secondary"]
COLOR_GREEN = fs.PALETTE["green_4"]
COLOR_TEAL = fs.PALETTE["teal"]
COLOR_RED = fs.PALETTE["red_strong"]
COLOR_RED_TINT = fs.PALETTE["red_1"]
COLOR_ORANGE = fs.PALETTE["orange"]
COLOR_PURPLE = fs.PALETTE["purple"]
COLOR_GRAY = fs.PALETTE["gray"]
COLOR_DARK = fs.PALETTE["dark"]
COLOR_INK = fs.PALETTE["ink"]
COLOR_HIGHLIGHT = fs.PALETTE["highlight"]
COLOR_NEUTRAL = fs.PALETTE["neutral"]

CELL_SPEC = (
    ("L1/starting", "L1/s"),
    ("L1/ending", "L1/e"),
    ("9RVY/starting", "9RVY/s"),
    ("9RVY/ending", "9RVY/e"),
    ("9GK2/starting", "9GK2/s"),
    ("9GK2/ending", "9GK2/e"),
)

ORACLE_SUFFIXES = ("005pm", "010pm", "020pm", "050pm", "100pm")

B2_ARM_ORDER = (
    "control_bf16",
    "spatial_res_only_matched",
    "spatial_rand_matched",
    "spatial_dgram12_only",
    "spatial_dgram12_union_res",
    "spatial_mag_matched",
    "unified_trunk_temp_spatial",
)


def load_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _short_gpu_name(raw: str) -> str:
    """Compact an NVIDIA device string to a concise display name."""
    name = raw.strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    for suffix in (" Server Edition",):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name


def _short_bus(raw: str) -> str:
    """Trim leading PCI domain prefix (00000000:) when present."""
    bus = raw.strip()
    if bus.startswith("00000000:"):
        return bus[len("00000000:"):]
    return bus


def _require_matching_gpu(*docs: tuple[str, dict]) -> str:
    names = {tag: _short_gpu_name(str(doc["gpu_name"])) for tag, doc in docs}
    unique = set(names.values())
    if len(unique) != 1:
        detail = ", ".join(f"{tag}={gpu}" for tag, gpu in names.items())
        raise ValueError(f"GPU mismatch across JSONs: {detail}")
    return next(iter(unique))


def _index_cells(doc: dict, label: str) -> dict[str, dict]:
    cells = doc.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError(f"{label} missing non-empty 'cells' list")
    by_name = {str(c["cell"]): c for c in cells}
    missing = [name for name, _ in CELL_SPEC if name not in by_name]
    if missing:
        raise ValueError(f"{label} missing required AF3 cells: {missing}")
    return by_name


def extract_gate42_fail(g42a: dict, g42b: dict) -> dict:
    """Extract Gate 42A sparse-isolation curves (L1/starting), bias anatomy, and Gate 42B scaling bars."""
    gpu_name = _require_matching_gpu(("42A", g42a), ("42B", g42b))
    cells_a = _index_cells(g42a, "Gate 42A")
    cells_b = _index_cells(g42b, "Gate 42B")

    # Token counts per target verified consistent across starting/ending and 42A/42B.
    target_tokens: dict[str, int] = {}
    for cell_name, _ in CELL_SPEC:
        n_a = int(cells_a[cell_name]["shape"]["valid_tokens"])
        n_b = int(cells_b[cell_name]["shape"]["valid_tokens"])
        if n_a != n_b or n_a <= 0:
            raise ValueError(f"valid_tokens mismatch for {cell_name}: 42A={n_a}, 42B={n_b}")
        target = cell_name.split("/")[0]
        if target in target_tokens and target_tokens[target] != n_a:
            raise ValueError(f"inconsistent valid_tokens for {target}: {target_tokens[target]} vs {n_a}")
        target_tokens[target] = n_a

    # 6-cell bias distribution anatomy.
    kurtoses: list[float] = []
    max_over_p99s: list[float] = []
    range_maxs: list[float] = []
    for cell_name, _ in CELL_SPEC:
        b_anat = cells_a[cell_name]["anatomy"]["bias"]
        kurtoses.append(float(b_anat["kurtosis"]))
        max_over_p99s.append(float(b_anat["max_over_p99"]))
        range_maxs.append(float(b_anat["group_1x32_range_max"]))

    # Panel (a): L1/starting sparse isolation curves.
    l1s = cells_a["L1/starting"]
    bias_arms = l1s["bias_arms"]
    bias_curves: dict[str, list[dict]] = {}
    for fmt in ("nvfp4_1x16", "mxfp8_1x32", "fp8_e4m3_1x32"):
        keys = [fmt] + [f"{fmt}__oracle_err_{suf}" for suf in ORACLE_SUFFIXES]
        missing_keys = [k for k in keys if k not in bias_arms]
        if missing_keys:
            raise ValueError(f"L1/starting bias_arms missing keys for {fmt}: {missing_keys}")
        pts = []
        for k in keys:
            row = bias_arms[k]
            ratio = float(row["p999_ratio"])
            frac_pct = float(row["residual_frac"]) * 100.0
            if ratio <= 0.0 or frac_pct < 0.0:
                raise ValueError(f"invalid bias_arms point {k}: frac_pct={frac_pct}, p999_ratio={ratio}")
            pts.append({"key": k, "frac_pct": frac_pct, "ratio": ratio})
        bias_curves[fmt] = pts

    # L1/starting NVFP4 linear k128 (both_res median_ratio vs bf16_op).
    proj_arms = l1s["projection_k128"]["arms"]
    lin_spec = (
        ("nvfp4_1x16", 0.0),
        ("nvfp4_1x16_both_res02_abs", 2.0),
        ("nvfp4_1x16_both_res05_abs", 5.0),
    )
    linear_k128: list[dict] = []
    for key, frac_pct in lin_spec:
        if key not in proj_arms:
            raise ValueError(f"L1/starting projection_k128 missing arm {key!r}")
        ratio = float(proj_arms[key]["vs_bf16_op_med"])
        if ratio <= 0.0:
            raise ValueError(f"non-positive linear k128 ratio for {key}: {ratio}")
        linear_k128.append({"key": key, "frac_pct": frac_pct, "ratio": ratio})

    # Panel (b): Gate 42B SmoothQuant + Hadamard / n-axis SmoothV p999_ratio across all 6 cells.
    scaling_rows: list[dict] = []
    for cell_name, short_label in CELL_SPEC:
        cb = cells_b[cell_name]
        qk = cb["qk_arms"]
        pv = cb["pv_arms"]
        req_qk = ("qk_mxfp8_kmean_smooth_had", "qk_nvfp4_kmean_smooth_had")
        req_pv = ("pv_mxfp8_naxis_smoothv", "pv_bf16p_nvfp4v_naxis_smoothv")
        for k in req_qk:
            if k not in qk:
                raise ValueError(f"Gate 42B {cell_name} qk_arms missing {k!r}")
        for k in req_pv:
            if k not in pv:
                raise ValueError(f"Gate 42B {cell_name} pv_arms missing {k!r}")
        vals = {
            "qk_mxfp8": float(qk["qk_mxfp8_kmean_smooth_had"]["p999_ratio"]),
            "pv_mxfp8": float(pv["pv_mxfp8_naxis_smoothv"]["p999_ratio"]),
            "qk_nvfp4": float(qk["qk_nvfp4_kmean_smooth_had"]["p999_ratio"]),
            "pv_nvfp4": float(pv["pv_bf16p_nvfp4v_naxis_smoothv"]["p999_ratio"]),
        }
        if any(v <= 0.0 for v in vals.values()):
            raise ValueError(f"non-positive Gate 42B p999_ratio in {cell_name}: {vals}")
        scaling_rows.append({"cell": cell_name, "short": short_label, **vals})

    all_b_vals = [
        r[series] for r in scaling_rows for series in ("qk_mxfp8", "pv_mxfp8", "qk_nvfp4", "pv_nvfp4")
    ]
    series_ranges = {
        s: (min(r[s] for r in scaling_rows), max(r[s] for r in scaling_rows))
        for s in ("qk_mxfp8", "pv_mxfp8", "qk_nvfp4", "pv_nvfp4")
    }

    bus_42a = _short_bus(str(g42a.get("sf_card_bus") or "")) or "bus unset"
    bus_42b = _short_bus(str(g42b.get("sf_card_bus") or "")) or "bus unset"

    return {
        "gpu_name": gpu_name,
        "bus_42a": bus_42a,
        "bus_42b": bus_42b,
        "target_tokens": target_tokens,
        "anatomy": {
            "kurtosis_min": min(kurtoses),
            "kurtosis_max": max(kurtoses),
            "max_over_p99_min": min(max_over_p99s),
            "max_over_p99_max": max(max_over_p99s),
            "range_max_min": min(range_maxs),
            "range_max_max": max(range_maxs),
        },
        "bias_curves": bias_curves,
        "linear_k128": linear_k128,
        "scaling_rows": scaling_rows,
        "series_ranges": series_ranges,
        "global_min_ratio": min(all_b_vals),
        "global_max_ratio": max(all_b_vals),
    }


def _extract_b1_delta_trace(arm_doc: dict, label: str) -> dict:
    ts = arm_doc.get("trunk_stats")
    if not isinstance(ts, dict) or not ts.get("passes"):
        raise ValueError(f"{label} missing trunk_stats.passes")
    passes = ts["passes"]
    xs: list[int] = []
    dz: list[float] = []
    ef: list[bool] = []
    rhos: list[float] = []
    floor_vals: list[float] = []
    for p in passes:
        p_idx = int(p["pass"])
        if p_idx == 0:
            continue
        val = p.get("delta_z")
        if val is None:
            raise ValueError(f"{label} pass {p_idx} missing delta_z")
        xs.append(p_idx)
        dz.append(float(val))
        ef.append(bool(p["ef_active"]))
        if p.get("rho_prev") is not None:
            rhos.append(float(p["rho_prev"]))
        if 2 <= p_idx <= 6:
            floor_vals.append(float(val))
    if xs != list(range(1, 11)):
        raise ValueError(f"{label} expected passes 1..10, got {xs}")
    return {
        "passes": xs,
        "delta_z": dz,
        "ef_active": ef,
        "r_on_effective": int(ts["r_on_effective"]),
        "trigger_reason": str(ts["trigger_reason"]),
        "rho_min": min(rhos) if rhos else None,
        "floor_min": min(floor_vals),
        "floor_max": max(floor_vals),
    }


def extract_gate58_adaptive(g58a2b3: dict, g58b1: dict, g58b2: dict) -> dict:
    """Extract Gate 58-B3 diffusion pruning, 58-B1 causal delta_z floor, and 58-B2 trunk spatial refutation."""
    gpu_name = _require_matching_gpu(("58-A2B3", g58a2b3), ("58-B1", g58b1), ("58-B2", g58b2))

    # Verify matched run metadata across all three Gate 58 files.
    for field in ("sf_card_bus", "matmul_precision", "seed", "num_samples", "num_recycles", "num_steps"):
        vals = {g58a2b3[field], g58b1[field], g58b2[field]}
        if len(vals) != 1:
            raise ValueError(f"metadata mismatch for {field!r} across Gate 58 JSONs: {vals}")

    # Panel (a): 58-B3 diffusion pruning on L1 & 7NU0.
    l1_b3 = g58a2b3["targets"]["L1"]["b3_arms"]
    n7_b3 = g58a2b3["targets"]["7NU0"]["b3_arms"]
    for req in ("control_bf16", "l_u2max_all200_nores", "u2max_3d_r12_t16_base", "u2max_3d_res_keep50", "u2max_3d_res_keep35"):
        if req not in l1_b3:
            raise ValueError(f"58-B3 L1 missing arm {req!r}")
    for req in (
        "control_bf16",
        "l_u2max_all200_nores",
        "u2max_3d_r12_t16_base",
        "u2max_3d_res_keep50",
        "u2max_3d_res_keep35",
        "u2max_3d_res_keep25",
        "u2max_3d_perblock_keep35",
    ):
        if req not in n7_b3:
            raise ValueError(f"58-B3 7NU0 missing arm {req!r}")

    l1_ctrl_lddt = float(l1_b3["control_bf16"]["mean_lddt"])
    n7_ctrl_lddt = float(n7_b3["control_bf16"]["mean_lddt"])

    def _b3_point(arm_map: dict, key: str, label: str, ctrl_lddt: float) -> dict:
        row = arm_map[key]
        tel = row["telemetry"]
        geom = row.get("geometry")
        return {
            "key": key,
            "label": label,
            "pcie_pct": float(tel["eff_pcie_vs_bf16_pct"]),
            "mean_lddt": float(row["mean_lddt"]),
            "d_mean_lddt": float(row["mean_lddt"]) - ctrl_lddt,
            "bond_outliers": None if geom is None else int(geom["max_bond_outliers"]),
            "angle_outliers": None if geom is None else int(geom["max_angle_outliers"]),
            "samples_lddt": [float(s["lddt"]) for s in row["samples"]],
        }

    l1_active = [
        _b3_point(l1_b3, "u2max_3d_res_keep35", "keep35", l1_ctrl_lddt),
        _b3_point(l1_b3, "u2max_3d_res_keep50", "keep50", l1_ctrl_lddt),
        _b3_point(l1_b3, "u2max_3d_r12_t16_base", "base", l1_ctrl_lddt),
    ]
    l1_nores = _b3_point(l1_b3, "l_u2max_all200_nores", "nores", l1_ctrl_lddt)
    l1_base_pcie = l1_active[2]["pcie_pct"]
    l1_keep50_cut_x = l1_base_pcie / l1_active[1]["pcie_pct"]
    l1_keep35_cut_x = l1_base_pcie / l1_active[0]["pcie_pct"]

    n7_active = [
        _b3_point(n7_b3, "u2max_3d_res_keep25", "keep25", n7_ctrl_lddt),
        _b3_point(n7_b3, "u2max_3d_res_keep35", "keep35", n7_ctrl_lddt),
        _b3_point(n7_b3, "u2max_3d_res_keep50", "keep50", n7_ctrl_lddt),
        _b3_point(n7_b3, "u2max_3d_r12_t16_base", "base", n7_ctrl_lddt),
    ]
    n7_perblock = _b3_point(n7_b3, "u2max_3d_perblock_keep35", "perblock_keep35", n7_ctrl_lddt)
    n7_nores = _b3_point(n7_b3, "l_u2max_all200_nores", "nores", n7_ctrl_lddt)
    n7_k35 = n7_active[1]
    if len(n7_perblock["samples_lddt"]) < 5 or len(n7_k35["samples_lddt"]) < 5:
        raise ValueError("7NU0 58-B3 arms expected at least 5 samples")
    n7_perblock_gain_mean = n7_perblock["mean_lddt"] - n7_k35["mean_lddt"]
    n7_perblock_gain_s4 = n7_perblock["samples_lddt"][4] - n7_k35["samples_lddt"][4]

    # Panel (b): 58-B1 causal delta_z traces on L1 & 7NU0.
    b1_l1 = g58b1["targets"]["L1"]["arms"]
    b1_n7 = g58b1["targets"]["7NU0"]["arms"]
    for tname, amap in (("L1", b1_l1), ("7NU0", b1_n7)):
        for req in ("temp_adaptive_delta", "temp_ron4"):
            if req not in amap:
                raise ValueError(f"58-B1 {tname} missing arm {req!r}")
    b1_traces = {
        "L1_adaptive": _extract_b1_delta_trace(b1_l1["temp_adaptive_delta"], "58-B1 L1 temp_adaptive_delta"),
        "L1_ron4": _extract_b1_delta_trace(b1_l1["temp_ron4"], "58-B1 L1 temp_ron4"),
        "7NU0_adaptive": _extract_b1_delta_trace(b1_n7["temp_adaptive_delta"], "58-B1 7NU0 temp_adaptive_delta"),
        "7NU0_ron4": _extract_b1_delta_trace(b1_n7["temp_ron4"], "58-B1 7NU0 temp_ron4"),
    }

    # Panel (c): 58-B2 trunk spatial Z_lo refutation on L1 (+ neg_mxfp8_all11_no_ef from 58-B1).
    b2_l1 = g58b2["targets"]["L1"]["arms"]
    missing_b2 = [a for a in B2_ARM_ORDER if a not in b2_l1]
    if missing_b2:
        raise ValueError(f"58-B2 L1 missing arms: {missing_b2}")
    if "neg_mxfp8_all11_no_ef" not in b1_l1:
        raise ValueError("58-B1 L1 missing arm 'neg_mxfp8_all11_no_ef'")

    # Cross-check matched L1 control_bf16 between 58-B1 and 58-B2.
    if "control_bf16" in b1_l1:
        c1_tm = float(b1_l1["control_bf16"]["mean_tm_score"])
        c2_tm = float(b2_l1["control_bf16"]["mean_tm_score"])
        if abs(c1_tm - c2_tm) > 1e-6:
            raise ValueError(f"L1 control_bf16 mean_tm_score mismatch: 58-B1={c1_tm}, 58-B2={c2_tm}")

    b2_points: dict[str, dict] = {}
    for arm in B2_ARM_ORDER:
        row = b2_l1[arm]
        geom = row.get("geometry") or {}
        pt = {
            "arm": arm,
            "mean_tm": float(row["mean_tm_score"]),
            "rank_conf": float(row["top_ranking_score"]),
            "bond_outliers": int(geom.get("max_bond_outliers", 0)),
            "angle_outliers": int(geom.get("max_angle_outliers", 0)),
        }
        if arm == "unified_trunk_temp_spatial":
            ts = row.get("trunk_stats") or {}
            pt["r_on_effective"] = int(ts["r_on_effective"])
            pt["trigger_reason"] = str(ts["trigger_reason"])
        b2_points[arm] = pt

    neg_row = b1_l1["neg_mxfp8_all11_no_ef"]
    neg_geom = neg_row.get("geometry") or {}
    b2_points["neg_mxfp8_all11_no_ef"] = {
        "arm": "neg_mxfp8_all11_no_ef",
        "mean_tm": float(neg_row["mean_tm_score"]),
        "rank_conf": float(neg_row["top_ranking_score"]),
        "bond_outliers": int(neg_geom.get("max_bond_outliers", 0)),
        "angle_outliers": int(neg_geom.get("max_angle_outliers", 0)),
    }

    return {
        "gpu_name": gpu_name,
        "card_bus": _short_bus(str(g58a2b3["sf_card_bus"])),
        "matmul_precision": str(g58a2b3["matmul_precision"]),
        "seed": int(g58a2b3["seed"]),
        "samples": int(g58a2b3["num_samples"]),
        "passes": int(g58a2b3["num_recycles"]) + 1,
        "steps": int(g58a2b3["num_steps"]),
        "b3": {
            "l1_ctrl_lddt": l1_ctrl_lddt,
            "l1_active": l1_active,
            "l1_nores": l1_nores,
            "l1_keep50_cut_x": l1_keep50_cut_x,
            "l1_keep35_cut_x": l1_keep35_cut_x,
            "n7_ctrl_lddt": n7_ctrl_lddt,
            "n7_active": n7_active,
            "n7_perblock": n7_perblock,
            "n7_nores": n7_nores,
            "n7_perblock_gain_mean": n7_perblock_gain_mean,
            "n7_perblock_gain_s4": n7_perblock_gain_s4,
            "n7_geom_skipped": n7_b3["control_bf16"].get("geometry") is None,
        },
        "b1_traces": b1_traces,
        "b2_points": b2_points,
    }


def _format_log_x_ticks(ax, ticks: list[float], labels: list[str]) -> None:
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _format_log_y_ticks(ax, ticks: list[float], labels: list[str]) -> None:
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(labels))
    ax.yaxis.set_minor_formatter(NullFormatter())


def draw_gate42_fail(data: dict, out_dir: Path) -> list[Path]:
    """Figure 1: Gate 42A sparse outlier isolation + Gate 42B SmoothQuant/SmoothV failure."""
    fig, (ax_iso, ax_sq) = plt.subplots(1, 2, figsize=(13.6, 5.5))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.068, right=0.985, top=1 - 1.32 / height, bottom=0.145, wspace=0.20)

    tt = data["target_tokens"]
    bus_note = f"42A {data['bus_42a']}, 42B {data['bus_42b']}"
    subtitle = fs.settings(
        f"{data['gpu_name']} (fuse3, {bus_note}, NVIDIA_TF32_OVERRIDE=0)",
        None,
        None,
        None,
        f"AF3 L1 ({tt['L1']:,}), 9RVY ({tt['9RVY']:,}), 9GK2 ({tt['9GK2']:,}), start/end; measured",
    )
    fs.header(fig, TITLE_GATE42_FAIL, subtitle)

    # Panel (a): Sparse outlier isolation curves on L1/starting.
    curve_defs = (
        ("nvfp4_1x16", "NVFP4 (1\u00d716) pair bias (p999)", COLOR_RED, "-", "o", 2.6, 7.2),
        ("mxfp8_1x32", "MXFP8 (1\u00d732) pair bias (p999)", COLOR_PRIMARY, "-", "^", 2.5, 7.4),
        ("fp8_e4m3_1x32", "FP8 E4M3 (1\u00d732) pair bias (p999)", COLOR_TEAL, "-.", "D", 2.3, 6.4),
    )

    print(f"[{STEM_GATE42_FAIL}] Panel (a) sparse outlier isolation (L1/starting):")
    ax_iso.axhline(1.0, color=COLOR_DARK, linestyle="--", linewidth=1.6, zorder=2)

    for fmt, label, color, ls, marker, lw, ms in curve_defs:
        pts = data["bias_curves"][fmt]
        xs = [p["frac_pct"] for p in pts]
        ys = [p["ratio"] for p in pts]
        print(
            f"  {label:34s}: "
            + ", ".join(f"{p['frac_pct']:.2f}%={p['ratio']:.3f}x" for p in pts)
        )
        ax_iso.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=ms,
            markeredgecolor="black",
            markeredgewidth=0.85,
            label=label,
            zorder=4,
        )

    lin_pts = data["linear_k128"]
    lin_xs = [p["frac_pct"] for p in lin_pts]
    lin_ys = [p["ratio"] for p in lin_pts]
    print(
        "  NVFP4 linear k128 (median)        : "
        + ", ".join(f"{p['frac_pct']:.1f}%={p['ratio']:.3f}x" for p in lin_pts)
    )
    ax_iso.plot(
        lin_xs,
        lin_ys,
        color=COLOR_ORANGE,
        linestyle="--",
        marker="s",
        linewidth=2.5,
        markersize=7.0,
        markeredgecolor="black",
        markeredgewidth=0.85,
        label="NVFP4 linear k128 (both res., median)",
        zorder=4,
    )

    # Concise endpoint tags at the right end of each curve.
    nv_end = data["bias_curves"]["nvfp4_1x16"][-1]
    mx_end = data["bias_curves"]["mxfp8_1x32"][-1]
    fp_end = data["bias_curves"]["fp8_e4m3_1x32"][-1]
    ln_end = lin_pts[-1]
    ax_iso.text(
        nv_end["frac_pct"] + 0.22,
        nv_end["ratio"] * 1.02,
        f"{nv_end['ratio']:.1f}\u00d7",
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_RED,
        ha="left",
        va="center",
    )
    ax_iso.text(
        ln_end["frac_pct"] + 0.24,
        ln_end["ratio"] * 1.00,
        f"{ln_end['ratio']:.1f}\u00d7 (med.)",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_ORANGE,
        ha="left",
        va="center",
    )
    ax_iso.text(
        mx_end["frac_pct"] + 0.22,
        mx_end["ratio"] * 1.12,
        f"{mx_end['ratio']:.1f}\u00d7",
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_PRIMARY,
        ha="left",
        va="center",
    )
    ax_iso.text(
        fp_end["frac_pct"] + 0.22,
        fp_end["ratio"] * 0.88,
        f"{fp_end['ratio']:.1f}\u00d7",
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_TEAL,
        ha="left",
        va="center",
    )

    ax_iso.text(
        11.2,
        1.07,
        "1\u00d7 BF16",
        fontsize=9.8,
        fontweight="bold",
        color=COLOR_DARK,
        ha="right",
        va="bottom",
    )

    # Frameless bias distribution anatomy box inside Panel (a) lower whitespace.
    an = data["anatomy"]
    print(
        f"  Bias anatomy (6 cells): kurtosis={an['kurtosis_min']:.2f}-{an['kurtosis_max']:.2f}, "
        f"max/p99={an['max_over_p99_min']:.2f}-{an['max_over_p99_max']:.2f}, "
        f"1x32_range_max={an['range_max_min']:.1f}-{an['range_max_max']:.1f}"
    )
    anat_text = (
        "2D pair bias anatomy (all 6 AF3 cells):\n"
        f"kurtosis = {an['kurtosis_min']:.2f}\u2013{an['kurtosis_max']:.2f}, "
        f"max/p99 = {an['max_over_p99_min']:.2f}\u2013{an['max_over_p99_max']:.2f}\n"
        f"1\u00d732 group range max = {an['range_max_min']:.1f}\u2013{an['range_max_max']:.1f} "
        "(broad flat-tailed, no 1% spike)"
    )
    ax_iso.text(
        0.15,
        2.65,
        anat_text,
        fontsize=9.3,
        color=COLOR_INK,
        ha="left",
        va="center",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.28), "edgecolor": "none", "pad": 4.2},
        zorder=5,
    )

    ax_iso.set_yscale("log")
    ax_iso.set_xlim(-0.45, 11.45)
    ax_iso.set_ylim(0.62, 235.0)
    ax_iso.set_xticks([0, 2, 4, 6, 8, 10])
    _format_log_y_ticks(ax_iso, [1, 2, 5, 10, 20, 50, 100], ["1\u00d7", "2\u00d7", "5\u00d7", "10\u00d7", "20\u00d7", "50\u00d7", "100\u00d7"])
    ax_iso.set_xlabel("Isolated top-error / magnitude fraction (%)", fontsize=12.6)
    ax_iso.set_ylabel("Error multiple vs. BF16 (\u00d7, log scale)", fontsize=12.6)
    ax_iso.set_title("(a) Sparse outlier isolation barely cuts 2D error (L1/starting)", loc="left", pad=9, fontsize=12.6)
    fs.light_grid(ax_iso, axis="y")

    iso_handles = [
        Line2D([0], [0], color=COLOR_RED, ls="-", marker="o", lw=2.5, ms=6.8, mec="black", mew=0.8, label="NVFP4 (1\u00d716) bias (p999)"),
        Line2D([0], [0], color=COLOR_ORANGE, ls="--", marker="s", lw=2.4, ms=6.6, mec="black", mew=0.8, label="NVFP4 linear k128 (median)"),
        Line2D([0], [0], color=COLOR_PRIMARY, ls="-", marker="^", lw=2.4, ms=7.0, mec="black", mew=0.8, label="MXFP8 (1\u00d732) bias (p999)"),
        Line2D([0], [0], color=COLOR_TEAL, ls="-.", marker="D", lw=2.2, ms=6.2, mec="black", mew=0.8, label="FP8 E4M3 (1\u00d732) bias (p999)"),
    ]
    ax_iso.legend(
        handles=iso_handles,
        loc="upper left",
        ncol=2,
        fontsize=8.9,
        columnspacing=0.85,
        handlelength=1.8,
        handletextpad=0.45,
        labelspacing=0.28,
        borderaxespad=0.2,
    )

    # Panel (b): Grouped bars for Gate 42B SmoothQuant + Hadamard / n-axis SmoothV.
    rows_b = data["scaling_rows"]
    sr = data["series_ranges"]
    x_pos = np.arange(len(rows_b), dtype=float)
    w = 0.195

    bar_spec = (
        ("qk_mxfp8", -1.5 * w, COLOR_PRIMARY, "", f"QK MXFP8 (SmoothQuant+Had, {sr['qk_mxfp8'][0]:.1f}\u2013{sr['qk_mxfp8'][1]:.1f}\u00d7)"),
        ("pv_mxfp8", -0.5 * w, fs.tint(COLOR_TEAL, 0.80), "///", f"PV MXFP8 (n-axis SmoothV, {sr['pv_mxfp8'][0]:.1f}\u2013{sr['pv_mxfp8'][1]:.1f}\u00d7)"),
        ("qk_nvfp4", 0.5 * w, COLOR_RED, "", f"QK NVFP4 (SmoothQuant+Had, {sr['qk_nvfp4'][0]:.1f}\u2013{sr['qk_nvfp4'][1]:.1f}\u00d7)"),
        ("pv_nvfp4", 1.5 * w, fs.tint(COLOR_ORANGE, 0.85), "///", f"PV BF16\u00d7NVFP4 (n-axis SmoothV, {sr['pv_nvfp4'][0]:.1f}\u2013{sr['pv_nvfp4'][1]:.1f}\u00d7)"),
    )

    print(
        f"[{STEM_GATE42_FAIL}] Panel (b) SmoothQuant/SmoothV p999_ratio "
        f"(overall range {data['global_min_ratio']:.2f}x-{data['global_max_ratio']:.2f}x):"
    )
    for r in rows_b:
        print(
            f"  {r['cell']:14s}: qk_mxfp8={r['qk_mxfp8']:.3f}x, pv_mxfp8={r['pv_mxfp8']:.3f}x, "
            f"qk_nvfp4={r['qk_nvfp4']:.3f}x, pv_nvfp4={r['pv_nvfp4']:.3f}x"
        )

    ax_sq.axhline(1.0, color=COLOR_DARK, linestyle="--", linewidth=1.6, zorder=2)
    for div_x in (1.5, 3.5):
        ax_sq.axvline(div_x, color=COLOR_NEUTRAL, linestyle=":", linewidth=1.1, zorder=1)

    bar_handles: list[Patch] = []
    for key, offset, color, hatch, label in bar_spec:
        # Rise cleanly from the 1x BF16 baseline so bar tops encode exact multiples and leave 1x label clear.
        heights = [r[key] - 1.0 for r in rows_b]
        ax_sq.bar(
            x_pos + offset,
            heights,
            bottom=1.0,
            width=w * 0.92,
            color=color,
            edgecolor="black",
            linewidth=1.05,
            hatch=hatch,
            zorder=3,
        )
        bar_handles.append(Patch(facecolor=color, edgecolor="black", linewidth=1.0, hatch=hatch, label=label))

    # Crisp non-overlapping callouts in open sky above bars for global min and global max.
    min_cell_idx = int(np.argmin([r["pv_mxfp8"] for r in rows_b]))
    max_cell_idx = int(np.argmax([r["qk_nvfp4"] for r in rows_b]))
    min_val = rows_b[min_cell_idx]["pv_mxfp8"]
    max_val = rows_b[max_cell_idx]["qk_nvfp4"]

    ax_sq.annotate(
        f"max {max_val:.1f}\u00d7",
        xy=(max_cell_idx + 0.5 * w, max_val),
        xytext=(max_cell_idx + 0.5 * w, max_val * 1.48),
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_RED,
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.25, "shrinkA": 1, "shrinkB": 3},
        zorder=6,
    )
    ax_sq.annotate(
        f"min {min_val:.1f}\u00d7",
        xy=(min_cell_idx - 0.5 * w, min_val),
        xytext=(min_cell_idx - 0.30, min_val * 2.75),
        fontsize=9.4,
        fontweight="bold",
        color=COLOR_TEAL,
        ha="center",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.0},
        arrowprops={"arrowstyle": "->", "color": COLOR_TEAL, "lw": 1.25, "shrinkA": 1, "shrinkB": 3},
        zorder=6,
    )
    ax_sq.text(
        5.48,
        0.92,
        "1\u00d7 BF16 baseline",
        fontsize=9.4,
        fontweight="bold",
        color=COLOR_DARK,
        ha="right",
        va="top",
    )

    ax_sq.set_yscale("log")
    ax_sq.set_xlim(-0.55, 5.55)
    ax_sq.set_ylim(0.62, 235.0)
    ax_sq.set_xticks(x_pos)
    ax_sq.set_xticklabels([r["short"] for r in rows_b], fontsize=11.5)
    _format_log_y_ticks(ax_sq, [1, 2, 5, 10, 20, 50, 100], ["1\u00d7", "2\u00d7", "5\u00d7", "10\u00d7", "20\u00d7", "50\u00d7", "100\u00d7"])
    ax_sq.set_xlabel("AF3 cell (starting / ending)", fontsize=12.6)
    ax_sq.set_ylabel("p999 error multiple vs. BF16 (\u00d7, log scale)", fontsize=12.6)
    title_b = (
        f"(b) SmoothQuant/SmoothV still leave "
        f"{data['global_min_ratio']:.1f}\u00d7\u2013{data['global_max_ratio']:.1f}\u00d7 error (6 AF3 cells)"
    )
    ax_sq.set_title(title_b, loc="left", pad=9, fontsize=12.6)
    fs.light_grid(ax_sq, axis="y")
    ax_sq.legend(
        handles=bar_handles,
        loc="upper left",
        ncol=1,
        fontsize=8.6,
        handlelength=1.4,
        handletextpad=0.45,
        labelspacing=0.18,
        borderaxespad=0.2,
        bbox_to_anchor=(0.005, 1.005),
    )

    return fs.save(fig, out_dir, STEM_GATE42_FAIL)


def draw_gate58_adaptive(data: dict, out_dir: Path) -> list[Path]:
    """Figure 2: 58-B3 diffusion pruning, 58-B1 causal delta_z refutation, and 58-B2 trunk spatial refutation."""
    fig, (ax_b3, ax_b1, ax_b2) = plt.subplots(1, 3, figsize=(16.6, 5.5))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.062, right=0.988, top=1 - 1.32 / height, bottom=0.145, wspace=0.27)

    subtitle = fs.settings(
        f"{data['gpu_name']} (fuse3, {data['card_bus']})",
        data["samples"],
        data["passes"],
        data["steps"],
        f"matmul_precision={data['matmul_precision']}, seed={data['seed']}; measured accuracy, analytic PCIe shares",
    )
    fs.header(fig, TITLE_GATE58_ADAPTIVE, subtitle)

    # ------------------------------------------------------------------
    # Panel (a): 58-B3 diffusion pruning (L1 & 7NU0).
    # ------------------------------------------------------------------
    b3 = data["b3"]
    l1_act = b3["l1_active"]
    l1_nores = b3["l1_nores"]
    n7_act = b3["n7_active"]
    n7_pb = b3["n7_perblock"]
    n7_nores = b3["n7_nores"]

    if any((r["bond_outliers"], r["angle_outliers"]) != (0, 0) for r in l1_act):
        raise ValueError("expected 0/0 bond/angle outliers for active L1 58-B3 arms")

    print(f"[{STEM_GATE58_ADAPTIVE}] Panel (a) 58-B3 diffusion pruning:")
    for r in l1_act:
        print(
            f"  L1   {r['label']:15s}: pcie={r['pcie_pct']:.4f}%, meanLDDT={r['mean_lddt']:.5f}, "
            f"dLDDT={r['d_mean_lddt']:+.5f}, bonds/angles={r['bond_outliers']}/{r['angle_outliers']}"
        )
    print(
        f"  L1   {'nores':15s}: pcie={l1_nores['pcie_pct']:.4f}%, meanLDDT={l1_nores['mean_lddt']:.5f}, "
        f"dLDDT={l1_nores['d_mean_lddt']:+.5f}, bonds/angles={l1_nores['bond_outliers']}/{l1_nores['angle_outliers']} "
        f"(keep50 cut={b3['l1_keep50_cut_x']:.2f}x, keep35 cut={b3['l1_keep35_cut_x']:.2f}x)"
    )
    for r in n7_act + [n7_pb, n7_nores]:
        print(
            f"  7NU0 {r['label']:15s}: pcie={r['pcie_pct']:.4f}%, meanLDDT={r['mean_lddt']:.5f}, "
            f"dLDDT={r['d_mean_lddt']:+.5f}"
        )
    print(
        f"  7NU0 perblock_keep35 vs keep35: mean gain={b3['n7_perblock_gain_mean']:+.5f}, "
        f"sample[4] gain={b3['n7_perblock_gain_s4']:+.4f}"
    )

    ax_b3.axhline(0.0, color=COLOR_DARK, linestyle="--", linewidth=1.35, zorder=2)
    ax_b3.axhline(l1_nores["d_mean_lddt"], color=COLOR_RED, linestyle="--", linewidth=1.6, zorder=2)
    ax_b3.axhline(n7_nores["d_mean_lddt"], color=COLOR_GRAY, linestyle=":", linewidth=1.5, zorder=2)

    ax_b3.plot(
        [r["pcie_pct"] for r in l1_act],
        [r["d_mean_lddt"] for r in l1_act],
        color=COLOR_PRIMARY,
        linestyle="-",
        marker="o",
        linewidth=2.5,
        markersize=7.6,
        markeredgecolor="black",
        markeredgewidth=0.9,
        label="L1 (3D+res, 0/0 outliers)",
        zorder=4,
    )
    ax_b3.plot(
        [r["pcie_pct"] for r in n7_act],
        [r["d_mean_lddt"] for r in n7_act],
        color=COLOR_TEAL,
        linestyle="-",
        marker="s",
        linewidth=2.5,
        markersize=7.2,
        markeredgecolor="black",
        markeredgewidth=0.9,
        label="7NU0 (3D+res uniform)",
        zorder=4,
    )
    ax_b3.scatter(
        [n7_pb["pcie_pct"]],
        [n7_pb["d_mean_lddt"]],
        color=COLOR_ORANGE,
        marker="*",
        s=230,
        edgecolors="black",
        linewidths=1.0,
        label="7NU0 per-block keep 35% (oracle MSE)",
        zorder=5,
    )

    # Point labels on L1 and 7NU0 curves.
    l1_point_text = {"keep35": "keep 35%", "keep50": "keep 50%", "base": "base"}
    l1_offsets = {
        "keep35": (0.39, 0.00145, "center"),
        "keep50": (0.61, 0.00155, "center"),
        "base": (1.16, 0.00195, "center"),
    }
    for r in l1_act:
        tx, ty, ha = l1_offsets[r["label"]]
        ax_b3.text(tx, ty, l1_point_text[r["label"]], fontsize=8.6, fontweight="bold", color=COLOR_PRIMARY, ha=ha, va="bottom")

    n7_point_text = {"keep25": "keep 25%", "keep35": "keep 35%", "keep50": "keep 50%", "base": "base"}
    n7_offsets = {
        "keep25": (0.555, -0.0115, "right", "center"),
        "keep35": (0.87, -0.0109, "left", "top"),
        "keep50": (1.28, -0.0086, "left", "center"),
        "base": (2.36, -0.0056, "center", "top"),
    }
    for r in n7_act:
        tx, ty, ha, va = n7_offsets[r["label"]]
        ax_b3.text(tx, ty, n7_point_text[r["label"]], fontsize=8.6, fontweight="bold", color=COLOR_TEAL, ha=ha, va=va)

    # Arrow showing per-block keep 35% jump over uniform keep 35% at identical PCIe.
    n7_k35 = n7_act[1]
    ax_b3.annotate(
        "",
        xy=(n7_pb["pcie_pct"], n7_pb["d_mean_lddt"] - 0.00035),
        xytext=(n7_k35["pcie_pct"], n7_k35["d_mean_lddt"] + 0.00035),
        arrowprops={"arrowstyle": "->", "color": COLOR_ORANGE, "lw": 1.8},
        zorder=5,
    )
    ax_b3.annotate(
        f"oracle MSE:\n{b3['n7_perblock_gain_mean']:+.4f} mean\n({b3['n7_perblock_gain_s4']:+.4f} s[4])",
        xy=(n7_pb["pcie_pct"], n7_pb["d_mean_lddt"]),
        xytext=(0.33, -0.0076),
        fontsize=8.4,
        fontweight="bold",
        color=COLOR_ORANGE,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
        arrowprops={"arrowstyle": "->", "color": COLOR_ORANGE, "lw": 1.2, "shrinkA": 1, "shrinkB": 5},
        zorder=6,
    )

    # Reference line text labels.
    ax_b3.text(
        2.98,
        0.00035,
        "BF16 control",
        fontsize=8.5,
        color=COLOR_DARK,
        ha="right",
        va="bottom",
    )
    ax_b3.text(
        2.98,
        l1_nores["d_mean_lddt"] + 0.00035,
        f"L1 no residual (0% PCIe): {l1_nores['bond_outliers']}/{l1_nores['angle_outliers']} bond/angle",
        fontsize=8.4,
        fontweight="bold",
        color=COLOR_RED,
        ha="right",
        va="bottom",
    )
    ax_b3.text(
        0.32,
        n7_nores["d_mean_lddt"] - 0.00045,
        f"7NU0 no residual (0% PCIe): {n7_nores['d_mean_lddt']:+.4f}",
        fontsize=8.3,
        color=COLOR_GRAY,
        ha="left",
        va="top",
    )

    # Compact disclosure note inside Panel (a) open lower-right pocket.
    note_a = (
        f"L1 keep 50%/35%: 0/0 outliers ({b3['l1_keep50_cut_x']:.2f}\u00d7/{b3['l1_keep35_cut_x']:.2f}\u00d7 cut)\n"
        "L1 keep 25%/per-block clipped; 7NU0 skips CCP4 (Mg)"
    )
    ax_b3.text(
        3.04,
        -0.0155,
        note_a,
        fontsize=8.2,
        color=COLOR_INK,
        ha="right",
        va="bottom",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.28), "edgecolor": "none", "pad": 2.6},
        zorder=5,
    )

    ax_b3.set_xscale("log")
    ax_b3.set_xlim(0.30, 3.15)
    ax_b3.set_ylim(-0.0188, 0.0074)
    _format_log_x_ticks(ax_b3, [0.4, 0.6, 1.0, 1.5, 2.5], ["0.4%", "0.6%", "1.0%", "1.5%", "2.5%"])
    ax_b3.set_yticks([-0.016, -0.012, -0.008, -0.004, 0.000, 0.004])
    ax_b3.set_xlabel("Diffusion PCIe share vs. BF16 (%, log scale)", fontsize=11.6)
    ax_b3.set_ylabel("\u0394meanLDDT vs. BF16 control", fontsize=11.6)
    ax_b3.set_title("(a) 58-B3 diffusion pruning (L1 & 7NU0)", loc="left", pad=9, fontsize=11.8)
    fs.light_grid(ax_b3, axis="y")
    ax_b3.legend(
        loc="upper right",
        fontsize=8.2,
        markerscale=0.72,
        handlelength=1.6,
        labelspacing=0.34,
        borderaxespad=0.2,
    )

    # ------------------------------------------------------------------
    # Panel (b): 58-B1 causal delta_z floor refutation.
    # ------------------------------------------------------------------
    tr = data["b1_traces"]
    print(f"[{STEM_GATE58_ADAPTIVE}] Panel (b) 58-B1 causal delta_z traces:")
    for key in ("L1_adaptive", "L1_ron4", "7NU0_adaptive", "7NU0_ron4"):
        t = tr[key]
        rho_txt = f", min_rho={t['rho_min']:.4f}" if t["rho_min"] is not None else ""
        print(
            f"  {key:14s} (r_on={t['r_on_effective']}, {t['trigger_reason']}{rho_txt}): "
            + ", ".join(f"p{p}={v:.4f}" for p, v in zip(t["passes"], t["delta_z"]))
        )

    ax_b1.axvspan(2.0, 6.0, ymin=0.0, ymax=0.82, color=COLOR_RED_TINT, alpha=0.45, zorder=1)
    ax_b1.axvline(tr["L1_ron4"]["r_on_effective"], ymin=0.0, ymax=0.82, color=COLOR_DARK, linestyle="--", linewidth=1.45, zorder=2)
    ax_b1.axvline(tr["L1_adaptive"]["r_on_effective"], ymin=0.0, ymax=0.82, color=COLOR_RED, linestyle=":", linewidth=1.75, zorder=2)

    b1_styles = (
        ("L1_adaptive", "L1 adaptive", COLOR_PRIMARY, "-", "o", 2.5, 6.6, COLOR_PRIMARY),
        ("L1_ron4", "L1 r_on=4", COLOR_SECONDARY, "--", "^", 2.1, 6.6, "white"),
        ("7NU0_adaptive", "7NU0 adaptive", COLOR_TEAL, "-", "s", 2.4, 6.0, COLOR_TEAL),
        ("7NU0_ron4", "7NU0 r_on=4", COLOR_GREEN, "--", "D", 2.1, 5.8, "white"),
    )
    for key, label, color, ls, marker, lw, ms, mfc in b1_styles:
        t = tr[key]
        ax_b1.plot(
            t["passes"],
            t["delta_z"],
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=ms,
            markerfacecolor=mfc,
            markeredgecolor=color if mfc == "white" else "black",
            markeredgewidth=1.3 if mfc == "white" else 0.8,
            label=label,
            zorder=4 if "adaptive" in key else 3,
        )

    # Vertical transition labels positioned cleanly clear of peaks and top legend.
    ax_b1.text(
        tr["L1_ron4"]["r_on_effective"] + 0.14,
        0.388,
        f"EF on (r_on={tr['L1_ron4']['r_on_effective']})",
        fontsize=8.3,
        fontweight="bold",
        color=COLOR_DARK,
        ha="left",
        va="bottom",
    )
    ax_b1.text(
        tr["L1_adaptive"]["r_on_effective"] + 0.14,
        0.388,
        f"safety floor = {tr['L1_adaptive']['r_on_effective']}",
        fontsize=8.3,
        fontweight="bold",
        color=COLOR_RED,
        ha="left",
        va="bottom",
    )

    l1_rho_min = tr["L1_adaptive"]["rho_min"]
    n7_rho_min = tr["7NU0_adaptive"]["rho_min"]
    l1_fl_min, l1_fl_max = tr["L1_adaptive"]["floor_min"], tr["L1_adaptive"]["floor_max"]
    n7_fl_min, n7_fl_max = tr["7NU0_adaptive"]["floor_min"], tr["7NU0_adaptive"]["floor_max"]
    ax_b1.text(
        0.90,
        0.010,
        f"MXFP8 floor (EF off, p2\u20136):\n"
        f"L1: {l1_fl_min:.3f}\u2013{l1_fl_max:.3f} (\u03c1 \u2265 {l1_rho_min:.4f})\n"
        f"7NU0: {n7_fl_min:.3f}\u2013{n7_fl_max:.3f} (\u03c1 \u2265 {n7_rho_min:.4f})\n"
        "both > 0.45 trigger threshold",
        fontsize=8.2,
        color=COLOR_INK,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 2.0},
        zorder=5,
    )

    # Annotate post-EF drop clearly in open right pocket.
    ax_b1.annotate(
        "drops only\nafter EF on",
        xy=(8.0, tr["L1_adaptive"]["delta_z"][7]),
        xytext=(8.05, 0.245),
        fontsize=8.4,
        fontweight="bold",
        color=COLOR_PRIMARY,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.25, "shrinkA": 1, "shrinkB": 4},
        zorder=6,
    )

    ax_b1.set_xlim(0.7, 10.35)
    ax_b1.set_ylim(0.0, 0.515)
    ax_b1.set_xticks(range(1, 11))
    ax_b1.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_b1.set_xlabel("Trunk recycle pass", fontsize=11.6)
    ax_b1.set_ylabel("Inter-pass relative pair update delta_z", fontsize=11.6)
    ax_b1.set_title("(b) 58-B1 causal delta_z floor refutation", loc="left", pad=9, fontsize=11.8)
    fs.light_grid(ax_b1, axis="y")
    ax_b1.legend(
        loc="upper center",
        ncol=2,
        fontsize=8.2,
        columnspacing=0.95,
        handlelength=1.65,
        handletextpad=0.4,
        labelspacing=0.22,
        borderaxespad=0.2,
    )

    # ------------------------------------------------------------------
    # Panel (c): 58-B2 trunk spatial Z_lo refutation (L1).
    # ------------------------------------------------------------------
    pts = data["b2_points"]
    print(f"[{STEM_GATE58_ADAPTIVE}] Panel (c) 58-B2 trunk spatial Z_lo refutation (L1):")
    for arm in (*B2_ARM_ORDER, "neg_mxfp8_all11_no_ef"):
        p = pts[arm]
        print(
            f"  {arm:28s}: meanTM={p['mean_tm']:.5f}, rank_conf={p['rank_conf']:.4f}, "
            f"bonds/angles={p['bond_outliers']}/{p['angle_outliers']}"
        )

    ctrl_conf = pts["control_bf16"]["rank_conf"]
    rand_conf = pts["spatial_rand_matched"]["rank_conf"]
    ax_b2.axhline(ctrl_conf, color=COLOR_DARK, linestyle="--", linewidth=1.4, zorder=2)
    ax_b2.axhline(rand_conf, color=COLOR_GRAY, linestyle=":", linewidth=1.6, zorder=2)

    ax_b2.text(0.8088, ctrl_conf + 0.0014, f"BF16 control ({ctrl_conf:.4f})", fontsize=8.4, fontweight="bold", color=COLOR_DARK, ha="left", va="bottom")
    ax_b2.text(0.8088, rand_conf + 0.0013, f"random matched ({rand_conf:.4f})", fontsize=8.4, color=COLOR_GRAY, ha="left", va="bottom")

    point_styles = {
        "control_bf16": (COLOR_INK, "*", 210),
        "spatial_res_only_matched": (COLOR_TEAL, "^", 92),
        "spatial_rand_matched": (COLOR_GRAY, "D", 82),
        "spatial_dgram12_only": (COLOR_PRIMARY, "o", 92),
        "spatial_dgram12_union_res": (COLOR_SECONDARY, "s", 84),
        "spatial_mag_matched": (COLOR_ORANGE, "v", 92),
        "unified_trunk_temp_spatial": (COLOR_PURPLE, "P", 102),
        "neg_mxfp8_all11_no_ef": (COLOR_RED, "X", 112),
    }

    for arm, (color, marker, size) in point_styles.items():
        p = pts[arm]
        ax_b2.scatter(
            [p["mean_tm"]],
            [p["rank_conf"]],
            color=color,
            marker=marker,
            s=size,
            edgecolors="black",
            linewidths=0.95,
            zorder=5 if arm in ("control_bf16", "spatial_dgram12_only", "neg_mxfp8_all11_no_ef") else 4,
        )

    # Non-overlapping direct labels with crisp leader-arrow clearance on all 8 points.
    u_pt = pts["unified_trunk_temp_spatial"]
    p_res = pts["spatial_res_only_matched"]
    p_dg = pts["spatial_dgram12_only"]
    p_dgu = pts["spatial_dgram12_union_res"]
    p_mag = pts["spatial_mag_matched"]
    p_neg = pts["neg_mxfp8_all11_no_ef"]

    # Guard both dgram12 arms programmatically before claiming 0/0 outliers.
    dg_pair = (p_dg["bond_outliers"], p_dg["angle_outliers"])
    dgu_pair = (p_dgu["bond_outliers"], p_dgu["angle_outliers"])
    if dg_pair != (0, 0) or dgu_pair != (0, 0):
        raise ValueError(
            f"expected 0/0 bond/angle outliers for dgram12 arms, got dgram12_only={dg_pair}, dgram12_union_res={dgu_pair}"
        )

    direct_labels = (
        ("control_bf16", "BF16 control", (0.8388, 0.7332), "center", "bottom", COLOR_INK, False),
        ("spatial_res_only_matched", f"residual only\n({p_res['rank_conf']:.4f})", (0.8230, 0.7205), "center", "center", COLOR_TEAL, True),
        ("spatial_rand_matched", "random matched", (0.8305, 0.7005), "center", "top", COLOR_GRAY, True),
        ("spatial_dgram12_only", f"dgram12 only\n({p_dg['mean_tm']:.4f}, {p_dg['rank_conf']:.4f})", (0.8470, 0.7185), "right", "center", COLOR_PRIMARY, True),
        ("spatial_dgram12_union_res", f"dgram12 + res\n({p_dgu['mean_tm']:.4f}, {p_dgu['rank_conf']:.4f})", (0.8468, 0.6780), "right", "center", COLOR_SECONDARY, True),
        ("spatial_mag_matched", f"magnitude matched\n({p_mag['rank_conf']:.4f})", (0.8150, 0.6815), "center", "center", COLOR_ORANGE, True),
        (
            "unified_trunk_temp_spatial",
            f"unified (r_on={u_pt['r_on_effective']} bug)\n({u_pt['mean_tm']:.4f}, {u_pt['rank_conf']:.4f})",
            (0.8245, 0.6660),
            "center",
            "center",
            COLOR_PURPLE,
            True,
        ),
        (
            "neg_mxfp8_all11_no_ef",
            f"neg MXFP8 no EF\n({p_neg['mean_tm']:.4f}, {p_neg['rank_conf']:.4f})",
            (0.8152, 0.6365),
            "left",
            "center",
            COLOR_RED,
            True,
        ),
    )

    for arm, text, xy_text, ha, va, color, arrow in direct_labels:
        p = pts[arm]
        if arrow:
            ax_b2.annotate(
                text,
                xy=(p["mean_tm"], p["rank_conf"]),
                xytext=xy_text,
                fontsize=8.2,
                fontweight="bold" if arm in ("spatial_dgram12_only", "unified_trunk_temp_spatial", "neg_mxfp8_all11_no_ef") else "normal",
                color=color,
                ha=ha,
                va=va,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.8},
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.05, "shrinkA": 2, "shrinkB": 5},
                zorder=6,
            )
        else:
            ax_b2.text(
                xy_text[0],
                xy_text[1],
                text,
                fontsize=8.3,
                fontweight="bold",
                color=color,
                ha=ha,
                va=va,
                zorder=6,
            )

    # Concise takeaway box in open lower-right corner (verified 0/0 outliers on both dgram12 arms).
    dg_out = f"{dg_pair[0]}/{dg_pair[1]}"
    ax_b2.text(
        0.8470,
        0.6295,
        f"dgram12 beats control in meanTM\n({dg_out} outliers) but trails random\nin ranking confidence",
        fontsize=8.2,
        color=COLOR_INK,
        ha="right",
        va="bottom",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.28), "edgecolor": "none", "pad": 2.4},
        zorder=5,
    )

    ax_b2.set_xlim(0.808, 0.848)
    ax_b2.set_ylim(0.625, 0.742)
    ax_b2.set_xticks([0.81, 0.82, 0.83, 0.84])
    ax_b2.set_yticks([0.64, 0.66, 0.68, 0.70, 0.72, 0.74])
    ax_b2.set_xlabel("L1 meanTM", fontsize=11.6)
    ax_b2.set_ylabel("L1 ranking confidence", fontsize=11.6)
    ax_b2.set_title("(c) 58-B2 trunk spatial Z_lo refutation (L1)", loc="left", pad=9, fontsize=11.8)
    fs.light_grid(ax_b2, axis="y")

    return fs.save(fig, out_dir, STEM_GATE58_ADAPTIVE)


def render_all(data_root: Path, out_dir: Path) -> list[Path]:
    """Load the five audited Gate 42/58 JSONs under ``data_root`` and write both PNG + PDF pairs."""
    root = Path(data_root)
    g42a = load_json(root / GATE42A_REL)
    g42b = load_json(root / GATE42B_REL)
    g58a2b3 = load_json(root / GATE58A2B3_REL)
    g58b1 = load_json(root / GATE58B1_REL)
    g58b2 = load_json(root / GATE58B2_REL)

    fs.apply()
    paths: list[Path] = []
    paths.extend(draw_gate42_fail(extract_gate42_fail(g42a, g42b), out_dir))
    paths.extend(draw_gate58_adaptive(extract_gate58_adaptive(g58a2b3, g58b1, g58b2), out_dir))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="directory containing gate42-pair-outlier and gate58-motivation-adaptive JSONs (default: %(default)s)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="output directory for PNG and header-free PDF files (default: %(default)s)",
    )
    args = ap.parse_args(argv)
    return render_all(args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
