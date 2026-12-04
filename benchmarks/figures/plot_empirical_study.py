"""Plot four standalone empirical-study figures for Note 04.2 (Gates 58 and 59-B).

Reads five audited JSON files under ``--data-root`` (default ``autoresearch/``) and
writes four standalone single-panel ``figures4papers`` PNG (300 dpi with header and
footnotes) + header-free PDF pairs into ``--out-dir`` (default ``autoresearch/figures/``):

1. ``fig-empirical-trunk-temporal``: Causal trunk ``delta_z`` floor & onset (58-B1).
2. ``fig-empirical-trunk-spatial``: Spatial partial ``Z_lo`` masking refutation (58-B2).
3. ``fig-empirical-diffusion-pruning``: Diffusion residual-pruned 3D tiles (58-B3 + 59-A1).
4. ``fig-empirical-trunk-sublayer-gating``: Hardware-faithful 5x/blk trunk gating (59-B).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "autoresearch"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "figures"

GATE58A2B3_REL = Path("gate58-motivation-adaptive/gate58a2b3_diff_28837.json")
GATE58B1_REL = Path("gate58-motivation-adaptive/gate58b1_trunk_28839.json")
GATE58B2_REL = Path("gate58-motivation-adaptive/gate58b2_trunk_28840.json")
GATE59A1_REL = Path("gate59-fine-granularity-poc/gate59a1_diff_29219.json")
GATE59B_REL = Path("gate59-fine-granularity-poc/gate59b_trunk_29220.json")

STEMS: tuple[str, ...] = (
    "fig-empirical-trunk-temporal",
    "fig-empirical-trunk-spatial",
    "fig-empirical-diffusion-pruning",
    "fig-empirical-trunk-sublayer-gating",
)

TITLES: dict[str, str] = {
    "fig-empirical-trunk-temporal": "Trunk pair-change floor blocks causal onset",
    "fig-empirical-trunk-spatial": "Spatial trunk masking drops L1 ranking confidence",
    "fig-empirical-diffusion-pruning": "Diffusion residual pruning cuts PCIe up to 3.99x",
    "fig-empirical-trunk-sublayer-gating": "Trunk sublayer and depth skipping lower L1 confidence",
}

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
COLOR_NEUTRAL = fs.PALETTE["neutral"]

B2_ARM_ORDER: tuple[str, ...] = (
    "control_bf16",
    "spatial_res_only_matched",
    "spatial_rand_matched",
    "spatial_dgram12_only",
    "spatial_dgram12_union_res",
    "spatial_mag_matched",
    "unified_trunk_temp_spatial",
)


def load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _short_gpu_name(raw: str) -> str:
    name = raw.strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if name.endswith(" Server Edition"):
        name = name[: -len(" Server Edition")]
    return name


def _short_bus(raw: str) -> str:
    bus = raw.strip()
    if bus.startswith("00000000:"):
        return bus[len("00000000:") :]
    return bus


def _require_matching_gpu(*docs: tuple[str, dict[str, Any]]) -> str:
    names = {tag: _short_gpu_name(str(doc["gpu_name"])) for tag, doc in docs}
    unique = set(names.values())
    if len(unique) != 1:
        detail = ", ".join(f"{tag}={gpu}" for tag, gpu in names.items())
        raise ValueError(f"GPU mismatch across JSONs: {detail}")
    return next(iter(unique))


def _require_matching_meta(field: str, *docs: tuple[str, dict[str, Any]]) -> Any:
    vals = {tag: doc[field] for tag, doc in docs}
    if len(set(vals.values())) != 1:
        detail = ", ".join(f"{tag}={v}" for tag, v in vals.items())
        raise ValueError(f"Metadata mismatch for {field!r}: {detail}")
    return next(iter(vals.values()))


def _extract_delta_trace(arm_doc: dict[str, Any], label: str) -> dict[str, Any]:
    ts = arm_doc.get("trunk_stats")
    if not isinstance(ts, dict) or not ts.get("passes"):
        raise ValueError(f"{label} missing trunk_stats.passes")
    xs: list[int] = []
    dz: list[float] = []
    rhos: list[float] = []
    floor_vals: list[float] = []
    for p in ts["passes"]:
        p_idx = int(p["pass"])
        if p_idx == 0:
            continue
        val = p.get("delta_z")
        if val is None:
            raise ValueError(f"{label} pass {p_idx} missing delta_z")
        xs.append(p_idx)
        dz.append(float(val))
        if p.get("rho_prev") is not None:
            rhos.append(float(p["rho_prev"]))
        if 2 <= p_idx <= 6:
            floor_vals.append(float(val))
    if xs != list(range(1, 11)):
        raise ValueError(f"{label} expected passes 1..10, got {xs}")
    return {
        "passes": xs,
        "delta_z": dz,
        "r_on_effective": int(ts["r_on_effective"]),
        "trigger_reason": str(ts["trigger_reason"]),
        "rho_min": min(rhos) if rhos else None,
        "floor_min": min(floor_vals),
        "floor_max": max(floor_vals),
    }


def extract_trunk_temporal(g58b1: dict[str, Any]) -> dict[str, Any]:
    """Extract Gate 58-B1 causal delta_z traces and L1 ranking confidence outcomes."""
    gpu = _short_gpu_name(str(g58b1["gpu_name"]))
    bus = _short_bus(str(g58b1["sf_card_bus"]))
    l1_arms = g58b1["targets"]["L1"]["arms"]
    n7_arms = g58b1["targets"]["7NU0"]["arms"]
    for tname, amap in (("L1", l1_arms), ("7NU0", n7_arms)):
        for req in ("control_bf16", "temp_ron4", "temp_adaptive_delta"):
            if req not in amap:
                raise ValueError(f"58-B1 {tname} missing arm {req!r}")
    return {
        "gpu_name": gpu,
        "card_bus": bus,
        "samples": int(g58b1["num_samples"]),
        "passes": int(g58b1["num_recycles"]) + 1,
        "steps": int(g58b1["num_steps"]),
        "traces": {
            "L1_adaptive": _extract_delta_trace(l1_arms["temp_adaptive_delta"], "58-B1 L1 temp_adaptive_delta"),
            "L1_ron4": _extract_delta_trace(l1_arms["temp_ron4"], "58-B1 L1 temp_ron4"),
            "7NU0_adaptive": _extract_delta_trace(n7_arms["temp_adaptive_delta"], "58-B1 7NU0 temp_adaptive_delta"),
            "7NU0_ron4": _extract_delta_trace(n7_arms["temp_ron4"], "58-B1 7NU0 temp_ron4"),
        },
        "l1_scores": {
            "bf16_rc": float(l1_arms["control_bf16"]["top_ranking_score"]),
            "ron4_rc": float(l1_arms["temp_ron4"]["top_ranking_score"]),
            "adaptive_rc": float(l1_arms["temp_adaptive_delta"]["top_ranking_score"]),
            "n7_bf16_rc": float(n7_arms["control_bf16"]["top_ranking_score"]),
            "n7_adaptive_rc": float(n7_arms["temp_adaptive_delta"]["top_ranking_score"]),
        },
    }


def extract_trunk_spatial(g58b1: dict[str, Any], g58b2: dict[str, Any]) -> dict[str, Any]:
    """Extract Gate 58-B2 spatial partial Z_lo masking outcomes on L1."""
    gpu = _require_matching_gpu(("58-B1", g58b1), ("58-B2", g58b2))
    bus = _require_matching_meta("sf_card_bus", ("58-B1", g58b1), ("58-B2", g58b2))
    b1_l1 = g58b1["targets"]["L1"]["arms"]
    b2_l1 = g58b2["targets"]["L1"]["arms"]
    missing = [a for a in B2_ARM_ORDER if a not in b2_l1]
    if missing:
        raise ValueError(f"58-B2 L1 missing arms: {missing}")
    if "neg_mxfp8_all11_no_ef" not in b1_l1:
        raise ValueError("58-B1 L1 missing neg_mxfp8_all11_no_ef")
    if "control_bf16" in b1_l1:
        tm1 = float(b1_l1["control_bf16"]["mean_tm_score"])
        tm2 = float(b2_l1["control_bf16"]["mean_tm_score"])
        if abs(tm1 - tm2) > 1e-6:
            raise ValueError(f"L1 control_bf16 mean_tm mismatch: 58-B1={tm1}, 58-B2={tm2}")

    points: dict[str, dict[str, Any]] = {}
    for arm in B2_ARM_ORDER:
        row = b2_l1[arm]
        geom = row.get("geometry") or {}
        ts = row.get("trunk_stats") or {}
        if arm == "control_bf16":
            active_pct = 100.0
        else:
            passes = ts.get("passes") or []
            if not passes:
                raise ValueError(f"58-B2 {arm} missing trunk_stats.passes")
            active_pct = sum(float(p["active_tile_frac"]) for p in passes) / len(passes) * 100.0
        pt = {
            "arm": arm,
            "active_pct": active_pct,
            "mean_tm": float(row["mean_tm_score"]),
            "rank_conf": float(row["top_ranking_score"]),
            "bond_outliers": int(geom.get("max_bond_outliers", 0)),
            "angle_outliers": int(geom.get("max_angle_outliers", 0)),
        }
        if arm == "unified_trunk_temp_spatial":
            pt["r_on_effective"] = int(ts["r_on_effective"])
        points[arm] = pt

    neg = b1_l1["neg_mxfp8_all11_no_ef"]
    neg_geom = neg.get("geometry") or {}
    points["neg_mxfp8_all11_no_ef"] = {
        "arm": "neg_mxfp8_all11_no_ef",
        "active_pct": 0.0,
        "mean_tm": float(neg["mean_tm_score"]),
        "rank_conf": float(neg["top_ranking_score"]),
        "bond_outliers": int(neg_geom.get("max_bond_outliers", 0)),
        "angle_outliers": int(neg_geom.get("max_angle_outliers", 0)),
    }

    return {
        "gpu_name": gpu,
        "card_bus": _short_bus(str(bus)),
        "samples": int(g58b2["num_samples"]),
        "passes": int(g58b2["num_recycles"]) + 1,
        "steps": int(g58b2["num_steps"]),
        "points": points,
    }


def _b3_point(arm_map: dict[str, Any], key: str, label: str, ctrl_lddt: float) -> dict[str, Any]:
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


def extract_diffusion_pruning(g58a2b3: dict[str, Any], g59a1: dict[str, Any]) -> dict[str, Any]:
    """Extract Gate 58-B3 + completed Gate 59-A1 L1 diffusion residual-pruned 3D points."""
    gpu = _require_matching_gpu(("58-B3", g58a2b3), ("59-A1", g59a1))
    bus = _require_matching_meta("sf_card_bus", ("58-B3", g58a2b3), ("59-A1", g59a1))

    l1_58 = g58a2b3["targets"]["L1"]["b3_arms"]
    n7_58 = g58a2b3["targets"]["7NU0"]["b3_arms"]
    l1_59 = g59a1["targets"]["L1"]["arms"]

    for req in ("control_bf16", "l_u2max_all200_nores", "u2max_3d_r12_t16_base", "u2max_3d_res_keep50", "u2max_3d_res_keep35"):
        if req not in l1_58:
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
        if req not in n7_58:
            raise ValueError(f"58-B3 7NU0 missing arm {req!r}")
    for req in ("control_bf16", "u2max_3d_res_keep25", "u2max_3d_perblock_keep35"):
        if req not in l1_59:
            raise ValueError(f"59-A1 L1 missing arm {req!r}")

    l1_ctrl_58 = float(l1_58["control_bf16"]["mean_lddt"])
    l1_ctrl_59 = float(l1_59["control_bf16"]["mean_lddt"])
    if abs(l1_ctrl_58 - l1_ctrl_59) > 1e-6:
        raise ValueError(f"L1 control_bf16 mean_lddt mismatch: 58-B3={l1_ctrl_58}, 59-A1={l1_ctrl_59}")
    n7_ctrl = float(n7_58["control_bf16"]["mean_lddt"])

    l1_active = [
        _b3_point(l1_59, "u2max_3d_res_keep25", "keep25", l1_ctrl_58),
        _b3_point(l1_58, "u2max_3d_res_keep35", "keep35", l1_ctrl_58),
        _b3_point(l1_58, "u2max_3d_res_keep50", "keep50", l1_ctrl_58),
        _b3_point(l1_58, "u2max_3d_r12_t16_base", "base", l1_ctrl_58),
    ]
    l1_perblock = _b3_point(l1_59, "u2max_3d_perblock_keep35", "perblock_keep35", l1_ctrl_58)
    l1_nores = _b3_point(l1_58, "l_u2max_all200_nores", "nores", l1_ctrl_58)

    n7_active = [
        _b3_point(n7_58, "u2max_3d_res_keep25", "keep25", n7_ctrl),
        _b3_point(n7_58, "u2max_3d_res_keep35", "keep35", n7_ctrl),
        _b3_point(n7_58, "u2max_3d_res_keep50", "keep50", n7_ctrl),
        _b3_point(n7_58, "u2max_3d_r12_t16_base", "base", n7_ctrl),
    ]
    n7_perblock = _b3_point(n7_58, "u2max_3d_perblock_keep35", "perblock_keep35", n7_ctrl)
    n7_nores = _b3_point(n7_58, "l_u2max_all200_nores", "nores", n7_ctrl)

    n7_k35 = n7_active[1]
    if len(n7_perblock["samples_lddt"]) < 5 or len(n7_k35["samples_lddt"]) < 5:
        raise ValueError("7NU0 58-B3 arms expected at least 5 samples")

    l1_base_pcie = l1_active[-1]["pcie_pct"]
    return {
        "gpu_name": gpu,
        "card_bus": _short_bus(str(bus)),
        "samples": int(g58a2b3["num_samples"]),
        "passes": int(g58a2b3["num_recycles"]) + 1,
        "steps": int(g58a2b3["num_steps"]),
        "l1_active": l1_active,
        "l1_perblock": l1_perblock,
        "l1_nores": l1_nores,
        "l1_keep25_cut_x": l1_base_pcie / l1_active[0]["pcie_pct"],
        "l1_keep35_cut_x": l1_base_pcie / l1_active[1]["pcie_pct"],
        "l1_keep50_cut_x": l1_base_pcie / l1_active[2]["pcie_pct"],
        "n7_active": n7_active,
        "n7_perblock": n7_perblock,
        "n7_nores": n7_nores,
        "n7_perblock_gain_mean": n7_perblock["mean_lddt"] - n7_k35["mean_lddt"],
        "n7_perblock_gain_s4": n7_perblock["samples_lddt"][4] - n7_k35["samples_lddt"][4],
    }


def extract_trunk_sublayer_gating(g59b: dict[str, Any]) -> dict[str, Any]:
    """Extract Gate 59-B hardware-faithful 5x/blk MXFP8 trunk gating results on L1 and 7NU0."""
    gpu = _short_gpu_name(str(g59b["gpu_name"]))
    bus = _short_bus(str(g59b["sf_card_bus"]))
    l1_arms = g59b["targets"]["L1"]["arms"]
    n7_arms = g59b["targets"]["7NU0"]["arms"]
    anchor = g59b.get("gate57a_dense_sub_ef_anchor") or {}
    anchor_l1 = (anchor.get("targets") or {}).get("L1")
    if not anchor_l1:
        raise ValueError("59-B missing gate57a_dense_sub_ef_anchor.targets.L1")

    arm_spec = (
        ("neg_mxfp8_all11_no_ef", "no EF (0x/blk)", "fail"),
        ("subq_blk_ef_trans", "trans only (1x/blk)", "fail"),
        ("subq_depth_tiered_5_0", "tiered 5x/0x", "fail"),
        ("subq_depth_tiered_5_1_ron2", "tiered 5x/1x (r>=2)", "fail"),
        ("subq_2x_trimul_trans", "trimul+trans (2x/blk)", "fail"),
        ("subq_depth_tiered_5_1", "tiered 5x/1x", "fail"),
    )
    rows: list[dict[str, Any]] = []
    for key, label, role in arm_spec:
        if key not in l1_arms or key not in n7_arms:
            raise ValueError(f"59-B missing arm {key!r}")
        a = l1_arms[key]
        ab = a["analytic_budget"]
        geom = a["geometry"]
        rows.append({
            "arm": key,
            "label": label,
            "role": role,
            "chained_b": float(ab["physical_b_per_blk_chained"]),
            "unfused_b": float(ab["physical_b_per_blk_unfused"]),
            "rank_conf": float(a["top_ranking_score"]),
            "mean_tm": float(a["mean_tm_score"]),
            "clashes": float(geom["mean_clashes"]),
            "bond_outliers": int(geom["max_bond_outliers"]),
            "angle_outliers": int(geom["max_angle_outliers"]),
        })

    rows.append({
        "arm": "dense_5x_mxfp8_int4_ef",
        "label": "dense 5x/blk EF",
        "role": "dense",
        "chained_b": 36.0,
        "unfused_b": 45.0,
        "rank_conf": float(anchor_l1["top_ranking_score"]),
        "mean_tm": float(anchor_l1["mean_tm_score"]),
        "clashes": float(anchor_l1["mean_clashes"]),
        "bond_outliers": int(anchor_l1["max_bond_outliers"]),
        "angle_outliers": int(anchor_l1["max_angle_outliers"]),
    })

    ctrl = l1_arms["control_bf16"]
    return {
        "gpu_name": gpu,
        "card_bus": bus,
        "samples": int(g59b["num_samples"]),
        "passes": int(g59b["num_recycles"]) + 1,
        "steps": int(g59b["num_steps"]),
        "ctrl_rank_conf": float(ctrl["top_ranking_score"]),
        "ctrl_clashes": float(ctrl["geometry"]["mean_clashes"]),
        "ctrl_chained_b": float(ctrl["analytic_budget"]["physical_b_per_blk_chained"]),
        "rows": rows,
    }


def draw_trunk_temporal(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 1: Trunk pair-change floor blocks causal onset (Gate 58-B1)."""
    stem = "fig-empirical-trunk-temporal"
    fig, ax = plt.subplots(figsize=(11.0, 6.7))
    fig.subplots_adjust(left=0.095, right=0.97, top=0.735, bottom=0.20)

    subtitle = fs.settings(
        f"{data['gpu_name']} ({data['card_bus']})",
        data["samples"],
        data["passes"],
        data["steps"],
        "MXFP8 + INT4 error-feedback; measured",
    )
    fs.header(fig, TITLES[stem], subtitle)

    tr = data["traces"]
    sc = data["l1_scores"]
    print(f"[{stem}] Gate 58-B1 causal delta_z traces:")
    for k, v in tr.items():
        print(f"  {k:14s}: r_on={v['r_on_effective']} reason={v['trigger_reason']} p2..6=[{v['floor_min']:.3f}, {v['floor_max']:.3f}]")

    ax.axvspan(2.0, 6.0, ymin=0.0, ymax=0.94, color=COLOR_RED_TINT, alpha=0.45, zorder=1)
    ax.axvline(tr["L1_ron4"]["r_on_effective"], ymin=0.0, ymax=0.94, color=COLOR_DARK, ls="--", lw=1.6, zorder=2)
    ax.axvline(tr["L1_adaptive"]["r_on_effective"], ymin=0.0, ymax=0.94, color=COLOR_RED, ls=":", lw=2.0, zorder=2)

    styles = (
        ("L1_adaptive", "L1 adaptive_delta (floor pass 7)", COLOR_PRIMARY, "-", "o", 2.7, 7.6, COLOR_PRIMARY),
        ("L1_ron4", "L1 fixed onset (pass 4)", COLOR_SECONDARY, "--", "^", 2.3, 7.6, "white"),
        ("7NU0_adaptive", "7NU0 adaptive_delta (floor pass 7)", COLOR_TEAL, "-", "s", 2.5, 7.0, COLOR_TEAL),
        ("7NU0_ron4", "7NU0 fixed onset (pass 4)", COLOR_GREEN, "--", "D", 2.2, 6.8, "white"),
    )
    for key, label, color, ls, marker, lw, ms, mfc in styles:
        t = tr[key]
        ax.plot(
            t["passes"],
            t["delta_z"],
            color=color,
            ls=ls,
            marker=marker,
            lw=lw,
            ms=ms,
            mfc=mfc,
            mec=color if mfc == "white" else "black",
            mew=1.4 if mfc == "white" else 0.9,
            label=label,
            zorder=4 if "adaptive" in key else 3,
        )

    ax.text(4.14, 0.365, "EF on at pass 4", fontsize=11.0, fontweight="bold", color=COLOR_DARK, ha="left", va="bottom")
    ax.text(7.08, 0.365, "Fallback floor: pass 7", fontsize=11.0, fontweight="bold", color=COLOR_RED, ha="left", va="bottom")

    l1_ad = tr["L1_adaptive"]
    n7_ad = tr["7NU0_adaptive"]
    ax.text(
        1.15,
        0.025,
        f"Uncompensated MXFP8 floor (passes 2 to 6):\n"
        f"L1: {l1_ad['floor_min']:.3f} to {l1_ad['floor_max']:.3f} (rho >= {l1_ad['rho_min']:.4f})\n"
        f"7NU0: {n7_ad['floor_min']:.3f} to {n7_ad['floor_max']:.3f} (rho >= {n7_ad['rho_min']:.4f})\n"
        f"Both stay above rho < 0.45 trigger; L1 rank_conf: {sc['adaptive_rc']:.4f} vs {sc['bf16_rc']:.4f} BF16",
        fontsize=10.2,
        color=COLOR_INK,
        ha="left",
        va="bottom",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.25), "edgecolor": "none", "pad": 4.0},
        zorder=5,
    )

    ax.annotate(
        "delta_z drops only\nafter EF turns on",
        xy=(8.0, l1_ad["delta_z"][7]),
        xytext=(7.85, 0.235),
        fontsize=10.8,
        fontweight="bold",
        color=COLOR_PRIMARY,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": COLOR_PRIMARY, "lw": 1.4, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )

    ax.set_xlim(0.75, 10.35)
    ax.set_ylim(0.0, 0.44)
    ax.set_xticks(range(1, 11))
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Trunk recycle pass (1 to 10)")
    ax.set_ylabel("Pass-to-pass pair update (delta_z)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=2, frameon=False, fontsize=11.0, columnspacing=1.5)
    fs.footnote(
        fig,
        f"L1 fixed pass-4 onset holds rank_conf {sc['ron4_rc']:.4f} (36.4% less PCIe, R) vs BF16 {sc['bf16_rc']:.4f}; clashes rise +4.2.",
    )
    return fs.save(fig, out_dir, stem)


def draw_trunk_spatial(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 2: Spatial trunk masking drops L1 ranking confidence (Gate 58-B2)."""
    stem = "fig-empirical-trunk-spatial"
    fig, ax = plt.subplots(figsize=(11.0, 6.7))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.77, bottom=0.20)

    subtitle = fs.settings(
        f"{data['gpu_name']} ({data['card_bus']})",
        data["samples"],
        data["passes"],
        data["steps"],
        "AF3 L1 (N=1,872); spatial Z_lo masks; measured",
    )
    fs.header(fig, TITLES[stem], subtitle)

    pts = data["points"]
    ctrl = pts["control_bf16"]
    rand = pts["spatial_rand_matched"]

    print(f"[{stem}] Gate 58-B2 L1 spatial masking:")
    for arm, p in pts.items():
        print(f"  {arm:26s}: act={p['active_pct']:.1f}% TM={p['mean_tm']:.4f} rc={p['rank_conf']:.4f}")

    ax.axhline(ctrl["rank_conf"], color=COLOR_DARK, ls="--", lw=1.6, zorder=2)
    ax.axvline(ctrl["mean_tm"], color=COLOR_DARK, ls="--", lw=1.2, alpha=0.5, zorder=2)
    ax.axhline(rand["rank_conf"], color=COLOR_GRAY, ls=":", lw=1.8, zorder=2)

    ax.text(0.8105, ctrl["rank_conf"] + 0.0014, f"BF16 control ({ctrl['rank_conf']:.4f})", fontsize=10.5, fontweight="bold", color=COLOR_DARK, ha="left", va="bottom")
    ax.text(0.8105, rand["rank_conf"] + 0.0012, f"Random 40.9% floor ({rand['rank_conf']:.4f})", fontsize=10.2, color=COLOR_GRAY, ha="left", va="bottom")

    styles = {
        "control_bf16": (COLOR_INK, "*", 300),
        "spatial_res_only_matched": (COLOR_TEAL, "^", 140),
        "spatial_rand_matched": (COLOR_GRAY, "D", 120),
        "spatial_dgram12_only": (COLOR_PRIMARY, "o", 145),
        "spatial_dgram12_union_res": (COLOR_SECONDARY, "s", 130),
        "spatial_mag_matched": (COLOR_ORANGE, "v", 140),
        "unified_trunk_temp_spatial": (COLOR_PURPLE, "P", 160),
        "neg_mxfp8_all11_no_ef": (COLOR_RED, "X", 170),
    }
    for arm, (color, marker, size) in styles.items():
        p = pts[arm]
        ax.scatter(
            [p["mean_tm"]],
            [p["rank_conf"]],
            color=color,
            marker=marker,
            s=size,
            edgecolors="black",
            linewidths=1.0,
            zorder=5 if arm in ("control_bf16", "spatial_dgram12_only", "neg_mxfp8_all11_no_ef") else 4,
        )

    labels = (
        ("control_bf16", "BF16 control\n(100%, 0.7280)", (0.8375, 0.7330), "right", "bottom", COLOR_INK, True),
        ("spatial_res_only_matched", f"residual only (40.9%, {pts['spatial_res_only_matched']['rank_conf']:.4f})", (0.8220, 0.7200), "center", "bottom", COLOR_TEAL, True),
        ("spatial_rand_matched", f"random matched (40.9%, {rand['rank_conf']:.4f})", (0.8235, 0.6975), "center", "top", COLOR_GRAY, True),
        ("spatial_dgram12_only", f"dgram12 only (24.6%)\nTM {pts['spatial_dgram12_only']['mean_tm']:.4f}, rc {pts['spatial_dgram12_only']['rank_conf']:.4f}", (0.8465, 0.7190), "right", "center", COLOR_PRIMARY, True),
        ("spatial_dgram12_union_res", f"dgram12 + res (40.9%)\nTM {pts['spatial_dgram12_union_res']['mean_tm']:.4f}, rc {pts['spatial_dgram12_union_res']['rank_conf']:.4f}", (0.8465, 0.6770), "right", "center", COLOR_SECONDARY, True),
        ("spatial_mag_matched", f"magnitude matched\n(40.9%, {pts['spatial_mag_matched']['rank_conf']:.4f})", (0.8165, 0.6800), "center", "center", COLOR_ORANGE, True),
        ("unified_trunk_temp_spatial", f"unified r_on=7 bug\n(12.9%, {pts['unified_trunk_temp_spatial']['rank_conf']:.4f})", (0.8255, 0.6655), "center", "center", COLOR_PURPLE, True),
        ("neg_mxfp8_all11_no_ef", f"MXFP8 no EF (0%)\n(0.8116, {pts['neg_mxfp8_all11_no_ef']['rank_conf']:.4f})", (0.8155, 0.6400), "left", "center", COLOR_RED, True),
    )
    for arm, txt, xy_txt, ha, va, color, arrow in labels:
        p = pts[arm]
        ax.annotate(
            txt,
            xy=(p["mean_tm"], p["rank_conf"]),
            xytext=xy_txt,
            fontsize=10.2,
            fontweight="bold" if arm in ("control_bf16", "spatial_dgram12_only", "neg_mxfp8_all11_no_ef") else "normal",
            color=color,
            ha=ha,
            va=va,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.2},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2, "shrinkA": 2, "shrinkB": 6} if arrow else None,
            zorder=6,
        )

    ax.text(
        0.8470,
        0.633,
        "Contact masks beat BF16 in meanTM (0/0 outliers)\nbut drop rank_conf below random due to triangle coupling.",
        fontsize=10.2,
        color=COLOR_INK,
        ha="right",
        va="bottom",
        bbox={"facecolor": fs.tint(COLOR_NEUTRAL, 0.25), "edgecolor": "none", "pad": 3.5},
        zorder=5,
    )

    ax.set_xlim(0.809, 0.8485)
    ax.set_ylim(0.628, 0.744)
    ax.set_xticks([0.81, 0.82, 0.83, 0.84])
    ax.set_yticks([0.64, 0.66, 0.68, 0.70, 0.72, 0.74])
    ax.set_xlabel("L1 mean TM-score (higher is better)")
    ax.set_ylabel("L1 top ranking confidence (higher is better)")
    fs.light_grid(ax, axis="y")
    fs.footnote(
        fig,
        "Note: unified arm ran at safety floor r_on=7 instead of r_on=4 because of a probe script bug.",
    )
    return fs.save(fig, out_dir, stem)


def draw_diffusion_pruning(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 3: Diffusion residual pruning cuts PCIe up to 3.99x (Gate 58-B3 + Gate 59-A1)."""
    stem = "fig-empirical-diffusion-pruning"
    fig, ax = plt.subplots(figsize=(11.0, 6.7))
    fig.subplots_adjust(left=0.115, right=0.97, top=0.725, bottom=0.20)

    subtitle = fs.settings(
        f"{data['gpu_name']} ({data['card_bus']})",
        data["samples"],
        data["passes"],
        data["steps"],
        "u2_max + 16x16 3D residual pruning; L1 & 7NU0",
    )
    fs.header(fig, TITLES[stem], subtitle)

    l1_act = data["l1_active"]
    l1_pb = data["l1_perblock"]
    l1_no = data["l1_nores"]
    n7_act = data["n7_active"]
    n7_pb = data["n7_perblock"]
    n7_no = data["n7_nores"]

    if any((r["bond_outliers"], r["angle_outliers"]) != (0, 0) for r in l1_act):
        raise ValueError("expected 0/0 outliers across all L1 global residual-pruned arms")

    print(f"[{stem}] Gate 58-B3 + 59-A1 diffusion pruning:")
    for r in l1_act + [l1_pb, l1_no]:
        print(f"  L1   {r['label']:15s}: pcie={r['pcie_pct']:.4f}% dLDDT={r['d_mean_lddt']:+.5f} b/a={r['bond_outliers']}/{r['angle_outliers']}")
    for r in n7_act + [n7_pb, n7_no]:
        print(f"  7NU0 {r['label']:15s}: pcie={r['pcie_pct']:.4f}% dLDDT={r['d_mean_lddt']:+.5f}")

    ax.axhline(0.0, color=COLOR_DARK, ls="--", lw=1.5, zorder=2)
    ax.axhline(l1_no["d_mean_lddt"], color=COLOR_RED, ls="--", lw=1.6, zorder=2)
    ax.axhline(n7_no["d_mean_lddt"], color=COLOR_GRAY, ls=":", lw=1.6, zorder=2)

    ax.plot(
        [r["pcie_pct"] for r in l1_act],
        [r["d_mean_lddt"] for r in l1_act],
        color=COLOR_PRIMARY,
        ls="-",
        marker="o",
        lw=2.8,
        ms=8.5,
        mec="black",
        mew=1.0,
        label="L1 global residual prune (0/0 outliers)",
        zorder=4,
    )
    ax.scatter(
        [l1_pb["pcie_pct"]],
        [l1_pb["d_mean_lddt"]],
        color=COLOR_RED,
        marker="D",
        s=120,
        edgecolors="black",
        linewidths=1.0,
        label="L1 per-block keep 35% (1 bond outlier)",
        zorder=5,
    )
    ax.plot(
        [r["pcie_pct"] for r in n7_act],
        [r["d_mean_lddt"] for r in n7_act],
        color=COLOR_TEAL,
        ls="-",
        marker="s",
        lw=2.6,
        ms=8.0,
        mec="black",
        mew=1.0,
        label="7NU0 global residual prune (CCP4 skipped)",
        zorder=4,
    )
    ax.scatter(
        [n7_pb["pcie_pct"]],
        [n7_pb["d_mean_lddt"]],
        color=COLOR_ORANGE,
        marker="*",
        s=280,
        edgecolors="black",
        linewidths=1.0,
        label="7NU0 per-block keep 35% (oracle MSE)",
        zorder=5,
    )

    l1_tags = {
        "keep25": ("keep 25%\n(3.99x cut)", 0.285, 0.0014, "center"),
        "keep35": ("keep 35%\n(2.85x)", 0.400, 0.0014, "center"),
        "keep50": ("keep 50%\n(1.99x)", 0.571, 0.0014, "center"),
        "base": ("100% 3D\n(base)", 1.138, 0.0017, "center"),
    }
    for r in l1_act:
        txt, tx, ty, ha = l1_tags[r["label"]]
        ax.text(tx, ty, txt, fontsize=10.0, fontweight="bold", color=COLOR_PRIMARY, ha=ha, va="bottom")

    ax.annotate(
        f"L1 per-block 35%:\n{l1_pb['bond_outliers']} bond outlier (s[4])",
        xy=(l1_pb["pcie_pct"], l1_pb["d_mean_lddt"]),
        xytext=(0.245, -0.0062),
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_RED,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.2},
        arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.3, "shrinkA": 2, "shrinkB": 5},
        zorder=6,
    )

    n7_tags = {
        "keep25": ("keep 25%", 0.56, -0.0114, "right", "center"),
        "keep35": ("keep 35%", 0.88, -0.0112, "left", "top"),
        "keep50": ("keep 50%", 1.26, -0.0090, "left", "center"),
        "base": ("base", 2.36, -0.0056, "center", "top"),
    }
    for r in n7_act:
        txt, tx, ty, ha, va = n7_tags[r["label"]]
        ax.text(tx, ty, txt, fontsize=10.0, fontweight="bold", color=COLOR_TEAL, ha=ha, va=va)

    ax.annotate(
        f"7NU0 oracle MSE:\n{data['n7_perblock_gain_mean']:+.4f} mean\n({data['n7_perblock_gain_s4']:+.4f} s[4])",
        xy=(n7_pb["pcie_pct"], n7_pb["d_mean_lddt"]),
        xytext=(1.05, -0.0065),
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_ORANGE,
        ha="left",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.2},
        arrowprops={"arrowstyle": "->", "color": COLOR_ORANGE, "lw": 1.3, "shrinkA": 2, "shrinkB": 6},
        zorder=6,
    )

    ax.text(2.85, 0.00035, "BF16 control", fontsize=10.2, color=COLOR_DARK, ha="right", va="bottom")
    ax.text(2.85, l1_no["d_mean_lddt"] + 0.00035, f"L1 no-res (0% PCIe): {l1_no['bond_outliers']}/{l1_no['angle_outliers']} outliers", fontsize=10.2, fontweight="bold", color=COLOR_RED, ha="right", va="bottom")
    ax.text(0.24, n7_no["d_mean_lddt"] - 0.0005, f"7NU0 no-res (0% PCIe): {n7_no['d_mean_lddt']:+.4f}", fontsize=10.0, color=COLOR_GRAY, ha="left", va="top")

    ax.set_xscale("log")
    ax.set_xlim(0.22, 3.0)
    ax.set_ylim(-0.0188, 0.0052)
    locs = [0.25, 0.4, 0.6, 1.0, 1.5, 2.5]
    ax.xaxis.set_major_locator(FixedLocator(locs))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.25%", "0.4%", "0.6%", "1.0%", "1.5%", "2.5%"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([-0.016, -0.012, -0.008, -0.004, 0.000, 0.004])
    ax.set_xlabel("Diffusion PCIe share vs. dense BF16 (%, log scale)")
    ax.set_ylabel("Delta mean lDDT vs. BF16 control")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=2, frameon=False, fontsize=10.6, columnspacing=1.2)
    fs.footnote(
        fig,
        "L1 keep 25% holds 0/0 outliers (3.99x cut vs base, R); 7NU0 skips CCP4 geometry (Mg ligand).",
    )
    return fs.save(fig, out_dir, stem)


def draw_trunk_sublayer_gating(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 4: Hardware-faithful 5x/blk MXFP8 trunk sublayer & depth gating (Gate 59-B)."""
    stem = "fig-empirical-trunk-sublayer-gating"
    fig, ax = plt.subplots(figsize=(11.0, 6.7))
    fig.subplots_adjust(left=0.105, right=0.97, top=0.73, bottom=0.20)

    subtitle = fs.settings(
        f"{data['gpu_name']} ({data['card_bus']})",
        data["samples"],
        data["passes"],
        data["steps"],
        "AF3 L1; 5x/blk MXFP8 Z_hi; 2,640 sublayers",
    )
    fs.header(fig, TITLES[stem], subtitle)

    rows = data["rows"]
    print(f"[{stem}] Gate 59-B 5x/blk trunk sublayer/depth gating:")
    for r in rows:
        print(f"  {r['label']:22s}: chained={r['chained_b']:.1f}b rc={r['rank_conf']:.4f} clash={r['clashes']:.1f}")

    ctrl_rc = data["ctrl_rank_conf"]
    ax.axhline(ctrl_rc, color=COLOR_DARK, ls="--", lw=1.7, zorder=2)
    ax.text(
        40.5,
        ctrl_rc - 0.0018,
        f"BF16 control: {ctrl_rc:.4f} (9.8 clashes, 144 b/blk host stream)",
        fontsize=10.5,
        fontweight="bold",
        color=COLOR_DARK,
        ha="right",
        va="top",
    )

    fail_rows = [r for r in rows if r["role"] == "fail"]
    dense_row = [r for r in rows if r["role"] == "dense"][0]

    ax.scatter(
        [r["chained_b"] for r in fail_rows],
        [r["rank_conf"] for r in fail_rows],
        color=COLOR_RED,
        marker="X",
        s=190,
        edgecolors="black",
        linewidths=1.0,
        label="Sublayer / depth skipping arms (all lose rank_conf)",
        zorder=4,
    )
    ax.scatter(
        [dense_row["chained_b"]],
        [dense_row["rank_conf"]],
        color=COLOR_GREEN,
        marker="o",
        s=220,
        edgecolors="black",
        linewidths=1.1,
        label="Dense 5x/blk MXFP8+INT4 EF (only lossless arm, 0/0)",
        zorder=5,
    )

    offsets = {
        "neg_mxfp8_all11_no_ef": ((2.2, 0.635), "left", "center"),
        "subq_blk_ef_trans": ((9.0, 0.697), "center", "bottom"),
        "subq_depth_tiered_5_0": ((12.0, 0.625), "center", "top"),
        "subq_depth_tiered_5_1_ron2": ((14.7, 0.688), "left", "bottom"),
        "subq_2x_trimul_trans": ((20.5, 0.654), "left", "center"),
        "subq_depth_tiered_5_1": ((19.6, 0.7135), "left", "center"),
    }
    for r in fail_rows:
        (tx, ty), ha, va = offsets[r["arm"]]
        txt = f"{r['label']}\n({r['rank_conf']:.4f}, {r['clashes']:.1f} clashes)"
        ax.annotate(
            txt,
            xy=(r["chained_b"], r["rank_conf"]),
            xytext=(tx, ty),
            fontsize=9.8,
            color=COLOR_RED,
            fontweight="bold" if r["arm"] in ("neg_mxfp8_all11_no_ef", "subq_depth_tiered_5_1") else "normal",
            ha=ha,
            va=va,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
            arrowprops={"arrowstyle": "->", "color": COLOR_RED, "lw": 1.2, "shrinkA": 2, "shrinkB": 6},
            zorder=6,
        )

    ax.annotate(
        f"Dense 5x/blk MXFP8+INT4 EF\n{dense_row['rank_conf']:.4f} rank_conf, {dense_row['clashes']:.1f} clashes\n36.0 chained b/blk (4.00x PCIe cut, R)",
        xy=(dense_row["chained_b"], dense_row["rank_conf"]),
        xytext=(33.8, 0.742),
        fontsize=10.5,
        fontweight="bold",
        color=COLOR_GREEN,
        ha="right",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.5},
        arrowprops={"arrowstyle": "->", "color": COLOR_GREEN, "lw": 1.5, "shrinkA": 2, "shrinkB": 8},
        zorder=6,
    )

    ax.set_xlim(-2.0, 41.5)
    ax.set_ylim(0.608, 0.758)
    ax.set_xticks([0, 9, 18, 27, 36])
    ax.set_yticks([0.62, 0.65, 0.68, 0.71, 0.74])
    ax.set_xlabel("Chained host Z_lo PCIe traffic (bits per block, R)")
    ax.set_ylabel("L1 top ranking confidence (higher is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Line2D([0], [0], color="none", marker="X", ms=10, mfc=COLOR_RED, mec="black", label="Skipping schedules (rank_conf 0.6350 to 0.7108, clashes rise)"),
            Line2D([0], [0], color="none", marker="o", ms=10, mfc=COLOR_GREEN, mec="black", label="Dense 5x/blk EF (0.7363, 4.00x PCIe cut, 1.94x VRAM cut)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.15),
        ncol=1,
        frameon=False,
        fontsize=10.6,
    )
    fs.footnote(
        fig,
        "Dense 5x/blk EF anchor ran with IEEE FP32 matmul (BF16 L1 control shifts -0.0004 under TF32).",
    )
    return fs.save(fig, out_dir, stem)


def render_all(data_root: Path, out_dir: Path) -> list[Path]:
    root = Path(data_root)
    g58a2b3 = load_json(root / GATE58A2B3_REL)
    g58b1 = load_json(root / GATE58B1_REL)
    g58b2 = load_json(root / GATE58B2_REL)
    g59a1 = load_json(root / GATE59A1_REL)
    g59b = load_json(root / GATE59B_REL)

    fs.apply()
    paths: list[Path] = []
    paths.extend(draw_trunk_temporal(extract_trunk_temporal(g58b1), out_dir))
    paths.extend(draw_trunk_spatial(extract_trunk_spatial(g58b1, g58b2), out_dir))
    paths.extend(draw_diffusion_pruning(extract_diffusion_pruning(g58a2b3, g59a1), out_dir))
    paths.extend(draw_trunk_sublayer_gating(extract_trunk_sublayer_gating(g59b), out_dir))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    return render_all(args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
