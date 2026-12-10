"""Plot 17 standalone ResFold results figures for Note 04.3 (Gates 51-57, 59-A, and 2k-10k scaling).

Reads 12 audited JSON files under ``--data-root`` (default ``autoresearch/``) and writes
17 single-panel ``figures4papers`` PNG (300 dpi with header and footnotes) + header-free PDF
pairs into ``--out-dir`` (default ``autoresearch/figures/``):

Section 4.1 (Trunk pair state Z):
  1. ``fig-resfold-trunk-accuracy``
  2. ``fig-resfold-trunk-budget``
Section 4.2.1 (Diffusion accuracy & PCIe savings):
  3. ``fig-resfold-diff-geometry``
  4. ``fig-resfold-diff-pcie``
Section 4.2.2 (Diffusion co-execution & fused kernels):
  5. ``fig-resfold-diff-sparse-transfer``
  6. ``fig-resfold-diff-kernel-latency``
  7. ``fig-resfold-diff-200step-time``
Section 4.3 (Whole-model L1 E2E):
  8. ``fig-resfold-e2e-l1-time``
  9. ``fig-resfold-e2e-l1-memory``
Section 4.3.1 (2k to 10k real scaling):
 10. ``fig-resfold-scaling-trunk-memory``
 11. ``fig-resfold-scaling-trunk-time``
 12. ``fig-resfold-scaling-diff-memory``
 13. ``fig-resfold-scaling-diff-time``
Section 4.4 (384-head diffusion proof of concept):
 14. ``fig-resfold-head-tiering-accuracy``
 15. ``fig-resfold-head-tiering-kernel``
 16. ``fig-resfold-head-tiering-200step``
Section 4.5 (RTX 5090 add-on):
 17. ``fig-resfold-rtx5090-kernel``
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
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "autoresearch"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "figures"

GATE51_REL = Path("gate51-decdec/gate51_mx_decdec_28328.json")
GATE51_TAIL_REL = Path("gate51-decdec/gate51_mx_decdec_28482.json")
GATE52A_REL = Path("gate52-split-mantissa/gate52_a_28329.json")
GATE52B_REL = Path("gate52-split-mantissa/gate52_b_28330.json")
GATE53_REL = Path("gate53-coexec/gate53_coexec_28043.json")
GATE54B_PRO6000_REL = Path("gate54b-v2-kern/gate54b_v2_kern_28325.json")
GATE54B_5090_REL = Path("gate54b-v2-kern/gate54b_v2_kern_28112.json")
GATE56_REL = Path("gate56-e2e-decdec/gate56_e2e_L1_28481.json")
GATE57A_REL = Path("gate57-trunk-split/gate57a_trunk_28489.json")
LONG_SCALING_REL = Path("long-input-split-mantissa/long_input_split_mantissa_29393.json")
GATE59A1_REL = Path("gate59-fine-granularity-poc/gate59a1_diff_29219.json")
GATE59A2_REL = Path("gate59-fine-granularity-poc/gate59a2_kern_29218.json")

STEMS: tuple[str, ...] = (
    "fig-resfold-trunk-accuracy",
    "fig-resfold-trunk-budget",
    "fig-resfold-diff-geometry",
    "fig-resfold-diff-pcie",
    "fig-resfold-diff-sparse-transfer",
    "fig-resfold-diff-kernel-latency",
    "fig-resfold-diff-200step-time",
    "fig-resfold-e2e-l1-time",
    "fig-resfold-e2e-l1-memory",
    "fig-resfold-scaling-trunk-memory",
    "fig-resfold-scaling-trunk-time",
    "fig-resfold-scaling-diff-memory",
    "fig-resfold-scaling-diff-time",
    "fig-resfold-head-tiering-accuracy",
    "fig-resfold-head-tiering-kernel",
    "fig-resfold-head-tiering-200step",
    "fig-resfold-rtx5090-kernel",
)

TITLES: dict[str, str] = {
    "fig-resfold-trunk-accuracy": "Trunk residual quantization accuracy on L1",
    "fig-resfold-trunk-budget": "Trunk GPU base footprint and host PCIe bits",
    "fig-resfold-diff-geometry": "Diffusion covalent bond outliers on L1",
    "fig-resfold-diff-pcie": "Diffusion PCIe traffic vs. dense BF16 on L1",
    "fig-resfold-diff-sparse-transfer": "Sparse 3D tile transfer vs. dense Gen5 BF16 copy",
    "fig-resfold-diff-kernel-latency": "Fused diffusion kernel latency on RTX PRO 6000",
    "fig-resfold-diff-200step-time": "Projected 200-step diffusion kernel time at 8k",
    "fig-resfold-e2e-l1-time": "Real AF3 L1 diffusion and heads time",
    "fig-resfold-e2e-l1-memory": "Real AF3 L1 diffusion peak memory and cache",
    "fig-resfold-scaling-trunk-memory": "Trunk Z peak GPU memory across 2k to 10k",
    "fig-resfold-scaling-trunk-time": "Trunk Z per-block run time across 2k to 10k",
    "fig-resfold-scaling-diff-memory": "Production diffusion peak GPU memory across 2k to 10k",
    "fig-resfold-scaling-diff-time": "Production diffusion total time across 2k to 10k",
    "fig-resfold-head-tiering-accuracy": "Out-of-sample 384-head diffusion accuracy vs. PCIe",
    "fig-resfold-head-tiering-kernel": "Tiered 384-head low-noise kernel latency",
    "fig-resfold-head-tiering-200step": "Projected 200-step 384-head hybrid diffusion time",
    "fig-resfold-rtx5090-kernel": "Diffusion kernel latency on RTX 5090",
}

COLOR_CONTROL = fs.PALETTE["gray"]
COLOR_DARK = fs.PALETTE["dark"]
COLOR_INK = fs.PALETTE["ink"]
COLOR_NEUTRAL = fs.PALETTE["neutral"]
COLOR_OFFLOAD = fs.PALETTE["red_strong"]
COLOR_RED_MILD = fs.PALETTE["red_2"]
COLOR_ORANGE = fs.PALETTE["orange"]
COLOR_INT4 = fs.PALETTE["blue_main"]
COLOR_INT4_ALT = fs.PALETTE["blue_secondary"]
COLOR_GREEN = fs.PALETTE["green_4"]
COLOR_GREEN_MID = fs.PALETTE["green_3"]
COLOR_GREEN_LIGHT = fs.PALETTE["green_2"]
COLOR_GREEN_PALE = fs.PALETTE["green_1"]
COLOR_TEAL = fs.PALETTE["teal"]
COLOR_PURPLE = fs.PALETTE["purple"]

KERNEL_LENGTHS = (2048, 4096, 8192)
TRUNK_SCALING_KEYS = (("2048", "2k (L1)"), ("4096", "4k (9rvy)"), ("8192", "8k (9Z6Z)"), ("10240", "10k (9QX1)"))
DIFF_SCALING_KEYS = (("2k", "2k (L1)"), ("4k", "4k (9rvy)"), ("8k", "8k (9Z6Z)"), ("10k", "10k (9QX1)"))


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


def _doc_gpu_name(doc: dict[str, Any]) -> str:
    if doc.get("gpu_name"):
        return _short_gpu_name(str(doc["gpu_name"]))
    hw = doc.get("gpu_hw_state") or doc.get("gpu_hw_start") or {}
    if hw.get("gpu_name"):
        return _short_gpu_name(str(hw["gpu_name"]))
    raise ValueError("JSON document missing gpu_name")


def _short_bus(raw: str) -> str:
    bus = raw.strip()
    if bus.startswith("00000000:"):
        return bus[len("00000000:") :]
    return bus


def _parse_pcie_gen(hw: dict[str, Any]) -> int | None:
    rows = hw.get("nvidia_smi_rows") or []
    if not rows:
        return None
    parts = [p.strip() for p in str(rows[0]).split(",")]
    if len(parts) >= 4 and parts[3].isdigit():
        return int(parts[3])
    return None


def extract_trunk_z(g52a: dict[str, Any], g57a: dict[str, Any]) -> dict[str, Any]:
    """Extract L1 11-pass trunk residual quantization accuracy and bit budgets."""
    g1, g2 = _doc_gpu_name(g52a), _doc_gpu_name(g57a)
    if g1 != g2:
        raise ValueError(f"GPU mismatch between Gates 52-A ({g1}) and 57-A ({g2})")
    a52 = g52a["part_a_trunk"]["L1"]["arms"]
    a57 = g57a["targets"]["L1"]["arms"]
    if abs(float(a52["control_bf16"]["top_ranking_score"]) - float(a57["control_bf16"]["top_ranking_score"])) > 1e-6:
        raise ValueError("BF16 control ranking confidence mismatch between Gates 52-A and 57-A")

    arm_spec = (
        ("BF16 control", a57, "control_bf16", "control"),
        ("MXFP8 + INT4 EF", a57, "z_mxfp8_i4lo_sub_ef", "mxfp8_ef"),
        ("MXFP8 + INT4 restore", a57, "z_mxfp8_i4lo_sub_restore", "mxfp8_res"),
        ("INT4 + INT8 restore", a57, "z_i4hi_i8lo_sub_restore", "int4_i8"),
        ("INT4 + INT4 restore", a57, "z_i4hi_i4lo_sub_restore", "mild_drop"),
        ("MXFP8 blk (no EF)", a52, "z_mxfp8_blk_no_ef", "mild_drop"),
        ("MXFP8 sub (no EF)", a52, "z_mxfp8_sub_no_ef", "mild_drop"),
        ("INT4 FP32-EF (sub)", a52, "z_int4_sub_ef", "collapse"),
        ("INT4 (no EF)", a52, "z_int4_sub_no_ef", "collapse"),
    )
    acc_rows = []
    for label, src, key, role in arm_spec:
        arm = src[key]
        geom = arm.get("geometry") or {}
        rc = float(arm["top_ranking_score"])
        collapsed = rc < 0.0 or "skipped_reason" in geom
        acc_rows.append({
            "label": label,
            "arm": key,
            "role": role,
            "mean_lddt": float(arm["mean_lddt"]),
            "rank_conf": rc,
            "collapsed": collapsed,
            "bonds": None if collapsed else int(geom["max_bond_outliers"]),
            "angles": None if collapsed else int(geom["max_angle_outliers"]),
        })

    ctrl_b = a57["control_bf16"]["analytic_budget"]
    sweeps = float(ctrl_b["pcie_bits_per_block"]) / float(ctrl_b["gpu_bits"])
    if abs(sweeps - 9.0) > 1e-6:
        raise ValueError(f"Expected 9 BF16 host streaming sweeps per block, got {sweeps}")

    bud_spec = (
        ("BF16 /\nhost stream", "control_bf16", "control"),
        ("INT4 +\nINT8", "z_i4hi_i8lo_sub_restore", "int4_i8"),
        ("MXFP8 +\nINT4 res.", "z_mxfp8_i4lo_sub_restore", "mxfp8_res"),
        ("MXFP8 +\nINT4 EF", "z_mxfp8_i4lo_sub_ef", "mxfp8_ef"),
    )
    bud_rows = []
    for label, key, role in bud_spec:
        b = a57[key]["analytic_budget"]
        gb = float(b["gpu_bits"])
        pb = float(b["pcie_bits_per_block"])
        bud_rows.append({
            "label": label,
            "arm": key,
            "role": role,
            "gpu_bits": gb,
            "gpu_cut_x": float(ctrl_b["gpu_bits"]) / gb,
            "pcie_blk_bits": pb,
            "pcie_eff_bits": pb / sweeps,
            "pcie_cut_x": float(ctrl_b["pcie_bits_per_block"]) / pb,
        })

    return {
        "gpu": g1,
        "samples": int(g57a["num_samples"]),
        "passes": int(g57a["num_recycles"]) + 1,
        "steps": int(g57a["num_steps"]),
        "n_valid": int(g57a["targets"]["L1"]["valid_tokens"]),
        "ctrl_rc": float(a57["control_bf16"]["top_ranking_score"]),
        "acc_rows": acc_rows,
        "bud_rows": bud_rows,
    }


def extract_diff_acc_pcie(g51: dict[str, Any], g51_tail: dict[str, Any], g52b: dict[str, Any]) -> dict[str, Any]:
    """Extract L1 diffusion geometry outliers and effective PCIe traffic."""
    gpus = {_doc_gpu_name(g51), _doc_gpu_name(g51_tail), _doc_gpu_name(g52b)}
    if len(gpus) != 1:
        raise ValueError(f"GPU mismatch across Gate 51/52-B: {gpus}")
    a51 = g51["targets"]["L1"]["arms"]
    a51t = g51_tail["targets"]["L1"]["arms"]
    a52 = g52b["part_b_diffusion"]["L1"]["arms"]
    if len({int(a["control_bf16"]["geometry"]["max_bond_outliers"]) for a in (a51, a51t, a52)}) != 1:
        raise ValueError("BF16 control bond outlier mismatch across Gate 51/52-B")

    bond_spec = (
        ("BF16 control", a51, "control_bf16", "control"),
        ("INT4 base (0 PCIe)", a51, "l_int4_all200_nores", "int4_pass"),
        ("u2_max + 3D 16x16", a52, "decdec_u2max_s16_3d_r12_t16", "healed_3d"),
        ("INT3 + 3D 16x16", a52, "decdec_int3_s16_3d_r12_t16", "healed_3d"),
        ("MXFP4 + 3D 32x32", a51t, "decdec_mxfp4_s16_3d_r16", "healed_3d"),
        ("NVFP4 + 3D 32x32", a51, "decdec_nvfp4_s16_3d_r16", "healed_3d"),
        ("u2_max + 1D seq", a52, "decdec_u2max_s16_seq_matched", "seq_pass"),
        ("u2_max + static mag", a52, "decdec_u2max_s16_mag_matched", "fail_mild"),
        ("INT3 base", a52, "l_int3_all200_nores", "fail_mild"),
        ("NVFP4 base", a51, "l_nvfp4_all200_nores", "fail_mild"),
        ("NVFP4 + static mag", a51t, "decdec_nvfp4_s16_mag_matched", "fail_mild"),
        ("u2_max base", a52, "l_u2max_all200_nores", "fail_severe"),
        ("MXFP4 base", a51, "l_mxfp4_all200_nores", "fail_severe"),
    )
    bond_rows = []
    for label, src, key, role in bond_spec:
        arm = src[key]
        geom = arm["geometry"]
        bond_rows.append({
            "label": label,
            "arm": key,
            "role": role,
            "bonds": int(geom["max_bond_outliers"]),
            "angles": int(geom["max_angle_outliers"]),
            "mean_tm": float(arm["mean_tm_score"]),
        })

    pcie_spec = (
        ("Dense\nBF16", a51, "control_bf16", "dense"),
        ("NVFP4 +\n3D 32x32", a51, "decdec_nvfp4_s16_3d_r16", "nvfp4_3d"),
        ("MXFP4 +\n3D 32x32", a51t, "decdec_mxfp4_s16_3d_r16", "mxfp4_3d"),
        ("INT3 +\n3D 16x16", a52, "decdec_int3_s16_3d_r12_t16", "int3_3d"),
        ("u2_max +\n3D 16x16", a52, "decdec_u2max_s16_3d_r12_t16", "u2_3d"),
    )
    pcie_rows = []
    for label, src, key, role in pcie_spec:
        pct = float(src[key]["decdec_telemetry"]["eff_pcie_vs_bf16_pct"])
        if pct <= 0.0:
            raise ValueError(f"Expected positive PCIe share for {key}, got {pct}")
        pcie_rows.append({"label": label, "arm": key, "role": role, "pct": pct, "drop_x": 100.0 / pct})

    return {
        "gpu": next(iter(gpus)),
        "samples": int(g51["num_samples"]),
        "passes": int(g51["num_recycles"]) + 1,
        "steps": int(g51["num_steps"]),
        "n_valid": int(g51["targets"]["L1"]["valid_tokens"]),
        "bond_rows": bond_rows,
        "pcie_rows": pcie_rows,
    }


def extract_sparse_transfer(g53: dict[str, Any]) -> dict[str, Any]:
    """Extract Gate 53 Probe 2 sparse 3D tile transfer vs dense Gen5 BF16 copy."""
    hw = g53["gpu_hw_state"]
    rows_by_n = {
        int(r["n"]): r
        for r in g53["probe2_diff_sparse_vs_dense"]
        if r.get("case") == "real_3d_walk" and int(r["n"]) in KERNEL_LENGTHS
    }
    if len(rows_by_n) != len(KERNEL_LENGTHS):
        raise ValueError(f"Missing real_3d_walk rows in Gate 53: got {sorted(rows_by_n)}")
    out_rows = []
    for n in KERNEL_LENGTHS:
        r = rows_by_n[n]
        d = r["dense_bf16_h2d_1block"]
        s = r["sparse_total_1block"]
        out_rows.append({
            "n": n,
            "active_pct": float(r["active_frac"]) * 100.0,
            "sparse_mib": float(r["sparse_1block_mib"]),
            "dense_ms": float(d["median_ms"]),
            "dense_min": float(d["min_ms"]),
            "dense_max": float(d["max_ms"]),
            "sparse_ms": float(s["median_ms"]),
            "sparse_min": float(s["min_ms"]),
            "sparse_max": float(s["max_ms"]),
            "sp1_x": float(r["low_sigma_1block_speedup_vs_dense"]),
            "sp200_x": float(r["full_200step_transfer_speedup_vs_dense"]),
        })
    return {
        "gpu": _doc_gpu_name(g53),
        "pcie_gen": _parse_pcie_gen(hw),
        "repeats": int(g53["repeats"]),
        "rows": out_rows,
    }


def _extract_kern_stats(doc: dict[str, Any], series_keys: list[str]) -> dict[str, Any]:
    by_n = {int(r["n"]): r for r in doc["bench_rows"]}
    for n in KERNEL_LENGTHS:
        if n not in by_n:
            raise ValueError(f"Kernel benchmark missing N={n}")
    series: dict[str, list[dict[str, float]]] = {}
    repeats = int(by_n[2048]["per_block_ms"][series_keys[0]]["repeats"])
    for key in series_keys:
        series[key] = [
            {
                "n": float(n),
                "med": float(by_n[n]["per_block_ms"][key]["median_ms"]),
                "min": float(by_n[n]["per_block_ms"][key]["min_ms"]),
                "max": float(by_n[n]["per_block_ms"][key]["max_ms"]),
            }
            for n in KERNEL_LENGTHS
        ]
    return {
        "gpu": _doc_gpu_name(doc),
        "pcie_gen": _parse_pcie_gen(doc["gpu_hw_state"]),
        "repeats": repeats,
        "series": series,
        "rec_8k": by_n[8192]["recomputed_200step_24blk_s"],
        "pb_8k": by_n[8192]["per_block_ms"],
    }


def extract_e2e_l1(g56: dict[str, Any]) -> dict[str, Any]:
    """Extract real AF3 L1 diffusion + heads wall time and peak VRAM."""
    arms = g56["arms"]
    ctrl = arms["control_bf16_resident"]
    ctrl_diff = float(ctrl["diff_and_heads_s"])
    ctrl_tot = ctrl_diff + float(ctrl["pack_s"])

    time_spec = (
        ("BF16\nresident", "control_bf16_resident", "control"),
        ("INT4\n(TF32)", "real_v2_int4_tf32", "int4_tf32"),
        ("INT4\n(BF16 QKV)", "real_v2_int4_bf16qkv", "int4_bf16"),
        ("u2_max + 3D\n(TF32)", "real_v2_u2max_3d_tf32", "u2_tf32"),
        ("u2_max + 3D\n(BF16 QKV)", "real_v2_u2max_3d_bf16qkv", "u2_bf16"),
    )
    time_rows = []
    for label, key, role in time_spec:
        a = arms[key]
        diff_s = float(a["diff_and_heads_s"])
        pack_s = float(a["pack_s"])
        tot_s = diff_s + pack_s
        time_rows.append({
            "label": label,
            "role": role,
            "diff_s": diff_s,
            "pack_s": pack_s,
            "tot_s": tot_s,
            "spd_diff": ctrl_diff / diff_s,
            "spd_tot": ctrl_tot / tot_s,
        })

    u2_a = arms["real_v2_u2max_3d_tf32"]
    ctrl_cache_mib = float(ctrl["live_cache_gpu_mib"])
    int4_cache_mib = float(arms["real_v2_int4_tf32"]["live_cache_gpu_mib"])
    u2_base_mib = float(u2_a["live_cache_gpu_mib"])
    u2_slab_mib = float(u2_a["telemetry"]["slab_gpu_mib"])
    u2_tot_mib = u2_base_mib + u2_slab_mib

    ctrl_pk = float(ctrl["diff_peak_allocated_gib"])
    int4_pk = float(arms["real_v2_int4_tf32"]["diff_peak_allocated_gib"])
    u2_pk = float(u2_a["diff_peak_allocated_gib"])
    cache_rows = [
        {"label": "BF16 resident", "role": "control", "cache_gib": ctrl_cache_mib / 1024.0, "cache_mib": ctrl_cache_mib, "peak_gib": ctrl_pk, "saved_gib": 0.0, "cut_x": 1.0},
        {"label": "INT4 (GPU only)", "role": "int4_tf32", "cache_gib": int4_cache_mib / 1024.0, "cache_mib": int4_cache_mib, "peak_gib": int4_pk, "saved_gib": ctrl_pk - int4_pk, "cut_x": ctrl_cache_mib / int4_cache_mib},
        {"label": "u2_max + 3D", "role": "u2_tf32", "cache_gib": u2_tot_mib / 1024.0, "cache_mib": u2_tot_mib, "peak_gib": u2_pk, "saved_gib": ctrl_pk - u2_pk, "cut_x": ctrl_cache_mib / u2_tot_mib},
    ]
    return {
        "gpu": _doc_gpu_name(g56),
        "n_valid": int(g56["n_valid"]),
        "bucket": int(g56["bucket"]),
        "samples": len(ctrl["samples"]),
        "heads_peak_gib": float(ctrl["heads_peak_allocated_gib"]),
        "time_rows": time_rows,
        "cache_rows": cache_rows,
    }


def extract_long_scaling(dlong: dict[str, Any]) -> dict[str, Any]:
    """Extract 2k to 10k Trunk Z (Part A) and Diffusion L (Part B) scaling."""
    pa = dlong["part_a_trunk"]
    pb = dlong["part_b_diffusion"]
    trunk_modes = ("bf16_resident", "bf16_host_offload", "mxfp8_i4lo", "int4_i8lo")
    diff_arms = ("bf16_resident", "bf16_host_offload", "packed_int4", "packed_u2max_3d")

    trunk_rows: dict[str, dict[str, Any]] = {}
    for nk, _ in TRUNK_SCALING_KEYS:
        modes = pa[nk]["modes"]
        trunk_rows[nk] = {m: modes[m] for m in trunk_modes}

    diff_rows: dict[str, dict[str, Any]] = {}
    for tk, _ in DIFF_SCALING_KEYS:
        arms = pb[tk]["arms"]
        diff_rows[tk] = {a: arms[a] for a in diff_arms}

    return {
        "gpu": _doc_gpu_name(dlong),
        "bus": _short_bus(str((dlong.get("gpu_hw_state") or {}).get("sf_card_bus", "38:00.0"))),
        "trunk_rows": trunk_rows,
        "diff_rows": diff_rows,
    }


def extract_head_tiering_accuracy(g59a1: dict[str, Any]) -> dict[str, Any]:
    """Extract Gate 59-A1 out-of-sample L1 384-head accuracy vs PCIe."""
    l1 = g59a1["targets"]["L1"]["arms"]
    arm_defs = (
        ("control_bf16", "BF16 control", "pass"),
        ("l_u2max_all200_nores", "u2_max (0% PCIe)", "severe"),
        ("u2max_3d_r12_t16_base", "all-384 3D base", "pass"),
        ("head_rand30_3d_t16", "random 30% heads", "severe"),
        ("head_cal_top30_3d_t16", "cal top-30% heads", "mild"),
        ("head_cal_top20_3d_t16", "cal top-20% heads", "severe"),
        ("head_online_top30_3d_t16", "online top-30% heads", "mild"),
        ("head_cal_tier_int4_15_3d_15", "cal 15% INT4 + 15% 3D", "mild"),
        ("u2max_3d_res_keep25", "all-384 keep-25% 3D", "pass"),
    )
    rows = []
    for key, label, tier in arm_defs:
        a = l1[key]
        g = a["geometry"]
        rows.append({
            "arm": key,
            "label": label,
            "tier": tier,
            "rc": float(a["top_ranking_score"]),
            "tm": float(a["mean_tm_score"]),
            "lddt": float(a["mean_lddt"]),
            "bonds": int(g["max_bond_outliers"]),
            "angles": int(g["max_angle_outliers"]),
            "pcie_pct": float(a["telemetry"]["eff_pcie_vs_bf16_pct"]),
        })
    return {
        "gpu": _doc_gpu_name(g59a1),
        "bus": _short_bus(str(g59a1["sf_card_bus"])),
        "samples": int(g59a1["num_samples"]),
        "passes": int(g59a1["num_recycles"]) + 1,
        "steps": int(g59a1["num_steps"]),
        "rows": rows,
    }


def extract_head_tiering_kernels(g59a2: dict[str, Any]) -> dict[str, Any]:
    """Extract Gate 59-A2 384-head kernel latencies and 200-step hybrid projections."""
    l1_cell = g59a2["real_l1_cell"]
    l1_t = l1_cell["timing_ms"]
    by_n = {int(r["n"]): r for r in g59a2["bench_rows"]}
    for n in KERNEL_LENGTHS:
        if n not in by_n:
            raise ValueError(f"Gate 59-A2 missing N={n}")

    modal_rows = [{"label": "Real L1\n(b12)", "stats": l1_t, "spd_x": float(l1_cell["speedups_higher_is_faster"]["unified_vs_v2_u2res_x"])}]
    for n, tag in ((2048, "Chain 2k"), (4096, "Chain 4k"), (8192, "Chain 8k")):
        r = by_n[n]
        modal_rows.append({
            "label": tag,
            "stats": r["single_block_modal_ms"],
            "spd_x": float(r["speedups_higher_is_faster"]["modal_unified_vs_v2_u2res_x"]),
        })

    step200_rows = []
    for n, tag in ((2048, "N = 2,048"), (4096, "N = 4,096"), (8192, "N = 8,192")):
        r = by_n[n]
        proj = r["projected_200step_24blk_s"]
        full = r["full_24blk_step_ms"]
        hybrid_s = (
            132.0 * float(full["tiered_sliced_high_24blk"]["median_ms"])
            + 68.0 * float(full["tiered_unified_low_pipelined_24blk"]["median_ms"])
        ) / 1000.0
        step200_rows.append({
            "n": n,
            "label": tag,
            "offload_s": float(proj["bf16_hoststack_pipelined_s"]),
            "uniform_s": float(proj["v2_decdec_pipelined_s"]),
            "unified_s": float(proj["tiered_unified_pipelined_s"]),
            "sliced_s": float(proj["tiered_sliced_pipelined_s"]),
            "hybrid_s": hybrid_s,
            "bf16_s": float(proj["bf16_resident_s"]),
        })

    return {
        "gpu": _doc_gpu_name(g59a2),
        "bus": _short_bus(str(g59a2["sf_card_bus"])),
        "repeats": int(l1_t["bf16_resident"]["repeats"]),
        "modal_rows": modal_rows,
        "step200_rows": step200_rows,
    }


def _draw_log_whisker_lines(
    ax,
    gpu_data: dict[str, Any],
    specs: list[tuple[str, str, str, str, str]],
    *,
    ylim: tuple[float, float],
    ylabel: str,
) -> None:
    """Shared log-scale line plotter with repeat min-max error bars for kernel latencies."""
    xs = np.array(KERNEL_LENGTHS, dtype=float)
    x_pos = np.arange(len(xs), dtype=float)
    for idx, (key, label, color, ls, marker) in enumerate(specs):
        pts = gpu_data["series"][key]
        meds = np.array([p["med"] for p in pts])
        mins = np.array([p["min"] for p in pts])
        maxs = np.array([p["max"] for p in pts])
        yerr = np.vstack([np.maximum(meds - mins, 0.0), np.maximum(maxs - meds, 0.0)])
        shift = (idx - (len(specs) - 1) / 2.0) * 0.025
        ax.plot(
            x_pos + shift,
            meds,
            color=color,
            ls=ls,
            marker=marker,
            lw=2.5,
            ms=8.0,
            mec="black",
            mew=0.9,
            label=label,
            zorder=4,
        )
        ax.errorbar(
            x_pos + shift,
            meds,
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=1.4,
            capsize=3.0,
            zorder=3,
        )

    ax.set_yscale("log")
    ax.set_xlim(-0.45, len(xs) - 0.15)
    ax.set_ylim(*ylim)
    yticks = [0.5, 1, 2, 5, 10, 20, 50]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yticks]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"N = {int(n):,}" for n in xs])
    ax.set_xlabel("Sequence length N (tokens)")
    ax.set_ylabel(ylabel)
    fs.light_grid(ax, axis="y")


def draw_trunk_accuracy(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-trunk-accuracy"
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=0.235, right=0.96, top=0.73, bottom=0.20)
    subtitle = fs.settings(data["gpu"], data["samples"], data["passes"], data["steps"], f"AF3 L1 (N={data['n_valid']:,}), zero fallback")
    fs.header(fig, TITLES[stem], subtitle)

    role_col = {
        "control": COLOR_CONTROL,
        "mxfp8_ef": COLOR_GREEN,
        "mxfp8_res": COLOR_GREEN_MID,
        "int4_i8": COLOR_INT4,
        "mild_drop": COLOR_RED_MILD,
        "collapse": COLOR_OFFLOAD,
    }
    rows = data["acc_rows"]
    ys = np.arange(len(rows), dtype=float)
    off, bh = 0.19, 0.34
    ax.axvline(data["ctrl_rc"], color=COLOR_DARK, ls="--", lw=1.6, zorder=2)

    for idx, r in enumerate(rows):
        c = role_col[r["role"]]
        ax.barh(idx - off, r["mean_lddt"], height=bh, color=c, edgecolor="black", lw=1.25, zorder=3)
        ax.text(r["mean_lddt"] + 0.015, idx - off, f"{r['mean_lddt']:.4f}", va="center", ha="left", fontsize=9.8, color=COLOR_INK)
        if not r["collapsed"]:
            ax.barh(idx + off, r["rank_conf"], height=bh, color=fs.tint(c, 0.45), edgecolor="black", lw=1.15, hatch="///", zorder=3)
            ax.text(
                r["rank_conf"] + 0.015,
                idx + off,
                f"{r['rank_conf']:.4f} ({r['bonds']}/{r['angles']})",
                va="center",
                ha="left",
                fontsize=9.6,
                fontweight="bold" if r["role"] in ("mxfp8_ef", "mxfp8_res", "int4_i8") else "normal",
                color=c if r["role"] in ("mxfp8_ef", "int4_i8") else COLOR_INK,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 0.6},
                zorder=6,
            )
        else:
            ax.text(0.02, idx + off, f"collapse (rank {r['rank_conf']:.1f})", va="center", ha="left", fontsize=9.8, fontweight="bold", color=COLOR_OFFLOAD)

    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(len(rows) - 0.35, -0.65)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=11.0)
    ax.set_xlabel("L1 accuracy / ranking confidence (higher is better)")
    fs.light_grid(ax, axis="x")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.1, label="Mean lDDT"),
            Patch(facecolor=fs.tint(COLOR_CONTROL, 0.45), edgecolor="black", lw=1.1, hatch="///", label="Top ranking confidence (0/0 = covalent outliers)"),
            Line2D([0], [0], color=COLOR_DARK, lw=1.6, ls="--", label=f"BF16 rank_conf ({data['ctrl_rc']:.4f})"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.15),
        ncol=2,
        frameon=False,
        fontsize=10.4,
    )
    fs.footnote(fig, "All >= 12.75-bit GPU+host arms beat BF16 ranking confidence with 0/0 bond and angle outliers.")
    return fs.save(fig, out_dir, stem)


def draw_trunk_budget(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-trunk-budget"
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.73, bottom=0.20)
    subtitle = fs.settings(data["gpu"], data["samples"], data["passes"], data["steps"], "Analytic trunk bits vs 144 b/blk BF16 stream (R)")
    fs.header(fig, TITLES[stem], subtitle)

    role_col = {"control": COLOR_CONTROL, "int4_i8": COLOR_INT4, "mxfp8_res": COLOR_GREEN_MID, "mxfp8_ef": COLOR_GREEN}
    rows = data["bud_rows"]
    xs = np.arange(len(rows), dtype=float)
    w = 0.36

    for idx, r in enumerate(rows):
        c = role_col[r["role"]]
        ax.bar(idx - w / 2, r["gpu_bits"], width=w * 0.90, color=c, edgecolor="black", lw=1.4, zorder=3)
        ax.bar(idx + w / 2, r["pcie_eff_bits"], width=w * 0.90, color=fs.tint(c, 0.45), edgecolor="black", lw=1.4, hatch="///", zorder=3)
        gb_lbl = f"{r['gpu_bits']:g}b" if idx == 0 else f"{r['gpu_bits']:g}b\n{r['gpu_cut_x']:.2f}x\nVRAM"
        pb_lbl = f"{r['pcie_eff_bits']:.1f}b" if idx == 0 else f"{r['pcie_eff_bits']:.1f}b\n{r['pcie_cut_x']:.2f}x\nPCIe"
        ax.text(idx - w / 2, r["gpu_bits"] + 0.35, gb_lbl, ha="center", va="bottom", fontsize=9.2, fontweight="bold" if idx else "normal", color=c if idx else COLOR_INK)
        ax.text(idx + w / 2, r["pcie_eff_bits"] + 0.35, pb_lbl, ha="center", va="bottom", fontsize=9.2, fontweight="bold" if idx else "normal", color=c if idx else COLOR_INK)

    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 21.5)
    ax.set_yticks([0, 4, 8, 12, 16, 20])
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"].replace("\n", " ") for r in rows])
    ax.set_ylabel("Effective bits per pair entry (analytic, R)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.1, label="GPU Z_hi footprint (bits/entry)"),
            Patch(facecolor=fs.tint(COLOR_CONTROL, 0.45), edgecolor="black", lw=1.1, hatch="///", label="Host Z_lo PCIe traffic (eff. bits/sweep vs 144 b/blk BF16)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.14),
        ncol=1,
        frameon=False,
        fontsize=10.6,
    )
    fs.footnote(fig, "Compact 4-bit host residuals shrink host error-feedback RAM 7.11x below FP32 buffers (R).")
    return fs.save(fig, out_dir, stem)


def draw_diff_geometry(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-diff-geometry"
    fig, ax = plt.subplots(figsize=(11.4, 6.9))
    fig.subplots_adjust(left=0.225, right=0.96, top=0.73, bottom=0.20)
    subtitle = fs.settings(data["gpu"], data["samples"], data["passes"], data["steps"], f"AF3 L1 (N={data['n_valid']:,}), Gates 51 & 52-B")
    fs.header(fig, TITLES[stem], subtitle)

    role_col = {
        "control": COLOR_CONTROL,
        "int4_pass": COLOR_INT4,
        "healed_3d": COLOR_GREEN,
        "seq_pass": COLOR_TEAL,
        "fail_mild": COLOR_RED_MILD,
        "fail_severe": COLOR_OFFLOAD,
    }
    rows = data["bond_rows"]
    ys = np.arange(len(rows), dtype=float)
    cnts = [r["bonds"] for r in rows]
    cols = [role_col[r["role"]] for r in rows]

    ax.barh(ys, cnts, height=0.64, color=cols, edgecolor="black", lw=1.3, zorder=3)
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.55)
    ax.set_xlim(0, 120000)
    ax.set_ylim(len(rows) - 0.35, -0.65)
    ax.set_xticks([0, 1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0", "1", "10", "100", "1,000", "10,000"])
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=10.8)
    ax.set_xlabel("Max L1 bond outliers across 5 samples (symlog)")
    fs.light_grid(ax, axis="x")

    for idx, r in enumerate(rows):
        b = r["bonds"]
        c = cols[idx]
        if b == 0:
            ax.scatter([0.0], [idx], s=70, color=c, edgecolor="black", lw=1.1, zorder=5, clip_on=False)
            ax.text(0.28, idx, "0/0 bond/angle PASS", va="center", ha="left", fontsize=10.0, fontweight="bold", color=c)
        else:
            x_t = b * 1.35 if b >= 10 else b + 0.45
            b_word = "bond" if b == 1 else "bonds"
            extra = f" (TM {r['mean_tm']:.3f})" if b >= 17 else ""
            ax.text(x_t, idx, f"{b:,} {b_word} / {r['angles']} ang{extra}", va="center", ha="left", fontsize=9.6, fontweight="bold" if b >= 17 else "normal", color=COLOR_INK)

    ax.legend(
        handles=[
            Patch(facecolor=COLOR_INT4, edgecolor="black", lw=1.1, label="GPU-only INT4 pass (0/0)"),
            Patch(facecolor=COLOR_GREEN, edgecolor="black", lw=1.1, label="3D tile-healed pass (0/0)"),
            Patch(facecolor=COLOR_OFFLOAD, edgecolor="black", lw=1.1, label="Unhealed / static mag fail (broken bonds)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.15),
        ncol=2,
        frameon=False,
        fontsize=10.4,
    )
    fs.footnote(fig, "Standalone NVFP4, MXFP4, and u2_max keep TM-score 0.818-0.838 yet break 17 to 1,868 bonds.")
    return fs.save(fig, out_dir, stem)


def draw_diff_pcie(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-diff-pcie"
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.77, bottom=0.20)
    subtitle = fs.settings(data["gpu"], data["samples"], data["passes"], data["steps"], f"AF3 L1 (N={data['n_valid']:,}), all passing 0/0 arms")
    fs.header(fig, TITLES[stem], subtitle)

    p_col = {"dense": COLOR_CONTROL, "nvfp4_3d": COLOR_GREEN_PALE, "mxfp4_3d": COLOR_GREEN_LIGHT, "int3_3d": COLOR_GREEN_MID, "u2_3d": COLOR_GREEN}
    rows = data["pcie_rows"]
    xs = np.arange(len(rows), dtype=float)
    pcts = [r["pct"] for r in rows]
    ax.bar(xs, pcts, width=0.55, color=[p_col[r["role"]] for r in rows], edgecolor="black", lw=1.5, zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0.4, 420.0)
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(["1%", "10%", "100%"])
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"].replace("\n", " ") for r in rows], fontsize=10.4)
    ax.set_ylabel("Effective PCIe bytes vs. dense BF16 (%, log)")
    fs.light_grid(ax, axis="y")

    for idx, r in enumerate(rows):
        p_txt = f"{r['pct']:.1f}%" if r["pct"] >= 10.0 else f"{r['pct']:.3f}%"
        d_txt = "1.0x" if idx == 0 else f"{r['drop_x']:.1f}x drop"
        ax.text(idx, r["pct"] * 1.18, f"{p_txt}\n{d_txt}", ha="center", va="bottom", fontsize=10.6, fontweight="bold" if idx else "normal", color=COLOR_GREEN if r["role"] == "u2_3d" else COLOR_INK)

    ax.text(
        2.7,
        95.0,
        "INT4 GPU-only tier:\n0.0% PCIe · 3.56x VRAM cut (R)\n0/0 covalent outliers",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=COLOR_INT4,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": fs.tint(COLOR_INT4, 0.08), "edgecolor": COLOR_INT4, "lw": 1.5},
        zorder=6,
    )
    fs.footnote(fig, "u2_max + 16x16 3D heals 170 broken bonds to 0/0 while shrinking PCIe traffic 87.9x (R).")
    return fs.save(fig, out_dir, stem)


def draw_sparse_transfer(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-diff-sparse-transfer"
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.74, bottom=0.20)
    gen = f"PCIe Gen{data['pcie_gen']}" if data["pcie_gen"] else "PCIe Gen5"
    subtitle = fs.settings(f"{data['gpu']} ({gen})", None, None, None, f"Gate 53 Probe 2 (1-blk median, {data['repeats']} repeats)")
    fs.header(fig, TITLES[stem], subtitle)

    rows = data["rows"]
    xs = np.arange(len(rows), dtype=float)
    w = 0.34
    d_med = np.array([r["dense_ms"] for r in rows])
    d_err = np.vstack([d_med - [r["dense_min"] for r in rows], [r["dense_max"] for r in rows] - d_med])
    s_med = np.array([r["sparse_ms"] for r in rows])
    s_err = np.vstack([s_med - [r["sparse_min"] for r in rows], [r["sparse_max"] for r in rows] - s_med])

    ax.bar(xs - w / 2, d_med, width=w * 0.90, color=COLOR_OFFLOAD, edgecolor="black", lw=1.4, label="Dense BF16 Gen5 copy (52.3-52.4 GiB/s)", zorder=3)
    ax.errorbar(xs - w / 2, d_med, yerr=d_err, fmt="none", ecolor="black", elinewidth=1.4, capsize=3.5, zorder=4)
    ax.bar(xs + w / 2, s_med, width=w * 0.90, color=COLOR_GREEN, edgecolor="black", lw=1.4, label="Sparse 3D gather + index/24 + Gen5 DMA", zorder=3)
    ax.errorbar(xs + w / 2, s_med, yerr=s_err, fmt="none", ecolor="black", elinewidth=1.4, capsize=3.5, zorder=4)

    for idx, r in enumerate(rows):
        ax.text(idx - w / 2, r["dense_max"] * 1.15, f"{r['dense_ms']:.2f} ms", ha="center", va="bottom", fontsize=10.2, color=COLOR_OFFLOAD, fontweight="bold")
        ax.text(
            idx + w / 2,
            r["sparse_max"] * 1.18,
            f"{r['sparse_ms']:.2f} ms\n{r['sp1_x']:.2f}x (1-blk)\n{r['sp200_x']:.1f}x (200st)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            color=COLOR_GREEN,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
            zorder=5,
        )

    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0.2, 160.0)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"N = {r['n']:,}\n({r['active_pct']:.1f}% 3D tiles, {r['sparse_mib']:.1f} MiB)" for r in rows])
    ax.set_xlabel("Sequence length N and O(1/N) active 3D tile share")
    ax.set_ylabel("Transfer time per block (ms, log)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=2, frameon=False, fontsize=10.6)
    fs.footnote(fig, "Sparse total beats host CPU Split-K at S=5 by 61.21x at 8k (3.59 vs 219.68 ms, R).")
    return fs.save(fig, out_dir, stem)


def draw_pro6000_kernel_latency(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-diff-kernel-latency"
    fig, ax = plt.subplots(figsize=(11.0, 6.7))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.71, bottom=0.20)
    gen = f"PCIe Gen{data['pcie_gen']}" if data["pcie_gen"] else "PCIe Gen5"
    subtitle = fs.settings(f"{data['gpu']} ({gen})", 5, None, None, f"H=16, D=48, 1-blk median ({data['repeats']} repeats)")
    fs.header(fig, TITLES[stem], subtitle)

    specs = [
        ("bf16_hoststack_pipelined", "BF16 offload (pipe)", COLOR_OFFLOAD, "-", "X"),
        ("v2_r3_int4", "v2 INT4 (rows=3, spill)", COLOR_RED_MILD, ":", "v"),
        ("v2_r1_u2max_decdec_pipelined", "v2 u2_max pipe (low-sigma)", COLOR_GREEN, "-", "s"),
        ("bf16_resident", "BF16 resident", COLOR_CONTROL, "--", "^"),
        ("v2_r1_int4", "v2 INT4 (rows=1)", COLOR_INT4, "-", "o"),
        ("bf16_resident_grouped", "BF16 resident (grouped)", COLOR_DARK, ":", "D"),
    ]
    _draw_log_whisker_lines(ax, data, specs, ylim=(0.35, 90.0), ylabel="Per-block latency (ms, log)")

    pb = data["pb_8k"]
    off_8k = float(pb["bf16_hoststack_pipelined"]["median_ms"])
    res_8k = float(pb["bf16_resident"]["median_ms"])
    i4_8k = float(pb["v2_r1_int4"]["median_ms"])
    r3_8k = float(pb["v2_r3_int4"]["median_ms"])
    u2_8k = float(pb["v2_r1_u2max_decdec_pipelined"]["median_ms"])

    ax.annotate(f"v2 INT4: {i4_8k:.2f} ms\n{off_8k / i4_8k:.2f}x offload\n{res_8k / i4_8k:.2f}x BF16 res", xy=(2.0, i4_8k), xytext=(2.12, 2.8), fontsize=10.0, fontweight="bold", color=COLOR_INT4, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0}, arrowprops={"arrowstyle": "->", "color": COLOR_INT4, "lw": 1.4}, zorder=6)
    ax.annotate(f"rows=3 spill: {r3_8k:.2f} ms\n({r3_8k / i4_8k:.2f}x slower)", xy=(2.0, r3_8k), xytext=(2.12, 27.0), fontsize=10.0, fontweight="bold", color=COLOR_OFFLOAD, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0}, arrowprops={"arrowstyle": "->", "color": COLOR_OFFLOAD, "lw": 1.4}, zorder=6)
    ax.annotate(f"u2_max pipe: {u2_8k:.2f} ms\n(5.28x less VRAM, R)", xy=(2.02, u2_8k), xytext=(2.12, 11.5), fontsize=10.0, fontweight="bold", color=COLOR_GREEN, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0}, arrowprops={"arrowstyle": "->", "color": COLOR_GREEN, "lw": 1.3}, zorder=6)

    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=3, frameon=False, fontsize=10.2, columnspacing=1.0)
    fs.footnote(fig, "Whiskers span min-max across 9 repeats; 18/18 Level-1 accuracy checks pass (max rel L2 0.002858).")
    return fs.save(fig, out_dir, stem)


def draw_pro6000_200step(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-diff-200step-time"
    fig, ax = plt.subplots(figsize=(10.6, 6.7))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.77, bottom=0.20)
    subtitle = fs.settings(data["gpu"], 5, None, 200, "24 blocks at N=8,192 (recomputed 200-step time, R)")
    fs.header(fig, TITLES[stem], subtitle)

    rec = data["rec_8k"]
    off_s = float(rec["bf16_hoststack_pipelined_s"])
    bars = [
        ("BF16\nhost offload", off_s, COLOR_OFFLOAD, "1.00x"),
        ("v2 u2_max\n3-way pipe", float(rec["v2_r1_u2max_decdec_pipelined_s"]), COLOR_GREEN, f"{float(rec['v2_decdec_pipe_vs_hoststack_pipe_x']):.2f}x offload\n5.28x VRAM"),
        ("BF16\nresident", float(rec["bf16_resident_s"]), COLOR_CONTROL, f"{off_s / float(rec['bf16_resident_s']):.2f}x offload"),
        ("v2 INT4\n(rows=1)", float(rec["v2_r1_int4_s"]), COLOR_INT4, f"{float(rec['v2_int4_vs_hoststack_pipe_x']):.2f}x offload\n3.56x VRAM"),
        ("BF16\ngrouped", float(rec["bf16_resident_grouped_s"]), COLOR_DARK, f"{off_s / float(rec['bf16_resident_grouped_s']):.2f}x offload"),
    ]
    xs = np.arange(len(bars), dtype=float)
    ax.bar(xs, [b[1] for b in bars], width=0.56, color=[b[2] for b in bars], edgecolor="black", lw=1.4, zorder=3)
    for idx, (_lbl, sec, col, tag) in enumerate(bars):
        ax.text(idx, sec + 4.0, f"{sec:.2f} s\n{tag}", ha="center", va="bottom", fontsize=10.2, fontweight="bold" if col in (COLOR_INT4, COLOR_GREEN) else "normal", color=col if col in (COLOR_INT4, COLOR_GREEN) else COLOR_INK)

    ax.set_xlim(-0.55, len(bars) - 0.45)
    ax.set_ylim(0, 235)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel("Projected 200-step x 24-block time (s, R)")
    fs.light_grid(ax, axis="y")
    fs.footnote(fig, "u2_max pipeline splits 132 high-sigma GPU steps and 68 low-sigma Gen5 streamed steps.")
    return fs.save(fig, out_dir, stem)


def draw_e2e_l1_time(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-e2e-l1-time"
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.74, bottom=0.20)
    subtitle = fs.settings(data["gpu"], data["samples"], 11, 200, f"AF3 L1 (N={data['n_valid']:,}, bucket {data['bucket']:,}), cached BF16 trunk")
    fs.header(fig, TITLES[stem], subtitle)

    rcol = {"control": COLOR_CONTROL, "int4_tf32": COLOR_INT4, "int4_bf16": COLOR_INT4_ALT, "u2_tf32": COLOR_GREEN, "u2_bf16": COLOR_GREEN_MID}
    rows = data["time_rows"]
    xs = np.arange(len(rows), dtype=float)
    diffs = np.array([r["diff_s"] for r in rows])
    packs = np.array([r["pack_s"] for r in rows])
    cols = [rcol[r["role"]] for r in rows]

    ax.bar(xs, diffs, width=0.56, color=cols, edgecolor="black", lw=1.4, label="Diffusion + confidence heads (s)", zorder=3)
    ax.bar(xs, packs, bottom=diffs, width=0.56, color=[fs.tint(c, 0.40) for c in cols], edgecolor="black", lw=1.4, hatch="///", label="One-time cache pack overhead (s)", zorder=3)

    for idx, r in enumerate(rows):
        tag = f"{r['tot_s']:.2f} s" if idx == 0 else f"{r['diff_s']:.2f} s ({r['spd_diff']:.2f}x)\n+{r['pack_s']:.2f}s pack ({r['spd_tot']:.2f}x)"
        ax.text(idx, r["tot_s"] + 2.0, tag, ha="center", va="bottom", fontsize=9.8, fontweight="bold" if idx else "normal", color=cols[idx] if idx else COLOR_INK)

    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 104)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"].replace("\n", " ") for r in rows], fontsize=10.2)
    ax.set_ylabel("Wall-clock time (s, lower is faster)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.1, label="Diffusion + heads (0/0 outliers across all arms)"),
            Patch(facecolor=fs.tint(COLOR_CONTROL, 0.40), edgecolor="black", lw=1.1, hatch="///", label="One-time pack overhead (GPU INT4 0.40 s; Python u2_max 4.6 s)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.13),
        ncol=1,
        frameon=False,
        fontsize=10.4,
    )
    fs.footnote(fig, "All packed modes run diffusion 1.39x to 1.50x as fast as resident BF16 at 0/0 outliers.")
    return fs.save(fig, out_dir, stem)


def draw_e2e_l1_memory(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-e2e-l1-memory"
    fig, ax = plt.subplots(figsize=(10.6, 6.7))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.74, bottom=0.20)
    subtitle = fs.settings(data["gpu"], data["samples"], 11, 200, f"AF3 L1 (N={data['n_valid']:,}); PyTorch max_memory_allocated")
    fs.header(fig, TITLES[stem], subtitle)

    rcol = {"control": COLOR_CONTROL, "int4_tf32": COLOR_INT4, "u2_tf32": COLOR_GREEN}
    rows = data["cache_rows"]
    xs = np.arange(len(rows), dtype=float)
    caches = np.array([r["cache_gib"] for r in rows])
    others = np.array([r["peak_gib"] - r["cache_gib"] for r in rows])
    cols = [rcol[r["role"]] for r in rows]

    ax.bar(xs, caches, width=0.50, color=cols, edgecolor="black", lw=1.4, zorder=3)
    ax.bar(xs, others, bottom=caches, width=0.50, color=[fs.tint(c, 0.35) for c in cols], edgecolor="black", lw=1.4, hatch="..", zorder=3)
    ax.axhline(data["heads_peak_gib"], color=COLOR_DARK, ls="--", lw=1.6, zorder=4)
    ax.text(2.42, data["heads_peak_gib"] + 0.16, f"Confidence heads peak: {data['heads_peak_gib']:.3f} GiB (all arms identical)", ha="right", va="bottom", fontsize=10.4, fontweight="bold", color=COLOR_DARK)

    for idx, r in enumerate(rows):
        cache_lbl = f"{r['cache_mib']:.0f} MiB" if idx == 0 else f"{r['cache_mib']:.0f} MiB ({r['cut_x']:.2f}x)"
        ax.text(idx, r["cache_gib"] / 2, cache_lbl, ha="center", va="center", fontsize=10.2, fontweight="bold", color="white", zorder=5)
        if idx == 0:
            ax.text(idx, r["peak_gib"] - 0.85, f"{r['peak_gib']:.3f} GiB peak", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLOR_INK, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.5}, zorder=6)
        else:
            ax.text(idx, r["peak_gib"] + 0.16, f"{r['peak_gib']:.3f} GiB\n(-{r['saved_gib']:.3f} GiB)", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=cols[idx], zorder=6)

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 11.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows])
    ax.set_ylabel("Allocated GPU memory (GiB)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.1, label="Live logit cache (+ 10 MiB slab for u2_max)"),
            Patch(facecolor=fs.tint(COLOR_CONTROL, 0.35), edgecolor="black", lw=1.1, hatch="..", label="Activation + temporary buffers during diffusion"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.13),
        ncol=1,
        frameon=False,
        fontsize=10.4,
    )
    fs.footnote(fig, "Sole-owner cache free before confidence heads prevents any leak into heads VRAM peak.")
    return fs.save(fig, out_dir, stem)


def _draw_scaling_memory(
    data: dict[str, Any],
    *,
    stem: str,
    phase: str,
    specs: tuple[tuple[str, str, str], ...],
    key_pairs: tuple[tuple[str, str], ...],
    ylim: float,
    foot: str,
    out_dir: Path,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.73, bottom=0.20)
    subtitle = fs.settings(f"{data['gpu']} ({data['bus']}, exclusive)", None, None, None, "Real proteins (L1, 9rvy, 9Z6Z, 9QX1); PyTorch alloc vs resv")
    fs.header(fig, TITLES[stem], subtitle)

    rows = data["trunk_rows"] if phase == "trunk" else data["diff_rows"]
    xs = np.arange(len(key_pairs), dtype=float)
    w = 0.80 / len(specs)
    offs = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * w

    for s_idx, (mode, label, color) in enumerate(specs):
        x_bar = xs + offs[s_idx]
        for l_idx, (key, _) in enumerate(key_pairs):
            cell = rows[key][mode]
            if phase == "diff" and cell.get("status") == "oom":
                oom_alloc = float(cell["diff_peak_allocated_gib"])
                ax.bar(x_bar[l_idx], oom_alloc, width=w * 0.88, color=fs.tint(color, 0.25), edgecolor=COLOR_OFFLOAD, lw=1.6, hatch="xx", zorder=3)
                ax.text(x_bar[l_idx], oom_alloc + 1.5, f"OOM\n({oom_alloc:.1f})", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=COLOR_OFFLOAD)
                continue
            alloc = float(cell["peak_allocated_gib"] if phase == "trunk" else cell["diff_peak_allocated_gib"])
            resv = float(cell["peak_reserved_gib"] if phase == "trunk" else cell["diff_peak_reserved_gib"])
            ax.bar(x_bar[l_idx], alloc, width=w * 0.88, color=color, edgecolor="black", lw=1.2, label=label if l_idx == 0 else None, zorder=3)
            if resv > alloc:
                ax.bar(x_bar[l_idx], resv - alloc, bottom=alloc, width=w * 0.88, facecolor="none", edgecolor=color, lw=1.2, zorder=2)
            if l_idx >= 2:
                top_y = max(alloc, resv)
                ax.text(x_bar[l_idx], top_y + 1.1, f"{alloc:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold" if s_idx >= 2 else "normal", color=color if s_idx >= 2 else COLOR_INK)

    if phase == "diff":
        ax.axhline(94.97, color=COLOR_OFFLOAD, ls="--", lw=1.6, zorder=4)
        ax.text(0.05, 96.5, "Usable VRAM: 94.97 GiB", fontsize=10.4, fontweight="bold", color=COLOR_OFFLOAD, ha="left", va="bottom")

    ax.set_xlim(-0.55, len(key_pairs) - 0.45)
    ax.set_ylim(0, ylim)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in key_pairs])
    ax.set_xlabel("Real AlphaFold 3 target (sequence bucket)")
    ax.set_ylabel("Peak GPU memory (GiB)")
    fs.light_grid(ax, axis="y")

    handles = [Patch(facecolor=c, edgecolor="black", lw=1.1, label=lbl) for _, lbl, c in specs]
    handles.append(Patch(facecolor="white", edgecolor="black", lw=1.1, label="Unfilled cap = reserved VRAM"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=3, frameon=False, fontsize=9.8, columnspacing=0.9)
    fs.footnote(fig, foot)
    return fs.save(fig, out_dir, stem)


def draw_scaling_trunk_memory(data: dict[str, Any], out_dir: Path) -> list[Path]:
    return _draw_scaling_memory(
        data,
        stem="fig-resfold-scaling-trunk-memory",
        phase="trunk",
        specs=(
            ("bf16_resident", "BF16 (GPU)", COLOR_CONTROL),
            ("bf16_host_offload", "BF16 (CPU offload)", COLOR_RED_MILD),
            ("mxfp8_i4lo", "MXFP8 GPU + INT4 CPU", COLOR_INT4_ALT),
            ("int4_i8lo", "INT4 GPU + INT8 CPU", COLOR_INT4),
        ),
        key_pairs=TRUNK_SCALING_KEYS,
        ylim=66.0,
        foot="At 10k, MXFP8+INT4 cuts alloc -10.1 GiB (7.0 GiB host); INT4+INT8 cuts -15.5 GiB (13.3 GiB host).",
        out_dir=out_dir,
    )


def draw_scaling_diff_memory(data: dict[str, Any], out_dir: Path) -> list[Path]:
    return _draw_scaling_memory(
        data,
        stem="fig-resfold-scaling-diff-memory",
        phase="diff",
        specs=(
            ("bf16_resident", "BF16 (GPU)", COLOR_CONTROL),
            ("bf16_host_offload", "BF16 (CPU offload)", COLOR_RED_MILD),
            ("packed_int4", "INT4 GPU (0 CPU)", COLOR_INT4),
            ("packed_u2max_3d", "UINT2 GPU + INT4 CPU", COLOR_GREEN),
        ),
        key_pairs=DIFF_SCALING_KEYS,
        ylim=112.0,
        foot="At 10k, BF16 (GPU) OOMs; INT4 (58.7 GiB) and UINT2+INT4 (51.8 GiB, 6.35% 3D tiles) fit cleanly.",
        out_dir=out_dir,
    )


def draw_scaling_trunk_time(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-scaling-trunk-time"
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.73, bottom=0.20)
    subtitle = fs.settings(f"{data['gpu']} ({data['bus']}, exclusive)", None, None, None, "Layer-0 Pairformer block median s/blk (3 repeats)")
    fs.header(fig, TITLES[stem], subtitle)

    specs = (
        ("bf16_resident", "BF16 (GPU)", COLOR_CONTROL),
        ("bf16_host_offload", "BF16 (CPU offload)", COLOR_RED_MILD),
        ("mxfp8_i4lo", "MXFP8 GPU + INT4 CPU", COLOR_INT4_ALT),
        ("int4_i8lo", "INT4 GPU + INT8 CPU", COLOR_INT4),
    )
    rows = data["trunk_rows"]
    xs = np.arange(len(TRUNK_SCALING_KEYS), dtype=float)
    w = 0.80 / len(specs)
    offs = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * w

    for s_idx, (mode, label, color) in enumerate(specs):
        meds, lo_err, hi_err = [], [], []
        for l_idx, (key, _) in enumerate(TRUNK_SCALING_KEYS):
            c = rows[key][mode]
            med = float(c["median_s"])
            meds.append(med)
            lo_err.append(max(med - float(c["min_s"]), 0.0))
            hi_err.append(max(float(c["max_s"]) - med, 0.0))
            if s_idx >= 2:
                sp = float(c["speedup_vs_bf16_host_offload_x"])
                star = "*" if (key == "10240" and mode == "mxfp8_i4lo") else ""
                ax.text(xs[l_idx] + offs[s_idx], float(c["max_s"]) * 1.15, f"{sp:.2f}x{star}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=color)
        ax.bar(xs + offs[s_idx], meds, width=w * 0.88, color=color, edgecolor="black", lw=1.2, label=label, zorder=3)
        ax.errorbar(xs + offs[s_idx], meds, yerr=[lo_err, hi_err], fmt="none", ecolor="black", elinewidth=1.2, capsize=2.5, zorder=4)

    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(TRUNK_SCALING_KEYS) - 0.45)
    ax.set_ylim(0.06, 26.0)
    yticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yticks]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in TRUNK_SCALING_KEYS])
    ax.set_xlabel("Real AlphaFold 3 target (sequence bucket)")
    ax.set_ylabel("Median time per block (s, log)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=2, frameon=False, fontsize=10.2)
    fs.footnote(fig, "Ratios compare vs BF16 (CPU offload). *10k MXFP8+INT4 overlaps offload within 3-repeat spread.")
    return fs.save(fig, out_dir, stem)


def draw_scaling_diff_time(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-scaling-diff-time"
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.73, bottom=0.20)
    subtitle = fs.settings(f"{data['gpu']} ({data['bus']}, exclusive)", 5, None, 200, "Model.sample_diffusion total time (1 pass/arm)")
    fs.header(fig, TITLES[stem], subtitle)

    specs = (
        ("bf16_resident", "BF16 (GPU)", COLOR_CONTROL),
        ("bf16_host_offload", "BF16 (CPU offload)", COLOR_RED_MILD),
        ("packed_int4", "INT4 GPU (0 CPU)", COLOR_INT4),
        ("packed_u2max_3d", "UINT2 GPU + INT4 CPU", COLOR_GREEN),
    )
    rows = data["diff_rows"]
    xs = np.arange(len(DIFF_SCALING_KEYS), dtype=float)
    w = 0.80 / len(specs)
    offs = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * w

    for s_idx, (arm, label, color) in enumerate(specs):
        for l_idx, (key, _) in enumerate(DIFF_SCALING_KEYS):
            c = rows[key][arm]
            xb = xs[l_idx] + offs[s_idx]
            if c.get("status") == "oom":
                ax.text(xb, 18.0, "OOM", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=COLOR_OFFLOAD, rotation=90)
                continue
            tot = float(c["diffusion_total_s"])
            ax.bar(xb, tot, width=w * 0.88, color=color, edgecolor="black", lw=1.2, label=label if l_idx == 0 else None, zorder=3)
            if l_idx >= 2 and s_idx >= 1:
                if l_idx == 3 and s_idx >= 2:
                    sp = float(c["total_speedup_vs_bf16_host_x"])
                    ax.text(xb, tot + 6.0, f"{tot:.0f}s\n{sp:.2f}x\noffload", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=color)
                else:
                    ax.text(xb, tot + 6.0, f"{tot:.0f}s", ha="center", va="bottom", fontsize=9.0, fontweight="bold" if s_idx >= 2 else "normal", color=color if s_idx >= 2 else COLOR_INK)

    ax.set_xlim(-0.55, len(DIFF_SCALING_KEYS) - 0.45)
    ax.set_ylim(0, 540)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in DIFF_SCALING_KEYS])
    ax.set_xlabel("Real AlphaFold 3 target (sequence bucket)")
    ax.set_ylabel("Total 5 x 200 diffusion wall time (s)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=4, frameon=False, fontsize=9.8, columnspacing=0.9)
    fs.footnote(fig, "1 pass per arm (multi-repeat spread open). At 10k, both modes run 1.42x to 1.45x as fast as offload.")
    return fs.save(fig, out_dir, stem)


def draw_head_tiering_accuracy(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-head-tiering-accuracy"
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=0.105, right=0.965, top=0.73, bottom=0.20)
    subtitle = fs.settings(f"{data['gpu']} ({data['bus']})", data["samples"], data["passes"], data["steps"], "Gate 59-A1 unseen L1 (7NU0-calibrated tiers)")
    fs.header(fig, TITLES[stem], subtitle)

    by_arm = {r["arm"]: r for r in data["rows"]}
    ctrl_rc = by_arm["control_bf16"]["rc"]
    ax.axhline(ctrl_rc, color=COLOR_DARK, ls="--", lw=1.6, zorder=2)
    ax.text(1.22, ctrl_rc + 0.0012, f"BF16 control: {ctrl_rc:.4f} (100% PCIe, 0/0)", fontsize=10.2, fontweight="bold", color=COLOR_DARK, ha="right", va="bottom")

    t_style = {"pass": (COLOR_GREEN, "o", 170), "mild": (COLOR_ORANGE, "D", 145), "severe": (COLOR_OFFLOAD, "X", 175)}
    for r in data["rows"]:
        if r["arm"] == "control_bf16":
            continue
        col, mk, sz = t_style[r["tier"]]
        ax.scatter([r["pcie_pct"]], [r["rc"]], color=col, marker=mk, s=sz, edgecolors="black", linewidths=1.0, zorder=5)

    ann = {
        "head_cal_tier_int4_15_3d_15": ("cal 15% INT4 + 15% 3D\n(6.66x PCIe cut, 5/0)", (0.28, 0.7245), "left", COLOR_ORANGE),
        "u2max_3d_r12_t16_base": ("all-384 3D base\n(1.00x, 0/0 PASS)", (1.13, 0.7205), "right", COLOR_GREEN),
        "u2max_3d_res_keep25": ("all-384 keep-25% 3D\n(3.99x PCIe cut, 0/0 PASS)", (0.01, 0.7160), "left", COLOR_GREEN),
        "head_online_top30_3d_t16": ("online top-30% heads\n(3.35x cut, 3/0)", (0.52, 0.7150), "left", COLOR_ORANGE),
        "head_cal_top30_3d_t16": ("cal top-30% (5/0)", (0.52, 0.7045), "left", COLOR_ORANGE),
        "head_cal_top20_3d_t16": ("cal top-20%\n(29/18)", (0.01, 0.7045), "left", COLOR_OFFLOAD),
        "head_rand30_3d_t16": ("random 30%\n(105/10)", (0.52, 0.6930), "left", COLOR_OFFLOAD),
        "l_u2max_all200_nores": ("no residual\n(173/16)", (0.08, 0.6905), "left", COLOR_OFFLOAD),
    }
    for key, (txt, (tx, ty), ha, col) in ann.items():
        r = by_arm[key]
        ax.annotate(
            txt,
            xy=(r["pcie_pct"], r["rc"]),
            xytext=(tx, ty),
            fontsize=9.8,
            fontweight="bold" if r["tier"] == "pass" or key == "head_cal_tier_int4_15_3d_15" else "normal",
            color=col,
            ha=ha,
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2, "shrinkA": 2, "shrinkB": 6},
            zorder=6,
        )

    ax.set_xlim(-0.04, 1.25)
    ax.set_ylim(0.684, 0.735)
    ax.set_xlabel("Effective L1 PCIe traffic vs. dense BF16 (%, R)")
    ax.set_ylabel("L1 top ranking confidence (higher is better)")
    fs.light_grid(ax, axis="y")
    ax.legend(
        handles=[
            Line2D([0], [0], color="none", marker="o", ms=10, mfc=COLOR_GREEN, mec="black", label="Zero covalent outliers (0/0 PASS)"),
            Line2D([0], [0], color="none", marker="D", ms=9, mfc=COLOR_ORANGE, mec="black", label="Mild residual bond loss (3 to 5 bonds)"),
            Line2D([0], [0], color="none", marker="X", ms=10, mfc=COLOR_OFFLOAD, mec="black", label="Severe bond failure (>= 29 bonds)"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 1.15),
        ncol=2,
        frameon=False,
        fontsize=10.2,
    )
    fs.footnote(fig, "15% INT4 hot heads recover +0.0088 rank_conf; hard-dropping 70% of heads leaves 5 bond outliers.")
    return fs.save(fig, out_dir, stem)


def draw_head_tiering_kernel(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-head-tiering-kernel"
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.73, bottom=0.20)
    subtitle = fs.settings(f"{data['gpu']} ({data['bus']})", 5, None, None, f"Gate 59-A2 modal 1-blk ({data['repeats']} repeats; 58 INT4/57 3D/269 u2)")
    fs.header(fig, TITLES[stem], subtitle)

    specs = (
        ("v2_u2max_3d_all16", "Uniform u2_max + 3D", COLOR_CONTROL),
        ("poc_tiered_sliced_dispatch", "Tiered sliced dispatch", COLOR_TEAL),
        ("poc_tiered_unified_cta", "Tiered unified CTA", COLOR_INT4),
        ("bf16_resident", "BF16 resident", COLOR_DARK),
    )
    rows = data["modal_rows"]
    xs = np.arange(len(rows), dtype=float)
    w = 0.78 / len(specs)
    offs = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * w

    for s_idx, (key, label, col) in enumerate(specs):
        meds, lo_err, hi_err = [], [], []
        for idx, r in enumerate(rows):
            st = r["stats"][key]
            med = float(st["median_ms"])
            meds.append(med)
            lo_err.append(max(med - float(st["min_ms"]), 0.0))
            hi_err.append(max(float(st["max_ms"]) - med, 0.0))
            if key == "poc_tiered_unified_cta":
                ax.text(xs[idx] + offs[s_idx], float(st["max_ms"]) * 1.14, f"{med:.2f}\n{r['spd_x']:.2f}x", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=COLOR_INT4)
        ax.bar(xs + offs[s_idx], meds, width=w * 0.88, color=col, edgecolor="black", lw=1.2, label=label, zorder=3)
        ax.errorbar(xs + offs[s_idx], meds, yerr=[lo_err, hi_err], fmt="none", ecolor="black", elinewidth=1.2, capsize=2.5, zorder=4)

    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0.35, 28.0)
    yticks = [0.5, 1, 2, 5, 10, 20]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yticks]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"].replace("\n", " ") for r in rows])
    ax.set_xlabel("Workload (low-noise t_hat)")
    ax.set_ylabel("Median 1-block latency (ms, log)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=2, frameon=False, fontsize=10.4)
    fs.footnote(fig, "At 8k, unified CTA (7.511 ms) beats BF16 resident (7.550 ms) in 4.94x less VRAM (R).")
    return fs.save(fig, out_dir, stem)


def draw_head_tiering_200step(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-head-tiering-200step"
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.72, bottom=0.20)
    subtitle = fs.settings(f"{data['gpu']} ({data['bus']})", 5, None, 200, "24 blocks; hybrid = sliced high-sigma + unified low-sigma (R)")
    fs.header(fig, TITLES[stem], subtitle)

    specs = (
        ("offload_s", "BF16 offload (pipe)", COLOR_OFFLOAD),
        ("uniform_s", "Uniform u2_max + 3D", COLOR_CONTROL),
        ("unified_s", "Tiered unified CTA", COLOR_INT4_ALT),
        ("sliced_s", "Tiered sliced", COLOR_TEAL),
        ("hybrid_s", "Hybrid (sliced + unified)", COLOR_INT4),
        ("bf16_s", "BF16 resident", COLOR_DARK),
    )
    rows = data["step200_rows"]
    xs = np.arange(len(rows), dtype=float)
    w = 0.82 / len(specs)
    offs = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * w

    for s_idx, (key, label, col) in enumerate(specs):
        vals = [r[key] for r in rows]
        ax.bar(xs + offs[s_idx], vals, width=w * 0.88, color=col, edgecolor="black", lw=1.1, label=label, zorder=3)
        for l_idx, r in enumerate(rows):
            if key == "hybrid_s":
                sp_u = r["uniform_s"] / r["hybrid_s"]
                sp_o = r["offload_s"] / r["hybrid_s"]
                ax.text(xs[l_idx] + offs[s_idx], r["hybrid_s"] * 1.15, f"{r['hybrid_s']:.2f}s\n{sp_u:.2f}x unif\n{sp_o:.2f}x off", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=COLOR_INT4)
            elif key == "offload_s":
                ax.text(xs[l_idx] + offs[s_idx], r["offload_s"] * 1.12, f"{r['offload_s']:.1f}s", ha="center", va="bottom", fontsize=9.2, color=COLOR_OFFLOAD, fontweight="bold")

    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(1.5, 420.0)
    yticks = [2, 5, 10, 20, 50, 100, 200]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in yticks]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in rows])
    ax.set_xlabel("Sequence length N (synthetic chains, 24 blocks x 200 steps)")
    ax.set_ylabel("Projected 200-step diffusion time (s, log, R)")
    fs.light_grid(ax, axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.17), ncol=3, frameon=False, fontsize=10.0, columnspacing=0.9)
    fs.footnote(fig, "Hybrid dispatch runs sliced kernels on 132 high-sigma steps and unified CTA on 68 low-sigma steps.")
    return fs.save(fig, out_dir, stem)


def draw_rtx5090_kernel(data: dict[str, Any], out_dir: Path) -> list[Path]:
    stem = "fig-resfold-rtx5090-kernel"
    fig, ax = plt.subplots(figsize=(11.0, 6.7))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.71, bottom=0.20)
    gen = f"PCIe Gen{data['pcie_gen']}" if data["pcie_gen"] else "PCIe Gen5"
    subtitle = fs.settings(f"{data['gpu']} (fuse2, {gen})", 5, None, None, f"H=16, D=48, 1-blk median ({data['repeats']} repeats)")
    fs.header(fig, TITLES[stem], subtitle)

    specs = [
        ("bf16_hoststack_pipelined", "BF16 offload (pipe)", COLOR_OFFLOAD, "-", "X"),
        ("v2_r3_int4", "v2 INT4 (rows=3, spill)", COLOR_RED_MILD, ":", "v"),
        ("v2_r1_u2max", "v2 u2_max attn (rows=1)", COLOR_GREEN, "-", "s"),
        ("bf16_resident", "BF16 resident", COLOR_CONTROL, "--", "^"),
        ("bf16_resident_grouped", "BF16 resident (grouped)", COLOR_DARK, ":", "D"),
        ("v2_r1_int4", "v2 INT4 (rows=1)", COLOR_INT4, "-", "o"),
    ]
    _draw_log_whisker_lines(ax, data, specs, ylim=(0.35, 95.0), ylabel="Per-block latency (ms, log)")

    pb = data["pb_8k"]
    off_8k = float(pb["bf16_hoststack_pipelined"]["median_ms"])
    res_8k = float(pb["bf16_resident"]["median_ms"])
    grp_8k = float(pb["bf16_resident_grouped"]["median_ms"])
    i4_8k = float(pb["v2_r1_int4"]["median_ms"])
    r3_8k = float(pb["v2_r3_int4"]["median_ms"])

    ax.annotate(f"v2 INT4: {i4_8k:.2f} ms\n{off_8k / i4_8k:.2f}x offload\n{res_8k / i4_8k:.2f}x res, {grp_8k / i4_8k:.2f}x grp", xy=(2.0, i4_8k), xytext=(2.12, 3.2), fontsize=9.8, fontweight="bold", color=COLOR_INT4, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0}, arrowprops={"arrowstyle": "->", "color": COLOR_INT4, "lw": 1.4}, zorder=6)
    ax.annotate(f"rows=3 spill: {r3_8k:.2f} ms\n({r3_8k / i4_8k:.2f}x slower)", xy=(2.0, r3_8k), xytext=(2.12, 26.0), fontsize=10.0, fontweight="bold", color=COLOR_OFFLOAD, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0}, arrowprops={"arrowstyle": "->", "color": COLOR_OFFLOAD, "lw": 1.4}, zorder=6)

    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=3, frameon=False, fontsize=10.0, columnspacing=0.9)
    fs.footnote(fig, "All v2 INT4 wins over BF16 resident and grouped resolve outside 9-repeat intervals on RTX 5090.")
    return fs.save(fig, out_dir, stem)


def render_all(data_root: Path, out_dir: Path) -> list[Path]:
    root = Path(data_root)
    g51 = load_json(root / GATE51_REL)
    g51_tail = load_json(root / GATE51_TAIL_REL)
    g52a = load_json(root / GATE52A_REL)
    g52b = load_json(root / GATE52B_REL)
    g53 = load_json(root / GATE53_REL)
    g54_pro = load_json(root / GATE54B_PRO6000_REL)
    g54_5090 = load_json(root / GATE54B_5090_REL)
    g56 = load_json(root / GATE56_REL)
    g57a = load_json(root / GATE57A_REL)
    dlong = load_json(root / LONG_SCALING_REL)
    g59a1 = load_json(root / GATE59A1_REL)
    g59a2 = load_json(root / GATE59A2_REL)

    fs.apply()
    paths: list[Path] = []
    trunk_d = extract_trunk_z(g52a, g57a)
    paths.extend(draw_trunk_accuracy(trunk_d, out_dir))
    paths.extend(draw_trunk_budget(trunk_d, out_dir))

    diff_d = extract_diff_acc_pcie(g51, g51_tail, g52b)
    paths.extend(draw_diff_geometry(diff_d, out_dir))
    paths.extend(draw_diff_pcie(diff_d, out_dir))

    paths.extend(draw_sparse_transfer(extract_sparse_transfer(g53), out_dir))
    pro_kern_d = _extract_kern_stats(
        g54_pro,
        ["bf16_hoststack_pipelined", "bf16_resident", "bf16_resident_grouped", "v2_r1_int4", "v2_r1_u2max_decdec_pipelined", "v2_r3_int4"],
    )
    paths.extend(draw_pro6000_kernel_latency(pro_kern_d, out_dir))
    paths.extend(draw_pro6000_200step(pro_kern_d, out_dir))

    e2e_d = extract_e2e_l1(g56)
    paths.extend(draw_e2e_l1_time(e2e_d, out_dir))
    paths.extend(draw_e2e_l1_memory(e2e_d, out_dir))

    long_d = extract_long_scaling(dlong)
    paths.extend(draw_scaling_trunk_memory(long_d, out_dir))
    paths.extend(draw_scaling_trunk_time(long_d, out_dir))
    paths.extend(draw_scaling_diff_memory(long_d, out_dir))
    paths.extend(draw_scaling_diff_time(long_d, out_dir))

    paths.extend(draw_head_tiering_accuracy(extract_head_tiering_accuracy(g59a1), out_dir))
    ht_kern_d = extract_head_tiering_kernels(g59a2)
    paths.extend(draw_head_tiering_kernel(ht_kern_d, out_dir))
    paths.extend(draw_head_tiering_200step(ht_kern_d, out_dir))

    k5090_d = _extract_kern_stats(
        g54_5090,
        ["bf16_hoststack_pipelined", "bf16_resident", "bf16_resident_grouped", "v2_r1_int4", "v2_r1_u2max", "v2_r3_int4"],
    )
    paths.extend(draw_rtx5090_kernel(k5090_d, out_dir))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    return render_all(args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
