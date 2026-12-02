"""Plot measured Split-Mantissa trunk, diffusion accuracy, kernel speed, and end-to-end L1 results.

Reads the eight gate JSON files under ``--data-root`` (default ``autoresearch/``) and writes five
300 dpi PNG + header-free PDF pairs into ``--out-dir`` (default ``autoresearch/figures/``) using
the shared ``figstyle.py`` house style:
1. ``fig-split-mantissa-trunk-z``: RTX PRO 6000 L1 zero-heuristic trunk split-mantissa recovery.
2. ``fig-split-mantissa-accuracy-pcie``: RTX PRO 6000 L1 geometry healing and PCIe savings.
3. ``fig-split-mantissa-kernel-speed``: RTX PRO 6000 fused diffusion kernel latency and 200-step time.
4. ``fig-split-mantissa-e2e-l1``: RTX PRO 6000 real AF3 L1 diffusion speed and clean-peak memory.
5. ``fig-split-mantissa-rtx5090-addon``: RTX 5090 standalone rows=1 kernel latency and rows=3 spill.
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
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "autoresearch"
DEFAULT_OUT_DIR = REPO / "autoresearch" / "figures"

GATE51_REL = Path("gate51-decdec/gate51_mx_decdec_28328.json")
GATE51_TAIL_REL = Path("gate51-decdec/gate51_mx_decdec_28482.json")
GATE52A_REL = Path("gate52-split-mantissa/gate52_a_28329.json")
GATE52_REL = Path("gate52-split-mantissa/gate52_b_28330.json")
GATE54B_PRO6000_REL = Path("gate54b-v2-kern/gate54b_v2_kern_28325.json")
GATE54B_5090_REL = Path("gate54b-v2-kern/gate54b_v2_kern_28112.json")
GATE56_REL = Path("gate56-e2e-decdec/gate56_e2e_L1_28481.json")
GATE57A_REL = Path("gate57-trunk-split/gate57a_trunk_28489.json")

STEM_TRUNK_Z = "fig-split-mantissa-trunk-z"
STEM_ACC_PCIE = "fig-split-mantissa-accuracy-pcie"
STEM_KERNEL_SPEED = "fig-split-mantissa-kernel-speed"
STEM_E2E_L1 = "fig-split-mantissa-e2e-l1"
STEM_RTX5090_ADDON = "fig-split-mantissa-rtx5090-addon"

TITLE_TRUNK_Z = "Trunk split-mantissa recovery on L1"
TITLE_ACC_PCIE = "Diffusion geometry healing and PCIe savings"
TITLE_KERNEL_SPEED = "Diffusion kernel latency on RTX PRO 6000"
TITLE_E2E_L1 = "Real AF3 L1 diffusion speed and memory"
TITLE_RTX5090_ADDON = "Diffusion kernel latency on RTX 5090"

# Fixed series colors across all five figures, drawn exclusively from fs.PALETTE.
COLOR_CONTROL = fs.PALETTE["gray"]
COLOR_GROUPED = fs.PALETTE["dark"]
COLOR_OFFLOAD = fs.PALETTE["red_strong"]
COLOR_FAIL_SEVERE = fs.PALETTE["red_strong"]
COLOR_FAIL_MILD = fs.PALETTE["red_2"]
COLOR_SPILL = fs.PALETTE["red_2"]
COLOR_INT4 = fs.PALETTE["blue_main"]
COLOR_INT4_BF16 = fs.PALETTE["blue_secondary"]
COLOR_U2_3D = fs.PALETTE["green_4"]
COLOR_U2_VARIANT = fs.PALETTE["green_3"]
COLOR_NVFP4_3D = fs.PALETTE["green_2"]
COLOR_MXFP4_3D = fs.PALETTE["green_1"]
COLOR_SEQ_BASELINE = fs.PALETTE["teal"]

KERNEL_LENGTHS = (2048, 4096, 8192)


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


def _parse_pcie_max_gen(gpu_hw_state: dict) -> int | None:
    """Extract pcie.link.gen.max from nvidia_smi_rows (index 3) if present."""
    rows = gpu_hw_state.get("nvidia_smi_rows") or []
    if not rows:
        return None
    parts = [p.strip() for p in str(rows[0]).split(",")]
    if len(parts) >= 4 and parts[3].isdigit():
        return int(parts[3])
    return None


def extract_trunk_z(g52a: dict, g57a: dict) -> dict:
    """Extract L1 zero-heuristic trunk split-mantissa accuracy and analytic bit budgets."""
    l1_52a = g52a["part_a_trunk"]["L1"]
    l1_57a = g57a["targets"]["L1"]
    arms_52a = l1_52a["arms"]
    arms_57a = l1_57a["arms"]

    gpu_52a = _short_gpu_name(str(g52a["gpu_name"]))
    gpu_57a = _short_gpu_name(str(g57a["gpu_name"]))
    if gpu_52a != gpu_57a:
        raise ValueError(f"GPU mismatch between Gates 52-A ({gpu_52a}) and 57-A ({gpu_57a})")

    ctrl_52a = arms_52a["control_bf16"]
    ctrl_57a = arms_57a["control_bf16"]
    if abs(float(ctrl_52a["mean_lddt"]) - float(ctrl_57a["mean_lddt"])) > 1e-6:
        raise ValueError("BF16 control mean_lddt differs between Gates 52-A and 57-A")
    if abs(float(ctrl_52a["top_ranking_score"]) - float(ctrl_57a["top_ranking_score"])) > 1e-6:
        raise ValueError("BF16 control top_ranking_score differs between Gates 52-A and 57-A")

    arm_spec = [
        ("BF16 control", arms_57a, "control_bf16", "control"),
        ("MXFP8 + INT4 EF", arms_57a, "z_mxfp8_i4lo_sub_ef", "mxfp8_ef"),
        ("MXFP8 + INT4 restore", arms_57a, "z_mxfp8_i4lo_sub_restore", "mxfp8_res"),
        ("INT4 + INT8 restore", arms_57a, "z_i4hi_i8lo_sub_restore", "int4_i8"),
        ("INT4 + INT4 restore", arms_57a, "z_i4hi_i4lo_sub_restore", "mild_drop"),
        ("MXFP8 blk (no EF)", arms_52a, "z_mxfp8_blk_no_ef", "mild_drop"),
        ("MXFP8 sub (no EF)", arms_52a, "z_mxfp8_sub_no_ef", "mild_drop"),
        ("INT4 FP32-EF (sub)", arms_52a, "z_int4_sub_ef", "collapse"),
        ("INT4 (no EF)", arms_52a, "z_int4_sub_no_ef", "collapse"),
    ]
    accuracy_rows = []
    for label, source, arm_key, role in arm_spec:
        arm = source[arm_key]
        geom = arm.get("geometry") or {}
        rank_conf = float(arm["top_ranking_score"])
        collapsed = rank_conf < 0.0 or "skipped_reason" in geom
        accuracy_rows.append({
            "label": label,
            "arm": arm_key,
            "role": role,
            "mean_lddt": float(arm["mean_lddt"]),
            "rank_conf": rank_conf,
            "collapsed": collapsed,
            "max_bond_outliers": None if collapsed else int(geom["max_bond_outliers"]),
            "max_angle_outliers": None if collapsed else int(geom["max_angle_outliers"]),
        })

    # Analytic Z_hi GPU footprint and effective per-sweep Z_lo PCIe bits (BF16 host streaming = 9 sweeps x 16b = 144b).
    ctrl_budget = arms_57a["control_bf16"]["analytic_budget"]
    stream_bits_per_blk = float(ctrl_budget["pcie_bits_per_block"])
    ctrl_gpu_bits = float(ctrl_budget["gpu_bits"])
    sweeps_per_blk = stream_bits_per_blk / ctrl_gpu_bits
    if abs(sweeps_per_blk - 9.0) > 1e-6:
        raise ValueError(f"unexpected BF16 host streaming sweeps per block: {sweeps_per_blk}")

    budget_spec = [
        ("BF16 /\nhost stream", "control_bf16", "control"),
        ("INT4 +\nINT8", "z_i4hi_i8lo_sub_restore", "int4_i8"),
        ("MXFP8 +\nINT4 res.", "z_mxfp8_i4lo_sub_restore", "mxfp8_res"),
        ("MXFP8 +\nINT4 EF", "z_mxfp8_i4lo_sub_ef", "mxfp8_ef"),
    ]
    budget_rows = []
    for label, arm_key, role in budget_spec:
        bud = arms_57a[arm_key]["analytic_budget"]
        gpu_bits = float(bud["gpu_bits"])
        pcie_blk_bits = float(bud["pcie_bits_per_block"])
        pcie_eff_bits = pcie_blk_bits / sweeps_per_blk
        budget_rows.append({
            "label": label,
            "arm": arm_key,
            "role": role,
            "gpu_bits": gpu_bits,
            "gpu_cut_x": ctrl_gpu_bits / gpu_bits,
            "pcie_blk_bits": pcie_blk_bits,
            "pcie_eff_bits": pcie_eff_bits,
            "pcie_cut_x": stream_bits_per_blk / pcie_blk_bits,
        })

    return {
        "gpu_name": gpu_57a,
        "samples": int(g57a["num_samples"]),
        "passes": int(g57a["num_recycles"]) + 1,
        "steps": int(g57a["num_steps"]),
        "n_valid": int(l1_57a["valid_tokens"]),
        "ctrl_lddt": float(ctrl_57a["mean_lddt"]),
        "ctrl_rank_conf": float(ctrl_57a["top_ranking_score"]),
        "accuracy_rows": accuracy_rows,
        "budget_rows": budget_rows,
    }


def extract_accuracy_pcie(g51: dict, g51_tail: dict, g52: dict) -> dict:
    """Extract L1 geometry outliers and effective PCIe traffic from Gates 51 (28328 + 28482) and 52-B."""
    l1_51 = g51["targets"]["L1"]
    l1_51_tail = g51_tail["targets"]["L1"]
    l1_52 = g52["part_b_diffusion"]["L1"]
    arms_51 = l1_51["arms"]
    arms_51_tail = l1_51_tail["arms"]
    arms_52 = l1_52["arms"]

    ctrl_51_bond = int(arms_51["control_bf16"]["geometry"]["max_bond_outliers"])
    ctrl_tail_bond = int(arms_51_tail["control_bf16"]["geometry"]["max_bond_outliers"])
    ctrl_52_bond = int(arms_52["control_bf16"]["geometry"]["max_bond_outliers"])
    if len({ctrl_51_bond, ctrl_tail_bond, ctrl_52_bond}) != 1:
        raise ValueError(
            "BF16 control bond outliers differ between Gates 51 "
            f"({ctrl_51_bond}, {ctrl_tail_bond}) and 52-B ({ctrl_52_bond})"
        )

    gpu_51 = _short_gpu_name(str(g51["gpu_name"]))
    gpu_tail = _short_gpu_name(str(g51_tail["gpu_name"]))
    gpu_52 = _short_gpu_name(str(g52["gpu_name"]))
    if len({gpu_51, gpu_tail, gpu_52}) != 1:
        raise ValueError(f"GPU mismatch between Gates 51 ({gpu_51}, {gpu_tail}) and 52-B ({gpu_52})")

    bond_spec = [
        ("BF16 control", arms_51, "control_bf16", "control"),
        ("INT4 base", arms_51, "l_int4_all200_nores", "int4_pass"),
        ("u2_max + 3D 16x16", arms_52, "decdec_u2max_s16_3d_r12_t16", "healed_3d"),
        ("INT3 + 3D 16x16", arms_52, "decdec_int3_s16_3d_r12_t16", "healed_3d"),
        ("MXFP4 + 3D 32x32", arms_51_tail, "decdec_mxfp4_s16_3d_r16", "healed_3d"),
        ("NVFP4 + 3D 32x32", arms_51, "decdec_nvfp4_s16_3d_r16", "healed_3d"),
        ("u2_max + 1D seq", arms_52, "decdec_u2max_s16_seq_matched", "seq_pass"),
        ("u2_max + static mag", arms_52, "decdec_u2max_s16_mag_matched", "fail_mild"),
        ("INT3 base", arms_52, "l_int3_all200_nores", "fail_mild"),
        ("NVFP4 base", arms_51, "l_nvfp4_all200_nores", "fail_mild"),
        ("NVFP4 + static mag", arms_51_tail, "decdec_nvfp4_s16_mag_matched", "fail_mild"),
        ("u2_max base", arms_52, "l_u2max_all200_nores", "fail_severe"),
        ("MXFP4 base", arms_51, "l_mxfp4_all200_nores", "fail_severe"),
    ]
    bond_rows = []
    for label, source, arm_key, role in bond_spec:
        arm = source[arm_key]
        geom = arm["geometry"]
        bond_rows.append({
            "label": label,
            "arm": arm_key,
            "max_bond_outliers": int(geom["max_bond_outliers"]),
            "max_angle_outliers": int(geom["max_angle_outliers"]),
            "role": role,
        })

    pcie_spec = [
        ("Dense\nBF16", arms_51, "control_bf16", "dense"),
        ("NVFP4\n+3D 32x32", arms_51, "decdec_nvfp4_s16_3d_r16", "nvfp4_3d"),
        ("MXFP4\n+3D 32x32", arms_51_tail, "decdec_mxfp4_s16_3d_r16", "mxfp4_3d"),
        ("u2_max\n+3D 16x16", arms_52, "decdec_u2max_s16_3d_r12_t16", "u2_3d"),
        ("INT3\n+3D 16x16", arms_52, "decdec_int3_s16_3d_r12_t16", "int3_3d"),
    ]
    pcie_rows = []
    for label, source, arm_key, role in pcie_spec:
        arm = source[arm_key]
        pct = float(arm["decdec_telemetry"]["eff_pcie_vs_bf16_pct"])
        if pct <= 0.0:
            raise ValueError(f"{arm_key}: expected positive eff_pcie_vs_bf16_pct, got {pct}")
        pcie_rows.append({
            "label": label,
            "arm": arm_key,
            "eff_pcie_pct": pct,
            "drop_x": 100.0 / pct,
            "role": role,
        })

    int4_arm = arms_51["l_int4_all200_nores"]
    int4_callout = {
        "eff_pcie_pct": float(int4_arm["decdec_telemetry"]["eff_pcie_vs_bf16_pct"]),
        "max_bond_outliers": int(int4_arm["geometry"]["max_bond_outliers"]),
        "max_angle_outliers": int(int4_arm["geometry"]["max_angle_outliers"]),
    }

    samples = int(g51["num_samples"])
    passes = int(g51["num_recycles"]) + 1
    steps = int(g51["num_steps"])
    n_valid = int(l1_51["valid_tokens"])
    return {
        "gpu_name": gpu_51,
        "samples": samples,
        "passes": passes,
        "steps": steps,
        "n_valid": n_valid,
        "bond_rows": bond_rows,
        "pcie_rows": pcie_rows,
        "int4_callout": int4_callout,
    }


def _extract_gpu_kernel_rows(doc: dict, series_spec: list[tuple[str, str]]) -> dict:
    by_n = {int(row["n"]): row for row in doc["bench_rows"]}
    missing = [n for n in KERNEL_LENGTHS if n not in by_n]
    if missing:
        raise ValueError(f"missing kernel benchmark lengths {missing}")

    repeats = sorted({
        int(by_n[n]["per_block_ms"][key]["repeats"])
        for n in KERNEL_LENGTHS
        for _, key in series_spec
    })
    if len(repeats) != 1:
        raise ValueError(f"inconsistent repeat counts across series: {repeats}")

    series = {}
    for label, key in series_spec:
        pts = []
        for n in KERNEL_LENGTHS:
            stats = by_n[n]["per_block_ms"][key]
            pts.append({
                "n": n,
                "median_ms": float(stats["median_ms"]),
                "min_ms": float(stats["min_ms"]),
                "max_ms": float(stats["max_ms"]),
            })
        series[key] = {"label": label, "points": pts}

    row_8192 = by_n[8192]
    pb_8192 = row_8192["per_block_ms"]
    rec_8192 = row_8192["recomputed_200step_24blk_s"]
    hw = doc["gpu_hw_state"]
    raw_gpu = str(hw["gpu_name"])
    return {
        "gpu_name": raw_gpu,
        "gpu_short": _short_gpu_name(raw_gpu),
        "pcie_gen": _parse_pcie_max_gen(hw),
        "slurm_job_id": doc.get("slurm_job_id"),
        "repeats": repeats[0],
        "series": series,
        "pb_8192": pb_8192,
        "rec_8192": rec_8192,
    }


def extract_pro6000_kernel_speed(g54_pro6000: dict) -> dict:
    """Extract RTX PRO 6000 per-block latencies across N and 200-step x 24-block times at N=8,192."""
    series_spec = [
        ("BF16 offload (pipelined)", "bf16_hoststack_pipelined"),
        ("BF16 resident", "bf16_resident"),
        ("BF16 resident (grouped)", "bf16_resident_grouped"),
        ("v2 INT4 (rows=1)", "v2_r1_int4"),
        ("v2 u2_max pipe (rows=1, low-σ)", "v2_r1_u2max_decdec_pipelined"),
        ("v2 INT4 (rows=3, spill)", "v2_r3_int4"),
    ]
    gpu = _extract_gpu_kernel_rows(g54_pro6000, series_spec)
    pb = gpu["pb_8192"]
    rec = gpu["rec_8192"]

    offload_ms = float(pb["bf16_hoststack_pipelined"]["median_ms"])
    res_ms = float(pb["bf16_resident"]["median_ms"])
    int4_r1_ms = float(pb["v2_r1_int4"]["median_ms"])
    u2_pipe_ms = float(pb["v2_r1_u2max_decdec_pipelined"]["median_ms"])
    int4_r3_ms = float(pb["v2_r3_int4"]["median_ms"])

    offload_200_s = float(rec["bf16_hoststack_pipelined_s"])
    res_200_s = float(rec["bf16_resident_s"])
    grp_200_s = float(rec["bf16_resident_grouped_s"])
    int4_200_s = float(rec["v2_r1_int4_s"])
    u2_pipe_200_s = float(rec["v2_r1_u2max_decdec_pipelined_s"])

    gpu["ratios_8192"] = {
        "int4_vs_offload_x": offload_ms / int4_r1_ms,
        "int4_vs_resident_x": res_ms / int4_r1_ms,
        "u2_pipe_low_sigma_vs_offload_x": offload_ms / u2_pipe_ms,
        "int4_200step_vs_offload_x": offload_200_s / int4_200_s,
        "u2_pipe_200step_vs_offload_x": offload_200_s / u2_pipe_200_s,
        "r3_spill_vs_r1_int4_x": int4_r3_ms / int4_r1_ms,
    }
    gpu["recomputed_8192_rows"] = [
        {
            "label": "BF16\noffload",
            "key": "bf16_hoststack_pipelined",
            "time_s": offload_200_s,
            "vs_offload_x": 1.0,
        },
        {
            "label": "BF16\nres.",
            "key": "bf16_resident",
            "time_s": res_200_s,
            "vs_offload_x": offload_200_s / res_200_s,
        },
        {
            "label": "BF16\ngrp.",
            "key": "bf16_resident_grouped",
            "time_s": grp_200_s,
            "vs_offload_x": offload_200_s / grp_200_s,
        },
        {
            "label": "v2 INT4\n(r=1)",
            "key": "v2_r1_int4",
            "time_s": int4_200_s,
            "vs_offload_x": offload_200_s / int4_200_s,
        },
        {
            "label": "u2_max\npipe",
            "key": "v2_r1_u2max_decdec_pipelined",
            "time_s": u2_pipe_200_s,
            "vs_offload_x": offload_200_s / u2_pipe_200_s,
        },
    ]
    gpu["lengths"] = KERNEL_LENGTHS
    return gpu


def extract_rtx5090_addon(g54_5090: dict) -> dict:
    """Extract RTX 5090 standalone rows=1 kernel latencies and rows=3 register spill."""
    series_spec = [
        ("BF16 offload (pipelined)", "bf16_hoststack_pipelined"),
        ("BF16 resident", "bf16_resident"),
        ("BF16 resident (grouped)", "bf16_resident_grouped"),
        ("v2 INT4 (rows=1)", "v2_r1_int4"),
        ("v2 u2_max attn (rows=1, standalone)", "v2_r1_u2max"),
        ("v2 INT4 (rows=3, spill)", "v2_r3_int4"),
    ]
    gpu = _extract_gpu_kernel_rows(g54_5090, series_spec)
    pb = gpu["pb_8192"]

    offload_ms = float(pb["bf16_hoststack_pipelined"]["median_ms"])
    res_ms = float(pb["bf16_resident"]["median_ms"])
    grp_ms = float(pb["bf16_resident_grouped"]["median_ms"])
    int4_r1_ms = float(pb["v2_r1_int4"]["median_ms"])
    u2_r1_ms = float(pb["v2_r1_u2max"]["median_ms"])
    int4_r3_ms = float(pb["v2_r3_int4"]["median_ms"])

    gpu["ratios_8192"] = {
        "int4_vs_offload_x": offload_ms / int4_r1_ms,
        "int4_vs_resident_x": res_ms / int4_r1_ms,
        "int4_vs_grouped_x": grp_ms / int4_r1_ms,
        "u2_attn_vs_offload_x": offload_ms / u2_r1_ms,
        "r3_spill_vs_r1_int4_x": int4_r3_ms / int4_r1_ms,
    }
    gpu["lengths"] = KERNEL_LENGTHS
    return gpu


def extract_e2e_l1(g56: dict) -> dict:
    """Extract end-to-end AF3 L1 diffusion timing, packing overhead, and GPU logit cache footprint."""
    arms = g56["arms"]
    ctrl = arms["control_bf16_resident"]
    ctrl_diff = float(ctrl["diff_and_heads_s"])
    ctrl_total = ctrl_diff + float(ctrl["pack_s"])
    ctrl_cache = float(ctrl["live_cache_gpu_mib"])

    arm_spec = [
        ("BF16\nresident", "control_bf16_resident", "control"),
        ("INT4\n(TF32)", "real_v2_int4_tf32", "int4_tf32"),
        ("INT4\n(BF16 QKV)", "real_v2_int4_bf16qkv", "int4_bf16"),
        ("u2_max + 3D\n(TF32)", "real_v2_u2max_3d_tf32", "u2_tf32"),
        ("u2_max + 3D\n(BF16 QKV)", "real_v2_u2max_3d_bf16qkv", "u2_bf16"),
    ]
    time_rows = []
    for label, key, role in arm_spec:
        arm = arms[key]
        diff_s = float(arm["diff_and_heads_s"])
        pack_s = float(arm["pack_s"])
        total_s = diff_s + pack_s
        geom = arm["geometry"]
        time_rows.append({
            "label": label,
            "arm": key,
            "role": role,
            "diff_and_heads_s": diff_s,
            "pack_s": pack_s,
            "total_s": total_s,
            "speedup_diff_x": ctrl_diff / diff_s,
            "speedup_total_x": ctrl_total / total_s,
            "live_cache_gpu_mib": float(arm["live_cache_gpu_mib"]),
            "slab_gpu_mib": float(arm["telemetry"]["slab_gpu_mib"]),
            "max_bond_outliers": int(geom["max_bond_outliers"]),
            "max_angle_outliers": int(geom["max_angle_outliers"]),
        })

    # Verify TF32 and BF16 QKV pairs match on cache size and diffusion peak memory before grouping.
    int4_pair = [arms["real_v2_int4_tf32"], arms["real_v2_int4_bf16qkv"]]
    u2_pair = [arms["real_v2_u2max_3d_tf32"], arms["real_v2_u2max_3d_bf16qkv"]]
    if len({float(a["live_cache_gpu_mib"]) for a in int4_pair}) != 1:
        raise ValueError("INT4 arms disagree on live_cache_gpu_mib")
    if len({float(a["live_cache_gpu_mib"]) for a in u2_pair}) != 1:
        raise ValueError("u2_max + 3D arms disagree on live_cache_gpu_mib")
    if len({round(float(a["diff_peak_allocated_gib"]), 3) for a in int4_pair}) != 1:
        raise ValueError("INT4 arms disagree on diff_peak_allocated_gib")
    if len({round(float(a["diff_peak_allocated_gib"]), 3) for a in u2_pair}) != 1:
        raise ValueError("u2_max + 3D arms disagree on diff_peak_allocated_gib")

    ctrl_diff_peak = float(ctrl["diff_peak_allocated_gib"])
    int4_diff_peak = float(int4_pair[0]["diff_peak_allocated_gib"])
    u2_diff_peak = float(u2_pair[0]["diff_peak_allocated_gib"])
    heads_peaks = {round(float(arms[k]["heads_peak_allocated_gib"]), 3) for _, k, _ in arm_spec}
    if len(heads_peaks) != 1:
        raise ValueError(f"arms disagree on heads_peak_allocated_gib: {sorted(heads_peaks)}")
    heads_peak_gib = float(ctrl["heads_peak_allocated_gib"])

    int4_cache = float(int4_pair[0]["live_cache_gpu_mib"])
    u2_cache = float(u2_pair[0]["live_cache_gpu_mib"])
    u2_slab = max(float(a["telemetry"]["slab_gpu_mib"]) for a in u2_pair)
    u2_total_cache = u2_cache + u2_slab

    cache_rows = [
        {
            "label": "BF16\nresident",
            "role": "control",
            "base_mib": ctrl_cache,
            "slab_mib": 0.0,
            "total_mib": ctrl_cache,
            "cache_gib": ctrl_cache / 1024.0,
            "diff_peak_gib": ctrl_diff_peak,
            "other_gib": ctrl_diff_peak - ctrl_cache / 1024.0,
            "peak_saved_gib": 0.0,
            "reduction_x": 1.0,
            "max_bond_outliers": int(ctrl["geometry"]["max_bond_outliers"]),
            "max_angle_outliers": int(ctrl["geometry"]["max_angle_outliers"]),
        },
        {
            "label": "INT4",
            "role": "int4_tf32",
            "base_mib": int4_cache,
            "slab_mib": 0.0,
            "total_mib": int4_cache,
            "cache_gib": int4_cache / 1024.0,
            "diff_peak_gib": int4_diff_peak,
            "other_gib": int4_diff_peak - int4_cache / 1024.0,
            "peak_saved_gib": ctrl_diff_peak - int4_diff_peak,
            "reduction_x": ctrl_cache / int4_cache,
            "max_bond_outliers": max(int(a["geometry"]["max_bond_outliers"]) for a in int4_pair),
            "max_angle_outliers": max(int(a["geometry"]["max_angle_outliers"]) for a in int4_pair),
        },
        {
            "label": "u2_max + 3D",
            "role": "u2_tf32",
            "base_mib": u2_cache,
            "slab_mib": u2_slab,
            "total_mib": u2_total_cache,
            "cache_gib": u2_total_cache / 1024.0,
            "diff_peak_gib": u2_diff_peak,
            "other_gib": u2_diff_peak - u2_total_cache / 1024.0,
            "peak_saved_gib": ctrl_diff_peak - u2_diff_peak,
            "reduction_x": ctrl_cache / u2_total_cache,
            "max_bond_outliers": max(int(a["geometry"]["max_bond_outliers"]) for a in u2_pair),
            "max_angle_outliers": max(int(a["geometry"]["max_angle_outliers"]) for a in u2_pair),
        },
    ]

    samples = len(ctrl["samples"])
    int4_tel = arms["real_v2_int4_tf32"]["telemetry"]
    steps = (int(int4_tel["high_sigma_calls"]) + int(int4_tel["low_sigma_calls"])) // samples
    trunk_bonus = g56.get("trunk_p1_8_no_ef_blk") or {}
    trunk_passes = (trunk_bonus.get("trunk_split_stats") or {}).get("passes")
    passes = len(trunk_passes) if isinstance(trunk_passes, list) and trunk_passes else 11
    gpu_name = _short_gpu_name(str(g56["gpu_hw_state"]["gpu_name"]))
    return {
        "gpu_name": gpu_name,
        "target": str(g56["target"]),
        "n_valid": int(g56["n_valid"]),
        "bucket": int(g56["bucket"]),
        "samples": samples,
        "passes": passes,
        "steps": steps,
        "heads_peak_gib": heads_peak_gib,
        "time_rows": time_rows,
        "cache_rows": cache_rows,
    }


def draw_trunk_z(data: dict, out_dir: Path) -> list[Path]:
    """Draw Figure 1: RTX PRO 6000 L1 zero-heuristic trunk split-mantissa recovery and bit budgets."""
    fig, (ax_acc, ax_bits) = plt.subplots(
        1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.185, right=0.985, top=1 - 1.62 / height, bottom=0.145, wspace=0.26)

    subtitle = fs.settings(
        data["gpu_name"],
        data["samples"],
        data["passes"],
        data["steps"],
        f"L1 (N={data['n_valid']:,}), zero pass-9 fallback",
    )
    fs.header(fig, TITLE_TRUNK_Z, subtitle)

    role_color = {
        "control": COLOR_CONTROL,
        "mxfp8_ef": COLOR_U2_3D,
        "mxfp8_res": COLOR_U2_VARIANT,
        "int4_i8": COLOR_INT4,
        "mild_drop": COLOR_FAIL_MILD,
        "collapse": COLOR_FAIL_SEVERE,
    }
    role_text = {
        "control": fs.INK,
        "mxfp8_ef": COLOR_U2_3D,
        "mxfp8_res": COLOR_U2_3D,
        "int4_i8": COLOR_INT4,
        "mild_drop": fs.INK,
        "collapse": COLOR_FAIL_SEVERE,
    }

    # Left panel: paired horizontal bars for L1 mean lDDT (solid) and top rank_conf (hatched).
    acc_rows = data["accuracy_rows"]
    ys = np.arange(len(acc_rows), dtype=float)
    bar_h = 0.34
    offset = 0.185

    ax_acc.axvline(data["ctrl_rank_conf"], color=COLOR_GROUPED, linestyle="--", linewidth=1.35, zorder=2)

    print(f"[{STEM_TRUNK_Z}] Left panel (L1 11/11-pass trunk accuracy, zero pass-9 fallback):")
    for idx, row in enumerate(acc_rows):
        col = role_color[row["role"]]
        lddt = row["mean_lddt"]
        rc = row["rank_conf"]
        collapsed = row["collapsed"]
        out_str = (
            "collapse"
            if collapsed
            else f"{row['max_bond_outliers']}/{row['max_angle_outliers']} outliers"
        )
        print(f"  {row['label']:22s} ({row['arm']}): mean_lddt={lddt:.4f}, rank_conf={rc:.4f}, {out_str}")

        ax_acc.barh(
            idx - offset,
            lddt,
            height=bar_h,
            color=col,
            edgecolor="black",
            linewidth=1.25,
            zorder=3,
        )
        ax_acc.text(
            lddt + 0.016,
            idx - offset,
            f"{lddt:.4f}",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold" if row["role"] in ("mxfp8_ef", "mxfp8_res", "int4_i8") else "normal",
            color=role_text[row["role"]],
            zorder=6,
        )
        if not collapsed:
            ax_acc.barh(
                idx + offset,
                rc,
                height=bar_h,
                color=fs.tint(col, 0.45),
                edgecolor="black",
                linewidth=1.15,
                hatch="///",
                zorder=3,
            )
            tag = f"{rc:.4f} ({row['max_bond_outliers']}/{row['max_angle_outliers']})"
            ax_acc.text(
                rc + 0.016,
                idx + offset,
                tag,
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold" if row["role"] in ("mxfp8_ef", "mxfp8_res", "int4_i8") else "normal",
                color=role_text[row["role"]],
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.92},
                zorder=6,
            )
        else:
            ax_acc.text(
                0.018,
                idx + offset,
                f"collapse (rank {rc:.1f}, broken chain)",
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
                color=COLOR_FAIL_SEVERE,
                zorder=6,
            )

    ax_acc.set_xlim(0.0, 1.16)
    ax_acc.set_ylim(len(acc_rows) - 0.35, -0.65)
    ax_acc.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_acc.set_yticks(ys)
    ax_acc.set_yticklabels([r["label"] for r in acc_rows], fontsize=11.5)
    ax_acc.set_xlabel("Score on L1 (higher is better)", fontsize=13.0)
    ax_acc.set_title("L1 accuracy and ranking confidence", loc="left", pad=10, fontsize=14.8)
    fs.light_grid(ax_acc, axis="x")

    acc_legend = [
        Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.2, label="Mean lDDT"),
        Patch(
            facecolor=fs.tint(COLOR_CONTROL, 0.45),
            edgecolor="black",
            lw=1.2,
            hatch="///",
            label="Top ranking confidence (0/0 = covalent outliers)",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_GROUPED,
            lw=1.35,
            ls="--",
            label=f"BF16 ranking conf. ({data['ctrl_rank_conf']:.4f})",
        ),
    ]
    fig.legend(
        handles=acc_legend,
        loc="upper left",
        bbox_to_anchor=(0.01, 1 - 0.96 / height),
        ncol=3,
        fontsize=10.2,
        handlelength=1.4,
        columnspacing=1.4,
    )

    # Right panel: analytic GPU Z_hi footprint and effective Host Z_lo PCIe bits per sweep.
    bud_rows = data["budget_rows"]
    bx = np.arange(len(bud_rows), dtype=float)
    w = 0.38

    print(f"[{STEM_TRUNK_Z}] Right panel (analytic Z_hi GPU footprint and Z_lo PCIe bits/sweep):")
    for idx, row in enumerate(bud_rows):
        col = role_color[row["role"]]
        clean_lbl = row["label"].replace("\n", " ")
        print(
            f"  {clean_lbl:18s} ({row['arm']}): gpu_bits={row['gpu_bits']:.2f} ({row['gpu_cut_x']:.2f}x VRAM), "
            f"pcie_blk={row['pcie_blk_bits']:.1f}b -> {row['pcie_eff_bits']:.2f}b/sweep ({row['pcie_cut_x']:.2f}x PCIe)"
        )
        ax_bits.bar(
            idx - w / 2.0,
            row["gpu_bits"],
            width=w * 0.90,
            color=col,
            edgecolor="black",
            linewidth=1.35,
            zorder=3,
        )
        ax_bits.bar(
            idx + w / 2.0,
            row["pcie_eff_bits"],
            width=w * 0.90,
            color=fs.tint(col, 0.45),
            edgecolor="black",
            linewidth=1.35,
            hatch="///",
            zorder=3,
        )

        gpu_bits_str = f"{row['gpu_bits']:.2f}" if row["gpu_bits"] % 0.5 else f"{row['gpu_bits']:.1f}"
        pcie_bits_str = f"{row['pcie_eff_bits']:.1f}"
        gpu_lbl = f"{gpu_bits_str}b" if idx == 0 else f"{gpu_bits_str}b\n{row['gpu_cut_x']:.2f}×"
        pcie_lbl = f"{pcie_bits_str}b" if idx == 0 else f"{pcie_bits_str}b\n{row['pcie_cut_x']:.2f}×"

        ax_bits.text(
            idx - w / 2.0,
            row["gpu_bits"] + 0.35,
            gpu_lbl,
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold" if idx > 0 else "normal",
            color=role_text[row["role"]],
            zorder=6,
        )
        ax_bits.text(
            idx + w / 2.0,
            row["pcie_eff_bits"] + 0.35,
            pcie_lbl,
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold" if idx > 0 else "normal",
            color=role_text[row["role"]],
            zorder=6,
        )

    ax_bits.set_xlim(-0.58, len(bud_rows) - 0.42)
    ax_bits.set_ylim(0, 22.0)
    ax_bits.set_yticks([0, 4, 8, 12, 16])
    ax_bits.set_xticks(bx)
    ax_bits.set_xticklabels([r["label"] for r in bud_rows], fontsize=10.8)
    ax_bits.set_ylabel("Effective bits per entry (analytic)", fontsize=13.0)
    ax_bits.set_title(r"GPU $Z_{\mathrm{hi}}$ footprint and PCIe traffic", loc="left", pad=10, fontsize=14.8)
    fs.light_grid(ax_bits, axis="y")

    bits_legend = [
        Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.2, label=r"GPU $Z_{\mathrm{hi}}$ (bits/entry)"),
        Patch(
            facecolor=fs.tint(COLOR_CONTROL, 0.45),
            edgecolor="black",
            lw=1.2,
            hatch="///",
            label=r"Host $Z_{\mathrm{lo}}$ PCIe (eff. bits/sweep vs BF16 stream)",
        ),
    ]
    ax_bits.legend(
        handles=bits_legend,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.01),
        fontsize=9.2,
        handlelength=1.30,
        labelspacing=0.32,
    )

    return fs.save(fig, out_dir, STEM_TRUNK_Z)


def draw_accuracy_pcie(data: dict, out_dir: Path) -> list[Path]:
    """Draw Figure 2: RTX PRO 6000 L1 bond-outlier healing and effective PCIe byte reduction."""
    fig, (ax_bond, ax_pcie) = plt.subplots(
        1, 2, figsize=(12.8, 6.4), gridspec_kw={"width_ratios": [1.14, 1.16]}
    )
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.188, right=0.985, top=1 - 1.32 / height, bottom=0.155, wspace=0.27)

    subtitle = fs.settings(
        data["gpu_name"],
        data["samples"],
        data["passes"],
        data["steps"],
        f"L1 target (N={data['n_valid']:,}), Gates 51 and 52-B",
    )
    fs.header(fig, TITLE_ACC_PCIE, subtitle)

    role_color_bond = {
        "control": COLOR_CONTROL,
        "int4_pass": COLOR_INT4,
        "healed_3d": COLOR_U2_3D,
        "seq_pass": COLOR_SEQ_BASELINE,
        "fail_mild": COLOR_FAIL_MILD,
        "fail_severe": COLOR_FAIL_SEVERE,
    }
    role_text_bond = {
        "control": COLOR_CONTROL,
        "int4_pass": COLOR_INT4,
        "healed_3d": COLOR_U2_3D,
        "seq_pass": COLOR_SEQ_BASELINE,
    }

    # Left panel: horizontal bar chart of max L1 bond outliers across samples.
    bond_rows = data["bond_rows"]
    ys = np.arange(len(bond_rows))
    counts = [r["max_bond_outliers"] for r in bond_rows]
    colors = [role_color_bond[r["role"]] for r in bond_rows]

    ax_bond.barh(ys, counts, height=0.64, color=colors, edgecolor="black", linewidth=1.35, zorder=3)
    ax_bond.set_xscale("symlog", linthresh=1.0, linscale=0.55)
    ax_bond.set_xlim(0, 14000)
    ax_bond.set_ylim(len(bond_rows) - 0.35, -0.65)
    ax_bond.set_xticks([0, 1, 10, 100, 1000])
    ax_bond.set_xticklabels(["0", "1", "10", "100", "1,000"])
    ax_bond.set_yticks(ys)
    ax_bond.set_yticklabels([r["label"] for r in bond_rows], fontsize=11.4)
    ax_bond.set_xlabel(f"Max L1 bond outliers across {data['samples']} samples (count, symlog)", fontsize=12.5)
    ax_bond.set_title("Geometry healing on L1", loc="left", pad=10, fontsize=15)
    fs.light_grid(ax_bond, axis="x")

    print(f"[{STEM_ACC_PCIE}] Left panel (max L1 bond outliers across {data['samples']} samples):")
    for idx, row in enumerate(bond_rows):
        cnt = row["max_bond_outliers"]
        ang = row["max_angle_outliers"]
        col = colors[idx]
        print(f"  {row['label']:22s} ({row['arm']}): bond={cnt}, angle={ang}")
        if cnt == 0:
            ax_bond.scatter(
                [0.0], [idx], s=68, color=col, edgecolor="black", linewidths=1.25, zorder=5, clip_on=False
            )
            ax_bond.text(
                0.24, idx, "0", va="center", ha="left", fontsize=11.5, fontweight="bold",
                color=role_text_bond[row["role"]], zorder=6
            )
        else:
            x_text = cnt * 1.32 if cnt >= 10 else cnt + 0.38
            ax_bond.text(
                x_text, idx, f"{cnt:,}", va="center", ha="left", fontsize=11.5,
                fontweight="bold" if cnt >= 100 else "normal", color=fs.INK, zorder=6
            )

    # Highlight 3D tile healing cleanly in open whitespace.
    idx_u2_healed = next(i for i, r in enumerate(bond_rows) if r["arm"] == "decdec_u2max_s16_3d_r12_t16")
    idx_u2_base = next(i for i, r in enumerate(bond_rows) if r["arm"] == "l_u2max_all200_nores")
    idx_mxfp4_base = next(i for i, r in enumerate(bond_rows) if r["arm"] == "l_mxfp4_all200_nores")
    u2_base_cnt = bond_rows[idx_u2_base]["max_bond_outliers"]
    u2_healed_cnt = bond_rows[idx_u2_healed]["max_bond_outliers"]
    mxfp4_base_cnt = bond_rows[idx_mxfp4_base]["max_bond_outliers"]
    arrow = FancyArrowPatch(
        (u2_base_cnt, idx_u2_base - 0.34),
        (0.95, idx_u2_healed),
        connectionstyle="arc3,rad=0.23",
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=COLOR_U2_3D,
        lw=2.0,
        zorder=5,
    )
    ax_bond.add_patch(arrow)
    ax_bond.text(
        180.0,
        7.55,
        f"3D tiles heal:\nMXFP4 {mxfp4_base_cnt:,} → 0\nu2_max {u2_base_cnt} → {u2_healed_cnt}",
        fontsize=10.8,
        fontweight="bold",
        color=COLOR_U2_3D,
        ha="left",
        va="center",
        zorder=6,
    )

    mild_max = max(
        (r["max_bond_outliers"] for r in bond_rows if r["role"] == "fail_mild"),
        default=19,
    )
    bond_legend = [
        Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.2, label="BF16 control (0)"),
        Patch(facecolor=COLOR_INT4, edgecolor="black", lw=1.2, label="INT4 resident (0)"),
        Patch(facecolor=COLOR_U2_3D, edgecolor="black", lw=1.2, label="3D tile-healed (0)"),
        Patch(facecolor=COLOR_SEQ_BASELINE, edgecolor="black", lw=1.2, label="1D seq baseline (0)"),
        Patch(facecolor=COLOR_FAIL_MILD, edgecolor="black", lw=1.2, label=f"Failing (1-{mild_max})"),
        Patch(facecolor=COLOR_FAIL_SEVERE, edgecolor="black", lw=1.2, label="Failing (>100)"),
    ]
    ax_bond.legend(
        handles=bond_legend, loc="upper right", bbox_to_anchor=(1.01, 1.02),
        fontsize=9.8, handlelength=1.2, labelspacing=0.28, borderpad=0.15
    )

    # Right panel: effective PCIe bytes vs BF16 (% on log y-axis).
    role_color_pcie = {
        "dense": COLOR_CONTROL,
        "nvfp4_3d": COLOR_MXFP4_3D,
        "mxfp4_3d": COLOR_NVFP4_3D,
        "u2_3d": COLOR_U2_3D,
        "int3_3d": COLOR_U2_VARIANT,
    }
    pcie_rows = data["pcie_rows"]
    xs = np.arange(len(pcie_rows))
    pcts = [r["eff_pcie_pct"] for r in pcie_rows]
    p_colors = [role_color_pcie[r["role"]] for r in pcie_rows]

    ax_pcie.bar(xs, pcts, width=0.58, color=p_colors, edgecolor="black", linewidth=1.5, zorder=3)
    ax_pcie.set_yscale("log")
    ax_pcie.set_xlim(-0.55, len(pcie_rows) - 0.45)
    ax_pcie.set_ylim(0.5, 420)
    ax_pcie.set_yticks([1, 10, 100])
    ax_pcie.set_yticklabels(["1%", "10%", "100%"])
    ax_pcie.set_xticks(xs)
    ax_pcie.set_xticklabels([r["label"] for r in pcie_rows], fontsize=10.2)
    ax_pcie.set_ylabel("Effective PCIe bytes vs BF16 (%, log)", fontsize=13.5)
    ax_pcie.set_title(f"PCIe traffic across {data['steps']} steps", loc="left", pad=10, fontsize=15)
    fs.light_grid(ax_pcie, axis="y")

    print(f"[{STEM_ACC_PCIE}] Right panel (L1 effective PCIe vs BF16):")
    for idx, row in enumerate(pcie_rows):
        pct = row["eff_pcie_pct"]
        drop = row["drop_x"]
        clean_lbl = row["label"].replace("\n", " ")
        print(f"  {clean_lbl:22s} ({row['arm']}): {pct:.3f}% ({drop:.1f}x drop)")
        pct_str = f"{pct:.1f}%" if pct >= 10.0 else f"{pct:.2f}%"
        drop_str = f"{drop:.1f}×" if idx == 0 else f"{drop:.1f}×\ndrop"
        ax_pcie.text(
            idx, pct * 1.16, f"{pct_str}\n{drop_str}",
            ha="center", va="bottom", fontsize=9.8,
            fontweight="bold" if idx >= 1 else "normal", color=fs.INK, zorder=6
        )

    callout = data["int4_callout"]
    print(
        f"  INT4 base callout (l_int4_all200_nores): {callout['eff_pcie_pct']:.1f}% PCIe, "
        f"{callout['max_bond_outliers']}/{callout['max_angle_outliers']} bond/angle outliers (GPU-resident)"
    )
    ax_pcie.text(
        2.55, 86.0,
        f"INT4 base (GPU-resident)\n{callout['eff_pcie_pct']:.0f}% PCIe · "
        f"{callout['max_bond_outliers']} bond outliers",
        ha="center", va="center", fontsize=10.6, fontweight="bold", color=COLOR_INT4,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": fs.tint(COLOR_INT4, 0.08),
              "edgecolor": COLOR_INT4, "linewidth": 1.4},
        zorder=6,
    )

    return fs.save(fig, out_dir, STEM_ACC_PCIE)


def _kernel_bar_geometry(n_series: int) -> tuple[float, np.ndarray]:
    """Return consistent bar width and centered offsets across 6-bar kernel panels."""
    bar_w = 0.80 / max(n_series, 1)
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * bar_w
    return bar_w, offsets


def _plot_kernel_panel(
    ax,
    gpu_data: dict,
    keys: list[str],
    styles: dict,
    title: str,
    *,
    ylim: tuple[float, float] = (0.32, 130.0),
    show_ylabel: bool = True,
) -> None:
    lengths = KERNEL_LENGTHS
    xs = np.arange(len(lengths), dtype=float)
    bar_w, offsets = _kernel_bar_geometry(len(keys))

    for idx, key in enumerate(keys):
        pts = gpu_data["series"][key]["points"]
        meds = np.array([p["median_ms"] for p in pts])
        mins = np.array([p["min_ms"] for p in pts])
        maxs = np.array([p["max_ms"] for p in pts])
        yerr = np.vstack([np.maximum(meds - mins, 0.0), np.maximum(maxs - meds, 0.0)])
        st = styles[key]
        ax.bar(
            xs + offsets[idx],
            meds,
            width=bar_w * 0.90,
            color=st["color"],
            edgecolor="black",
            linewidth=1.25,
            zorder=3,
        )
        ax.errorbar(
            xs + offsets[idx],
            meds,
            yerr=yerr,
            fmt="none",
            ecolor="black",
            elinewidth=1.15,
            capsize=2.2,
            capthick=1.05,
            zorder=4,
        )

    ax.set_yscale("log")
    ax.set_xlim(-0.56, len(lengths) - 1 + 0.56)
    ax.set_ylim(*ylim)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"], fontsize=12.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"N = {n:,}" for n in lengths], fontsize=13)
    ax.set_xlabel("Sequence length N (tokens)", fontsize=13.5)
    if show_ylabel:
        ax.set_ylabel("Median latency (ms/block, log)", fontsize=13.5)
    ax.set_title(title, loc="left", pad=9, fontsize=14.5)
    fs.light_grid(ax, axis="y")


def draw_pro6000_kernel_speed(data: dict, out_dir: Path) -> list[Path]:
    """Draw Figure 2: RTX PRO 6000 per-block kernel latency and N=8,192 200-step attention time."""
    fig, (ax_lat, ax_200) = plt.subplots(
        1, 2, figsize=(12.8, 5.8), gridspec_kw={"width_ratios": [1.52, 1.0]}
    )
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.075, right=0.985, top=1 - 1.98 / height, bottom=0.145, wspace=0.23)

    gpu_sub = f"{data['gpu_short']} (PCIe Gen{data['pcie_gen']})" if data["pcie_gen"] else data["gpu_short"]
    subtitle = fs.settings(
        gpu_sub,
        5,
        None,
        None,
        f"Per-block median, H=16, D=48, {data['repeats']} repeats; 200-step x 24-block at N=8,192",
    )
    fs.header(fig, TITLE_KERNEL_SPEED, subtitle)

    styles = {
        "bf16_hoststack_pipelined": {"color": COLOR_OFFLOAD, "label": "BF16 offload (pipelined)"},
        "bf16_resident": {"color": COLOR_CONTROL, "label": "BF16 resident"},
        "bf16_resident_grouped": {"color": COLOR_GROUPED, "label": "BF16 resident (grouped)"},
        "v2_r1_int4": {"color": COLOR_INT4, "label": "v2 INT4 (rows=1)"},
        "v2_r1_u2max_decdec_pipelined": {
            "color": COLOR_U2_3D,
            "label": "v2 u2_max pipe (rows=1, low-σ)",
        },
        "v2_r3_int4": {"color": COLOR_SPILL, "label": "v2 INT4 (rows=3, spill)"},
    }
    keys = [
        "bf16_hoststack_pipelined",
        "bf16_resident",
        "bf16_resident_grouped",
        "v2_r1_int4",
        "v2_r1_u2max_decdec_pipelined",
        "v2_r3_int4",
    ]

    _plot_kernel_panel(
        ax_lat,
        data,
        keys,
        styles,
        "Per-block latency across N",
        ylim=(0.30, 210.0),
        show_ylabel=True,
    )

    # Print every plotted value for auditability.
    job_tag = f" ({data['slurm_job_id']})" if data.get("slurm_job_id") is not None else ""
    print(f"[{STEM_KERNEL_SPEED}] {data['gpu_short']}{job_tag}:")
    for key in keys:
        pts = data["series"][key]["points"]
        vals = ", ".join(
            f"N={p['n']}: {p['median_ms']:.3f} [{p['min_ms']:.3f}, {p['max_ms']:.3f}] ms" for p in pts
        )
        print(f"  {styles[key]['label']:34s}: {vals}")
    print(f"  N=8192 paired ratios: { {k: round(v, 3) for k, v in data['ratios_8192'].items()} }")

    # Left panel annotations at N=8,192 (staggered cleanly right of the red offload bar).
    _, offs = _kernel_bar_geometry(len(keys))
    ratios = data["ratios_8192"]
    pb = data["pb_8192"]

    x_int4 = 2.0 + offs[keys.index("v2_r1_int4")]
    y_int4 = float(pb["v2_r1_int4"]["max_ms"])
    ax_lat.annotate(
        f"{ratios['int4_vs_offload_x']:.2f}× vs offload\n{ratios['int4_vs_resident_x']:.2f}× vs resident",
        xy=(x_int4, y_int4 * 1.10),
        xytext=(2.03, 25.5),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_INT4,
        arrowprops={"arrowstyle": "->", "color": COLOR_INT4, "lw": 1.4, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )

    x_r3 = 2.0 + offs[keys.index("v2_r3_int4")]
    y_r3 = float(pb["v2_r3_int4"]["max_ms"])
    ax_lat.annotate(
        f"{ratios['r3_spill_vs_r1_int4_x']:.2f}× slower vs rows=1\n(rows=3 spill)",
        xy=(x_r3, y_r3 * 1.09),
        xytext=(2.54, 94.0),
        ha="right",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color=COLOR_OFFLOAD,
        arrowprops={
            "arrowstyle": "->",
            "color": COLOR_OFFLOAD,
            "lw": 1.4,
            "shrinkA": 2,
            "shrinkB": 2,
            "relpos": (0.76, 0.0),
        },
        zorder=6,
    )

    # Right panel: 200-step x 24-block attention time at N=8,192.
    rec_rows = data["recomputed_8192_rows"]
    rx = np.arange(len(rec_rows), dtype=float)
    r_times = [r["time_s"] for r in rec_rows]
    r_cols = [styles[r["key"]]["color"] for r in rec_rows]

    ax_200.bar(rx, r_times, width=0.60, color=r_cols, edgecolor="black", linewidth=1.4, zorder=3)
    ax_200.set_xlim(-0.55, len(rec_rows) - 0.45)
    ax_200.set_ylim(0, 232)
    ax_200.set_yticks([0, 50, 100, 150, 200])
    ax_200.set_xticks(rx)
    ax_200.set_xticklabels([r["label"] for r in rec_rows], fontsize=10.8)
    ax_200.set_ylabel("200-step x 24-block time (s)", fontsize=13.2)
    ax_200.set_title("200-step time at N = 8,192", loc="left", pad=9, fontsize=14.5)
    fs.light_grid(ax_200, axis="y")

    print(f"[{STEM_KERNEL_SPEED}] Right panel (200-step x 24-block at N=8,192):")
    for idx, row in enumerate(rec_rows):
        clean_lbl = row["label"].replace("\n", " ")
        print(f"  {clean_lbl:14s}: {row['time_s']:.2f} s ({row['vs_offload_x']:.2f}x vs offload)")
        if row["key"] == "bf16_hoststack_pipelined":
            lbl = f"{row['time_s']:.1f} s\n(1.00×)"
            col = fs.INK
            fw = "normal"
        elif row["key"] == "v2_r1_int4":
            lbl = f"{row['time_s']:.1f} s\n{row['vs_offload_x']:.2f}×"
            col = COLOR_INT4
            fw = "bold"
        elif row["key"] == "v2_r1_u2max_decdec_pipelined":
            lbl = f"{row['time_s']:.1f} s\n{row['vs_offload_x']:.2f}×"
            col = COLOR_U2_3D
            fw = "bold"
        else:
            lbl = f"{row['time_s']:.1f} s"
            col = fs.INK
            fw = "normal"
        ax_200.text(
            idx, row["time_s"] + 4.5, lbl,
            ha="center", va="bottom", fontsize=10.3, fontweight=fw, color=col, zorder=6
        )

    ax_200.text(
        0.98, 0.96,
        "u2_max pipe: 132 high-σ\n+ 68 low-σ steps",
        transform=ax_200.transAxes,
        ha="right", va="top",
        fontsize=10.0, color=fs.MUTED,
        zorder=6,
    )

    # Column-first order for ncol=4 matching bar order across row 1 (BF16) and row 2 (v2).
    legend_order = [
        "bf16_hoststack_pipelined",
        "v2_r1_int4",
        "bf16_resident",
        "v2_r1_u2max_decdec_pipelined",
        "bf16_resident_grouped",
        "v2_r3_int4",
    ]
    handles = [
        Patch(
            facecolor=styles[k]["color"],
            edgecolor="black",
            linewidth=1.2,
            label=styles[k]["label"],
        )
        for k in legend_order
    ]
    err_handle = ax_lat.errorbar(
        [],
        [],
        yerr=[1.0],
        fmt="none",
        ecolor="black",
        elinewidth=1.3,
        capsize=3.0,
        label=f"Min-max ({data['repeats']} repeats)",
    )
    handles.append(err_handle)
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 1 - 0.94 / height),
        ncol=4,
        fontsize=10.8,
        handlelength=1.4,
        columnspacing=1.35,
        labelspacing=0.40,
    )

    return fs.save(fig, out_dir, STEM_KERNEL_SPEED)


def draw_e2e_l1(data: dict, out_dir: Path) -> list[Path]:
    """Draw Figure 4: Real end-to-end AF3 L1 diffusion time (+ pack) and peak allocated GPU memory."""
    fig, (ax_time, ax_mem) = plt.subplots(
        1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.28, 1.12]}
    )
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.070, right=0.980, top=1 - 1.32 / height, bottom=0.19, wspace=0.25)

    subtitle = fs.settings(
        data["gpu_name"],
        data["samples"],
        data["passes"],
        data["steps"],
        f"{data['target']} (N={data['n_valid']:,}, bucket {data['bucket']:,}), cached BF16 trunk",
    )
    fs.header(fig, TITLE_E2E_L1, subtitle)

    role_color = {
        "control": COLOR_CONTROL,
        "int4_tf32": COLOR_INT4,
        "int4_bf16": COLOR_INT4_BF16,
        "u2_tf32": COLOR_U2_3D,
        "u2_bf16": COLOR_U2_VARIANT,
    }
    role_text = {
        "control": fs.INK,
        "int4_tf32": COLOR_INT4,
        "int4_bf16": COLOR_INT4,
        "u2_tf32": COLOR_U2_3D,
        "u2_bf16": COLOR_U2_3D,
    }
    role_inner_text = {
        "control": "white",
        "int4_tf32": "white",
        "int4_bf16": "white",
        "u2_tf32": "white",
        "u2_bf16": fs.INK,
    }

    # Left panel: stacked bars of diffusion + heads (solid) and one-time pack (hatched lighter tint).
    time_rows = data["time_rows"]
    xs = np.arange(len(time_rows))
    diffs = np.array([r["diff_and_heads_s"] for r in time_rows])
    packs = np.array([r["pack_s"] for r in time_rows])
    cols = [role_color[r["role"]] for r in time_rows]
    pack_cols = [fs.tint(c, 0.42) for c in cols]

    ax_time.bar(xs, diffs, width=0.60, color=cols, edgecolor="black", linewidth=1.6, zorder=3)
    ax_time.bar(
        xs, packs, bottom=diffs, width=0.60, color=pack_cols, edgecolor="black",
        linewidth=1.5, hatch="///", zorder=3
    )

    max_total = max(r["total_s"] for r in time_rows)
    y_top = max(108.0, np.ceil(max_total * 1.30 / 10.0) * 10.0)
    y_step = 20 if y_top <= 120 else 40
    ax_time.set_ylim(0, y_top)
    ax_time.set_yticks(np.arange(0, y_top + 1, y_step))
    ax_time.set_xticks(xs)
    ax_time.set_xticklabels([r["label"] for r in time_rows], fontsize=11.3)
    ax_time.set_ylabel("Time (s)", fontsize=14)
    ax_time.set_title("Diffusion + heads and one-time pack", loc="left", pad=10, fontsize=15)
    fs.light_grid(ax_time, axis="y")

    print(f"[{STEM_E2E_L1}] Left panel (end-to-end L1 diffusion time):")
    for idx, row in enumerate(time_rows):
        print(
            f"  {row['arm']:26s}: diff+heads={row['diff_and_heads_s']:.2f} s ({row['speedup_diff_x']:.2f}x), "
            f"pack={row['pack_s']:.3f} s, total={row['total_s']:.2f} s ({row['speedup_total_x']:.2f}x total)"
        )
        if idx == 0:
            inner_lbl = f"{row['diff_and_heads_s']:.2f} s"
            top_lbl = f"{row['total_s']:.2f} s\n(1.00×)"
        else:
            inner_lbl = f"{row['diff_and_heads_s']:.2f} s\n({row['speedup_diff_x']:.2f}×)"
            top_lbl = f"{row['total_s']:.2f} s\n{row['speedup_total_x']:.2f}× total"
        ax_time.text(
            idx, row["diff_and_heads_s"] * 0.50, inner_lbl,
            ha="center", va="center", fontsize=9.8, fontweight="bold",
            color=role_inner_text[row["role"]], zorder=5
        )
        ax_time.text(
            idx, row["total_s"] + y_top * 0.018, top_lbl,
            ha="center", va="bottom", fontsize=9.9,
            fontweight="bold" if idx > 0 else "normal",
            color=role_text[row["role"]],
            zorder=6,
        )

    time_legend = [
        Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.3, label="Diffusion + heads"),
        Patch(facecolor=fs.tint(COLOR_CONTROL, 0.42), edgecolor="black", lw=1.3, hatch="///", label="One-time pack"),
    ]
    ax_time.legend(
        handles=time_legend, loc="upper right", bbox_to_anchor=(1.0, 1.01),
        fontsize=11.5, handlelength=1.4, labelspacing=0.35
    )

    # Right panel: real diffusion peak allocated GPU memory (GiB), split into live cache + other.
    cache_rows = data["cache_rows"]
    cx = np.arange(len(cache_rows), dtype=float)
    cache_gibs = np.array([r["cache_gib"] for r in cache_rows])
    other_gibs = np.array([r["other_gib"] for r in cache_rows])
    c_cols = [role_color[r["role"]] for r in cache_rows]
    other_cols = [fs.tint(c, 0.25) for c in c_cols]

    ax_mem.bar(cx, cache_gibs, width=0.56, color=c_cols, edgecolor="black", linewidth=1.6, zorder=3)
    ax_mem.bar(
        cx, other_gibs, bottom=cache_gibs, width=0.56, color=other_cols,
        edgecolor="black", linewidth=1.5, zorder=3
    )

    heads_peak = data["heads_peak_gib"]
    ax_mem.axhline(heads_peak, color=COLOR_GROUPED, linestyle="--", linewidth=1.4, zorder=4)
    ax_mem.text(
        len(cache_rows) - 0.36,
        heads_peak + 0.18,
        f"Heads peak: {heads_peak:.3f} GiB (all arms, 0 leak)",
        ha="right",
        va="bottom",
        fontsize=9.3,
        color=COLOR_GROUPED,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
        zorder=6,
    )

    ax_mem.set_xlim(-0.56, len(cache_rows) - 0.34)
    ax_mem.set_ylim(0, 13.0)
    ax_mem.set_yticks([0, 2, 4, 6, 8, 10])
    ax_mem.set_xticks(cx)
    ax_mem.set_xticklabels([r["label"] for r in cache_rows], fontsize=12)
    ax_mem.set_ylabel("Diffusion peak allocated GPU memory (GiB)", fontsize=13.0)
    ax_mem.set_title("Diffusion peak allocated GPU memory", loc="left", pad=10, fontsize=15)
    fs.light_grid(ax_mem, axis="y")

    print(f"[{STEM_E2E_L1}] Right panel (diffusion peak allocated GPU memory and live logit cache):")
    print(f"  heads_peak_allocated_gib (all arms, zero leak): {heads_peak:.3f} GiB")
    for idx, row in enumerate(cache_rows):
        clean_lbl = row["label"].replace("\n", " ")
        print(
            f"  {clean_lbl:14s}: diff_peak={row['diff_peak_gib']:.3f} GiB (saved={row['peak_saved_gib']:.3f} GiB), "
            f"cache={row['total_mib']:.2f} MiB (base={row['base_mib']:.0f} MiB, slab={row['slab_mib']:.2f} MiB, "
            f"reduction={row['reduction_x']:.2f}x), outliers={row['max_bond_outliers']}/{row['max_angle_outliers']}"
        )
        if idx == 0:
            ax_mem.text(
                idx, row["cache_gib"] * 0.50, f"{row['total_mib']:,.0f} MiB\ncache",
                ha="center", va="center", fontsize=9.8, fontweight="bold", color="white", zorder=5
            )
            ax_mem.text(
                idx, row["cache_gib"] + row["other_gib"] * 0.50,
                f"{row['diff_peak_gib']:.2f} GiB\ndiff. peak\n{row['max_bond_outliers']}/{row['max_angle_outliers']} outliers",
                ha="center", va="center", fontsize=9.1, fontweight="bold", color=fs.INK, zorder=5
            )
        else:
            lbl = (
                f"{row['diff_peak_gib']:.2f} GiB (-{row['peak_saved_gib']:.2f})\n"
                f"Cache: {row['total_mib']:,.0f} MiB ({row['reduction_x']:.2f}×)\n"
                f"{row['max_bond_outliers']}/{row['max_angle_outliers']} bond & angle"
            )
            ax_mem.text(
                idx, row["diff_peak_gib"] + 0.16, lbl,
                ha="center", va="bottom", fontsize=8.8, fontweight="bold",
                color=role_text[row["role"]], zorder=6
            )

    mem_legend = [
        Patch(facecolor=COLOR_CONTROL, edgecolor="black", lw=1.2, label="Live GPU logit cache"),
        Patch(facecolor=fs.tint(COLOR_CONTROL, 0.25), edgecolor="black", lw=1.2, label="Weights + diff. activations"),
    ]
    ax_mem.legend(
        handles=mem_legend, loc="upper right", bbox_to_anchor=(1.0, 1.01),
        fontsize=9.8, handlelength=1.35, labelspacing=0.30
    )

    return fs.save(fig, out_dir, STEM_E2E_L1)


def draw_rtx5090_addon(data: dict, out_dir: Path) -> list[Path]:
    """Draw Figure 4: Dedicated RTX 5090 standalone rows=1 kernel latency and rows=3 spill add-on."""
    fig, ax = plt.subplots(1, 1, figsize=(10.6, 5.9))
    height = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.092, right=0.975, top=1 - 1.98 / height, bottom=0.14)

    gpu_sub = f"{data['gpu_short']} (PCIe Gen{data['pcie_gen']})" if data["pcie_gen"] else data["gpu_short"]
    subtitle = fs.settings(
        gpu_sub,
        5,
        None,
        None,
        f"Per-block median, H=16, D=48, {data['repeats']} repeats; standalone rows=1 and rows=3 spill",
    )
    fs.header(fig, TITLE_RTX5090_ADDON, subtitle)

    styles = {
        "bf16_hoststack_pipelined": {"color": COLOR_OFFLOAD, "label": "BF16 offload (pipelined)"},
        "bf16_resident": {"color": COLOR_CONTROL, "label": "BF16 resident"},
        "bf16_resident_grouped": {"color": COLOR_GROUPED, "label": "BF16 resident (grouped)"},
        "v2_r1_int4": {"color": COLOR_INT4, "label": "v2 INT4 (rows=1)"},
        "v2_r1_u2max": {"color": COLOR_U2_VARIANT, "label": "v2 u2_max attn (rows=1, standalone)"},
        "v2_r3_int4": {"color": COLOR_SPILL, "label": "v2 INT4 (rows=3, spill)"},
    }
    keys = [
        "bf16_hoststack_pipelined",
        "bf16_resident",
        "bf16_resident_grouped",
        "v2_r1_int4",
        "v2_r1_u2max",
        "v2_r3_int4",
    ]

    _plot_kernel_panel(
        ax,
        data,
        keys,
        styles,
        "Standalone rows=1 kernels and rows=3 spill",
        ylim=(0.35, 210.0),
        show_ylabel=True,
    )

    job_tag = f" ({data['slurm_job_id']})" if data.get("slurm_job_id") is not None else ""
    print(f"[{STEM_RTX5090_ADDON}] {data['gpu_short']}{job_tag}:")
    for key in keys:
        pts = data["series"][key]["points"]
        vals = ", ".join(
            f"N={p['n']}: {p['median_ms']:.3f} [{p['min_ms']:.3f}, {p['max_ms']:.3f}] ms" for p in pts
        )
        print(f"  {styles[key]['label']:38s}: {vals}")
    print(f"  N=8192 paired ratios: { {k: round(v, 3) for k, v in data['ratios_8192'].items()} }")

    _, offs = _kernel_bar_geometry(len(keys))
    ratios = data["ratios_8192"]
    pb = data["pb_8192"]

    x_int4 = 2.0 + offs[keys.index("v2_r1_int4")]
    y_int4 = float(pb["v2_r1_int4"]["max_ms"])
    ax.annotate(
        f"{ratios['int4_vs_offload_x']:.2f}× vs offload\n{ratios['int4_vs_resident_x']:.2f}× vs resident",
        xy=(x_int4, y_int4 * 1.10),
        xytext=(2.02, 24.5),
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=COLOR_INT4,
        arrowprops={"arrowstyle": "->", "color": COLOR_INT4, "lw": 1.4, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )

    x_r3 = 2.0 + offs[keys.index("v2_r3_int4")]
    y_r3 = float(pb["v2_r3_int4"]["max_ms"])
    ax.annotate(
        f"{ratios['r3_spill_vs_r1_int4_x']:.2f}× slower vs rows=1\n(rows=3 spill)",
        xy=(x_r3, y_r3 * 1.09),
        xytext=(2.53, 88.0),
        ha="right",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=COLOR_OFFLOAD,
        arrowprops={"arrowstyle": "->", "color": COLOR_OFFLOAD, "lw": 1.4, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )

    legend_order = [
        "bf16_hoststack_pipelined",
        "v2_r1_int4",
        "bf16_resident",
        "v2_r1_u2max",
        "bf16_resident_grouped",
        "v2_r3_int4",
    ]
    handles = [
        Patch(
            facecolor=styles[k]["color"],
            edgecolor="black",
            linewidth=1.2,
            label=styles[k]["label"],
        )
        for k in legend_order
    ]
    err_handle = ax.errorbar(
        [],
        [],
        yerr=[1.0],
        fmt="none",
        ecolor="black",
        elinewidth=1.3,
        capsize=3.0,
        label=f"Min-max ({data['repeats']} repeats)",
    )
    handles.append(err_handle)
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 1 - 0.94 / height),
        ncol=4,
        fontsize=10.2,
        handlelength=1.3,
        columnspacing=1.10,
        labelspacing=0.40,
    )

    return fs.save(fig, out_dir, STEM_RTX5090_ADDON)


def render_all(data_root: Path, out_dir: Path) -> list[Path]:
    """Load all eight gate JSONs under ``data_root`` and write all five PNG + PDF pairs."""
    root = Path(data_root)
    g51 = load_json(root / GATE51_REL)
    g51_tail = load_json(root / GATE51_TAIL_REL)
    g52a = load_json(root / GATE52A_REL)
    g52 = load_json(root / GATE52_REL)
    g54_pro6000 = load_json(root / GATE54B_PRO6000_REL)
    g54_5090 = load_json(root / GATE54B_5090_REL)
    g56 = load_json(root / GATE56_REL)
    g57a = load_json(root / GATE57A_REL)

    fs.apply()
    paths: list[Path] = []
    paths.extend(draw_trunk_z(extract_trunk_z(g52a, g57a), out_dir))
    paths.extend(draw_accuracy_pcie(extract_accuracy_pcie(g51, g51_tail, g52), out_dir))
    paths.extend(draw_pro6000_kernel_speed(extract_pro6000_kernel_speed(g54_pro6000), out_dir))
    paths.extend(draw_e2e_l1(extract_e2e_l1(g56), out_dir))
    paths.extend(draw_rtx5090_addon(extract_rtx5090_addon(g54_5090), out_dir))
    return paths


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="directory containing gate51/52/54b/56/57a JSON files (default: %(default)s)",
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
