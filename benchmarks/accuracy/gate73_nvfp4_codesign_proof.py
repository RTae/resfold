"""Gate 73: Overnight Scientific Proof Harness for DiagExcised Blackwell NVFP4 Co-Design.

Standalone research proof harness without editing ``src/`` or any existing tracked file.
Executes three linked scientific probes across real AlphaFold 3 (48 blocks, 11 passes) and
Boltz-2 (64 blocks, 4 passes) Pairformer trunks:

  - Probe P1 (``--stage p1``): Double-Jeopardy + Kurtosis Crossover + Storage Coupling Proof.
    Measures true ``UE4M3`` subnormal and zero-flush rates (before ``clamp_min(2^-9)``),
    covalent-neighbor zero-flush rates, ``g_hi`` contraction on diagonal tiles, 18-arm snapshot
    anatomy (P1-A) including Four Over Six (arXiv:2512.02010), shared-scale ZenMargin, byte-matched
    ``INT4 1x16 UE4M3``, ``MXFP4``, and ``16x16`` ``INT4`` rivals, plus 48/64-block single-pass
    chained Q3 drift (P1-B).
  - Probe P2 (``--stage p2``): Cracking the 66.64% ``TriAttn`` Amdahl Wall across all 30 Gate 68/69
    cells (5 sampled blocks x 2 directions x {2k_30gd af3, 2k_30gd boltz2, 4k_10fd af3}) with
    18 arms covering per-(row, head) pre-excision, ``Q`` self-row excision, exact ``SmoothK`` /
    ``SmoothV``, SageAttention3 two-level ``NVFP4`` ``P``, zero-waste ``m16n8k64`` K64 packed-limb
    ``QK^T`` for ``D=32``, hybrid ``R_32``-FP8 ``QK^T`` + ``NVFP4`` ``PV``, and full 2-limb ceilings.
  - Probe P3 (``--stage p3``): L2 Residual-Energy Oracle vs Naive ``g_lo / g_hi`` & Adaptive
    1/2-Limb ``NVFP4`` (P3-A 528/256-block clean telemetry + single-pass Q3 ``p``-sweep including
    per-channel ``TriMul`` L2 routing; P3-B full Level-3 E2E folds + USalign/lDDT/DockQ/CCP4 scoring).

All Level-3 accuracy evaluations emulate low-bit DiagExcised compute and per-sublayer pair storage
numerically on a resident BF16 pair grid to prove Level-1/2/3 numerical and structural accuracy only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from functools import lru_cache  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate66_channel_rotation_z_probe as gate66  # noqa: E402
from benchmarks.accuracy import gate68_diag_compute_and_chain_probe as gate68  # noqa: E402
from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate71_blackwell_nvfp4_co_design as gate71  # noqa: E402
from benchmarks.accuracy.attention_input_error import RULE_7_BAR, RULE_B_BAR  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _kurtosis,
    _null_mean,
    _patched_attrs,
    _ratio_record,
    _round_e4m3,
    _sampled_blocks,
    error_summary,
    per_vector_errors,
    quant_nvfp4,
)
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload  # noqa: E402
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    _rel_rmse,
    apply_channel_rotation,
    randomized_hadamard,
)
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    DEFAULT_AF3_RECYCLES,
    DEFAULT_BOLTZ2_RECYCLES,
    _boltz2_contact_mass,
    _StopAfterTrunkRecycles,
)
from benchmarks.accuracy.gate68_diag_compute_and_chain_probe import (  # noqa: E402
    _score_contact_jaccard,
    build_chain_info,
    chain_contact_matrix,
    classify_chain_blocks,
    diag_excised_triattn_lse,
)
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    quant_fp8_fp32scale_last,
)
from benchmarks.kernels import _gate72_pair_4b4b as gate72_pair  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.fused_transition import fused_transition  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

GIB = gate70.GIB
DEFAULT_PREPARED_DIR = gate70.DEFAULT_PREPARED_DIR
DEFAULT_USALIGN = gate70.DEFAULT_USALIGN
MAIN_TRUNK_MIN_BLOCKS = gate70.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_CHUNK_ROWS = 128
DEFAULT_SAMPLE_ROWS = 24
C_PAIR = 128
TILE_SPATIAL = 16
INT4_QMAX = 7.0
SCALE_FLOOR_I4 = 1e-7
_TWO_POW_NEG9 = 2.0**-9
_TWO_POW_NEG6 = 2.0**-6

# Canonical targets for P1 & P2 (5 blocks x 2 dirs x 3 targets = 30 cells in P2).
CANONICAL_PROBE_TARGETS: tuple[tuple[str, str], ...] = (
    ("2k_30gd", "af3"),
    ("2k_30gd", "boltz2"),
    ("4k_10fd", "af3"),
)

# ------------------------------------------------------------------ 1. Quantizers & Exact Byte-Count Registry

_STORAGE_BASE_FMTS: tuple[str, ...] = (
    "nvfp4_t16",
    "nvfp4_4over6_t16",
    "nvfp4_shared_zenmargin_t16",
    "nvfp4_c128",
    "mxfp4",
    "i4_t16_c16",
    "i4_t16_c1",
    "i4_1x16_ue4m3",
)

P1A_ARMS: tuple[str, ...] = (
    *[f"{prefix}_{fmt}" for fmt in _STORAGE_BASE_FMTS for prefix in ("raw", "de0")],
    "ctrl_int4_i8lo_full",
    "pos_ctrl_de0_nvfp4_4b0b",
)

P1B_ARMS_2K: tuple[str, ...] = (
    *[
        f"{prefix}_{fmt}"
        for fmt in (
            "nvfp4_t16",
            "nvfp4_4over6_t16",
            "nvfp4_shared_zenmargin_t16",
            "mxfp4",
            "i4_t16_c16",
            "i4_t16_c1",
        )
        for prefix in ("raw", "de0")
    ],
    "de0_i4_1x16_ue4m3",
    "ctrl_int4_i8lo_full",
    "pos_ctrl_de0_nvfp4_4b0b",
)

P1B_ARMS_4K: tuple[str, ...] = (
    "raw_nvfp4_t16",
    "de0_nvfp4_t16",
    "de0_nvfp4_4over6_t16",
    "raw_mxfp4",
    "de0_mxfp4",
    "de0_i4_t16_c1",
    "de0_i4_t16_c16",
    "ctrl_int4_i8lo_full",
    "pos_ctrl_de0_nvfp4_4b0b",
)


def _strip_storage_prefix(fmt: str) -> tuple[str, bool]:
    """Return ``(canonical_base_fmt, has_diag_1d)`` for any Gate 73 storage format or arm name."""
    if fmt == "ctrl_int4_i8lo_full" or fmt == "int4_i8lo_full":
        return "ctrl_int4_i8lo_full", False
    if fmt in ("pos_ctrl_de0_nvfp4_4b0b", "nvfp4_4b0b", "de0_nvfp4_4b0b"):
        return "pos_ctrl_de0_nvfp4_4b0b", True
    if fmt == "de0_t16_nvfp4_4b4b":
        return "nvfp4_t16", True
    if fmt == "de0_t16_i4_i4lo":
        return "i4_t16_c16", True
    if fmt.startswith("de0_"):
        return fmt[4:], True
    if fmt.startswith("raw_"):
        return fmt[4:], False
    return fmt, False


def compute_gate73_bytes_per_pair(fmt: str, n: int) -> dict[str, Any]:
    """Return exact GPU, Host, 1D-diagonal, and total bytes/pair for ``[N, N, 128]`` pair storage."""
    n_int = int(n)
    if n_int <= 0:
        raise ValueError(f"n must be positive, got {n}")
    base, has_diag_1d = _strip_storage_prefix(fmt)
    pairs = n_int * n_int
    nt = (n_int + TILE_SPATIAL - 1) // TILE_SPATIAL
    nc128 = (n_int + 127) // 128
    diag_bytes = (n_int * C_PAIR * 2) if has_diag_1d else 0

    if base in ("nvfp4_t16", "nvfp4_4over6_t16", "i4_1x16_ue4m3"):
        gpu_off = pairs * 72 + nt * nt * 4
        host_off = pairs * 72 + nt * nt * 4
    elif base == "nvfp4_shared_zenmargin_t16":
        gpu_off = pairs * 72 + nt * nt * 4
        host_off = pairs * 64
    elif base == "nvfp4_c128":
        gpu_off = pairs * 72 + nc128 * 4
        host_off = pairs * 72 + nc128 * 4
    elif base == "mxfp4":
        gpu_off = pairs * 68
        host_off = pairs * 68
    elif base == "i4_t16_c16":
        gpu_off = pairs * 64 + nt * nt * 8 * 2
        host_off = pairs * 64 + nt * nt * 8 * 2
    elif base == "i4_t16_c1":
        gpu_off = pairs * 64 + nt * nt * C_PAIR * 2
        host_off = pairs * 64 + nt * nt * C_PAIR * 2
    elif base == "ctrl_int4_i8lo_full":
        gpu_off = pairs * 72
        host_off = pairs * 136
    elif base == "pos_ctrl_de0_nvfp4_4b0b":
        gpu_off = pairs * 72 + nt * nt * 4
        host_off = 0
    else:
        raise ValueError(f"unsupported Gate 73 storage format {fmt!r}")

    gpu_bytes = gpu_off + diag_bytes
    host_bytes = host_off
    total_bytes = gpu_bytes + host_bytes
    return {
        "fmt": fmt,
        "base_fmt": base,
        "n": n_int,
        "has_diag_1d": bool(has_diag_1d),
        "gpu_bytes": int(gpu_bytes),
        "host_bytes": int(host_bytes),
        "diag_bytes": int(diag_bytes),
        "total_bytes": int(total_bytes),
        "gpu_bytes_per_pair": round(float(gpu_bytes) / float(pairs), 6),
        "host_bytes_per_pair": round(float(host_bytes) / float(pairs), 6),
        "offdiag_bytes_per_pair": round(float(gpu_off + host_off) / float(pairs), 6),
        "total_bytes_per_pair": round(float(total_bytes) / float(pairs), 6),
    }


def _normalize_spatial_valid(x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor | None:
    """Broadcast ``valid`` to ``x`` shape (supporting ``[R, N]`` or ``[R, N, C]`` bool masks)."""
    if valid is None:
        return None
    vm = valid.to(device=x.device, dtype=torch.bool)
    if vm.ndim == x.ndim - 1:
        vm = vm.unsqueeze(-1)
    return vm.expand_as(x)


def _tile16_amax(clean_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Compute per-``16x16`` spatial tile FP32 amax on ``[R, N, C]`` and expand back to ``[R, N]``."""
    r_cnt, n_cols, c_dim = clean_3d.shape
    pad_r = (-r_cnt) % TILE_SPATIAL
    pad_c = (-n_cols) % TILE_SPATIAL
    if pad_r or pad_c:
        xp = F.pad(clean_3d, (0, 0, 0, pad_c, 0, pad_r))
    else:
        xp = clean_3d
    n_tr = xp.shape[0] // TILE_SPATIAL
    n_tc = xp.shape[1] // TILE_SPATIAL
    amax_tile = (
        xp.view(n_tr, TILE_SPATIAL, n_tc, TILE_SPATIAL, c_dim)
        .abs()
        .amax(dim=(1, 3, 4))
    )  # [n_tr, n_tc]
    amax_exp = (
        amax_tile[:, None, :, None]
        .expand(n_tr, TILE_SPATIAL, n_tc, TILE_SPATIAL)
        .reshape(n_tr * TILE_SPATIAL, n_tc * TILE_SPATIAL)[:r_cnt, :n_cols]
    )
    return amax_tile, amax_exp, n_tr, n_tc


def _quant_nvfp4_t16_core(
    x: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    four_over_six: bool = False,
    need_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any] | None]:
    """Core sync-free 16x16 spatial-tile NVFP4 quantizer returning ``(dec_f32, s_eff_blk, active_blk, stats)``.

    Preserves ``~valid`` entries verbatim in ``dec_f32`` while strictly excluding them from tile ``g``,
    ``1x16`` micro-block scales, and UE4M3 underflow statistics.
    """
    squeezed = x.ndim == 2
    x3 = x.unsqueeze(0) if squeezed else x
    if x3.ndim != 3:
        raise ValueError(f"quant_nvfp4_t16 expects 2D or 3D tensor, got shape {tuple(x.shape)}")
    v3 = valid.unsqueeze(0) if (squeezed and valid is not None) else valid

    xf = x3.float()
    r_cnt, n_cols, c_dim = xf.shape
    vm = _normalize_spatial_valid(xf, v3)
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf

    pad_ch = (-c_dim) % 16
    clean_p = F.pad(clean, (0, pad_ch)) if pad_ch else clean
    c_pad = clean_p.shape[-1]
    k_g = c_pad // 16

    amax_tile, amax_tile_exp, _, _ = _tile16_amax(clean_p)
    g_scale_tile = (amax_tile / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)
    g_exp = (amax_tile_exp / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30).unsqueeze(-1).unsqueeze(-1)
    g_nz_exp = (amax_tile_exp > 0.0).unsqueeze(-1).unsqueeze(-1)

    grp = clean_p.view(r_cnt, n_cols, k_g, 16)
    amax = grp.abs().amax(dim=-1, keepdim=True)  # [R, N, K_g, 1]
    active_blk = (amax > 0.0) & g_nz_exp

    # Standard s_6 candidate (always evaluated; valid UE4M3 byte in NVFP4).
    s_ideal_6 = (amax / (E2M1_MAX * g_exp)).clamp(max=E4M3_MAX)
    s_raw_6 = _round_e4m3(s_ideal_6).float()
    s_e4m3_6 = s_raw_6.clamp_min(_TWO_POW_NEG9)
    s_eff_6 = torch.where(active_blk, s_e4m3_6 * g_exp, 1.0)
    dec_6 = torch.where(active_blk, gate71._round_e2m1_torch(grp / s_eff_6) * s_eff_6, 0.0)

    if four_over_six:
        # Four Over Six (arXiv:2512.02010): evaluate s_4 candidate and pick per-block argmin MSE.
        s_ideal_4 = (amax / (4.0 * g_exp)).clamp(max=E4M3_MAX)
        s_raw_4 = _round_e4m3(s_ideal_4).float()
        s_e4m3_4 = s_raw_4.clamp_min(_TWO_POW_NEG9)
        s_eff_4 = torch.where(active_blk, s_e4m3_4 * g_exp, 1.0)
        dec_4 = torch.where(active_blk, gate71._round_e2m1_torch(grp / s_eff_4) * s_eff_4, 0.0)
        mse_6 = (grp - dec_6).square().sum(dim=-1, keepdim=True)
        mse_4 = (grp - dec_4).square().sum(dim=-1, keepdim=True)
        use_4 = active_blk & (mse_4 < mse_6)
        dec_grp = torch.where(use_4, dec_4, dec_6)
        s_raw = torch.where(use_4, s_raw_4, s_raw_6)
        s_eff = torch.where(use_4, s_eff_4, s_eff_6)
    else:
        use_4 = None
        dec_grp = dec_6
        s_raw = s_raw_6
        s_eff = s_eff_6

    dec_f = dec_grp.view(r_cnt, n_cols, c_pad)[..., :c_dim]
    if vm is not None:
        dec_f = torch.where(vm, dec_f, xf)

    stats: dict[str, Any] | None = None
    if need_stats:
        n_active = int(active_blk.sum().item())
        sub_cnt = int((active_blk & (s_raw > 0.0) & (s_raw < _TWO_POW_NEG6)).sum().item())
        z_cnt = int((active_blk & (s_raw == 0.0)).sum().item())
        f46_cnt = int(use_4.sum().item()) if use_4 is not None else 0
        denom = max(n_active, 1)
        stats = {
            "g_scale": g_scale_tile,
            "g_amax": amax_tile,
            "active_blocks": n_active,
            "ue4m3_subnormal_frac": float(sub_cnt) / float(denom) if n_active > 0 else 0.0,
            "ue4m3_zero_frac": float(z_cnt) / float(denom) if n_active > 0 else 0.0,
            "four_over_six_frac": float(f46_cnt) / float(denom) if n_active > 0 else 0.0,
        }

    if squeezed:
        dec_f = dec_f.squeeze(0)
        s_eff = s_eff.squeeze(0)
        active_blk = active_blk.squeeze(0)
    return dec_f, s_eff, active_blk, stats


def quant_nvfp4_t16(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    four_over_six: bool = False,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """16x16 spatial-tile NVFP4 (FP32 ``g = amax_tile / 2688`` + ``1x16 UE4M3`` + ``E2M1``)."""
    if x.numel() == 0:
        empty_stats = {
            "g_scale": torch.empty((0, 0), device=x.device, dtype=torch.float32),
            "g_amax": torch.empty((0, 0), device=x.device, dtype=torch.float32),
            "active_blocks": 0,
            "ue4m3_subnormal_frac": 0.0,
            "ue4m3_zero_frac": 0.0,
            "four_over_six_frac": 0.0,
        }
        return (x.clone(), empty_stats) if return_stats else x.clone()
    dec_f, _, _, stats = _quant_nvfp4_t16_core(
        x, valid=valid, four_over_six=four_over_six, need_stats=return_stats
    )
    out = dec_f.to(x.dtype)
    if return_stats:
        assert stats is not None
        return out, stats
    return out


def _median_g_ratio(g_lo: torch.Tensor, g_hi: torch.Tensor) -> float:
    mask = g_hi > 1e-20
    if not bool(mask.any().item()):
        return 0.0
    ratios = (g_lo[mask] / g_hi[mask]).float()
    return float(torch.median(ratios).item())


def quant_nvfp4_2limb_t16(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    four_over_six: bool = False,
    shared_scale: bool = False,
    return_stats: bool = False,
    return_limbs: bool = False,
) -> Any:
    """16x16 spatial-tile 2-limb NVFP4 (independent scales or shared-scale ZenMargin control)."""
    if x.numel() == 0:
        z = torch.zeros_like(x)
        st = {
            "g_scale_hi": torch.empty((0, 0), device=x.device, dtype=torch.float32),
            "g_scale_lo": torch.empty((0, 0), device=x.device, dtype=torch.float32),
            "ue4m3_subnormal_frac": 0.0,
            "ue4m3_zero_frac": 0.0,
            "ue4m3_subnormal_frac_lo": 0.0,
            "ue4m3_zero_frac_lo": 0.0,
            "l2_residual_ratio": 0.0,
            "linf_g_ratio": 0.0,
            "four_over_six_frac": 0.0,
        }
        if return_limbs:
            return (x.clone(), z, st) if return_stats else (x.clone(), z)
        return (x.clone(), st) if return_stats else x.clone()

    xf = x.float()
    vm = _normalize_spatial_valid(xf, valid)
    hi_f, s_hi_eff, active_hi, stats_hi = _quant_nvfp4_t16_core(
        xf, valid=valid, four_over_six=four_over_six, need_stats=return_stats
    )
    rem_f = xf - hi_f  # strictly 0 on ~valid because hi_f == xf there

    if shared_scale:
        # Shared-scale ZenMargin: reuse Limb 1's per-block scale / 6.0 (zero extra scale bytes -> 136.02 B/pair).
        squeezed = xf.ndim == 2
        rem3 = rem_f.unsqueeze(0) if squeezed else rem_f
        s_hi3 = s_hi_eff.unsqueeze(0) if squeezed else s_hi_eff
        act3 = active_hi.unsqueeze(0) if squeezed else active_hi
        r_cnt, n_cols, c_dim = rem3.shape
        pad_ch = (-c_dim) % 16
        rem_p = F.pad(rem3, (0, pad_ch)) if pad_ch else rem3
        c_pad = rem_p.shape[-1]
        k_g = c_pad // 16
        rem_grp = rem_p.view(r_cnt, n_cols, k_g, 16)
        s_lo_eff = s_hi3 / E2M1_MAX
        lo_grp = torch.where(act3, gate71._round_e2m1_torch(rem_grp / s_lo_eff) * s_lo_eff, 0.0)
        lo_f = lo_grp.view(r_cnt, n_cols, c_pad)[..., :c_dim]
        if squeezed:
            lo_f = lo_f.squeeze(0)
        if vm is not None:
            lo_f = torch.where(vm, lo_f, 0.0)
        stats_lo = None
        if return_stats and stats_hi is not None:
            stats_lo = {
                "g_scale": stats_hi["g_scale"] / E2M1_MAX,
                "ue4m3_subnormal_frac": stats_hi["ue4m3_subnormal_frac"],
                "ue4m3_zero_frac": stats_hi["ue4m3_zero_frac"],
            }
    else:
        lo_f, _, _, stats_lo = _quant_nvfp4_t16_core(
            rem_f, valid=valid, four_over_six=four_over_six, need_stats=return_stats
        )
        if vm is not None:
            lo_f = torch.where(vm, lo_f, 0.0)

    total_f = hi_f + lo_f
    stats: dict[str, Any] | None = None
    if return_stats:
        assert stats_hi is not None and stats_lo is not None
        hi_v = hi_f[vm] if vm is not None else hi_f
        lo_v = lo_f[vm] if vm is not None else lo_f
        hi_norm = float(hi_v.square().sum().sqrt().item()) if hi_v.numel() else 0.0
        lo_norm = float(lo_v.square().sum().sqrt().item()) if lo_v.numel() else 0.0
        g_hi = stats_hi["g_scale"]
        g_lo = stats_lo["g_scale"]
        stats = {
            "g_scale_hi": g_hi,
            "g_scale_lo": g_lo,
            "ue4m3_subnormal_frac": stats_hi["ue4m3_subnormal_frac"],
            "ue4m3_zero_frac": stats_hi["ue4m3_zero_frac"],
            "ue4m3_subnormal_frac_lo": stats_lo["ue4m3_subnormal_frac"],
            "ue4m3_zero_frac_lo": stats_lo["ue4m3_zero_frac"],
            "four_over_six_frac": stats_hi["four_over_six_frac"],
            "l2_residual_ratio": lo_norm / max(hi_norm, 1e-12) if hi_norm > 0.0 else 0.0,
            "linf_g_ratio": (1.0 / E2M1_MAX) if shared_scale else _median_g_ratio(g_lo, g_hi),
        }

    if return_limbs:
        hi_out, lo_out = hi_f.to(x.dtype), lo_f.to(x.dtype)
        return (hi_out, lo_out, stats) if return_stats else (hi_out, lo_out)
    out = total_f.to(x.dtype)
    return (out, stats) if return_stats else out


def _quant_nvfp4_chunk_1limb(
    xf: torch.Tensor,
    vm: torch.Tensor | None,
    *,
    need_stats: bool = False,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Single-limb NVFP4 sharing one FP32 ``g`` across the entire chunk ``[R_chunk, N, C]``."""
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf
    c_dim = clean.shape[-1]
    pad_ch = (-c_dim) % 16
    clean_p = F.pad(clean, (0, pad_ch)) if pad_ch else clean
    g_amax = clean_p.abs().amax()
    g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)

    grp = clean_p.unflatten(-1, (-1, 16))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    active = (amax > 0.0) & (g_amax > 0.0)
    s_ideal = (amax / (E2M1_MAX * g_scale)).clamp(max=E4M3_MAX)
    s_raw = _round_e4m3(s_ideal).float()
    s_e4m3 = s_raw.clamp_min(_TWO_POW_NEG9)
    s_eff = torch.where(active, s_e4m3 * g_scale, 1.0)
    dec = torch.where(active, gate71._round_e2m1_torch(grp / s_eff) * s_eff, 0.0)
    dec_f = dec.flatten(-2)[..., :c_dim]
    if vm is not None:
        dec_f = torch.where(vm, dec_f, xf)

    st: dict[str, Any] | None = None
    if need_stats:
        n_act = int(active.sum().item())
        sub_c = int((active & (s_raw > 0.0) & (s_raw < _TWO_POW_NEG6)).sum().item())
        z_c = int((active & (s_raw == 0.0)).sum().item())
        st = {
            "g_scale": float(g_scale.item()),
            "active_blocks": n_act,
            "sub_cnt": sub_c,
            "zero_cnt": z_c,
        }
    return dec_f, st


def quant_nvfp4_c128_2limb(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    return_stats: bool = False,
    return_limbs: bool = False,
    chunk_rows: int = 128,
) -> Any:
    """Gate 71 128-row-chunk global-``g`` 2-limb NVFP4 (144.0 B/pair)."""
    if x.numel() == 0:
        z = torch.zeros_like(x)
        st = {
            "g_scale_hi": torch.empty((0,), device=x.device, dtype=torch.float32),
            "g_scale_lo": torch.empty((0,), device=x.device, dtype=torch.float32),
            "ue4m3_subnormal_frac": 0.0,
            "ue4m3_zero_frac": 0.0,
            "ue4m3_subnormal_frac_lo": 0.0,
            "ue4m3_zero_frac_lo": 0.0,
            "l2_residual_ratio": 0.0,
            "linf_g_ratio": 0.0,
        }
        if return_limbs:
            return (x.clone(), z, st) if return_stats else (x.clone(), z)
        return (x.clone(), st) if return_stats else x.clone()

    squeezed = x.ndim == 2
    x3 = x.unsqueeze(0) if squeezed else x
    v3 = valid.unsqueeze(0) if (squeezed and valid is not None) else valid
    xf = x3.float()
    vm = _normalize_spatial_valid(xf, v3)
    r_tot = xf.shape[0]
    hi_f = torch.empty_like(xf)
    lo_f = torch.empty_like(xf)

    g_hi_list: list[float] = []
    g_lo_list: list[float] = []
    act_hi_sum = sub_hi_sum = z_hi_sum = 0
    act_lo_sum = sub_lo_sum = z_lo_sum = 0

    for r0 in range(0, r_tot, max(1, int(chunk_rows))):
        r1 = min(r0 + int(chunk_rows), r_tot)
        vm_c = vm[r0:r1] if vm is not None else None
        h_c, st_h = _quant_nvfp4_chunk_1limb(xf[r0:r1], vm_c, need_stats=return_stats)
        rem_c = xf[r0:r1] - h_c
        l_c, st_l = _quant_nvfp4_chunk_1limb(rem_c, vm_c, need_stats=return_stats)
        if vm_c is not None:
            l_c = torch.where(vm_c, l_c, 0.0)
        hi_f[r0:r1] = h_c
        lo_f[r0:r1] = l_c
        if return_stats and st_h is not None and st_l is not None:
            g_hi_list.append(st_h["g_scale"])
            g_lo_list.append(st_l["g_scale"])
            act_hi_sum += st_h["active_blocks"]
            sub_hi_sum += st_h["sub_cnt"]
            z_hi_sum += st_h["zero_cnt"]
            act_lo_sum += st_l["active_blocks"]
            sub_lo_sum += st_l["sub_cnt"]
            z_lo_sum += st_l["zero_cnt"]

    stats: dict[str, Any] | None = None
    if return_stats:
        g_hi_t = torch.tensor(g_hi_list, device=x.device, dtype=torch.float32)
        g_lo_t = torch.tensor(g_lo_list, device=x.device, dtype=torch.float32)
        hi_v = hi_f[vm] if vm is not None else hi_f
        lo_v = lo_f[vm] if vm is not None else lo_f
        hi_norm = float(hi_v.square().sum().sqrt().item()) if hi_v.numel() else 0.0
        lo_norm = float(lo_v.square().sum().sqrt().item()) if lo_v.numel() else 0.0
        stats = {
            "g_scale_hi": g_hi_t,
            "g_scale_lo": g_lo_t,
            "ue4m3_subnormal_frac": sub_hi_sum / max(act_hi_sum, 1) if act_hi_sum else 0.0,
            "ue4m3_zero_frac": z_hi_sum / max(act_hi_sum, 1) if act_hi_sum else 0.0,
            "ue4m3_subnormal_frac_lo": sub_lo_sum / max(act_lo_sum, 1) if act_lo_sum else 0.0,
            "ue4m3_zero_frac_lo": z_lo_sum / max(act_lo_sum, 1) if act_lo_sum else 0.0,
            "l2_residual_ratio": lo_norm / max(hi_norm, 1e-12) if hi_norm > 0.0 else 0.0,
            "linf_g_ratio": _median_g_ratio(g_lo_t, g_hi_t),
        }

    if squeezed:
        hi_f = hi_f.squeeze(0)
        lo_f = lo_f.squeeze(0)
    if return_limbs:
        hi_out, lo_out = hi_f.to(x.dtype), lo_f.to(x.dtype)
        return (hi_out, lo_out, stats) if return_stats else (hi_out, lo_out)
    out = (hi_f + lo_f).to(x.dtype)
    return (out, stats) if return_stats else out


def quant_mxfp4_2limb(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    return_stats: bool = False,
    return_limbs: bool = False,
) -> Any:
    """OCP MXFP4 ``1x32 UE8M0`` independent 2-limb quantizer (136.0 B/pair)."""
    if x.numel() == 0:
        z = torch.zeros_like(x)
        st = {
            "g_scale_hi": None,
            "g_scale_lo": None,
            "ue4m3_subnormal_frac": None,
            "ue4m3_zero_frac": None,
            "l2_residual_ratio": 0.0,
            "linf_g_ratio": None,
        }
        if return_limbs:
            return (x.clone(), z, st) if return_stats else (x.clone(), z)
        return (x.clone(), st) if return_stats else x.clone()

    xf = x.float()
    vm = _normalize_spatial_valid(xf, valid)
    hi_f = gate71.quant_mxfp4(xf, group_size=32, valid=vm).float()
    rem_f = xf - hi_f
    lo_f = gate71.quant_mxfp4(rem_f, group_size=32, valid=vm).float()
    if vm is not None:
        lo_f = torch.where(vm, lo_f, 0.0)

    stats: dict[str, Any] | None = None
    if return_stats:
        hi_v = hi_f[vm] if vm is not None else hi_f
        lo_v = lo_f[vm] if vm is not None else lo_f
        hi_norm = float(hi_v.square().sum().sqrt().item()) if hi_v.numel() else 0.0
        lo_norm = float(lo_v.square().sum().sqrt().item()) if lo_v.numel() else 0.0
        stats = {
            "g_scale_hi": None,
            "g_scale_lo": None,
            "ue4m3_subnormal_frac": None,
            "ue4m3_zero_frac": None,
            "l2_residual_ratio": lo_norm / max(hi_norm, 1e-12) if hi_norm > 0.0 else 0.0,
            "linf_g_ratio": None,
        }

    if return_limbs:
        hi_out, lo_out = hi_f.to(x.dtype), lo_f.to(x.dtype)
        return (hi_out, lo_out, stats) if return_stats else (hi_out, lo_out)
    out = (hi_f + lo_f).to(x.dtype)
    return (out, stats) if return_stats else out


def _quant_i4_tile16_1limb(
    xf: torch.Tensor,
    vm: torch.Tensor | None,
    *,
    ch_group: int,
) -> torch.Tensor:
    """Symmetric INT4 ``[-7, 7]`` with FP16 scale per ``16x16 x ch_group`` block."""
    r_cnt, n_cols, c_dim = xf.shape
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf
    pad_r = (-r_cnt) % TILE_SPATIAL
    pad_c = (-n_cols) % TILE_SPATIAL
    pad_ch = (-c_dim) % ch_group
    if pad_r or pad_c or pad_ch:
        xp = F.pad(clean, (0, pad_ch, 0, pad_c, 0, pad_r))
    else:
        xp = clean
    n_tr = xp.shape[0] // TILE_SPATIAL
    n_tc = xp.shape[1] // TILE_SPATIAL
    k_g = xp.shape[2] // ch_group
    tiles = xp.view(n_tr, TILE_SPATIAL, n_tc, TILE_SPATIAL, k_g, ch_group)
    amax = tiles.abs().amax(dim=(1, 3, 5), keepdim=True)
    s_fp16 = (amax / INT4_QMAX).clamp(max=65504.0).to(torch.float16)
    s = s_fp16.float()
    active = s > SCALE_FLOOR_I4
    safe_s = torch.where(active, s, 1.0)
    q = torch.where(active, torch.round((tiles / safe_s).clamp(-INT4_QMAX, INT4_QMAX)), 0.0)
    dec = (q * s).reshape(n_tr * TILE_SPATIAL, n_tc * TILE_SPATIAL, k_g * ch_group)[:r_cnt, :n_cols, :c_dim]
    if vm is not None:
        dec = torch.where(vm, dec, xf)
    return dec


def _quant_i4_tile16_2limb(
    x: torch.Tensor,
    *,
    ch_group: int,
    valid: torch.Tensor | None = None,
    return_stats: bool = False,
    return_limbs: bool = False,
) -> Any:
    if x.numel() == 0:
        z = torch.zeros_like(x)
        st = {
            "g_scale_hi": None,
            "g_scale_lo": None,
            "ue4m3_subnormal_frac": None,
            "ue4m3_zero_frac": None,
            "l2_residual_ratio": 0.0,
            "linf_g_ratio": None,
        }
        if return_limbs:
            return (x.clone(), z, st) if return_stats else (x.clone(), z)
        return (x.clone(), st) if return_stats else x.clone()

    squeezed = x.ndim == 2
    x3 = x.unsqueeze(0) if squeezed else x
    v3 = valid.unsqueeze(0) if (squeezed and valid is not None) else valid
    xf = x3.float()
    vm = _normalize_spatial_valid(xf, v3)
    hi_f = _quant_i4_tile16_1limb(xf, vm, ch_group=ch_group)
    rem_f = xf - hi_f
    lo_f = _quant_i4_tile16_1limb(rem_f, vm, ch_group=ch_group)
    if vm is not None:
        lo_f = torch.where(vm, lo_f, 0.0)

    stats: dict[str, Any] | None = None
    if return_stats:
        hi_v = hi_f[vm] if vm is not None else hi_f
        lo_v = lo_f[vm] if vm is not None else lo_f
        hi_norm = float(hi_v.square().sum().sqrt().item()) if hi_v.numel() else 0.0
        lo_norm = float(lo_v.square().sum().sqrt().item()) if lo_v.numel() else 0.0
        stats = {
            "g_scale_hi": None,
            "g_scale_lo": None,
            "ue4m3_subnormal_frac": None,
            "ue4m3_zero_frac": None,
            "l2_residual_ratio": lo_norm / max(hi_norm, 1e-12) if hi_norm > 0.0 else 0.0,
            "linf_g_ratio": None,
        }

    if squeezed:
        hi_f = hi_f.squeeze(0)
        lo_f = lo_f.squeeze(0)
    if return_limbs:
        hi_out, lo_out = hi_f.to(x.dtype), lo_f.to(x.dtype)
        return (hi_out, lo_out, stats) if return_stats else (hi_out, lo_out)
    out = (hi_f + lo_f).to(x.dtype)
    return (out, stats) if return_stats else out


def quant_i4_t16_c16_2limb(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    return_stats: bool = False,
    return_limbs: bool = False,
) -> Any:
    """Gate 72 ``16x16x16`` (4,096 elem/FP16 scale) 2-limb symmetric INT4 (128.13 B/pair)."""
    return _quant_i4_tile16_2limb(
        x, ch_group=16, valid=valid, return_stats=return_stats, return_limbs=return_limbs
    )


def quant_i4_t16_c1_2limb(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    return_stats: bool = False,
    return_limbs: bool = False,
) -> Any:
    """Gate 67/70 ``16x16x1`` per-channel (256 elem/FP16 scale) 2-limb symmetric INT4 (130.00 B/pair)."""
    return _quant_i4_tile16_2limb(
        x, ch_group=1, valid=valid, return_stats=return_stats, return_limbs=return_limbs
    )


def _quant_i4_1x16_ue4m3_1limb(
    xf: torch.Tensor,
    vm: torch.Tensor | None,
    *,
    need_stats: bool = False,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Byte-matched ``16x16`` FP32 ``g`` + ``1x16 UE4M3`` + uniform symmetric ``INT4 [-7, 7]``."""
    r_cnt, n_cols, c_dim = xf.shape
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf
    pad_ch = (-c_dim) % 16
    clean_p = F.pad(clean, (0, pad_ch)) if pad_ch else clean
    c_pad = clean_p.shape[-1]
    k_g = c_pad // 16

    amax_tile, amax_tile_exp, _, _ = _tile16_amax(clean_p)
    g_scale_tile = (amax_tile / (INT4_QMAX * E4M3_MAX)).clamp_min(1e-30)
    g_exp = (amax_tile_exp / (INT4_QMAX * E4M3_MAX)).clamp_min(1e-30).unsqueeze(-1).unsqueeze(-1)
    g_nz_exp = (amax_tile_exp > 0.0).unsqueeze(-1).unsqueeze(-1)

    grp = clean_p.view(r_cnt, n_cols, k_g, 16)
    amax = grp.abs().amax(dim=-1, keepdim=True)
    active = (amax > 0.0) & g_nz_exp

    s_ideal = (amax / (INT4_QMAX * g_exp)).clamp(max=E4M3_MAX)
    s_raw = _round_e4m3(s_ideal).float()
    s_e4m3 = s_raw.clamp_min(_TWO_POW_NEG9)
    s_eff = torch.where(active, s_e4m3 * g_exp, 1.0)
    q = torch.round((grp / s_eff).clamp(-INT4_QMAX, INT4_QMAX))
    dec_grp = torch.where(active, q * s_eff, 0.0)
    dec_f = dec_grp.view(r_cnt, n_cols, c_pad)[..., :c_dim]
    if vm is not None:
        dec_f = torch.where(vm, dec_f, xf)

    stats: dict[str, Any] | None = None
    if need_stats:
        n_act = int(active.sum().item())
        sub_c = int((active & (s_raw > 0.0) & (s_raw < _TWO_POW_NEG6)).sum().item())
        z_c = int((active & (s_raw == 0.0)).sum().item())
        stats = {
            "g_scale": g_scale_tile,
            "ue4m3_subnormal_frac": sub_c / max(n_act, 1) if n_act else 0.0,
            "ue4m3_zero_frac": z_c / max(n_act, 1) if n_act else 0.0,
        }
    return dec_f, stats


def quant_i4_1x16_ue4m3_2limb(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    return_stats: bool = False,
    return_limbs: bool = False,
) -> Any:
    """Byte-matched 144.03 B/pair ``16x16`` FP32 ``g`` + ``1x16 UE4M3`` + uniform ``INT4 [-7, 7]`` 2-limb."""
    if x.numel() == 0:
        z = torch.zeros_like(x)
        st = {
            "g_scale_hi": torch.empty((0, 0), device=x.device, dtype=torch.float32),
            "g_scale_lo": torch.empty((0, 0), device=x.device, dtype=torch.float32),
            "ue4m3_subnormal_frac": 0.0,
            "ue4m3_zero_frac": 0.0,
            "ue4m3_subnormal_frac_lo": 0.0,
            "ue4m3_zero_frac_lo": 0.0,
            "l2_residual_ratio": 0.0,
            "linf_g_ratio": 0.0,
        }
        if return_limbs:
            return (x.clone(), z, st) if return_stats else (x.clone(), z)
        return (x.clone(), st) if return_stats else x.clone()

    squeezed = x.ndim == 2
    x3 = x.unsqueeze(0) if squeezed else x
    v3 = valid.unsqueeze(0) if (squeezed and valid is not None) else valid
    xf = x3.float()
    vm = _normalize_spatial_valid(xf, v3)
    hi_f, st_hi = _quant_i4_1x16_ue4m3_1limb(xf, vm, need_stats=return_stats)
    rem_f = xf - hi_f
    lo_f, st_lo = _quant_i4_1x16_ue4m3_1limb(rem_f, vm, need_stats=return_stats)
    if vm is not None:
        lo_f = torch.where(vm, lo_f, 0.0)

    stats: dict[str, Any] | None = None
    if return_stats:
        assert st_hi is not None and st_lo is not None
        hi_v = hi_f[vm] if vm is not None else hi_f
        lo_v = lo_f[vm] if vm is not None else lo_f
        hi_norm = float(hi_v.square().sum().sqrt().item()) if hi_v.numel() else 0.0
        lo_norm = float(lo_v.square().sum().sqrt().item()) if lo_v.numel() else 0.0
        stats = {
            "g_scale_hi": st_hi["g_scale"],
            "g_scale_lo": st_lo["g_scale"],
            "ue4m3_subnormal_frac": st_hi["ue4m3_subnormal_frac"],
            "ue4m3_zero_frac": st_hi["ue4m3_zero_frac"],
            "ue4m3_subnormal_frac_lo": st_lo["ue4m3_subnormal_frac"],
            "ue4m3_zero_frac_lo": st_lo["ue4m3_zero_frac"],
            "l2_residual_ratio": lo_norm / max(hi_norm, 1e-12) if hi_norm > 0.0 else 0.0,
            "linf_g_ratio": _median_g_ratio(st_lo["g_scale"], st_hi["g_scale"]),
        }

    if squeezed:
        hi_f = hi_f.squeeze(0)
        lo_f = lo_f.squeeze(0)
    if return_limbs:
        hi_out, lo_out = hi_f.to(x.dtype), lo_f.to(x.dtype)
        return (hi_out, lo_out, stats) if return_stats else (hi_out, lo_out)
    out = (hi_f + lo_f).to(x.dtype)
    return (out, stats) if return_stats else out


def quantize_storage_arm_slice(
    z: torch.Tensor,
    arm_name: str,
    *,
    row_offset: int = 0,
    valid_mask: torch.Tensor | None = None,
    return_stats: bool = False,
    return_limbs: bool = False,
) -> Any:
    """Quantize a ``[R, N, C]`` pair slice under any Gate 73 storage arm name.

    ``de0_*`` and ``pos_ctrl_de0_nvfp4_4b0b`` preserve valid ``i == j`` diagonal entries verbatim
    and zero padded entries (``~valid_mask``). ``raw_*`` and ``ctrl_int4_i8lo_full`` quantize all
    valid entries including ``i == j`` and zero padded entries.
    """
    r_cnt, n_cols, _ = z.shape
    dev = z.device
    vm_2d = valid_mask.to(device=dev, dtype=torch.bool) if valid_mask is not None else None
    i_idx = torch.arange(row_offset, row_offset + r_cnt, device=dev)[:, None]
    j_idx = torch.arange(n_cols, device=dev)[None, :]
    is_diag0 = i_idx == j_idx

    base, is_de0 = _strip_storage_prefix(arm_name)
    if vm_2d is not None:
        q_valid = (vm_2d & (~is_diag0)) if is_de0 else vm_2d
    else:
        q_valid = (~is_diag0) if is_de0 else None

    if base == "ctrl_int4_i8lo_full":
        zf = z.float()
        if vm_2d is not None:
            zf = torch.where(vm_2d.unsqueeze(-1), zf, 0.0)
        hi_f = gate66.quant_int4_g(zf, group_size=32).float()
        lo_f = gate66.quant_int8_g32(zf - hi_f).float()
        if vm_2d is not None:
            hi_f = torch.where(vm_2d.unsqueeze(-1), hi_f, 0.0)
            lo_f = torch.where(vm_2d.unsqueeze(-1), lo_f, 0.0)
        st = None
        if return_stats:
            hi_v = hi_f[vm_2d] if vm_2d is not None else hi_f
            lo_v = lo_f[vm_2d] if vm_2d is not None else lo_f
            hi_n = float(hi_v.square().sum().sqrt().item()) if hi_v.numel() else 0.0
            lo_n = float(lo_v.square().sum().sqrt().item()) if lo_v.numel() else 0.0
            st = {
                "g_scale_hi": None,
                "g_scale_lo": None,
                "ue4m3_subnormal_frac": None,
                "ue4m3_zero_frac": None,
                "l2_residual_ratio": lo_n / max(hi_n, 1e-12) if hi_n > 0.0 else 0.0,
                "linf_g_ratio": None,
            }
        if return_limbs:
            return (hi_f.to(z.dtype), lo_f.to(z.dtype), st) if return_stats else (hi_f.to(z.dtype), lo_f.to(z.dtype))
        out = (hi_f + lo_f).to(z.dtype)
        return (out, st) if return_stats else out

    if base == "pos_ctrl_de0_nvfp4_4b0b":
        res = quant_nvfp4_t16(z, valid=q_valid, four_over_six=False, return_stats=return_stats)
        if return_stats:
            hi_t, st1 = res  # type: ignore[misc]
            st = {
                "g_scale_hi": st1["g_scale"],
                "g_scale_lo": None,
                "ue4m3_subnormal_frac": st1["ue4m3_subnormal_frac"],
                "ue4m3_zero_frac": st1["ue4m3_zero_frac"],
                "ue4m3_subnormal_frac_lo": 0.0,
                "ue4m3_zero_frac_lo": 0.0,
                "l2_residual_ratio": 0.0,
                "linf_g_ratio": 0.0,
            }
        else:
            hi_t = res  # type: ignore[assignment]
            st = None
        if vm_2d is not None:
            hi_t = torch.where(vm_2d.unsqueeze(-1), hi_t, torch.zeros_like(hi_t))
        if return_limbs:
            z0 = torch.zeros_like(hi_t)
            return (hi_t, z0, st) if return_stats else (hi_t, z0)
        return (hi_t, st) if return_stats else hi_t

    fn_map: dict[str, Callable[..., Any]] = {
        "nvfp4_t16": lambda t, v: quant_nvfp4_2limb_t16(
            t, valid=v, four_over_six=False, shared_scale=False, return_stats=return_stats, return_limbs=return_limbs
        ),
        "nvfp4_4over6_t16": lambda t, v: quant_nvfp4_2limb_t16(
            t, valid=v, four_over_six=True, shared_scale=False, return_stats=return_stats, return_limbs=return_limbs
        ),
        "nvfp4_shared_zenmargin_t16": lambda t, v: quant_nvfp4_2limb_t16(
            t, valid=v, four_over_six=False, shared_scale=True, return_stats=return_stats, return_limbs=return_limbs
        ),
        "nvfp4_c128": lambda t, v: quant_nvfp4_c128_2limb(
            t, valid=v, return_stats=return_stats, return_limbs=return_limbs
        ),
        "mxfp4": lambda t, v: quant_mxfp4_2limb(
            t, valid=v, return_stats=return_stats, return_limbs=return_limbs
        ),
        "i4_t16_c16": lambda t, v: quant_i4_t16_c16_2limb(
            t, valid=v, return_stats=return_stats, return_limbs=return_limbs
        ),
        "i4_t16_c1": lambda t, v: quant_i4_t16_c1_2limb(
            t, valid=v, return_stats=return_stats, return_limbs=return_limbs
        ),
        "i4_1x16_ue4m3": lambda t, v: quant_i4_1x16_ue4m3_2limb(
            t, valid=v, return_stats=return_stats, return_limbs=return_limbs
        ),
    }
    if base not in fn_map:
        raise ValueError(f"unsupported Gate 73 storage arm {arm_name!r}")

    out_raw = fn_map[base](z, q_valid)
    if vm_2d is None:
        return out_raw
    vm3 = vm_2d.unsqueeze(-1)
    if return_limbs and return_stats:
        hi_t, lo_t, st = out_raw
        return torch.where(vm3, hi_t, 0.0), torch.where(vm3, lo_t, 0.0), st
    if return_limbs:
        hi_t, lo_t = out_raw
        return torch.where(vm3, hi_t, 0.0), torch.where(vm3, lo_t, 0.0)
    if return_stats:
        tot_t, st = out_raw
        return torch.where(vm3, tot_t, 0.0), st
    return torch.where(vm3, out_raw, 0.0)


def quantize_storage_arm_inplace(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    arm_name: str,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    use_triton: bool = True,
) -> torch.Tensor:
    """In-place row-chunked pair quantization aligned to 16-row tile boundaries."""
    if arm_name == "ctrl_int4_i8lo_full":
        return gate70.quantize_sublayer_pair_inplace(act, pair_mask, fmt="int4_i8lo_full", chunk_rows=chunk_rows)

    n = int(act.shape[0])
    pm_bool = pair_mask > 0.5
    step = max(TILE_SPATIAL, (int(chunk_rows) // TILE_SPATIAL) * TILE_SPATIAL)

    # Fast fused Triton path for de0_nvfp4_t16 / de0_t16_nvfp4_4b4b on CUDA BF16 C=128.
    base, is_de0 = _strip_storage_prefix(arm_name)
    can_triton_t16 = (
        use_triton
        and is_de0
        and base == "nvfp4_t16"
        and act.is_cuda
        and act.is_contiguous()
        and act.dtype == torch.bfloat16
        and int(act.shape[-1]) == C_PAIR
        and gate72_pair._triton_available()
    )
    if can_triton_t16:
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            work = act[r0:r1].clone()
            work.masked_fill_(~pm_bool[r0:r1].unsqueeze(-1), 0.0)
            packed = gate72_pair.pack_de0_t16_nvfp4_4b4b_triton(work, r0=r0, c0=0)
            gate72_pair.unpack_de0_t16_nvfp4_4b4b_triton(packed, act[r0:r1], r0=r0, c0=0, include_lo=True)
            del work, packed
        return act

    for r0 in range(0, n, step):
        r1 = min(r0 + step, n)
        q_chunk = quantize_storage_arm_slice(
            act[r0:r1], arm_name, row_offset=r0, valid_mask=pm_bool[r0:r1]
        ).to(act.dtype)
        act[r0:r1].copy_(q_chunk)
        del q_chunk
    return act


def _quant_nvfp4_t16_with_g(
    xf: torch.Tensor,
    vm_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync 16x16-tile NVFP4 helper returning ``(dec_off_f32, g_scale_tile [n_tr, n_tc])``."""
    r_cnt, n_cols, c_dim = xf.shape
    m3 = vm_2d.unsqueeze(-1)
    clean = torch.where(m3, xf, 0.0)
    pad_ch = (-c_dim) % 16
    clean_p = F.pad(clean, (0, pad_ch)) if pad_ch else clean
    c_pad = clean_p.shape[-1]
    k_g = c_pad // 16

    amax_tile, amax_tile_exp, _, _ = _tile16_amax(clean_p)
    g_scale_tile = (amax_tile / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)
    g_exp = (amax_tile_exp / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30).unsqueeze(-1).unsqueeze(-1)
    g_nz_exp = (amax_tile_exp > 0.0).unsqueeze(-1).unsqueeze(-1)

    grp = clean_p.view(r_cnt, n_cols, k_g, 16)
    amax = grp.abs().amax(dim=-1, keepdim=True)
    active = (amax > 0.0) & g_nz_exp
    s_ideal = (amax / (E2M1_MAX * g_exp)).clamp(max=E4M3_MAX)
    s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(_TWO_POW_NEG9)
    s_eff = torch.where(active, s_e4m3 * g_exp, 1.0)
    dec_grp = torch.where(active, gate71._round_e2m1_torch(grp / s_eff) * s_eff, 0.0)
    dec_off = dec_grp.view(r_cnt, n_cols, c_pad)[..., :c_dim]
    dec_off = torch.where(m3, dec_off, 0.0)
    return dec_off, torch.where(amax_tile > 0.0, g_scale_tile, 0.0)


@torch.no_grad()
def compute_pair_residual_oracle_stats(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict[str, float]:
    """Compute Stage-1 ``de0_t16_nvfp4_4b4b`` residual-energy stats on valid off-diagonal ``act``.

    Zero per-chunk CPU-GPU syncs; returns ``rho_l2_z = ||Z_lo||_F / ||Z_hi||_F``,
    ``rho_linf_z_med = median(g_lo / g_hi)``, and ``rho_linf_z_max = max(g_lo / g_hi)``.
    """
    n = int(act.shape[0])
    dev = act.device
    pm_bool = pair_mask > 0.5
    step = max(TILE_SPATIAL, (int(chunk_rows) // TILE_SPATIAL) * TILE_SPATIAL)

    hi_sq = torch.zeros((), device=dev, dtype=torch.float64)
    lo_sq = torch.zeros((), device=dev, dtype=torch.float64)
    g_hi_parts: list[torch.Tensor] = []
    g_lo_parts: list[torch.Tensor] = []

    for r0 in range(0, n, step):
        r1 = min(r0 + step, n)
        i_idx = torch.arange(r0, r1, device=dev)[:, None]
        j_idx = torch.arange(n, device=dev)[None, :]
        off_v = pm_bool[r0:r1] & (i_idx != j_idx)
        xf = act[r0:r1].float()
        hi_off, g_hi = _quant_nvfp4_t16_with_g(xf, off_v)
        rem_off = torch.where(off_v.unsqueeze(-1), xf - hi_off, 0.0)
        lo_off, g_lo = _quant_nvfp4_t16_with_g(rem_off, off_v)
        hi_sq.add_(hi_off.square().sum(dtype=torch.float64))
        lo_sq.add_(lo_off.square().sum(dtype=torch.float64))
        g_hi_parts.append(g_hi.reshape(-1))
        g_lo_parts.append(g_lo.reshape(-1))
        del xf, hi_off, rem_off, lo_off

    hi_n = math.sqrt(max(float(hi_sq.item()), 0.0))
    lo_n = math.sqrt(max(float(lo_sq.item()), 0.0))
    rho_l2 = lo_n / max(hi_n, 1e-12) if hi_n > 0.0 else 0.0
    if g_hi_parts:
        all_g_hi = torch.cat(g_hi_parts)
        all_g_lo = torch.cat(g_lo_parts)
        nz = all_g_hi > 1e-20
        if bool(nz.any().item()):
            ratios = (all_g_lo[nz] / all_g_hi[nz]).float()
            rho_linf_med = float(torch.median(ratios).item())
            rho_linf_max = float(ratios.max().item())
        else:
            rho_linf_med = 0.0
            rho_linf_max = 0.0
    else:
        rho_linf_med = 0.0
        rho_linf_max = 0.0
    return {
        "rho_l2_z": round(rho_l2, 6),
        "rho_linf_z_med": round(rho_linf_med, 6),
        "rho_linf_z_max": round(rho_linf_max, 6),
    }


def _pearson_r(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    if af.numel() < 2:
        return 1.0
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = float(am.norm().item() * bm.norm().item())
    if denom <= 1e-12:
        return 1.0 if float((af - bf).abs().max().item()) <= 1e-6 else 0.0
    return round(float((am * bm).sum().item() / denom), 6)


def _rank_average(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def _spearman_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = torch.tensor(_rank_average(xs), dtype=torch.float64)
    ry = torch.tensor(_rank_average(ys), dtype=torch.float64)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(dx.norm().item() * dy.norm().item())
    if denom <= 1e-12:
        return 0.0
    return round(float((dx * dy).sum().item() / denom), 6)


def _select_probe_targets(cases_filter: Sequence[str], models: Sequence[str]) -> list[tuple[str, str]]:
    """Select canonical ``(case, model)`` pairs for P1/P2 (exact 3 targets on default ``2k_30gd,4k_10fd``)."""
    out: list[tuple[str, str]] = []
    c_set = set(cases_filter)
    m_set = set(models)
    for cname, mname in CANONICAL_PROBE_TARGETS:
        if cname in c_set and mname in m_set:
            out.append((cname, mname))
    # Also admit any extra non-canonical cases explicitly requested (or explicit single-target 4k boltz2).
    for cname in cases_filter:
        for mname in models:
            pair = (cname, mname)
            if pair in out:
                continue
            if pair == ("4k_10fd", "boltz2") and not (len(cases_filter) == 1 and len(models) == 1):
                continue
            out.append(pair)
    return out


# ------------------------------------------------------------------ 2. Probe P1: Double-Jeopardy & Storage Coupling


def _compute_pair_anatomy(z_valid: torch.Tensor) -> dict[str, float]:
    """Compute raw vs DE(w=0) kurtosis and diagonal spike ratios on full valid pair grid."""
    n_v = int(z_valid.shape[0])
    step = max(1, n_v // 256)
    idx = torch.arange(0, n_v, step, device=z_valid.device)
    grid = z_valid[idx][:, idx].float()
    diff = (idx[:, None] - idx[None, :]).abs()

    d0 = torch.diagonal(z_valid, offset=0, dim1=0, dim2=1).t().float()  # [N_v, C]
    off = grid[diff > 0]
    diag_rms = float(d0.square().mean().clamp_min(1e-12).sqrt().item()) if d0.numel() else 0.0
    off_rms = float(off.square().mean().clamp_min(1e-12).sqrt().item()) if off.numel() else 0.0
    diag_amax = float(d0.abs().max().item()) if d0.numel() else 0.0
    off_med = float(torch.median(off.abs()).item()) if off.numel() else 0.0
    return {
        "kurt_raw": _kurtosis(grid),
        "kurt_de0": _kurtosis(off) if off.numel() else 0.0,
        "diag_rms": round(diag_rms, 5),
        "off_rms": round(off_rms, 5),
        "diag_rms_over_off_rms": round(diag_rms / max(off_rms, 1e-12), 4),
        "diag_amax": round(diag_amax, 5),
        "off_median": round(off_med, 6),
        "diag_amax_over_off_median": round(diag_amax / max(off_med, 1e-12), 4),
    }


@torch.no_grad()
def evaluate_p1a_snapshot(
    z_valid: torch.Tensor,
    *,
    ta_w: TriangleAttentionWeights | None = None,
    tr_w: Any = None,
    ta_fast_variance: bool = False,
    tr_fast_variance: bool = False,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    band_rows: int = 128,
    seed: int = 1,
    arms: Sequence[str] = P1A_ARMS,
) -> dict[str, Any]:
    """Evaluate P1-A snapshot anatomy across all 18 storage arms on one Pairformer block."""
    n_v = int(z_valid.shape[0])
    anatomy = _compute_pair_anatomy(z_valid)

    # Use a 128-row band aligned to 16x16 tiles (so nvfp4_c128 sees true 128-row g and 8 diag tiles).
    r_band = min(max(TILE_SPATIAL, int(band_rows)), n_v)
    if r_band >= TILE_SPATIAL:
        r_band = (r_band // TILE_SPATIAL) * TILE_SPATIAL
    r_proj = min(int(sample_rows), r_band)
    z_band = z_valid[:r_band].float()
    z_proj_ref = z_band[:r_proj]

    dev = z_band.device
    i_idx = torch.arange(r_band, device=dev)[:, None]
    j_idx = torch.arange(n_v, device=dev)[None, :]
    diff = (i_idx - j_idx).abs()
    is_diag0 = diff == 0
    cov_mask = (diff >= 1) & (diff <= 15)
    nz_cov = cov_mask.unsqueeze(-1) & (z_band != 0.0)
    nz_cov_cnt = max(int(nz_cov.sum().item()), 1)

    valid_proj = torch.ones((r_proj, n_v), device=dev, dtype=torch.bool)
    proj_fns: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
    refs: dict[str, torch.Tensor] = {}

    if ta_w is not None:
        ns_ta = ta_w.norm_scale.float()
        no_ta = ta_w.norm_offset.float()
        pb_ta = ta_w.pair_bias.float()

        def _proj_ta(zt: torch.Tensor) -> torch.Tensor:
            return layer_norm_linear(
                zt, ns_ta, no_ta, pb_ta, fast_variance=ta_fast_variance, backend="torch"
            ).float()

        proj_fns["triattn_bias"] = _proj_ta
        refs["triattn_bias"] = _proj_ta(z_proj_ref)

    if tr_w is not None:
        ns_tr = tr_w.norm_scale.float() if tr_w.norm_scale is not None else None
        no_tr = tr_w.norm_offset.float() if tr_w.norm_offset is not None else None
        glu_tr = tr_w.glu.float()
        out_tr = tr_w.output.float()

        def _proj_tr(zt: torch.Tensor) -> torch.Tensor:
            return fused_transition(
                zt, ns_tr, no_tr, glu_tr, out_tr,
                activation="swish", fast_variance=tr_fast_variance, backend="torch", residual=False,
            ).float()

        proj_fns["pair_transition"] = _proj_tr
        refs["pair_transition"] = _proj_tr(z_proj_ref)

    null_means: dict[str, dict[str, float]] = {}
    if proj_fns:
        null_lists: dict[str, list[dict[str, float]]] = {k: [] for k in proj_fns}
        for s_idx in range(3):
            g = torch.Generator(device=dev).manual_seed(seed * 197 + s_idx)
            zn = _bf16_ulp_noise(z_proj_ref, g)
            for p_name, p_fn in proj_fns.items():
                null_lists[p_name].append(error_summary(per_vector_errors(p_fn(zn), refs[p_name], valid_proj)))
        null_means = {k: _null_mean(v) for k, v in null_lists.items()}

    n_diag_tiles = min(r_band // TILE_SPATIAL, n_v // TILE_SPATIAL)
    diag_tile_idx = torch.arange(n_diag_tiles, device=dev) if n_diag_tiles > 0 else None

    raw_g_diag_by_base: dict[str, float] = {}
    arms_out: dict[str, Any] = {}
    for arm_name in arms:
        z_hi, z_lo, st = quantize_storage_arm_slice(
            z_band, arm_name, row_offset=0, valid_mask=None, return_stats=True, return_limbs=True
        )
        z_hat = z_hi + z_lo
        z_hi_f = z_hi.float()
        z_hat_f = z_hat.float()

        g_hi_t = st.get("g_scale_hi") if st is not None else None
        g_diag_med: float | None = None
        if isinstance(g_hi_t, torch.Tensor) and g_hi_t.ndim == 2 and diag_tile_idx is not None:
            dt_vals = g_hi_t[diag_tile_idx, diag_tile_idx]
            g_diag_med = float(torch.median(dt_vals).item())
        elif isinstance(g_hi_t, torch.Tensor) and g_hi_t.ndim == 1 and g_hi_t.numel() > 0:
            g_diag_med = float(torch.median(g_hi_t).item())

        base_fmt, is_de0 = _strip_storage_prefix(arm_name)
        if not is_de0 and g_diag_med is not None:
            raw_g_diag_by_base[base_fmt] = g_diag_med

        cov_zero_hi = float((nz_cov & (z_hi_f == 0.0)).sum().item()) / float(nz_cov_cnt)
        cov_zero_2l = float((nz_cov & (z_hat_f == 0.0)).sum().item()) / float(nz_cov_cnt)

        rec: dict[str, Any] = {
            "bytes": compute_gate73_bytes_per_pair(arm_name, n_v),
            "z_rel_rmse_full": _rel_rmse(z_hat_f, z_band),
            "z_rel_rmse_offdiag": _rel_rmse(z_hat_f[~is_diag0], z_band[~is_diag0]),
            "z_covalent_nbr_rel_rmse": _rel_rmse(z_hat_f[cov_mask], z_band[cov_mask]) if bool(cov_mask.any()) else 0.0,
            "z_covalent_nbr_zero_frac_hi": round(cov_zero_hi, 6),
            "z_covalent_nbr_zero_frac_2limb": round(cov_zero_2l, 6),
            "max_abs_err": round(float((z_hat_f - z_band).abs().max().item()), 6),
            "g_hi_diag_tile_med": round(g_diag_med, 8) if g_diag_med is not None else None,
            "g_hi_contraction_ratio": None,
            "ue4m3_subnormal_frac": (
                round(float(st["ue4m3_subnormal_frac"]), 6)
                if (st is not None and st.get("ue4m3_subnormal_frac") is not None)
                else None
            ),
            "ue4m3_zero_frac": (
                round(float(st["ue4m3_zero_frac"]), 6)
                if (st is not None and st.get("ue4m3_zero_frac") is not None)
                else None
            ),
            "ue4m3_subnormal_frac_lo": (
                round(float(st["ue4m3_subnormal_frac_lo"]), 6)
                if (st is not None and st.get("ue4m3_subnormal_frac_lo") is not None)
                else None
            ),
            "ue4m3_zero_frac_lo": (
                round(float(st["ue4m3_zero_frac_lo"]), 6)
                if (st is not None and st.get("ue4m3_zero_frac_lo") is not None)
                else None
            ),
            "l2_residual_ratio": (
                round(float(st["l2_residual_ratio"]), 6)
                if (st is not None and st.get("l2_residual_ratio") is not None)
                else None
            ),
            "linf_g_ratio": (
                round(float(st["linf_g_ratio"]), 6)
                if (st is not None and st.get("linf_g_ratio") is not None)
                else None
            ),
            "triattn_bias_worst_ratio": None,
            "pair_transition_worst_ratio": None,
        }
        z_hat_proj = z_hat_f[:r_proj]
        for p_name, p_fn in proj_fns.items():
            rr = _ratio_record(per_vector_errors(p_fn(z_hat_proj), refs[p_name], valid_proj), null_means[p_name])
            rec[p_name] = rr
            rec[f"{p_name}_worst_ratio"] = rr["worst_ratio"]
        arms_out[arm_name] = rec
        del z_hi, z_lo, z_hat, z_hi_f, z_hat_f, z_hat_proj

    # Fill g_hi_contraction_ratio (raw / de0 on diagonal tiles) for paired formats.
    for arm_name, rec in arms_out.items():
        base_fmt, is_de0 = _strip_storage_prefix(arm_name)
        g_cur = rec["g_hi_diag_tile_med"]
        if g_cur is None:
            continue
        if not is_de0:
            rec["g_hi_contraction_ratio"] = 1.0
        elif base_fmt in raw_g_diag_by_base and g_cur > 0.0:
            rec["g_hi_contraction_ratio"] = round(raw_g_diag_by_base[base_fmt] / max(g_cur, 1e-30), 4)
        elif base_fmt == "pos_ctrl_de0_nvfp4_4b0b" and "nvfp4_t16" in raw_g_diag_by_base and g_cur > 0.0:
            rec["g_hi_contraction_ratio"] = round(raw_g_diag_by_base["nvfp4_t16"] / max(g_cur, 1e-30), 4)

    return {
        "n_valid": n_v,
        "band_rows": r_band,
        "sample_rows": r_proj,
        "anatomy": anatomy,
        "arms": arms_out,
    }


def _pair_rel_rmse_chunked(
    p_cur: torch.Tensor,
    ref_pair_cpu: torch.Tensor,
    valid_idx: torch.Tensor,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> float:
    dev = p_cur.device
    v_cpu = valid_idx.cpu()
    nv = int(valid_idx.numel())
    num2 = 0.0
    den2 = 0.0
    for i0 in range(0, nv, chunk_rows):
        i1 = min(i0 + chunk_rows, nv)
        ig = valid_idx[i0:i1]
        ic = v_cpu[i0:i1]
        c_blk = p_cur[ig][:, valid_idx].float()
        r_blk = ref_pair_cpu[ic][:, v_cpu].to(dev, dtype=torch.float32)
        num2 += float((c_blk - r_blk).square().sum().item())
        den2 += float(r_blk.square().sum().item())
    return round(math.sqrt(num2) / max(math.sqrt(den2), 1e-12), 6)


@torch.no_grad()
def replay_p1b_single_pass(
    blocks: Sequence[Any],
    pair_in_cpu: torch.Tensor,
    single_in_cpu: torch.Tensor | None,
    pair_mask: torch.Tensor,
    seq_mask: torch.Tensor | None,
    *,
    policy: FastPolicy,
    conventions: Any,
    arms: Sequence[str],
    contact_fn: Callable[[torch.Tensor, torch.Tensor | None, torch.Tensor], torch.Tensor],
    tok_cat: torch.Tensor,
    valid_idx: torch.Tensor,
    ref_pair_cpu: torch.Tensor,
    ref_single_cpu: torch.Tensor | None,
    ref_contact_cpu: torch.Tensor,
    extra_logit_bias: torch.Tensor | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    use_triton: bool = True,
) -> dict[str, Any]:
    """Replay 1 full 48/64-block Pairformer pass (5 sublayer quantizations/block) per storage arm."""
    dev = pair_mask.device
    n_v = int(valid_idx.numel())
    ref_s_v = ref_single_cpu.to(dev)[valid_idx].float() if ref_single_cpu is not None else None
    results: dict[str, Any] = {}

    for arm_name in arms:
        t0 = time.perf_counter()
        p_cur = trunk_gpu.working_copy(pair_in_cpu.to(dev), policy.dtype, inplace=False)
        s_cur = (
            trunk_gpu.working_copy(single_in_cpu.to(dev), policy.single_track_dtype, inplace=False)
            if single_in_cpu is not None
            else None
        )
        quantize_storage_arm_inplace(p_cur, pair_mask, arm_name=arm_name, chunk_rows=chunk_rows, use_triton=use_triton)

        orig_pu = trunk_gpu.pair_updates

        def _quant_pair_updates(w, act, pm, pol, conv, _arm=arm_name):
            trunk_gpu.triangle_multiplication(
                w.triangle_multiplication_outgoing, act, pm, outgoing=True, policy=pol, conventions=conv
            )
            quantize_storage_arm_inplace(act, pm, arm_name=_arm, chunk_rows=chunk_rows, use_triton=use_triton)
            trunk_gpu.triangle_multiplication(
                w.triangle_multiplication_incoming, act, pm, outgoing=False, policy=pol, conventions=conv
            )
            quantize_storage_arm_inplace(act, pm, arm_name=_arm, chunk_rows=chunk_rows, use_triton=use_triton)
            trunk_gpu.triangle_attention(
                w.triangle_attention_starting, act, pm, transpose=False, policy=pol, conventions=conv
            )
            quantize_storage_arm_inplace(act, pm, arm_name=_arm, chunk_rows=chunk_rows, use_triton=use_triton)
            trunk_gpu.triangle_attention(
                w.triangle_attention_ending, act, pm, transpose=True, policy=pol, conventions=conv
            )
            quantize_storage_arm_inplace(act, pm, arm_name=_arm, chunk_rows=chunk_rows, use_triton=use_triton)
            trunk_gpu.transition(w.pair_transition, act, pol, conv)
            quantize_storage_arm_inplace(act, pm, arm_name=_arm, chunk_rows=chunk_rows, use_triton=use_triton)

        with _patched_attrs([(trunk_gpu, "pair_updates", _quant_pair_updates)]):
            for blk in blocks:
                p_cur, s_cur = trunk_gpu._pairformer_iteration(
                    blk, p_cur, pair_mask, s_cur, seq_mask, policy, conventions, extra_logit_bias
                )
        assert trunk_gpu.pair_updates is orig_pu
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        pair_rmse = _pair_rel_rmse_chunked(p_cur, ref_pair_cpu, valid_idx, chunk_rows=chunk_rows)
        single_rmse = (
            _rel_rmse(s_cur[valid_idx].float(), ref_s_v)
            if (s_cur is not None and ref_s_v is not None)
            else None
        )
        c_arm = contact_fn(p_cur, seq_mask, valid_idx)
        c_jac = _score_contact_jaccard(c_arm, ref_contact_cpu, tok_cat)
        c_r = _pearson_r(c_arm, ref_contact_cpu)

        results[arm_name] = {
            "bytes": compute_gate73_bytes_per_pair(arm_name, n_v),
            "pair_rel_rmse": pair_rmse,
            "single_rel_rmse": single_rmse,
            "dgram_contact_r": c_r,
            "j50_all": c_jac["j50_all"],
            "j50_inter": c_jac["j50_inter"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        del p_cur, s_cur, c_arm
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return results


def _aggregate_p1a_blocks(blocks_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not blocks_list:
        return {}
    out: dict[str, Any] = {}
    arm_names = list(blocks_list[0]["arms"].keys())
    scalar_keys = (
        "z_rel_rmse_full",
        "z_rel_rmse_offdiag",
        "z_covalent_nbr_rel_rmse",
        "z_covalent_nbr_zero_frac_hi",
        "z_covalent_nbr_zero_frac_2limb",
        "max_abs_err",
        "g_hi_diag_tile_med",
        "g_hi_contraction_ratio",
        "ue4m3_subnormal_frac",
        "ue4m3_zero_frac",
        "l2_residual_ratio",
        "linf_g_ratio",
        "triattn_bias_worst_ratio",
        "pair_transition_worst_ratio",
    )
    for arm_name in arm_names:
        rec: dict[str, Any] = {"bytes": blocks_list[0]["arms"][arm_name]["bytes"]}
        for k in scalar_keys:
            vals = [b["arms"][arm_name][k] for b in blocks_list if b["arms"][arm_name].get(k) is not None]
            rec[f"{k}_med"] = round(float(statistics.median(vals)), 6) if vals else None
            if k in ("z_rel_rmse_offdiag", "z_covalent_nbr_zero_frac_hi", "triattn_bias_worst_ratio", "pair_transition_worst_ratio"):
                rec[f"{k}_max"] = round(float(max(vals)), 6) if vals else None
        out[arm_name] = rec
    return out


def evaluate_p1_verdict(p1_targets: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compute explicit P1 verdict: ``pass_p1_inversion``, ``p1_storage_outcome`` (A vs B), ``stop_p1_pos_ctrl_ok``."""
    if not p1_targets:
        return {
            "pass_p1_inversion": False,
            "p1_storage_outcome": "INCOMPLETE",
            "stop_p1_pos_ctrl_ok": False,
            "per_target": {},
        }

    de0_beats_raw_all = True
    de0_nvfp4_beats_mxfp4_all = True
    raw_mxfp4_beats_raw_nvfp4_any = False
    nvfp4_beats_int4_all = True
    nvfp4_beats_i4_ue4m3_all = True
    pos_ctrl_ok_all = True
    per_target: dict[str, Any] = {}

    for tkey, tdoc in sorted(p1_targets.items()):
        p1b = tdoc.get("p1b_q3", {})
        if not p1b:
            de0_beats_raw_all = False
            de0_nvfp4_beats_mxfp4_all = False
            nvfp4_beats_int4_all = False
            pos_ctrl_ok_all = False
            continue
        r_raw_nv = p1b.get("raw_nvfp4_t16", {}).get("pair_rel_rmse")
        r_de0_nv = p1b.get("de0_nvfp4_t16", {}).get("pair_rel_rmse")
        r_de0_46 = p1b.get("de0_nvfp4_4over6_t16", {}).get("pair_rel_rmse")
        r_raw_mx = p1b.get("raw_mxfp4", {}).get("pair_rel_rmse")
        r_de0_mx = p1b.get("de0_mxfp4", {}).get("pair_rel_rmse")
        r_de0_c16 = p1b.get("de0_i4_t16_c16", {}).get("pair_rel_rmse")
        r_de0_c1 = p1b.get("de0_i4_t16_c1", {}).get("pair_rel_rmse")
        r_de0_i4u = p1b.get("de0_i4_1x16_ue4m3", {}).get("pair_rel_rmse")
        r_pos = p1b.get("pos_ctrl_de0_nvfp4_4b0b", {}).get("pair_rel_rmse")

        best_nv = min(v for v in (r_de0_nv, r_de0_46) if v is not None) if (r_de0_nv is not None or r_de0_46 is not None) else None
        best_i4 = min(v for v in (r_de0_c16, r_de0_c1) if v is not None) if (r_de0_c16 is not None or r_de0_c1 is not None) else None

        de0_beats_raw = bool(r_de0_nv is not None and r_raw_nv is not None and r_de0_nv < r_raw_nv)
        de0_nv_beats_mx = bool(best_nv is not None and r_de0_mx is not None and best_nv < r_de0_mx)
        raw_mx_beats_nv = bool(r_raw_mx is not None and r_raw_nv is not None and r_raw_mx < r_raw_nv)
        nv_beats_i4 = bool(best_nv is not None and best_i4 is not None and best_nv < best_i4)
        nv_beats_i4u = (
            bool(best_nv is not None and best_nv < r_de0_i4u)
            if r_de0_i4u is not None
            else None
        )
        pos_ok = bool(r_pos is not None and r_de0_nv is not None and r_pos >= 2.0 * r_de0_nv)

        de0_beats_raw_all &= de0_beats_raw
        de0_nvfp4_beats_mxfp4_all &= de0_nv_beats_mx
        raw_mxfp4_beats_raw_nvfp4_any |= raw_mx_beats_nv
        nvfp4_beats_int4_all &= nv_beats_i4
        if nv_beats_i4u is False:
            nvfp4_beats_i4_ue4m3_all = False
        pos_ctrl_ok_all &= pos_ok

        per_target[tkey] = {
            "raw_nvfp4_t16_rmse": r_raw_nv,
            "de0_nvfp4_t16_rmse": r_de0_nv,
            "de0_nvfp4_4over6_t16_rmse": r_de0_46,
            "raw_mxfp4_rmse": r_raw_mx,
            "de0_mxfp4_rmse": r_de0_mx,
            "de0_i4_t16_c16_rmse": r_de0_c16,
            "de0_i4_t16_c1_rmse": r_de0_c1,
            "de0_i4_1x16_ue4m3_rmse": r_de0_i4u,
            "pos_ctrl_4b0b_rmse": r_pos,
            "de0_beats_raw_nvfp4": de0_beats_raw,
            "raw_mxfp4_beats_raw_nvfp4": raw_mx_beats_nv,
            "de0_nvfp4_beats_de0_mxfp4": de0_nv_beats_mx,
            "de0_nvfp4_beats_de0_int4": nv_beats_i4,
            "de0_nvfp4_beats_byte_matched_i4_ue4m3": nv_beats_i4u,
            "pos_ctrl_ok": pos_ok,
        }

    p1_storage_outcome = (
        "A_nvfp4_storage_beats_int4" if nvfp4_beats_int4_all else "B_int4_storage_decoupled"
    )
    return {
        "pass_p1_inversion": bool(de0_beats_raw_all and de0_nvfp4_beats_mxfp4_all),
        "de0_beats_raw_nvfp4_all": de0_beats_raw_all,
        "de0_nvfp4_beats_de0_mxfp4_all": de0_nvfp4_beats_mxfp4_all,
        "raw_mxfp4_beats_raw_nvfp4_any": raw_mxfp4_beats_raw_nvfp4_any,
        "p1_storage_outcome": p1_storage_outcome,
        "nvfp4_beats_int4_all": nvfp4_beats_int4_all,
        "nvfp4_beats_byte_matched_i4_ue4m3_all": nvfp4_beats_i4_ue4m3_all,
        "stop_p1_pos_ctrl_ok": pos_ctrl_ok_all,
        "per_target": per_target,
    }


def _load_target_model_and_batch(
    model_name: str,
    case_spec: Any,
    *,
    device: torch.device,
    backend: str,
    weights_path: Path | None,
    seed: int,
    band_rows: int = 64,
    trimul_band: int = 256,
) -> tuple[Any, Any, dict[str, torch.Tensor], int, AF3Model | None, Any, Any]:
    args_ns = argparse.Namespace(
        model=model_name,
        release="preview2",
        seed=seed,
        weights=weights_path,
        band_rows=band_rows,
        trimul_band=trimul_band,
        backend=backend,
    )
    wpath = weights_path if weights_path is not None else e2e_driver._resolve_weights_path(model_name, None)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    params, config = e2e_driver._load_model_params(args_ns, device, wpath)
    bpath = case_spec.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch for {case_spec.name}: {bpath}")
    batch, n_tokens, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
    policy = FastPolicy(backend=backend, band_rows=band_rows, trimul_band_rows=trimul_band)
    af3_model = (
        AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
        if model_name == "af3"
        else None
    )
    af3_gathers = af3_model.atom_gathers(batch) if af3_model is not None else None
    b2_prec = (
        boltz2_model.Boltz2Precision("native", backend=backend, band_rows=band_rows, trimul_band_rows=trimul_band)
        if model_name == "boltz2"
        else None
    )
    return params, config, batch, int(n_tokens), af3_model, af3_gathers, b2_prec


@torch.no_grad()
def run_p1_target(
    model_name: str,
    case_spec: Any,
    *,
    device: torch.device,
    backend: str,
    weights_path: Path | None,
    seed: int = 1,
    probe_recycle: int = 1,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict[str, Any]:
    """Run P1-A (5 sampled blocks x 18 arms) + P1-B (1 full pass chained Q3) on one ``(case, model)``."""
    t0 = time.perf_counter()
    params, config, batch, n_tokens, af3_model, af3_gathers, b2_prec = _load_target_model_and_batch(
        model_name, case_spec, device=device, backend=backend, weights_path=weights_path, seed=seed
    )
    recycles = DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES
    target_pass = min(max(0, int(probe_recycle)), recycles)
    asym_full = batch["asym_id"].reshape(-1).detach().cpu() if "asym_id" in batch else None
    b2_msa_idx = (
        boltz2_model.msa_indices_for_passes(batch, recycles + 1, generator=torch.Generator("cpu").manual_seed(seed))
        if model_name == "boltz2"
        else None
    )

    params_ref = [params]
    af3_ref = [af3_model]

    def _contact_fn(pair_t: torch.Tensor, seq_mask_t: torch.Tensor | None, v_idx: torch.Tensor) -> torch.Tensor:
        if model_name == "af3":
            af3_m = af3_ref[0]
            assert af3_m is not None
            sm = seq_mask_t if seq_mask_t is not None else pair_t.new_ones(pair_t.shape[0])
            dg = af3_heads.distogram_head(af3_m.distogram_scope, pair_t, sm, band_rows=64)
            return dg["contact_probs"][v_idx][:, v_idx].detach().cpu().float()
        cm = _boltz2_contact_mass(params_ref[0], pair_t, band_rows=64)
        return cm[v_idx][:, v_idx].detach().cpu().float()

    orig_pf = trunk_gpu.pairformer_stack
    p1a_blocks: list[dict[str, Any]] = []
    captured: dict[str, Any] = {"pass_idx": -1}

    @torch.no_grad()
    def _p1_pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        captured["pass_idx"] += 1
        p_idx = int(captured["pass_idx"])
        if p_idx != target_pass:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        n = int(pair.shape[0])
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        v_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)
        n_v = int(v_idx.numel())
        asym_v = asym_full[v_idx.cpu()] if (asym_full is not None and int(asym_full.numel()) >= n) else torch.zeros(n_v, dtype=torch.long)
        c_idx, _ = build_chain_info(asym_v)

        captured["pair_in_cpu"] = pair.detach().cpu().clone()
        captured["single_in_cpu"] = single.detach().cpu().clone() if single is not None else None
        captured["blocks"] = blocks
        captured["pair_mask"] = pair_mask
        captured["seq_mask"] = seq_mask
        captured["policy"] = policy
        captured["conventions"] = conventions
        captured["extra_logit_bias"] = extra_logit_bias
        captured["v_idx"] = v_idx
        captured["c_idx"] = c_idx

        sampled = _sampled_blocks(len(blocks))
        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        for b_idx, blk in enumerate(blocks):
            if b_idx in sampled:
                z_v = act[v_idx][:, v_idx].contiguous()
                snap = evaluate_p1a_snapshot(
                    z_v,
                    ta_w=blk.pair.triangle_attention_starting,
                    tr_w=blk.pair.pair_transition,
                    ta_fast_variance=conventions.triangle_attention_fast_variance,
                    tr_fast_variance=conventions.transition_fast_variance,
                    sample_rows=sample_rows,
                    seed=seed + b_idx * 29,
                )
                snap["block"] = int(b_idx)
                p1a_blocks.append(snap)
                del z_v
            act, s_act = trunk_gpu._pairformer_iteration(
                blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
            )

        captured["ref_pair_cpu"] = act.detach().cpu().clone()
        captured["ref_single_cpu"] = s_act.detach().cpu().clone() if s_act is not None else None
        captured["ref_contact_cpu"] = _contact_fn(act, seq_mask, v_idx)
        c_max = chain_contact_matrix(captured["ref_contact_cpu"], c_idx)
        _, tok_cat = classify_chain_blocks(c_max, c_idx, n_v, p_thr=0.10)
        captured["tok_cat"] = tok_cat
        raise _StopAfterTrunkRecycles()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", _p1_pf_wrapper)]), contextlib.suppress(_StopAfterTrunkRecycles):
        if model_name == "af3":
            assert af3_model is not None
            af3_model.run_trunk(
                batch, num_recycles=recycles, generator=torch.Generator("cpu").manual_seed(seed), gathers=af3_gathers
            )
        else:
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=recycles, sampling_steps=2, samples=1,
                msa_indices=b2_msa_idx, draws=draws, mode="recompute", precision=b2_prec,
                config=config, offload=_boltz2_probe_offload(),
            )

    p1b_arms = P1B_ARMS_4K if case_spec.name.startswith("4k") else P1B_ARMS_2K
    p1b_res = replay_p1b_single_pass(
        captured["blocks"],
        captured["pair_in_cpu"],
        captured["single_in_cpu"],
        captured["pair_mask"],
        captured["seq_mask"],
        policy=captured["policy"],
        conventions=captured["conventions"],
        arms=p1b_arms,
        contact_fn=_contact_fn,
        tok_cat=captured["tok_cat"],
        valid_idx=captured["v_idx"],
        ref_pair_cpu=captured["ref_pair_cpu"],
        ref_single_cpu=captured["ref_single_cpu"],
        ref_contact_cpu=captured["ref_contact_cpu"],
        extra_logit_bias=captured["extra_logit_bias"],
        chunk_rows=chunk_rows,
        use_triton=(backend == "triton"),
    )

    n_valid = int(captured["v_idx"].numel())
    captured.clear()
    params_ref.clear()
    af3_ref.clear()
    del params, config, batch, af3_model, af3_gathers, b2_prec
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "case": case_spec.name,
        "model": model_name,
        "tokens": n_tokens,
        "n_valid": n_valid,
        "probe_recycle": target_pass,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "p1a_summary": _aggregate_p1a_blocks(p1a_blocks),
        "p1a_blocks": p1a_blocks,
        "p1b_q3": p1b_res,
    }


def run_stage_p1(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage P1 across selected targets with per-target resumability and atomic JSON output."""
    out_path = args.out / "gate73_p1.json"
    if args.resume and out_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if cached.get("stage") == "p1" and cached.get("completed") is True:
            print(f"[gate73-p1] resumed completed {out_path}", flush=True)
            return cached

    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    targets = _select_probe_targets(cases_filter, models)
    discovered = {
        c.name: c
        for c in bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=list({t[0] for t in targets}))
    }
    dev = torch.device(args.device)
    cache_dir = args.out / "p1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    target_results: dict[str, Any] = {}
    for cname, mname in targets:
        tkey = f"{cname}/{mname}"
        tfile = cache_dir / f"{cname}_{mname}.json"
        if args.resume and tfile.is_file():
            target_results[tkey] = json.loads(tfile.read_text(encoding="utf-8"))
            print(f"[gate73-p1] resumed target {tkey}", flush=True)
            continue
        if cname not in discovered:
            raise FileNotFoundError(f"case {cname!r} not found under {args.prepared_dir}")
        print(f"[gate73-p1] running {tkey} ...", flush=True)
        res = run_p1_target(
            mname,
            discovered[cname],
            device=dev,
            backend=args.backend,
            weights_path=args.weights,
            seed=int(args.seed),
            probe_recycle=int(args.probe_recycle),
            sample_rows=int(args.sample_rows),
            chunk_rows=int(args.chunk_rows),
        )
        bench_driver._write_json_atomic(tfile, res)
        target_results[tkey] = res
        p1b = res["p1b_q3"]
        print(
            f"[gate73-p1] done {tkey} ({res['elapsed_s']}s): "
            f"raw_nv={p1b['raw_nvfp4_t16']['pair_rel_rmse']:.4f} "
            f"de0_nv={p1b['de0_nvfp4_t16']['pair_rel_rmse']:.4f} "
            f"de0_46={p1b['de0_nvfp4_4over6_t16']['pair_rel_rmse']:.4f} "
            f"de0_mx={p1b['de0_mxfp4']['pair_rel_rmse']:.4f} "
            f"de0_i4c1={p1b['de0_i4_t16_c1']['pair_rel_rmse']:.4f}",
            flush=True,
        )

    verdict = evaluate_p1_verdict(target_results)
    payload = {
        "gate": "gate73",
        "stage": "p1",
        "completed": True,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "probe_recycle": int(args.probe_recycle),
        "targets": target_results,
        "verdict": verdict,
    }
    bench_driver._write_json_atomic(out_path, payload)
    print(f"[gate73-p1] wrote {out_path} verdict={verdict['p1_storage_outcome']}", flush=True)
    return payload


# ------------------------------------------------------------------ 3. Probe P2: Cracking the 66.64% TriAttn Amdahl Wall

P2_ARMS: tuple[str, ...] = (
    "ctrl_qkv_fp8s_r32qk_w4",
    "pos_ctrl_g68_bug_nvfp4_w4",
    "raw_sage3_qkvp_no_diag",
    "de_perhead_qkv_nvfp4_w4",
    "de_kv_only_perhead_nvfp4_w4",
    "de_r32qk_qkv_nvfp4_w4",
    "de_smoothkv_qkv_nvfp4_w4",
    "de_smoothkv_r32_4over6_w4",
    "de_sage3_qkvp_1limb_w4",
    "de_mxfp4_smoothkv_r32_w4",
    "de_k64pack_k2limb_pexact_w4",
    "de_k64pack_k2limb_pnvfp4_w4",
    "de_k64pack_q2limb_pnvfp4_w4",
    "de_hybrid_fp8qk_nvfp4pv_w4",
    "de_qk2limb_v1limb_pnvfp4_w4",
    "de_qk1limb_v2limb_pnvfp4_w4",
    "de_k64pack_k2limb_v2limb_pnvfp4_w4",
    "de_qkvp_2limb_full_w4",
)

# Priority order of 1+1 MMA TriAttn arms eligible for P3-B unified co-design if they clear 30/30 Rule 7.
P2_ONE_MMA_CANDIDATES: tuple[str, ...] = (
    "de_k64pack_k2limb_pnvfp4_w4",
    "de_k64pack_q2limb_pnvfp4_w4",
    "de_sage3_qkvp_1limb_w4",
    "de_hybrid_fp8qk_nvfp4pv_w4",
)


def quant_nvfp4_per_rh(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    group_size: int = 16,
    four_over_six: bool = False,
) -> torch.Tensor:
    """Per-``(row, head)`` NVFP4 over ``[R, H, N, D]`` with optional pre-excision mask & Four Over Six.

    Computes one FP32 global scale ``g[r, h] = amax_valid[r, h] / 2688`` per ``(row, head)`` and
    ``1x16`` ``UE4M3`` + ``E2M1`` along ``D``. Preserves ``~valid`` entries verbatim.
    """
    if x.numel() == 0:
        return x.clone()
    if x.ndim != 4:
        raise ValueError(f"quant_nvfp4_per_rh expects [R, H, N, D], got {tuple(x.shape)}")
    xf = x.float()
    vm = valid.to(device=xf.device, dtype=torch.bool).expand_as(xf) if valid is not None else None
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf

    d = clean.shape[-1]
    pad_d = (-d) % group_size
    cp = F.pad(clean, (0, pad_d)) if pad_d else clean
    g_amax = cp.abs().amax(dim=(-2, -1), keepdim=True)  # [R, H, 1, 1]
    g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30).unsqueeze(-1)  # [R, H, 1, 1, 1]
    g_nz = (g_amax > 0.0).unsqueeze(-1)

    grp = cp.unflatten(-1, (-1, group_size))  # [R, H, N, K_g, G]
    amax = grp.abs().amax(dim=-1, keepdim=True)
    active = (amax > 0.0) & g_nz

    s_ideal_6 = (amax / (E2M1_MAX * g_scale)).clamp(max=E4M3_MAX)
    s_e4m3_6 = _round_e4m3(s_ideal_6).float().clamp_min(_TWO_POW_NEG9)
    s_eff_6 = torch.where(active, s_e4m3_6 * g_scale, 1.0)
    dec_6 = torch.where(active, gate71._round_e2m1_torch(grp / s_eff_6) * s_eff_6, 0.0)

    if four_over_six:
        s_ideal_4 = (amax / (4.0 * g_scale)).clamp(max=E4M3_MAX)
        s_e4m3_4 = _round_e4m3(s_ideal_4).float().clamp_min(_TWO_POW_NEG9)
        s_eff_4 = torch.where(active, s_e4m3_4 * g_scale, 1.0)
        dec_4 = torch.where(active, gate71._round_e2m1_torch(grp / s_eff_4) * s_eff_4, 0.0)
        mse_6 = (grp - dec_6).square().sum(dim=-1, keepdim=True)
        mse_4 = (grp - dec_4).square().sum(dim=-1, keepdim=True)
        dec_grp = torch.where(active & (mse_4 < mse_6), dec_4, dec_6)
    else:
        dec_grp = dec_6

    dec = dec_grp.flatten(-2)[..., :d]
    if vm is not None:
        dec = torch.where(vm, dec, xf)
    return dec.to(x.dtype)


def quant_nvfp4_per_rh_2limb_split(
    x: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    group_size: int = 16,
    four_over_six: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``[R, H, N, D]`` into per-``(row, head)`` NVFP4 ``(hi, lo)`` limbs (``lo == 0`` on ``~valid``)."""
    xf = x.float()
    hi_f = quant_nvfp4_per_rh(xf, valid=valid, group_size=group_size, four_over_six=four_over_six).float()
    rem_f = xf - hi_f
    lo_f = quant_nvfp4_per_rh(rem_f, valid=valid, group_size=group_size, four_over_six=four_over_six).float()
    if valid is not None:
        vm = valid.to(device=xf.device, dtype=torch.bool).expand_as(xf)
        lo_f = torch.where(vm, lo_f, 0.0)
    return hi_f.to(x.dtype), lo_f.to(x.dtype)


def quant_p_sage3_nvfp4(
    p_bg: torch.Tensor,
    *,
    two_limb: bool = False,
    return_limbs: bool = False,
    group_size: int = 16,
    q_chunk: int = 512,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """SageAttention3 two-level NVFP4 quantizer for off-band softmax weights ``p_bg [B, H, Q, K]``.

    Quantizes along key dim ``K`` in ``1x16`` blocks with per-query-row FP32 global scale ``g`` +
    ``UE4M3`` + ``E2M1``. Supports 1-limb and independent 2-limb modes with query chunking for 4k safety.
    """
    if p_bg.numel() == 0:
        z = torch.zeros_like(p_bg)
        return (p_bg.clone(), z) if return_limbs else p_bg.clone()

    def _quant_1limb_chunk(sub: torch.Tensor) -> torch.Tensor:
        k_len = sub.shape[-1]
        pad_k = (-k_len) % group_size
        sp = F.pad(sub, (0, pad_k)) if pad_k else sub
        g_amax = sp.abs().amax(dim=-1, keepdim=True)  # [..., Q, 1]
        g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30).unsqueeze(-1)  # [..., Q, 1, 1]
        g_nz = (g_amax > 0.0).unsqueeze(-1)

        grp = sp.unflatten(-1, (-1, group_size))  # [..., Q, n_blk, G]
        amax = grp.abs().amax(dim=-1, keepdim=True)
        active = (amax > 0.0) & g_nz
        s_ideal = (amax / (E2M1_MAX * g_scale)).clamp(max=E4M3_MAX)
        s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(_TWO_POW_NEG9)
        s_eff = torch.where(active, s_e4m3 * g_scale, 1.0)
        dec = torch.where(active, gate71._round_e2m1_torch(grp / s_eff) * s_eff, 0.0)
        return dec.flatten(-2)[..., :k_len]

    pf = p_bg.float()
    q_len = pf.shape[-2]
    if pf.numel() <= 16_777_216 or q_len <= q_chunk:
        hi = _quant_1limb_chunk(pf)
        if not two_limb:
            if return_limbs:
                return hi.to(p_bg.dtype), torch.zeros_like(p_bg)
            return hi.to(p_bg.dtype)
        lo = _quant_1limb_chunk(pf - hi)
        if return_limbs:
            return hi.to(p_bg.dtype), lo.to(p_bg.dtype)
        return (hi + lo).to(p_bg.dtype)

    hi_out = torch.empty_like(pf)
    lo_out = torch.empty_like(pf) if (two_limb or return_limbs) else None
    for q0 in range(0, q_len, q_chunk):
        q1 = min(q0 + q_chunk, q_len)
        sub = pf[..., q0:q1, :]
        hc = _quant_1limb_chunk(sub)
        hi_out[..., q0:q1, :] = hc
        if two_limb:
            assert lo_out is not None
            lo_out[..., q0:q1, :] = _quant_1limb_chunk(sub - hc)
        elif lo_out is not None:
            lo_out[..., q0:q1, :].zero_()
    if return_limbs:
        assert lo_out is not None
        return hi_out.to(p_bg.dtype), lo_out.to(p_bg.dtype)
    if two_limb:
        assert lo_out is not None
        return (hi_out + lo_out).to(p_bg.dtype)
    return hi_out.to(p_bg.dtype)


def compute_smooth_kv_stats(
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    valid_kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-``(row, head)`` off-band means ``mu_K, mu_V [R, H, 1, D]`` over ``valid_kv [R, 1, N, 1]``."""
    vm = valid_kv.to(device=k_ex.device, dtype=torch.float32)  # [R, 1, N, 1]
    cnt = vm.sum(dim=-2, keepdim=True)  # [R, 1, 1, 1]
    has_v = cnt > 0.0
    denom = cnt.clamp_min(1.0)
    mu_k = torch.where(has_v, (k_ex.float() * vm).sum(dim=-2, keepdim=True) / denom, 0.0)
    mu_v = torch.where(has_v, (v_ex.float() * vm).sum(dim=-2, keepdim=True) / denom, 0.0)
    return mu_k, mu_v


def compute_smoothk_logit_shift(q_ex: torch.Tensor, mu_k: torch.Tensor) -> torch.Tensor:
    """Compute exact per-query SmoothK logit shift ``c_j = (Q_ex @ mu_K^T) / sqrt(D)`` ``[R, H, Q, 1]``."""
    d = q_ex.shape[-1]
    return (q_ex.float() * mu_k.float()).sum(dim=-1, keepdim=True) * (d**-0.5)


def _compute_exact_salient_and_qself(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_ex: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    width: int,
    key_mask_sub: torch.Tensor | None,
    row_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact FP32 salient partition ``(o_sal, lse_sal)`` and self-query outputs ``o_self``.

    Returns:
      - ``o_sal`` ``[R, H, N, D]``
      - ``lse_sal`` ``[R, H, N, 1]``
      - ``o_self`` ``[R, H, 2w+1, D]`` (exact attention against ALL valid keys for ``|i - j| <= w``)
      - ``q_self_idx`` ``[R, 2w+1]`` (clamped query indices)
      - ``q_self_inb`` ``[R, 2w+1]`` (in-bounds bool mask)
    """
    r_cnt, h, n_v, d = q_ex.shape
    dev = q_ex.device
    scale = d**-0.5
    col_idx = torch.arange(n_v, device=dev)
    jk_diag = (col_idx[:, None] - col_idx[None, :]).abs() <= int(width)  # [Q, K]
    ik_diag = (row_pos[:, None] - col_idx[None, :]).abs() <= int(width)  # [R, K]
    b_ex_f = bias_ex.float()

    o_sal_all = torch.empty((r_cnt, h, n_v, d), device=dev, dtype=torch.float32)
    lse_sal_all = torch.empty((r_cnt, h, n_v, 1), device=dev, dtype=torch.float32)

    offsets = torch.arange(-int(width), int(width) + 1, device=dev, dtype=torch.long)  # [M_q]
    q_self_raw = row_pos[:, None] + offsets[None, :]  # [R, M_q]
    q_self_inb = (q_self_raw >= 0) & (q_self_raw < n_v)
    q_self_idx = q_self_raw.clamp(0, n_v - 1)
    m_q = offsets.numel()
    o_self_all = torch.zeros((r_cnt, h, m_q, d), device=dev, dtype=torch.float32)

    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        rc = r1 - r0
        qf = q_ex[r0:r1].float()
        kf = k_ex[r0:r1].float()
        vf = v_ex[r0:r1].float()

        sal_cur = jk_diag[None, None, :, :] | ik_diag[r0:r1, None, None, :]
        if key_mask_sub is not None:
            km = key_mask_sub[r0:r1, None, None, :].bool()
            sal_cur = sal_cur & km
        else:
            km = None

        s_sal = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * scale + b_ex_f[None]
        s_sal = s_sal.masked_fill(~sal_cur, float("-inf"))
        has_sal = sal_cur.any(dim=-1, keepdim=True)
        lse_sal = torch.where(
            has_sal, torch.logsumexp(s_sal, dim=-1, keepdim=True), torch.full_like(s_sal[..., :1], float("-inf"))
        )
        p_sal = torch.where(
            has_sal,
            torch.exp(s_sal - torch.where(has_sal, lse_sal, torch.zeros_like(lse_sal))),
            torch.zeros_like(s_sal),
        )
        o_sal_all[r0:r1] = torch.einsum("bhqk,bhkd->bhqd", p_sal, vf)
        lse_sal_all[r0:r1] = lse_sal
        del s_sal, p_sal

        # Exact FP32 self-query rows (|i - j| <= w) against ALL valid keys (O(w N^2) FLOPs, tiny memory).
        b_loc = torch.arange(rc, device=dev)
        q_idx_sub = q_self_idx[r0:r1]  # [rc, m_q]
        q_sel = qf.permute(0, 2, 1, 3)[b_loc[:, None], q_idx_sub].permute(0, 2, 1, 3)  # [rc, H, m_q, D]
        b_sel = b_ex_f[:, q_idx_sub, :].permute(1, 0, 2, 3)  # [rc, H, m_q, N]
        s_self = torch.einsum("bhqd,bhkd->bhqk", q_sel, kf) * scale + b_sel
        if km is not None:
            s_self = s_self.masked_fill(~km, float("-inf"))
            has_k = km.any(dim=-1, keepdim=True)
        else:
            has_k = torch.ones((rc, 1, 1, 1), device=dev, dtype=torch.bool)
        lse_self = torch.where(
            has_k, torch.logsumexp(s_self, dim=-1, keepdim=True), torch.full_like(s_self[..., :1], float("-inf"))
        )
        p_self = torch.where(
            has_k,
            torch.exp(s_self - torch.where(has_k, lse_self, torch.zeros_like(lse_self))),
            torch.zeros_like(s_self),
        )
        o_self_all[r0:r1] = torch.einsum("bhqk,bhkd->bhqd", p_self, vf)
        del q_sel, b_sel, s_self, p_self

    return o_sal_all, lse_sal_all, o_self_all, q_self_idx, q_self_inb


def _scatter_qself_inplace(
    out: torch.Tensor,
    o_self: torch.Tensor,
    q_self_idx: torch.Tensor,
    q_self_inb: torch.Tensor,
) -> torch.Tensor:
    """Overwrite ``|i - j| <= w`` query positions in ``out [R, H, N, D]`` with exact ``o_self`` (vectorized)."""
    r_idx, m_idx = torch.nonzero(q_self_inb, as_tuple=True)
    if r_idx.numel() > 0:
        out[r_idx, :, q_self_idx[r_idx, m_idx], :] = o_self[r_idx, :, m_idx, :].to(out.dtype)
    return out


def diag_excised_triattn_p2_lse(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_ex: torch.Tensor,
    *,
    q_hi: torch.Tensor,
    k_hi: torch.Tensor,
    v_hi: torch.Tensor,
    row_pos: torch.Tensor,
    width: int | None = 4,
    key_mask_sub: torch.Tensor | None = None,
    q_lo: torch.Tensor | None = None,
    k_lo: torch.Tensor | None = None,
    v_lo: torch.Tensor | None = None,
    qk_mode: str = "1limb",
    v_mode: str = "1limb",
    p_mode: str = "exact",
    excise_q_self: bool = False,
    smoothk_c_j: torch.Tensor | None = None,
    smoothv_mu_v: torch.Tensor | None = None,
    row_chunk: int | None = None,
    precomputed_sal: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Unified exact Probe P2 attention primitive supporting SmoothK/V, Q self-row excision, K64, Sage3 P, 2-limb.

    ``qk_mode`` in ``{"1limb", "k64_k2limb", "k64_q2limb", "2limb"}`` (explicitly drops ``O(eps^2) q_lo k_lo^T``).
    ``v_mode`` in ``{"1limb", "2limb"}``; ``p_mode`` in ``{"exact", "nvfp4_1limb", "nvfp4_2limb"}``.
    """
    if qk_mode not in ("1limb", "k64_k2limb", "k64_q2limb", "2limb"):
        raise ValueError(f"unsupported qk_mode {qk_mode!r}")
    if v_mode not in ("1limb", "2limb"):
        raise ValueError(f"unsupported v_mode {v_mode!r}")
    if p_mode not in ("exact", "nvfp4_1limb", "nvfp4_2limb"):
        raise ValueError(f"unsupported p_mode {p_mode!r}")

    r_cnt, h, n_v, d = q_ex.shape
    dev = q_ex.device
    scale = d**-0.5
    rc_step = int(row_chunk) if row_chunk is not None else (4 if n_v > 3000 else 8)
    b_ex_f = bias_ex.float()

    o_sal_all: torch.Tensor | None = None
    lse_sal_all: torch.Tensor | None = None
    o_self_all: torch.Tensor | None = None
    q_self_idx: torch.Tensor | None = None
    q_self_inb: torch.Tensor | None = None

    if width is not None:
        if precomputed_sal is not None:
            o_sal_all, lse_sal_all, o_self_all, q_self_idx, q_self_inb = precomputed_sal
        else:
            o_sal_all, lse_sal_all, o_self_all, q_self_idx, q_self_inb = _compute_exact_salient_and_qself(
                q_ex, k_ex, v_ex, bias_ex, row_pos, width=int(width), key_mask_sub=key_mask_sub, row_chunk=rc_step
            )

    col_idx = torch.arange(n_v, device=dev)
    jk_diag = ((col_idx[:, None] - col_idx[None, :]).abs() <= int(width)) if width is not None else None
    ik_diag = ((row_pos[:, None] - col_idx[None, :]).abs() <= int(width)) if width is not None else None

    out = torch.empty((r_cnt, h, n_v, d), device=dev, dtype=torch.float32)

    for r0 in range(0, r_cnt, rc_step):
        r1 = min(r0 + rc_step, r_cnt)
        if width is not None:
            assert jk_diag is not None and ik_diag is not None
            sal_cur = jk_diag[None, None, :, :] | ik_diag[r0:r1, None, None, :]
            if key_mask_sub is not None:
                bg_cur = (~sal_cur) & key_mask_sub[r0:r1, None, None, :].bool()
            else:
                bg_cur = ~sal_cur
        else:
            if key_mask_sub is not None:
                bg_cur = key_mask_sub[r0:r1, None, None, :].bool().expand(-1, 1, n_v, -1)
            else:
                bg_cur = torch.ones((r1 - r0, 1, n_v, n_v), device=dev, dtype=torch.bool)

        qh = q_hi[r0:r1].float()
        kh = k_hi[r0:r1].float()
        s_bg = torch.einsum("bhqd,bhkd->bhqk", qh, kh)
        if qk_mode == "k64_k2limb":
            assert k_lo is not None
            s_bg.add_(torch.einsum("bhqd,bhkd->bhqk", qh, k_lo[r0:r1].float()))
        elif qk_mode == "k64_q2limb":
            assert q_lo is not None
            s_bg.add_(torch.einsum("bhqd,bhkd->bhqk", q_lo[r0:r1].float(), kh))
        elif qk_mode == "2limb":
            assert q_lo is not None and k_lo is not None
            s_bg.add_(torch.einsum("bhqd,bhkd->bhqk", qh, k_lo[r0:r1].float()))
            s_bg.add_(torch.einsum("bhqd,bhkd->bhqk", q_lo[r0:r1].float(), kh))
        s_bg.mul_(scale).add_(b_ex_f[None])
        s_bg.masked_fill_(~bg_cur, float("-inf"))

        has_bg = bg_cur.any(dim=-1, keepdim=True)
        lse_bg = torch.where(
            has_bg, torch.logsumexp(s_bg, dim=-1, keepdim=True), torch.full_like(s_bg[..., :1], float("-inf"))
        )
        p_bg = torch.where(
            has_bg,
            torch.exp(s_bg - torch.where(has_bg, lse_bg, torch.zeros_like(lse_bg))),
            torch.zeros_like(s_bg),
        )
        del s_bg

        if smoothk_c_j is not None:
            lse_bg = torch.where(has_bg, lse_bg + smoothk_c_j[r0:r1].float(), lse_bg)

        vh = v_hi[r0:r1].float()
        if p_mode == "exact":
            if v_mode == "1limb":
                o_bg = torch.einsum("bhqk,bhkd->bhqd", p_bg, vh)
            else:
                assert v_lo is not None
                o_bg = torch.einsum("bhqk,bhkd->bhqd", p_bg, vh) + torch.einsum("bhqk,bhkd->bhqd", p_bg, v_lo[r0:r1].float())
        elif p_mode == "nvfp4_1limb":
            p_q = quant_p_sage3_nvfp4(p_bg, two_limb=False)
            del p_bg
            if v_mode == "1limb":
                o_bg = torch.einsum("bhqk,bhkd->bhqd", p_q, vh)
            else:
                assert v_lo is not None
                o_bg = torch.einsum("bhqk,bhkd->bhqd", p_q, vh) + torch.einsum("bhqk,bhkd->bhqd", p_q, v_lo[r0:r1].float())
            del p_q
        else:  # "nvfp4_2limb"
            p_hi, p_lo = quant_p_sage3_nvfp4(p_bg, two_limb=True, return_limbs=True)
            del p_bg
            if v_mode == "1limb":
                o_bg = torch.einsum("bhqk,bhkd->bhqd", p_hi, vh) + torch.einsum("bhqk,bhkd->bhqd", p_lo, vh)
            else:
                assert v_lo is not None
                vl = v_lo[r0:r1].float()
                # Exact 1st-order 3-MMA PV dropping O(eps^2) p_lo @ v_lo.
                o_bg = (
                    torch.einsum("bhqk,bhkd->bhqd", p_hi, vh)
                    + torch.einsum("bhqk,bhkd->bhqd", p_hi, vl)
                    + torch.einsum("bhqk,bhkd->bhqd", p_lo, vh)
                )
            del p_hi, p_lo

        if smoothv_mu_v is not None:
            o_bg = torch.where(has_bg, o_bg + smoothv_mu_v[r0:r1].float(), torch.zeros_like(o_bg))

        if width is None:
            out[r0:r1] = torch.where(has_bg, o_bg, torch.zeros_like(o_bg))
        else:
            assert o_sal_all is not None and lse_sal_all is not None
            lse_sal_sub = lse_sal_all[r0:r1]
            o_sal_sub = o_sal_all[r0:r1]
            m = torch.maximum(lse_sal_sub, lse_bg)
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            w_sal = torch.where(torch.isfinite(lse_sal_sub), torch.exp(lse_sal_sub - m_safe), torch.zeros_like(lse_sal_sub))
            w_bg = torch.where(torch.isfinite(lse_bg), torch.exp(lse_bg - m_safe), torch.zeros_like(lse_bg))
            denom = w_sal + w_bg
            out[r0:r1] = torch.where(
                denom > 0.0,
                (w_sal * o_sal_sub + w_bg * o_bg) / denom.clamp_min(1e-30),
                torch.zeros_like(o_bg),
            )
        del o_bg, lse_bg

    if width is not None and excise_q_self:
        assert o_self_all is not None and q_self_idx is not None and q_self_inb is not None
        _scatter_qself_inplace(out, o_self_all, q_self_idx, q_self_inb)

    return out


@torch.no_grad()
def evaluate_p2_arms_on_tensors(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    b_ex: torch.Tensor,
    km_sub: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    mask_mode: str = "where",
    seed: int = 1,
    width: int = 4,
    arms: Sequence[str] = P2_ARMS,
) -> dict[str, Any]:
    """Evaluate all 18 Probe P2 arms on ``(q_ex, k_ex, v_ex, b_ex, km_sub, row_pos)`` vs 3-seed BF16 ULP null."""
    r_cnt, heads, n_v, dim = q_ex.shape
    hd = heads * dim
    dev = q_ex.device
    rc_step = 4 if n_v > 3000 else 8

    ref_out = _fp32_attn(q_ex, k_ex, v_ex, b_ex, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=dev, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    # Exact Gate 68/69 3-seed BF16 ULP null calibration.
    null_stats = []
    for s_idx in range(3):
        g_q = torch.Generator(device=dev).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=dev).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=dev).manual_seed(seed * 2011 + 300 + s_idx)
        g_b = torch.Generator(device=dev).manual_seed(seed * 2011 + 400 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_ex, g_q),
            _bf16_ulp_noise(k_ex, g_k),
            _bf16_ulp_noise(v_ex, g_v),
            _bf16_ulp_noise(b_ex, g_b),
            km_sub,
            mask_mode=mask_mode,
        )
        null_stats.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
    null_all = _null_mean(null_stats)

    def _score(ao: torch.Tensor) -> dict[str, Any]:
        return _ratio_record(per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec), null_all)

    qf, kf, vf, bf = q_ex.float(), k_ex.float(), v_ex.float(), b_ex.float()
    col_idx = torch.arange(n_v, device=dev)
    ik_off = (row_pos[:, None] - col_idx[None, :]).abs() > int(width)  # [R, N]
    valid_kv = (ik_off & km_sub)[:, None, :, None]  # [R, 1, N, 1]
    valid_q = ik_off[:, None, :, None]  # [R, 1, N, 1]
    valid_kv_all = km_sub[:, None, :, None]  # [R, 1, N, 1] for no-diag Sage3

    # Precompute exact FP32 salient partition & self-query outputs ONCE across all w=4 arms.
    pre_sal = _compute_exact_salient_and_qself(
        qf, kf, vf, bf, row_pos, width=int(width), key_mask_sub=km_sub, row_chunk=rc_step
    )

    r32 = randomized_hadamard(dim, seed=0, device=dev)
    qr = apply_channel_rotation(qf, r32, inverse=False)
    kr = apply_channel_rotation(kf, r32, inverse=False)

    # Off-band SmoothK/V statistics & shifted operands.
    mu_k_de, mu_v_de = compute_smooth_kv_stats(kf, vf, valid_kv)
    c_j_de = compute_smoothk_logit_shift(qf, mu_k_de)
    k_sm_de = kf - mu_k_de
    v_sm_de = vf - mu_v_de
    kr_sm_de = apply_channel_rotation(k_sm_de, r32, inverse=False)

    # Pre-quantize shared operands cleanly (reused across dependent arms).
    arm_set = set(arms)
    q_fp8_r = quant_fp8_fp32scale_last(qr) if (arm_set & {"ctrl_qkv_fp8s_r32qk_w4", "de_hybrid_fp8qk_nvfp4pv_w4"}) else None
    k_fp8_r = quant_fp8_fp32scale_last(kr) if (arm_set & {"ctrl_qkv_fp8s_r32qk_w4", "de_hybrid_fp8qk_nvfp4pv_w4"}) else None

    need_46_r32 = bool(
        arm_set
        & {
            "de_smoothkv_r32_4over6_w4",
            "de_sage3_qkvp_1limb_w4",
            "de_k64pack_k2limb_pexact_w4",
            "de_k64pack_k2limb_pnvfp4_w4",
            "de_k64pack_q2limb_pnvfp4_w4",
            "de_hybrid_fp8qk_nvfp4pv_w4",
            "de_qk2limb_v1limb_pnvfp4_w4",
            "de_qk1limb_v2limb_pnvfp4_w4",
            "de_k64pack_k2limb_v2limb_pnvfp4_w4",
            "de_qkvp_2limb_full_w4",
        }
    )
    need_46_2limb = bool(
        arm_set
        & {
            "de_k64pack_k2limb_pexact_w4",
            "de_k64pack_k2limb_pnvfp4_w4",
            "de_k64pack_q2limb_pnvfp4_w4",
            "de_qk2limb_v1limb_pnvfp4_w4",
            "de_qk1limb_v2limb_pnvfp4_w4",
            "de_k64pack_k2limb_v2limb_pnvfp4_w4",
            "de_qkvp_2limb_full_w4",
        }
    )

    q_46_hi = q_46_lo = k_46_hi = k_46_lo = v_46_hi = v_46_lo = None
    if need_46_2limb:
        q_46_hi, q_46_lo = quant_nvfp4_per_rh_2limb_split(qr, valid=valid_q, four_over_six=True)
        k_46_hi, k_46_lo = quant_nvfp4_per_rh_2limb_split(kr_sm_de, valid=valid_kv, four_over_six=True)
        v_46_hi, v_46_lo = quant_nvfp4_per_rh_2limb_split(v_sm_de, valid=valid_kv, four_over_six=True)
    elif need_46_r32:
        q_46_hi = quant_nvfp4_per_rh(qr, valid=valid_q, four_over_six=True)
        k_46_hi = quant_nvfp4_per_rh(kr_sm_de, valid=valid_kv, four_over_six=True)
        v_46_hi = quant_nvfp4_per_rh(v_sm_de, valid=valid_kv, four_over_six=True)

    arms_out: dict[str, Any] = {}
    for arm_name in arms:
        if arm_name == "ctrl_qkv_fp8s_r32qk_w4":
            assert q_fp8_r is not None and k_fp8_r is not None
            v_fp8 = quant_fp8_fp32scale_last(vf)
            ao = diag_excised_triattn_lse(
                qf, kf, vf, bf, q_fp8_r, k_fp8_r, v_fp8, bf, row_pos, width=int(width), key_mask_sub=km_sub, row_chunk=rc_step
            )
            del v_fp8
        elif arm_name == "pos_ctrl_g68_bug_nvfp4_w4":
            qn = quant_nvfp4(qf, 16)
            kn = quant_nvfp4(kf, 16)
            vn = quant_nvfp4(vf, 16)
            ao = diag_excised_triattn_lse(
                qf, kf, vf, bf, qn, kn, vn, bf, row_pos, width=int(width), key_mask_sub=km_sub, row_chunk=rc_step
            )
            del qn, kn, vn
        elif arm_name == "raw_sage3_qkvp_no_diag":
            mu_k_raw, mu_v_raw = compute_smooth_kv_stats(kf, vf, valid_kv_all)
            c_j_raw = compute_smoothk_logit_shift(qf, mu_k_raw)
            q_s3 = quant_nvfp4_per_rh(qf, valid=None, four_over_six=False)
            k_s3 = quant_nvfp4_per_rh(kf - mu_k_raw, valid=valid_kv_all, four_over_six=False)
            v_s3 = quant_nvfp4_per_rh(vf - mu_v_raw, valid=valid_kv_all, four_over_six=False)
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_s3, k_hi=k_s3, v_hi=v_s3, row_pos=row_pos,
                width=None, key_mask_sub=km_sub, p_mode="nvfp4_1limb",
                excise_q_self=False, smoothk_c_j=c_j_raw, smoothv_mu_v=mu_v_raw, row_chunk=rc_step,
            )
            del mu_k_raw, mu_v_raw, c_j_raw, q_s3, k_s3, v_s3
        elif arm_name == "de_perhead_qkv_nvfp4_w4":
            q_ph = quant_nvfp4_per_rh(qf, valid=valid_q, four_over_six=False)
            k_ph = quant_nvfp4_per_rh(kf, valid=valid_kv, four_over_six=False)
            v_ph = quant_nvfp4_per_rh(vf, valid=valid_kv, four_over_six=False)
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_ph, k_hi=k_ph, v_hi=v_ph, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, excise_q_self=True, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
            del q_ph, k_ph, v_ph
        elif arm_name == "de_kv_only_perhead_nvfp4_w4":
            q_un = quant_nvfp4_per_rh(qf, valid=None, four_over_six=False)
            k_ph = quant_nvfp4_per_rh(kf, valid=valid_kv, four_over_six=False)
            v_ph = quant_nvfp4_per_rh(vf, valid=valid_kv, four_over_six=False)
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_un, k_hi=k_ph, v_hi=v_ph, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, excise_q_self=False, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
            del q_un, k_ph, v_ph
        elif arm_name == "de_r32qk_qkv_nvfp4_w4":
            q_r = quant_nvfp4_per_rh(qr, valid=valid_q, four_over_six=False)
            k_r = quant_nvfp4_per_rh(kr, valid=valid_kv, four_over_six=False)
            v_ph = quant_nvfp4_per_rh(vf, valid=valid_kv, four_over_six=False)
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_r, k_hi=k_r, v_hi=v_ph, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, excise_q_self=True, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
            del q_r, k_r, v_ph
        elif arm_name == "de_smoothkv_qkv_nvfp4_w4":
            q_ph = quant_nvfp4_per_rh(qf, valid=valid_q, four_over_six=False)
            k_sm = quant_nvfp4_per_rh(k_sm_de, valid=valid_kv, four_over_six=False)
            v_sm = quant_nvfp4_per_rh(v_sm_de, valid=valid_kv, four_over_six=False)
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_ph, k_hi=k_sm, v_hi=v_sm, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
            del q_ph, k_sm, v_sm
        elif arm_name == "de_smoothkv_r32_4over6_w4":
            assert q_46_hi is not None and k_46_hi is not None and v_46_hi is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_sage3_qkvp_1limb_w4":
            assert q_46_hi is not None and k_46_hi is not None and v_46_hi is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, p_mode="nvfp4_1limb", excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_mxfp4_smoothkv_r32_w4":
            q_mx = gate71.quant_mxfp4(qr, group_size=32, valid=valid_q)
            k_mx = gate71.quant_mxfp4(kr_sm_de, group_size=32, valid=valid_kv)
            v_mx = gate71.quant_mxfp4(v_sm_de, group_size=32, valid=valid_kv)
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_mx, k_hi=k_mx, v_hi=v_mx, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
            del q_mx, k_mx, v_mx
        elif arm_name == "de_k64pack_k2limb_pexact_w4":
            assert q_46_hi is not None and k_46_hi is not None and k_46_lo is not None and v_46_hi is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, k_lo=k_46_lo, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="k64_k2limb", p_mode="exact", excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_k64pack_k2limb_pnvfp4_w4":
            assert q_46_hi is not None and k_46_hi is not None and k_46_lo is not None and v_46_hi is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, k_lo=k_46_lo, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="k64_k2limb", p_mode="nvfp4_1limb", excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_k64pack_q2limb_pnvfp4_w4":
            assert q_46_hi is not None and q_46_lo is not None and k_46_hi is not None and v_46_hi is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, q_lo=q_46_lo, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="k64_q2limb", p_mode="nvfp4_1limb", excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_hybrid_fp8qk_nvfp4pv_w4":
            assert q_fp8_r is not None and k_fp8_r is not None and v_46_hi is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_fp8_r, k_hi=k_fp8_r, v_hi=v_46_hi, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="1limb", v_mode="1limb", p_mode="nvfp4_1limb",
                excise_q_self=True, smoothk_c_j=None, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_qk2limb_v1limb_pnvfp4_w4":
            assert q_46_hi is not None and q_46_lo is not None and k_46_hi is not None and k_46_lo is not None and v_46_hi is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, q_lo=q_46_lo, k_lo=k_46_lo, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="2limb", v_mode="1limb", p_mode="nvfp4_1limb",
                excise_q_self=True, smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_qk1limb_v2limb_pnvfp4_w4":
            assert q_46_hi is not None and k_46_hi is not None and v_46_hi is not None and v_46_lo is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, v_lo=v_46_lo, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="1limb", v_mode="2limb", p_mode="nvfp4_1limb",
                excise_q_self=True, smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_k64pack_k2limb_v2limb_pnvfp4_w4":
            assert q_46_hi is not None and k_46_hi is not None and k_46_lo is not None and v_46_hi is not None and v_46_lo is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi, k_lo=k_46_lo, v_lo=v_46_lo, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="k64_k2limb", v_mode="2limb", p_mode="nvfp4_1limb",
                excise_q_self=True, smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        elif arm_name == "de_qkvp_2limb_full_w4":
            assert q_46_hi is not None and q_46_lo is not None and k_46_hi is not None and k_46_lo is not None
            assert v_46_hi is not None and v_46_lo is not None
            ao = diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_46_hi, k_hi=k_46_hi, v_hi=v_46_hi,
                q_lo=q_46_lo, k_lo=k_46_lo, v_lo=v_46_lo, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, qk_mode="2limb", v_mode="2limb", p_mode="nvfp4_2limb",
                excise_q_self=True, smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
        else:
            raise ValueError(f"unsupported Probe P2 arm {arm_name!r}")
        arms_out[arm_name] = _score(ao)
        del ao

    del pre_sal, q_46_hi, q_46_lo, k_46_hi, k_46_lo, v_46_hi, v_46_lo, q_fp8_r, k_fp8_r
    return {
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "null_all": null_all,
        "arms": arms_out,
    }


@torch.no_grad()
def evaluate_triattn_p2_cell(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    seed: int = 1,
) -> dict[str, Any]:
    """Project Q, K, V, B from real Pairformer ``act`` and evaluate all 18 Probe P2 arms."""
    n = int(act.shape[0])
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    b_full = torch.empty((heads, n, n), device=act.device, dtype=act.dtype)
    layer_norm_linear(
        act, w.norm_scale, w.norm_offset, w.pair_bias,
        out=b_full.permute(1, 2, 0), fast_variance=fast_variance, backend="torch",
    )
    b_eff = b_full.transpose(-1, -2) if (transpose and not bias_from_untransposed) else b_full
    b_ex = b_eff[:, valid_idx][:, :, valid_idx].contiguous()
    del b_full, b_eff

    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    rows = act.transpose(0, 1)[row_idx][:, valid_idx] if transpose else act[row_idx][:, valid_idx]
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_variance, backend="torch")
    q_ex, k_ex, v_ex = proj.split(hd, dim=-1)
    q_ex = q_ex.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    k_ex = k_ex.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    v_ex = v_ex.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    del proj, rows, w_qkv

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_sub = km_raw[row_idx][:, valid_idx].bool()

    res = evaluate_p2_arms_on_tensors(
        q_ex, k_ex, v_ex, b_ex, km_sub, row_pos, mask_mode=mask_mode, seed=seed
    )
    res["transpose"] = bool(transpose)
    del q_ex, k_ex, v_ex, b_ex, km_sub
    return res


def evaluate_p2_verdict(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate 30-cell Probe P2 Rule 7 / Rule B pass counts and select winning 1+1 MMA arm for P3-B."""
    if not cells:
        return {
            "total_cells": 0,
            "summary": {},
            "by_target": {},
            "ctrl_fp8_all_pass": False,
            "pos_ctrl_g68_all_fail": False,
            "best_p2_1mma_arm": "de_hybrid_fp8qk_nvfp4pv_w4",
            "any_1mma_all_pass": False,
        }

    summary = gate68._aggregate_triattn(list(cells))
    by_target_cells: dict[str, list[Mapping[str, Any]]] = {}
    for c in cells:
        tkey = f"{c.get('case', 'unknown')}/{c.get('model', 'unknown')}"
        by_target_cells.setdefault(tkey, []).append(c)
    by_target = {tk: gate68._aggregate_triattn(list(cs)) for tk, cs in sorted(by_target_cells.items())}

    n_tot = len(cells)
    ctrl_ok = summary.get("ctrl_qkv_fp8s_r32qk_w4", {}).get("rule7_pass", 0) == n_tot
    pos_ok = summary.get("pos_ctrl_g68_bug_nvfp4_w4", {}).get("rule7_pass", n_tot) == 0

    winner_1mma: str | None = None
    for cand in P2_ONE_MMA_CANDIDATES:
        rec = summary.get(cand)
        if rec is not None and rec["rule7_pass"] == n_tot:
            winner_1mma = cand
            break

    return {
        "total_cells": n_tot,
        "summary": summary,
        "by_target": by_target,
        "ctrl_fp8_all_pass": bool(ctrl_ok),
        "pos_ctrl_g68_all_fail": bool(pos_ok),
        "any_1mma_all_pass": winner_1mma is not None,
        "best_p2_1mma_arm": winner_1mma if winner_1mma is not None else "de_hybrid_fp8qk_nvfp4pv_w4",
    }


@torch.no_grad()
def run_p2_target(
    model_name: str,
    case_spec: Any,
    *,
    device: torch.device,
    backend: str,
    weights_path: Path | None,
    seed: int = 1,
    probe_recycle: int = 1,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
) -> dict[str, Any]:
    """Run all 10 TriAttn cells (5 sampled blocks x 2 directions) x 18 arms on one ``(case, model)``."""
    t0 = time.perf_counter()
    params, config, batch, n_tokens, af3_model, af3_gathers, b2_prec = _load_target_model_and_batch(
        model_name, case_spec, device=device, backend=backend, weights_path=weights_path, seed=seed
    )
    recycles = DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES
    target_pass = min(max(0, int(probe_recycle)), recycles)
    b2_msa_idx = (
        boltz2_model.msa_indices_for_passes(batch, recycles + 1, generator=torch.Generator("cpu").manual_seed(seed))
        if model_name == "boltz2"
        else None
    )

    orig_pf = trunk_gpu.pairformer_stack
    cells: list[dict[str, Any]] = []
    state = {"pass_idx": -1}

    @torch.no_grad()
    def _p2_pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        state["pass_idx"] += 1
        if int(state["pass_idx"]) != target_pass:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        sampled = _sampled_blocks(len(blocks))
        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        for b_idx, blk in enumerate(blocks):
            if b_idx in sampled:
                for tr_flag, ta_w in (
                    (False, blk.pair.triangle_attention_starting),
                    (True, blk.pair.triangle_attention_ending),
                ):
                    cell = evaluate_triattn_p2_cell(
                        act,
                        pair_mask,
                        ta_w,
                        transpose=tr_flag,
                        fast_variance=conventions.triangle_attention_fast_variance,
                        bias_from_untransposed=conventions.bias_from_untransposed,
                        key_mask_swapped=conventions.key_mask_swapped,
                        mask_mode=conventions.triangle_mask_mode,
                        sample_rows=sample_rows,
                        seed=seed + b_idx * 47 + (1 if tr_flag else 0),
                    )
                    cell["case"] = case_spec.name
                    cell["model"] = model_name
                    cell["block"] = int(b_idx)
                    cells.append(cell)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            act, s_act = trunk_gpu._pairformer_iteration(
                blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
            )
        raise _StopAfterTrunkRecycles()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", _p2_pf_wrapper)]), contextlib.suppress(_StopAfterTrunkRecycles):
        if model_name == "af3":
            assert af3_model is not None
            af3_model.run_trunk(
                batch, num_recycles=recycles, generator=torch.Generator("cpu").manual_seed(seed), gathers=af3_gathers
            )
        else:
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=recycles, sampling_steps=2, samples=1,
                msa_indices=b2_msa_idx, draws=draws, mode="recompute", precision=b2_prec,
                config=config, offload=_boltz2_probe_offload(),
            )

    del params, config, batch, af3_model, af3_gathers, b2_prec
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "case": case_spec.name,
        "model": model_name,
        "tokens": n_tokens,
        "probe_recycle": target_pass,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": gate68._aggregate_triattn(cells),
        "cells": cells,
    }


def run_stage_p2(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage P2 across all 30 Gate 68/69 cells with per-target resumability."""
    out_path = args.out / "gate73_p2.json"
    if args.resume and out_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if cached.get("stage") == "p2" and cached.get("completed") is True:
            print(f"[gate73-p2] resumed completed {out_path}", flush=True)
            return cached

    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    targets = _select_probe_targets(cases_filter, models)
    discovered = {
        c.name: c
        for c in bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=list({t[0] for t in targets}))
    }
    dev = torch.device(args.device)
    cache_dir = args.out / "p2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    target_results: dict[str, Any] = {}
    all_cells: list[dict[str, Any]] = []
    for cname, mname in targets:
        tkey = f"{cname}/{mname}"
        tfile = cache_dir / f"{cname}_{mname}.json"
        if args.resume and tfile.is_file():
            res = json.loads(tfile.read_text(encoding="utf-8"))
            print(f"[gate73-p2] resumed target {tkey}", flush=True)
        else:
            if cname not in discovered:
                raise FileNotFoundError(f"case {cname!r} not found under {args.prepared_dir}")
            print(f"[gate73-p2] running {tkey} (10 cells x 18 arms) ...", flush=True)
            res = run_p2_target(
                mname,
                discovered[cname],
                device=dev,
                backend=args.backend,
                weights_path=args.weights,
                seed=int(args.seed),
                probe_recycle=int(args.probe_recycle),
                sample_rows=int(args.sample_rows),
            )
            bench_driver._write_json_atomic(tfile, res)
            s = res["summary"]
            print(
                f"[gate73-p2] done {tkey} ({res['elapsed_s']}s): "
                f"fp8={s['ctrl_qkv_fp8s_r32qk_w4']['rule7_pass']}/10 "
                f"g68bug={s['pos_ctrl_g68_bug_nvfp4_w4']['rule7_pass']}/10 "
                f"sage3={s['de_sage3_qkvp_1limb_w4']['rule7_pass']}/10 "
                f"k64k={s['de_k64pack_k2limb_pnvfp4_w4']['rule7_pass']}/10 "
                f"hyb={s['de_hybrid_fp8qk_nvfp4pv_w4']['rule7_pass']}/10 "
                f"full2l={s['de_qkvp_2limb_full_w4']['rule7_pass']}/10",
                flush=True,
            )
        target_results[tkey] = res
        all_cells.extend(res["cells"])

    verdict = evaluate_p2_verdict(all_cells)
    payload = {
        "gate": "gate73",
        "stage": "p2",
        "completed": True,
        "rule_7_bar": RULE_7_BAR,
        "rule_b_bar": RULE_B_BAR,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "probe_recycle": int(args.probe_recycle),
        "targets": target_results,
        "verdict": verdict,
    }
    bench_driver._write_json_atomic(out_path, payload)
    print(
        f"[gate73-p2] wrote {out_path} total={verdict['total_cells']} "
        f"best_1mma={verdict['best_p2_1mma_arm']} (all_pass={verdict['any_1mma_all_pass']})",
        flush=True,
    )
    return payload


# ------------------------------------------------------------------ 4. Probe P3: L2 Oracle & Adaptive 1/2-Limb NVFP4

P3A_SWEEP_FRACS: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 1.0)
P3A_CHANNEL_FRACS: tuple[float, ...] = (0.10, 0.20, 0.30)
P3A_BLOCK_POLICIES: tuple[str, ...] = (
    "l2_residual_block",
    "linf_g_ratio_block",
    "late_blocks",
    "early_blocks",
    "random_blocks",
)
P3B_ARMS: tuple[str, ...] = (
    "control_bf16",
    "adaptive_winner_p_star",
    "matched_random_p_star",
    "l2_channel_p20_unified",
)

_TRITON_P3_ATTN_VERIFIED_DEVICES: set[str] = set()


def select_block_indices(
    policy_name: str,
    n_blocks: int,
    frac: float,
    *,
    scores: Sequence[float] | None = None,
    seed: int = 1,
) -> list[int]:
    """Select sorted block indices to route to 2-limb NVFP4 at fraction ``frac``."""
    n = int(n_blocks)
    if n <= 0 or frac <= 0.0:
        return []
    if frac >= 1.0:
        return list(range(n))
    k = max(1, min(n, int(round(n * float(frac)))))

    if policy_name == "late_blocks":
        return list(range(n - k, n))
    if policy_name == "early_blocks":
        return list(range(k))
    if policy_name == "random_blocks":
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 104729 + k * 31 + n)
        perm = torch.randperm(n, generator=gen).tolist()
        return sorted(perm[:k])
    if policy_name in ("l2_residual_block", "linf_g_ratio_block"):
        if scores is not None and len(scores) == n:
            order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
            return sorted(order[:k])
        # Causal pass-0 warm-up before any prior pass scores exist: evenly strided unbiased k blocks.
        if k == 1:
            return [n // 2]
        return sorted({int(round(i * (n - 1) / float(k - 1))) for i in range(k)})
    raise ValueError(f"unsupported P3 block policy {policy_name!r}")


def _compute_lorenz_stats(rho_b: torch.Tensor, b_lo_sq: torch.Tensor) -> dict[str, Any]:
    """Compute per-channel Lorenz concentration metrics on 128 TriMul channels."""
    rf = rho_b.detach().cpu().float()
    sq = b_lo_sq.detach().cpu().float().clamp_min(0.0)
    c = int(rf.numel())
    k20 = max(1, int(round(0.20 * c)))
    tot_sq = float(sq.sum().item())
    top_sq = float(torch.topk(sq, k=k20).values.sum().item()) if tot_sq > 0.0 else 0.0
    tot_r = float(rf.sum().item())
    top_r = float(torch.topk(rf, k=k20).values.sum().item()) if tot_r > 0.0 else 0.0

    # Standard Gini coefficient on per-channel residual energy ||B_lo[c]||_F^2.
    if tot_sq > 0.0 and c > 1:
        s_sorted = torch.sort(sq).values
        idx = torch.arange(1, c + 1, dtype=torch.float32)
        gini = float(((2.0 * idx - c - 1.0) * s_sorted).sum().item() / (c * tot_sq))
    else:
        gini = 0.0

    r_min = float(rf.min().item()) if c else 0.0
    r_max = float(rf.max().item()) if c else 0.0
    r_med = float(torch.median(rf).item()) if c else 0.0
    return {
        "channels": c,
        "rho_B_min": round(r_min, 6),
        "rho_B_med": round(r_med, 6),
        "rho_B_max": round(r_max, 6),
        "rho_B_max_over_min": round(r_max / max(r_min, 1e-12), 4) if r_min > 0.0 else None,
        "top20_energy_share": round(top_sq / max(tot_sq, 1e-12), 4),
        "top20_rho_share": round(top_r / max(tot_r, 1e-12), 4),
        "gini_energy": round(gini, 4),
    }


@torch.no_grad()
def measure_trimul_channel_lorenz(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool = True,
    width: int = 1,
    backend: str = "torch",
    contraction: str = "triton",
    fast_variance: bool = False,
) -> dict[str, Any]:
    """Measure Stage-1 per-channel ``rho_B(c) = ||B_lo[c]||_F / ||B_hi[c]||_F`` on 128 TriMul channels."""
    n, _, c = act.shape
    mask_t = pair_mask.to(act.dtype)
    if backend == "torch":
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        b = p.reshape(c, 2, n, n)[:, 1].contiguous()
    else:
        stages = TriangleMultiplicationStages(w, act, contraction=contraction, fast_variance=fast_variance, backend=backend)
        b = stages.new_operand(n, act.device)
        if b.is_contiguous():
            stages.operand(act, mask_t, out=b.view(c, n * n))
        else:
            share = stages.operand(act, mask_t)
            b.copy_(share.view(c, n, n))
            del share

    axis_k = 2 if outgoing else 1
    view = b if axis_k == 2 else b.transpose(1, 2)
    idx = torch.arange(n, device=b.device)
    m_diag = ((idx[:, None] - idx[None, :]).abs() <= int(width)).unsqueeze(0)
    m_ok = (pair_mask > 0.5) if axis_k == 2 else (pair_mask.transpose(0, 1) > 0.5)
    off_valid = (~m_diag) & m_ok.unsqueeze(0)

    x_off = view.masked_fill(~off_valid, 0.0)
    b_hi, b_lo = gate71.quant_nvfp4_2limb_split(x_off, group_size=16, per_channel=True)
    b_hi_off = b_hi.float().masked_fill(~off_valid, 0.0)
    b_lo_off = b_lo.float().masked_fill(~off_valid, 0.0)
    hi_sq = b_hi_off.square().sum(dim=(1, 2))
    lo_sq = b_lo_off.square().sum(dim=(1, 2))
    rho_b = lo_sq.sqrt() / hi_sq.sqrt().clamp_min(1e-12)
    res = _compute_lorenz_stats(rho_b, lo_sq)
    del b, x_off, b_hi, b_lo, b_hi_off, b_lo_off
    return res


def diag_excised_trimul_gate73(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fmt: str,
    width: int | None = 1,
    channel_top_frac: float = 0.20,
    c_chunk: int = 128,
    band_rows: int | None,
    contraction: str,
    backend: str,
    fast_variance: bool,
    residual: bool = True,
) -> torch.Tensor:
    """Fast ``c_chunk=128`` DiagExcised TriMul supporting ``nvfp4``, ``nvfp4_2limb_3gemm``, and ``nvfp4_l2_channel_top_p``."""
    if fmt not in ("nvfp4", "nvfp4_2limb_3gemm", "nvfp4_l2_channel_top_p"):
        raise ValueError(f"unsupported Gate 73 TriMul format {fmt!r}")

    n, _, c = act.shape
    mask_t = pair_mask.to(act.dtype)
    axis_k = 2 if outgoing else 1
    dev = act.device

    def _split_b_with_l2_channels(b_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize ``b`` into ``b_hi_eff`` and select Top-K channels by Stage-1 off-diag ``rho_B(c)``."""
        view = b_tensor if axis_k == 2 else b_tensor.transpose(1, 2)
        idx = torch.arange(n, device=dev)
        m_diag = (((idx[:, None] - idx[None, :]).abs() <= int(width)).unsqueeze(0)) if width is not None else None
        m_ok = (pair_mask > 0.5) if axis_k == 2 else (pair_mask.transpose(0, 1) > 0.5)
        valid_base = m_ok.unsqueeze(0)

        x_off = view.masked_fill(m_diag, 0.0) if m_diag is not None else view.clone()
        x_off.masked_fill_(~valid_base, 0.0)
        b_hi_off, b_lo_off = gate71.quant_nvfp4_2limb_split(x_off, group_size=16, per_channel=True)

        # Compute off-diagonal per-channel Stage-1 L2 residual ratio rho_B(c) sync-free on device.
        off_mask = ((~m_diag) & valid_base) if m_diag is not None else valid_base
        hi_f = b_hi_off.float().masked_fill(~off_mask, 0.0)
        lo_f = b_lo_off.float().masked_fill(~off_mask, 0.0)
        rho_b = lo_f.square().sum(dim=(1, 2)).sqrt() / hi_f.square().sum(dim=(1, 2)).sqrt().clamp_min(1e-12)
        del hi_f, lo_f

        k_ch = max(1, min(c, int(round(c * float(channel_top_frac)))))
        top_idx = torch.topk(rho_b, k=k_ch, largest=True, sorted=False).indices

        b_hi_hat = torch.where(m_diag, view, b_hi_off.to(view.dtype)) if m_diag is not None else b_hi_off.to(view.dtype)
        b_hi_hat = torch.where(valid_base, b_hi_hat, torch.zeros_like(b_hi_hat))
        view.copy_(b_hi_hat)

        b_lo_clean = b_lo_off.to(view.dtype).masked_fill(~off_mask, 0.0)
        b_lo_sel_view = b_lo_clean[top_idx].contiguous()
        b_lo_sel = b_lo_sel_view if axis_k == 2 else b_lo_sel_view.transpose(1, 2).contiguous()
        b_hi_sel = b_tensor[top_idx].contiguous()
        del x_off, b_hi_off, b_lo_off, b_hi_hat, b_lo_clean
        return b_tensor, b_hi_sel, b_lo_sel, top_idx

    if backend == "torch":
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a = p[:, 0].contiguous()
        b = p[:, 1].contiguous()
        eq = "cik,cjk->cij" if outgoing else "ckj,cki->cij"
        if fmt == "nvfp4":
            gate71.quantize_trimul_operand_nvfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True
            )
            gate71.quantize_trimul_operand_nvfp4_diag_excised(
                b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True
            )
            out = torch.einsum(eq, a, b)
        elif fmt == "nvfp4_2limb_3gemm":
            a_hi, a_lo = gate71.split_trimul_operand_nvfp4_2limb_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True
            )
            b_hi, b_lo = gate71.split_trimul_operand_nvfp4_2limb_diag_excised(
                b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True
            )
            out_f = torch.einsum(eq, a_hi.float(), b_hi.float())
            out_f.add_(torch.einsum(eq, a_hi.float(), b_lo.float()))
            out_f.add_(torch.einsum(eq, a_lo.float(), b_hi.float()))
            out = out_f.to(act.dtype)
            del a_hi, a_lo, b_hi, b_lo, out_f
        else:  # "nvfp4_l2_channel_top_p"
            b, b_hi_sel, b_lo_sel, top_idx = _split_b_with_l2_channels(b)
            a_sel_raw = a[top_idx].clone()
            gate71.quantize_trimul_operand_nvfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True
            )
            a_hi_sel, a_lo_sel = gate71.split_trimul_operand_nvfp4_2limb_diag_excised(
                a_sel_raw, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True
            )
            out_f = torch.einsum(eq, a.float(), b.float())
            out_f[top_idx] = (
                out_f[top_idx]
                + torch.einsum(eq, a_hi_sel.float(), b_lo_sel.float())
                + torch.einsum(eq, a_lo_sel.float(), b_hi_sel.float())
            )
            out = out_f.to(act.dtype)
            del a_sel_raw, a_hi_sel, a_lo_sel, b_hi_sel, b_lo_sel, out_f
        out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(upd) if residual else upd

    band = n if band_rows is None else min(int(band_rows), n)
    stages = TriangleMultiplicationStages(w, act, contraction=contraction, fast_variance=fast_variance, backend=backend)
    b = stages.new_operand(n, dev)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share

    b_lo: torch.Tensor | None = None
    b_hi_sel: torch.Tensor | None = None
    b_lo_sel: torch.Tensor | None = None
    top_idx: torch.Tensor | None = None
    if fmt == "nvfp4":
        gate71.quantize_trimul_operand_nvfp4_diag_excised(
            b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True
        )
    elif fmt == "nvfp4_2limb_3gemm":
        b_lo = stages.new_operand(n, dev)
        b, b_lo = gate71.split_trimul_operand_nvfp4_2limb_diag_excised(
            b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, c_chunk=c_chunk, inplace=True, lo_out=b_lo
        )
    else:
        b, b_hi_sel, b_lo_sel, top_idx = _split_b_with_l2_channels(b)

    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
            pm_rows = pair_mask[r0 : r0 + rb]
        else:
            rows, dest, mask_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
            pm_rows = pair_mask[:, r0 : r0 + rb]
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        if fmt == "nvfp4":
            gate71.quantize_trimul_operand_nvfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, c_chunk=c_chunk, inplace=True
            )
            cij = stages.bmm(a, b.transpose(1, 2)) if outgoing else stages.bmm(b.transpose(1, 2), a)
            del a
        elif fmt == "nvfp4_2limb_3gemm":
            assert b_lo is not None
            a_hi, a_lo = gate71.split_trimul_operand_nvfp4_2limb_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, c_chunk=c_chunk, inplace=True
            )
            if outgoing:
                cij_f = stages.bmm(a_hi, b.transpose(1, 2)).float()
                cij_f.add_(stages.bmm(a_hi, b_lo.transpose(1, 2)).float())
                cij_f.add_(stages.bmm(a_lo, b.transpose(1, 2)).float())
            else:
                cij_f = stages.bmm(b.transpose(1, 2), a_hi).float()
                cij_f.add_(stages.bmm(b.transpose(1, 2), a_lo).float())
                cij_f.add_(stages.bmm(b_lo.transpose(1, 2), a_hi).float())
            cij = cij_f.to(act.dtype)
            del a, a_hi, a_lo, cij_f
        else:
            assert b_hi_sel is not None and b_lo_sel is not None and top_idx is not None
            a_sel_raw = a[top_idx].clone()
            gate71.quantize_trimul_operand_nvfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, c_chunk=c_chunk, inplace=True
            )
            a_hi_sel, a_lo_sel = gate71.split_trimul_operand_nvfp4_2limb_diag_excised(
                a_sel_raw, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, c_chunk=c_chunk, inplace=True
            )
            cij = stages.bmm(a, b.transpose(1, 2)) if outgoing else stages.bmm(b.transpose(1, 2), a)
            if outgoing:
                delta_k = torch.bmm(a_hi_sel, b_lo_sel.transpose(1, 2)).float()
                delta_k.add_(torch.bmm(a_lo_sel, b_hi_sel.transpose(1, 2)).float())
            else:
                delta_k = torch.bmm(b_hi_sel.transpose(1, 2), a_lo_sel).float()
                delta_k.add_(torch.bmm(b_lo_sel.transpose(1, 2), a_hi_sel).float())
            cij[top_idx] = (cij[top_idx].float() + delta_k).to(cij.dtype)
            del a, a_sel_raw, a_hi_sel, a_lo_sel, delta_k
        stages._epilogue(cij, rows, dest, residual)
        del cij
    del b, b_lo, b_hi_sel, b_lo_sel, top_idx
    return out


# ------------------------------------------------------------------ Fast Triton + PyTorch P3-B Unified TriAttn


@lru_cache(maxsize=1)
def _get_triton_p3_diag_attn_kernel():
    import triton
    import triton.language as tl

    log2_e_c = tl.constexpr(kconst.LOG2_E)
    ln2_c = tl.constexpr(math.log(2.0))

    @triton.jit(do_not_specialize=["B", "G", "ROW_START"])
    def _flash_fwd_diag_excised_p3_bg(
        Q, Q_LO, K, K_LO, V, BIAS, MASK, C_J, MU_V, OUT, LSE,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        sbb, sbh, sbq, sbk,
        smb, smk,
        scb, sch, sct,
        sub, suh, sud,
        sob, soh, sot, sod,
        slb, slh, slt,
        H, TQ, TK, scale, B, G, ROW_START,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        N_P_GROUPS: tl.constexpr, M_P_GROUPS: tl.constexpr,
        W: tl.constexpr, HAS_MASK: tl.constexpr, EVEN_K: tl.constexpr,
        HAS_K_LO: tl.constexpr, HAS_Q_LO: tl.constexpr, QUANT_P_NVFP4: tl.constexpr,
        HAS_CJ: tl.constexpr, HAS_MUV: tl.constexpr,
    ):
        """Fused FlashAttention-2 bulk pass with optional K64 2-limb QK^T, Sage3 NVFP4 P, SmoothK/V."""
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        per_head = B * nq
        h = (pid // per_head).to(tl.int64)
        rem = pid - (pid // per_head) * per_head
        per_group = G * nq
        gi = rem // per_group
        g0 = gi * G
        gs = tl.minimum(B - g0, G)
        rem = rem - gi * per_group
        pid_q = rem // gs
        b = (g0 + rem % gs).to(tl.int64)
        row_idx = ROW_START.to(tl.int64) + b

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        q_valid = offs_q < TQ
        d_valid = (offs_d < D) | (D == BLOCK_D)

        q_ptrs = b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd
        q = tl.load(Q + q_ptrs, mask=q_valid[:, None] & d_valid[None, :], other=0.0)
        if HAS_Q_LO:
            q_lo = tl.load(Q_LO + q_ptrs, mask=q_valid[:, None] & d_valid[None, :], other=0.0)

        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
        qk_scale = scale * log2_e_c

        for start in range(0, TK, BLOCK_K):
            offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_valid = (offs_k < TK) | EVEN_K
            k_ptrs = b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd
            k = tl.load(K + k_ptrs, mask=k_valid[:, None] & d_valid[None, :], other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            if HAS_K_LO:
                k_lo = tl.load(K_LO + k_ptrs, mask=k_valid[:, None] & d_valid[None, :], other=0.0)
                s += tl.dot(q, tl.trans(k_lo)) * qk_scale
            if HAS_Q_LO:
                s += tl.dot(q_lo, tl.trans(k)) * qk_scale

            s += (
                tl.load(
                    BIAS + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                    mask=q_valid[:, None] & k_valid[None, :],
                    other=0.0,
                ).to(tl.float32)
                * log2_e_c
            )
            is_sal = (tl.abs(offs_q[:, None] - offs_k[None, :]) <= W) | (tl.abs(row_idx - offs_k[None, :]) <= W)
            bg_ok = k_valid[None, :] & (~is_sal)
            if HAS_MASK:
                keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
                bg_ok = bg_ok & keep[None, :]
            s = tl.where(bg_ok, s, float("-inf"))

            tile_max = tl.max(s, 1)
            m_new = tl.maximum(m_i, tile_max)
            m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
            p = tl.where(bg_ok, tl.exp2(s - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i > -1.0e30, tl.exp2(m_i - m_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)

            v = tl.load(
                V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if QUANT_P_NVFP4:
                # Register-only 2D Sage3 NVFP4 quantization of p [BLOCK_Q, BLOCK_K=64] in 1x16 groups.
                p_rmax = tl.max(p, 1)
                g_p = tl.maximum(tl.div_rn(p_rmax, tl.full((), 2688.0, tl.float32)), 1e-30)
                g_p_2d = tl.reshape(tl.broadcast_to(g_p[:, None], (BLOCK_Q, N_P_GROUPS)), (M_P_GROUPS,))
                rm_2d = tl.reshape(tl.broadcast_to(p_rmax[:, None], (BLOCK_Q, N_P_GROUPS)), (M_P_GROUPS,))
                p_2d = tl.reshape(p, (M_P_GROUPS, 16))
                amax_g = tl.max(p_2d, 1)
                s_id = tl.minimum(tl.div_rn(amax_g, tl.full((), 6.0, tl.float32) * g_p_2d), 448.0)
                s_e4 = tl.maximum(s_id.to(tl.float8e4nv).to(tl.float32), 0.001953125)
                s_eff = tl.where(amax_g > 0.0, s_e4 * g_p_2d, 1.0)
                pn = tl.div_rn(p_2d, s_eff[:, None])
                pq = tl.full([M_P_GROUPS, 16], 6.0, tl.float32)
                pq = tl.where(pn <= 5.0, 4.0, pq)
                pq = tl.where(pn < 3.5, 3.0, pq)
                pq = tl.where(pn <= 2.5, 2.0, pq)
                pq = tl.where(pn < 1.75, 1.5, pq)
                pq = tl.where(pn <= 1.25, 1.0, pq)
                pq = tl.where(pn < 0.75, 0.5, pq)
                pq = tl.where(pn <= 0.25, 0.0, pq)
                dec_2d = tl.where(((amax_g > 0.0) & (rm_2d > 0.0))[:, None], pq * s_eff[:, None], 0.0)
                p_use = tl.reshape(dec_2d, (BLOCK_Q, BLOCK_K))
                acc = acc * alpha[:, None] + tl.dot(p_use.to(v.dtype), v)
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        has_bg = (l_i > 0.0) & (m_i > -1.0e30)
        l_safe = tl.where(has_bg, l_i, 1.0)
        out_val = tl.where(has_bg[:, None], acc / l_safe[:, None], 0.0)
        if HAS_MUV:
            mu_v = tl.load(MU_V + b * sub + h * suh + offs_d * sud, mask=d_valid, other=0.0).to(tl.float32)
            out_val = tl.where(has_bg[:, None], out_val + mu_v[None, :], 0.0)
        lse_val = tl.where(has_bg, m_i * ln2_c + tl.log(l_safe), float("-inf"))
        if HAS_CJ:
            c_j = tl.load(C_J + b * scb + h * sch + offs_q * sct, mask=q_valid, other=0.0).to(tl.float32)
            lse_val = tl.where(has_bg, lse_val + c_j, float("-inf"))

        tl.store(
            OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
            out_val.to(OUT.dtype.element_ty),
            mask=q_valid[:, None] & d_valid[None, :],
        )
        tl.store(LSE + b * slb + h * slh + offs_q * slt, lse_val, mask=q_valid)

    return triton, _flash_fwd_diag_excised_p3_bg


def _launch_triton_p3_bg(
    q_hi: torch.Tensor,
    k_hi: torch.Tensor,
    v_hi: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_band: torch.Tensor,
    *,
    row_start: int,
    width: int,
    q_lo: torch.Tensor | None = None,
    k_lo: torch.Tensor | None = None,
    quant_p_nvfp4: bool = True,
    smoothk_c_j: torch.Tensor | None = None,
    smoothv_mu_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    triton, kernel = _get_triton_p3_diag_attn_kernel()
    band, heads, n, dim = q_hi.shape
    scale = dim**-0.5
    q_c = q_hi.contiguous()
    k_c = k_hi.contiguous()
    v_c = v_hi.contiguous()
    ql_c = q_lo.contiguous() if q_lo is not None else q_c
    kl_c = k_lo.contiguous() if k_lo is not None else k_c
    b_exp = bias_eff[None].expand(band, heads, n, n)
    km_u8 = key_mask_band.to(torch.bool).contiguous().view(torch.uint8)
    cj_c = smoothk_c_j.squeeze(-1).float().contiguous() if smoothk_c_j is not None else torch.zeros((band, heads, n), device=q_hi.device, dtype=torch.float32)
    mv_c = smoothv_mu_v.squeeze(-2).float().contiguous() if smoothv_mu_v is not None else torch.zeros((band, heads, dim), device=q_hi.device, dtype=torch.float32)

    out_bg = torch.empty((band, heads, n, dim), device=q_hi.device, dtype=torch.float32)
    lse_bg = torch.empty((band, heads, n), device=q_hi.device, dtype=torch.float32)
    block_q, block_k = 64, 64
    block_d = 1 << (dim - 1).bit_length()
    group = max(1, min(band, int(kconst.TRIANGLE_ATTENTION_BATCH_GROUP or 8)))
    grid = (heads * band * triton.cdiv(n, block_q),)
    kernel[grid](
        q_c, ql_c, k_c, kl_c, v_c, b_exp, km_u8, cj_c, mv_c, out_bg, lse_bg,
        *q_c.stride(),
        *k_c.stride(),
        *v_c.stride(),
        *b_exp.stride(),
        *km_u8.stride(),
        *cj_c.stride(),
        *mv_c.stride(),
        *out_bg.stride(),
        *lse_bg.stride(),
        heads, n, n, scale, band, group, int(row_start),
        D=dim, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_K=block_k,
        N_P_GROUPS=(block_k // 16), M_P_GROUPS=(block_q * (block_k // 16)),
        W=int(width), HAS_MASK=True, EVEN_K=(n % block_k == 0),
        HAS_K_LO=(k_lo is not None), HAS_Q_LO=(q_lo is not None),
        QUANT_P_NVFP4=bool(quant_p_nvfp4),
        HAS_CJ=(smoothk_c_j is not None), HAS_MUV=(smoothv_mu_v is not None),
        num_warps=4, num_stages=2,
    )
    return out_bg, lse_bg


def _ensure_triton_p3_attn_verified(device: torch.device) -> bool:
    """Mandatory first-use CUDA parity check for ``_flash_fwd_diag_excised_p3_bg`` vs PyTorch reference."""
    if device.type != "cuda" or not gate71._triton_fp4_available():
        return False
    key = str(device)
    if key in _TRITON_P3_ATTN_VERIFIED_DEVICES:
        return True

    gen = torch.Generator(device="cpu").manual_seed(73)
    band, h, n, d = 2, 4, 64, 32
    q = torch.randn((band, h, n, d), generator=gen, dtype=torch.bfloat16).to(device)
    k = torch.randn((band, h, n, d), generator=gen, dtype=torch.bfloat16).to(device)
    k_lo = (0.1 * torch.randn((band, h, n, d), generator=gen, dtype=torch.bfloat16)).to(device)
    v = torch.randn((band, h, n, d), generator=gen, dtype=torch.bfloat16).to(device)
    bias = torch.randn((h, n, n), generator=gen, dtype=torch.bfloat16).to(device)
    km = torch.ones((band, n), device=device, dtype=torch.bool)
    km[:, -5:] = False
    cj = torch.randn((band, h, n, 1), generator=gen, dtype=torch.float32).to(device) * 0.2
    mv = torch.randn((band, h, 1, d), generator=gen, dtype=torch.float32).to(device) * 0.5
    row_pos = torch.arange(0, band, device=device, dtype=torch.long)

    # Verify exact-P K64 + SmoothK/V path against PyTorch reference.
    o_bg_t, lse_bg_t = _launch_triton_p3_bg(
        q, k, v, bias, km, row_start=0, width=4, k_lo=k_lo, quant_p_nvfp4=False, smoothk_c_j=cj, smoothv_mu_v=mv
    )
    out_t = gate70._merge_salient_band_lse(q, k, v, bias, km, o_bg_t, lse_bg_t, row_start=0, width=4)
    out_ref = diag_excised_triattn_p2_lse(
        q, k, v, bias, q_hi=q, k_hi=k, v_hi=v, k_lo=k_lo, row_pos=row_pos, width=4, key_mask_sub=km,
        qk_mode="k64_k2limb", p_mode="exact", excise_q_self=False, smoothk_c_j=cj, smoothv_mu_v=mv,
    )
    err = float((out_t - out_ref).abs().max().item())
    if not math.isfinite(err) or err > 2e-2:
        raise RuntimeError(f"Gate 73 Triton P3 TriAttn parity check failed on {device}: max_abs_err={err}")

    # Also verify Sage3 NVFP4 P + Q_LO path numerically on single-tile N=64 against PyTorch reference.
    q_lo = (0.1 * torch.randn((band, h, n, d), generator=gen, dtype=torch.bfloat16)).to(device)
    o_bg_p, lse_bg_p = _launch_triton_p3_bg(
        q, k, v, bias, km, row_start=0, width=4, q_lo=q_lo, quant_p_nvfp4=True, smoothk_c_j=cj, smoothv_mu_v=mv
    )
    out_p = gate70._merge_salient_band_lse(q, k, v, bias, km, o_bg_p, lse_bg_p, row_start=0, width=4)
    out_p_ref = diag_excised_triattn_p2_lse(
        q, k, v, bias, q_hi=q, k_hi=k, v_hi=v, q_lo=q_lo, row_pos=row_pos, width=4, key_mask_sub=km,
        qk_mode="k64_q2limb", p_mode="nvfp4_1limb", excise_q_self=False, smoothk_c_j=cj, smoothv_mu_v=mv,
    )
    err_p = float((out_p - out_p_ref).abs().max().item())
    if not math.isfinite(err_p) or err_p > 5e-2:
        raise RuntimeError(f"Gate 73 Triton P3 TriAttn NVFP4-P parity check failed on {device}: max_abs_err={err_p}")

    # Multi-tile EVEN_K=False check (N=96, row_start=17, with one all-masked row) for BOTH exact-P & k_lo+NVFP4-P.
    b2, n2, r0_2 = 3, 96, 17
    q2 = torch.randn((b2, h, n2, d), generator=gen, dtype=torch.bfloat16).to(device)
    k2 = torch.randn((b2, h, n2, d), generator=gen, dtype=torch.bfloat16).to(device)
    k2_lo = (0.1 * torch.randn((b2, h, n2, d), generator=gen, dtype=torch.bfloat16)).to(device)
    v2 = torch.randn((b2, h, n2, d), generator=gen, dtype=torch.bfloat16).to(device)
    bias2 = torch.randn((h, n2, n2), generator=gen, dtype=torch.bfloat16).to(device)
    km2 = torch.ones((b2, n2), device=device, dtype=torch.bool)
    km2[:, -7:] = False
    km2[2, :] = False  # all-masked row must stay exact finite 0.0
    cj2 = torch.randn((b2, h, n2, 1), generator=gen, dtype=torch.float32).to(device) * 0.2
    mv2 = torch.randn((b2, h, 1, d), generator=gen, dtype=torch.float32).to(device) * 0.5
    rp2 = torch.arange(r0_2, r0_2 + b2, device=device, dtype=torch.long)

    o_bg_2e, lse_bg_2e = _launch_triton_p3_bg(
        q2, k2, v2, bias2, km2, row_start=r0_2, width=4, k_lo=k2_lo, quant_p_nvfp4=False, smoothk_c_j=cj2, smoothv_mu_v=mv2
    )
    out_2e = gate70._merge_salient_band_lse(q2, k2, v2, bias2, km2, o_bg_2e, lse_bg_2e, row_start=r0_2, width=4)
    out_2e_ref = diag_excised_triattn_p2_lse(
        q2, k2, v2, bias2, q_hi=q2, k_hi=k2, v_hi=v2, k_lo=k2_lo, row_pos=rp2, width=4, key_mask_sub=km2,
        qk_mode="k64_k2limb", p_mode="exact", excise_q_self=False, smoothk_c_j=cj2, smoothv_mu_v=mv2,
    )
    err_2e = float((out_2e - out_2e_ref).abs().max().item())
    if not math.isfinite(err_2e) or err_2e > 2e-2 or float(out_2e[2].abs().max().item()) != 0.0:
        raise RuntimeError(
            f"Gate 73 Triton P3 multi-tile N=96 exact-P parity failed on {device}: err={err_2e}, masked={out_2e[2].abs().max().item()}"
        )

    o_bg_2p, lse_bg_2p = _launch_triton_p3_bg(
        q2, k2, v2, bias2, km2, row_start=r0_2, width=4, k_lo=k2_lo, quant_p_nvfp4=True, smoothk_c_j=cj2, smoothv_mu_v=mv2
    )
    out_2p = gate70._merge_salient_band_lse(q2, k2, v2, bias2, km2, o_bg_2p, lse_bg_2p, row_start=r0_2, width=4)
    out_2p_ref = diag_excised_triattn_p2_lse(
        q2, k2, v2, bias2, q_hi=q2, k_hi=k2, v_hi=v2, k_lo=k2_lo, row_pos=rp2, width=4, key_mask_sub=km2,
        qk_mode="k64_k2limb", p_mode="nvfp4_1limb", excise_q_self=False, smoothk_c_j=cj2, smoothv_mu_v=mv2,
    )
    err_2p = float((out_2p - out_2p_ref).abs().max().item())
    if not math.isfinite(err_2p) or err_2p > 1.5e-1 or float(out_2p[2].abs().max().item()) != 0.0:
        raise RuntimeError(
            f"Gate 73 Triton P3 multi-tile N=96 k_lo+NVFP4-P parity failed on {device}: err={err_2p}, masked={out_2p[2].abs().max().item()}"
        )
    _TRITON_P3_ATTN_VERIFIED_DEVICES.add(key)
    return True


def _overwrite_qself_exact_band(
    out_f: torch.Tensor,
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_band: torch.Tensor,
    *,
    row_start: int,
    width: int,
) -> torch.Tensor:
    """Overwrite ``|i - j| <= w`` query positions in ``out_f [B, H, N, D]`` with exact FP32 attention."""
    band, _, n, d = q_ex.shape
    dev = q_ex.device
    scale = d**-0.5
    row_pos = torch.arange(row_start, row_start + band, device=dev, dtype=torch.long)
    offsets = torch.arange(-int(width), int(width) + 1, device=dev, dtype=torch.long)
    q_raw = row_pos[:, None] + offsets[None, :]  # [B, M_q]
    q_inb = (q_raw >= 0) & (q_raw < n)
    q_idx = q_raw.clamp(0, n - 1)
    b_loc = torch.arange(band, device=dev)

    qf = q_ex.float()
    kf = k_ex.float()
    vf = v_ex.float()
    q_sel = qf.permute(0, 2, 1, 3)[b_loc[:, None], q_idx].permute(0, 2, 1, 3)  # [B, H, M_q, D]
    b_sel = bias_eff.float()[:, q_idx, :].permute(1, 0, 2, 3)  # [B, H, M_q, N]
    s_self = torch.einsum("bhqd,bhkd->bhqk", q_sel, kf) * scale + b_sel
    km = key_mask_band[:, None, None, :].bool()
    s_self = s_self.masked_fill(~km, float("-inf"))
    has_k = km.any(dim=-1, keepdim=True)
    lse_self = torch.where(
        has_k, torch.logsumexp(s_self, dim=-1, keepdim=True), torch.full_like(s_self[..., :1], float("-inf"))
    )
    p_self = torch.where(
        has_k,
        torch.exp(s_self - torch.where(has_k, lse_self, torch.zeros_like(lse_self))),
        torch.zeros_like(s_self),
    )
    o_self = torch.einsum("bhqk,bhkd->bhqd", p_self, vf)
    return _scatter_qself_inplace(out_f, o_self, q_idx, q_inb)


def diag_excised_triattn_p3_band(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_band: torch.Tensor,
    *,
    row_start: int,
    mode: str,
    width: int = 4,
    backend: str = "torch",
    r32_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run one band ``[B, H, N, D]`` of Gate 73 P3-B unified TriAttn (fast Triton on CUDA, exact PyTorch on CPU)."""
    if mode in ("nvfp4", "nvfp4_2limb"):
        return gate71.diag_excised_triattn_band_gate71(
            q_ex, k_ex, v_ex, bias_eff, key_mask_band,
            row_start=row_start, fmt=mode, r32_qk=False, width=width, mask_mode="where", backend=backend,
        )
    if mode not in P2_ONE_MMA_CANDIDATES:
        raise ValueError(f"unsupported P3 unified TriAttn mode {mode!r}")

    band, heads, n, dim = q_ex.shape
    dtype = q_ex.dtype
    dev = q_ex.device
    row_pos = torch.arange(row_start, row_start + band, device=dev, dtype=torch.long)
    col_idx = torch.arange(n, device=dev, dtype=torch.long)
    ik_off = (row_pos[:, None] - col_idx[None, :]).abs() > int(width)
    km_bool = key_mask_band.to(torch.bool)
    valid_kv = (ik_off & km_bool)[:, None, :, None]
    valid_q = ik_off[:, None, :, None]

    ckey = (str(dev), int(dim))
    r32 = r32_cache.get(ckey) if r32_cache is not None else None
    if r32 is None:
        r32 = randomized_hadamard(dim, seed=0, device=dev)
        if r32_cache is not None:
            r32_cache[ckey] = r32

    qf, kf, vf = q_ex.float(), k_ex.float(), v_ex.float()
    mu_k, mu_v = compute_smooth_kv_stats(kf, vf, valid_kv)
    v_sm = vf - mu_v
    v_hi = quant_nvfp4_per_rh(v_sm, valid=valid_kv, four_over_six=True)

    q_lo: torch.Tensor | None = None
    k_lo: torch.Tensor | None = None
    c_j: torch.Tensor | None = None
    qk_mode = "1limb"

    if mode == "de_hybrid_fp8qk_nvfp4pv_w4":
        qr = apply_channel_rotation(qf, r32, inverse=False)
        kr = apply_channel_rotation(kf, r32, inverse=False)
        q_hi = quant_fp8_fp32scale_last(qr)
        k_hi = quant_fp8_fp32scale_last(kr)
    else:
        c_j = compute_smoothk_logit_shift(qf, mu_k)
        qr = apply_channel_rotation(qf, r32, inverse=False)
        kr_sm = apply_channel_rotation(kf - mu_k, r32, inverse=False)
        if mode == "de_k64pack_k2limb_pnvfp4_w4":
            q_hi = quant_nvfp4_per_rh(qr, valid=valid_q, four_over_six=True)
            k_hi, k_lo = quant_nvfp4_per_rh_2limb_split(kr_sm, valid=valid_kv, four_over_six=True)
            qk_mode = "k64_k2limb"
        elif mode == "de_k64pack_q2limb_pnvfp4_w4":
            q_hi, q_lo = quant_nvfp4_per_rh_2limb_split(qr, valid=valid_q, four_over_six=True)
            k_hi = quant_nvfp4_per_rh(kr_sm, valid=valid_kv, four_over_six=True)
            qk_mode = "k64_q2limb"
        else:  # "de_sage3_qkvp_1limb_w4"
            q_hi = quant_nvfp4_per_rh(qr, valid=valid_q, four_over_six=True)
            k_hi = quant_nvfp4_per_rh(kr_sm, valid=valid_kv, four_over_six=True)
            qk_mode = "1limb"

    if backend == "triton" and _ensure_triton_p3_attn_verified(dev):
        o_bg, lse_bg = _launch_triton_p3_bg(
            q_hi.to(dtype),
            k_hi.to(dtype),
            v_hi.to(dtype),
            bias_eff,
            km_bool,
            row_start=row_start,
            width=int(width),
            q_lo=q_lo.to(dtype) if q_lo is not None else None,
            k_lo=k_lo.to(dtype) if k_lo is not None else None,
            quant_p_nvfp4=True,
            smoothk_c_j=c_j,
            smoothv_mu_v=mu_v,
        )
        out_f = gate70._merge_salient_band_lse(
            q_ex, k_ex, v_ex, bias_eff, km_bool, o_bg, lse_bg, row_start=row_start, width=int(width)
        )
        _overwrite_qself_exact_band(out_f, q_ex, k_ex, v_ex, bias_eff, km_bool, row_start=row_start, width=int(width))
        del o_bg, lse_bg
        return out_f.to(dtype)

    out_f = diag_excised_triattn_p2_lse(
        qf, kf, vf, bias_eff,
        q_hi=q_hi, k_hi=k_hi, v_hi=v_hi, q_lo=q_lo, k_lo=k_lo, row_pos=row_pos,
        width=int(width), key_mask_sub=km_bool, qk_mode=qk_mode, v_mode="1limb", p_mode="nvfp4_1limb",
        excise_q_self=True, smoothk_c_j=c_j, smoothv_mu_v=mu_v,
    )
    return out_f.to(dtype)


def diag_excised_triattn_p3_unified(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    mode: str,
    width: int = 4,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    r32_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Drop-in ``TriangleAttention`` for Gate 73 P3 arms updating ``act`` in place."""
    if mode in ("nvfp4", "nvfp4_2limb"):
        return gate71.diag_excised_triattn_gate71(
            act, pair_mask, w, transpose=transpose, fmt=mode, r32_qk=False, width=width,
            band_rows=band_rows, backend=backend, fast_variance=fast_variance,
            key_mask_swapped=key_mask_swapped, bias_from_untransposed=bias_from_untransposed,
            mask_mode=mask_mode, r32_cache=r32_cache,
        )

    n = int(act.shape[0])
    attn = TriangleAttentionBands(
        pair_mask, w, dtype=act.dtype, backend=backend, fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped, bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

    km_bool = pair_mask.transpose(0, 1).to(torch.bool) if key_mask_swapped else pair_mask.to(torch.bool)
    if transpose and not key_mask_swapped:
        km_bool = km_bool.transpose(0, 1)
    km_bool = km_bool.contiguous()
    heads, dim, hd = attn.heads, attn.dim, attn.hd

    def by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
        proj = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out_bh = diag_excised_triattn_p3_band(
            by_head(q), by_head(k), by_head(v), bias_eff, km_bool[r0 : r0 + band],
            row_start=r0, mode=mode, width=width, backend=backend, r32_cache=r32_cache,
        )
        out_band = (
            out_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
            if transpose
            else out_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        ).contiguous()
        gated_projection(out_band, gate, attn.w_out, residual=rows, out=rows, backend=backend)
        del proj, q, k, v, gate, out_bh, out_band
    del bias, bias_eff
    return act


@dataclass(frozen=True)
class Gate73P3Arm:
    name: str
    mode: str = "control_bf16"  # control_bf16 | block_adaptive | l2_channel_unified
    block_policy: str | None = None
    p_star: float = 0.0
    channel_top_frac: float = 0.20
    triattn_mode: str = "de_hybrid_fp8qk_nvfp4pv_w4"
    sublayer_z_fmt: str | None = None
    seed: int = 1


def build_p3b_arm(
    arm_name: str,
    *,
    p3_policy: str = "l2_residual_block",
    p_star: float = 0.20,
    triattn_mode: str = "de_hybrid_fp8qk_nvfp4pv_w4",
    seed: int = 1,
) -> Gate73P3Arm:
    """Build typed ``Gate73P3Arm`` configuration for a P3-B E2E arm."""
    if arm_name == "control_bf16":
        return Gate73P3Arm("control_bf16", mode="control_bf16")
    if arm_name == "adaptive_winner_p_star":
        return Gate73P3Arm(
            "adaptive_winner_p_star",
            mode="block_adaptive",
            block_policy=p3_policy,
            p_star=float(p_star),
            seed=int(seed),
        )
    if arm_name == "matched_random_p_star":
        return Gate73P3Arm(
            "matched_random_p_star",
            mode="block_adaptive",
            block_policy="random_blocks",
            p_star=float(p_star),
            seed=int(seed),
        )
    if arm_name == "l2_channel_p20_unified":
        return Gate73P3Arm(
            "l2_channel_p20_unified",
            mode="l2_channel_unified",
            channel_top_frac=0.20,
            triattn_mode=triattn_mode,
            sublayer_z_fmt="de0_nvfp4_t16",
            seed=int(seed),
        )
    raise ValueError(f"unsupported P3-B arm {arm_name!r}; expected one of {P3B_ARMS}")


@contextlib.contextmanager
def patch_gate73_trunk(
    arm: Gate73P3Arm,
    counts: dict[str, int],
    *,
    p3_telemetry: dict[str, Any] | None = None,
    fixed_scores: Sequence[float] | None = None,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    c_chunk: int = 128,
):
    """Patch ``src.stacks.gpu`` for Gate 73 P3 arms with guaranteed clean restoration on exit."""
    if arm.mode == "control_bf16":
        yield
        return

    orig_pf = trunk_gpu.pairformer_stack
    orig_pu = trunk_gpu.pair_updates
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention

    state: dict[str, Any] = {
        "in_main": False,
        "pass_idx": -1,
        "block_idx": -1,
        "selected_set": set(),
        "prev_pass_scores": list(fixed_scores) if fixed_scores is not None else None,
        "selected_by_pass": [],
        "total_blocks_run": 0,
        "two_limb_blocks_run": 0,
    }
    r32_cache: dict[tuple[str, int], torch.Tensor] = {}

    def patched_tm(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if state["in_main"] and int(act.shape[-1]) == C_PAIR:
            if arm.mode == "block_adaptive":
                use_2l = state["block_idx"] in state["selected_set"]
                tm_fmt = "nvfp4_2limb_3gemm" if use_2l else "nvfp4"
                counts["trimul_2limb_calls" if use_2l else "trimul_1limb_calls"] = (
                    counts.get("trimul_2limb_calls" if use_2l else "trimul_1limb_calls", 0) + 1
                )
            else:
                tm_fmt = "nvfp4_l2_channel_top_p"
                counts["trimul_l2_channel_calls"] = counts.get("trimul_l2_channel_calls", 0) + 1
            counts["trimul_diag_calls"] = counts.get("trimul_diag_calls", 0) + 1
            return diag_excised_trimul_gate73(
                act, pair_mask, w, outgoing=outgoing, fmt=tm_fmt, width=1,
                channel_top_frac=arm.channel_top_frac, c_chunk=c_chunk,
                band_rows=policy.trimul_band_rows, contraction=policy.trimul_contraction,
                backend=policy.backend, fast_variance=conventions.triangle_multiplication_fast_variance,
                residual=True,
            )
        counts["trimul_passthrough"] = counts.get("trimul_passthrough", 0) + 1
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def patched_ta(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        dim = int(w.q.shape[1]) // int(w.num_heads)
        if state["in_main"] and dim == 32:
            if arm.mode == "block_adaptive":
                use_2l = state["block_idx"] in state["selected_set"]
                ta_mode = "nvfp4_2limb" if use_2l else "nvfp4"
                counts["triattn_2limb_calls" if use_2l else "triattn_1limb_calls"] = (
                    counts.get("triattn_2limb_calls" if use_2l else "triattn_1limb_calls", 0) + 1
                )
            else:
                ta_mode = arm.triattn_mode
                counts["triattn_unified_calls"] = counts.get("triattn_unified_calls", 0) + 1
            counts["triattn_diag_calls"] = counts.get("triattn_diag_calls", 0) + 1
            return diag_excised_triattn_p3_unified(
                act, pair_mask, w, transpose=transpose, mode=ta_mode, width=4,
                band_rows=policy.band_rows, backend=policy.backend, r32_cache=r32_cache,
                **conventions.triangle_attention(),
            )
        counts["triattn_passthrough"] = counts.get("triattn_passthrough", 0) + 1
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    def patched_pu(w, act, pair_mask, policy: FastPolicy, conventions) -> None:
        if not (state["in_main"] and arm.sublayer_z_fmt is not None):
            orig_pu(w, act, pair_mask, policy, conventions)
            return
        z_fmt = arm.sublayer_z_fmt
        use_tr = policy.backend == "triton"
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_outgoing, act, pair_mask, outgoing=True, policy=policy, conventions=conventions
        )
        quantize_storage_arm_inplace(act, pair_mask, arm_name=z_fmt, chunk_rows=chunk_rows, use_triton=use_tr)
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_incoming, act, pair_mask, outgoing=False, policy=policy, conventions=conventions
        )
        quantize_storage_arm_inplace(act, pair_mask, arm_name=z_fmt, chunk_rows=chunk_rows, use_triton=use_tr)
        trunk_gpu.triangle_attention(
            w.triangle_attention_starting, act, pair_mask, transpose=False, policy=policy, conventions=conventions
        )
        quantize_storage_arm_inplace(act, pair_mask, arm_name=z_fmt, chunk_rows=chunk_rows, use_triton=use_tr)
        trunk_gpu.triangle_attention(
            w.triangle_attention_ending, act, pair_mask, transpose=True, policy=policy, conventions=conventions
        )
        quantize_storage_arm_inplace(act, pair_mask, arm_name=z_fmt, chunk_rows=chunk_rows, use_triton=use_tr)
        trunk_gpu.transition(w.pair_transition, act, policy, conventions)
        quantize_storage_arm_inplace(act, pair_mask, arm_name=z_fmt, chunk_rows=chunk_rows, use_triton=use_tr)
        counts["sublayer_z_quant_calls"] = counts.get("sublayer_z_quant_calls", 0) + 5

    @torch.no_grad()
    def wrapped_pf(
        blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace: bool = False, extra_logit_bias=None
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        state["pass_idx"] += 1
        n_b = len(blocks)
        need_live_oracle = arm.mode == "block_adaptive" and arm.block_policy in ("l2_residual_block", "linf_g_ratio_block")
        if arm.mode == "block_adaptive":
            assert arm.block_policy is not None
            sel = select_block_indices(
                arm.block_policy, n_b, arm.p_star, scores=state["prev_pass_scores"], seed=arm.seed
            )
            state["selected_set"] = set(sel)
            state["selected_by_pass"].append({"pass_idx": int(state["pass_idx"]), "selected_blocks": sel})
        else:
            state["selected_set"] = set()

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        if arm.sublayer_z_fmt is not None:
            quantize_storage_arm_inplace(
                act, pair_mask, arm_name=arm.sublayer_z_fmt, chunk_rows=chunk_rows, use_triton=(policy.backend == "triton")
            )
            counts["sublayer_z_quant_calls"] = counts.get("sublayer_z_quant_calls", 0) + 1

        cur_scores: list[float] = []
        state["in_main"] = True
        try:
            for b_idx, blk in enumerate(blocks):
                state["block_idx"] = b_idx
                if need_live_oracle and fixed_scores is None:
                    ost = compute_pair_residual_oracle_stats(act, pair_mask, chunk_rows=chunk_rows)
                    cur_scores.append(
                        ost["rho_l2_z"] if arm.block_policy == "l2_residual_block" else ost["rho_linf_z_med"]
                    )
                if b_idx in state["selected_set"]:
                    state["two_limb_blocks_run"] += 1
                state["total_blocks_run"] += 1
                act, s_act = trunk_gpu._pairformer_iteration(
                    blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
                )
        finally:
            state["in_main"] = False
            state["block_idx"] = -1

        if need_live_oracle and fixed_scores is None and len(cur_scores) == n_b:
            state["prev_pass_scores"] = cur_scores
        counts["pf_calls"] = counts.get("pf_calls", 0) + 1
        counts["pf_blocks"] = counts.get("pf_blocks", 0) + n_b
        return act, s_act

    trunk_gpu.pairformer_stack = wrapped_pf
    if arm.sublayer_z_fmt is not None:
        trunk_gpu.pair_updates = patched_pu
    trunk_gpu.triangle_multiplication = patched_tm
    trunk_gpu.triangle_attention = patched_ta
    try:
        yield
    finally:
        trunk_gpu.pairformer_stack = orig_pf
        trunk_gpu.pair_updates = orig_pu
        trunk_gpu.triangle_multiplication = orig_tm
        trunk_gpu.triangle_attention = orig_ta
        r32_cache.clear()
        if p3_telemetry is not None:
            tot_b = max(int(state["total_blocks_run"]), 1)
            frac_2l = float(state["two_limb_blocks_run"]) / float(tot_b)
            p3_telemetry.update({
                "arm": arm.name,
                "mode": arm.mode,
                "block_policy": arm.block_policy,
                "p_star": arm.p_star,
                "channel_top_frac": arm.channel_top_frac,
                "triattn_mode": arm.triattn_mode if arm.mode == "l2_channel_unified" else None,
                "sublayer_z_fmt": arm.sublayer_z_fmt,
                "total_blocks_run": int(state["total_blocks_run"]),
                "two_limb_blocks_run": int(state["two_limb_blocks_run"]),
                "actual_two_limb_block_frac": round(frac_2l, 4),
                "selected_by_pass": list(state["selected_by_pass"]),
            })


@torch.no_grad()
def run_p3a_model(
    model_name: str,
    case_spec: Any,
    *,
    device: torch.device,
    backend: str,
    weights_path: Path | None,
    seed: int = 1,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict[str, Any]:
    """Run P3-A on ``2k_30gd``: full 528/256-block clean telemetry + single-pass Q3 ``p``-sweep."""
    t0 = time.perf_counter()
    params, config, batch, n_tokens, af3_model, af3_gathers, b2_prec = _load_target_model_and_batch(
        model_name, case_spec, device=device, backend=backend, weights_path=weights_path, seed=seed
    )
    recycles = DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES
    asym_full = batch["asym_id"].reshape(-1).detach().cpu() if "asym_id" in batch else None

    params_ref = [params]
    af3_ref = [af3_model]

    def _contact_fn(pair_t: torch.Tensor, seq_mask_t: torch.Tensor | None, v_idx: torch.Tensor) -> torch.Tensor:
        if model_name == "af3":
            af3_m = af3_ref[0]
            assert af3_m is not None
            sm = seq_mask_t if seq_mask_t is not None else pair_t.new_ones(pair_t.shape[0])
            dg = af3_heads.distogram_head(af3_m.distogram_scope, pair_t, sm, band_rows=64)
            return dg["contact_probs"][v_idx][:, v_idx].detach().cpu().float()
        cm = _boltz2_contact_mass(params_ref[0], pair_t, band_rows=64)
        return cm[v_idx][:, v_idx].detach().cpu().float()

    orig_pf = trunk_gpu.pairformer_stack
    telemetry_rows: list[dict[str, Any]] = []
    channel_lorenz_rows: list[dict[str, Any]] = []
    pass1_capture: dict[str, Any] = {"pass_idx": -1}

    @torch.no_grad()
    def _telemetry_pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        pass1_capture["pass_idx"] += 1
        p_idx = int(pass1_capture["pass_idx"])
        n = int(pair.shape[0])
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        v_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)
        pm_bool = pair_mask > 0.5
        sampled = _sampled_blocks(len(blocks))

        if p_idx == 1:
            n_v = int(v_idx.numel())
            asym_v = asym_full[v_idx.cpu()] if (asym_full is not None and int(asym_full.numel()) >= n) else torch.zeros(n_v, dtype=torch.long)
            c_idx, _ = build_chain_info(asym_v)
            pass1_capture["pair_in_cpu"] = pair.detach().cpu().clone()
            pass1_capture["single_in_cpu"] = single.detach().cpu().clone() if single is not None else None
            pass1_capture["blocks"] = blocks
            pass1_capture["pair_mask"] = pair_mask
            pass1_capture["seq_mask"] = seq_mask
            pass1_capture["policy"] = policy
            pass1_capture["conventions"] = conventions
            pass1_capture["extra_logit_bias"] = extra_logit_bias
            pass1_capture["v_idx"] = v_idx
            pass1_capture["c_idx"] = c_idx
            pass1_capture["rho_l2_by_block"] = []
            pass1_capture["rho_linf_med_by_block"] = []

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None

        for b_idx, blk in enumerate(blocks):
            ost = compute_pair_residual_oracle_stats(act, pair_mask, chunk_rows=chunk_rows)
            if p_idx == 1:
                pass1_capture["rho_l2_by_block"].append(ost["rho_l2_z"])
                pass1_capture["rho_linf_med_by_block"].append(ost["rho_linf_z_med"])
                if b_idx in sampled:
                    lorenz = measure_trimul_channel_lorenz(
                        act, pair_mask, blk.pair.triangle_multiplication_outgoing,
                        outgoing=True, width=1, backend=policy.backend,
                        contraction=policy.trimul_contraction,
                        fast_variance=conventions.triangle_multiplication_fast_variance,
                    )
                    channel_lorenz_rows.append({"pass_idx": p_idx, "block_idx": int(b_idx), **lorenz})

            z_before = act.clone()
            act, s_act = trunk_gpu._pairformer_iteration(
                blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
            )
            diff_sq = torch.zeros((), device=act.device, dtype=torch.float64)
            base_sq = torch.zeros((), device=act.device, dtype=torch.float64)
            for r0 in range(0, n, chunk_rows):
                r1 = min(r0 + chunk_rows, n)
                m3 = pm_bool[r0:r1].unsqueeze(-1)
                zb = torch.where(m3, z_before[r0:r1].float(), 0.0)
                za = torch.where(m3, act[r0:r1].float(), 0.0)
                diff_sq.add_((za - zb).square().sum(dtype=torch.float64))
                base_sq.add_(zb.square().sum(dtype=torch.float64))
            del z_before
            blk_delta = math.sqrt(max(float(diff_sq.item()), 0.0)) / max(math.sqrt(max(float(base_sq.item()), 0.0)), 1e-12)
            telemetry_rows.append({
                "pass_idx": int(p_idx),
                "block_idx": int(b_idx),
                **ost,
                "block_rel_delta": round(blk_delta, 6),
            })

        if p_idx == 1:
            pass1_capture["ref_pair_cpu"] = act.detach().cpu().clone()
            pass1_capture["ref_single_cpu"] = s_act.detach().cpu().clone() if s_act is not None else None
            pass1_capture["ref_contact_cpu"] = _contact_fn(act, seq_mask, v_idx)
            c_max = chain_contact_matrix(pass1_capture["ref_contact_cpu"], pass1_capture["c_idx"])
            _, tok_cat = classify_chain_blocks(c_max, pass1_capture["c_idx"], int(v_idx.numel()), p_thr=0.10)
            pass1_capture["tok_cat"] = tok_cat

        if p_idx == recycles and model_name == "boltz2":
            raise _StopAfterTrunkRecycles()
        return act, s_act

    with _patched_attrs([(trunk_gpu, "pairformer_stack", _telemetry_pf_wrapper)]), contextlib.suppress(_StopAfterTrunkRecycles):
        if model_name == "af3":
            assert af3_model is not None
            af3_model.run_trunk(
                batch, num_recycles=recycles, generator=torch.Generator("cpu").manual_seed(seed), gathers=af3_gathers
            )
        else:
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=recycles, sampling_steps=2, samples=1,
                msa_indices=None, draws=draws, mode="recompute", precision=b2_prec,
                config=config, offload=_boltz2_probe_offload(),
            )

    # Compute Spearman correlations across all 528 (AF3) / 256 (Boltz-2) blocks.
    rho_l2_all = [r["rho_l2_z"] for r in telemetry_rows]
    rho_linf_med_all = [r["rho_linf_z_med"] for r in telemetry_rows]
    rho_linf_max_all = [r["rho_linf_z_max"] for r in telemetry_rows]
    blk_delta_all = [r["block_rel_delta"] for r in telemetry_rows]
    telemetry_summary = {
        "total_blocks": len(telemetry_rows),
        "passes": recycles + 1,
        "spearman_rho_l2_vs_block_delta": _spearman_r(rho_l2_all, blk_delta_all),
        "spearman_rho_linf_med_vs_block_delta": _spearman_r(rho_linf_med_all, blk_delta_all),
        "spearman_rho_linf_max_vs_block_delta": _spearman_r(rho_linf_max_all, blk_delta_all),
        "spearman_rho_l2_vs_rho_linf_med": _spearman_r(rho_l2_all, rho_linf_med_all),
        "rho_l2_z_med": round(float(statistics.median(rho_l2_all)), 6) if rho_l2_all else None,
        "rho_linf_z_med_med": round(float(statistics.median(rho_linf_med_all)), 6) if rho_linf_med_all else None,
        "trimul_channel_lorenz_blocks": channel_lorenz_rows,
        "trimul_channel_top20_energy_share_med": (
            round(float(statistics.median(r["top20_energy_share"] for r in channel_lorenz_rows)), 4)
            if channel_lorenz_rows
            else None
        ),
        "trimul_channel_max_over_min_med": (
            round(
                float(statistics.median(r["rho_B_max_over_min"] for r in channel_lorenz_rows if r["rho_B_max_over_min"] is not None)),
                4,
            )
            if any(r["rho_B_max_over_min"] is not None for r in channel_lorenz_rows)
            else None
        ),
    }

    # Step 2: Single-pass Q3 p-sweep on pass 1 (fast c_chunk=128 Triton NVFP4 emulation).
    blocks = pass1_capture["blocks"]
    n_blocks = len(blocks)
    pair_in_cpu = pass1_capture["pair_in_cpu"]
    single_in_cpu = pass1_capture["single_in_cpu"]
    pair_mask = pass1_capture["pair_mask"]
    seq_mask = pass1_capture["seq_mask"]
    policy = pass1_capture["policy"]
    conventions = pass1_capture["conventions"]
    extra_logit_bias = pass1_capture["extra_logit_bias"]
    v_idx = pass1_capture["v_idx"]
    ref_pair_cpu = pass1_capture["ref_pair_cpu"]
    ref_contact_cpu = pass1_capture["ref_contact_cpu"]
    tok_cat = pass1_capture["tok_cat"]
    scores_l2 = pass1_capture["rho_l2_by_block"]
    scores_linf = pass1_capture["rho_linf_med_by_block"]

    def _run_pass1_replay(
        arm_cfg: Gate73P3Arm,
        *,
        fixed_scores: Sequence[float] | None = None,
        override_triattn_1limb: bool = False,
    ) -> dict[str, Any]:
        ts = time.perf_counter()
        counts: dict[str, int] = {}
        tel: dict[str, Any] = {}
        if override_triattn_1limb:
            # For P3-A l2_channel_top_p: use 1-limb NVFP4 TriAttn to isolate TriMul channel routing vs p=0.0.
            arm_eff = Gate73P3Arm(
                arm_cfg.name, mode="l2_channel_unified", channel_top_frac=arm_cfg.channel_top_frac,
                triattn_mode="nvfp4", sublayer_z_fmt=None, seed=arm_cfg.seed,
            )
        else:
            arm_eff = arm_cfg
        with patch_gate73_trunk(
            arm_eff, counts, p3_telemetry=tel, fixed_scores=fixed_scores,
            min_blocks=1, chunk_rows=chunk_rows, c_chunk=128,
        ):
            p_out, _ = trunk_gpu.pairformer_stack(
                blocks,
                pair_in_cpu.to(device),
                single_in_cpu.to(device) if single_in_cpu is not None else None,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=False,
                extra_logit_bias=extra_logit_bias,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rmse = _pair_rel_rmse_chunked(p_out, ref_pair_cpu, v_idx, chunk_rows=chunk_rows)
        c_arm = _contact_fn(p_out, seq_mask, v_idx)
        c_jac = _score_contact_jaccard(c_arm, ref_contact_cpu, tok_cat)
        c_r = _pearson_r(c_arm, ref_contact_cpu)
        del p_out, c_arm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        eff_p = (
            float(arm_cfg.channel_top_frac)
            if arm_cfg.mode == "l2_channel_unified"
            else float(tel.get("actual_two_limb_block_frac", arm_cfg.p_star))
        )
        return {
            "pair_rel_rmse": rmse,
            "dgram_contact_r": c_r,
            "j50_all": c_jac["j50_all"],
            "j50_inter": c_jac["j50_inter"],
            "effective_gemms": round(1.0 + 2.0 * eff_p, 4),
            "actual_two_limb_frac": round(eff_p, 4),
            "selected_blocks": tel["selected_by_pass"][0]["selected_blocks"] if tel.get("selected_by_pass") else None,
            "elapsed_s": round(time.perf_counter() - ts, 2),
        }

    # Endpoints p=0.0 (all 1-limb) and p=1.0 (all 2-limb) shared across all block policies.
    endpoint_p0 = _run_pass1_replay(
        Gate73P3Arm("endpoint_p0", mode="block_adaptive", block_policy="late_blocks", p_star=0.0, seed=seed)
    )
    endpoint_p1 = _run_pass1_replay(
        Gate73P3Arm("endpoint_p1", mode="block_adaptive", block_policy="late_blocks", p_star=1.0, seed=seed)
    )

    sweep: dict[str, dict[str, Any]] = {}
    for pol in P3A_BLOCK_POLICIES:
        pol_scores = scores_l2 if pol == "l2_residual_block" else (scores_linf if pol == "linf_g_ratio_block" else None)
        pol_map: dict[str, Any] = {}
        for p in P3A_SWEEP_FRACS:
            pkey = f"p{int(round(p * 100)):03d}"
            if p == 0.0:
                pol_map[pkey] = {**endpoint_p0, "nominal_p": 0.0, "effective_gemms": 1.0}
            elif p == 1.0:
                pol_map[pkey] = {**endpoint_p1, "nominal_p": 1.0, "effective_gemms": 3.0}
            else:
                arm_p = Gate73P3Arm(f"{pol}_{pkey}", mode="block_adaptive", block_policy=pol, p_star=p, seed=seed)
                pol_map[pkey] = {
                    **_run_pass1_replay(arm_p, fixed_scores=pol_scores),
                    "nominal_p": float(p),
                }
        sweep[pol] = pol_map

    ch_map: dict[str, Any] = {}
    for p in P3A_CHANNEL_FRACS:
        pkey = f"p{int(round(p * 100)):03d}"
        arm_c = Gate73P3Arm(f"l2_channel_top_{pkey}", mode="l2_channel_unified", channel_top_frac=p, seed=seed)
        ch_map[pkey] = {
            **_run_pass1_replay(arm_c, override_triattn_1limb=True),
            "nominal_p": float(p),
            "k_channels": max(1, min(C_PAIR, int(round(C_PAIR * p)))),
        }
    sweep["l2_channel_top_p"] = ch_map

    pass1_capture.clear()
    params_ref.clear()
    af3_ref.clear()
    del params, config, batch, af3_model, af3_gathers, b2_prec
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "case": case_spec.name,
        "model": model_name,
        "tokens": n_tokens,
        "n_blocks": n_blocks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "telemetry_summary": telemetry_summary,
        "telemetry_blocks": telemetry_rows,
        "q3_sweep": sweep,
    }


def select_p3_winner_from_p3a(
    p3a_models: Mapping[str, Mapping[str, Any]],
    *,
    policy_override: str | None = None,
    p_star_override: float | None = None,
) -> dict[str, Any]:
    """Auto-select ``best_block_policy`` and smallest ``p* <= 0.20`` from P3-A sweep results."""
    candidate_policies = ("l2_residual_block", "linf_g_ratio_block", "late_blocks", "early_blocks")
    scores_by_pol: dict[str, float] = {}
    per_model_detail: dict[str, Any] = {}

    if p3a_models:
        for pol in candidate_policies:
            norm_rmses: list[float] = []
            for mname, mdoc in sorted(p3a_models.items()):
                sw = mdoc.get("q3_sweep", {}).get(pol, {})
                p100 = sw.get("p100", {}).get("pair_rel_rmse")
                p020 = sw.get("p020", {}).get("pair_rel_rmse")
                if p100 is not None and p020 is not None:
                    norm_rmses.append(float(p020) / max(float(p100), 1e-8))
            if norm_rmses:
                scores_by_pol[pol] = round(sum(norm_rmses) / len(norm_rmses), 6)

    if policy_override is not None:
        best_pol = policy_override
        policy_source = "cli_override"
    elif scores_by_pol:
        best_pol = min(scores_by_pol.keys(), key=lambda k: (scores_by_pol[k], candidate_policies.index(k)))
        policy_source = "p3a_auto_p020"
    else:
        best_pol = "l2_residual_block"
        policy_source = "default_fallback"

    if p_star_override is not None:
        p_star = float(p_star_override)
        p_star_source = "cli_override"
    elif p3a_models:
        p10_ok_all = True
        for mname, mdoc in sorted(p3a_models.items()):
            sw = mdoc.get("q3_sweep", {}).get(best_pol, {})
            r10 = sw.get("p010", {}).get("pair_rel_rmse")
            r20 = sw.get("p020", {}).get("pair_rel_rmse")
            r100 = sw.get("p100", {}).get("pair_rel_rmse")
            ok10 = bool(r10 is not None and r100 is not None and float(r10) <= 1.15 * float(r100))
            p10_ok_all &= ok10
            per_model_detail[mname] = {
                "p010_rmse": r10,
                "p020_rmse": r20,
                "p100_rmse": r100,
                "p010_within_115pct_p100": ok10,
            }
        p_star = 0.10 if p10_ok_all else 0.20
        p_star_source = "p3a_auto_115pct_rule"
    else:
        p_star = 0.20
        p_star_source = "default_fallback"

    return {
        "best_block_policy": best_pol,
        "policy_source": policy_source,
        "p_star": round(float(p_star), 4),
        "p_star_source": p_star_source,
        "policy_p020_norm_rmse": scores_by_pol,
        "per_model_p10_check": per_model_detail,
    }


# ------------------------------------------------------------------ P3-B Subprocess Worker & Scoring


def _p3_config_sig(
    args: argparse.Namespace,
    model_name: str,
    arm: Gate73P3Arm,
    case_name: str,
    tokens: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "gate": "gate73_p3b",
        "model": model_name,
        "arm": arm.name,
        "mode": arm.mode,
        "block_policy": arm.block_policy,
        "p_star": float(arm.p_star),
        "channel_top_frac": float(arm.channel_top_frac),
        "triattn_mode": arm.triattn_mode if arm.mode == "l2_channel_unified" else None,
        "sublayer_z_fmt": arm.sublayer_z_fmt,
        "backend": args.backend,
        "case": case_name,
        "tokens": int(tokens),
        "seed": int(seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "chunk_rows": int(args.chunk_rows),
        "emulated_precision_only": True,
    }


def _execute_p3_cell_forward(
    model_name: str,
    params: Any,
    config: Any,
    batch: dict[str, torch.Tensor],
    arm: Gate73P3Arm,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], e2e_driver._PhaseTracker, float, dict[str, int], dict[str, Any]]:
    tracker = e2e_driver._PhaseTracker(device)
    counts: dict[str, int] = {
        "pf_calls": 0,
        "pf_blocks": 0,
        "pf_bypassed_small": 0,
        "trimul_diag_calls": 0,
        "triattn_diag_calls": 0,
        "sublayer_z_quant_calls": 0,
    }
    p3_tel: dict[str, Any] = {}
    total_passes = int(args.recycles) + 1

    af3_model: AF3Model | None = None
    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
        )
        af3_model = AF3Model(
            params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
        )

    t0 = time.perf_counter()
    tracker.start_run()

    with patch_gate73_trunk(arm, counts, p3_telemetry=p3_tel, chunk_rows=int(args.chunk_rows), c_chunk=128):
        if model_name == "af3":
            assert af3_model is not None
            gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            gathers = af3_model.atom_gathers(batch)
            embeddings = af3_model.run_trunk(batch, num_recycles=int(args.recycles), generator=gen, gathers=gathers)
            tracker.mark("trunk")
            sampling: dict[str, Any] = {
                "num_steps": int(args.steps),
                "num_samples": int(args.samples),
                "attention_backend": args.backend,
                "token_bias_projection": "triton",
                "band_rows": int(args.band_rows),
                "offload_whole": True,
                "cache_dtype": torch.bfloat16,
                "generator": gen,
            }
            if gathers is not None:
                sampling["gathers"] = gathers
            try:
                diff_out = af3_model.sample_diffusion(batch, embeddings, **sampling)
                tracker.mark("diffusion")
                restore_pair(embeddings, embeddings["single"].device)
                confidence = af3_model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                distogram = af3_model.distogram_head(batch, embeddings)
                out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
                out.update(af3_model.confidence_scores(batch, confidence))
                tracker.mark("heads")
            finally:
                close_pair(embeddings)
        else:
            precision = boltz2_model.Boltz2Precision(
                "native", backend=args.backend, band_rows=int(args.band_rows), trimul_band_rows=int(args.trimul_band)
            )
            offload = parse_offload("pair:diffusion+confidence", gate71.BOLTZ2_RULES, mode="recompute")
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))

            def _mark_norm(name: str) -> None:
                tracker.mark("heads" if name == "confidence" else name)

            out = boltz2_model.fold(
                params,
                batch,
                recycling_steps=int(args.recycles),
                sampling_steps=int(args.steps),
                samples=int(args.samples),
                msa_indices=None,
                draws=draws,
                mode="recompute",
                precision=precision,
                config=config,
                offload=offload,
                phase_hook=_mark_norm,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)

    if arm.mode != "control_bf16" and (counts["trimul_diag_calls"] == 0 or counts["triattn_diag_calls"] == 0):
        raise RuntimeError(f"{arm.name}: expected DiagExcised TriMul & TriAttn calls, got {counts}")
    if arm.sublayer_z_fmt is not None and counts["sublayer_z_quant_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected per-sublayer Z quantization calls, got 0 ({counts})")

    ctrl_summary = {
        "passes_run": total_passes,
        "passes_total": total_passes,
        "compute_saved_frac": 0.0,
        "early_stopped": False,
        "stopped_at_pass": None,
        "tier_area_frac": None,
        "pass_logs": [],
        "gate73_p3": p3_tel,
    }
    return out, tracker, float(wall), counts, ctrl_summary


def _run_p3_worker(args: argparse.Namespace) -> int:
    arm = build_p3b_arm(
        args.worker_arm,
        p3_policy=args.worker_p3_policy,
        p_star=float(args.worker_p3_p_star),
        triattn_mode=args.worker_p3_triattn_mode,
        seed=int(args.worker_seed),
    )
    model_name = args.worker_model
    args.model = model_name
    args.seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    sig = _p3_config_sig(args, model_name, arm, args.worker_case, int(args.worker_tokens), args.seed)
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_total_gib = (
        round(float(torch.cuda.get_device_properties(device).total_memory) / GIB, 3)
        if device.type == "cuda"
        else None
    )
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate73-{arm.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": arm.name,
        "emulated_precision_only": True,
        "is_positive_control": False,
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "rng_device": "cpu",
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_gib": gpu_total_gib,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch_path = Path(args.worker_batch)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, batch_path, device)
        base_record["tokens"] = int(tokens_actual)

        out, tracker, wall, counts, ctrl_summary = _execute_p3_cell_forward(
            model_name, params, config, batch, arm, args, device
        )
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 73 P3-B E2E forward")

        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        phase_seconds = {
            pk: (round(float(pv["seconds"]), 6) if pv.get("seconds") is not None else None)
            for pk, pv in norm_phases.items()
        }
        phase_memory = {
            pk: {
                "peak_allocated_gib": (
                    round(float(pv["peak_allocated_gib"]), 6) if pv.get("peak_allocated_gib") is not None else None
                ),
                "peak_reserved_gib": (
                    round(float(pv["peak_reserved_gib"]), 6) if pv.get("peak_reserved_gib") is not None else None
                ),
            }
            for pk, pv in norm_phases.items()
        }
        all_alloc = [float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None]

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "phase_seconds": phase_seconds,
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phase_memory": phase_memory,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate70_call_counts": counts,
            "gate70_closed_loop": ctrl_summary,
            "gate73_call_counts": counts,
            "gate73_p3_meta": ctrl_summary["gate73_p3"],
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "failure_class": None,
                "first_error_line": None,
                "tokens": record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        del params, config, batch, out
        gc.collect()
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        alloc_now = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6) if device.type == "cuda" else None
        resv_now = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6) if device.type == "cuda" else None
        record = {
            **base_record,
            "status": status,
            "failure_class": fclass,
            "first_error_line": fline,
            "timing": timing_summary([], warmup=False),
            "phase_seconds": {},
            "memory": {"peak_allocated_gib": alloc_now, "peak_reserved_gib": resv_now},
            "phase_memory": {},
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "coords_finite": False,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "tokens": base_record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        print(f"GATE73_WORKER_FAILED [{status}] {model_name}/{arm.name}: {fline}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 3 if fclass == "oom" else 1


def _build_p3_worker_cmd(
    args: argparse.Namespace,
    model_name: str,
    arm: Gate73P3Arm,
    case: Any,
    wl: dict[str, int],
    cell_dir: Path,
) -> list[str]:
    bpath = case.batch_for(model_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-model",
        model_name,
        "--worker-arm",
        arm.name,
        "--worker-p3-policy",
        str(arm.block_policy or "l2_residual_block"),
        "--worker-p3-p-star",
        str(arm.p_star),
        "--worker-p3-triattn-mode",
        str(arm.triattn_mode),
        "--worker-seed",
        str(int(args.seed)),
        "--worker-case",
        case.name,
        "--worker-pdb-id",
        case.pdb_id or "",
        "--worker-tokens",
        str(case.tokens),
        "--worker-batch",
        "" if bpath is None else str(bpath),
        "--worker-fold-input",
        "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif",
        "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir",
        str(cell_dir),
        "--recycles",
        str(wl["recycles"]),
        "--steps",
        str(wl["steps"]),
        "--samples",
        str(wl["samples"]),
        "--band-rows",
        str(args.band_rows),
        "--trimul-band",
        str(args.trimul_band),
        "--chunk-rows",
        str(args.chunk_rows),
        "--device",
        args.device,
        "--backend",
        args.backend,
        "--out",
        str(args.out),
    ]
    if args.weights is not None:
        cmd.extend(["--weights", str(args.weights)])
    if args.resume:
        cmd.append("--resume")
    return cmd


def _decode_stream(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _run_p3_cell_subprocess(
    args: argparse.Namespace,
    model_name: str,
    arm: Gate73P3Arm,
    case: Any,
    wl: dict[str, int],
    cell_dir: Path,
) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    w_args = argparse.Namespace(**vars(args))
    w_args.recycles, w_args.steps, w_args.samples = wl["recycles"], wl["steps"], wl["samples"]
    expected_sig = _p3_config_sig(w_args, model_name, arm, case.name, case.tokens, int(args.seed))
    if args.resume and status_path.is_file() and record_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "fit" and existing.get("config_signature") == expected_sig:
            return existing

    status_path.unlink(missing_ok=True)
    cmd = _build_p3_worker_cmd(args, model_name, arm, case, wl, cell_dir)
    timeout_s = None if args.cell_timeout_s <= 0 else float(args.cell_timeout_s)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        (cell_dir / "stdout.log").write_text(_decode_stream(exc.stdout), encoding="utf-8")
        (cell_dir / "stderr.log").write_text(_decode_stream(exc.stderr), encoding="utf-8")
        doc = {
            "schema_version": bench_driver.SCHEMA_VERSION,
            "status": "timeout",
            "failure_class": "timeout",
            "first_error_line": f"TimeoutExpired after {timeout_s}s",
            "tokens": case.tokens,
            "config_signature": expected_sig,
            "record_path": str(record_path),
        }
        bench_driver._write_json_atomic(status_path, doc)
        return doc

    (cell_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (cell_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))
    fclass, fline = bench_driver.classify_failure(f"{proc.stderr or ''}\n{proc.stdout or ''}", returncode=proc.returncode)
    status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
    doc = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "status": status,
        "failure_class": fclass,
        "first_error_line": fline,
        "tokens": case.tokens,
        "config_signature": expected_sig,
        "record_path": str(record_path),
    }
    bench_driver._write_json_atomic(status_path, doc)
    return doc


def evaluate_gate73_p3b_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    selection: Mapping[str, Any] | None = None,
    p2_triattn_mode: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate Gate 73 P3-B verdict with explicit oracle flags separate from matched-random failure."""
    base = gate70.evaluate_gate70_verdict(rows, **kwargs)
    cells = base.get("cells") or {}

    aw_flags: list[bool] = []
    l2_flags: list[bool] = []
    mr_flags: list[bool] = []
    oracle_beats_cells: dict[str, bool] = {}

    for ckey, cdoc in sorted(cells.items()):
        arms_v = cdoc.get("arms") or {}
        aw = arms_v.get("adaptive_winner_p_star")
        l2 = arms_v.get("l2_channel_p20_unified")
        mr = arms_v.get("matched_random_p_star")
        if aw is not None:
            aw_flags.append(bool(aw.get("pass")))
        if l2 is not None:
            l2_flags.append(bool(l2.get("pass")))
        if mr is not None:
            mr_flags.append(bool(mr.get("pass")))
        if aw is not None and mr is not None:
            aw_pass = bool(aw.get("pass"))
            mr_pass = bool(mr.get("pass"))
            if aw_pass and not mr_pass:
                beats = True
            elif not aw_pass and mr_pass:
                beats = False
            else:
                # Compare primary structural metrics when both pass or both fail.
                aw_tm, mr_tm = aw.get("tm_score"), mr.get("tm_score")
                aw_ld, mr_ld = aw.get("lddt"), mr.get("lddt")
                aw_rmsd, mr_rmsd = aw.get("coord_rmsd_vs_control"), mr.get("coord_rmsd_vs_control")
                better_tm = aw_tm is not None and mr_tm is not None and float(aw_tm) > float(mr_tm)
                better_ld = aw_ld is not None and mr_ld is not None and float(aw_ld) > float(mr_ld)
                better_rmsd = aw_rmsd is not None and mr_rmsd is not None and float(aw_rmsd) < float(mr_rmsd)
                beats = bool(aw_pass and (better_tm or better_ld or better_rmsd))
            oracle_beats_cells[ckey] = beats

    all_cells_have_ctrl = bool(cells) and all(bool(cdoc.get("arms")) for cdoc in cells.values())
    adaptive_winner_pass = bool(all_cells_have_ctrl and aw_flags and all(aw_flags))
    l2_channel_unified_pass = bool(all_cells_have_ctrl and l2_flags and all(l2_flags))
    matched_random_pass: bool | None = (bool(all_cells_have_ctrl and all(mr_flags)) if mr_flags else None)
    oracle_beats_random: bool | None = (
        bool(all_cells_have_ctrl and all(oracle_beats_cells.values())) if oracle_beats_cells else None
    )

    fit_controls = [r for r in rows if str(r.get("arm")) == "control_bf16" and r.get("status") == "fit"]
    control_geometry_ok = bool(fit_controls) and all(r.get("geometry_status") == "ok" for r in fit_controls)

    return {
        **base,
        "gate": "gate73_p3b",
        "selection": dict(selection) if selection is not None else None,
        "p2_triattn_mode": p2_triattn_mode,
        "adaptive_winner_pass": adaptive_winner_pass,
        "l2_channel_unified_pass": l2_channel_unified_pass,
        "matched_random_pass": matched_random_pass,
        "p3_candidates_pass": bool(adaptive_winner_pass and l2_channel_unified_pass),
        "oracle_beats_random": oracle_beats_random,
        "oracle_beats_random_by_cell": oracle_beats_cells,
        "control_geometry_ok": control_geometry_ok,
    }


def _control_monlib_geometry_ok(rows: Sequence[Mapping[str, Any]], monlib: Path | None) -> bool:
    """Return False if ``monlib`` was requested and any fitted ``control_bf16`` row lacks ``geometry_status == 'ok'``."""
    if monlib is None:
        return True
    fit_ctrls = [r for r in rows if str(r.get("arm")) == "control_bf16" and r.get("status") == "fit"]
    if not fit_ctrls:
        return False
    return all(r.get("geometry_status") == "ok" for r in fit_ctrls)


def _run_score_subprocess(args: argparse.Namespace) -> None:
    """Invoke ``--stage score`` under ``args.score_python`` on CPU (e.g. ``bioir-0.2.2`` with ``gemmi``)."""
    assert args.score_python is not None
    cmd = [
        str(args.score_python),
        str(Path(__file__).resolve()),
        "--stage",
        "score",
        "--prepared-dir",
        str(args.prepared_dir),
        "--cases",
        args.cases,
        "--models",
        args.models,
        "--seed",
        str(int(args.seed)),
        "--usalign",
        str(args.usalign),
        "--score-workers",
        str(int(args.score_workers)),
        "--device",
        "cpu",
        "--out",
        str(args.out),
    ]
    if args.monlib is not None:
        cmd.extend(["--monlib", str(args.monlib)])
    if args.dockq_bin is not None:
        cmd.extend(["--dockq-bin", str(args.dockq_bin)])
    if args.dockq_n_cpu is not None:
        cmd.extend(["--dockq-n-cpu", str(int(args.dockq_n_cpu))])

    py_path = f"{REPO_ROOT}:{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else str(REPO_ROOT)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": py_path,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    print(f"[gate73-score] delegating CPU scoring to {args.score_python}", flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=False, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Gate 73 --stage score subprocess failed (rc={proc.returncode}): {' '.join(cmd)}")


def run_stage_score(args: argparse.Namespace) -> dict[str, Any]:
    """Re-score ``out/p3_folds`` and update ``gate73_p3_verdict.json`` and ``gate73_p3.json``."""
    out_path = args.out / "gate73_p3.json"
    verdict_path = args.out / "gate73_p3_verdict.json"
    existing_p3: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    )

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    p3_case_name = str(
        existing_p3.get("case") or ("2k_30gd" if "2k_30gd" in cases_filter else cases_filter[0])
    )
    p3_cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=(p3_case_name,))
    folds_dir = args.out / "p3_folds"

    score_payload = bench_driver._score_and_aggregate(
        out_dir=folds_dir,
        models=models,
        arms=list(P3B_ARMS),
        cases=p3_cases,
        seeds=(int(args.seed),),
        usalign_bin=args.usalign,
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
    )
    enriched_rows = gate70.augment_rows_with_records_and_dockq(
        score_payload["rows"],
        dockq_bin=args.dockq_bin,
        dockq_n_cpu=args.dockq_n_cpu,
    )

    selection = existing_p3.get("selection")
    p2_triattn_mode = existing_p3.get("p2_triattn_mode")
    verdict = evaluate_gate73_p3b_verdict(
        enriched_rows,
        selection=selection,
        p2_triattn_mode=p2_triattn_mode,
    )
    verdict_doc = {**verdict, "rows": enriched_rows}
    bench_driver._write_json_atomic(verdict_path, verdict_doc)

    monlib_ok = _control_monlib_geometry_ok(enriched_rows, args.monlib)
    if not monlib_ok:
        print(
            "WARNING [gate73-score]: --monlib was set but at least one fitted control_bf16 cell has "
            "geometry_status != 'ok' (missing gemmi/CCP4 MonLib?); leaving gate73_p3.json completed=False.",
            file=sys.stderr,
            flush=True,
        )

    payload = {
        **existing_p3,
        "gate": "gate73",
        "stage": "p3",
        "completed": bool(monlib_ok and existing_p3.get("p3b_statuses") is not None),
        "commit": existing_p3.get("commit") or _git_head(),
        "hostname": existing_p3.get("hostname") or socket.gethostname(),
        "device": existing_p3.get("device") or str(args.device),
        "backend": existing_p3.get("backend") or args.backend,
        "seed": int(args.seed),
        "case": p3_case_name,
        "models": models,
        "scoring_python": sys.executable,
        "p3b_verdict": verdict,
        "p3b_rows": enriched_rows,
    }
    bench_driver._write_json_atomic(out_path, payload)
    print(
        f"[gate73-score] wrote {verdict_path} & {out_path} verdict={verdict['verdict']} "
        f"aw_pass={verdict['adaptive_winner_pass']} l2ch_pass={verdict['l2_channel_unified_pass']} "
        f"rand_pass={verdict['matched_random_pass']} oracle_beats_rand={verdict['oracle_beats_random']} "
        f"completed={payload['completed']}",
        flush=True,
    )
    return payload


def run_stage_p3(args: argparse.Namespace, *, p2_result: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Execute Stage P3 (P3-A telemetry & Q3 sweep + P3-B full Level-3 E2E folds & paired scoring)."""
    out_path = args.out / "gate73_p3.json"
    verdict_path = args.out / "gate73_p3_verdict.json"
    if args.resume and out_path.is_file() and verdict_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if (
            cached.get("stage") == "p3"
            and cached.get("completed") is True
            and _control_monlib_geometry_ok(cached.get("p3b_rows") or [], args.monlib)
        ):
            print(f"[gate73-p3] resumed completed {out_path}", flush=True)
            return cached

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    p3_case_name = "2k_30gd" if "2k_30gd" in cases_filter else cases_filter[0]
    p3_cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=(p3_case_name,))
    case_spec = p3_cases[0]
    dev = torch.device(args.device)

    # Determine P2 winning 1-MMA TriAttn mode for l2_channel_p20_unified.
    p2_triattn_mode = args.p3_triattn_mode
    if p2_triattn_mode is None:
        p2_doc = p2_result
        if p2_doc is None and (args.out / "gate73_p2.json").is_file():
            p2_doc = json.loads((args.out / "gate73_p2.json").read_text(encoding="utf-8"))
        if p2_doc is not None:
            p2_triattn_mode = str(p2_doc.get("verdict", {}).get("best_p2_1mma_arm", "de_hybrid_fp8qk_nvfp4pv_w4"))
        else:
            p2_triattn_mode = "de_hybrid_fp8qk_nvfp4pv_w4"

    # P3-A: Telemetry + single-pass Q3 p-sweep per model (with per-model resumable cache).
    p3_cache_dir = args.out / "p3_cache"
    p3_cache_dir.mkdir(parents=True, exist_ok=True)
    p3a_models: dict[str, Any] = {}
    for mname in models:
        cfile = p3_cache_dir / f"{p3_case_name}_{mname}_p3a.json"
        if args.resume and cfile.is_file():
            p3a_models[mname] = json.loads(cfile.read_text(encoding="utf-8"))
            print(f"[gate73-p3a] resumed {p3_case_name}/{mname}", flush=True)
            continue
        print(f"[gate73-p3a] running clean telemetry + Q3 p-sweep on {p3_case_name}/{mname} ...", flush=True)
        res_a = run_p3a_model(
            mname,
            case_spec,
            device=dev,
            backend=args.backend,
            weights_path=args.weights,
            seed=int(args.seed),
            chunk_rows=int(args.chunk_rows),
        )
        bench_driver._write_json_atomic(cfile, res_a)
        p3a_models[mname] = res_a
        ts = res_a["telemetry_summary"]
        print(
            f"[gate73-p3a] done {p3_case_name}/{mname} ({res_a['elapsed_s']}s): "
            f"blocks={ts['total_blocks']} "
            f"sp(l2,dZ)={ts['spearman_rho_l2_vs_block_delta']} "
            f"sp(linf,dZ)={ts['spearman_rho_linf_med_vs_block_delta']} "
            f"top20_ch_E={ts['trimul_channel_top20_energy_share_med']}",
            flush=True,
        )

    selection = select_p3_winner_from_p3a(
        p3a_models,
        policy_override=args.p3_policy,
        p_star_override=args.p3_p_star,
    )
    best_pol = str(selection["best_block_policy"])
    p_star = float(selection["p_star"])
    print(
        f"[gate73-p3b] selected policy={best_pol} p*={p_star:.2f} unified_triattn={p2_triattn_mode}",
        flush=True,
    )

    # P3-B: Subprocess-isolated full Level-3 E2E folds.
    folds_dir = args.out / "p3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    fold_statuses: dict[str, Any] = {}
    for mname in models:
        wl = bench_driver._effective_workload(args, mname)
        for arm_name in P3B_ARMS:
            arm_obj = build_p3b_arm(
                arm_name,
                p3_policy=best_pol,
                p_star=p_star,
                triattn_mode=p2_triattn_mode,
                seed=int(args.seed),
            )
            cell_dir = folds_dir / mname / arm_name / case_spec.name / f"seed-{int(args.seed)}"
            st = _run_p3_cell_subprocess(args, mname, arm_obj, case_spec, wl, cell_dir)
            fold_statuses[f"{mname}/{arm_name}/{case_spec.name}"] = st.get("status")
            print(f"[gate73-p3b] {mname}/{arm_name}/{case_spec.name}: {st.get('status')}", flush=True)

    # Persist pre-scoring metadata cleanly (completed=False until scoring succeeds with valid geometry).
    pre_payload = {
        "gate": "gate73",
        "stage": "p3",
        "completed": False,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "case": case_spec.name,
        "models": models,
        "p3a": p3a_models,
        "selection": selection,
        "p2_triattn_mode": p2_triattn_mode,
        "p3b_statuses": fold_statuses,
    }
    bench_driver._write_json_atomic(out_path, pre_payload)

    # Delegate scoring onto --score-python (e.g. bioir-0.2.2 with gemmi) if provided and executable.
    if args.score_python is not None and Path(args.score_python).is_file() and os.access(args.score_python, os.X_OK):
        _run_score_subprocess(args)
        return json.loads(out_path.read_text(encoding="utf-8"))
    return run_stage_score(args)


# ------------------------------------------------------------------ 5. Self-Check, Summary Renderer & CLI


@torch.no_grad()
def run_stage_check(device: torch.device, out_dir: Path) -> dict[str, Any]:
    """Run zero-weights mathematical, algebraic, and structural self-check on CPU or CUDA."""
    checks: dict[str, Any] = {}

    # 1. Byte-count registry check across all formats.
    b_2k = {fmt: compute_gate73_bytes_per_pair(fmt, 2048) for fmt in P1A_ARMS}
    bytes_ok = (
        abs(b_2k["de0_nvfp4_t16"]["offdiag_bytes_per_pair"] - 144.03125) < 1e-4
        and abs(b_2k["de0_nvfp4_shared_zenmargin_t16"]["offdiag_bytes_per_pair"] - 136.015625) < 1e-4
        and abs(b_2k["de0_nvfp4_c128"]["offdiag_bytes_per_pair"] - 144.0) < 1e-3
        and abs(b_2k["de0_mxfp4"]["offdiag_bytes_per_pair"] - 136.0) < 1e-6
        and abs(b_2k["de0_i4_t16_c16"]["offdiag_bytes_per_pair"] - 128.125) < 1e-6
        and abs(b_2k["de0_i4_t16_c1"]["offdiag_bytes_per_pair"] - 130.0) < 1e-6
        and abs(b_2k["de0_i4_1x16_ue4m3"]["offdiag_bytes_per_pair"] - 144.03125) < 1e-4
        and abs(b_2k["ctrl_int4_i8lo_full"]["total_bytes_per_pair"] - 208.0) < 1e-6
        and abs(b_2k["pos_ctrl_de0_nvfp4_4b0b"]["offdiag_bytes_per_pair"] - 72.015625) < 1e-4
    )
    checks["byte_registry"] = {"passed": bytes_ok, "num_arms": len(b_2k)}

    # 2. Four Over Six strict block-MSE monotonicity.
    gen = torch.Generator(device="cpu").manual_seed(7301)
    x_46 = torch.randn((32, 32, 128), generator=gen, dtype=torch.float32).to(device)
    q_s6 = quant_nvfp4_t16(x_46, four_over_six=False).float()
    q_46 = quant_nvfp4_t16(x_46, four_over_six=True).float()
    mse_s6 = (x_46 - q_s6).view(32, 32, 8, 16).square().sum(dim=-1)
    mse_46 = (x_46 - q_46).view(32, 32, 8, 16).square().sum(dim=-1)
    mono_ok = bool((mse_46 <= mse_s6 + 1e-7).all().item()) and float(mse_46.mean().item()) <= float(mse_s6.mean().item())
    checks["four_over_six_monotonicity"] = {
        "passed": mono_ok,
        "mean_mse_s6": round(float(mse_s6.mean().item()), 6),
        "mean_mse_4over6": round(float(mse_46.mean().item()), 6),
    }

    # 3. UE4M3 subnormal & zero-flush counters under 500x diagonal spike.
    x_spk = torch.randn((32, 32, 128), generator=gen, dtype=torch.float32).to(device) * 0.02
    x_spk[:, :, :16] *= 0.05  # tiny channel group -> subnormal / zero-flush under 500x diag spike
    idx32 = torch.arange(32, device=device)
    x_spk[idx32, idx32] = 500.0
    off32 = idx32[:, None] != idx32[None, :]
    _, st_raw = quant_nvfp4_t16(x_spk, valid=None, return_stats=True)
    _, st_de0 = quant_nvfp4_t16(x_spk, valid=off32, return_stats=True)
    g_ratio = float(torch.median(st_raw["g_scale"][[0, 1], [0, 1]] / st_de0["g_scale"][[0, 1], [0, 1]]).item())
    ue_ok = (
        st_raw["ue4m3_subnormal_frac"] > 0.0
        and st_raw["ue4m3_zero_frac"] > 0.0
        and st_de0["ue4m3_zero_frac"] < st_raw["ue4m3_zero_frac"]
        and g_ratio > 100.0
    )
    checks["ue4m3_spike_anatomy"] = {
        "passed": ue_ok,
        "raw_subnormal_frac": round(st_raw["ue4m3_subnormal_frac"], 4),
        "raw_zero_frac": round(st_raw["ue4m3_zero_frac"], 4),
        "de0_zero_frac": round(st_de0["ue4m3_zero_frac"], 4),
        "g_hi_contraction_ratio": round(g_ratio, 2),
    }

    # 4. Synthetic [2, 4, 32, 32] P2 algebraic identities + all 18 arms.
    r_c, h, n_s, d = 2, 4, 32, 32
    q_s = torch.randn((r_c, h, n_s, d), generator=gen, dtype=torch.float32).to(device)
    k_s = (torch.randn((r_c, h, n_s, d), generator=gen, dtype=torch.float32) + 2.5).to(device)
    v_s = (torch.randn((r_c, h, n_s, d), generator=gen, dtype=torch.float32) - 1.5).to(device)
    b_s = torch.randn((h, n_s, n_s), generator=gen, dtype=torch.float32).to(device)
    km_s = torch.ones((r_c, n_s), device=device, dtype=torch.bool)
    km_s[:, -3:] = False
    rp_s = torch.tensor([4, 19], device=device, dtype=torch.long)
    exact_s = _fp32_attn(q_s, k_s, v_s, b_s, km_s, mask_mode="where")

    col_s = torch.arange(n_s, device=device)
    valid_kv_s = (((rp_s[:, None] - col_s[None, :]).abs() > 4) & km_s)[:, None, :, None]
    mu_k_s, mu_v_s = compute_smooth_kv_stats(k_s, v_s, valid_kv_s)
    c_j_s = compute_smoothk_logit_shift(q_s, mu_k_s)
    out_sm = diag_excised_triattn_p2_lse(
        q_s, k_s, v_s, b_s, q_hi=q_s, k_hi=(k_s - mu_k_s), v_hi=(v_s - mu_v_s),
        row_pos=rp_s, width=4, key_mask_sub=km_s, excise_q_self=True,
        smoothk_c_j=c_j_s, smoothv_mu_v=mu_v_s,
    )
    err_sm = float((out_sm - exact_s).abs().max().item())

    # K64 algebraic identity check: [Q_hi, Q_hi] @ [K_hi, K_lo]^T == Q_hi @ K_hi^T + Q_hi @ K_lo^T.
    k_hi_s, k_lo_s = quant_nvfp4_per_rh_2limb_split(k_s, valid=valid_kv_s, four_over_six=True)
    s_pack = torch.einsum(
        "bhqd,bhkd->bhqk",
        torch.cat((q_s, q_s), dim=-1),
        torch.cat((k_hi_s, k_lo_s), dim=-1),
    )
    s_split = torch.einsum("bhqd,bhkd->bhqk", q_s, k_hi_s) + torch.einsum("bhqd,bhkd->bhqk", q_s, k_lo_s)
    err_k64 = float((s_pack - s_split).abs().max().item())

    p2_synth = evaluate_p2_arms_on_tensors(q_s, k_s, v_s, b_s, km_s, rp_s, seed=1)
    all_18_ok = len(p2_synth["arms"]) == 18 and all(
        math.isfinite(rec["worst_ratio"]) for rec in p2_synth["arms"].values()
    )
    checks["p2_identities_and_18_arms"] = {
        "passed": bool(err_sm < 1e-5 and err_k64 < 1e-4 and all_18_ok),
        "smoothkv_qself_max_abs_err": err_sm,
        "k64_packed_max_abs_err": err_k64,
        "num_p2_arms": len(p2_synth["arms"]),
    }

    # 5. L2 vs L_inf oracle separation check.
    pm32 = torch.ones((32, 32), device=device, dtype=torch.bool)
    z_sparse = torch.zeros((32, 32, 128), device=device, dtype=torch.float32)
    z_sparse[:, :, :] = 1.0  # exact E2M1 -> tiny residual everywhere except one tile
    z_sparse[2, 5, 0] = 5.0  # single outlier in one tile -> spikes g_lo/g_hi on that tile only
    z_dense = torch.randn((32, 32, 128), generator=gen, dtype=torch.float32).to(device)
    st_sp = compute_pair_residual_oracle_stats(z_sparse, pm32, chunk_rows=32)
    st_dn = compute_pair_residual_oracle_stats(z_dense, pm32, chunk_rows=32)
    oracle_ok = st_dn["rho_l2_z"] > st_sp["rho_l2_z"] * 3.0
    checks["l2_vs_linf_oracle"] = {
        "passed": oracle_ok,
        "sparse_stats": st_sp,
        "dense_stats": st_dn,
    }

    # 6. Trunk patch & clean restoration check.
    orig_pf, orig_pu, orig_tm, orig_ta = (
        trunk_gpu.pairformer_stack,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    )
    cnt: dict[str, int] = {}
    with patch_gate73_trunk(build_p3b_arm("l2_channel_p20_unified"), cnt):
        patched_ok = (
            trunk_gpu.pairformer_stack is not orig_pf
            and trunk_gpu.pair_updates is not orig_pu
            and trunk_gpu.triangle_multiplication is not orig_tm
            and trunk_gpu.triangle_attention is not orig_ta
        )
    restored_ok = (
        trunk_gpu.pairformer_stack is orig_pf
        and trunk_gpu.pair_updates is orig_pu
        and trunk_gpu.triangle_multiplication is orig_tm
        and trunk_gpu.triangle_attention is orig_ta
    )
    checks["trunk_patch_and_restore"] = {"passed": bool(patched_ok and restored_ok)}

    # 7. Optional CUDA Triton parity check when running --stage check on GPU.
    if device.type == "cuda" and gate71._triton_fp4_available():
        triton_p3_ok = _ensure_triton_p3_attn_verified(device)
        checks["cuda_triton_p3_attn_parity"] = {"passed": bool(triton_p3_ok)}

    all_passed = all(c["passed"] for c in checks.values())
    doc = {
        "gate": "gate73",
        "stage": "check",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(device),
        "checks": checks,
        "passed": bool(all_passed),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_driver._write_json_atomic(out_dir / "gate73_check.json", doc)
    print(f"[gate73-check] passed={all_passed} -> {out_dir / 'gate73_check.json'}", flush=True)
    return doc


def render_gate73_markdown(all_doc: Mapping[str, Any]) -> str:
    """Render concise markdown report across completed Gate 73 stages (P1, P2, P3)."""
    def _f(v: Any, spec: str = ".4f") -> str:
        return "—" if v is None else format(float(v), spec)

    lines = [
        "# Gate 73: DiagExcised Blackwell NVFP4 Co-Design Scientific Proof",
        "",
        f"- **Commit:** `{all_doc.get('commit', 'unknown')}`  **Host:** `{all_doc.get('hostname', 'unknown')}`  **Device:** `{all_doc.get('device', 'unknown')}`",
        "",
    ]

    p1 = all_doc.get("p1")
    if isinstance(p1, Mapping):
        v1 = p1.get("verdict", {})
        lines.extend([
            "## Probe P1: Double-Jeopardy, Kurtosis Crossover & Storage Coupling",
            "",
            f"- `pass_p1_inversion`: `{v1.get('pass_p1_inversion')}`",
            f"- `p1_storage_outcome`: `{v1.get('p1_storage_outcome')}`",
            f"- `stop_p1_pos_ctrl_ok`: `{v1.get('stop_p1_pos_ctrl_ok')}`",
            "",
            "| Target | Arm | Off-diag B/pair | Q3 pair rel RMSE | Contact r | J50 all | J50 inter |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for tkey, tdoc in sorted((p1.get("targets") or {}).items()):
            for aname, arec in (tdoc.get("p1b_q3") or {}).items():
                bp = (arec.get("bytes") or {}).get("offdiag_bytes_per_pair")
                lines.append(
                    f"| `{tkey}` | `{aname}` | {_f(bp, '.2f')} | {_f(arec.get('pair_rel_rmse'))} | "
                    f"{_f(arec.get('dgram_contact_r'))} | {_f(arec.get('j50_all'))} | {_f(arec.get('j50_inter'))} |"
                )
        lines.append("")

    p2 = all_doc.get("p2")
    if isinstance(p2, Mapping):
        v2 = p2.get("verdict", {})
        lines.extend([
            "## Probe P2: Cracking the 66.64% TriAttn Amdahl Wall",
            "",
            f"- **Cells:** `{v2.get('total_cells')}`  **FP8 Ctrl All-Pass:** `{v2.get('ctrl_fp8_all_pass')}`  "
            f"**G68 Bug All-Fail:** `{v2.get('pos_ctrl_g68_all_fail')}`  **Best 1+1 MMA Arm:** `{v2.get('best_p2_1mma_arm')}`",
            "",
            "| Arm | Rule 7 (<=10x) | Rule B (<=1.25x) | Median Worst Ratio | Max Worst Ratio |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for aname in P2_ARMS:
            srec = (v2.get("summary") or {}).get(aname)
            if not srec:
                continue
            lines.append(
                f"| `{aname}` | {srec['rule7_pass']}/{srec['total']} | {srec['ruleB_pass']}/{srec['total']} | "
                f"{_f(srec.get('worst_ratio_med'), '.2f')}x | {_f(srec.get('worst_ratio_max'), '.2f')}x |"
            )
        lines.append("")

    p3 = all_doc.get("p3")
    if isinstance(p3, Mapping):
        sel = p3.get("selection", {})
        v3 = p3.get("p3b_verdict", {})
        lines.extend([
            "## Probe P3: L2 Residual-Energy Oracle & Level-3 E2E Verification",
            "",
            f"- **Selected Block Policy:** `{sel.get('best_block_policy')}` (`p* = {sel.get('p_star')}`)  "
            f"**Unified TriAttn Mode:** `{p3.get('p2_triattn_mode')}`  **P3-B Gate70 Verdict:** `{v3.get('verdict')}`",
            f"- **Oracle Flags:** `adaptive_winner_pass={v3.get('adaptive_winner_pass')}`  "
            f"`l2_channel_unified_pass={v3.get('l2_channel_unified_pass')}`  "
            f"`matched_random_pass={v3.get('matched_random_pass')}`  "
            f"`oracle_beats_random={v3.get('oracle_beats_random')}`",
            "",
        ])
        p3_rows = p3.get("p3b_rows") or []
        if p3_rows:
            lines.extend([
                "| Case | Model | Arm | Status | TM (dTM) | CA lDDT (dlDDT) | GlobalDockQ (dDQ) | Clashes/Bonds/Angles | RMSD vs ctrl |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | ---: |",
            ])
            for r in p3_rows:
                geom = (
                    f"{r.get('clashes_top')}/{r.get('bond_outliers_top')}/{r.get('angle_outliers_top')}"
                    if r.get("geometry_status") == "ok"
                    else "—"
                )
                tm_s = f"{_f(r.get('tm_score'))} ({_f(r.get('tm_delta_vs_control'), '+.4f')})"
                ld_s = f"{_f(r.get('lddt'))} ({_f(r.get('lddt_delta_vs_control'), '+.4f')})"
                dq_s = f"{_f(r.get('dockq_global'))} ({_f(r.get('dockq_delta_vs_control'), '+.4f')})"
                lines.append(
                    f"| `{r.get('case')}` | `{r.get('model')}` | `{r.get('arm')}` | `{r.get('status')}` | "
                    f"{tm_s} | {ld_s} | {dq_s} | {geom} | {_f(r.get('coord_rmsd_vs_control'), '.3f')} |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 73: Overnight Scientific Proof Harness for DiagExcised Blackwell NVFP4 Co-Design",
        allow_abbrev=False,
    )
    p.add_argument("--stage", default="all", choices=("check", "p1", "p2", "p3", "score", "all"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--cases", default="2k_30gd,4k_10fd")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--probe-recycle", type=int, default=1)
    p.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    p.add_argument(
        "--p3-policy",
        default=None,
        choices=(None, "l2_residual_block", "linf_g_ratio_block", "late_blocks", "early_blocks"),
    )
    p.add_argument("--p3-p-star", type=float, default=None)
    p.add_argument("--p3-triattn-mode", default=None, choices=(None, *P2_ONE_MMA_CANDIDATES))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="triton", choices=("triton", "torch"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=float, default=7200.0)
    p.add_argument("--usalign", type=str, default=DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--dockq-bin", type=str, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=None)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--score-python", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    # Hidden subprocess worker flags for P3-B E2E folds
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=SUPPORTED_MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="control_bf16", choices=P3B_ARMS, help=argparse.SUPPRESS)
    p.add_argument("--worker-p3-policy", default="l2_residual_block", help=argparse.SUPPRESS)
    p.add_argument("--worker-p3-p-star", type=float, default=0.20, help=argparse.SUPPRESS)
    p.add_argument("--worker-p3-triattn-mode", default="de_hybrid_fp8qk_nvfp4pv_w4", help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _run_p3_worker(args)

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    bad_m = [m for m in models if m not in SUPPORTED_MODELS]
    if bad_m:
        raise ValueError(f"unsupported --models {bad_m}; expected subset of {SUPPORTED_MODELS}")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    dev = torch.device(args.device)

    if args.dry:
        orig_pf, orig_pu, orig_tm, orig_ta = (
            trunk_gpu.pairformer_stack,
            trunk_gpu.pair_updates,
            trunk_gpu.triangle_multiplication,
            trunk_gpu.triangle_attention,
        )
        counts: dict[str, int] = {}
        with patch_gate73_trunk(build_p3b_arm("l2_channel_p20_unified"), counts):
            patched_ok = (
                trunk_gpu.pairformer_stack is not orig_pf
                and trunk_gpu.pair_updates is not orig_pu
                and trunk_gpu.triangle_multiplication is not orig_tm
                and trunk_gpu.triangle_attention is not orig_ta
            )
        restored_ok = (
            trunk_gpu.pairformer_stack is orig_pf
            and trunk_gpu.pair_updates is orig_pu
            and trunk_gpu.triangle_multiplication is orig_tm
            and trunk_gpu.triangle_attention is orig_ta
        )
        registries_ok = (
            len(P1A_ARMS) == 18
            and len(P1B_ARMS_2K) == 15
            and len(P1B_ARMS_4K) == 9
            and len(P2_ARMS) == 18
            and len(P3B_ARMS) == 4
        )
        passed = bool(patched_ok and restored_ok and registries_ok)
        args.out.mkdir(parents=True, exist_ok=True)
        dry_doc = {
            "gate": "gate73",
            "mode": "dry",
            "stage": args.stage,
            "hostname": socket.gethostname(),
            "models": models,
            "cases": cases_filter,
            "targets": [list(t) for t in _select_probe_targets(cases_filter, models)],
            "counts": {
                "p1a_arms": len(P1A_ARMS),
                "p1b_arms_2k": len(P1B_ARMS_2K),
                "p1b_arms_4k": len(P1B_ARMS_4K),
                "p2_arms": len(P2_ARMS),
                "p3b_arms": len(P3B_ARMS),
            },
            "patched_ok": patched_ok and restored_ok,
            "registries_ok": registries_ok,
            "passed": passed,
        }
        bench_driver._write_json_atomic(args.out / "dry_summary.json", dry_doc)
        print(f"wrote {args.out / 'dry_summary.json'}")
        return 0 if passed else 1

    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage == "check":
        res = run_stage_check(dev, args.out)
        return 0 if res["passed"] else 1

    p1_doc = None
    p2_doc = None
    p3_doc = None

    if args.stage in ("p1", "all"):
        p1_doc = run_stage_p1(args)
    elif (args.out / "gate73_p1.json").is_file():
        p1_doc = json.loads((args.out / "gate73_p1.json").read_text(encoding="utf-8"))

    if args.stage in ("p2", "all"):
        p2_doc = run_stage_p2(args)
    elif (args.out / "gate73_p2.json").is_file():
        p2_doc = json.loads((args.out / "gate73_p2.json").read_text(encoding="utf-8"))

    if args.stage == "score":
        p3_doc = run_stage_score(args)
    elif args.stage in ("p3", "all"):
        p3_doc = run_stage_p3(args, p2_result=p2_doc)
    elif (args.out / "gate73_p3.json").is_file():
        p3_doc = json.loads((args.out / "gate73_p3.json").read_text(encoding="utf-8"))

    all_doc: dict[str, Any] = {
        "gate": "gate73",
        "stage_requested": args.stage,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "p1": p1_doc,
        "p2": p2_doc,
        "p3": p3_doc,
    }
    bench_driver._write_json_atomic(args.out / "gate73_all.json", all_doc)
    md_text = render_gate73_markdown(all_doc)
    (args.out / "gate73_summary.md").write_text(md_text, encoding="utf-8")
    print(f"[gate73] wrote {args.out / 'gate73_all.json'} & {args.out / 'gate73_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
