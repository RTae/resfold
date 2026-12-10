"""Gate 67 Level-1/Level-2 discovery probe: GeoDEC (Geometric Residual Compensation) for 2D Pairformer Trunks.

Evaluates on real AlphaFold 3 (48 blocks, 11 passes) and Boltz-2 (64 blocks, 4 passes) Pairformer trunks
without editing ``src/``:
  - Part 1 (DiagExcised-2D Storage & Dirac-Spike Anatomy): Measures per-offset RMS (|i-j| = 0, 1, 2, 3..16, >16),
    inter-channel RMS spread before/after diagonal excision, and zero-rotation 2D-tiled per-channel quantization
    (``16x16``, ``32x32``, ``1x64``) across ``4b+0b``, ``4b+3b``, ``4b+4b``, and ``FP8`` vs Gate 66 controls.
  - Part 2 (TriMul Bilinear-DEC): Tests error localization and exact 4-term bilinear residual compensation
    (``a_base @ b_base^T + da @ b_base^T + a_base @ db^T + da @ db^T``) from ``DiagExcised`` ``Z_base`` + selective
    Host ``Z_res`` under ``NVFP4`` (deep regime) and ``INT8_1x64`` (shallow regime) across pair-level geometric
    selectors (``diag_band``, ``dgram_contact``, ``z_norm``, ``tile16_norm``), oracle, and random controls.
  - Part 3 (TriAttn Exact LSE Dual-Precision, LSE-DEC): Splits keys into salient ``K_sal`` (Host-refined exact
    ``BF16``) and background ``K_bg`` (``Z_base``-only ``BF16``, ``MXFP8``, ``NVFP4``, ``4x`` monopole-pooled
    ``MXFP8``, and ``SparseFold``-style zero-drop), merged via exact online log-sum-exp.
  - Part 4 (Full-Stack Q3 Replay & Multi-Recycle Q4 Contraction): Replays all 48/64 blocks comparing
    ``DiagExcised-2D`` + selective ``15%`` Host ``Z_res`` read-only refinement vs full ``int4_i8lo``/``R_32`` and
    uniform ``0%`` ``Z_res`` skip, plus logs multi-recycle intra-chain vs inter-chain ``delta_Z(r)`` and causal
    distogram stability.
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
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.attention_input_error import RULE_7_BAR, RULE_B_BAR  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _kurtosis,
    _null_mean,
    _patched_attrs,
    _project_trimul_slices,
    _query_gpu_stats,
    _ratio_record,
    _round_e4m3,
    _sampled_blocks,
    _select_top_mask,
    _trimul_epilogue,
    error_summary,
    per_vector_errors,
    quant_int8_sym,
    quant_mxfp8,
    quant_nvfp4,
    quant_uint4_max_anchored,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import (  # noqa: E402
    quant_nvfp4_per_channel,
)
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload  # noqa: E402
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    _cos_sim,
    _get_rot_cache,
    _rel_rmse,
    _slice_pair,
    quantize_pair_arm,
    quantize_pair_arm_chunked,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.fused_transition import fused_transition  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights  # noqa: E402
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import heads as boltz2_heads  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

DEFAULT_SAMPLE_ROWS = 32
DEFAULT_TRIMUL_ROWS = 48
DEFAULT_TRIATTN_ROWS = 24
DEFAULT_CHUNK_ROWS = 128
DEFAULT_SALIENT_FRACS = (0.05, 0.10, 0.15, 0.20)
DEFAULT_AF3_RECYCLES = 10
DEFAULT_BOLTZ2_RECYCLES = 3

# (diag_width, tile_r, tile_c, hi_fmt, lo_bits) for DiagExcised-2D pair storage arms.
# hi_fmt in {"int4", "fp8"}; lo_bits in {0, 3, 4}.
DIAG_EXCISED_SPECS: dict[str, tuple[int, int, int, str, int]] = {
    "de0_t16_i4_0lo": (0, 16, 16, "int4", 0),
    "de0_t32_i4_0lo": (0, 32, 32, "int4", 0),
    "de0_t16_fp8_0lo": (0, 16, 16, "fp8", 0),
    "de0_t16_i4_i3lo": (0, 16, 16, "int4", 3),
    "de0_t16_i4_i4lo": (0, 16, 16, "int4", 4),
    "de0_t32_i4_i4lo": (0, 32, 32, "int4", 4),
    "de0_1x64_i4_i4lo": (0, 1, 64, "int4", 4),
    "de1_t16_i4_i4lo": (1, 16, 16, "int4", 4),
    "de2_t16_i4_i4lo": (2, 16, 16, "int4", 4),
}

# Approximate off-diagonal bytes/pair (gpu_B, host_B, total_B) at C=128 (excluding O(N) Z_diag).
DIAG_EXCISED_BYTES: dict[str, tuple[float, float, float]] = {
    "de0_t16_i4_0lo": (65.0, 0.0, 65.0),
    "de0_t32_i4_0lo": (64.25, 0.0, 64.25),
    "de0_t16_fp8_0lo": (129.0, 0.0, 129.0),
    "de0_t16_i4_i3lo": (65.0, 49.0, 114.0),
    "de0_t16_i4_i4lo": (65.0, 65.0, 130.0),
    "de0_t32_i4_i4lo": (64.25, 64.25, 128.5),
    "de0_1x64_i4_i4lo": (68.0, 68.0, 136.0),
    "de1_t16_i4_i4lo": (65.0, 65.0, 130.0),
    "de2_t16_i4_i4lo": (65.0, 65.0, 130.0),
    # Gate 66 controls
    "raw_int4_g32_0lo": (72.0, 0.0, 72.0),
    "r32_int4_g32_0lo": (72.0, 0.0, 72.0),
    "r32_int4_i4lo": (72.0, 72.0, 144.0),
    "int4_i8lo_full": (72.0, 136.0, 208.0),
}

Q2_STORAGE_ARMS: tuple[str, ...] = (
    "raw_int4_g32_0lo",
    "r32_int4_g32_0lo",
    "r32_int4_i4lo",
    "int4_i8lo_full",
    "de0_t16_i4_0lo",
    "de0_t32_i4_0lo",
    "de0_t16_fp8_0lo",
    "de0_t16_i4_i3lo",
    "de0_t16_i4_i4lo",
    "de0_t32_i4_i4lo",
    "de0_1x64_i4_i4lo",
    "de1_t16_i4_i4lo",
    "de2_t16_i4_i4lo",
)

# (arm_full, arm_base, ro_mode, ro_salient_frac)
# ro_mode: "full" (use full Z_base+Z_res), "ro_none" (0% Z_res on read-only ops),
#          "ro_geodec" (selective Z_res on Z_diag + top-k% ||Z_base|| pairs on read-only ops).
Q3_GEODEC_SCHEDULES: dict[str, tuple[str, str, str, float]] = {
    "int4_i8lo_full": ("int4_i8lo_full", "raw_int4_g32_0lo", "full", 1.0),
    "r32_int4_i4lo": ("r32_int4_i4lo", "r32_int4_g32_0lo", "full", 1.0),
    "de0_t16_i4_0lo": ("de0_t16_i4_0lo", "de0_t16_i4_0lo", "full", 0.0),
    "de0_t16_i4_i3lo": ("de0_t16_i4_i3lo", "de0_t16_i4_0lo", "full", 1.0),
    "de0_t16_i4_i4lo": ("de0_t16_i4_i4lo", "de0_t16_i4_0lo", "full", 1.0),
    "de0_t32_i4_i4lo": ("de0_t32_i4_i4lo", "de0_t32_i4_0lo", "full", 1.0),
    "de0_t16_ro0_ctrl": ("de0_t16_i4_i4lo", "de0_t16_i4_0lo", "ro_none", 0.0),
    "de0_t16_geodec_ro15": ("de0_t16_i4_i4lo", "de0_t16_i4_0lo", "ro_geodec", 0.15),
}


class _StopAfterTrunkRecycles(Exception):
    """Stop Boltz-2 fold cleanly right after trunk recycling finishes."""


# ------------------------------------------------------------------ Part 1: DiagExcised-2D Quantizers & Anatomy


def _quant_tile_per_channel(
    vals: torch.Tensor,
    off_mask: torch.Tensor,
    *,
    fmt: str,
) -> torch.Tensor:
    """Quantize ``[n_tr, n_tc, tile_area, C]`` per-(tile, channel) using ONLY ``off_mask`` entries."""
    clean = torch.where(off_mask, vals, torch.zeros_like(vals))
    amax = clean.abs().amax(dim=2, keepdim=True)  # [n_tr, n_tc, 1, C]
    if fmt == "int4":
        qmax = float(kconst.RESIDUAL_PAIR_INT4_QMAX)  # 7.0
        s_f16 = (amax / qmax).clamp(
            min=kconst.RESIDUAL_PAIR_SCALE_FLOOR_LO, max=kconst.RESIDUAL_PAIR_FP16_MAX
        ).to(torch.float16)
        s = s_f16.to(torch.float32)
        safe_s = torch.where(s > 0.0, s, torch.ones_like(s))
        q = torch.where(s > 0.0, torch.round((clean / safe_s).clamp(-qmax, qmax)), torch.zeros_like(clean))
        dec = q * s
    elif fmt == "int3":
        qmax = 3.0  # signed 3-bit [-3, 3]
        s_f16 = (amax / qmax).clamp(
            min=kconst.RESIDUAL_PAIR_SCALE_FLOOR_LO, max=kconst.RESIDUAL_PAIR_FP16_MAX
        ).to(torch.float16)
        s = s_f16.to(torch.float32)
        safe_s = torch.where(s > 0.0, s, torch.ones_like(s))
        q = torch.where(s > 0.0, torch.round((clean / safe_s).clamp(-qmax, qmax)), torch.zeros_like(clean))
        dec = q * s
    elif fmt == "fp8":
        e_max = float(kconst.RESIDUAL_PAIR_E4M3_MAX)
        s_f16 = (amax / e_max).clamp(
            min=kconst.RESIDUAL_PAIR_SCALE_FLOOR_LO, max=kconst.RESIDUAL_PAIR_FP16_MAX
        ).to(torch.float16)
        s = s_f16.to(torch.float32)
        safe_s = torch.where(s > 0.0, s, torch.ones_like(s))
        q = _round_e4m3((clean / safe_s).clamp(-e_max, e_max))
        dec = torch.where(amax > 0.0, q * s, torch.zeros_like(clean))
    else:
        raise ValueError(f"unsupported tile format {fmt!r}")
    return torch.where(off_mask & (amax > 0.0), dec, torch.zeros_like(dec))


def quantize_diag_excised_2d(
    z: torch.Tensor,
    arm_name: str,
    *,
    row_offset: int = 0,
    valid_mask: torch.Tensor | None = None,
    diag_bf16: bool = True,
) -> torch.Tensor:
    """Quantize ``[R, N, C]`` pair slice with exact ``|i-j| <= w`` ``BF16`` diagonal + 2D per-channel off-diag."""
    if arm_name not in DIAG_EXCISED_SPECS:
        raise ValueError(f"unknown DiagExcised arm {arm_name!r}")
    diag_w, tile_r, tile_c, hi_fmt, lo_bits = DIAG_EXCISED_SPECS[arm_name]
    if z.ndim != 3:
        raise ValueError(f"expected [R, N, C] tensor, got {tuple(z.shape)}")
    r_cnt, n_cols, c_dim = z.shape
    xf = z.float()

    i_idx = torch.arange(row_offset, row_offset + r_cnt, device=xf.device)[:, None]
    j_idx = torch.arange(n_cols, device=xf.device)[None, :]
    is_diag = (i_idx - j_idx).abs() <= int(diag_w)
    if valid_mask is not None:
        vm = valid_mask.bool()
        off_mask = (~is_diag) & vm
    else:
        vm = None
        off_mask = ~is_diag

    pad_r = (-r_cnt) % tile_r
    pad_c = (-n_cols) % tile_c
    if pad_r or pad_c:
        xp = F.pad(xf, (0, 0, 0, pad_c, 0, pad_r))
        mp = F.pad(off_mask, (0, pad_c, 0, pad_r), value=False)
    else:
        xp = xf
        mp = off_mask

    n_tr = xp.shape[0] // tile_r
    n_tc = xp.shape[1] // tile_c
    # [n_tr, tile_r, n_tc, tile_c, C] -> [n_tr, n_tc, tile_r * tile_c, C]
    xt = xp.view(n_tr, tile_r, n_tc, tile_c, c_dim).permute(0, 2, 1, 3, 4).reshape(n_tr, n_tc, tile_r * tile_c, c_dim)
    mt = mp.view(n_tr, tile_r, n_tc, tile_c).permute(0, 2, 1, 3).reshape(n_tr, n_tc, tile_r * tile_c, 1)

    y_hi = _quant_tile_per_channel(xt, mt, fmt=hi_fmt)
    if lo_bits == 0:
        y_tot = y_hi
    elif lo_bits == 3:
        y_tot = y_hi + _quant_tile_per_channel(xt - y_hi, mt, fmt="int3")
    elif lo_bits == 4:
        y_tot = y_hi + _quant_tile_per_channel(xt - y_hi, mt, fmt="int4")
    else:
        raise AssertionError(f"unsupported lo_bits={lo_bits}")

    dec = (
        y_tot.view(n_tr, n_tc, tile_r, tile_c, c_dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(n_tr * tile_r, n_tc * tile_c, c_dim)[:r_cnt, :n_cols, :]
    )

    diag_vals = xf.to(torch.bfloat16).float() if diag_bf16 else xf
    out = torch.where(is_diag.unsqueeze(-1), diag_vals, dec)
    if vm is not None:
        out = torch.where(vm.unsqueeze(-1), out, torch.zeros_like(out))
    return out


def quantize_any_pair_arm(
    z: torch.Tensor,
    arm_name: str,
    *,
    row_offset: int = 0,
    valid_mask: torch.Tensor | None = None,
    rot_cache: dict[tuple[str, int], torch.Tensor] | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Unified dispatcher covering both Gate 66 controls and Gate 67 DiagExcised-2D arms."""
    if arm_name in DIAG_EXCISED_SPECS:
        return quantize_diag_excised_2d(z, arm_name, row_offset=row_offset, valid_mask=valid_mask)
    out = quantize_pair_arm(z, arm_name, rot_cache=rot_cache, seed=seed)
    if valid_mask is not None:
        out = torch.where(valid_mask.bool().unsqueeze(-1), out, torch.zeros_like(out))
    return out


def quantize_any_pair_arm_chunked(
    z: torch.Tensor,
    arm_name: str,
    *,
    valid_mask: torch.Tensor | None = None,
    rot_cache: dict[tuple[str, int], torch.Tensor] | None = None,
    seed: int = 0,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Chunked row-band quantizer keeping ``DiagExcised-2D`` tile boundaries aligned to ``tile_r``."""
    target_dtype = z.dtype if out_dtype is None else out_dtype
    if arm_name not in DIAG_EXCISED_SPECS:
        out = quantize_pair_arm_chunked(
            z, arm_name, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows, out_dtype=target_dtype,
        )
        if valid_mask is not None:
            out.mul_(valid_mask.bool().unsqueeze(-1).to(out.dtype))
        return out
    _, tile_r, _, _, _ = DIAG_EXCISED_SPECS[arm_name]
    step = max(tile_r, (chunk_rows // tile_r) * tile_r)
    n_rows = int(z.shape[0])
    out = torch.empty(z.shape, device=z.device, dtype=target_dtype)
    for r0 in range(0, n_rows, step):
        r1 = min(r0 + step, n_rows)
        vm_sub = None if valid_mask is None else valid_mask[r0:r1]
        out[r0:r1].copy_(
            quantize_diag_excised_2d(z[r0:r1], arm_name, row_offset=r0, valid_mask=vm_sub).to(target_dtype)
        )
    return out


def diag_dirac_anatomy(z_valid: torch.Tensor) -> dict[str, Any]:
    """Measure per-offset RMS and channel RMS spread before vs after excising |i-j| <= w (w=0,1,2)."""
    n = int(z_valid.shape[0])
    step = max(1, n // 256)
    idx = torch.arange(0, n, step, device=z_valid.device)
    grid = z_valid[idx][:, idx].float()
    diff = (idx[:, None] - idx[None, :]).abs()

    def _rms(t: torch.Tensor) -> float:
        return round(float(t.square().mean().clamp_min(1e-12).sqrt().item()), 4) if t.numel() else 0.0

    # Exact diagonal offsets from full z_valid (small O(N) slices) so step > 1 never skips |i-j|=1,2!
    d0 = torch.diagonal(z_valid, offset=0, dim1=0, dim2=1).t().float()  # [N, C]
    d1 = torch.diagonal(z_valid, offset=1, dim1=0, dim2=1).t().float() if n > 1 else d0[:0]
    d2 = torch.diagonal(z_valid, offset=2, dim1=0, dim2=1).t().float() if n > 2 else d0[:0]
    band_3_16 = grid[(diff >= 3) & (diff <= 16)]
    far_gt16 = grid[diff > 16]

    def _ch_spread(t: torch.Tensor) -> dict[str, float]:
        if t.numel() == 0:
            return {"ch_rms_max": 0.0, "ch_rms_min": 0.0, "ch_rms_ratio": 1.0, "global_kurt": 0.0}
        c_rms = t.square().mean(dim=0).clamp_min(1e-12).sqrt()
        c_max = float(c_rms.max().item())
        c_min = float(c_rms.min().item())
        return {
            "ch_rms_max": round(c_max, 4),
            "ch_rms_min": round(c_min, 4),
            "ch_rms_ratio": round(c_max / max(c_min, 1e-6), 3),
            "global_kurt": _kurtosis(t),
        }

    # Combine sampled grid with exact d0/d1/d2 to compute accurate full vs excised stats.
    all_flat = grid.reshape(-1, z_valid.shape[-1])
    off_w0 = grid[diff > 0]
    off_w1 = grid[diff > 1]
    off_w2 = grid[diff > 2]

    d0_rms = _rms(d0)
    d1_rms = _rms(d1)
    far_rms = _rms(far_gt16)
    return {
        "rms_d0": d0_rms,
        "rms_d1": d1_rms,
        "rms_d2": _rms(d2),
        "rms_d3_16": _rms(band_3_16),
        "rms_gt16": far_rms,
        "dirac_spike_d0_over_d1": round(d0_rms / max(d1_rms, 1e-6), 3),
        "dirac_spike_d0_over_far": round(d0_rms / max(far_rms, 1e-6), 3),
        "all": _ch_spread(all_flat),
        "excised_w0": _ch_spread(off_w0),
        "excised_w1": _ch_spread(off_w1),
        "excised_w2": _ch_spread(off_w2),
    }


def evaluate_diag_excised_q2(
    z_valid: torch.Tensor,
    *,
    ta_w=None,
    spl_w=None,
    tr_w=None,
    ta_fast_variance: bool = False,
    spl_fast_variance: bool = False,
    tr_fast_variance: bool = False,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    seed: int = 1,
    arms: Sequence[str] = Q2_STORAGE_ARMS,
) -> dict[str, Any]:
    """Evaluate Q2 reconstruction (full/off-diag/diag) and projection drift vs BF16-ULP null."""
    n_v = int(z_valid.shape[0])
    # Align sample rows to 32 so 16x16 and 32x32 tiles are unclipped on the top band.
    r_cnt = min(max(32, int(sample_rows)), n_v)
    z_ref = z_valid[:r_cnt].float()
    valid_vec = torch.ones((r_cnt, n_v), device=z_ref.device, dtype=torch.bool)
    i_idx = torch.arange(r_cnt, device=z_ref.device)[:, None]
    j_idx = torch.arange(n_v, device=z_ref.device)[None, :]
    is_diag0 = i_idx == j_idx
    rot_cache = _get_rot_cache(z_ref.device, seed=0)

    def _proj_triattn(z_t: torch.Tensor) -> torch.Tensor:
        return layer_norm_linear(
            z_t, ta_w.norm_scale.float(), ta_w.norm_offset.float(), ta_w.pair_bias.float(),
            fast_variance=ta_fast_variance, backend="torch",
        ).float()

    def _proj_single_logits(z_t: torch.Tensor) -> torch.Tensor:
        return layer_norm_linear(
            z_t, spl_w.norm_scale.float(), spl_w.norm_offset.float(), spl_w.projection.float(),
            fast_variance=spl_fast_variance, backend="torch",
        ).float()

    def _proj_transition(z_t: torch.Tensor) -> torch.Tensor:
        ns = tr_w.norm_scale.float() if tr_w.norm_scale is not None else None
        no = tr_w.norm_offset.float() if tr_w.norm_offset is not None else None
        return fused_transition(
            z_t, ns, no, tr_w.glu.float(), tr_w.output.float(),
            activation="swish", fast_variance=tr_fast_variance, backend="torch", residual=False,
        ).float()

    refs: dict[str, torch.Tensor] = {"z": z_ref}
    proj_fns: dict[str, Any] = {}
    if ta_w is not None:
        proj_fns["triattn_bias"] = _proj_triattn
        refs["triattn_bias"] = _proj_triattn(z_ref)
    if spl_w is not None:
        proj_fns["single_pair_logits"] = _proj_single_logits
        refs["single_pair_logits"] = _proj_single_logits(z_ref)
    if tr_w is not None:
        proj_fns["pair_transition"] = _proj_transition
        refs["pair_transition"] = _proj_transition(z_ref)

    null_lists: dict[str, list[dict[str, float]]] = {k: [] for k in refs}
    for s_idx in range(3):
        g = torch.Generator(device=z_ref.device).manual_seed(seed * 197 + s_idx)
        zn = _bf16_ulp_noise(z_ref, g)
        null_lists["z"].append(error_summary(per_vector_errors(zn, z_ref, valid_vec)))
        for p_name, p_fn in proj_fns.items():
            null_lists[p_name].append(error_summary(per_vector_errors(p_fn(zn), refs[p_name], valid_vec)))
    null_means = {k: _null_mean(v) for k, v in null_lists.items()}

    arm_out: dict[str, Any] = {}
    for arm in arms:
        z_hat = quantize_any_pair_arm(z_ref, arm, row_offset=0, rot_cache=rot_cache, seed=0)
        rec: dict[str, Any] = {
            "bytes": DIAG_EXCISED_BYTES[arm],
            "z_rel_rmse_full": _rel_rmse(z_hat, z_ref),
            "z_rel_rmse_offdiag": _rel_rmse(z_hat[~is_diag0], z_ref[~is_diag0]),
            "z_rel_rmse_diag": _rel_rmse(z_hat[is_diag0], z_ref[is_diag0]),
            "z_vs_null": _ratio_record(per_vector_errors(z_hat, z_ref, valid_vec), null_means["z"]),
        }
        for p_name, p_fn in proj_fns.items():
            rec[p_name] = _ratio_record(per_vector_errors(p_fn(z_hat), refs[p_name], valid_vec), null_means[p_name])
        arm_out[arm] = rec

    return {"sample_rows": r_cnt, "n_valid": n_v, "arms": arm_out}


# ------------------------------------------------------------------ Part 2: TriMul Bilinear-DEC


def build_pair_salient_mask(
    n_v: int,
    *,
    selector: str,
    frac: float,
    z_norm_2d: torch.Tensor,
    dgram_contact: torch.Tensor | None,
    device: torch.device,
    seed: int = 0,
) -> torch.Tensor:
    """Build symmetric/pair-level boolean mask ``[N_v, N_v]`` selecting ``frac`` salient pairs."""
    if frac <= 0.0:
        return torch.zeros((n_v, n_v), device=device, dtype=torch.bool)
    if frac >= 1.0:
        return torch.ones((n_v, n_v), device=device, dtype=torch.bool)

    idx = torch.arange(n_v, device=device)
    diff = (idx[:, None] - idx[None, :]).abs()

    if selector == "diag_band":
        # Choose half-width w so band area ~= frac * N_v^2.
        w = max(0, int(round(0.5 * frac * n_v)))
        return diff <= w

    if selector == "dgram_contact":
        score = dgram_contact.to(device=device, dtype=torch.float32) if dgram_contact is not None else (-diff.float())
        return _select_top_mask(score.reshape(-1), frac, dim=0).view(n_v, n_v)

    if selector == "z_norm":
        return _select_top_mask(z_norm_2d.float().reshape(-1), frac, dim=0).view(n_v, n_v)

    if selector == "diag_plus_norm":
        # Always protect |i-j| <= 4 + remaining budget from ||Z_base||.
        diag_m = diff <= 4
        diag_frac = float(diag_m.float().mean().item())
        rem_frac = max(0.0, frac - diag_frac)
        if rem_frac <= 0.0:
            return diag_m
        score = z_norm_2d.float().masked_fill(diag_m, -1e30)
        rem_m = _select_top_mask(score.reshape(-1), rem_frac, dim=0).view(n_v, n_v)
        return diag_m | rem_m

    if selector == "tile16_norm":
        tile = 16
        pad = (-n_v) % tile
        zp = F.pad(z_norm_2d.float(), (0, pad, 0, pad), value=0.0) if pad else z_norm_2d.float()
        nt = zp.shape[0] // tile
        tile_score = zp.view(nt, tile, nt, tile).square().mean(dim=(1, 3)).sqrt()  # [nt, nt]
        tmask = _select_top_mask(tile_score.reshape(-1), frac, dim=0).view(nt, 1, nt, 1)
        full = tmask.expand(nt, tile, nt, tile).reshape(nt * tile, nt * tile)
        return full[:n_v, :n_v].contiguous()

    if selector == "random":
        g = torch.Generator(device=device).manual_seed(seed * 7919 + int(round(frac * 1000)))
        rnd = torch.rand((n_v, n_v), generator=g, device=device, dtype=torch.float32)
        return _select_top_mask(rnd.reshape(-1), frac, dim=0).view(n_v, n_v)

    raise ValueError(f"unknown pair selector {selector!r}")


def bilinear_dec_contraction(
    l_q: torch.Tensor,
    r_q: torch.Tensor,
    delta_l: torch.Tensor,
    delta_r: torch.Tensor,
) -> torch.Tensor:
    """Exact 4-term bilinear DEC contraction: ``(l_q + dl)(r_q + dr)^T`` over ``[C, R, K] x [C, N, K]``."""
    return (
        torch.bmm(l_q, r_q.transpose(1, 2))
        + torch.bmm(delta_l, r_q.transpose(1, 2))
        + torch.bmm(l_q, delta_r.transpose(1, 2))
        + torch.bmm(delta_l, delta_r.transpose(1, 2))
    )


def evaluate_trimul_bilinear_dec(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    dgram_contact: torch.Tensor | None = None,
    z_base_arm: str = "de0_t16_i4_0lo",
    salient_fracs: Sequence[float] = DEFAULT_SALIENT_FRACS,
    sample_rows: int = DEFAULT_TRIMUL_ROWS,
    c_chunk: int = 16,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate TriMul error localization and Bilinear-DEC from ``Z_base`` + selective Host ``Z_res``."""
    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    # Exact BF16 Z projections and reference contraction.
    l_ex, r_ex, x_rows_ex, _ = _project_trimul_slices(
        act, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance,
    )
    c_dim = l_ex.shape[0]
    raw_ref = torch.empty((c_dim, r_cnt, n_v), device=act.device, dtype=torch.float32)
    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        raw_ref[c0:c1] = torch.bmm(l_ex[c0:c1].float(), r_ex[c0:c1].float().transpose(1, 2))

    # Z_base projections (GPU-only DiagExcised 4-bit, zero Host Z_res fetch!).
    act_base = quantize_any_pair_arm_chunked(
        act, z_base_arm, valid_mask=(pair_mask > 0.5), chunk_rows=DEFAULT_CHUNK_ROWS, out_dtype=act.dtype,
    )
    l_zb, r_zb, x_rows_zb, _ = _project_trimul_slices(
        act_base, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance,
    )
    z_norm_2d = act_base[valid_idx][:, valid_idx].float().norm(dim=-1)  # [N_v, N_v]
    # Post-LN gated operand norm ||r_zb||_2 per pair (i,j), aligned with pair coordinates.
    r_zb_norm = r_zb.float().norm(dim=0)  # [j, k] if outgoing else [j, k] from (k, j)
    gate_norm_2d = r_zb_norm if outgoing else r_zb_norm.t().contiguous()
    del act_base, r_zb_norm
    # Calibrated BF16 ULP null on operands l_ex, r_ex (matching Gate 60).
    raw_nulls = [torch.empty_like(raw_ref) for _ in range(3)]
    for s_idx in range(3):
        g_l = torch.Generator(device=act.device).manual_seed(seed * 1009 + s_idx * 17)
        g_r = torch.Generator(device=act.device).manual_seed(seed * 1009 + s_idx * 17 + 7)
        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            raw_nulls[s_idx][c0:c1] = torch.bmm(
                _bf16_ulp_noise(l_ex[c0:c1], g_l), _bf16_ulp_noise(r_ex[c0:c1], g_r).transpose(1, 2)
            )

    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    raw_ref_rnc = raw_ref.movedim(0, -1).contiguous()
    blk_ref = _trimul_epilogue(raw_ref, x_rows_ex, w, fast_variance=fast_variance)
    null_raw = _null_mean([error_summary(per_vector_errors(rn.movedim(0, -1), raw_ref_rnc, valid_vec)) for rn in raw_nulls])
    null_blk = _null_mean([
        error_summary(per_vector_errors(_trimul_epilogue(rn, x_rows_ex, w, fast_variance=fast_variance), blk_ref, valid_vec))
        for rn in raw_nulls
    ])
    del raw_nulls

    # Precompute pair-level salient masks once for all selectors x fracs.
    pair_selectors = (
        "diag_band",
        "dgram_contact",
        "gate_norm",
        "tile16_gate",
        "z_norm",
        "diag_plus_norm",
        "tile16_norm",
        "random",
    )
    masks_2d: dict[tuple[str, float], torch.Tensor] = {}
    for sel in pair_selectors:
        for frac in salient_fracs:
            score_src = gate_norm_2d if sel in ("gate_norm", "tile16_gate") else z_norm_2d
            sel_eff = "z_norm" if sel == "gate_norm" else ("tile16_norm" if sel == "tile16_gate" else sel)
            masks_2d[(sel, float(frac))] = build_pair_salient_mask(
                n_v, selector=sel_eff, frac=float(frac), z_norm_2d=score_src,
                dgram_contact=dgram_contact, device=act.device, seed=seed,
            )

    # Error localization energy capture on r_ex vs r_nvfp4(r_zb) and r_int8(r_zb).
    loc_summary: dict[str, dict[str, dict[str, float]]] = {}
    arms_out: dict[str, Any] = {}

    for bulk_name, q_fn in (
        ("zbase_bf16", lambda t: t.float()),
        ("zbase_nvfp4", lambda t: quant_nvfp4_per_channel(t.float(), 16).float()),
        ("zbase_int8_1x64", lambda t: quant_int8_sym(t.float(), 64).float()),
    ):
        raw_k0 = torch.empty_like(raw_ref)
        err2_total = 0.0
        err2_captured: dict[tuple[str, float], float] = {(s, float(f)): 0.0 for s in pair_selectors for f in salient_fracs}
        err2_oracle: dict[float, float] = {float(f): 0.0 for f in salient_fracs}

        # Allocate outputs for each (selector, frac) + elem_oracle
        arm_raws: dict[str, torch.Tensor] = {}
        for sel in pair_selectors:
            for frac in salient_fracs:
                arm_raws[f"{bulk_name}__{sel}__k{int(round(frac * 100)):02d}"] = torch.empty_like(raw_ref)
        for frac in salient_fracs:
            arm_raws[f"{bulk_name}__elem_oracle__k{int(round(frac * 100)):02d}"] = torch.empty_like(raw_ref)

        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            le = l_ex[c0:c1].float()
            re = r_ex[c0:c1].float()
            lq = q_fn(l_zb[c0:c1])
            rq = q_fn(r_zb[c0:c1])

            dl_full = le - lq  # [cc, R, N_v]
            dr_full = re - rq  # [cc, N_v, N_v]
            base_mm = torch.bmm(lq, rq.transpose(1, 2))
            raw_k0[c0:c1] = base_mm

            dr2 = dr_full.square().sum(dim=0)  # [j, k] (pair (j,k) if outgoing else pair (k,j))
            dr2_pair = dr2 if outgoing else dr2.t()
            err2_total += float(dr2_pair.sum().item())

            for sel in pair_selectors:
                for frac in salient_fracs:
                    m2 = masks_2d[(sel, float(frac))]
                    err2_captured[(sel, float(frac))] += float(dr2_pair[m2].sum().item())
                    # Align mask with right[c, j, k] and left[c, i_row, k] pair coordinates.
                    m_r = (m2 if outgoing else m2.t()).float().unsqueeze(0)
                    m_l = (m2[row_pos] if outgoing else m2.t()[row_pos]).float().unsqueeze(0)
                    dl = dl_full * m_l
                    dr = dr_full * m_r
                    key = f"{bulk_name}__{sel}__k{int(round(frac * 100)):02d}"
                    arm_raws[key][c0:c1] = (
                        base_mm
                        + torch.bmm(dl, rq.transpose(1, 2))
                        + torch.bmm(lq, dr.transpose(1, 2))
                        + torch.bmm(dl, dr.transpose(1, 2))
                    )

            # Element-wise oracle upper bound per channel (matches Gate 60c style).
            dl_abs = dl_full.abs().flatten(1)
            dr_abs = dr_full.abs().flatten(1)
            for frac in salient_fracs:
                ml_e = _select_top_mask(dl_abs, float(frac), dim=-1).view_as(dl_full).float()
                mr_e = _select_top_mask(dr_abs, float(frac), dim=-1).view_as(dr_full).float()
                err2_oracle[float(frac)] += float((dr_full.square() * mr_e).sum().item())
                dl = dl_full * ml_e
                dr = dr_full * mr_e
                key = f"{bulk_name}__elem_oracle__k{int(round(frac * 100)):02d}"
                arm_raws[key][c0:c1] = (
                    base_mm
                    + torch.bmm(dl, rq.transpose(1, 2))
                    + torch.bmm(lq, dr.transpose(1, 2))
                    + torch.bmm(dl, dr.transpose(1, 2))
                )

        # Record k=0 baseline for this bulk mode (using x_rows_zb for pure Z_base epilogue and x_rows_ex for exact).
        raw_err0 = per_vector_errors(raw_k0.movedim(0, -1), raw_ref_rnc, valid_vec)
        blk_err0 = per_vector_errors(_trimul_epilogue(raw_k0, x_rows_zb, w, fast_variance=fast_variance), blk_ref, valid_vec)
        arms_out[f"{bulk_name}__k00"] = {
            "raw_vs_null": _ratio_record(raw_err0, null_raw),
            "block_vs_null": _ratio_record(blk_err0, null_blk),
        }

        for key, raw_t in arm_raws.items():
            r_err = per_vector_errors(raw_t.movedim(0, -1), raw_ref_rnc, valid_vec)
            b_err = per_vector_errors(_trimul_epilogue(raw_t, x_rows_ex, w, fast_variance=fast_variance), blk_ref, valid_vec)
            arms_out[key] = {
                "raw_vs_null": _ratio_record(r_err, null_raw),
                "block_vs_null": _ratio_record(b_err, null_blk),
            }
        del arm_raws, raw_k0

        denom = max(err2_total, 1e-12)
        loc_summary[bulk_name] = {
            sel: {f"k{int(round(f * 100)):02d}": round(err2_captured[(sel, float(f))] / denom, 4) for f in salient_fracs}
            for sel in pair_selectors
        }
        loc_summary[bulk_name]["elem_oracle"] = {
            f"k{int(round(f * 100)):02d}": round(err2_oracle[float(f)] / denom, 4) for f in salient_fracs
        }

    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "outgoing": bool(outgoing),
        "error_energy_capture": loc_summary,
        "arms": arms_out,
    }


# ------------------------------------------------------------------ Part 3: TriAttn Exact LSE-DEC


def _lse_merge(
    o_sal: torch.Tensor,
    lse_sal: torch.Tensor,
    o_bg: torch.Tensor,
    lse_bg: torch.Tensor,
) -> torch.Tensor:
    """Exact log-sum-exp merge of two disjoint key partitions ``[R, H, Q, D]`` and ``[R, H, Q, 1]``."""
    m = torch.maximum(lse_sal, lse_bg)
    # Guard against rows where both partitions are -inf (no valid keys).
    finite_m = torch.isfinite(m)
    m_safe = torch.where(finite_m, m, torch.zeros_like(m))
    w_sal = torch.where(torch.isfinite(lse_sal), torch.exp(lse_sal - m_safe), torch.zeros_like(lse_sal))
    w_bg = torch.where(torch.isfinite(lse_bg), torch.exp(lse_bg - m_safe), torch.zeros_like(lse_bg))
    denom = (w_sal + w_bg).clamp_min(1e-30)
    return (w_sal * o_sal + w_bg * o_bg) / denom


def lse_dual_precision_attn(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_ex: torch.Tensor,
    q_bg: torch.Tensor,
    k_bg: torch.Tensor,
    v_bg: torch.Tensor,
    bias_bg: torch.Tensor,
    sal_mask: torch.Tensor,
    *,
    key_mask_sub: torch.Tensor | None = None,
    bg_mode: str = "exact",
    pool_stride: int = 4,
    row_chunk: int = 8,
) -> torch.Tensor:
    """Exact online LSE dual-precision attention merging ``K_sal`` (exact) and ``K_bg`` (low-bit / pooled / drop).

    Shapes: ``q, k, v`` are ``[R, H, N_v, D]``, ``bias`` is ``[H, N_v, N_v]``, ``sal_mask`` is ``[H, N_v, N_v]`` bool.
    In ``pool_fp8`` mode, ``K`` and ``V`` are pre-pooled once per row (``O(N)`` shared across queries) while the
    pooled bias excludes ``K_sal`` and weights each bin by ``+log(count)`` for exact monopole mass conservation.
    """
    r_cnt, h, n_v, d = q_ex.shape
    scale = d**-0.5
    out = torch.empty((r_cnt, h, n_v, d), device=q_ex.device, dtype=torch.float32)

    sal_m = sal_mask.bool()  # [H, Q, K]
    bg_m = ~sal_m
    b_ex_f = bias_ex.float()
    b_bg_f = bias_bg.float()

    pad_k = (-n_v) % pool_stride
    n_bins = (n_v + pad_k) // pool_stride
    if bg_mode == "pool_fp8":
        # Real token count per bin (guards tail bin from 1/pool_stride shrinkage).
        tok_valid = F.pad(torch.ones((n_v,), device=q_ex.device, dtype=torch.float32), (0, pad_k), value=0.0)
        tok_bin_cnt = tok_valid.view(n_bins, pool_stride).sum(dim=-1).clamp_min(1.0)  # [n_bins]
        bg_pad = F.pad(bg_m, (0, pad_k), value=False).view(h, n_v, n_bins, pool_stride)
        bin_cnt = bg_pad.float().sum(dim=-1)  # [H, Q, n_bins]
        bin_valid = bin_cnt > 0.0
        log_cnt = torch.where(bin_valid, torch.log(bin_cnt.clamp_min(1.0)), torch.full_like(bin_cnt, float("-inf")))
        b_pad = F.pad(b_bg_f, (0, pad_k), value=0.0).view(h, n_v, n_bins, pool_stride)
        b_pool = (b_pad * bg_pad.float()).sum(dim=-1) / bin_cnt.clamp_min(1.0)  # [H, Q, n_bins]
        b_pool = torch.where(bin_valid, b_pool + log_cnt, torch.full_like(b_pool, float("-inf")))

    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        km = None if key_mask_sub is None else key_mask_sub[r0:r1, None, None, :].bool()
        sal_cur = sal_m[None] if km is None else (sal_m[None] & km)
        bg_cur = bg_m[None] if km is None else (bg_m[None] & km)

        # 1. Exact salient partition
        s_sal = torch.einsum("bhqd,bhkd->bhqk", q_ex[r0:r1].float(), k_ex[r0:r1].float()) * scale + b_ex_f[None]
        s_sal = s_sal.masked_fill(~sal_cur, float("-inf"))
        has_sal = sal_cur.any(dim=-1, keepdim=True)
        lse_sal = torch.where(has_sal, torch.logsumexp(s_sal, dim=-1, keepdim=True), torch.full_like(s_sal[..., :1], float("-inf")))
        p_sal = torch.where(has_sal, torch.exp(s_sal - torch.where(has_sal, lse_sal, torch.zeros_like(lse_sal))), torch.zeros_like(s_sal))
        o_sal = torch.einsum("bhqk,bhkd->bhqd", p_sal, v_ex[r0:r1].float())

        if bg_mode == "zerodrop":
            out[r0:r1] = o_sal
            continue

        # 2. Background partition
        if bg_mode == "pool_fp8":
            kb = k_bg[r0:r1].float()
            vb = v_bg[r0:r1].float()
            if km is not None:
                km_f = km.squeeze(2).unsqueeze(-1).float()  # [rc, 1, N_v, 1]
                kb = kb * km_f
                vb = vb * km_f
                km_pad = F.pad(km.squeeze(2).float(), (0, pad_k), value=0.0).view(r1 - r0, 1, n_bins, pool_stride)
                denom_kv = km_pad.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                denom_kv = tok_bin_cnt.view(1, 1, n_bins, 1)
            if pad_k:
                kb = F.pad(kb, (0, 0, 0, pad_k))
                vb = F.pad(vb, (0, 0, 0, pad_k))
            k_pool = quant_mxfp8(kb.view(r1 - r0, h, n_bins, pool_stride, d).sum(dim=3) / denom_kv, group_size=32)
            v_pool = quant_mxfp8(vb.view(r1 - r0, h, n_bins, pool_stride, d).sum(dim=3) / denom_kv, group_size=32)
            s_bg = torch.einsum("rhqd,rhmd->rhqm", q_bg[r0:r1].float(), k_pool) * scale + b_pool[None]
            if km is not None:
                bin_km = km_pad.sum(dim=-1) > 0.0  # [rc, 1, n_bins]
                s_bg = s_bg.masked_fill(~bin_km.unsqueeze(2), float("-inf"))
            has_bg = torch.isfinite(s_bg).any(dim=-1, keepdim=True)
            lse_bg = torch.where(has_bg, torch.logsumexp(s_bg, dim=-1, keepdim=True), torch.full_like(s_bg[..., :1], float("-inf")))
            p_bg = torch.where(has_bg, torch.exp(s_bg - torch.where(has_bg, lse_bg, torch.zeros_like(lse_bg))), torch.zeros_like(s_bg))
            o_bg = torch.einsum("rhqm,rhmd->rhqd", p_bg, v_pool)
        else:
            s_bg = torch.einsum("bhqd,bhkd->bhqk", q_bg[r0:r1].float(), k_bg[r0:r1].float()) * scale + b_bg_f[None]
            s_bg = s_bg.masked_fill(~bg_cur, float("-inf"))
            has_bg = bg_cur.any(dim=-1, keepdim=True)
            lse_bg = torch.where(has_bg, torch.logsumexp(s_bg, dim=-1, keepdim=True), torch.full_like(s_bg[..., :1], float("-inf")))
            p_bg = torch.where(has_bg, torch.exp(s_bg - torch.where(has_bg, lse_bg, torch.zeros_like(lse_bg))), torch.zeros_like(s_bg))
            o_bg = torch.einsum("bhqk,bhkd->bhqd", p_bg, v_bg[r0:r1].float())

        out[r0:r1] = _lse_merge(o_sal, lse_sal, o_bg, lse_bg)

    return out


def build_triattn_salient_key_mask(
    bias_v: torch.Tensor,
    *,
    selector: str,
    frac: float,
    dgram_contact: torch.Tensor | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Build ``[H, N_v, N_v]`` boolean key mask selecting ``frac`` salient keys per query."""
    h, n_v, _ = bias_v.shape
    dev = bias_v.device
    if frac <= 0.0:
        return torch.zeros((h, n_v, n_v), device=dev, dtype=torch.bool)
    if frac >= 1.0:
        return torch.ones((h, n_v, n_v), device=dev, dtype=torch.bool)

    if selector == "bias_top":
        return _select_top_mask(bias_v.float(), frac, dim=-1)

    if selector == "bias_tile16":
        tile_k = 16
        pad_k = (-n_v) % tile_k
        bp = F.pad(bias_v.float(), (0, pad_k), value=float("-inf")) if pad_k else bias_v.float()
        nk = bp.shape[-1] // tile_k
        t_score = bp.view(h, n_v, nk, tile_k).amax(dim=-1)  # [H, N_v, nk]
        t_mask = _select_top_mask(t_score, frac, dim=-1).unsqueeze(-1).expand(h, n_v, nk, tile_k)
        return t_mask.reshape(h, n_v, nk * tile_k)[..., :n_v].contiguous()

    if selector == "dgram_contact":
        if dgram_contact is not None:
            sc = dgram_contact.to(device=dev, dtype=torch.float32)
        else:
            idx = torch.arange(n_v, device=dev)
            sc = -(idx[:, None] - idx[None, :]).abs().float()
        m2 = _select_top_mask(sc, frac, dim=-1)  # [N_v, N_v]
        return m2.unsqueeze(0).expand(h, -1, -1).contiguous()

    if selector == "diag_plus_bias":
        idx = torch.arange(n_v, device=dev)
        diag_m = ((idx[:, None] - idx[None, :]).abs() <= 16).unsqueeze(0).expand(h, -1, -1)
        k_tot = max(1, min(n_v, int(round(frac * n_v))))
        # Rank diagonal keys first, fill remaining budget by bias_v.
        score = bias_v.float() + diag_m.float() * 1e4
        return _select_top_mask(score, k_tot / float(n_v), dim=-1)

    if selector == "random":
        g = torch.Generator(device=dev).manual_seed(seed * 6151 + int(round(frac * 1000)))
        rnd = torch.rand((h, n_v, n_v), generator=g, device=dev, dtype=torch.float32)
        return _select_top_mask(rnd, frac, dim=-1)

    raise ValueError(f"unknown TriAttn selector {selector!r}")


def evaluate_triattn_lse_dec(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    dgram_contact: torch.Tensor | None = None,
    z_base_arm: str = "de0_t16_i4_0lo",
    salient_fracs: Sequence[float] = DEFAULT_SALIENT_FRACS,
    sample_rows: int = DEFAULT_TRIATTN_ROWS,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate exact LSE Dual-Precision TriAttn merging Host-refined ``K_sal`` with ``Z_base``-only ``K_bg``."""
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads

    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    def _project_qkv_bias(z_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_full = torch.empty((heads, n, n), device=z_grid.device, dtype=z_grid.dtype)
        layer_norm_linear(
            z_grid, w.norm_scale, w.norm_offset, w.pair_bias,
            out=b_full.permute(1, 2, 0), fast_variance=fast_variance, backend="torch",
        )
        b_eff = b_full.transpose(-1, -2) if (transpose and not bias_from_untransposed) else b_full
        b_v = b_eff[:, valid_idx][:, :, valid_idx].contiguous()
        w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(z_grid.dtype).contiguous()
        rows = z_grid.transpose(0, 1)[row_idx][:, valid_idx] if transpose else z_grid[row_idx][:, valid_idx]
        proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_variance, backend="torch")
        q_s, k_s, v_s = proj.split(hd, dim=-1)
        q_s = q_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        k_s = k_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        v_s = v_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        return q_s, k_s, v_s, b_v

    q_ex, k_ex, v_ex, b_ex = _project_qkv_bias(act)
    act_base = quantize_any_pair_arm_chunked(
        act, z_base_arm, valid_mask=(pair_mask > 0.5), chunk_rows=DEFAULT_CHUNK_ROWS, out_dtype=act.dtype,
    )
    q_zb, k_zb, v_zb, b_zb = _project_qkv_bias(act_base)
    del act_base

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_sub = km_raw[row_idx][:, valid_idx].bool()

    ref_out = _fp32_attn(q_ex, k_ex, v_ex, b_ex, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    # Exact softmax mass capture per selector (computed on first 4 rows to bound temp VRAM at 4k).
    mass_r = min(4, r_cnt)
    s_ex_small = torch.einsum("bhqd,bhkd->bhqk", q_ex[:mass_r].float(), k_ex[:mass_r].float()) * (dim**-0.5) + b_ex[None].float()
    s_ex_small = s_ex_small.masked_fill(~km_sub[:mass_r, None, None, :], float("-inf"))
    p_ex_small = torch.softmax(s_ex_small, dim=-1)  # [mass_r, H, N_v, N_v]
    del s_ex_small

    all_null_stats = []
    for s_idx in range(3):
        g_q = torch.Generator(device=act.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=act.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=act.device).manual_seed(seed * 2011 + 300 + s_idx)
        g_b = torch.Generator(device=act.device).manual_seed(seed * 2011 + 400 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_ex, g_q), _bf16_ulp_noise(k_ex, g_k), _bf16_ulp_noise(v_ex, g_v),
            _bf16_ulp_noise(b_ex, g_b), km_sub, mask_mode=mask_mode,
        )
        all_null_stats.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
    null_all = _null_mean(all_null_stats)

    # Pre-quantized Z_base background tensors (zero Host Z_res fetch).
    q_zb_fp8 = quant_mxfp8(q_zb.float(), 32)
    k_zb_fp8 = quant_mxfp8(k_zb.float(), 32)
    v_zb_fp8 = quant_mxfp8(v_zb.float(), 32)
    b_zb_u4 = quant_uint4_max_anchored(b_zb.float(), 32)

    q_zb_n4 = quant_nvfp4(q_zb.float(), 16)
    k_zb_n4 = quant_nvfp4(k_zb.float(), 16)
    v_zb_n4 = quant_nvfp4(v_zb.float(), 16)

    bg_specs = (
        ("bg_bf16_zbase", q_zb.float(), k_zb.float(), v_zb.float(), b_zb.float(), "exact"),
        ("bg_fp8_zbase", q_zb_fp8, k_zb_fp8, v_zb_fp8, b_zb_u4, "exact"),
        ("bg_nvfp4_zbase", q_zb_n4, k_zb_n4, v_zb_n4, b_zb_u4, "exact"),
        ("bg_pool4_fp8_zbase", q_zb_fp8, k_zb.float(), v_zb.float(), b_zb.float(), "pool_fp8"),
        ("bg_zerodrop", q_zb.float(), k_zb.float(), v_zb.float(), b_zb.float(), "zerodrop"),
    )

    # Pure k=0 baselines (100% background, zero salient keys).
    zero_mask = torch.zeros((heads, n_v, n_v), device=act.device, dtype=torch.bool)
    arms_out: dict[str, Any] = {}
    for bg_name, qb, kb, vb, bb, mode in bg_specs:
        if mode == "zerodrop":
            continue
        o0 = lse_dual_precision_attn(q_ex, k_ex, v_ex, b_ex, qb, kb, vb, bb, zero_mask, key_mask_sub=km_sub, bg_mode=mode)
        e0 = per_vector_errors(o0.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
        arms_out[f"{bg_name}__k00"] = _ratio_record(e0, null_all)

    selectors = ("bias_top", "bias_tile16", "dgram_contact", "diag_plus_bias", "random")
    mass_capture: dict[str, dict[str, float]] = {s: {} for s in selectors}

    for sel in selectors:
        # Use Z_base bias for bias-based selectors so key selection itself needs ZERO Host Z_res!
        b_sel = b_zb if "bias" in sel else b_ex
        for frac in salient_fracs:
            smask = build_triattn_salient_key_mask(b_sel, selector=sel, frac=float(frac), dgram_contact=dgram_contact, seed=seed)
            captured = float((p_ex_small * smask[None].float()).sum(dim=-1).mean().item())
            mass_capture[sel][f"k{int(round(frac * 100)):02d}"] = round(captured, 4)

            for bg_name, qb, kb, vb, bb, mode in bg_specs:
                # Keep sweep compact on random control (only bg_fp8_zbase and bg_zerodrop).
                if sel == "random" and bg_name not in ("bg_fp8_zbase", "bg_zerodrop"):
                    continue
                ao = lse_dual_precision_attn(q_ex, k_ex, v_ex, b_ex, qb, kb, vb, bb, smask, key_mask_sub=km_sub, bg_mode=mode)
                err = per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
                arms_out[f"{bg_name}__{sel}__k{int(round(frac * 100)):02d}"] = _ratio_record(err, null_all)
    del p_ex_small

    return {
        "transpose": bool(transpose),
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "softmax_mass_capture": mass_capture,
        "arms": arms_out,
    }


# ------------------------------------------------------------------ Part 4: Full-Stack Q3 Replay & Q4 Recycles


def _make_selective_ro_pair(
    pair_full: torch.Tensor,
    *,
    arm_base: str,
    salient_frac: float,
    valid_mask: torch.Tensor | None,
    rot_cache: dict[tuple[str, int], torch.Tensor],
    seed: int,
    chunk_rows: int,
) -> torch.Tensor:
    """Build read-only sublayer input: ``Z_base`` on background + exact ``pair_full`` on ``Z_diag`` + top-k% pairs."""
    work_base = quantize_any_pair_arm_chunked(
        pair_full, arm_base, valid_mask=valid_mask, rot_cache=rot_cache, seed=seed,
        chunk_rows=chunk_rows, out_dtype=pair_full.dtype,
    )
    if salient_frac <= 0.0:
        return work_base
    n = int(pair_full.shape[0])
    # Rank pairs dynamically by ||Z_base||_2 (zero extra Host fetch to decide mask).
    norm_2d = torch.empty((n, n), device=pair_full.device, dtype=torch.float32)
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        norm_2d[r0:r1] = work_base[r0:r1].float().norm(dim=-1)
    if valid_mask is not None:
        norm_2d = norm_2d.masked_fill(~valid_mask.bool(), -1e30)
    idx = torch.arange(n, device=pair_full.device)
    diag_m = (idx[:, None] - idx[None, :]).abs() == 0
    norm_2d = norm_2d.masked_fill(diag_m, 1e30)
    sal_m = _select_top_mask(norm_2d.reshape(-1), salient_frac, dim=0).view(n, n) | diag_m
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        work_base[r0:r1] = torch.where(sal_m[r0:r1].unsqueeze(-1), pair_full[r0:r1], work_base[r0:r1])
    return work_base


def _replay_sublayer_geodec(
    pair: torch.Tensor,
    sub_fn,
    *,
    arm_full: str,
    arm_base: str,
    ro_mode: str,
    ro_salient_frac: float,
    valid_mask: torch.Tensor | None,
    rot_cache: dict[tuple[str, int], torch.Tensor],
    seed: int,
    chunk_rows: int,
) -> torch.Tensor:
    if ro_mode == "full":
        sub_fn(pair)
        q_next = quantize_any_pair_arm_chunked(
            pair, arm_full, valid_mask=valid_mask, rot_cache=rot_cache, seed=seed,
            chunk_rows=chunk_rows, out_dtype=pair.dtype,
        )
        pair.copy_(q_next)
        return pair

    # Selective or zero Z_res read-only input, preserving full residual accumulation on persistent pair state!
    frac = 0.0 if ro_mode == "ro_none" else float(ro_salient_frac)
    work = _make_selective_ro_pair(
        pair, arm_base=arm_base, salient_frac=frac, valid_mask=valid_mask,
        rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows,
    )
    work_before = work.clone()
    sub_fn(work)
    n_rows = pair.shape[0]
    step = chunk_rows
    if arm_full in DIAG_EXCISED_SPECS:
        tr = DIAG_EXCISED_SPECS[arm_full][1]
        step = max(tr, (chunk_rows // tr) * tr)
    for r0 in range(0, n_rows, step):
        r1 = min(r0 + step, n_rows)
        delta = work[r0:r1].float() - work_before[r0:r1].float()
        updated = pair[r0:r1].float() + delta
        vm_sub = None if valid_mask is None else valid_mask[r0:r1]
        pair[r0:r1].copy_(
            quantize_any_pair_arm(
                updated, arm_full, row_offset=r0, valid_mask=vm_sub, rot_cache=rot_cache, seed=seed,
            ).to(pair.dtype)
        )
    del work, work_before
    return pair


@torch.no_grad()
def replay_geodec_stack(
    blocks: Sequence[Any],
    pair_in: torch.Tensor,
    single_in: torch.Tensor | None,
    pair_mask: torch.Tensor,
    seq_mask: torch.Tensor | None,
    *,
    policy: FastPolicy,
    conventions,
    schedules: dict[str, tuple[str, str, str, float]] = Q3_GEODEC_SCHEDULES,
    sampled_blocks: frozenset[int] | None = None,
    extra_logit_bias: torch.Tensor | None = None,
    ckpt_rows: int = 256,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    seed: int = 0,
    ref_pair_cpu: torch.Tensor | None = None,
    ref_single_cpu: torch.Tensor | None = None,
    ref_ckpts: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Replay full Pairformer stack under DiagExcised-2D and selective GeoDEC schedules vs exact BF16."""
    n = int(pair_in.shape[0])
    dev = pair_mask.device
    sampled = _sampled_blocks(len(blocks)) if sampled_blocks is None else sampled_blocks
    rot_cache = _get_rot_cache(dev, seed=seed)
    valid_mask_2d = pair_mask > 0.5
    valid_tok = (
        (seq_mask.reshape(-1) > 0.5)
        if (seq_mask is not None and seq_mask.numel() == n)
        else (pair_mask.diagonal() > 0.5)
    )
    valid_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)

    if ref_pair_cpu is None:
        ckpts: dict[int, torch.Tensor] = {}
        p_ref = trunk_gpu.working_copy(pair_in.to(dev), policy.dtype, inplace=False)
        s_ref = trunk_gpu.working_copy(single_in.to(dev), policy.single_track_dtype, inplace=False) if single_in is not None else None
        for b_idx, blk in enumerate(blocks):
            p_ref, s_ref = trunk_gpu._pairformer_iteration(
                blk, p_ref, pair_mask, s_ref, seq_mask, policy, conventions, extra_logit_bias,
            )
            if b_idx in sampled:
                ckpts[b_idx] = _slice_pair(p_ref, valid_idx, ckpt_rows)
        ref_pair_cpu = p_ref.detach().cpu()
        ref_single_cpu = s_ref.detach().cpu() if s_ref is not None else None
        ref_ckpts = ckpts
        del p_ref, s_ref
    elif ref_ckpts is None:
        ref_ckpts = {}

    valid_idx_cpu = valid_idx.cpu()
    ref_s_v = ref_single_cpu.to(dev)[valid_idx].float() if ref_single_cpu is not None else None

    def _pair_metrics_chunked(p_cur_t: torch.Tensor) -> tuple[float, float]:
        num2 = 0.0
        den2 = 0.0
        dot = 0.0
        cur2 = 0.0
        nv = int(valid_idx.numel())
        for i0 in range(0, nv, chunk_rows):
            i1 = min(i0 + chunk_rows, nv)
            idx_g = valid_idx[i0:i1]
            idx_c = valid_idx_cpu[i0:i1]
            c_blk = p_cur_t[idx_g][:, valid_idx].float()
            r_blk = ref_pair_cpu[idx_c][:, valid_idx_cpu].to(dev, dtype=torch.float32)
            diff = c_blk - r_blk
            num2 += float(diff.square().sum().item())
            den2 += float(r_blk.square().sum().item())
            cur2 += float(c_blk.square().sum().item())
            dot += float((c_blk * r_blk).sum().item())
        rel = round(math.sqrt(num2) / max(math.sqrt(den2), 1e-12), 6)
        cos = round(dot / max(math.sqrt(cur2) * math.sqrt(den2), 1e-12), 6)
        return rel, cos

    out_schedules: dict[str, Any] = {}
    for sched_name, (arm_full, arm_base, ro_mode, ro_frac) in schedules.items():
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        p_cur = trunk_gpu.working_copy(pair_in.to(dev), policy.dtype, inplace=False)
        p_cur = quantize_any_pair_arm_chunked(
            p_cur, arm_full, valid_mask=valid_mask_2d, rot_cache=rot_cache, seed=seed,
            chunk_rows=chunk_rows, out_dtype=p_cur.dtype,
        )
        s_cur = trunk_gpu.working_copy(single_in.to(dev), policy.single_track_dtype, inplace=False) if single_in is not None else None

        block_curve: dict[str, float] = {}
        for b_idx, blk in enumerate(blocks):
            pw = blk.pair
            sub_calls = (
                lambda buf, _pw=pw: trunk_gpu.triangle_multiplication(
                    _pw.triangle_multiplication_outgoing, buf, pair_mask, outgoing=True, policy=policy, conventions=conventions
                ),
                lambda buf, _pw=pw: trunk_gpu.triangle_multiplication(
                    _pw.triangle_multiplication_incoming, buf, pair_mask, outgoing=False, policy=policy, conventions=conventions
                ),
                lambda buf, _pw=pw: trunk_gpu.triangle_attention(
                    _pw.triangle_attention_starting, buf, pair_mask, transpose=False, policy=policy, conventions=conventions
                ),
                lambda buf, _pw=pw: trunk_gpu.triangle_attention(
                    _pw.triangle_attention_ending, buf, pair_mask, transpose=True, policy=policy, conventions=conventions
                ),
                lambda buf, _pw=pw: trunk_gpu.transition(_pw.pair_transition, buf, policy, conventions),
            )
            for fn in sub_calls:
                p_cur = _replay_sublayer_geodec(
                    p_cur, fn, arm_full=arm_full, arm_base=arm_base, ro_mode=ro_mode, ro_salient_frac=ro_frac,
                    valid_mask=valid_mask_2d, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows,
                )

            if s_cur is not None:
                logit_src = (
                    p_cur
                    if ro_mode == "full"
                    else _make_selective_ro_pair(
                        p_cur, arm_base=arm_base, salient_frac=(0.0 if ro_mode == "ro_none" else ro_frac),
                        valid_mask=valid_mask_2d, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows,
                    )
                )
                if policy.stream_pair_logits:
                    attn = attention_ops.PairBiasAttentionBands(
                        s_cur, seq_mask, blk.single_attention, backend=policy.backend,
                        fast_variance=conventions.single_attention_fast_variance,
                        mask_mode=conventions.single_attention_mask_mode,
                    )
                    dtype = policy.single_track_dtype
                    for start in range(0, n, policy.band_rows):
                        stop = min(start + policy.band_rows, n)
                        band_in = logit_src[start:stop] if logit_src.dtype == dtype else logit_src[start:stop].to(dtype)
                        logits_band = attention_ops.project_pair_logits(
                            band_in, blk.single_pair_logits, backend=policy.backend,
                            fast_variance=conventions.single_logits_fast_variance,
                        )
                        if extra_logit_bias is not None:
                            logits_band = logits_band + extra_logit_bias[start:stop].to(logits_band.dtype)
                        attn.add(start, stop, logits_band)
                        del logits_band
                    attn.finish()
                else:
                    logits = trunk_gpu.add_extra_logit_bias(
                        trunk_gpu._single_pair_logits(blk, logit_src, policy, conventions), extra_logit_bias,
                    )
                    trunk_gpu.single_attention(blk.single_attention, s_cur, seq_mask, logits, policy, conventions)
                    del logits
                if logit_src is not p_cur:
                    del logit_src
                trunk_gpu.transition(blk.single_transition, s_cur, policy, conventions)

            if b_idx in sampled and b_idx in ref_ckpts:
                cur_sl = _slice_pair(p_cur, valid_idx, ckpt_rows).to(dev)
                ref_sl = ref_ckpts[b_idx].to(dev)
                block_curve[str(b_idx)] = _rel_rmse(cur_sl, ref_sl)
                del cur_sl, ref_sl

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_s = round(time.perf_counter() - t0, 3)

        pair_rel, pair_cos = _pair_metrics_chunked(p_cur)
        s_cur_v = s_cur[valid_idx].float() if s_cur is not None else None
        out_schedules[sched_name] = {
            "arm_full": arm_full,
            "arm_base": arm_base,
            "ro_mode": ro_mode,
            "ro_salient_frac": float(ro_frac),
            "bytes": DIAG_EXCISED_BYTES[arm_full],
            "pair_rel_rmse": pair_rel,
            "pair_cosine": pair_cos,
            "single_rel_rmse": _rel_rmse(s_cur_v, ref_s_v) if (s_cur_v is not None and ref_s_v is not None) else None,
            "single_cosine": _cos_sim(s_cur_v, ref_s_v) if (s_cur_v is not None and ref_s_v is not None) else None,
            "block_rel_rmse": block_curve,
            "elapsed_s": elapsed_s,
            **_query_gpu_stats(dev),
        }
        del p_cur, s_cur, s_cur_v
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return out_schedules


def compute_recycle_step_metrics(
    pair_cur: torch.Tensor,
    pair_prev: torch.Tensor,
    single_cur: torch.Tensor | None,
    single_prev: torch.Tensor | None,
    *,
    asym_id: torch.Tensor | None,
    contact_cur: torch.Tensor | None,
    contact_prev: torch.Tensor | None,
) -> dict[str, Any]:
    """Compute global, intra-chain, and inter-chain relative shift plus distogram contact Jaccard."""
    pf_c = pair_cur.float()
    pf_p = pair_prev.float()
    rec: dict[str, Any] = {
        "delta_z_global": _rel_rmse(pf_c, pf_p),
        "delta_s_global": _rel_rmse(single_cur.float(), single_prev.float())
        if (single_cur is not None and single_prev is not None)
        else None,
    }
    if asym_id is not None:
        a = asym_id.reshape(-1).to(device=pf_c.device)
        same_chain = a[:, None] == a[None, :]
        diff_chain = ~same_chain
        rec["num_chains"] = int(torch.unique(a).numel())
        rec["delta_z_intra"] = _rel_rmse(pf_c[same_chain], pf_p[same_chain]) if bool(same_chain.any()) else None
        rec["delta_z_inter"] = _rel_rmse(pf_c[diff_chain], pf_p[diff_chain]) if bool(diff_chain.any()) else None
        if rec["delta_z_intra"] and rec["delta_z_inter"]:
            rec["inter_over_intra_ratio"] = round(rec["delta_z_inter"] / max(rec["delta_z_intra"], 1e-6), 3)
        else:
            rec["inter_over_intra_ratio"] = None

    if contact_cur is not None and contact_prev is not None:
        cc = contact_cur.float()
        cp = contact_prev.float()
        rec["dgram_contact_l1"] = round(float((cc - cp).abs().mean().item()), 6)
        for thr in (0.10, 0.25, 0.50):
            mc = cc >= thr
            mp = cp >= thr
            inter = int((mc & mp).sum().item())
            union = int((mc | mp).sum().item())
            rec[f"contact_jaccard_p{int(thr * 100):02d}"] = round(inter / max(union, 1), 4)
        # Overlap of top-10% and top-15% contact sets between consecutive recycles
        for pct in (0.10, 0.15):
            tc = _select_top_mask(cc.reshape(-1), pct, dim=0)
            tp = _select_top_mask(cp.reshape(-1), pct, dim=0)
            inter = int((tc & tp).sum().item())
            rec[f"top{int(pct * 100):02d}_contact_overlap"] = round(inter / max(int(tc.sum().item()), 1), 4)
    return rec


def _boltz2_contact_mass(params, pair: torch.Tensor, band_rows: int = 64) -> torch.Tensor:
    """Compute ``[N, N]`` Boltz-2 distogram contact mass without allocating ``[N, N, 64]`` logits."""
    p = params.scope("distogram_module")
    n = int(pair.shape[0])
    contact = torch.empty((n, n), dtype=torch.float32, device=pair.device)
    for start in range(0, n, band_rows):
        stop = min(start + band_rows, n)
        rows = pair[start:stop].float()
        cols = pair[:, start:stop].float()
        part = boltz2_embedders.distogram_rows(p, rows, cols)
        contact[start:stop] = boltz2_heads.contact_mass(part)
        del rows, cols, part
    return contact


# ------------------------------------------------------------------ Aggregation & Verdict


def _aggregate_q2_storage(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    arms = list(cells[0]["arms"].keys())
    proj_keys = [k for k in ("z_vs_null", "triattn_bias", "single_pair_logits", "pair_transition") if k in cells[0]["arms"][arms[0]]]
    out: dict[str, Any] = {}
    for arm in arms:
        rec: dict[str, Any] = {
            "bytes": cells[0]["arms"][arm]["bytes"],
            "total": len(cells),
            "z_rel_rmse_full_med": round(float(statistics.median(c["arms"][arm]["z_rel_rmse_full"] for c in cells)), 6),
            "z_rel_rmse_offdiag_med": round(float(statistics.median(c["arms"][arm]["z_rel_rmse_offdiag"] for c in cells)), 6),
            "z_rel_rmse_diag_med": round(float(statistics.median(c["arms"][arm]["z_rel_rmse_diag"] for c in cells)), 6),
        }
        for pk in proj_keys:
            rec[pk] = {
                "ruleB_pass": sum(1 for c in cells if c["arms"][arm][pk]["pass_ruleB"]),
                "rule7_pass": sum(1 for c in cells if c["arms"][arm][pk]["pass_rule7"]),
                "worst_ratio_max": round(float(max(c["arms"][arm][pk]["worst_ratio"] for c in cells)), 3),
                "median_ratio_med": round(float(statistics.median(c["arms"][arm][pk]["median_ratio"] for c in cells)), 3),
            }
        out[arm] = rec
    return out


def _aggregate_trimul_cells(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    arm_names = list(cells[0]["arms"].keys())
    summary: dict[str, Any] = {}
    for name in arm_names:
        summary[name] = {
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "ruleB_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_ruleB"]),
            "total": len(cells),
            "worst_ratio_max": round(float(max(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3),
            "worst_ratio_med": round(float(statistics.median(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3),
            "deep_rule7_pass": sum(1 for c in cells if c.get("block", 0) > 0 and c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "deep_total": sum(1 for c in cells if c.get("block", 0) > 0),
        }
    return summary


def _aggregate_triattn_cells(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    arm_names = list(cells[0]["arms"].keys())
    summary: dict[str, Any] = {}
    for name in arm_names:
        summary[name] = {
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["pass_rule7"]),
            "ruleB_pass": sum(1 for c in cells if c["arms"][name]["pass_ruleB"]),
            "total": len(cells),
            "worst_ratio_max": round(float(max(c["arms"][name]["worst_ratio"] for c in cells)), 3),
            "worst_ratio_med": round(float(statistics.median(c["arms"][name]["worst_ratio"] for c in cells)), 3),
            "median_ratio_med": round(float(statistics.median(c["arms"][name]["median_ratio"] for c in cells)), 3),
        }
    mass_avg: dict[str, dict[str, float]] = {}
    for sel, fdict in cells[0]["softmax_mass_capture"].items():
        mass_avg[sel] = {
            fk: round(float(statistics.fmean(c["softmax_mass_capture"][sel][fk] for c in cells)), 4)
            for fk in fdict
        }
    return {"arms": summary, "softmax_mass_capture_mean": mass_avg}


def evaluate_gate67_verdict(models_data: dict[str, Any]) -> dict[str, Any]:
    """Compute objective GO/KILL flags for all four GeoDEC discovery probes."""
    verdict: dict[str, Any] = {}
    for m, md in models_data.items():
        q2s = md.get("q2_storage_summary", {})
        q3 = md.get("q3_replay") or {}
        tri_m = md.get("trimul_summary", {})
        tri_a = md.get("triattn_summary", {}).get("arms", {})

        # 1. DiagExcised-2D storage win: de0_t16_i4_i4lo (130 B) <= r32_int4_i4lo (144 B) in Q2 and Q3.
        de_q2_win = bool(
            q2s
            and "de0_t16_i4_i4lo" in q2s
            and "r32_int4_i4lo" in q2s
            and q2s["de0_t16_i4_i4lo"]["z_rel_rmse_full_med"] <= q2s["r32_int4_i4lo"]["z_rel_rmse_full_med"]
        )
        de_q3_win = bool(
            q3
            and "de0_t16_i4_i4lo" in q3
            and "r32_int4_i4lo" in q3
            and q3["de0_t16_i4_i4lo"]["pair_rel_rmse"] <= 1.10 * max(q3["r32_int4_i4lo"]["pair_rel_rmse"], 0.01)
        )
        geodec_ro15_rescues = bool(
            q3
            and "de0_t16_geodec_ro15" in q3
            and "de0_t16_ro0_ctrl" in q3
            and q3["de0_t16_geodec_ro15"]["pair_rel_rmse"] < q3["de0_t16_ro0_ctrl"]["pair_rel_rmse"]
        )

        # 2. TriMul Bilinear-DEC winners at k <= 15% (excluding oracle/random).
        trimul_pair_winners = [
            k
            for k, v in tri_m.items()
            if ("__k05" in k or "__k10" in k or "__k15" in k)
            and "oracle" not in k
            and "random" not in k
            and v["total"] > 0
            and v["rule7_pass"] >= int(0.8 * v["total"])
        ]
        trimul_deep_nvfp4_winners = [
            k
            for k, v in tri_m.items()
            if k.startswith("zbase_nvfp4__")
            and ("__k05" in k or "__k10" in k or "__k15" in k)
            and "oracle" not in k
            and "random" not in k
            and v["deep_total"] > 0
            and v["deep_rule7_pass"] >= int(0.8 * v["deep_total"])
        ]

        # 3. TriAttn LSE-DEC winners at k <= 15% (excluding random).
        triattn_lse_winners = [
            k
            for k, v in tri_a.items()
            if ("__k05" in k or "__k10" in k or "__k15" in k)
            and "random" not in k
            and not k.startswith("bg_zerodrop__")
            and v["total"] > 0
            and v["rule7_pass"] >= int(0.8 * v["total"])
        ]
        triattn_zerodrop_winners = [
            k
            for k, v in tri_a.items()
            if k.startswith("bg_zerodrop__")
            and ("__k05" in k or "__k10" in k or "__k15" in k)
            and "random" not in k
            and v["total"] > 0
            and v["rule7_pass"] >= int(0.8 * v["total"])
        ]

        verdict[m] = {
            "diag_excised_q2_beats_r32": de_q2_win,
            "diag_excised_q3_matches_r32": de_q3_win,
            "geodec_ro15_beats_ro0": geodec_ro15_rescues,
            "trimul_pair_k15_winners": trimul_pair_winners,
            "trimul_deep_nvfp4_k15_winners": trimul_deep_nvfp4_winners,
            "triattn_lse_k15_winners": triattn_lse_winners,
            "triattn_zerodrop_k15_winners": triattn_zerodrop_winners,
        }
    return verdict


# ------------------------------------------------------------------ Real Model Driver


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int = 1,
    num_recycles: int | None = None,
    probe_recycle: int = 1,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    trimul_rows: int = DEFAULT_TRIMUL_ROWS,
    triattn_rows: int = DEFAULT_TRIATTN_ROWS,
    skip_q3: bool = False,
) -> dict[str, Any]:
    """Run all 4 GeoDEC probes on real ``af3`` or ``boltz2`` weights for ``case_dir``."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got {model_name!r}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    recycles = (
        (DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES)
        if num_recycles is None
        else int(num_recycles)
    )
    target_probe_pass = min(max(0, int(probe_recycle)), recycles)

    args_ns = argparse.Namespace(
        model=model_name, release="preview2", seed=seed, weights=weights_path,
        band_rows=64, trimul_band=256, backend=backend,
    )
    wpath = weights_path if weights_path is not None else e2e_driver._resolve_weights_path(model_name, None)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    params, config = e2e_driver._load_model_params(args_ns, device, wpath)

    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    bpath = case_spec.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch in {case_dir}: {bpath}")
    batch, n_tokens, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

    asym_full = batch["asym_id"].reshape(-1).detach().cpu() if "asym_id" in batch else None

    orig_pf_stack = trunk_gpu.pairformer_stack
    q1_anatomy: list[dict[str, Any]] = []
    q2_storage_cells: list[dict[str, Any]] = []
    trimul_cells: list[dict[str, Any]] = []
    triattn_cells: list[dict[str, Any]] = []
    q4_recycles: list[dict[str, Any]] = []
    q3_state: dict[str, Any] = {}

    state: dict[str, Any] = {
        "pass_idx": -1,
        "prev_pair_v": None,
        "prev_single_v": None,
        "prev_contact_v": None,
        "causal_contact_v": None,
        "valid_idx": None,
    }

    af3_model_ref: list[AF3Model] = []
    params_ref: list[Any] = [params]

    def _compute_contact_valid(pair_t: torch.Tensor, seq_mask_t: torch.Tensor | None, v_idx: torch.Tensor) -> torch.Tensor:
        if model_name == "af3":
            sm = seq_mask_t if seq_mask_t is not None else (pair_t.new_ones(pair_t.shape[0]))
            dg = af3_heads.distogram_head(af3_model_ref[0].distogram_scope, pair_t, sm, band_rows=64)
            return dg["contact_probs"][v_idx][:, v_idx].detach().cpu().float()
        cm = _boltz2_contact_mass(params_ref[0], pair_t, band_rows=64)
        return cm[v_idx][:, v_idx].detach().cpu().float()

    @torch.no_grad()
    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < 20:
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        state["pass_idx"] += 1
        p_idx = int(state["pass_idx"])
        n = int(pair.shape[0])
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        v_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)
        state["valid_idx"] = v_idx

        if p_idx != target_probe_pass:
            out_p, out_s = orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        else:
            sampled = _sampled_blocks(len(blocks))
            if not skip_q3:
                q3_state["blocks"] = blocks
                q3_state["pair_in"] = pair.detach().cpu()
                q3_state["single_in"] = single.detach().cpu() if single is not None else None
                q3_state["pair_mask"] = pair_mask
                q3_state["seq_mask"] = seq_mask
                q3_state["policy"] = policy
                q3_state["conventions"] = conventions
                q3_state["extra_logit_bias"] = extra_logit_bias
                q3_state["ref_ckpts"] = {}

            causal_dg = state["causal_contact_v"]
            act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
            s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
            for b_idx, blk in enumerate(blocks):
                if b_idx in sampled:
                    z_v = act[v_idx][:, v_idx]
                    anat = diag_dirac_anatomy(z_v)
                    anat["block"] = b_idx
                    q1_anatomy.append(anat)

                    q2_res = evaluate_diag_excised_q2(
                        z_v,
                        ta_w=blk.pair.triangle_attention_starting,
                        spl_w=blk.single_pair_logits,
                        tr_w=blk.pair.pair_transition,
                        ta_fast_variance=conventions.triangle_attention_fast_variance,
                        spl_fast_variance=conventions.single_logits_fast_variance,
                        tr_fast_variance=conventions.transition_fast_variance,
                        sample_rows=sample_rows,
                        seed=seed + b_idx * 13,
                    )
                    q2_res["block"] = b_idx
                    q2_storage_cells.append(q2_res)
                    del z_v

                    # Part 2: TriMul Bilinear-DEC on outgoing & incoming before the block mutates act.
                    pw = blk.pair
                    for out_flag, tw in (
                        (True, pw.triangle_multiplication_outgoing),
                        (False, pw.triangle_multiplication_incoming),
                    ):
                        tm_res = evaluate_trimul_bilinear_dec(
                            act, pair_mask, tw,
                            outgoing=out_flag,
                            fast_variance=conventions.triangle_multiplication_fast_variance,
                            dgram_contact=causal_dg,
                            sample_rows=trimul_rows,
                            seed=seed + b_idx * 31 + (0 if out_flag else 1),
                        )
                        tm_res["block"] = b_idx
                        trimul_cells.append(tm_res)

                    # Part 3: TriAttn LSE-DEC on starting & ending.
                    for tr_flag, ta_w in (
                        (False, pw.triangle_attention_starting),
                        (True, pw.triangle_attention_ending),
                    ):
                        ta_res = evaluate_triattn_lse_dec(
                            act, pair_mask, ta_w,
                            transpose=tr_flag,
                            fast_variance=conventions.triangle_attention_fast_variance,
                            bias_from_untransposed=conventions.bias_from_untransposed,
                            key_mask_swapped=conventions.key_mask_swapped,
                            mask_mode=conventions.triangle_mask_mode,
                            dgram_contact=causal_dg,
                            sample_rows=triattn_rows,
                            seed=seed + b_idx * 47 + (1 if tr_flag else 0),
                        )
                        ta_res["block"] = b_idx
                        triattn_cells.append(ta_res)

                act, s_act = trunk_gpu._pairformer_iteration(
                    blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias,
                )
                if not skip_q3 and b_idx in sampled:
                    q3_state["ref_ckpts"][b_idx] = _slice_pair(act, v_idx, 256)

            if not skip_q3:
                q3_state["ref_pair"] = act.detach().cpu()
                q3_state["ref_single"] = s_act.detach().cpu() if s_act is not None else None
            out_p, out_s = act, s_act

        # Q4 multi-recycle contraction + causal distogram logging after EVERY trunk pass.
        cur_p_v = out_p[v_idx][:, v_idx].detach().cpu()
        cur_s_v = out_s[v_idx].detach().cpu() if out_s is not None else None
        cur_contact_v = _compute_contact_valid(out_p, seq_mask, v_idx)
        asym_v = asym_full[v_idx.cpu()] if (asym_full is not None and int(asym_full.numel()) >= n) else None

        if state["prev_pair_v"] is not None:
            rec_m = compute_recycle_step_metrics(
                cur_p_v, state["prev_pair_v"], cur_s_v, state["prev_single_v"],
                asym_id=asym_v, contact_cur=cur_contact_v, contact_prev=state["prev_contact_v"],
            )
            rec_m["pass_idx"] = p_idx
            q4_recycles.append(rec_m)

        state["prev_pair_v"] = cur_p_v
        state["prev_single_v"] = cur_s_v
        state["prev_contact_v"] = cur_contact_v
        # Pass r's distogram becomes the CAUSAL contact map for pass r+1!
        state["causal_contact_v"] = cur_contact_v

        if model_name == "boltz2" and p_idx >= recycles:
            raise _StopAfterTrunkRecycles()
        return out_p, out_s

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]), contextlib.suppress(_StopAfterTrunkRecycles):
        policy = FastPolicy(backend=backend, band_rows=64, trimul_band_rows=256)
        if model_name == "af3":
            model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
            af3_model_ref.append(model)
            gathers = model.atom_gathers(batch)
            model.run_trunk(batch, num_recycles=recycles, generator=torch.Generator("cpu").manual_seed(seed), gathers=gathers)
        else:
            b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=recycles, sampling_steps=2, samples=1, msa_indices=None,
                draws=draws, mode="recompute", precision=b2_prec, config=config, offload=_boltz2_probe_offload(),
            )

    q3_replay = None
    if not skip_q3 and q3_state:
        q3_replay = replay_geodec_stack(
            q3_state["blocks"],
            q3_state["pair_in"],
            q3_state["single_in"],
            q3_state["pair_mask"],
            q3_state["seq_mask"],
            policy=q3_state["policy"],
            conventions=q3_state["conventions"],
            extra_logit_bias=q3_state["extra_logit_bias"],
            seed=0,
            ref_pair_cpu=q3_state["ref_pair"],
            ref_single_cpu=q3_state["ref_single"],
            ref_ckpts=q3_state["ref_ckpts"],
        )

    q3_state.clear()
    state.clear()
    af3_model_ref.clear()
    params_ref.clear()
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "num_recycles": recycles,
        "probe_recycle": target_probe_pass,
        "elapsed_s": elapsed_s,
        **_query_gpu_stats(device),
        "q1_dirac_anatomy": q1_anatomy,
        "q2_storage_summary": _aggregate_q2_storage(q2_storage_cells),
        "q2_storage_cells": q2_storage_cells,
        "trimul_summary": _aggregate_trimul_cells(trimul_cells),
        "trimul_cells": trimul_cells,
        "triattn_summary": _aggregate_triattn_cells(triattn_cells),
        "triattn_cells": triattn_cells,
        "q3_replay": q3_replay,
        "q4_recycles": q4_recycles,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 67: GeoDEC (Geometric Residual Compensation) discovery probe")
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=Path("autoresearch/gate67_geodec"))
    p.add_argument("--weights", type=Path, default=None, help="Explicit weights path (single model)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-recycles", type=int, default=None, help="Override recycle count (default: 10 AF3 / 3 Boltz-2)")
    p.add_argument("--probe-recycle", type=int, default=1, help="Recycle pass on which to run Parts 1-3 (causal dgram from r-1)")
    p.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    p.add_argument("--trimul-rows", type=int, default=DEFAULT_TRIMUL_ROWS)
    p.add_argument("--triattn-rows", type=int, default=DEFAULT_TRIATTN_ROWS)
    p.add_argument("--skip-q3", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"gate67_{args.case_dir.name}_results.json"

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    if args.weights is not None and len(models) != 1:
        raise ValueError("--weights applies only when running a single model")
    dev = torch.device(args.device)

    results: dict[str, Any] = {}
    for model_name in models:
        res = run_model_probe(
            model_name,
            case_dir=args.case_dir,
            backend=args.backend,
            device=dev,
            weights_path=args.weights,
            seed=args.seed,
            num_recycles=args.num_recycles,
            probe_recycle=args.probe_recycle,
            sample_rows=args.sample_rows,
            trimul_rows=args.trimul_rows,
            triattn_rows=args.triattn_rows,
            skip_q3=args.skip_q3,
        )
        results[model_name] = res
        q2s = res["q2_storage_summary"]
        print(
            f"[{model_name}] Q2 full rel_rmse: raw_4b={q2s['raw_int4_g32_0lo']['z_rel_rmse_full_med']} "
            f"r32_4b4b={q2s['r32_int4_i4lo']['z_rel_rmse_full_med']} "
            f"de0_t16_4b4b={q2s['de0_t16_i4_i4lo']['z_rel_rmse_full_med']} "
            f"int4_i8lo={q2s['int4_i8lo_full']['z_rel_rmse_full_med']}"
        )

    verdict = evaluate_gate67_verdict(results)
    payload = {
        "gate": "gate67_geodec",
        "rule_b_bar": RULE_B_BAR,
        "rule_7_bar": RULE_7_BAR,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "case": args.case_dir.name,
        "models": results,
        "verdict": verdict,
        "passed": True,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Gate 67 verdict={verdict} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
