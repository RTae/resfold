"""Gate 66 Level-1/Level-2 probe: Channel-axis orthogonal rotation (R_32 / R_128) on trunk pair state Z.

Evaluates on real Pairformer trunk captures and full-stack replay of AlphaFold 3 (48 blocks) and
Boltz-2 (64 blocks) without editing ``src/``:
  - Q1 (Channel outlier anatomy across sampled Pairformer blocks): Measures per-pair channel
    kurtosis, peak-to-RMS, and inter-group ``1x32`` amax ratio across raw ``Z``, bare Sylvester
    ``H_32``/``H_128``, and DC-free randomized Hadamard ``R_32``/``R_128``, split by sequence
    diagonal (``|i - j| <= 16``) vs off-diagonal (``|i - j| > 16``).
  - Q2 (Single-step Z reconstruction & downstream sublayer drift vs BF16-ULP null): Tests 16 arms
    across 4-bit GPU-only (72-80 B/pair) and 4b+4b GPU+host (144 B/pair, 1.89x host cut vs
    ``int4_i8lo``) using uniform INT4, Gaussian-matched NF4, and Blackwell E2M1 FP4.
  - Q3 (Full Pairformer stack cumulative error-feedback replay): Replays all 48 AF3 / 64 Boltz-2
    blocks across 10 quantization schedules (including ``read_only_hi_bypass``), measuring final
    ``pair`` and ``single`` drift relative to uncompressed BF16.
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
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.attention_input_error import RULE_7_BAR, RULE_B_BAR  # noqa: E402
from benchmarks.accuracy.attention_inputs_verdict import _exp2  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _kurtosis,
    _null_mean,
    _patched_attrs,
    _query_gpu_stats,
    _ratio_record,
    _round_e4m3,
    _sampled_blocks,
    _StopAfterPairformer,
    error_summary,
    per_vector_errors,
    round_e2m1,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import hadamard_matrix  # noqa: E402
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.fused_transition import fused_transition  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

_ = _exp2
DEFAULT_SAMPLE_ROWS = 32
DEFAULT_CHUNK_ROWS = 128
DIAG_HALF_WIDTH = 16

# Exact 16-level QLoRA NF4 codebook on [-1, 1].
_NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823315,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230170726776,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# (gpu_bytes_per_pair, host_bytes_per_pair, total_bytes_per_pair) for C=128 pair storage.
RESIDUAL_PAIR_BYTE_BUDGETS: dict[str, tuple[int, int, int]] = {
    "r128_noq": (0, 0, 0),
    "mxfp8_i4lo_full": (132, 72, 204),
    "mxfp8_0lo": (132, 0, 132),
    "int4_i8lo_full": (72, 136, 208),
    "raw_int4_g32_0lo": (72, 0, 72),
    "raw_int4_g16_0lo": (80, 0, 80),
    "r32_int4_g32_0lo": (72, 0, 72),
    "r128_int4_g32_0lo": (72, 0, 72),
    "r128_nf4_g32_0lo": (72, 0, 72),
    "r128_fp4_g16_0lo": (72, 0, 72),
    "r128_mxfp8_0lo": (132, 0, 132),
    "raw_int4_i4lo": (72, 72, 144),
    "r32_int4_i4lo": (72, 72, 144),
    "r128_int4_i4lo": (72, 72, 144),
    "r128_nf4_i4lo": (72, 72, 144),
    "r128_fp4_i4lo": (72, 72, 144),
}

ARM_NAMES: tuple[str, ...] = tuple(RESIDUAL_PAIR_BYTE_BUDGETS.keys())

# (arm_full, arm_hi, ro_bypass) schedules for full-stack error-feedback replay (Q3).
Q3_SCHEDULES: dict[str, tuple[str, str, bool]] = {
    "int4_i8lo_full": ("int4_i8lo_full", "raw_int4_g32_0lo", False),
    "mxfp8_i4lo_ro_bypass": ("mxfp8_i4lo_full", "mxfp8_0lo", True),
    "raw_int4_0lo": ("raw_int4_g32_0lo", "raw_int4_g32_0lo", False),
    "r128_int4_0lo": ("r128_int4_g32_0lo", "r128_int4_g32_0lo", False),
    "r128_nf4_0lo": ("r128_nf4_g32_0lo", "r128_nf4_g32_0lo", False),
    "raw_int4_i4lo": ("raw_int4_i4lo", "raw_int4_g32_0lo", False),
    "r128_int4_i4lo": ("r128_int4_i4lo", "r128_int4_g32_0lo", False),
    "r128_nf4_i4lo": ("r128_nf4_i4lo", "r128_nf4_g32_0lo", False),
    "r128_int4_i4lo_ro_bypass": ("r128_int4_i4lo", "r128_int4_g32_0lo", True),
    "r128_nf4_i4lo_ro_bypass": ("r128_nf4_i4lo", "r128_nf4_g32_0lo", True),
}

_NF4_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


# ------------------------------------------------------------------ Orthogonal Rotations & Wire Quantizers


def randomized_hadamard(size: int, *, seed: int = 0, device: torch.device | str = "cpu") -> torch.Tensor:
    """Build orthonormal DC-free ``[size, size]`` FP32 matrix ``R_B = diag(+-1) @ H_B``."""
    if size <= 0 or (size & (size - 1)) != 0:
        raise ValueError(f"size must be a positive power of 2, got {size}")
    dev = torch.device(device)
    h = hadamard_matrix(size, dev)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bits = torch.randint(0, 2, (size,), generator=gen, dtype=torch.int64)
    signs = torch.where(bits == 0, -1.0, 1.0).to(device=dev, dtype=torch.float32)
    return (signs.unsqueeze(1) * h).contiguous()


def apply_channel_rotation(x: torch.Tensor, mat: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Apply orthonormal ``[B, B]`` rotation (or transpose inverse) along trailing channel dim."""
    b = int(mat.shape[0])
    if mat.ndim != 2 or mat.shape[1] != b:
        raise ValueError(f"mat must be square, got {tuple(mat.shape)}")
    c = int(x.shape[-1])
    if c % b != 0:
        raise ValueError(f"trailing channel dim {c} must be divisible by block size {b}")
    xf = x.float()
    op = mat.t() if inverse else mat
    if c == b:
        return xf @ op
    blk = xf.unflatten(-1, (c // b, b))
    return (blk @ op).flatten(-2)


def _get_rot_cache(
    device: torch.device, *, seed: int = 0, rot_cache: dict[tuple[str, int], torch.Tensor] | None = None
) -> dict[tuple[str, int], torch.Tensor]:
    cache = {} if rot_cache is None else rot_cache
    for kind, b in (("R", 32), ("R", 128)):
        key = (kind, b)
        if key not in cache or cache[key].device != device:
            cache[key] = randomized_hadamard(b, seed=seed, device=device)
    return cache


def _group_view(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    c = int(x.shape[-1])
    if c % group_size != 0:
        raise ValueError(f"channel dim {c} must be divisible by group_size {group_size}")
    return x.float().unflatten(-1, (c // group_size, group_size)), tuple(x.shape)


def _quant_sym_int(x: torch.Tensor, *, group_size: int, qmax: float) -> torch.Tensor:
    grp, orig_shape = _group_view(x, group_size)
    amax = grp.abs().amax(dim=-1)
    s_f16 = (amax / qmax).clamp(
        min=kconst.RESIDUAL_PAIR_SCALE_FLOOR_LO, max=kconst.RESIDUAL_PAIR_FP16_MAX
    ).to(torch.float16)
    s = s_f16.to(torch.float32)
    safe_s = torch.where(s > 0.0, s, torch.ones_like(s)).unsqueeze(-1)
    q = torch.where(
        s.unsqueeze(-1) > 0.0,
        torch.round((grp / safe_s).clamp(-qmax, qmax)),
        torch.zeros_like(grp),
    )
    return (q * s.unsqueeze(-1)).reshape(orig_shape)


def quant_int4_g(x: torch.Tensor, *, group_size: int = 32) -> torch.Tensor:
    """Symmetric signed INT4 (``[-7, 7]``) with FP16 per-group scale matching ``residual_pair.py``."""
    return _quant_sym_int(x, group_size=group_size, qmax=kconst.RESIDUAL_PAIR_INT4_QMAX)


def quant_int8_g32(x: torch.Tensor) -> torch.Tensor:
    """Symmetric signed INT8 (``[-127, 127]``) with FP16 per-32 scale matching ``residual_pair.py``."""
    return _quant_sym_int(x, group_size=32, qmax=kconst.RESIDUAL_PAIR_INT8_QMAX)


def _nf4_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _NF4_CACHE.get(key)
    if cached is not None:
        return cached
    levels = torch.tensor(_NF4_LEVELS, device=device, dtype=torch.float32)
    mids = 0.5 * (levels[:-1] + levels[1:])
    _NF4_CACHE[key] = (levels, mids)
    return levels, mids


def quant_nf4_g32(x: torch.Tensor) -> torch.Tensor:
    """16-level QLoRA NF4 codebook with FP16 per-32 absmax scaling (72 B/pair at C=128)."""
    grp, orig_shape = _group_view(x, 32)
    amax = grp.abs().amax(dim=-1)
    s_f16 = amax.clamp(min=kconst.RESIDUAL_PAIR_SCALE_FLOOR_LO, max=kconst.RESIDUAL_PAIR_FP16_MAX).to(torch.float16)
    s = s_f16.to(torch.float32)
    safe_s = torch.where(s > 0.0, s, torch.ones_like(s)).unsqueeze(-1)
    normed = (grp / safe_s).clamp(-1.0, 1.0)
    levels, mids = _nf4_tables(grp.device)
    idx = torch.bucketize(normed, mids)
    dec = torch.where(amax.unsqueeze(-1) > 0.0, levels[idx] * s.unsqueeze(-1), torch.zeros_like(grp))
    return dec.reshape(orig_shape)


def quant_fp4_e2m1_g16(x: torch.Tensor) -> torch.Tensor:
    """OCP FP4 E2M1 with FP8 E4M3 per-16 scales and per-row FP32 global scale (72 B/pair)."""
    grp, orig_shape = _group_view(x, 16)
    xf = x.float()
    row_amax = xf.abs().amax(dim=-1, keepdim=True)
    if xf.ndim >= 2:
        row_amax = row_amax.amax(dim=-2, keepdim=True)
    g_scale = (row_amax / (E2M1_MAX * E4M3_MAX)).clamp(min=1e-30)
    g_grp = g_scale.unsqueeze(-1)

    amax = grp.abs().amax(dim=-1, keepdim=True)
    s_ideal = (amax / (E2M1_MAX * g_grp)).clamp(max=E4M3_MAX)
    s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(2.0**-9)
    s_eff = torch.where(amax > 0.0, s_e4m3 * g_grp, torch.ones_like(amax))
    dec = round_e2m1(grp / s_eff) * s_eff
    out = torch.where(amax > 0.0, dec, torch.zeros_like(grp))
    return out.reshape(orig_shape)


def quant_mxfp8_g32(x: torch.Tensor) -> torch.Tensor:
    """OCP MXFP8 E4M3FN with clamped UE8M0 power-of-two per-32 scale matching ``residual_pair.py``."""
    grp, orig_shape = _group_view(x, 32)
    amax = grp.abs().amax(dim=-1)
    ratio = (amax.clamp_min(kconst.RESIDUAL_PAIR_AMAX_FLOOR_MXFP8) / kconst.RESIDUAL_PAIR_E4M3_MAX).float()
    bits = ratio.view(torch.int32)
    exp_f = (bits >> 23) & 0xFF
    has_mant = ((bits & 0x7FFFFF) != 0).to(torch.int32)
    ue = (exp_f + has_mant).clamp(kconst.RESIDUAL_PAIR_UE8M0_MIN, kconst.RESIDUAL_PAIR_UE8M0_MAX)
    scale = (ue << 23).view(torch.float32).unsqueeze(-1)
    q = _round_e4m3((grp / scale).clamp(-kconst.RESIDUAL_PAIR_E4M3_MAX, kconst.RESIDUAL_PAIR_E4M3_MAX))
    dec = torch.where(amax.unsqueeze(-1) > 0.0, q * scale, torch.zeros_like(grp))
    return dec.reshape(orig_shape)


def quantize_pair_arm(
    x_fp32: torch.Tensor,
    arm_name: str,
    *,
    rot_cache: dict[tuple[str, int], torch.Tensor] | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Quantize and reconstruct ``[..., 128]`` float32 pair tensor under ``arm_name``."""
    if arm_name not in RESIDUAL_PAIR_BYTE_BUDGETS:
        raise ValueError(f"unknown arm {arm_name!r}; expected one of {ARM_NAMES}")
    xf = x_fp32.float()
    if arm_name == "r128_noq":
        cache = _get_rot_cache(xf.device, seed=seed, rot_cache=rot_cache)
        mat = cache[("R", 128)]
        return apply_channel_rotation(apply_channel_rotation(xf, mat, inverse=False), mat, inverse=True)

    rot_block = 0
    if arm_name.startswith("r32_"):
        rot_block = 32
    elif arm_name.startswith("r128_"):
        rot_block = 128

    mat = None
    work = xf
    if rot_block:
        cache = _get_rot_cache(xf.device, seed=seed, rot_cache=rot_cache)
        mat = cache[("R", rot_block)]
        work = apply_channel_rotation(xf, mat, inverse=False)

    if arm_name == "mxfp8_i4lo_full":
        y_hi = quant_mxfp8_g32(work)
        y_hat = y_hi + quant_int4_g(work - y_hi, group_size=32)
    elif arm_name in ("mxfp8_0lo", "r128_mxfp8_0lo"):
        y_hat = quant_mxfp8_g32(work)
    elif arm_name == "int4_i8lo_full":
        y_hi = quant_int4_g(work, group_size=32)
        y_hat = y_hi + quant_int8_g32(work - y_hi)
    elif arm_name in ("raw_int4_g32_0lo", "r32_int4_g32_0lo", "r128_int4_g32_0lo"):
        y_hat = quant_int4_g(work, group_size=32)
    elif arm_name == "raw_int4_g16_0lo":
        y_hat = quant_int4_g(work, group_size=16)
    elif arm_name == "r128_nf4_g32_0lo":
        y_hat = quant_nf4_g32(work)
    elif arm_name == "r128_fp4_g16_0lo":
        y_hat = quant_fp4_e2m1_g16(work)
    elif arm_name in ("raw_int4_i4lo", "r32_int4_i4lo", "r128_int4_i4lo"):
        y_hi = quant_int4_g(work, group_size=32)
        y_hat = y_hi + quant_int4_g(work - y_hi, group_size=32)
    elif arm_name == "r128_nf4_i4lo":
        y_hi = quant_nf4_g32(work)
        y_hat = y_hi + quant_int4_g(work - y_hi, group_size=32)
    elif arm_name == "r128_fp4_i4lo":
        y_hi = quant_fp4_e2m1_g16(work)
        y_hat = y_hi + quant_int4_g(work - y_hi, group_size=32)
    else:
        raise AssertionError(f"unhandled arm {arm_name!r}")

    if mat is not None:
        return apply_channel_rotation(y_hat, mat, inverse=True)
    return y_hat


def quantize_pair_arm_chunked(
    x: torch.Tensor,
    arm_name: str,
    *,
    rot_cache: dict[tuple[str, int], torch.Tensor] | None = None,
    seed: int = 0,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply ``quantize_pair_arm`` in row chunks to bound scratch memory on ``[N, N, 128]`` grids."""
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if x.ndim < 2 or x.shape[0] <= chunk_rows:
        return quantize_pair_arm(x, arm_name, rot_cache=rot_cache, seed=seed).to(target_dtype)
    cache = _get_rot_cache(x.device, seed=seed, rot_cache=rot_cache)
    out = torch.empty(x.shape, device=x.device, dtype=target_dtype)
    for r0 in range(0, x.shape[0], chunk_rows):
        r1 = min(r0 + chunk_rows, x.shape[0])
        out[r0:r1].copy_(quantize_pair_arm(x[r0:r1], arm_name, rot_cache=cache, seed=seed).to(target_dtype))
    return out


# ------------------------------------------------------------------ Q1: Channel Outlier Anatomy


def _channel_stats_for_pairs(pairs: torch.Tensor) -> dict[str, float]:
    """Compute per-pair channel kurtosis, peak-to-RMS, and 1x32 inter-group amax ratio."""
    xf = pairs.float()
    if xf.numel() == 0:
        return {"global_kurt": 0.0, "pair_kurt_med": 0.0, "pair_kurt_p99": 0.0, "crest_med": 0.0, "crest_p99": 0.0, "grp_ratio_med": 1.0, "grp_ratio_p99": 1.0}
    mu = xf.mean(dim=-1, keepdim=True)
    diff = xf - mu
    var = (diff * diff).mean(dim=-1).clamp_min(1e-12)
    pair_kurt = (diff.pow(4).mean(dim=-1)) / (var * var)
    rms = xf.square().mean(dim=-1).clamp_min(1e-12).sqrt()
    crest = xf.abs().amax(dim=-1) / rms

    grp_amax = xf.unflatten(-1, (4, 32)).abs().amax(dim=-1)
    grp_ratio = grp_amax.amax(dim=-1) / (grp_amax.amin(dim=-1) + 1e-6)
    return {
        "global_kurt": _kurtosis(xf),
        "pair_kurt_med": round(float(pair_kurt.median().item()), 3),
        "pair_kurt_p99": round(float(torch.quantile(pair_kurt, 0.99).item()), 3),
        "crest_med": round(float(crest.median().item()), 3),
        "crest_p99": round(float(torch.quantile(crest, 0.99).item()), 3),
        "grp_ratio_med": round(float(grp_ratio.median().item()), 3),
        "grp_ratio_p99": round(float(torch.quantile(grp_ratio, 0.99).item()), 3),
    }


def channel_outlier_anatomy(
    z_valid: torch.Tensor,
    *,
    diag_half_width: int = DIAG_HALF_WIDTH,
    seed: int = 0,
    max_pairs: int = 65_536,
) -> dict[str, Any]:
    """Measure Q1 channel outlier anatomy on valid ``[N, N, 128]`` across raw, bare ``H``, and ``R``."""
    n = int(z_valid.shape[0])
    step = max(1, n // 256)
    idx_sub = torch.arange(0, n, step, device=z_valid.device)
    grid = z_valid[idx_sub][:, idx_sub].float()
    diff_ij = (idx_sub[:, None] - idx_sub[None, :]).abs()
    diag_mask = diff_ij <= int(diag_half_width)
    off_mask = ~diag_mask

    all_pairs = grid.reshape(-1, z_valid.shape[-1])
    if all_pairs.shape[0] > max_pairs:
        all_pairs = all_pairs[:max_pairs]
    diag_pairs = grid[diag_mask]
    off_pairs = grid[off_mask]
    if diag_pairs.shape[0] > max_pairs:
        diag_pairs = diag_pairs[:max_pairs]
    if off_pairs.shape[0] > max_pairs:
        off_pairs = off_pairs[:max_pairs]

    cache = _get_rot_cache(z_valid.device, seed=seed)
    h32 = hadamard_matrix(32, z_valid.device)
    h128 = hadamard_matrix(128, z_valid.device)
    transforms = (
        ("raw", None),
        ("bare_h32", h32),
        ("bare_h128", h128),
        ("r32", cache[("R", 32)]),
        ("r128", cache[("R", 128)]),
    )

    out: dict[str, Any] = {"all": {}, "diag": {}, "off_diag": {}, "diag_pairs": int(diag_pairs.shape[0]), "off_pairs": int(off_pairs.shape[0])}
    for name, mat in transforms:
        for split_name, tensor in (("all", all_pairs), ("diag", diag_pairs), ("off_diag", off_pairs)):
            t = tensor if mat is None else apply_channel_rotation(tensor, mat, inverse=False)
            out[split_name][name] = _channel_stats_for_pairs(t)
    return out


# ------------------------------------------------------------------ Q2: Single-Step Z & Downstream Projection Drift


def _rel_rmse(pred: torch.Tensor, ref: torch.Tensor) -> float:
    denom = max(float(ref.float().square().sum().sqrt().item()), 1e-12)
    num = float((pred.float() - ref.float()).square().sum().sqrt().item())
    return round(num / denom, 6)


def evaluate_z_storage_and_projections(
    z_rows: torch.Tensor,
    *,
    ta_w=None,
    spl_w=None,
    tr_w=None,
    ta_fast_variance: bool = False,
    spl_fast_variance: bool = False,
    tr_fast_variance: bool = False,
    seed: int = 1,
    arms: Sequence[str] = ARM_NAMES,
) -> dict[str, Any]:
    """Evaluate Q2 reconstruction error + TriAttn-bias / SinglePairLogits / Transition drift vs BF16-ULP null."""
    z_ref = z_rows.float()
    r_cnt, n_v, _ = z_ref.shape
    valid_vec = torch.ones((r_cnt, n_v), device=z_ref.device, dtype=torch.bool)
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
        z_hat = quantize_pair_arm(z_ref, arm, rot_cache=rot_cache, seed=0)
        abs_err = (z_hat - z_ref).abs()
        rec: dict[str, Any] = {
            "bytes": RESIDUAL_PAIR_BYTE_BUDGETS[arm],
            "z_rel_rmse": _rel_rmse(z_hat, z_ref),
            "z_p99_abs": round(float(torch.quantile(abs_err.reshape(-1), 0.99).item()), 6),
            "z_max_abs": round(float(abs_err.max().item()), 6),
            "z_vs_null": _ratio_record(per_vector_errors(z_hat, z_ref, valid_vec), null_means["z"]),
        }
        for p_name, p_fn in proj_fns.items():
            p_out = p_fn(z_hat)
            rec[p_name] = _ratio_record(per_vector_errors(p_out, refs[p_name], valid_vec), null_means[p_name])
        arm_out[arm] = rec

    return {
        "sample_rows": r_cnt,
        "n_valid": n_v,
        "null_means": {k: {mk: round(mv, 7) for mk, mv in v.items()} for k, v in null_means.items()},
        "arms": arm_out,
    }


def _aggregate_q2_cells(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    proj_keys = [k for k in ("z_vs_null", "triattn_bias", "single_pair_logits", "pair_transition") if k in cells[0]["arms"][ARM_NAMES[0]]]
    summary: dict[str, Any] = {}
    for arm in cells[0]["arms"]:
        arm_rec: dict[str, Any] = {
            "bytes": cells[0]["arms"][arm]["bytes"],
            "total": len(cells),
            "z_rel_rmse_median": round(float(statistics.median(c["arms"][arm]["z_rel_rmse"] for c in cells)), 6),
            "z_rel_rmse_max": round(float(max(c["arms"][arm]["z_rel_rmse"] for c in cells)), 6),
        }
        for pk in proj_keys:
            arm_rec[pk] = {
                "ruleB_pass": sum(1 for c in cells if c["arms"][arm][pk]["pass_ruleB"]),
                "rule7_pass": sum(1 for c in cells if c["arms"][arm][pk]["pass_rule7"]),
                "median_ratio_med": round(float(statistics.median(c["arms"][arm][pk]["median_ratio"] for c in cells)), 3),
                "worst_ratio_max": round(float(max(c["arms"][arm][pk]["worst_ratio"] for c in cells)), 3),
            }
        summary[arm] = arm_rec
    return summary


# ------------------------------------------------------------------ Q3: Full-Stack Error-Feedback Replay


def _cos_sim(pred: torch.Tensor, ref: torch.Tensor) -> float:
    return round(float(F.cosine_similarity(pred.float().reshape(-1), ref.float().reshape(-1), dim=0).item()), 6)


def _slice_pair(pair: torch.Tensor, valid_idx: torch.Tensor, ckpt_rows: int) -> torch.Tensor:
    r = min(int(ckpt_rows), int(valid_idx.numel()))
    return pair[valid_idx[:r]][:, valid_idx].detach().cpu()


def _replay_one_block_sublayer(
    pair: torch.Tensor,
    sub_fn,
    *,
    arm_full: str,
    arm_hi: str,
    ro_bypass: bool,
    rot_cache: dict[tuple[str, int], torch.Tensor],
    seed: int,
    chunk_rows: int,
) -> torch.Tensor:
    if not ro_bypass:
        sub_fn(pair)
        if arm_full == "r128_noq":
            return pair
        q_next = quantize_pair_arm_chunked(
            pair, arm_full, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows, out_dtype=pair.dtype,
        )
        pair.copy_(q_next)
        return pair

    work_hi = quantize_pair_arm_chunked(
        pair, arm_hi, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows, out_dtype=pair.dtype,
    )
    sub_fn(work_hi)
    n_rows = pair.shape[0]
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        hi_before = quantize_pair_arm(pair[r0:r1], arm_hi, rot_cache=rot_cache, seed=seed)
        delta = work_hi[r0:r1].float() - hi_before
        updated = pair[r0:r1].float() + delta
        pair[r0:r1].copy_(quantize_pair_arm(updated, arm_full, rot_cache=rot_cache, seed=seed).to(pair.dtype))
    del work_hi
    return pair


def _replay_pairformer_block(
    blk,
    pair: torch.Tensor,
    pair_mask: torch.Tensor,
    single: torch.Tensor | None,
    seq_mask: torch.Tensor | None,
    *,
    policy: FastPolicy,
    conventions,
    extra_logit_bias,
    arm_full: str,
    arm_hi: str,
    ro_bypass: bool,
    rot_cache: dict[tuple[str, int], torch.Tensor],
    seed: int,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    pw = blk.pair
    sub_calls = (
        lambda buf: trunk_gpu.triangle_multiplication(
            pw.triangle_multiplication_outgoing, buf, pair_mask, outgoing=True, policy=policy, conventions=conventions
        ),
        lambda buf: trunk_gpu.triangle_multiplication(
            pw.triangle_multiplication_incoming, buf, pair_mask, outgoing=False, policy=policy, conventions=conventions
        ),
        lambda buf: trunk_gpu.triangle_attention(
            pw.triangle_attention_starting, buf, pair_mask, transpose=False, policy=policy, conventions=conventions
        ),
        lambda buf: trunk_gpu.triangle_attention(
            pw.triangle_attention_ending, buf, pair_mask, transpose=True, policy=policy, conventions=conventions
        ),
        lambda buf: trunk_gpu.transition(pw.pair_transition, buf, policy, conventions),
    )
    for fn in sub_calls:
        pair = _replay_one_block_sublayer(
            pair, fn, arm_full=arm_full, arm_hi=arm_hi, ro_bypass=ro_bypass,
            rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows,
        )

    if single is None:
        return pair, None

    logit_src = (
        quantize_pair_arm_chunked(
            pair, arm_hi, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows, out_dtype=pair.dtype,
        )
        if ro_bypass
        else pair
    )
    if policy.stream_pair_logits:
        attn = attention_ops.PairBiasAttentionBands(
            single, seq_mask, blk.single_attention, backend=policy.backend,
            fast_variance=conventions.single_attention_fast_variance,
            mask_mode=conventions.single_attention_mask_mode,
        )
        n = logit_src.shape[0]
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
        trunk_gpu.single_attention(blk.single_attention, single, seq_mask, logits, policy, conventions)
        del logits
    if ro_bypass and logit_src is not pair:
        del logit_src
    trunk_gpu.transition(blk.single_transition, single, policy, conventions)
    return pair, single


@torch.no_grad()
def replay_pairformer_stack_error_feedback(
    blocks: Sequence[Any],
    pair_in: torch.Tensor,
    single_in: torch.Tensor | None,
    pair_mask: torch.Tensor,
    seq_mask: torch.Tensor | None,
    *,
    policy: FastPolicy,
    conventions,
    schedules: dict[str, tuple[str, str, bool]] = Q3_SCHEDULES,
    sampled_blocks: frozenset[int] | None = None,
    extra_logit_bias: torch.Tensor | None = None,
    ckpt_rows: int = 256,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    seed: int = 0,
    ref_pair_cpu: torch.Tensor | None = None,
    ref_single_cpu: torch.Tensor | None = None,
    ref_ckpts: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Replay a ``Pairformer`` stack across ``schedules`` and score cumulative error vs exact BF16."""
    n = int(pair_in.shape[0])
    dev = pair_mask.device
    sampled = _sampled_blocks(len(blocks)) if sampled_blocks is None else sampled_blocks
    rot_cache = _get_rot_cache(dev, seed=seed)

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

    ref_p_v = ref_pair_cpu.to(dev)[valid_idx][:, valid_idx].float()
    ref_s_v = ref_single_cpu.to(dev)[valid_idx].float() if ref_single_cpu is not None else None

    out_schedules: dict[str, Any] = {}
    for sched_name, (arm_full, arm_hi, ro_bypass) in schedules.items():
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        p_cur = trunk_gpu.working_copy(pair_in.to(dev), policy.dtype, inplace=False)
        if arm_full != "r128_noq":
            p_cur = quantize_pair_arm_chunked(
                p_cur, arm_full, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows, out_dtype=p_cur.dtype,
            )
        s_cur = trunk_gpu.working_copy(single_in.to(dev), policy.single_track_dtype, inplace=False) if single_in is not None else None

        block_curve: dict[str, float] = {}
        for b_idx, blk in enumerate(blocks):
            p_cur, s_cur = _replay_pairformer_block(
                blk, p_cur, pair_mask, s_cur, seq_mask,
                policy=policy, conventions=conventions, extra_logit_bias=extra_logit_bias,
                arm_full=arm_full, arm_hi=arm_hi, ro_bypass=ro_bypass,
                rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows,
            )
            if b_idx in sampled and b_idx in ref_ckpts:
                cur_sl = _slice_pair(p_cur, valid_idx, ckpt_rows).to(dev)
                ref_sl = ref_ckpts[b_idx].to(dev)
                block_curve[str(b_idx)] = _rel_rmse(cur_sl, ref_sl)
                del cur_sl, ref_sl

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_s = round(time.perf_counter() - t0, 3)

        p_cur_v = p_cur[valid_idx][:, valid_idx].float()
        s_cur_v = s_cur[valid_idx].float() if s_cur is not None else None
        rec: dict[str, Any] = {
            "arm_full": arm_full,
            "arm_hi": arm_hi,
            "ro_bypass": bool(ro_bypass),
            "bytes": RESIDUAL_PAIR_BYTE_BUDGETS[arm_full],
            "pair_rel_rmse": _rel_rmse(p_cur_v, ref_p_v),
            "pair_cosine": _cos_sim(p_cur_v, ref_p_v),
            "single_rel_rmse": _rel_rmse(s_cur_v, ref_s_v) if (s_cur_v is not None and ref_s_v is not None) else None,
            "single_cosine": _cos_sim(s_cur_v, ref_s_v) if (s_cur_v is not None and ref_s_v is not None) else None,
            "block_rel_rmse": block_curve,
            "elapsed_s": elapsed_s,
            **_query_gpu_stats(dev),
        }
        out_schedules[sched_name] = rec
        del p_cur, s_cur, p_cur_v, s_cur_v
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return out_schedules


# ------------------------------------------------------------------ Verdict Rules & Predictions


def evaluate_gate66_verdict(models_data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate GO-1, GO-2, Stop Rule, and P1-P3 predictions strictly from measured Q1-Q3 data."""
    model_keys = [k for k in ("af3", "boltz2") if k in models_data]
    if not model_keys:
        model_keys = list(models_data.keys())

    go1_arms_q2 = ("r32_int4_g32_0lo", "r128_int4_g32_0lo", "r128_nf4_g32_0lo")
    go1_arms_q3 = {
        "r128_int4_g32_0lo": "r128_int4_0lo",
        "r128_nf4_g32_0lo": "r128_nf4_0lo",
    }
    go2_pairs = {
        "r128_int4_i4lo": ("r128_int4_i4lo", "r128_int4_i4lo_ro_bypass"),
        "r128_nf4_i4lo": ("r128_nf4_i4lo", "r128_nf4_i4lo_ro_bypass"),
    }

    def _q2_ok(mdata: dict[str, Any], arm: str) -> bool:
        q2 = mdata.get("q2_summary", {}).get(arm)
        if not q2:
            return False
        need = max(1, int(0.8 * q2["total"]))
        return all(
            q2[k]["rule7_pass"] >= need
            for k in ("z_vs_null", "triattn_bias", "single_pair_logits", "pair_transition")
            if k in q2
        )

    def _q3_within_ctrl(mdata: dict[str, Any], sched: str) -> bool:
        q3 = mdata.get("q3_replay")
        if not q3 or sched not in q3 or "int4_i8lo_full" not in q3:
            return False
        ctrl = q3["int4_i8lo_full"]
        cand = q3[sched]
        p_ok = cand["pair_rel_rmse"] <= 1.25 * max(ctrl["pair_rel_rmse"], 0.01)
        if ctrl["single_rel_rmse"] is None or cand["single_rel_rmse"] is None:
            return p_ok
        s_ok = cand["single_rel_rmse"] <= 1.25 * max(ctrl["single_rel_rmse"], 0.01)
        return p_ok and s_ok

    go1_winners = [
        arm
        for arm in go1_arms_q2
        if arm in go1_arms_q3
        and all(_q2_ok(models_data[m], arm) and _q3_within_ctrl(models_data[m], go1_arms_q3[arm]) for m in model_keys)
    ]
    go2_winners = [
        sched
        for q2_arm, sched_list in go2_pairs.items()
        for sched in sched_list
        if all(_q2_ok(models_data[m], q2_arm) and _q3_within_ctrl(models_data[m], sched) for m in model_keys)
    ]

    p1_ok = True
    p2_ok = True
    p3_ok = True
    for m in model_keys:
        md = models_data[m]
        q1_blocks = md.get("q1_anatomy", [])
        if not q1_blocks:
            p1_ok = False
        else:
            raw_k = statistics.median(b["all"]["raw"]["pair_kurt_med"] for b in q1_blocks)
            r128_k = statistics.median(b["all"]["r128"]["pair_kurt_med"] for b in q1_blocks)
            raw_err = md["q2_summary"]["raw_int4_g32_0lo"]["z_rel_rmse_median"]
            r128_err = md["q2_summary"]["r128_int4_g32_0lo"]["z_rel_rmse_median"]
            if not (raw_k >= 6.0 and r128_k <= raw_k / 1.5 and r128_err < raw_err):
                p1_ok = False
        q2s = md.get("q2_summary", {})
        if q2s:
            nf4_e = q2s["r128_nf4_g32_0lo"]["z_rel_rmse_median"]
            int4_e = q2s["r128_int4_g32_0lo"]["z_rel_rmse_median"]
            fp4_e = q2s["r128_fp4_g16_0lo"]["z_rel_rmse_median"]
            if not (nf4_e < int4_e and nf4_e < fp4_e):
                p2_ok = False
        q3r = md.get("q3_replay")
        if q3r:
            ctrl_e = q3r["int4_i8lo_full"]["pair_rel_rmse"]
            zero_e = min(q3r["r128_nf4_0lo"]["pair_rel_rmse"], q3r["r128_int4_0lo"]["pair_rel_rmse"])
            i4_e = min(q3r["r128_nf4_i4lo"]["pair_rel_rmse"], q3r["r128_int4_i4lo"]["pair_rel_rmse"])
            if not (zero_e > i4_e and i4_e <= 1.25 * max(ctrl_e, 0.01)):
                p3_ok = False
        else:
            p3_ok = False

    return {
        "go1_pass": bool(go1_winners),
        "go1_winners": go1_winners,
        "go2_pass": bool(go2_winners),
        "go2_winners": go2_winners,
        "stop_rule": not (go1_winners or go2_winners),
        "predictions": {"P1_channel_kurtosis": p1_ok, "P2_nf4_beats_int4_fp4": p2_ok, "P3_4b4b_recovers_stack": p3_ok},
    }


# ------------------------------------------------------------------ Real Model Capture & Probe Driver


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int = 1,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    skip_q3: bool = False,
) -> dict[str, Any]:
    """Capture Q1/Q2/Q3 data from a real ``af3`` or ``boltz2`` fold on ``case_dir``."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got {model_name!r}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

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

    orig_pf_stack = trunk_gpu.pairformer_stack
    q1_anatomy: list[dict[str, Any]] = []
    q2_captures: list[dict[str, Any]] = []
    q3_state: dict[str, Any] = {}

    @torch.no_grad()
    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < 20:
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        n = int(pair.shape[0])
        sampled = _sampled_blocks(len(blocks))
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        valid_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)
        r_cnt = min(int(sample_rows), int(valid_idx.numel()))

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

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        for b_idx, blk in enumerate(blocks):
            if b_idx in sampled:
                z_v = act[valid_idx][:, valid_idx]
                anat = channel_outlier_anatomy(z_v, seed=0)
                anat["block"] = b_idx
                q1_anatomy.append(anat)
                q2_captures.append({
                    "block": b_idx,
                    "z_rows": z_v[:r_cnt].detach().cpu(),
                    "blk": blk,
                    "conventions": conventions,
                })
                del z_v
            act, s_act = trunk_gpu._pairformer_iteration(
                blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias,
            )
            if not skip_q3 and b_idx in sampled:
                q3_state["ref_ckpts"][b_idx] = _slice_pair(act, valid_idx, 256)

        if not skip_q3:
            q3_state["ref_pair"] = act.detach().cpu()
            q3_state["ref_single"] = s_act.detach().cpu() if s_act is not None else None
            q3_state["n_valid"] = int(valid_idx.numel())
        del act, s_act
        raise _StopAfterPairformer()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]), contextlib.suppress(_StopAfterPairformer):
        policy = FastPolicy(backend=backend, band_rows=64, trimul_band_rows=256)
        if model_name == "af3":
            model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
            gathers = model.atom_gathers(batch)
            model.run_trunk(batch, num_recycles=0, generator=torch.Generator("cpu").manual_seed(seed), gathers=gathers)
        else:
            b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=0, sampling_steps=2, samples=1, msa_indices=None,
                draws=draws, mode="recompute", precision=b2_prec, config=config, offload=_boltz2_probe_offload(),
            )

    q2_cells: list[dict[str, Any]] = []
    for idx, cap in enumerate(q2_captures):
        blk = cap["blk"]
        conv = cap["conventions"]
        res = evaluate_z_storage_and_projections(
            cap["z_rows"].to(device=device),
            ta_w=blk.pair.triangle_attention_starting,
            spl_w=blk.single_pair_logits,
            tr_w=blk.pair.pair_transition,
            ta_fast_variance=conv.triangle_attention_fast_variance,
            spl_fast_variance=conv.single_logits_fast_variance,
            tr_fast_variance=conv.transition_fast_variance,
            seed=seed + idx * 17,
        )
        res["block"] = cap["block"]
        q2_cells.append(res)
    q2_captures.clear()

    q3_replay = None
    if not skip_q3 and q3_state:
        q3_replay = replay_pairformer_stack_error_feedback(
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
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "elapsed_s": elapsed_s,
        **_query_gpu_stats(device),
        "q1_anatomy": q1_anatomy,
        "q2_summary": _aggregate_q2_cells(q2_cells),
        "q2_cells": q2_cells,
        "q3_replay": q3_replay,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 66: Channel-axis orthogonal rotation on trunk pair state Z")
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=Path("autoresearch/gate66_2k_30gd"))
    p.add_argument("--weights", type=Path, default=None, help="Explicit weights path (single model)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    p.add_argument("--skip-q3", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "gate66_results.json"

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
            sample_rows=args.sample_rows,
            skip_q3=args.skip_q3,
        )
        results[model_name] = res
        q2s = res["q2_summary"]
        print(
            f"[{model_name}] Q2 z_rel_rmse: raw_4b={q2s['raw_int4_g32_0lo']['z_rel_rmse_median']} "
            f"r128_int4_0lo={q2s['r128_int4_g32_0lo']['z_rel_rmse_median']} "
            f"r128_nf4_0lo={q2s['r128_nf4_g32_0lo']['z_rel_rmse_median']} "
            f"r128_nf4_i4lo={q2s['r128_nf4_i4lo']['z_rel_rmse_median']} "
            f"int4_i8lo={q2s['int4_i8lo_full']['z_rel_rmse_median']}"
        )

    verdict = evaluate_gate66_verdict(results)
    payload = {
        "gate": "gate66",
        "rule_b_bar": RULE_B_BAR,
        "rule_7_bar": RULE_7_BAR,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "models": results,
        "verdict": verdict,
        "passed": True,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Gate 66 verdict={verdict} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
