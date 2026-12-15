"""Gate 78 (Decision 10a): Pure-Bulk CuTe DSL FP8 (E4M3 QK^T + E4M3 PV) TriAttn Trial.

Standalone Blackwell ``sm_120`` (base PTX 8.4, zero ``sm_120a`` flag) operation trial strictly
outside ``src/``. Adapts shipping ``_FlashFwd16Kernel`` (``src/kernels/_flash_cute.py``) to
``_FlashFwdFp8Kernel`` using warp-level ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``,
double-buffered 16-byte ``cp.async.cg``, XOR-swizzled SMEM, ``q_in_reg=True``, constant-scale
in-register ``P`` quantization (``exp2((s - m) + 8.0)`` -> ``e4m3x2`` + ``prmt.b32 0x5410``),
and a zero-shuffle 16-element ``k``-bijection on pre-transposed ``V`` so standard SM75+
``ldmatrix.m8n8.x4.shared.b16`` feeds ``PV`` directly with zero SMEM round-trip for ``P``.

Staged CLI:
  - ``--stage check``  (CPU-only Mac safe): exact 32-lane software simulation of ``m16n8k32``
    fragment bijection + SMEM swizzle bank-conflict check + FP8 E4M3 parity vs
    ``reference_attention`` & full-op ``triangle_attention`` + ``bias * LOG2_E`` hoist
    equivalence + broken-stand-in failure guards + SMEM budget & verdict checks.
  - ``--stage kernel`` (CUDA): GPU L1 precheck (``_FlashFwdFp8Kernel`` vs exact FP8 reference &
    ``prequant_qkv_fp8_triton`` vs Torch reference) + paired kernel-only A/B timing vs shipping
    ``_FlashFwd16Kernel``.
  - ``--stage fullop`` (CUDA): paired full-op AF3 ``TriAttn`` (``starting`` & ``ending``) on real
    AF3 block-0 ``4k_10fd`` and ``8k_8vb4`` inputs (or ``--synthetic``) vs shipping ``bf16_cute``.
  - ``--stage all``    (CUDA): runs ``check`` + ``kernel`` + ``fullop`` and emits GO/NO-GO verdict.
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
import gc  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _query_gpu_telemetry,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.kernels.gate75_diagtile_triattn_trial import (  # noqa: E402
    DEFAULT_CASES,
    DEFAULT_ORIENTATIONS,
    DEFAULT_PREPARED_DIR,
    GIB,
    SYNTHETIC_CASE_TOKENS,
    _check_determinism_5x,
    _sampled_accuracy_metrics,
    _validate_card_pin,
    _write_json_atomic,
    load_real_af3_block0_triattn_input,
    make_synthetic_triattn_input,
)
from src.kernels import constants  # noqa: E402
from src.kernels._cute_common import (  # noqa: E402
    DTYPE_BF16,
    DTYPE_FP16,
    DTYPE_FP32,
    ceil_div,
    check_cute_device,
    cute_dsl_version,
    dtype_code,
    is_cute_dsl_available,
    launch_compiled,
    make_aligned_smem_struct,
    raw_cuda_stream,
)
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.ops.triangle import (  # noqa: E402
    TriangleAttentionBands,
    _align_bias_last_dim,
    _pad_mask_16,
    triangle_attention,
)
from src.ops.weights import TriangleAttentionWeights  # noqa: E402

# ------------------------------------------------------------------ Constants & Stop-Rule Thresholds

FP8_E4M3_MAX = float(constants.RESIDUAL_PAIR_E4M3_MAX)  # 448.0
FP8_SCALE_FLOOR = 1e-12
FP8_P_SHIFT_LOG2 = 8.0  # exp2(s - m + 8.0) = 256.0 * exp2(s - m) in [0, 256] <= 448.0
_BQ_64 = 64
_BQ_128 = 128
_BK_FP8 = 64
_NEGINF_BITS = -8388608  # 0xFF800000 (-inf in signed int32)

# Exact 16-element k-bijection matching in-register P packing for mma.sync.m16n8k32:
# For lane tid in 0..3: pa0 holds [2*tid, 2*tid+1, 8+2*tid, 8+2*tid+1].
# Slot k_slot in 0..15 maps to k_orig = ((k_slot & 2) << 2) | ((k_slot >> 2) << 1) | (k_slot & 1).
V_K16_PERM: tuple[int, ...] = (0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)

# C-ABI format string for _FlashFwdFp8Kernel.__call__ (47 arguments; verified by AST unit test):
# 9 pointers (q) + 8 int32 dims (i) + 2 float32 scalars (f) + 25 int64 strides (q) + grid_x, grid_y, stream (iiQ).
_FLASH_FP8_ABI_FMT = "q" * 9 + "i" * 8 + "f" * 2 + "q" * 25 + "iiQ"

# Triton prequant geometry constants (SMEM << RTX_4090_SHARED_MEMORY = 101,376 B).
PREQUANT_BLOCK_T = 128
PREQUANT_REDUCE_BLK = 64
PREQUANT_NUM_WARPS = 4

# Hard Gate 78 (Decision 10a) GO/NO-GO stop-rule thresholds.
MIN_FULLOP_SPEEDUP_4K = 1.30
MIN_FULLOP_SPEEDUP_8K = 1.35
MAX_SPREAD_PCT = 5.0
MAX_FULLOP_REL_RMSE = 0.08


def _triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def _log(msg: str) -> None:
    """Emit immediately flushed progress lines for Slurm log visibility."""
    print(f"[gate78-fp8] {msg}", flush=True)


def _pad_dim_fp8(d: int) -> int:
    """Round head dimension ``d`` up to a power-of-two multiple of 32 (32, 64, 128)."""
    if d <= 0:
        raise ValueError(f"head dim must be positive, got {d}")
    if d <= 32:
        return 32
    if d <= 64:
        return 64
    if d <= 128:
        return 128
    raise ValueError(f"unsupported FP8 head dim {d}; max supported is 128")


def _pad_tk_fp8(tk: int) -> int:
    """Round key length ``tk`` up to a multiple of ``_BK_FP8`` (64)."""
    if tk < 0:
        raise ValueError(f"tk must be non-negative, got {tk}")
    return ceil_div(tk, _BK_FP8) * _BK_FP8 if tk > 0 else 0


def flash_swz_cpu(row: int, chk: int, d_chunks: int) -> int:
    """Pure-Python copy of ``_flash_cute._flash_swz`` for CPU simulation and bank-conflict verification."""
    if d_chunks == 2:
        return chk ^ ((row >> 2) & 1)
    if d_chunks == 4:
        return chk ^ ((row >> 1) & 3)
    return chk ^ (row & 7)


def compute_fp8_cute_smem_bytes(
    *,
    bq: int = _BQ_128,
    d_pad: int = 32,
    rows: int = 2,
    has_bias: bool = True,
    bias_dt: int = DTYPE_BF16,
    has_mask: bool = True,
    vec_bias: bool = True,
    vec_mask: bool = True,
) -> dict[str, Any]:
    """Compute exact shared-memory words, bytes, and stage count of ``_FlashFwdFp8Kernel``."""
    d_k32 = d_pad // 32
    q_in_reg = (rows * d_k32) <= 6
    bias_stride_f32 = _BK_FP8 + 4

    sq_tile_words = (bq * d_pad) // 4
    sq_words = 0 if q_in_reg else (rows * sq_tile_words)
    sk_stage_words = (_BK_FP8 * d_pad) // 4
    sv_stage_words = (d_pad * _BK_FP8) // 4
    if has_bias:
        sbias_stage_words = (bq * _BK_FP8) // 2 if bias_dt != DTYPE_FP32 else (bq * bias_stride_f32)
    else:
        sbias_stage_words = 0
    smask_stage_words = (16 if vec_mask else 64) if has_mask else 0

    kv_stage_words = sk_stage_words + sv_stage_words + smask_stage_words
    can_pipe = (not has_bias) or vec_bias
    two_stage_words = sq_words + 2 * (kv_stage_words + sbias_stage_words)
    stages = 2 if (can_pipe and two_stage_words <= 25000) else 1
    words = sq_words + stages * (kv_stage_words + sbias_stage_words)
    if q_in_reg and words < sq_tile_words:
        words = sq_tile_words
    smem_bytes = words * 4
    return {
        "bq": bq,
        "d_pad": d_pad,
        "rows": rows,
        "q_in_reg": q_in_reg,
        "stages": stages,
        "sk_stage_bytes": sk_stage_words * 4,
        "sv_stage_bytes": sv_stage_words * 4,
        "sbias_stage_bytes": sbias_stage_words * 4,
        "smask_stage_bytes": smask_stage_words * 4,
        "words": words,
        "smem_bytes": smem_bytes,
        "fits_rtx4090_99kib": smem_bytes <= constants.RTX_4090_SHARED_MEMORY,
        "fits_2ctas_per_sm120": (2 * smem_bytes) <= constants.RTX_4090_SHARED_MEMORY,
    }


# ------------------------------------------------------------------ CPU Reference: FP8 Prequant & Attention


def _fp8_quantize_e4m3_torch(x_f32: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 tensor ``x_f32`` by positive ``scale`` into ``torch.float8_e4m3fn``."""
    return torch.div(x_f32, scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)


@torch.no_grad()
def prequant_qkv_fp8_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP8 E4M3FN prequantizer + ``V_K16_PERM`` transposer matching the Triton kernel.

    Accepts arbitrarily strided ``q [B, H, TQ, D]``, ``k [B, H, TK, D]``, ``v [B, H, TK, D]``.
    Returns ``(q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v)``:
      - ``q_fp8``:      ``[B, H, TQ, d_pad]`` ``float8_e4m3fn`` (zero-padded in ``D..d_pad``)
      - ``s_q``:        ``[B, H, TQ]`` ``float32`` (per-query-row scale)
      - ``k_fp8``:      ``[B, H, tk_pad, d_pad]`` ``float8_e4m3fn`` (zero-padded in ``TK..tk_pad``)
      - ``s_k``:        ``[B, H]`` ``float32`` (per-``(b, h)`` scale)
      - ``v_fp8_perm``: ``[B, H, d_pad, tk_pad]`` ``float8_e4m3fn`` with ``V_K16_PERM`` along ``tk_pad``
      - ``s_v``:        ``[B, H, d_pad]`` ``float32`` (per-``(b, h, d)`` scale)
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"q, k, v must be 4D [B, H, T, D], got {q.shape}, {k.shape}, {v.shape}")
    b, h, tq, d = (int(x) for x in q.shape)
    tk = int(k.shape[2])
    if k.shape[:2] != (b, h) or v.shape[:3] != (b, h, tk) or k.shape[3] != d or v.shape[3] != d:
        raise ValueError(f"incompatible q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")

    d_pad = _pad_dim_fp8(d)
    tk_pad = _pad_tk_fp8(tk)
    dev = q.device

    q_f = torch.zeros((b, h, tq, d_pad), device=dev, dtype=torch.float32)
    if tq > 0:
        q_f[:, :, :, :d].copy_(q.float())
    q_amax = q_f.abs().amax(dim=-1)
    s_q = torch.div(q_amax.clamp_min(FP8_SCALE_FLOOR), FP8_E4M3_MAX).contiguous()
    q_fp8 = _fp8_quantize_e4m3_torch(q_f, s_q.unsqueeze(-1)).contiguous()

    k_f = torch.zeros((b, h, tk_pad, d_pad), device=dev, dtype=torch.float32)
    v_f = torch.zeros((b, h, tk_pad, d_pad), device=dev, dtype=torch.float32)
    if tk > 0:
        k_f[:, :, :tk, :d].copy_(k.float())
        v_f[:, :, :tk, :d].copy_(v.float())

    k_amax = k_f.abs().amax(dim=(-2, -1)) if tk_pad > 0 else torch.zeros((b, h), device=dev, dtype=torch.float32)
    s_k = torch.div(k_amax.clamp_min(FP8_SCALE_FLOOR), FP8_E4M3_MAX).contiguous()
    k_fp8 = _fp8_quantize_e4m3_torch(k_f, s_k[:, :, None, None]).contiguous()

    v_amax = v_f.abs().amax(dim=-2) if tk_pad > 0 else torch.zeros((b, h, d_pad), device=dev, dtype=torch.float32)
    s_v = torch.div(v_amax.clamp_min(FP8_SCALE_FLOOR), FP8_E4M3_MAX).contiguous()
    v_q = _fp8_quantize_e4m3_torch(v_f, s_v[:, :, None, :])

    if tk_pad > 0:
        perm16 = torch.tensor(V_K16_PERM, dtype=torch.long, device=dev)
        v_perm = v_q.view(b, h, tk_pad // 16, 16, d_pad)[:, :, :, perm16, :].reshape(b, h, tk_pad, d_pad)
        v_fp8_perm = v_perm.transpose(-1, -2).contiguous()
    else:
        v_fp8_perm = torch.empty((b, h, d_pad, 0), device=dev, dtype=torch.float8_e4m3fn)
    return q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v


def unpermute_v_fp8_torch(v_fp8_perm: torch.Tensor, tk: int, d: int) -> torch.Tensor:
    """Invert ``V_K16_PERM`` and transpose ``[B, H, d_pad, tk_pad]`` back to ``[B, H, tk, d]`` FP32."""
    b, h, d_pad, tk_pad = (int(x) for x in v_fp8_perm.shape)
    if tk == 0 or tk_pad == 0:
        return torch.empty((b, h, 0, d), device=v_fp8_perm.device, dtype=torch.float32)
    inv_perm = [0] * 16
    for dst, src in enumerate(V_K16_PERM):
        inv_perm[src] = dst
    inv_t = torch.tensor(inv_perm, dtype=torch.long, device=v_fp8_perm.device)
    v_kd = v_fp8_perm.transpose(-1, -2).contiguous().view(b, h, tk_pad // 16, 16, d_pad)
    v_orig = v_kd[:, :, :, inv_t, :].reshape(b, h, tk_pad, d_pad)
    return v_orig[:, :, :tk, :d].float()


@torch.no_grad()
def fp8_flash_attention_reference_torch(
    q_fp8: torch.Tensor,
    s_q: torch.Tensor,
    k_fp8: torch.Tensor,
    s_k: torch.Tensor,
    v_fp8_perm: torch.Tensor,
    s_v: torch.Tensor,
    *,
    tk: int,
    d: int,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_mode: str = "where",
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    bias_prescaled_log2: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact algorithmic FP8 E4M3 reference matching ``_FlashFwdFp8Kernel`` math (including ``P * 256``)."""
    if mask_mode not in ("where", "additive"):
        raise ValueError(f"mask_mode must be 'where' or 'additive', got {mask_mode!r}")
    b, h, tq, _ = (int(x) for x in q_fp8.shape)
    if b == 0 or h == 0 or tq == 0 or d == 0:
        return torch.empty((b, h, tq, d), device=q_fp8.device, dtype=out_dtype)
    if tk == 0:
        return torch.zeros((b, h, tq, d), device=q_fp8.device, dtype=out_dtype)

    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    log2_e = float(constants.LOG2_E)
    q_f = q_fp8.float()
    k_f = k_fp8[:, :, :tk, :].float()
    # Unpermute V_perm back to verify the stored permuted tensor end-to-end.
    v_f = unpermute_v_fp8_torch(v_fp8_perm, tk=tk, d=d)

    # Fold scale * LOG2_E * s_q * s_k exactly as in _FlashFwdFp8Kernel.
    qk_scale_log2 = (sc * log2_e) * s_q.float().unsqueeze(-1) * s_k.float()[:, :, None, None]
    logits_log2 = torch.einsum("bhqd,bhkd->bhqk", q_f, k_f) * qk_scale_log2

    if bias is not None:
        b_exp = bias.expand(b, h, tq, tk).float()
        logits_log2 = logits_log2 + (b_exp if bias_prescaled_log2 else (b_exp * log2_e))

    if key_mask is not None:
        keep = key_mask.bool()[:, None, None, :tk]
        if mask_mode == "where":
            logits_log2 = logits_log2.masked_fill(~keep, float(constants.FLOAT32_MIN))
        else:
            logits_log2 = logits_log2 - (float(mask_value) * log2_e) * (~keep).float()

    m = logits_log2.amax(dim=-1, keepdim=True)
    all_neg_inf = torch.isneginf(m)
    m_safe = torch.where(all_neg_inf, torch.zeros_like(m), m)
    # Match kernel's exact (s - m_safe) + 8.0 so P_s in [0, 256] without overflow at large |m_safe|.
    p_s = torch.exp2((logits_log2 - m_safe) + FP8_P_SHIFT_LOG2)
    p_s = torch.where(all_neg_inf, torch.zeros_like(p_s), p_s)
    l_s = p_s.sum(dim=-1, keepdim=True)
    p_q = p_s.clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()

    inv_l = torch.where(l_s > 0.0, torch.div(1.0, l_s), torch.zeros_like(l_s))
    acc_o = torch.einsum("bhqk,bhkd->bhqd", p_q, v_f)
    out = acc_o * inv_l * s_v[:, :, None, :d].float()
    return out.to(out_dtype)


@torch.no_grad()
def fp8_fullop_triangle_attention_torch(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    band_rows: int = 64,
    fast_variance: bool = AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
    key_mask_swapped: bool = AF3_TRUNK_CONVENTIONS.key_mask_swapped,
    bias_from_untransposed: bool = AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
    mask_mode: str = AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
    bias_prescaled_log2: bool = True,
) -> torch.Tensor:
    """CPU/Torch full-op reference ``act += FP8_TriAttn(act)`` matching ``AF3_TRUNK_CONVENTIONS``."""
    n = int(act.shape[0])
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(act.dtype).contiguous()
    w_out = w.output.to(act.dtype)
    w_bias = (w.pair_bias.float() * constants.LOG2_E).to(act.dtype) if bias_prescaled_log2 else w.pair_bias.to(act.dtype)

    bias_raw = layer_norm_linear(
        act, w.norm_scale, w.norm_offset, w_bias, fast_variance=fast_variance, backend="torch"
    )
    bias = bias_raw.permute(2, 0, 1).contiguous()  # [H, N, N]
    if transpose and not bias_from_untransposed:
        bias = bias.transpose(-1, -2).contiguous()

    km = pair_mask.transpose(0, 1).bool() if key_mask_swapped else pair_mask.bool()
    if transpose and not key_mask_swapped:
        km = km.transpose(0, 1)

    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
        proj = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=fast_variance, backend="torch"
        )
        q, k, v, gate = proj.split(hd, dim=-1)

        def _by_head(t: torch.Tensor) -> torch.Tensor:
            u = t.unflatten(-1, (heads, dim))
            return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = prequant_qkv_fp8_torch(_by_head(q), _by_head(k), _by_head(v))
        out_bh = fp8_flash_attention_reference_torch(
            q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v,
            tk=n, d=dim, bias=bias[None].expand(band, heads, n, n),
            key_mask=km[r0 : r0 + band], mask_mode=mask_mode,
            bias_prescaled_log2=bias_prescaled_log2, out_dtype=act.dtype,
        )
        out_band = (out_bh.permute(2, 0, 1, 3) if transpose else out_bh.permute(0, 2, 1, 3)).reshape(*rows.shape[:2], hd)
        gated_projection(out_band, gate, w_out, residual=rows, out=rows, backend="torch")
    return act


# ------------------------------------------------------------------ Exact 32-Lane Software Warp Simulator


def _e4m3_u8_to_f32_scalar(byte_val: int) -> float:
    return float(torch.tensor([byte_val & 0xFF], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item())


def _f32_to_e4m3_u8_scalar(val: float) -> int:
    t = torch.tensor([val], dtype=torch.float32).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return int(t.view(torch.uint8).item())


def _sim_cvt_e4m3x2(lo: float, hi: float) -> int:
    """Exact bit-level simulation of ``cvt_rn_satfinite_e4m3x2_f32(lo, hi)`` (lo in [7:0], hi in [15:8])."""
    return _f32_to_e4m3_u8_scalar(lo) | (_f32_to_e4m3_u8_scalar(hi) << 8)


def _sim_prmt_0x5410(a: int, b: int) -> int:
    """Exact bit-level simulation of PTX ``prmt.b32 d, a, b, 0x5410``."""
    return (a & 0xFFFF) | ((b & 0xFFFF) << 16)


def _sim_ldmatrix_m8n8_x4(smem: bytearray, lane_addrs: list[int]) -> list[tuple[int, int, int, int]]:
    """Exact 32-lane simulation of PTX ``ldmatrix.sync.aligned.m8n8.x4.shared.b16``.

    Lanes ``m*8 + r`` (``m in 0..3, r in 0..7``) supply the 16-byte row address of matrix ``m``, row ``r``.
    After the instruction, lane ``l`` (``gid = l >> 2, tid = l & 3``) receives 4 bytes
    ``[4*tid .. 4*tid+3]`` of row ``gid`` of matrix ``m`` in output register ``m``.
    """
    mats = [[0] * 8 for _ in range(4)]
    for m in range(4):
        for r in range(8):
            addr = lane_addrs[m * 8 + r]
            mats[m][r] = int.from_bytes(smem[addr : addr + 16], "little")
    out: list[tuple[int, int, int, int]] = []
    for lane in range(32):
        gid = lane >> 2
        tid = lane & 3
        shift = tid * 32
        regs = tuple((mats[m][gid] >> shift) & 0xFFFFFFFF for m in range(4))
        out.append(regs)  # type: ignore[arg-type]
    return out


def _sim_mma_m16n8k32_e4m3(
    lane_a: list[tuple[int, int, int, int]],
    lane_b: list[tuple[int, int]],
    lane_c: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Exact 32-lane simulation of PTX 8.4 ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``.

    Reconstructs full ``A [16, 32]`` and ``B_T [8, 32]`` strictly from per-lane PTX ISA 8.4
    register bit positions, performs ``D = A @ B_T^T + C``, and scatters back to per-lane ``d0..d3``.
    """
    a_mat = [[0.0] * 32 for _ in range(16)]
    b_mat = [[0.0] * 32 for _ in range(8)]
    for lane in range(32):
        gid = lane >> 2
        tid = lane & 3
        a0, a1, a2, a3 = lane_a[lane]
        b0, b1 = lane_b[lane]
        for byte_i in range(4):
            k_lo = 4 * tid + byte_i
            k_hi = 16 + k_lo
            a_mat[gid][k_lo] = _e4m3_u8_to_f32_scalar((a0 >> (8 * byte_i)) & 0xFF)
            a_mat[gid + 8][k_lo] = _e4m3_u8_to_f32_scalar((a1 >> (8 * byte_i)) & 0xFF)
            a_mat[gid][k_hi] = _e4m3_u8_to_f32_scalar((a2 >> (8 * byte_i)) & 0xFF)
            a_mat[gid + 8][k_hi] = _e4m3_u8_to_f32_scalar((a3 >> (8 * byte_i)) & 0xFF)
            b_mat[gid][k_lo] = _e4m3_u8_to_f32_scalar((b0 >> (8 * byte_i)) & 0xFF)
            b_mat[gid][k_hi] = _e4m3_u8_to_f32_scalar((b1 >> (8 * byte_i)) & 0xFF)

    out: list[tuple[float, float, float, float]] = []
    for lane in range(32):
        gid = lane >> 2
        tid = lane & 3
        c0, c1, c2, c3 = lane_c[lane]
        n0 = 2 * tid
        n1 = n0 + 1
        d0 = c0 + sum(a_mat[gid][k] * b_mat[n0][k] for k in range(32))
        d1 = c1 + sum(a_mat[gid][k] * b_mat[n1][k] for k in range(32))
        d2 = c2 + sum(a_mat[gid + 8][k] * b_mat[n0][k] for k in range(32))
        d3 = c3 + sum(a_mat[gid + 8][k] * b_mat[n1][k] for k in range(32))
        out.append((d0, d1, d2, d3))
    return out


def simulate_warp_fp8_qk_and_pv(
    q_u8: torch.Tensor,
    k_u8: torch.Tensor,
    p_e4m3: torch.Tensor,
    v_u8: torch.Tensor,
    *,
    v_perm: Sequence[int] = V_K16_PERM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact 32-lane warp simulation of ``_FlashFwdFp8Kernel``'s ``QK^T`` and ``PV`` paths.

    Inputs:
      - ``q_u8``:   ``[16, 32]`` uint8 raw E4M3FN bytes
      - ``k_u8``:   ``[64, 32]`` uint8 raw E4M3FN bytes
      - ``p_e4m3``: ``[16, 64]`` float32 (exact E4M3FN-quantized probabilities per tile)
      - ``v_u8``:   ``[64, 32]`` uint8 raw E4M3FN bytes (unpermuted; this function applies ``v_perm``)
    Returns ``(S_sim [16, 64] fp32, O_sim [16, 32] fp32)``.
    """
    # 1. Stage Q [16, 32] and K [64, 32] into swizzled SMEM (d_chunks = 2).
    sq_smem = bytearray(16 * 32)
    for r in range(16):
        for chk in range(2):
            swz = flash_swz_cpu(r, chk, 2)
            off = (r * 2 + swz) * 16
            sq_smem[off : off + 16] = bytes(q_u8[r, chk * 16 : (chk + 1) * 16].tolist())

    sk_smem = bytearray(64 * 32)
    for r in range(64):
        for chk in range(2):
            swz = flash_swz_cpu(r, chk, 2)
            off = (r * 2 + swz) * 16
            sk_smem[off : off + 16] = bytes(k_u8[r, chk * 16 : (chk + 1) * 16].tolist())

    # 2. Load Q fragment into registers via ldmatrix_m8n8_x4_b16.
    q_addrs = [
        ((lane & 15) * 2 + flash_swz_cpu(lane & 15, lane >> 4, 2)) * 16
        for lane in range(32)
    ]
    q_frag = _sim_ldmatrix_m8n8_x4(sq_smem, q_addrs)

    # 3. Compute S = Q @ K^T across 4 kj_pairs (8 m16n8k32 MMAs).
    scores_lane = [[0.0] * 32 for _ in range(32)]
    for kj_pair in range(4):
        k_addrs = []
        for lane in range(32):
            lane_hi = lane >> 4
            lane_mid = (lane >> 3) & 1
            lane_trans_k = (lane_hi << 3) | (lane & 7)
            kr_loc = kj_pair * 16 + lane_trans_k
            k_addrs.append((kr_loc * 2 + flash_swz_cpu(kr_loc, lane_mid, 2)) * 16)
        k_frag = _sim_ldmatrix_m8n8_x4(sk_smem, k_addrs)
        b0 = (kj_pair * 2) * 4
        b1 = b0 + 4
        c0 = [(scores_lane[ln][b0 + 0], scores_lane[ln][b0 + 1], scores_lane[ln][b0 + 2], scores_lane[ln][b0 + 3]) for ln in range(32)]
        d0 = _sim_mma_m16n8k32_e4m3(q_frag, [(k_frag[ln][0], k_frag[ln][1]) for ln in range(32)], c0)
        c1 = [(scores_lane[ln][b1 + 0], scores_lane[ln][b1 + 1], scores_lane[ln][b1 + 2], scores_lane[ln][b1 + 3]) for ln in range(32)]
        d1 = _sim_mma_m16n8k32_e4m3(q_frag, [(k_frag[ln][2], k_frag[ln][3]) for ln in range(32)], c1)
        for ln in range(32):
            scores_lane[ln][b0 : b0 + 4] = list(d0[ln])
            scores_lane[ln][b1 : b1 + 4] = list(d1[ln])

    s_sim = torch.zeros((16, 64), dtype=torch.float32)
    for ln in range(32):
        gid = ln >> 2
        tid = ln & 3
        for kj in range(8):
            base = kj * 4
            s_sim[gid, kj * 8 + 2 * tid] = scores_lane[ln][base + 0]
            s_sim[gid, kj * 8 + 2 * tid + 1] = scores_lane[ln][base + 1]
            s_sim[gid + 8, kj * 8 + 2 * tid] = scores_lane[ln][base + 2]
            s_sim[gid + 8, kj * 8 + 2 * tid + 1] = scores_lane[ln][base + 3]

    # 4. Populate per-lane scores registers with p_e4m3 (exact layout after softmax).
    p_lane = [[0.0] * 32 for _ in range(32)]
    for ln in range(32):
        gid = ln >> 2
        tid = ln & 3
        for kj in range(8):
            base = kj * 4
            p_lane[ln][base + 0] = float(p_e4m3[gid, kj * 8 + 2 * tid].item())
            p_lane[ln][base + 1] = float(p_e4m3[gid, kj * 8 + 2 * tid + 1].item())
            p_lane[ln][base + 2] = float(p_e4m3[gid + 8, kj * 8 + 2 * tid].item())
            p_lane[ln][base + 3] = float(p_e4m3[gid + 8, kj * 8 + 2 * tid + 1].item())

    # 5. Build V_perm [32, 64] with v_perm on every 16-k block and stage into swizzled sV (v_k_chunks = 4).
    perm_t = torch.tensor(list(v_perm), dtype=torch.long)
    v_perm_dk = v_u8.view(4, 16, 32)[:, perm_t, :].reshape(64, 32).transpose(0, 1).contiguous()  # [32, 64]
    sv_smem = bytearray(32 * 64)
    for d_loc in range(32):
        for k_chk in range(4):
            swz = flash_swz_cpu(d_loc, k_chk, 4)
            off = (d_loc * 4 + swz) * 16
            sv_smem[off : off + 16] = bytes(v_perm_dk[d_loc, k_chk * 16 : (k_chk + 1) * 16].tolist())

    # 6. Compute O = P @ V across ks_half in (0, 1) and dj_pair in (0, 1) with ZERO shuffles.
    acc_lane = [[0.0] * 16 for _ in range(32)]  # 4 n8 tiles = 16 floats/lane
    for ks_half in range(2):
        b0 = (ks_half * 4 + 0) * 4
        b1 = (ks_half * 4 + 1) * 4
        b2 = (ks_half * 4 + 2) * 4
        b3 = (ks_half * 4 + 3) * 4
        p_frag = []
        for ln in range(32):
            pl = p_lane[ln]
            pa0 = _sim_prmt_0x5410(_sim_cvt_e4m3x2(pl[b0 + 0], pl[b0 + 1]), _sim_cvt_e4m3x2(pl[b1 + 0], pl[b1 + 1]))
            pa1 = _sim_prmt_0x5410(_sim_cvt_e4m3x2(pl[b0 + 2], pl[b0 + 3]), _sim_cvt_e4m3x2(pl[b1 + 2], pl[b1 + 3]))
            pa2 = _sim_prmt_0x5410(_sim_cvt_e4m3x2(pl[b2 + 0], pl[b2 + 1]), _sim_cvt_e4m3x2(pl[b3 + 0], pl[b3 + 1]))
            pa3 = _sim_prmt_0x5410(_sim_cvt_e4m3x2(pl[b2 + 2], pl[b2 + 3]), _sim_cvt_e4m3x2(pl[b3 + 2], pl[b3 + 3]))
            p_frag.append((pa0, pa1, pa2, pa3))
        for dj_pair in range(2):
            v_addrs = []
            for ln in range(32):
                lane_hi = ln >> 4
                lane_mid = (ln >> 3) & 1
                lane_trans_k = (lane_hi << 3) | (ln & 7)
                vd_row = dj_pair * 16 + lane_trans_k
                vk_chk = ks_half * 2 + lane_mid
                v_addrs.append((vd_row * 4 + flash_swz_cpu(vd_row, vk_chk, 4)) * 16)
            v_frag = _sim_ldmatrix_m8n8_x4(sv_smem, v_addrs)
            db0 = (dj_pair * 2) * 4
            db1 = db0 + 4
            c0 = [tuple(acc_lane[ln][db0 : db0 + 4]) for ln in range(32)]
            d0 = _sim_mma_m16n8k32_e4m3(p_frag, [(v_frag[ln][0], v_frag[ln][1]) for ln in range(32)], c0)  # type: ignore[arg-type]
            c1 = [tuple(acc_lane[ln][db1 : db1 + 4]) for ln in range(32)]
            d1 = _sim_mma_m16n8k32_e4m3(p_frag, [(v_frag[ln][2], v_frag[ln][3]) for ln in range(32)], c1)  # type: ignore[arg-type]
            for ln in range(32):
                acc_lane[ln][db0 : db0 + 4] = list(d0[ln])
                acc_lane[ln][db1 : db1 + 4] = list(d1[ln])

    o_sim = torch.zeros((16, 32), dtype=torch.float32)
    for ln in range(32):
        gid = ln >> 2
        tid = ln & 3
        for dj in range(4):
            db = dj * 4
            o_sim[gid, dj * 8 + 2 * tid] = acc_lane[ln][db + 0]
            o_sim[gid, dj * 8 + 2 * tid + 1] = acc_lane[ln][db + 1]
            o_sim[gid + 8, dj * 8 + 2 * tid] = acc_lane[ln][db + 2]
            o_sim[gid + 8, dj * 8 + 2 * tid + 1] = acc_lane[ln][db + 3]

    return s_sim, o_sim


def verify_m16n8k32_fragment_bijection() -> dict[str, Any]:
    """Verify exact 0.0 algebraic error on integer E4M3 and <1e-4 on random E4M3, plus swizzle bank-conflict check."""
    gen = torch.Generator(device="cpu").manual_seed(7801)
    # 1. Exact integer E4M3 test -> exact 0.0 error!
    q_int = torch.randint(-4, 5, (16, 32), generator=gen, dtype=torch.int32).float().to(torch.float8_e4m3fn)
    k_int = torch.randint(-4, 5, (64, 32), generator=gen, dtype=torch.int32).float().to(torch.float8_e4m3fn)
    p_int = torch.randint(0, 9, (16, 64), generator=gen, dtype=torch.int32).float().to(torch.float8_e4m3fn)
    v_int = torch.randint(-4, 5, (64, 32), generator=gen, dtype=torch.int32).float().to(torch.float8_e4m3fn)

    s_int, o_int = simulate_warp_fp8_qk_and_pv(
        q_int.view(torch.uint8), k_int.view(torch.uint8), p_int.float(), v_int.view(torch.uint8)
    )
    s_ref_int = q_int.float() @ k_int.float().T
    o_ref_int = p_int.float() @ v_int.float()
    qk_int_max_abs = float((s_int - s_ref_int).abs().max().item())
    pv_int_max_abs = float((o_int - o_ref_int).abs().max().item())

    # 2. Random fractional E4M3 test.
    q_rnd = (torch.randn((16, 32), generator=gen) * 1.5).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    k_rnd = (torch.randn((64, 32), generator=gen) * 1.5).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    p_rnd = (torch.rand((16, 64), generator=gen) * 256.0).to(torch.float8_e4m3fn)
    v_rnd = (torch.randn((64, 32), generator=gen) * 1.5).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    s_rnd, o_rnd = simulate_warp_fp8_qk_and_pv(
        q_rnd.view(torch.uint8), k_rnd.view(torch.uint8), p_rnd.float(), v_rnd.view(torch.uint8)
    )
    qk_rnd_max_abs = float((s_rnd - (q_rnd.float() @ k_rnd.float().T)).abs().max().item())
    pv_rnd_max_abs = float((o_rnd - (p_rnd.float() @ v_rnd.float())).abs().max().item())

    # 3. Negative guard: identity permutation instead of V_K16_PERM MUST fail badly.
    _, o_bad = simulate_warp_fp8_qk_and_pv(
        q_int.view(torch.uint8),
        k_int.view(torch.uint8),
        p_int.float(),
        v_int.view(torch.uint8),
        v_perm=tuple(range(16)),
    )
    broken_perm_max_abs = float((o_bad - o_ref_int).abs().max().item())

    # 4. Zero bank conflicts across all 8-row ldmatrix phases for d_chunks=2 (sQ/sK) and d_chunks=4 (sV).
    bank_conflict_free = True
    for d_chunks in (2, 4):
        for chk in range(d_chunks):
            for r0 in range(0, 64, 8):
                banks: set[int] = set()
                for dr in range(8):
                    r = r0 + dr
                    byte_off = (r * d_chunks + flash_swz_cpu(r, chk, d_chunks)) * 16
                    b0 = (byte_off // 4) % 32
                    for db in range(4):
                        banks.add((b0 + db) % 32)
                if len(banks) != 32:
                    bank_conflict_free = False

    passed = (
        qk_int_max_abs == 0.0
        and pv_int_max_abs == 0.0
        and qk_rnd_max_abs < 1e-4
        and pv_rnd_max_abs < 1e-3
        and broken_perm_max_abs > 10.0
        and bank_conflict_free
    )
    return {
        "passed": passed,
        "qk_int_max_abs": qk_int_max_abs,
        "pv_int_max_abs": pv_int_max_abs,
        "qk_rnd_max_abs": round(qk_rnd_max_abs, 7),
        "pv_rnd_max_abs": round(pv_rnd_max_abs, 7),
        "broken_perm_max_abs": round(broken_perm_max_abs, 4),
        "bank_conflict_free": bank_conflict_free,
    }


# ------------------------------------------------------------------ Fused Triton FP8 Prequant + V-Permute


if _triton_available():
    import triton
    import triton.language as tl

    _T_E4M3_MAX = tl.constexpr(FP8_E4M3_MAX)
    _T_SCALE_FLOOR = tl.constexpr(FP8_SCALE_FLOOR)

    @triton.jit(do_not_specialize=("TQ", "TK", "D", "n_tk_tiles"))
    def _prequant_q_and_kv_amax_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Q_FP8_ptr,
        S_Q_ptr,
        K_AMAX_ptr,
        V_AMAX_ptr,
        H,
        TQ,
        TK,
        D,
        n_tk_tiles,
        sq0,
        sq1,
        sq2,
        sq3,
        sk0,
        sk1,
        sk2,
        sk3,
        sv0,
        sv1,
        sv2,
        sv3,
        BLOCK_T: tl.constexpr,
        D_PAD: tl.constexpr,
    ):
        """Pass 1: quantize ``Q`` per row (zero-copy strided) and collect ``K``/``V`` tile amaxes."""
        bh = tl.program_id(0).to(tl.int64)
        t_blk = tl.program_id(1).to(tl.int64)
        b64 = bh // H
        h64 = bh % H

        t_off = t_blk * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        d_off = tl.arange(0, D_PAD).to(tl.int64)
        d_mask = d_off < D

        if t_blk * BLOCK_T < TQ:
            q_t_mask = t_off < TQ
            q_ptrs = Q_ptr + b64 * sq0 + h64 * sq1 + t_off[:, None] * sq2 + d_off[None, :] * sq3
            q_tile = tl.load(q_ptrs, mask=q_t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            q_amax = tl.max(tl.abs(q_tile), axis=1)
            s_q = tl.div_rn(tl.maximum(q_amax, _T_SCALE_FLOOR), tl.full((), 448.0, tl.float32))
            q_scaled = tl.minimum(tl.maximum(tl.div_rn(q_tile, s_q[:, None]), -_T_E4M3_MAX), _T_E4M3_MAX)
            q_fp8 = q_scaled.to(tl.float8e4nv)
            q_out_ptrs = Q_FP8_ptr + (bh * TQ + t_off[:, None]) * D_PAD + d_off[None, :]
            tl.store(q_out_ptrs, q_fp8, mask=q_t_mask[:, None])
            tl.store(S_Q_ptr + bh * TQ + t_off, s_q, mask=q_t_mask)

        if t_blk < n_tk_tiles:
            k_t_mask = t_off < TK
            kv_mask = k_t_mask[:, None] & d_mask[None, :]
            k_ptrs = K_ptr + b64 * sk0 + h64 * sk1 + t_off[:, None] * sk2 + d_off[None, :] * sk3
            k_tile = tl.load(k_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            k_amax = tl.max(tl.max(tl.abs(k_tile), axis=1), axis=0)
            tl.store(K_AMAX_ptr + bh * n_tk_tiles + t_blk, k_amax)

            v_ptrs = V_ptr + b64 * sv0 + h64 * sv1 + t_off[:, None] * sv2 + d_off[None, :] * sv3
            v_tile = tl.load(v_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            v_amax = tl.max(tl.abs(v_tile), axis=0)
            tl.store(V_AMAX_ptr + (bh * n_tk_tiles + t_blk) * D_PAD + d_off, v_amax)

    @triton.jit(do_not_specialize=("n_tk_tiles",))
    def _reduce_kv_scales_kernel(
        K_AMAX_ptr,
        V_AMAX_ptr,
        S_K_ptr,
        S_V_ptr,
        n_tk_tiles,
        D_PAD: tl.constexpr,
        REDUCE_BLK: tl.constexpr,
    ):
        """Pass 2: deterministic tree reduction of ``K`` (per-bh) and ``V`` (per-bhd) amaxes."""
        bh = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, D_PAD).to(tl.int64)
        r_off = tl.arange(0, REDUCE_BLK).to(tl.int64)

        k_acc = tl.full((), 0.0, tl.float32)
        v_acc = tl.zeros([D_PAD], dtype=tl.float32)
        for base in range(0, n_tk_tiles, REDUCE_BLK):
            idx = base + r_off
            rm = idx < n_tk_tiles
            kv_vals = tl.load(K_AMAX_ptr + bh * n_tk_tiles + idx, mask=rm, other=0.0)
            k_acc = tl.maximum(k_acc, tl.max(kv_vals, axis=0))
            vv_vals = tl.load(
                V_AMAX_ptr + (bh * n_tk_tiles + idx[:, None]) * D_PAD + d_off[None, :],
                mask=rm[:, None],
                other=0.0,
            )
            v_acc = tl.maximum(v_acc, tl.max(vv_vals, axis=0))

        s_k = tl.div_rn(tl.maximum(k_acc, _T_SCALE_FLOOR), tl.full((), 448.0, tl.float32))
        s_v = tl.div_rn(tl.maximum(v_acc, _T_SCALE_FLOOR), tl.full((), 448.0, tl.float32))
        tl.store(S_K_ptr + bh, s_k)
        tl.store(S_V_ptr + bh * D_PAD + d_off, s_v)

    @triton.jit(do_not_specialize=("TK", "TK_pad", "D"))
    def _quant_kv_perm_kernel(
        K_ptr,
        V_ptr,
        S_K_ptr,
        S_V_ptr,
        K_FP8_ptr,
        V_FP8_PERM_ptr,
        H,
        TK,
        TK_pad,
        D,
        sk0,
        sk1,
        sk2,
        sk3,
        sv0,
        sv1,
        sv2,
        sv3,
        D_PAD: tl.constexpr,
    ):
        """Pass 3: quantize ``K -> [B, H, TK_pad, D_PAD]`` and ``V -> [B, H, D_PAD, TK_pad]`` with ``V_K16_PERM``."""
        bh = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1).to(tl.int64)
        b64 = bh // H
        h64 = bh % H

        d_off = tl.arange(0, D_PAD).to(tl.int64)
        d_mask = d_off < D
        k_slot = tl.arange(0, 64).to(tl.int64)
        k_off = k_blk * 64 + k_slot

        s_k = tl.load(S_K_ptr + bh)
        s_v = tl.load(S_V_ptr + bh * D_PAD + d_off)

        # Quantize K [64, D_PAD] -> K_FP8 [B, H, TK_pad, D_PAD] (zero-padded in TK..TK_pad and D..D_PAD).
        k_ptrs = K_ptr + b64 * sk0 + h64 * sk1 + k_off[:, None] * sk2 + d_off[None, :] * sk3
        k_tile = tl.load(k_ptrs, mask=(k_off[:, None] < TK) & d_mask[None, :], other=0.0).to(tl.float32)
        k_fp8 = tl.minimum(tl.maximum(tl.div_rn(k_tile, s_k), -_T_E4M3_MAX), _T_E4M3_MAX).to(tl.float8e4nv)
        k_out_ptrs = K_FP8_ptr + (bh * TK_pad + k_off[:, None]) * D_PAD + d_off[None, :]
        tl.store(k_out_ptrs, k_fp8)

        # Quantize V with exact V_K16_PERM = [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15] and coalesce-store [D_PAD, 64].
        k_blk16 = (k_slot >> 4) << 4
        k_lo16 = k_slot & 15
        k_src_in_64 = k_blk16 + (((k_lo16 & 2) << 2) | ((k_lo16 >> 2) << 1) | (k_lo16 & 1))
        k_src = k_blk * 64 + k_src_in_64
        v_ptrs = V_ptr + b64 * sv0 + h64 * sv1 + k_src[:, None] * sv2 + d_off[None, :] * sv3
        v_tile = tl.load(v_ptrs, mask=(k_src[:, None] < TK) & d_mask[None, :], other=0.0).to(tl.float32)
        v_fp8_kd = tl.minimum(tl.maximum(tl.div_rn(v_tile, s_v[None, :]), -_T_E4M3_MAX), _T_E4M3_MAX).to(tl.float8e4nv)
        v_fp8_dk = tl.trans(v_fp8_kd)
        v_out_ptrs = V_FP8_PERM_ptr + (bh * D_PAD + d_off[:, None]) * TK_pad + k_off[None, :]
        tl.store(v_out_ptrs, v_fp8_dk)


def prequant_qkv_fp8_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    out_bufs: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused zero-copy strided Triton FP8 E4M3FN prequantizer + ``V_K16_PERM`` transposer (CUDA only)."""
    if not _triton_available():
        raise RuntimeError("prequant_qkv_fp8_triton requires triton on CUDA; no silent fallback")
    if q.device.type != "cuda" or k.device.type != "cuda" or v.device.type != "cuda":
        raise RuntimeError(f"prequant_qkv_fp8_triton requires CUDA tensors, got {q.device}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"q, k, v must be 4D [B, H, T, D], got {q.shape}, {k.shape}, {v.shape}")

    b, h, tq, d = (int(x) for x in q.shape)
    tk = int(k.shape[2])
    if k.shape[:2] != (b, h) or v.shape[:3] != (b, h, tk) or k.shape[3] != d or v.shape[3] != d:
        raise ValueError(f"incompatible q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")

    d_pad = _pad_dim_fp8(d)
    tk_pad = _pad_tk_fp8(tk)
    dev = q.device
    n_t_tiles = ceil_div(max(tq, tk), PREQUANT_BLOCK_T)
    n_tk_tiles = ceil_div(tk, PREQUANT_BLOCK_T)
    n_k64 = tk_pad // _BK_FP8

    if out_bufs is not None:
        q_fp8 = out_bufs["q_fp8"][:b]
        s_q = out_bufs["s_q"][:b]
        k_fp8 = out_bufs["k_fp8"][:b]
        s_k = out_bufs["s_k"][:b]
        v_fp8_perm = out_bufs["v_fp8_perm"][:b]
        s_v = out_bufs["s_v"][:b]
        k_amax = out_bufs["k_amax"][:b]
        v_amax = out_bufs["v_amax"][:b]
    else:
        q_fp8 = torch.empty((b, h, tq, d_pad), device=dev, dtype=torch.float8_e4m3fn)
        s_q = torch.empty((b, h, tq), device=dev, dtype=torch.float32)
        k_fp8 = torch.empty((b, h, tk_pad, d_pad), device=dev, dtype=torch.float8_e4m3fn)
        s_k = torch.empty((b, h), device=dev, dtype=torch.float32)
        v_fp8_perm = torch.empty((b, h, d_pad, tk_pad), device=dev, dtype=torch.float8_e4m3fn)
        s_v = torch.empty((b, h, d_pad), device=dev, dtype=torch.float32)
        k_amax = torch.empty((b, h, max(1, n_tk_tiles)), device=dev, dtype=torch.float32)
        v_amax = torch.empty((b, h, max(1, n_tk_tiles), d_pad), device=dev, dtype=torch.float32)

    if b == 0 or h == 0 or (tq == 0 and tk == 0):
        return q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v

    bh = b * h
    _prequant_q_and_kv_amax_kernel[(bh, n_t_tiles)](
        q, k, v, q_fp8, s_q, k_amax, v_amax,
        h, tq, tk, d, n_tk_tiles,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        BLOCK_T=PREQUANT_BLOCK_T,
        D_PAD=d_pad,
        num_warps=PREQUANT_NUM_WARPS,
        num_stages=1,
    )
    if tk > 0:
        _reduce_kv_scales_kernel[(bh,)](
            k_amax, v_amax, s_k, s_v,
            n_tk_tiles,
            D_PAD=d_pad,
            REDUCE_BLK=PREQUANT_REDUCE_BLK,
            num_warps=PREQUANT_NUM_WARPS,
            num_stages=1,
        )
        _quant_kv_perm_kernel[(bh, n_k64)](
            k, v, s_k, s_v, k_fp8, v_fp8_perm,
            h, tk, tk_pad, d,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            D_PAD=d_pad,
            num_warps=PREQUANT_NUM_WARPS,
            num_stages=1,
        )
    else:
        s_k.fill_(FP8_SCALE_FLOOR / FP8_E4M3_MAX)
        s_v.fill_(FP8_SCALE_FLOOR / FP8_E4M3_MAX)

    return q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v


# ------------------------------------------------------------------ CuTe DSL FP8 FlashAttention Kernel (SM89+/SM120)

_COMPILED_FLASH_FP8: dict = {}

if is_cute_dsl_available():
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cute_utils
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    from src.kernels._cute_dsl_primitives import (
        cp_async_cg_16_pred,
        cp_async_commit,
        cp_async_wait_group_0,
        cvt_rn_satfinite_e4m3x2_f32,
        div_rn_f32,
        exp2_f32,
        f32_as_i32,
        i32_as_f32,
        ld_global_f32,
        ld_shared_b32,
        ld_shared_f32,
        ld_shared_u16,
        ldmatrix_m8n8_x4_b16,
        max_f32,
        pack_halfx2_f32,
        quad_max_f32,
        quad_sum_f32,
        smem_ptr_u32,
        st_elem_f32,
        st_global_b32,
        unpack_halfx2_f32,
    )
    from src.kernels._flash_cute import (
        _compute_tile_coords,
        _flash_load_bias_async,
        _flash_load_bias_scalar,
        _flash_load_mask_async,
        _flash_load_mask_sync,
        _flash_swz,
    )

    @dsl_user_op
    def mma_m16n8k32_e4m3_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
        """Warp mma.sync m16n8k32 (FP8 E4M3 x E4M3 -> FP32 accumulate; base SM89+/SM120 PTX 8.4)."""
        struct_ty = llvm.StructType.get_literal([T.f32()] * 4)
        args = [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
        args += [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)]
        res = llvm.inline_asm(
            struct_ty,
            args,
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def prmt_b32_lo16_pair(lo16, hi16, *, loc=None, ip=None):
        """Pack low 16 bits of ``lo16`` and low 16 bits of ``hi16`` into one i32 via ``prmt.b32 0x5410``."""
        return cutlass.Int32(
            llvm.inline_asm(
                T.i32(),
                [cutlass.Int32(lo16).ir_value(loc=loc, ip=ip), cutlass.Int32(hi16).ir_value(loc=loc, ip=ip)],
                "prmt.b32 $0, $1, $2, 0x5410;",
                "=r,r,r",
                has_side_effects=False,
                asm_dialect=0,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def cp_async_cg_16_full(smem_u32, gmem_u64, *, loc=None, ip=None):
        """Unconditional 16-byte ``cp.async.cg.shared.global`` for guaranteed-in-bounds padded tiles."""
        llvm.inline_asm(
            None,
            [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip), cutlass.Int64(gmem_u64).ir_value(loc=loc, ip=ip)],
            "cp.async.cg.shared.global [$0], [$1], 16;",
            "r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _flash_fp8_load_q_async(
        q_base_ptr: cutlass.Int64,
        tile_u32: cutlass.Int32,
        q0: cutlass.Int32,
        TQ: cutlass.Int32,
        sq2: cutlass.Int64,
        tidx: cutlass.Int32,
        bq: int,
        d_chunks_fp8: int,
        threads: int,
    ):
        total = bq * d_chunks_fp8
        if cutlass.const_expr(total >= threads):
            iters = total // threads
            for it in cutlass.range_constexpr(iters):
                chunk_idx = tidx + it * threads
                r_loc = chunk_idx // d_chunks_fp8
                c_chk = chunk_idx % d_chunks_fp8
                swz_c = _flash_swz(r_loc, c_chk, d_chunks_fp8)
                smem_addr = tile_u32 + (r_loc * d_chunks_fp8 + swz_c) * 16
                g_row = q0 + r_loc
                ok = g_row < TQ
                sr = cutlass.Int64(g_row) if ok else cutlass.Int64(0)
                sc = cutlass.Int64(c_chk * 16) if ok else cutlass.Int64(0)
                valid_i32 = cutlass.Int32(1) if ok else cutlass.Int32(0)
                cp_async_cg_16_pred(smem_addr, q_base_ptr + sr * sq2 + sc, valid_i32)
        else:
            if tidx < total:
                chunk_idx = tidx
                r_loc = chunk_idx // d_chunks_fp8
                c_chk = chunk_idx % d_chunks_fp8
                swz_c = _flash_swz(r_loc, c_chk, d_chunks_fp8)
                smem_addr = tile_u32 + (r_loc * d_chunks_fp8 + swz_c) * 16
                g_row = q0 + r_loc
                ok = g_row < TQ
                sr = cutlass.Int64(g_row) if ok else cutlass.Int64(0)
                sc = cutlass.Int64(c_chk * 16) if ok else cutlass.Int64(0)
                valid_i32 = cutlass.Int32(1) if ok else cutlass.Int32(0)
                cp_async_cg_16_pred(smem_addr, q_base_ptr + sr * sq2 + sc, valid_i32)

    @cute.jit
    def _flash_fp8_load_kv_async(
        k_base_ptr: cutlass.Int64,
        v_base_ptr: cutlass.Int64,
        sk_stage_u32: cutlass.Int32,
        sv_stage_u32: cutlass.Int32,
        k0: cutlass.Int32,
        sk2: cutlass.Int64,
        sv2: cutlass.Int64,
        tidx: cutlass.Int32,
        d_pad: int,
        d_chunks_fp8: int,
        threads: int,
    ):
        # Fast fused 256-thread path for D=32 (128 K chunks + 128 V chunks -> 1 cp.async per thread, 0 idle warps).
        if cutlass.const_expr(d_pad == 32 and threads == 256):
            if tidx < 128:
                r_loc = tidx >> 1
                c_chk = tidx & 1
                swz_c = _flash_swz(r_loc, c_chk, 2)
                smem_addr = sk_stage_u32 + (r_loc * 2 + swz_c) * 16
                cp_async_cg_16_full(
                    smem_addr,
                    k_base_ptr + cutlass.Int64(k0 + r_loc) * sk2 + cutlass.Int64(c_chk * 16),
                )
            else:
                v_idx = tidx - 128
                d_loc = v_idx >> 2
                k_chk = v_idx & 3
                swz_v = _flash_swz(d_loc, k_chk, 4)
                smem_addr_v = sv_stage_u32 + (d_loc * 4 + swz_v) * 16
                cp_async_cg_16_full(
                    smem_addr_v,
                    v_base_ptr + cutlass.Int64(d_loc) * sv2 + cutlass.Int64(k0 + k_chk * 16),
                )
        else:
            total_k = _BK_FP8 * d_chunks_fp8
            if cutlass.const_expr(total_k >= threads):
                iters_k = total_k // threads
                for it_k in cutlass.range_constexpr(iters_k):
                    c_idx = tidx + it_k * threads
                    r_loc = c_idx // d_chunks_fp8
                    c_chk = c_idx % d_chunks_fp8
                    swz_c = _flash_swz(r_loc, c_chk, d_chunks_fp8)
                    cp_async_cg_16_full(
                        sk_stage_u32 + (r_loc * d_chunks_fp8 + swz_c) * 16,
                        k_base_ptr + cutlass.Int64(k0 + r_loc) * sk2 + cutlass.Int64(c_chk * 16),
                    )
            else:
                if tidx < total_k:
                    r_loc = tidx // d_chunks_fp8
                    c_chk = tidx % d_chunks_fp8
                    swz_c = _flash_swz(r_loc, c_chk, d_chunks_fp8)
                    cp_async_cg_16_full(
                        sk_stage_u32 + (r_loc * d_chunks_fp8 + swz_c) * 16,
                        k_base_ptr + cutlass.Int64(k0 + r_loc) * sk2 + cutlass.Int64(c_chk * 16),
                    )
            total_v = d_pad * 4
            if cutlass.const_expr(total_v >= threads):
                iters_v = total_v // threads
                for it_v in cutlass.range_constexpr(iters_v):
                    v_idx = tidx + it_v * threads
                    d_loc = v_idx >> 2
                    k_chk = v_idx & 3
                    swz_v = _flash_swz(d_loc, k_chk, 4)
                    cp_async_cg_16_full(
                        sv_stage_u32 + (d_loc * 4 + swz_v) * 16,
                        v_base_ptr + cutlass.Int64(d_loc) * sv2 + cutlass.Int64(k0 + k_chk * 16),
                    )
            else:
                if tidx < total_v:
                    d_loc = tidx >> 2
                    k_chk = tidx & 3
                    swz_v = _flash_swz(d_loc, k_chk, 4)
                    cp_async_cg_16_full(
                        sv_stage_u32 + (d_loc * 4 + swz_v) * 16,
                        v_base_ptr + cutlass.Int64(d_loc) * sv2 + cutlass.Int64(k0 + k_chk * 16),
                    )

    @cute.jit
    def _flash_fp8_step_compute(
        q_reg: cute.Tensor,
        sq_r_u32: cutlass.Int32,
        sk_stage_u32: cutlass.Int32,
        sv_stage_u32: cutlass.Int32,
        sbias_stage_u32: cutlass.Int32,
        smask_stage_u32: cutlass.Int32,
        qk_scale_reg: cute.Tensor,
        acc_o: cute.Tensor,
        m_reg: cute.Tensor,
        l_reg: cute.Tensor,
        r_idx: int,
        k0: cutlass.Int32,
        TK: cutlass.Int32,
        warp: cutlass.Int32,
        lane: cutlass.Int32,
        add_mask: cutlass.Float32,
        log2_e: cutlass.Float32,
        neg_inf: cutlass.Float32,
        flt_min: cutlass.Float32,
        bias_dt: int,
        d_k32: int,
        d_chunks_fp8: int,
        d_tiles_n16: int,
        bias_stride_f32: int,
        q_in_reg: bool,
        has_bias: bool,
        has_mask: bool,
        additive: bool,
        vec_mask: bool,
        bias_prescaled_log2: bool,
    ):
        gid = lane >> 2
        tid = lane & 3
        lane_sub16 = lane & 15
        lane_hi = lane >> 4
        lane_mid = (lane >> 3) & 1
        lane_trans_k = (lane_hi << 3) | (lane & 7)

        # 1. S = Q @ K^T [16, 64] via mma.sync.m16n8k32.e4m3 (8 MMAs for D=32; half of BF16!).
        scores = cute.make_rmem_tensor((32,), cutlass.Float32)
        scores.fill(0.0)
        for d_step in cutlass.range_constexpr(d_k32):
            if cutlass.const_expr(q_in_reg):
                qb = (r_idx * d_k32 + d_step) * 4
                a0, a1, a2, a3 = q_reg[qb + 0], q_reg[qb + 1], q_reg[qb + 2], q_reg[qb + 3]
            else:
                qr_loc = warp * 16 + lane_sub16
                qk_chk = d_step * 2 + lane_hi
                a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
                    sq_r_u32 + (qr_loc * d_chunks_fp8 + _flash_swz(qr_loc, qk_chk, d_chunks_fp8)) * 16
                )
            kd_chk = d_step * 2 + lane_mid
            for kj_pair in cutlass.range_constexpr(4):
                kr_loc = kj_pair * 16 + lane_trans_k
                k00, k01, k10, k11 = ldmatrix_m8n8_x4_b16(
                    sk_stage_u32 + (kr_loc * d_chunks_fp8 + _flash_swz(kr_loc, kd_chk, d_chunks_fp8)) * 16
                )
                b0 = (kj_pair * 2) * 4
                b1 = b0 + 4
                s0, s1, s2, s3 = mma_m16n8k32_e4m3_f32(
                    a0, a1, a2, a3, k00, k01,
                    scores[b0 + 0], scores[b0 + 1], scores[b0 + 2], scores[b0 + 3],
                )
                scores[b0 + 0], scores[b0 + 1], scores[b0 + 2], scores[b0 + 3] = s0, s1, s2, s3
                t0, t1, t2, t3 = mma_m16n8k32_e4m3_f32(
                    a0, a1, a2, a3, k10, k11,
                    scores[b1 + 0], scores[b1 + 1], scores[b1 + 2], scores[b1 + 3],
                )
                scores[b1 + 0], scores[b1 + 1], scores[b1 + 2], scores[b1 + 3] = t0, t1, t2, t3

        # 2. Folded Q/K scale + optional prescaled bias + key mask + tail guard + row max.
        qks_lo = qk_scale_reg[r_idx * 2 + 0]
        qks_hi = qk_scale_reg[r_idx * 2 + 1]
        row_lo_loc = warp * 16 + gid
        row_hi_loc = row_lo_loc + 8
        rmax0 = neg_inf
        rmax1 = neg_inf
        for kj in cutlass.range_constexpr(8):
            base = kj * 4
            k_loc0 = kj * 8 + 2 * tid
            k_loc1 = k_loc0 + 1
            kg0 = k0 + k_loc0
            kg1 = k0 + k_loc1

            sv00 = scores[base + 0] * qks_lo
            sv01 = scores[base + 1] * qks_lo
            sv10 = scores[base + 2] * qks_hi
            sv11 = scores[base + 3] * qks_hi

            if cutlass.const_expr(has_bias):
                if cutlass.const_expr(bias_dt == DTYPE_FP32):
                    b00_raw = ld_shared_f32(sbias_stage_u32 + (row_lo_loc * bias_stride_f32 + k_loc0) * 4)
                    b01_raw = ld_shared_f32(sbias_stage_u32 + (row_lo_loc * bias_stride_f32 + k_loc1) * 4)
                    b10_raw = ld_shared_f32(sbias_stage_u32 + (row_hi_loc * bias_stride_f32 + k_loc0) * 4)
                    b11_raw = ld_shared_f32(sbias_stage_u32 + (row_hi_loc * bias_stride_f32 + k_loc1) * 4)
                else:
                    blo_u32 = ld_shared_b32(
                        sbias_stage_u32 + (row_lo_loc * 8 + (kj ^ (row_lo_loc & 7))) * 16 + tid * 4
                    )
                    bhi_u32 = ld_shared_b32(
                        sbias_stage_u32 + (row_hi_loc * 8 + (kj ^ (row_hi_loc & 7))) * 16 + tid * 4
                    )
                    b00_raw, b01_raw = unpack_halfx2_f32(blo_u32, bias_dt)
                    b10_raw, b11_raw = unpack_halfx2_f32(bhi_u32, bias_dt)
                if cutlass.const_expr(bias_prescaled_log2):
                    sv00 = sv00 + b00_raw
                    sv01 = sv01 + b01_raw
                    sv10 = sv10 + b10_raw
                    sv11 = sv11 + b11_raw
                else:
                    sv00 = sv00 + b00_raw * log2_e
                    sv01 = sv01 + b01_raw * log2_e
                    sv10 = sv10 + b10_raw * log2_e
                    sv11 = sv11 + b11_raw * log2_e

            if cutlass.const_expr(has_mask):
                if cutlass.const_expr(vec_mask):
                    m16 = ld_shared_u16(smask_stage_u32 + k_loc0)
                    kp0 = m16 & 255
                    kp1 = m16 >> 8
                else:
                    kp0 = ld_shared_b32(smask_stage_u32 + k_loc0 * 4)
                    kp1 = ld_shared_b32(smask_stage_u32 + k_loc1 * 4)
                if kp0 == 0:
                    if cutlass.const_expr(additive):
                        sv00 = sv00 - add_mask
                        sv10 = sv10 - add_mask
                    else:
                        sv00 = flt_min
                        sv10 = flt_min
                if kp1 == 0:
                    if cutlass.const_expr(additive):
                        sv01 = sv01 - add_mask
                        sv11 = sv11 - add_mask
                    else:
                        sv01 = flt_min
                        sv11 = flt_min

            if kg0 >= TK:
                sv00 = neg_inf
                sv10 = neg_inf
            if kg1 >= TK:
                sv01 = neg_inf
                sv11 = neg_inf

            scores[base + 0] = sv00
            scores[base + 1] = sv01
            scores[base + 2] = sv10
            scores[base + 3] = sv11
            rmax0 = max_f32(rmax0, max_f32(sv00, sv01))
            rmax1 = max_f32(rmax1, max_f32(sv10, sv11))

        # 3. Online base-2 softmax with +8.0 shift -> P_s in [0, 256] (cancels identically via l_reg).
        rmax0 = quad_max_f32(rmax0)
        rmax1 = quad_max_f32(rmax1)
        m_prev0 = m_reg[r_idx * 2 + 0]
        m_prev1 = m_reg[r_idx * 2 + 1]
        m_new0 = max_f32(m_prev0, rmax0)
        m_new1 = max_f32(m_prev1, rmax1)

        all_inf0 = f32_as_i32(m_new0) == cutlass.Int32(_NEGINF_BITS)
        all_inf1 = f32_as_i32(m_new1) == cutlass.Int32(_NEGINF_BITS)
        prev_inf0 = f32_as_i32(m_prev0) == cutlass.Int32(_NEGINF_BITS)
        prev_inf1 = f32_as_i32(m_prev1) == cutlass.Int32(_NEGINF_BITS)
        alpha0 = cutlass.Float32(cutlass.select_(all_inf0 | prev_inf0, 0.0, exp2_f32(m_prev0 - m_new0)))
        alpha1 = cutlass.Float32(cutlass.select_(all_inf1 | prev_inf1, 0.0, exp2_f32(m_prev1 - m_new1)))

        m_safe0 = cutlass.Float32(cutlass.select_(all_inf0, 0.0, m_new0))
        m_safe1 = cutlass.Float32(cutlass.select_(all_inf1, 0.0, m_new1))
        p_shift = cutlass.Float32(FP8_P_SHIFT_LOG2)
        rsum0 = cutlass.Float32(0.0)
        rsum1 = cutlass.Float32(0.0)
        for kj in cutlass.range_constexpr(8):
            base = kj * 4
            p00 = exp2_f32((scores[base + 0] - m_safe0) + p_shift)
            p01 = exp2_f32((scores[base + 1] - m_safe0) + p_shift)
            p10 = exp2_f32((scores[base + 2] - m_safe1) + p_shift)
            p11 = exp2_f32((scores[base + 3] - m_safe1) + p_shift)
            scores[base + 0] = p00
            scores[base + 1] = p01
            scores[base + 2] = p10
            scores[base + 3] = p11
            rsum0 = rsum0 + p00 + p01
            rsum1 = rsum1 + p10 + p11

        l_reg[r_idx * 2 + 0] = l_reg[r_idx * 2 + 0] * alpha0 + quad_sum_f32(rsum0)
        l_reg[r_idx * 2 + 1] = l_reg[r_idx * 2 + 1] * alpha1 + quad_sum_f32(rsum1)
        m_reg[r_idx * 2 + 0] = m_new0
        m_reg[r_idx * 2 + 1] = m_new1

        d_n8 = d_tiles_n16 * 2
        acc_stride = d_n8 * 4
        acc_base = r_idx * acc_stride
        for dj in cutlass.range_constexpr(d_n8):
            db = acc_base + dj * 4
            acc_o[db + 0] = acc_o[db + 0] * alpha0
            acc_o[db + 1] = acc_o[db + 1] * alpha0
            acc_o[db + 2] = acc_o[db + 2] * alpha1
            acc_o[db + 3] = acc_o[db + 3] * alpha1

        # 4. O += P_q @ V_perm directly in registers (zero shuffles, zero P SMEM round-trip, standard ldmatrix).
        for ks_half in cutlass.range_constexpr(2):
            b0 = (ks_half * 4 + 0) * 4
            b1 = (ks_half * 4 + 1) * 4
            b2 = (ks_half * 4 + 2) * 4
            b3 = (ks_half * 4 + 3) * 4
            pa0 = prmt_b32_lo16_pair(
                cvt_rn_satfinite_e4m3x2_f32(scores[b0 + 0], scores[b0 + 1]),
                cvt_rn_satfinite_e4m3x2_f32(scores[b1 + 0], scores[b1 + 1]),
            )
            pa1 = prmt_b32_lo16_pair(
                cvt_rn_satfinite_e4m3x2_f32(scores[b0 + 2], scores[b0 + 3]),
                cvt_rn_satfinite_e4m3x2_f32(scores[b1 + 2], scores[b1 + 3]),
            )
            pa2 = prmt_b32_lo16_pair(
                cvt_rn_satfinite_e4m3x2_f32(scores[b2 + 0], scores[b2 + 1]),
                cvt_rn_satfinite_e4m3x2_f32(scores[b3 + 0], scores[b3 + 1]),
            )
            pa3 = prmt_b32_lo16_pair(
                cvt_rn_satfinite_e4m3x2_f32(scores[b2 + 2], scores[b2 + 3]),
                cvt_rn_satfinite_e4m3x2_f32(scores[b3 + 2], scores[b3 + 3]),
            )
            vk_chk = ks_half * 2 + lane_mid
            for dj_pair in cutlass.range_constexpr(d_tiles_n16):
                vd_row = dj_pair * 16 + lane_trans_k
                v00, v01, v10, v11 = ldmatrix_m8n8_x4_b16(
                    sv_stage_u32 + (vd_row * 4 + _flash_swz(vd_row, vk_chk, 4)) * 16
                )
                db0 = acc_base + (dj_pair * 2) * 4
                db1 = db0 + 4
                do0, do1, do2, do3 = mma_m16n8k32_e4m3_f32(
                    pa0, pa1, pa2, pa3, v00, v01,
                    acc_o[db0 + 0], acc_o[db0 + 1], acc_o[db0 + 2], acc_o[db0 + 3],
                )
                acc_o[db0 + 0], acc_o[db0 + 1], acc_o[db0 + 2], acc_o[db0 + 3] = do0, do1, do2, do3
                eo0, eo1, eo2, eo3 = mma_m16n8k32_e4m3_f32(
                    pa0, pa1, pa2, pa3, v10, v11,
                    acc_o[db1 + 0], acc_o[db1 + 1], acc_o[db1 + 2], acc_o[db1 + 3],
                )
                acc_o[db1 + 0], acc_o[db1 + 1], acc_o[db1 + 2], acc_o[db1 + 3] = eo0, eo1, eo2, eo3

    class _FlashFwdFp8Kernel:
        """Pure-bulk FP8 (E4M3 QK^T + E4M3 PV) FlashAttention mirroring ``_FlashFwd16Kernel``."""

        def __init__(
            self,
            bias_dt: int,
            out_dt: int,
            d_pad: int,
            rows: int,
            has_bias: bool,
            has_mask: bool,
            additive: bool,
            grouped: bool,
            vec_bias: bool = False,
            vec_out: bool = False,
            bq: int = _BQ_64,
            vec_mask: bool = False,
            tk_aligned_bias: bool = True,
            tk_aligned_mask: bool = True,
            bias_prescaled_log2: bool = False,
        ):
            self.bias_dt = int(bias_dt)
            self.out_dt = int(out_dt)
            self.d_pad = int(d_pad)
            self.d_k32 = self.d_pad // 32
            self.d_chunks_fp8 = self.d_pad // 16
            self.d_tiles_n16 = self.d_pad // 16
            self.rows = int(rows)
            self.has_bias = bool(has_bias)
            self.has_mask = bool(has_mask)
            self.additive = bool(additive)
            self.grouped = bool(grouped)
            self.vec_bias = bool(vec_bias)
            self.vec_out = bool(vec_out)
            self.bq = int(bq)
            self.threads = self.bq * 2
            self.vec_mask = bool(vec_mask)
            self.tk_aligned_bias = bool(tk_aligned_bias)
            self.tk_aligned_mask = bool(tk_aligned_mask)
            self.bias_prescaled_log2 = bool(bias_prescaled_log2)
            self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2
            self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2

            smem = compute_fp8_cute_smem_bytes(
                bq=self.bq,
                d_pad=self.d_pad,
                rows=self.rows,
                has_bias=self.has_bias,
                bias_dt=self.bias_dt,
                has_mask=self.has_mask,
                vec_bias=self.vec_bias,
                vec_mask=self.vec_mask,
            )
            self.q_in_reg = bool(smem["q_in_reg"])
            self.bias_stride_f32 = _BK_FP8 + 4
            self.sq_tile_words = (self.bq * self.d_pad) // 4
            self.sq_words = 0 if self.q_in_reg else (self.rows * self.sq_tile_words)
            self.sk_stage_words = smem["sk_stage_bytes"] // 4
            self.sv_stage_words = smem["sv_stage_bytes"] // 4
            self.sbias_stage_words = smem["sbias_stage_bytes"] // 4
            self.smask_stage_words = smem["smask_stage_bytes"] // 4
            self.kv_stage_words = self.sk_stage_words + self.sv_stage_words + self.smask_stage_words
            self.stages = int(smem["stages"])
            self.use_pipe = self.stages == 2
            self.words = int(smem["words"])
            if self.words * 4 > constants.RTX_4090_SHARED_MEMORY:
                raise ValueError(
                    f"CuTe FP8 flash attention shared memory {self.words * 4} B exceeds "
                    f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B (d_pad={self.d_pad}, rows={self.rows})"
                )
            self.storage = None

        @cute.jit
        def __call__(
            self,
            q_ptr: cutlass.Int64,
            k_ptr: cutlass.Int64,
            v_ptr: cutlass.Int64,
            sq_scale_ptr: cutlass.Int64,
            sk_scale_ptr: cutlass.Int64,
            sv_scale_ptr: cutlass.Int64,
            bias_ptr: cutlass.Int64,
            mask_ptr: cutlass.Int64,
            out_ptr: cutlass.Int64,
            B: cutlass.Int32,
            H: cutlass.Int32,
            TQ: cutlass.Int32,
            TK: cutlass.Int32,
            D: cutlass.Int32,
            NUM_B: cutlass.Int32,
            NQ: cutlass.Int32,
            G: cutlass.Int32,
            scale: cutlass.Float32,
            mask_value: cutlass.Float32,
            sq0: cutlass.Int64,
            sq1: cutlass.Int64,
            sq2: cutlass.Int64,
            sk0: cutlass.Int64,
            sk1: cutlass.Int64,
            sk2: cutlass.Int64,
            sv0: cutlass.Int64,
            sv1: cutlass.Int64,
            sv2: cutlass.Int64,
            ssq0: cutlass.Int64,
            ssq1: cutlass.Int64,
            ssk0: cutlass.Int64,
            ssk1: cutlass.Int64,
            ssv0: cutlass.Int64,
            ssv1: cutlass.Int64,
            sb0: cutlass.Int64,
            sb1: cutlass.Int64,
            sb2: cutlass.Int64,
            sb3: cutlass.Int64,
            sm0: cutlass.Int64,
            sm1: cutlass.Int64,
            so0: cutlass.Int64,
            so1: cutlass.Int64,
            so2: cutlass.Int64,
            so3: cutlass.Int64,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            self.storage = make_aligned_smem_struct(self.words)
            self.kernel(
                q_ptr, k_ptr, v_ptr, sq_scale_ptr, sk_scale_ptr, sv_scale_ptr, bias_ptr, mask_ptr, out_ptr,
                B, H, TQ, TK, D, NUM_B, NQ, G, scale, mask_value,
                sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2,
                ssq0, ssq1, ssk0, ssk1, ssv0, ssv1,
                sb0, sb1, sb2, sb3, sm0, sm1, so0, so1, so2, so3,
            ).launch(grid=[grid_x, grid_y, 1], block=[self.threads, 1, 1], stream=stream)

        @cute.kernel
        def kernel(
            self,
            q_ptr: cutlass.Int64,
            k_ptr: cutlass.Int64,
            v_ptr: cutlass.Int64,
            sq_scale_ptr: cutlass.Int64,
            sk_scale_ptr: cutlass.Int64,
            sv_scale_ptr: cutlass.Int64,
            bias_ptr: cutlass.Int64,
            mask_ptr: cutlass.Int64,
            out_ptr: cutlass.Int64,
            B: cutlass.Int32,
            H: cutlass.Int32,
            TQ: cutlass.Int32,
            TK: cutlass.Int32,
            D: cutlass.Int32,
            NUM_B: cutlass.Int32,
            NQ: cutlass.Int32,
            G: cutlass.Int32,
            scale: cutlass.Float32,
            mask_value: cutlass.Float32,
            sq0: cutlass.Int64,
            sq1: cutlass.Int64,
            sq2: cutlass.Int64,
            sk0: cutlass.Int64,
            sk1: cutlass.Int64,
            sk2: cutlass.Int64,
            sv0: cutlass.Int64,
            sv1: cutlass.Int64,
            sv2: cutlass.Int64,
            ssq0: cutlass.Int64,
            ssq1: cutlass.Int64,
            ssk0: cutlass.Int64,
            ssk1: cutlass.Int64,
            ssv0: cutlass.Int64,
            ssv1: cutlass.Int64,
            sb0: cutlass.Int64,
            sb1: cutlass.Int64,
            sb2: cutlass.Int64,
            sb3: cutlass.Int64,
            sm0: cutlass.Int64,
            sm1: cutlass.Int64,
            so0: cutlass.Int64,
            so1: cutlass.Int64,
            so2: cutlass.Int64,
            so3: cutlass.Int64,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            pid_x, pid_y, _ = cute.arch.block_idx()

            pid_q, blk_or_b, h = _compute_tile_coords(pid_x, pid_y, H, NUM_B, NQ, G, self.grouped)
            q0 = pid_q * self.bq
            warp = cute.arch.make_warp_uniform(tidx // 32)
            lane = tidx & 31
            gid = lane >> 2
            tid = lane & 3

            h64 = cutlass.Int64(h)
            neg_inf = i32_as_f32(cutlass.Int32(_NEGINF_BITS))
            flt_min = cutlass.Float32(constants.FLOAT32_MIN)
            log2_e = cutlass.Float32(constants.LOG2_E)
            qk_scale = scale * log2_e
            add_mask = mask_value * log2_e

            if cutlass.const_expr(self.rows > 1):
                b_base = blk_or_b * self.rows
                rem_b = B - b_base
                count = cutlass.Int32(cutlass.select_(rem_b < self.rows, rem_b, cutlass.Int32(self.rows)))
            else:
                b_base = blk_or_b
                count = cutlass.Int32(1)

            storage = cute_utils.SmemAllocator().allocate(self.storage)
            smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
            sq_base_u32 = smem_u32
            kv_base_u32 = smem_u32 + self.sq_words * 4
            sk_stage_bytes = self.sk_stage_words * 4
            sv_stage_bytes = self.sv_stage_words * 4
            kv_stage_bytes = self.kv_stage_words * 4
            sbias_base_u32 = kv_base_u32 + self.stages * kv_stage_bytes
            sbias_stage_bytes = self.sbias_stage_words * 4

            # Preload folded Q/K scales into RMEM once (zero inner-loop scale loads).
            q_row_lo = q0 + warp * 16 + gid
            q_row_hi = q_row_lo + 8
            qk_scale_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
            for sc_r in cutlass.range_constexpr(self.rows):
                sc_br = b_base + cutlass.Int32(cutlass.select_(sc_r < count, cutlass.Int32(sc_r), count - 1))
                sc_br64 = cutlass.Int64(sc_br)
                sk_val = ld_global_f32(sk_scale_ptr + (sc_br64 * ssk0 + h64 * ssk1) * cutlass.Int64(4))
                sq_row_base = sq_scale_ptr + (sc_br64 * ssq0 + h64 * ssq1) * cutlass.Int64(4)
                sq_lo = cutlass.Float32(0.0)
                if q_row_lo < TQ:
                    sq_lo = ld_global_f32(sq_row_base + cutlass.Int64(q_row_lo) * cutlass.Int64(4))
                sq_hi = cutlass.Float32(0.0)
                if q_row_hi < TQ:
                    sq_hi = ld_global_f32(sq_row_base + cutlass.Int64(q_row_hi) * cutlass.Int64(4))
                qk_scale_reg[sc_r * 2 + 0] = qk_scale * sq_lo * sk_val
                qk_scale_reg[sc_r * 2 + 1] = qk_scale * sq_hi * sk_val

            # Preload Q_fp8[r] tiles into registers (q_in_reg) or SMEM sQ.
            q_reg_len = (self.rows * self.d_k32 * 4) if self.q_in_reg else 1
            q_reg = cute.make_rmem_tensor((q_reg_len,), cutlass.Int32)
            q_reg.fill(0)

            if cutlass.const_expr(self.q_in_reg):
                qr_loc = warp * 16 + (lane & 15)
                q_lane_hi = lane >> 4
                for p_r in cutlass.range_constexpr(self.rows):
                    p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
                    p_qb = q_ptr + cutlass.Int64(p_br) * sq0 + h64 * sq1
                    _flash_fp8_load_q_async(
                        p_qb, kv_base_u32, q0, TQ, sq2, tidx, self.bq, self.d_chunks_fp8, self.threads
                    )
                    cp_async_commit()
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    for d_step in cutlass.range_constexpr(self.d_k32):
                        qk_chk = d_step * 2 + q_lane_hi
                        qa0, qa1, qa2, qa3 = ldmatrix_m8n8_x4_b16(
                            kv_base_u32 + (qr_loc * self.d_chunks_fp8 + _flash_swz(qr_loc, qk_chk, self.d_chunks_fp8)) * 16
                        )
                        qb_idx = (p_r * self.d_k32 + d_step) * 4
                        q_reg[qb_idx + 0] = qa0
                        q_reg[qb_idx + 1] = qa1
                        q_reg[qb_idx + 2] = qa2
                        q_reg[qb_idx + 3] = qa3
                    cute.arch.sync_threads()
            else:
                for p_r in cutlass.range_constexpr(self.rows):
                    p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
                    p_qb = q_ptr + cutlass.Int64(p_br) * sq0 + h64 * sq1
                    _flash_fp8_load_q_async(
                        p_qb,
                        sq_base_u32 + p_r * self.sq_tile_words * 4,
                        q0, TQ, sq2, tidx, self.bq, self.d_chunks_fp8, self.threads,
                    )
                cp_async_commit()
                cp_async_wait_group_0()
                cute.arch.sync_threads()

            # Output and softmax accumulators across r in [0..rows-1].
            d_n8 = self.d_tiles_n16 * 2
            acc_stride = d_n8 * 4
            acc_o = cute.make_rmem_tensor((self.rows * acc_stride,), cutlass.Float32)
            m_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
            l_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
            acc_o.fill(0.0)
            for ri in cutlass.range_constexpr(self.rows * 2):
                m_reg[ri] = neg_inf
            l_reg.fill(0.0)

            k_tiles = (TK + _BK_FP8 - 1) // _BK_FP8
            bb = bias_ptr + (cutlass.Int64(b_base) * sb0 + h64 * sb1) * cutlass.Int64(self.bias_bytes)

            if cutlass.const_expr(self.use_pipe):
                if k_tiles > 0:
                    if cutlass.const_expr(self.has_bias):
                        _flash_load_bias_async(
                            bb, sbias_base_u32, q0, cutlass.Int32(0), TQ, TK, sb2, tidx, self.bq, self.threads,
                            self.tk_aligned_bias,
                        )
                    br0_p = cutlass.Int64(b_base)
                    _flash_fp8_load_kv_async(
                        k_ptr + br0_p * sk0 + h64 * sk1,
                        v_ptr + br0_p * sv0 + h64 * sv1,
                        kv_base_u32,
                        kv_base_u32 + sk_stage_bytes,
                        cutlass.Int32(0),
                        sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                    )
                    if cutlass.const_expr(self.has_mask):
                        if cutlass.const_expr(self.vec_mask):
                            _flash_load_mask_async(
                                mask_ptr + br0_p * sm0,
                                kv_base_u32 + sk_stage_bytes + sv_stage_bytes,
                                cutlass.Int32(0), TK, tidx, self.tk_aligned_mask,
                            )
                            cp_async_commit()
                        else:
                            cp_async_commit()
                            _flash_load_mask_sync(
                                mask_ptr + br0_p * sm0,
                                kv_base_u32 + sk_stage_bytes + sv_stage_bytes,
                                cutlass.Int32(0), TK, sm1, tidx,
                            )
                    else:
                        cp_async_commit()

                for k_blk_p in cutlass.range(k_tiles, unroll=1):
                    k0_p = k_blk_p * _BK_FP8
                    b_cur = k_blk_p & 1
                    b_nxt = b_cur ^ 1
                    sbias_cur = sbias_base_u32 + b_cur * sbias_stage_bytes
                    sbias_nxt = sbias_base_u32 + b_nxt * sbias_stage_bytes
                    for r_idx_p in cutlass.range_constexpr(self.rows):
                        cp_async_wait_group_0()
                        cute.arch.sync_threads()

                        kv_cur = (k_blk_p * self.rows + r_idx_p) & 1
                        kv_nxt = kv_cur ^ 1
                        kv_cur_ptr = kv_base_u32 + kv_cur * kv_stage_bytes
                        kv_nxt_ptr = kv_base_u32 + kv_nxt * kv_stage_bytes

                        if cutlass.const_expr(r_idx_p + 1 < self.rows):
                            n_br = b_base + cutlass.Int32(
                                cutlass.select_((r_idx_p + 1) < count, cutlass.Int32(r_idx_p + 1), count - 1)
                            )
                            n_br64 = cutlass.Int64(n_br)
                            _flash_fp8_load_kv_async(
                                k_ptr + n_br64 * sk0 + h64 * sk1,
                                v_ptr + n_br64 * sv0 + h64 * sv1,
                                kv_nxt_ptr,
                                kv_nxt_ptr + sk_stage_bytes,
                                k0_p, sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                            )
                            if cutlass.const_expr(self.has_mask):
                                if cutlass.const_expr(self.vec_mask):
                                    _flash_load_mask_async(
                                        mask_ptr + n_br64 * sm0,
                                        kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                        k0_p, TK, tidx, self.tk_aligned_mask,
                                    )
                                    cp_async_commit()
                                else:
                                    cp_async_commit()
                                    _flash_load_mask_sync(
                                        mask_ptr + n_br64 * sm0,
                                        kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                        k0_p, TK, sm1, tidx,
                                    )
                            else:
                                cp_async_commit()
                        else:
                            if k_blk_p + 1 < k_tiles:
                                k0_next = (k_blk_p + 1) * _BK_FP8
                                if cutlass.const_expr(self.has_bias):
                                    _flash_load_bias_async(
                                        bb, sbias_nxt, q0, k0_next, TQ, TK, sb2, tidx, self.bq, self.threads,
                                        self.tk_aligned_bias,
                                    )
                                n0_br64 = cutlass.Int64(b_base)
                                _flash_fp8_load_kv_async(
                                    k_ptr + n0_br64 * sk0 + h64 * sk1,
                                    v_ptr + n0_br64 * sv0 + h64 * sv1,
                                    kv_nxt_ptr,
                                    kv_nxt_ptr + sk_stage_bytes,
                                    k0_next, sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                                )
                                if cutlass.const_expr(self.has_mask):
                                    if cutlass.const_expr(self.vec_mask):
                                        _flash_load_mask_async(
                                            mask_ptr + n0_br64 * sm0,
                                            kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                            k0_next, TK, tidx, self.tk_aligned_mask,
                                        )
                                        cp_async_commit()
                                    else:
                                        cp_async_commit()
                                        _flash_load_mask_sync(
                                            mask_ptr + n0_br64 * sm0,
                                            kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                            k0_next, TK, sm1, tidx,
                                        )
                                else:
                                    cp_async_commit()

                        _flash_fp8_step_compute(
                            q_reg,
                            sq_base_u32 + r_idx_p * self.sq_tile_words * 4,
                            kv_cur_ptr,
                            kv_cur_ptr + sk_stage_bytes,
                            sbias_cur,
                            kv_cur_ptr + sk_stage_bytes + sv_stage_bytes,
                            qk_scale_reg, acc_o, m_reg, l_reg, r_idx_p, k0_p, TK, warp, lane,
                            add_mask, log2_e, neg_inf, flt_min,
                            self.bias_dt, self.d_k32, self.d_chunks_fp8, self.d_tiles_n16, self.bias_stride_f32,
                            self.q_in_reg, self.has_bias, self.has_mask, self.additive, self.vec_mask,
                            self.bias_prescaled_log2,
                        )
                cp_async_wait_group_0()
            else:
                sk0_u32 = kv_base_u32
                sv0_u32 = kv_base_u32 + sk_stage_bytes
                sm0_u32 = sv0_u32 + sv_stage_bytes
                for k_blk_s in cutlass.range(k_tiles, unroll=1):
                    k0_s = k_blk_s * _BK_FP8
                    if cutlass.const_expr(self.has_bias):
                        if cutlass.const_expr(self.vec_bias):
                            _flash_load_bias_async(
                                bb, sbias_base_u32, q0, k0_s, TQ, TK, sb2, tidx, self.bq, self.threads,
                                self.tk_aligned_bias,
                            )
                            cp_async_commit()
                            cp_async_wait_group_0()
                        else:
                            _flash_load_bias_scalar(
                                bb, sbias_base_u32, q0, k0_s, TQ, TK, sb2, sb3,
                                self.bias_dt, self.bias_bytes, self.bias_stride_f32, tidx, self.bq, self.threads,
                            )
                    for r_idx_s in cutlass.range_constexpr(self.rows):
                        br = b_base + cutlass.Int32(
                            cutlass.select_(r_idx_s < count, cutlass.Int32(r_idx_s), count - 1)
                        )
                        br64 = cutlass.Int64(br)
                        _flash_fp8_load_kv_async(
                            k_ptr + br64 * sk0 + h64 * sk1,
                            v_ptr + br64 * sv0 + h64 * sv1,
                            sk0_u32, sv0_u32, k0_s, sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                        )
                        mb = mask_ptr + br64 * sm0
                        if cutlass.const_expr(self.has_mask and self.vec_mask):
                            _flash_load_mask_async(mb, sm0_u32, k0_s, TK, tidx, self.tk_aligned_mask)
                            cp_async_commit()
                            cp_async_wait_group_0()
                        else:
                            cp_async_commit()
                            cp_async_wait_group_0()
                            if cutlass.const_expr(self.has_mask):
                                _flash_load_mask_sync(mb, sm0_u32, k0_s, TK, sm1, tidx)
                        cute.arch.sync_threads()
                        _flash_fp8_step_compute(
                            q_reg,
                            sq_base_u32 + r_idx_s * self.sq_tile_words * 4,
                            sk0_u32, sv0_u32, sbias_base_u32, sm0_u32,
                            qk_scale_reg, acc_o, m_reg, l_reg, r_idx_s, k0_s, TK, warp, lane,
                            add_mask, log2_e, neg_inf, flt_min,
                            self.bias_dt, self.d_k32, self.d_chunks_fp8, self.d_tiles_n16, self.bias_stride_f32,
                            self.q_in_reg, self.has_bias, self.has_mask, self.additive, self.vec_mask,
                            self.bias_prescaled_log2,
                        )
                        cute.arch.sync_threads()

            # Epilogue: out[r, d] = acc_o[r, d] * (inv_l * s_v[r, d]) (zero inner-loop V-scale cost).
            for ep_r in cutlass.range_constexpr(self.rows):
                if ep_r < count:
                    ep_br64 = cutlass.Int64(b_base + ep_r)
                    ob = out_ptr + (ep_br64 * so0 + h64 * so1) * cutlass.Int64(self.out_bytes)
                    sv_row_ptr = sv_scale_ptr + (ep_br64 * ssv0 + h64 * ssv1) * cutlass.Int64(4)
                    lv0 = l_reg[ep_r * 2 + 0]
                    lv1 = l_reg[ep_r * 2 + 1]
                    inv_l0 = cutlass.Float32(
                        cutlass.select_(lv0 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv0), 0.0)
                    )
                    inv_l1 = cutlass.Float32(
                        cutlass.select_(lv1 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv1), 0.0)
                    )
                    ep_acc_base = ep_r * acc_stride
                    for ep_dj in cutlass.range_constexpr(d_n8):
                        d0 = ep_dj * 8 + 2 * tid
                        d1 = d0 + 1
                        sv_d0 = ld_global_f32(sv_row_ptr + cutlass.Int64(d0) * cutlass.Int64(4))
                        sv_d1 = ld_global_f32(sv_row_ptr + cutlass.Int64(d1) * cutlass.Int64(4))
                        ep_db = ep_acc_base + ep_dj * 4
                        if q_row_lo < TQ:
                            rptr_lo = ob + cutlass.Int64(q_row_lo) * so2 * cutlass.Int64(self.out_bytes)
                            v00 = acc_o[ep_db + 0] * (inv_l0 * sv_d0)
                            v01 = acc_o[ep_db + 1] * (inv_l0 * sv_d1)
                            if cutlass.const_expr(self.vec_out):
                                if d0 < D:
                                    st_global_b32(
                                        rptr_lo + cutlass.Int64(d0) * cutlass.Int64(2),
                                        pack_halfx2_f32(v00, v01, self.out_dt),
                                    )
                            else:
                                if d0 < D:
                                    st_elem_f32(
                                        rptr_lo + cutlass.Int64(d0) * so3 * cutlass.Int64(self.out_bytes),
                                        v00, self.out_dt,
                                    )
                                if d1 < D:
                                    st_elem_f32(
                                        rptr_lo + cutlass.Int64(d1) * so3 * cutlass.Int64(self.out_bytes),
                                        v01, self.out_dt,
                                    )
                        if q_row_hi < TQ:
                            rptr_hi = ob + cutlass.Int64(q_row_hi) * so2 * cutlass.Int64(self.out_bytes)
                            v10 = acc_o[ep_db + 2] * (inv_l1 * sv_d0)
                            v11 = acc_o[ep_db + 3] * (inv_l1 * sv_d1)
                            if cutlass.const_expr(self.vec_out):
                                if d0 < D:
                                    st_global_b32(
                                        rptr_hi + cutlass.Int64(d0) * cutlass.Int64(2),
                                        pack_halfx2_f32(v10, v11, self.out_dt),
                                    )
                            else:
                                if d0 < D:
                                    st_elem_f32(
                                        rptr_hi + cutlass.Int64(d0) * so3 * cutlass.Int64(self.out_bytes),
                                        v10, self.out_dt,
                                    )
                                if d1 < D:
                                    st_elem_f32(
                                        rptr_hi + cutlass.Int64(d1) * so3 * cutlass.Int64(self.out_bytes),
                                        v11, self.out_dt,
                                    )


def launch_flash_fp8(
    q_fp8: torch.Tensor,
    s_q: torch.Tensor,
    k_fp8: torch.Tensor,
    s_k: torch.Tensor,
    v_fp8_perm: torch.Tensor,
    s_v: torch.Tensor,
    *,
    tk: int,
    d: int,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_mode: str = "where",
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    bias_prescaled_log2: bool = False,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    batch_group: int | None = None,
    rows: int | None = None,
) -> torch.Tensor:
    """Launch pure-bulk CuTe DSL ``_FlashFwdFp8Kernel`` (SM90+/SM120 CUDA only; zero fallback)."""
    check_cute_device(q_fp8.device)
    if not is_cute_dsl_available():
        raise RuntimeError("launch_flash_fp8 requires nvidia-cutlass-dsl; no silent fallback")
    if mask_mode not in ("where", "additive"):
        raise ValueError(f"mask_mode must be 'where' or 'additive', got {mask_mode!r}")

    batch, heads, tq, d_pad = (int(x) for x in q_fp8.shape)
    tk_pad = int(k_fp8.shape[2])
    if q_fp8.dtype != torch.float8_e4m3fn or k_fp8.dtype != torch.float8_e4m3fn or v_fp8_perm.dtype != torch.float8_e4m3fn:
        raise TypeError("q_fp8, k_fp8, v_fp8_perm must have dtype torch.float8_e4m3fn")
    if not (q_fp8.is_contiguous() and k_fp8.is_contiguous() and v_fp8_perm.is_contiguous()):
        raise ValueError("q_fp8, k_fp8, v_fp8_perm must be contiguous")
    if (d_pad % 32) != 0 or (tk_pad % _BK_FP8) != 0:
        raise ValueError(f"expected d_pad % 32 == 0 and tk_pad % 64 == 0, got d_pad={d_pad}, tk_pad={tk_pad}")
    if tuple(v_fp8_perm.shape) != (batch, heads, d_pad, tk_pad):
        raise ValueError(f"expected v_fp8_perm shape {(batch, heads, d_pad, tk_pad)}, got {tuple(v_fp8_perm.shape)}")
    if (q_fp8.data_ptr() % 16) != 0 or (k_fp8.data_ptr() % 16) != 0 or (v_fp8_perm.data_ptr() % 16) != 0:
        raise ValueError("q_fp8, k_fp8, v_fp8_perm must be 16-byte aligned")

    if out is None:
        out = torch.empty((batch, heads, tq, d), device=q_fp8.device, dtype=out_dtype)
    if batch == 0 or heads == 0 or tq == 0 or d == 0:
        return out
    if tk == 0:
        out.zero_()
        return out

    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    out_dt = dtype_code(out.dtype)

    has_bias = bias is not None
    if has_bias and tuple(bias.shape) != (batch, heads, tq, tk):
        bias = bias.expand(batch, heads, tq, tk)
    bias_dt = dtype_code(bias.dtype) if has_bias else DTYPE_BF16
    bias_arg = bias if has_bias else q_fp8
    bias_strides = bias.stride() if has_bias else (0, 0, 0, 0)

    has_mask = key_mask is not None
    if has_mask:
        if key_mask.dtype == torch.uint8:
            mask_arg = key_mask
        elif key_mask.dtype == torch.bool:
            mask_arg = key_mask.to(torch.uint8)
        else:
            mask_arg = (key_mask != 0).to(torch.uint8)
        mask_strides = mask_arg.stride()
    else:
        mask_arg = q_fp8
        mask_strides = (0, 0)

    def _is_16b_half_4d(t: torch.Tensor) -> bool:
        return (
            t.stride(3) == 1
            and t.stride(0) >= 0
            and t.stride(1) >= 0
            and t.stride(2) >= 0
            and (t.data_ptr() % 16) == 0
            and ((t.stride(0) * 2) % 16 == 0)
            and ((t.stride(1) * 2) % 16 == 0)
            and ((t.stride(2) * 2) % 16 == 0)
        )

    vec_bias = has_bias and (bias_dt != DTYPE_FP32) and _is_16b_half_4d(bias)
    vec_out = (
        (out_dt != DTYPE_FP32)
        and (out.stride(3) == 1)
        and ((out.data_ptr() % 4) == 0)
        and ((out.stride(0) * 2) % 4 == 0)
        and ((out.stride(1) * 2) % 4 == 0)
        and ((out.stride(2) * 2) % 4 == 0)
        and (d % 2 == 0)
    )
    vec_mask = (
        has_mask
        and (mask_arg.stride(1) == 1)
        and (mask_arg.stride(0) >= 0)
        and ((mask_arg.data_ptr() % 16) == 0)
        and ((mask_arg.stride(0) % 16) == 0)
    )

    shared_bias = has_bias and (batch >= 2) and (bias.stride(0) == 0)
    if rows is not None:
        eff_rows = int(rows)
    elif shared_bias and (d_pad == 32) and vec_bias and (tq >= 128):
        eff_rows = 2
    else:
        eff_rows = 1

    use_bq128 = (d_pad == 32) and (eff_rows <= 2) and (tq >= 128) and ((not has_bias) or vec_bias)
    bq = _BQ_128 if use_bq128 else _BQ_64
    grouped = batch_group is not None
    g_val = int(batch_group) if grouped else 1
    nq = ceil_div(tq, bq)
    num_b = ceil_div(batch, eff_rows)
    grid_x = (heads * num_b * nq) if grouped else nq
    grid_y = 1 if grouped else (num_b * heads)
    tk_aligned_bias = (not vec_bias) or ((tk % 8) == 0)
    tk_aligned_mask = (not vec_mask) or ((tk % 16) == 0)
    stream = raw_cuda_stream(q_fp8.device)

    key = (
        "gate78_flash_fp8",
        bias_dt,
        out_dt,
        d_pad,
        eff_rows,
        has_bias,
        has_mask,
        mask_mode == "additive",
        grouped,
        vec_bias,
        vec_out,
        bq,
        vec_mask,
        tk_aligned_bias,
        tk_aligned_mask,
        bool(bias_prescaled_log2),
    )
    launch_compiled(
        _COMPILED_FLASH_FP8,
        key,
        lambda: _FlashFwdFp8Kernel(
            bias_dt,
            out_dt,
            d_pad,
            eff_rows,
            has_bias,
            has_mask,
            mask_mode == "additive",
            grouped,
            vec_bias,
            vec_out,
            bq,
            vec_mask,
            tk_aligned_bias,
            tk_aligned_mask,
            bool(bias_prescaled_log2),
        ),
        _FLASH_FP8_ABI_FMT,
        q_fp8.data_ptr(),
        k_fp8.data_ptr(),
        v_fp8_perm.data_ptr(),
        s_q.data_ptr(),
        s_k.data_ptr(),
        s_v.data_ptr(),
        bias_arg.data_ptr(),
        mask_arg.data_ptr(),
        out.data_ptr(),
        batch,
        heads,
        tq,
        tk,
        d,
        num_b,
        nq,
        g_val,
        float(sc),
        float(mask_value),
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_fp8.stride(2),
        k_fp8.stride(0),
        k_fp8.stride(1),
        k_fp8.stride(2),
        v_fp8_perm.stride(0),
        v_fp8_perm.stride(1),
        v_fp8_perm.stride(2),
        s_q.stride(0),
        s_q.stride(1),
        s_k.stride(0),
        s_k.stride(1),
        s_v.stride(0),
        s_v.stride(1),
        bias_strides[0],
        bias_strides[1],
        bias_strides[2],
        bias_strides[3],
        mask_strides[0],
        mask_strides[1],
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        grid_x,
        grid_y,
        stream,
        device=q_fp8.device,
    )
    return out


# ------------------------------------------------------------------ Full-Op FP8 CuTe TriAttn Runner (CUDA)


class FP8CuteTriAttnRunner:
    """Reusable full-op FP8 CuTe ``TriAttn`` runner with zero per-band allocation or `.contiguous()` copy."""

    def __init__(
        self,
        *,
        n_tok: int,
        band_rows: int,
        heads: int = 4,
        dim: int = 32,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.n_tok = int(n_tok)
        self.band_rows = int(band_rows)
        self.heads = int(heads)
        self.dim = int(dim)
        self.d_pad = _pad_dim_fp8(self.dim)
        self.tk_pad = _pad_tk_fp8(self.n_tok)
        self.device = device
        self.dtype = dtype

        b, h, n, dp, tkp = self.band_rows, self.heads, self.n_tok, self.d_pad, self.tk_pad
        n_tk_tiles = max(1, ceil_div(n, PREQUANT_BLOCK_T))
        self.prequant_bufs: dict[str, torch.Tensor] = {
            "q_fp8": torch.empty((b, h, n, dp), device=device, dtype=torch.float8_e4m3fn),
            "s_q": torch.empty((b, h, n), device=device, dtype=torch.float32),
            "k_fp8": torch.empty((b, h, tkp, dp), device=device, dtype=torch.float8_e4m3fn),
            "s_k": torch.empty((b, h), device=device, dtype=torch.float32),
            "v_fp8_perm": torch.empty((b, h, dp, tkp), device=device, dtype=torch.float8_e4m3fn),
            "s_v": torch.empty((b, h, dp), device=device, dtype=torch.float32),
            "k_amax": torch.empty((b, h, n_tk_tiles), device=device, dtype=torch.float32),
            "v_amax": torch.empty((b, h, n_tk_tiles, dp), device=device, dtype=torch.float32),
        }

    def run_full_op(
        self,
        act: torch.Tensor,
        pair_mask: torch.Tensor,
        w: TriangleAttentionWeights,
        *,
        transpose: bool,
        bias_prescaled_log2: bool = True,
        batch_group: int | None = constants.TRIANGLE_ATTENTION_BATCH_GROUP,
    ) -> torch.Tensor:
        """Execute ``act += FP8_TriAttn(act)`` matching ``AF3_TRUNK_CONVENTIONS`` on CUDA."""
        n = int(act.shape[0])
        heads, dim = self.heads, self.dim
        hd = heads * dim
        attn_bands = TriangleAttentionBands(
            pair_mask,
            w,
            dtype=act.dtype,
            backend="cute",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )
        bias = attn_bands.new_bias(n, act.device)
        # Fold * LOG2_E directly into [C, H] pair_bias weight (1 KiB) -> zero extra HBM pass!
        w_bias = (
            (w.pair_bias.float() * constants.LOG2_E).to(act.dtype).contiguous()
            if bias_prescaled_log2
            else w.pair_bias.to(act.dtype)
        )
        layer_norm_linear(
            act,
            w.norm_scale,
            w.norm_offset,
            w_bias,
            out=bias.permute(1, 2, 0),
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            backend="cute",
        )
        staged_bias = attn_bands.prepare_bias(bias, transpose=transpose)
        del bias
        key_mask = attn_bands.key_mask
        w_qkvg = attn_bands.w_qkvg
        w_out = attn_bands.w_out

        for r0 in range(0, n, self.band_rows):
            band = min(self.band_rows, n - r0)
            rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
            proj = layer_norm_linear(
                rows,
                w.norm_scale,
                w.norm_offset,
                w_qkvg,
                fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                backend="cute",
            )
            q, k, v, gate = proj.split(hd, dim=-1)

            def _by_head(t: torch.Tensor) -> torch.Tensor:
                u = t.unflatten(-1, (heads, dim))
                return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

            q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = prequant_qkv_fp8_triton(
                _by_head(q), _by_head(k), _by_head(v), out_bufs=self.prequant_bufs
            )
            out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=rows.dtype)
            launch_flash_fp8(
                q_fp8,
                s_q,
                k_fp8,
                s_k,
                v_fp8_perm,
                s_v,
                tk=n,
                d=dim,
                bias=staged_bias[None].expand(band, heads, n, n),
                key_mask=key_mask[r0 : r0 + band],
                mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                bias_prescaled_log2=bias_prescaled_log2,
                out=_by_head(out),
                batch_group=batch_group,
            )
            gated_projection(out, gate, w_out, residual=rows, out=rows, backend="cute")
            del proj, q, k, v, gate, out
        del staged_bias, attn_bands
        return act


# ------------------------------------------------------------------ CPU Check Stage


def verify_fp8_reference_parity() -> dict[str, Any]:
    """Verify FP8 E4M3 reference parity vs ``reference_attention`` & full-op ``triangle_attention`` on CPU."""
    checks: list[dict[str, Any]] = []
    all_ok = True

    # 1. Standalone attention: N=16 (smallest) & N=137 (tail, non-multiple of 64), masked + all-masked.
    for n_tok in (16, 137):
        gen = torch.Generator(device="cpu").manual_seed(7810 + n_tok)
        b_sz, heads, dim = 2, 4, 32
        q = (0.4 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
        k = (0.4 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
        # Coherent signal + noise representing post-LayerNorm structured pair activations.
        v = (0.5 + 0.3 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
        bias = (0.3 * torch.randn((1, heads, n_tok, n_tok), generator=gen)).to(torch.bfloat16)
        km = torch.ones((b_sz, n_tok), dtype=torch.bool)
        km[0, :] = False  # Row 0 all-masked!
        km[1, n_tok // 2 :] = False

        for mask_mode in ("where", "additive"):
            ref = reference_attention(q, k, v, bias=bias, key_mask=km, mask_mode=mask_mode).float()
            q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = prequant_qkv_fp8_torch(q, k, v)
            got = fp8_flash_attention_reference_torch(
                q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v,
                tk=n_tok, d=dim, bias=bias, key_mask=km, mask_mode=mask_mode,
                bias_prescaled_log2=False, out_dtype=torch.bfloat16,
            ).float()
            finite = bool(torch.isfinite(got).all().item())
            rel_l2 = float((got - ref).norm().item() / max(float(ref.norm().item()), 1e-12))
            max_abs = float((got - ref).abs().max().item())
            ok = finite and (rel_l2 < 0.02)
            all_ok = all_ok and ok
            checks.append({
                "name": f"attn_n{n_tok}_{mask_mode}",
                "n_tok": n_tok,
                "mask_mode": mask_mode,
                "finite": finite,
                "rel_l2": round(rel_l2, 6),
                "max_abs": round(max_abs, 6),
                "ok": ok,
            })

    # 2. Full-op starting + ending orientations at N=16 and N=137 vs torch reference triangle_attention.
    for n_tok in (16, 137):
        act_base, pmask, ws, we = make_synthetic_triattn_input(n_tok, torch.device("cpu"), seed=7820)
        pmask = pmask.clone()
        pmask[:, n_tok - 3 :] = False  # Non-trivial masked columns!
        for orient, w_op, tr in (("starting", ws, False), ("ending", we, True)):
            ref_full = triangle_attention(
                act_base.clone(),
                pmask,
                w_op,
                transpose=tr,
                band_rows=8,
                backend="torch",
                fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
                bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
                mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
            ).float()
            got_full = fp8_fullop_triangle_attention_torch(
                act_base.clone(), pmask, w_op, transpose=tr, band_rows=8, bias_prescaled_log2=True
            ).float()
            finite = bool(torch.isfinite(got_full).all().item())
            rel_l2 = float((got_full - ref_full).norm().item() / max(float(ref_full.norm().item()), 1e-12))
            ok = finite and (rel_l2 < 0.02)
            all_ok = all_ok and ok
            checks.append({
                "name": f"fullop_n{n_tok}_{orient}",
                "n_tok": n_tok,
                "orientation": orient,
                "finite": finite,
                "rel_l2": round(rel_l2, 6),
                "ok": ok,
            })

    # 3. Broken-stand-in rejection test: corrupting s_v MUST fail the parity threshold!
    gen_b = torch.Generator(device="cpu").manual_seed(7830)
    qb = (0.4 * torch.randn((1, 4, 32, 32), generator=gen_b)).to(torch.bfloat16)
    kb = (0.4 * torch.randn((1, 4, 32, 32), generator=gen_b)).to(torch.bfloat16)
    vb = (0.5 + 0.3 * torch.randn((1, 4, 32, 32), generator=gen_b)).to(torch.bfloat16)
    ref_b = reference_attention(qb, kb, vb, mask_mode="where").float()
    q_f8, sq_b, k_f8, sk_b, vp_f8, sv_b = prequant_qkv_fp8_torch(qb, kb, vb)
    broken_out = fp8_flash_attention_reference_torch(
        q_f8, sq_b, k_f8, sk_b, vp_f8, sv_b * 0.0, tk=32, d=32, mask_mode="where"
    ).float()
    broken_rel_l2 = float((broken_out - ref_b).norm().item() / max(float(ref_b.norm().item()), 1e-12))
    broken_rejected = broken_rel_l2 > 0.5
    all_ok = all_ok and broken_rejected

    return {
        "passed": all_ok,
        "checks": checks,
        "broken_standin_rel_l2": round(broken_rel_l2, 6),
        "broken_standin_rejected": broken_rejected,
    }


def verify_bias_log2_hoist_equivalence() -> dict[str, Any]:
    """Verify exact equivalence of hoisting ``bias * LOG2_E`` out of the inner attention loop."""
    gen = torch.Generator(device="cpu").manual_seed(7840)
    b_sz, heads, n_tok, dim = 2, 4, 137, 32
    q = (0.4 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
    k = (0.4 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.3 * torch.randn((b_sz, heads, n_tok, dim), generator=gen)).to(torch.bfloat16)
    bias_f32 = 0.4 * torch.randn((1, heads, n_tok, n_tok), generator=gen, dtype=torch.float32)
    km = torch.ones((b_sz, n_tok), dtype=torch.bool)
    km[1, -13:] = False

    q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = prequant_qkv_fp8_torch(q, k, v)
    out_raw_f32 = fp8_flash_attention_reference_torch(
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v,
        tk=n_tok, d=dim, bias=bias_f32, key_mask=km, bias_prescaled_log2=False, out_dtype=torch.float32,
    )
    out_hoist_f32 = fp8_flash_attention_reference_torch(
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v,
        tk=n_tok, d=dim, bias=bias_f32 * constants.LOG2_E, key_mask=km,
        bias_prescaled_log2=True, out_dtype=torch.float32,
    )
    f32_max_abs = float((out_raw_f32 - out_hoist_f32).abs().max().item())

    # BF16 storage check (matching bias_rows BF16 output).
    bias_bf16 = bias_f32.to(torch.bfloat16)
    bias_bf16_log2 = (bias_bf16.float() * constants.LOG2_E).to(torch.bfloat16)
    out_raw_bf16 = fp8_flash_attention_reference_torch(
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v,
        tk=n_tok, d=dim, bias=bias_bf16, key_mask=km, bias_prescaled_log2=False, out_dtype=torch.float32,
    )
    out_hoist_bf16 = fp8_flash_attention_reference_torch(
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v,
        tk=n_tok, d=dim, bias=bias_bf16_log2, key_mask=km, bias_prescaled_log2=True, out_dtype=torch.float32,
    )
    bf16_rel_l2 = float((out_raw_bf16 - out_hoist_bf16).norm().item() / max(float(out_raw_bf16.norm().item()), 1e-12))

    passed = (f32_max_abs == 0.0) and (bf16_rel_l2 < 5e-3)
    return {
        "passed": passed,
        "fp32_exact_max_abs": f32_max_abs,
        "bf16_hoist_rel_l2": round(bf16_rel_l2, 7),
    }


def run_cpu_self_check() -> dict[str, Any]:
    """Run all Mac-safe CPU checks for ``--stage check``."""
    frag = verify_m16n8k32_fragment_bijection()
    parity = verify_fp8_reference_parity()
    hoist = verify_bias_log2_hoist_equivalence()
    smem_default = compute_fp8_cute_smem_bytes(bq=128, d_pad=32, rows=2, has_bias=True, bias_dt=DTYPE_BF16, has_mask=True)
    smem_all_fit = all(
        compute_fp8_cute_smem_bytes(bq=bq, d_pad=dp, rows=r, bias_dt=bdt)["fits_rtx4090_99kib"]
        for bq in (64, 128)
        for dp in (32, 64, 128)
        for r in (1, 2)
        for bdt in (DTYPE_BF16, DTYPE_FP16, DTYPE_FP32)
        if not (bq == 128 and dp > 32)
    )
    smem_ok = (
        smem_default["smem_bytes"] == 41088
        and smem_default["stages"] == 2
        and smem_default["fits_2ctas_per_sm120"]
        and smem_all_fit
    )
    passed = bool(frag["passed"] and parity["passed"] and hoist["passed"] and smem_ok)
    return {
        "passed": passed,
        "fragment_bijection": frag,
        "fp8_reference_parity": parity,
        "bias_log2_hoist": hoist,
        "smem_default": smem_default,
        "smem_ok": smem_ok,
    }


# ------------------------------------------------------------------ Stop-Rule Evaluator


def evaluate_gate78_verdict(report: dict[str, Any]) -> dict[str, Any]:
    """Hard Gate 78 (Decision 10a) GO/NO-GO evaluator.

    Requires:
      - ``4k_10fd`` full-op speedup ``>= 1.30x`` AND ``8k_8vb4`` full-op speedup ``>= 1.35x`` vs ``bf16_cute``
      - ``deterministic_5x == True`` on every row
      - ``parity_ok == True`` globally and on every row
      - ``spread_pct < 5.0`` on every row
      - non-zero positive finite ``median_ms`` on every row (zero-time guard)
    """
    reasons: list[str] = []

    pre = report.get("precheck")
    if isinstance(pre, dict) and not pre.get("passed"):
        reasons.append("GPU precheck failed")

    if report.get("parity_ok") is False:
        reasons.append("global parity_ok is False")

    rows = report.get("fullop_rows")
    if rows is None:
        rows = report.get("rows")
    rows = rows or []
    if not rows:
        reasons.append("no fullop benchmark rows recorded")

    arm_4k: dict[str, list[float]] = {}
    arm_8k: dict[str, list[float]] = {}

    for row in rows:
        label = f"{row.get('case')}/{row.get('orientation')}/{row.get('arm')}"
        ms = row.get("median_ms")
        if not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms <= 0.0:
            reasons.append(f"invalid non-positive median_ms={ms!r} for {label}")

        det = row.get("deterministic_5x")
        if det is None:
            det = row.get("det_5x_ok")
        if det is not True:
            reasons.append(f"deterministic_5x failed ({det!r}) for {label}")

        if row.get("parity_ok") is False:
            reasons.append(f"parity_ok is False for {label}")

        spread = row.get("spread_pct")
        if not isinstance(spread, (int, float)) or not math.isfinite(spread) or spread >= MAX_SPREAD_PCT:
            reasons.append(f"spread_pct={spread!r} >= {MAX_SPREAD_PCT:.1f}% for {label}")

        acc = row.get("accuracy") or {}
        if acc.get("finite") is False:
            reasons.append(f"non-finite output for {label}")
        rel_rmse = acc.get("rel_rmse")
        if isinstance(rel_rmse, (int, float)) and rel_rmse > MAX_FULLOP_REL_RMSE:
            reasons.append(f"rel_rmse={rel_rmse:.4f} > {MAX_FULLOP_REL_RMSE:.2f} for {label}")

        arm = str(row.get("arm", ""))
        spd = row.get("speedup_vs_bf16_cute")
        if arm != "bf16_cute" and isinstance(spd, (int, float)) and math.isfinite(spd):
            toks = int(row.get("tokens", 0))
            case_name = str(row.get("case", ""))
            if toks >= 8000 or "8k" in case_name:
                arm_8k.setdefault(arm, []).append(float(spd))
            elif toks >= 4000 or "4k" in case_name:
                arm_4k.setdefault(arm, []).append(float(spd))

    best_4k = max((min(vs) for vs in arm_4k.values() if vs), default=0.0)
    best_8k = max((min(vs) for vs in arm_8k.values() if vs), default=0.0)

    if best_4k < MIN_FULLOP_SPEEDUP_4K:
        reasons.append(f"4k fullop speedup {best_4k:.4f}x < {MIN_FULLOP_SPEEDUP_4K:.2f}x")
    if best_8k < MIN_FULLOP_SPEEDUP_8K:
        reasons.append(f"8k fullop speedup {best_8k:.4f}x < {MIN_FULLOP_SPEEDUP_8K:.2f}x")

    status = "GO" if not reasons else "NO_GO"
    return {
        "status": status,
        "passed": status == "GO",
        "best_4k_fullop_speedup": round(best_4k, 4),
        "best_8k_fullop_speedup": round(best_8k, 4),
        "min_4k_bar": MIN_FULLOP_SPEEDUP_4K,
        "min_8k_bar": MIN_FULLOP_SPEEDUP_8K,
        "max_spread_pct": MAX_SPREAD_PCT,
        "reasons": reasons,
    }


# ------------------------------------------------------------------ CUDA GPU Precheck & Timing Stages


def _time_cuda_op(
    fn: Callable[[], Any],
    device: torch.device,
    *,
    warmup: int,
    repeats: int,
    reset_fn: Callable[[], None] | None = None,
    pci_bus_id: str | None = None,
) -> dict[str, Any]:
    for _ in range(max(1, warmup)):
        if reset_fn is not None:
            reset_fn()
        fn()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    samples_ms: list[float] = []
    n_rep = max(3, repeats)
    for _ in range(n_rep + 1):  # +1 drop-first sample
        if reset_fn is not None:
            reset_fn()
            torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize(device)
        samples_ms.append(float(ev0.elapsed_time(ev1)))

    drop_first_ms = samples_ms[0]
    steady = samples_ms[1:]
    med_ms = float(statistics.median(steady))
    spread_pct = ((max(steady) - min(steady)) / med_ms * 100.0) if med_ms > 0.0 else 0.0
    tel = _query_gpu_telemetry(pci_bus_id)
    return {
        "median_ms": round(med_ms, 4),
        "drop_first_ms": round(drop_first_ms, 4),
        "repeats": len(steady),
        "spread_pct": round(spread_pct, 3),
        "min_ms": round(min(steady), 4),
        "max_ms": round(max(steady), 4),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / GIB, 4),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / GIB, 4),
        "sm_clock_mhz": tel.get("sm_clock_mhz"),
        "power_draw_w": tel.get("power_draw_w"),
        "throttle_reasons": tel.get("throttle_reasons"),
    }


def _check_kernel_det_5x(fn: Callable[[], torch.Tensor], device: torch.device) -> bool:
    ref = fn().detach().clone()
    torch.cuda.synchronize(device)
    for _ in range(4):
        cur = fn()
        torch.cuda.synchronize(device)
        if not torch.equal(ref, cur):
            return False
    return True


def run_gpu_kernel_precheck(device: torch.device) -> dict[str, Any]:
    """L1 CUDA precheck: verify Triton prequant + CuTe FP8 kernel vs exact FP8 reference across edge cases."""
    checks: list[dict[str, Any]] = []
    all_ok = True

    for n_tok, b_sz, bias_log2, mask_mode in (
        (16, 2, False, "where"),
        (137, 4, False, "where"),
        (137, 4, True, "where"),
        (137, 2, True, "additive"),
        (256, 4, True, "where"),
    ):
        gen = torch.Generator(device="cpu").manual_seed(7850 + n_tok + b_sz + int(bias_log2))
        heads, dim = 4, 32
        # Strided proj view (no .contiguous()) matching real TriAttn starting layout!
        proj = (0.4 * torch.randn((b_sz, n_tok, 4 * heads * dim), generator=gen)).to(device=device, dtype=torch.bfloat16)
        q_s, k_s, v_s, _ = proj.split(heads * dim, dim=-1)
        q = q_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        k = k_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        v = v_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        v_s.add_(0.5)  # structured non-zero mean for well-conditioned relative L2

        raw_bias = (0.3 * torch.randn((heads, n_tok, n_tok), generator=gen)).to(device=device, dtype=torch.bfloat16)
        bias_in = _align_bias_last_dim((raw_bias.float() * constants.LOG2_E).to(torch.bfloat16) if bias_log2 else raw_bias)
        km = torch.ones((b_sz, n_tok), device=device, dtype=torch.uint8)
        km[0, :] = 0  # Row 0 all-masked!
        km[1, n_tok // 2 :] = 0
        km_pad = _pad_mask_16(km)

        # 1. Verify Triton prequant vs Torch prequant.
        tq_f8, tsq, tk_f8, tsk, tv_f8, tsv = prequant_qkv_fp8_triton(q, k, v)
        rq_f8, rsq, rk_f8, rsk, rv_f8, rsv = prequant_qkv_fp8_torch(q, k, v)
        scale_err = max(
            float((tsq - rsq).abs().max().item()),
            float((tsk - rsk).abs().max().item()),
            float((tsv - rsv).abs().max().item()),
        )
        v_exact = float((tv_f8.view(torch.uint8) == rv_f8.view(torch.uint8)).float().mean().item())

        # 2. Run _FlashFwdFp8Kernel into strided output view (matching TriAttn gated_projection layout!).
        out_full = torch.empty((b_sz, n_tok, heads * dim), device=device, dtype=torch.bfloat16)
        out_view = out_full.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)

        def _run_fp8(_tq=tq_f8, _tsq=tsq, _tk=tk_f8, _tsk=tsk, _tv=tv_f8, _tsv=tsv, _n=n_tok, _d=dim,
                     _b=bias_in, _km=km_pad, _mm=mask_mode, _bl=bias_log2, _ov=out_view, _bsz=b_sz):
            return launch_flash_fp8(
                _tq, _tsq, _tk, _tsk, _tv, _tsv,
                tk=_n, d=_d, bias=_b[None].expand(_bsz, heads, _n, _n),
                key_mask=_km, mask_mode=_mm, bias_prescaled_log2=_bl, out=_ov,
                batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
            )

        det_ok = _check_kernel_det_5x(_run_fp8, device)
        got = _run_fp8().float()
        torch.cuda.synchronize(device)

        ref_fp8 = fp8_flash_attention_reference_torch(
            tq_f8, tsq, tk_f8, tsk, tv_f8, tsv,
            tk=n_tok, d=dim, bias=bias_in[None].expand(b_sz, heads, n_tok, n_tok),
            key_mask=km_pad, mask_mode=mask_mode, bias_prescaled_log2=bias_log2, out_dtype=torch.bfloat16,
        ).float()

        ref_bf16 = flash_attention(
            q, k, v, bias=_align_bias_last_dim(raw_bias)[None].expand(b_sz, heads, n_tok, n_tok),
            key_mask=km_pad, mask_mode=mask_mode, backend="cute",
            batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
        ).float()

        finite = bool(torch.isfinite(got).all().item())
        rel_vs_fp8_ref = float((got - ref_fp8).norm().item() / max(float(ref_fp8.norm().item()), 1e-12))
        max_abs_vs_fp8_ref = float((got - ref_fp8).abs().max().item())
        rel_vs_bf16_cute = float((got - ref_bf16).norm().item() / max(float(ref_bf16.norm().item()), 1e-12))

        ok = (
            finite
            and det_ok
            and scale_err < 1e-5
            and v_exact > 0.99
            and rel_vs_fp8_ref < 0.01
            and rel_vs_bf16_cute < 0.04
        )
        all_ok = all_ok and ok
        checks.append({
            "n_tok": n_tok,
            "batch": b_sz,
            "bias_prescaled_log2": bias_log2,
            "mask_mode": mask_mode,
            "finite": finite,
            "det_5x_ok": det_ok,
            "prequant_scale_max_abs": round(scale_err, 8),
            "prequant_v_byte_match": round(v_exact, 6),
            "rel_l2_vs_fp8_ref": round(rel_vs_fp8_ref, 6),
            "max_abs_vs_fp8_ref": round(max_abs_vs_fp8_ref, 6),
            "rel_l2_vs_bf16_cute": round(rel_vs_bf16_cute, 6),
            "ok": ok,
        })

    return {"passed": all_ok, "checks": checks}


def _load_case(
    case_name: str,
    prepared_dir: Path,
    weights_path: Path | None,
    device: torch.device,
    *,
    synthetic: bool,
) -> tuple[torch.Tensor, torch.Tensor, TriangleAttentionWeights, TriangleAttentionWeights, str]:
    case_dir = prepared_dir / case_name
    use_real = (not synthetic) and case_dir.is_dir()
    if use_real:
        act_cpu, pair_mask, w_start, w_end = load_real_af3_block0_triattn_input(case_dir, weights_path, device)
        return act_cpu, pair_mask, w_start, w_end, "real_af3_block0"
    n_syn = SYNTHETIC_CASE_TOKENS.get(case_name, 4096)
    act_cpu, pair_mask, w_start, w_end = make_synthetic_triattn_input(n_syn, device)
    return act_cpu, pair_mask, w_start, w_end, "synthetic"


def run_kernel_stage(
    args: argparse.Namespace,
    device: torch.device,
    card_info: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run GPU L1 precheck + paired kernel-only A/B timing (``_FlashFwdFp8Kernel`` vs ``_FlashFwd16Kernel``)."""
    _log("running GPU kernel precheck...")
    t0 = time.perf_counter()
    precheck = run_gpu_kernel_precheck(device)
    _log(f"GPU kernel precheck passed={precheck['passed']} in {time.perf_counter() - t0:.1f}s")

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    kernel_rows: list[dict[str, Any]] = []
    pci_bus = card_info.get("pci_bus_id")

    for case_name in cases:
        act_cpu, pair_mask, w_start, _, origin = _load_case(
            case_name, args.prepared_dir, args.weights, device, synthetic=args.synthetic
        )
        n_tok = int(act_cpu.shape[0])
        band = min(int(args.band_rows), n_tok)
        heads = int(w_start.num_heads)
        hd = int(w_start.q.shape[1])
        dim = hd // heads

        act_dev = act_cpu.to(device)
        del act_cpu
        attn_bands = TriangleAttentionBands(
            pair_mask,
            w_start,
            dtype=torch.bfloat16,
            backend="cute",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )
        bias = attn_bands.new_bias(n_tok, device)
        attn_bands.bias_rows(act_dev, bias, 0)
        bias_aligned = attn_bands.prepare_bias(bias, transpose=False)
        bias_log2 = _align_bias_last_dim((bias_aligned.float() * constants.LOG2_E).to(torch.bfloat16))
        del bias

        proj = layer_norm_linear(
            act_dev[:band],
            w_start.norm_scale,
            w_start.norm_offset,
            attn_bands.w_qkvg,
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            backend="cute",
        )
        del act_dev
        q_s, k_s, v_s, _ = proj.split(hd, dim=-1)
        q = q_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        k = k_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        v = v_s.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        km_band = attn_bands.key_mask[:band]

        out_bf16_buf = torch.empty((band, n_tok, hd), device=device, dtype=torch.bfloat16)
        out_fp8_buf = torch.empty((band, n_tok, hd), device=device, dtype=torch.bfloat16)
        out_bf16_view = out_bf16_buf.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
        out_fp8_view = out_fp8_buf.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)

        runner = FP8CuteTriAttnRunner(n_tok=n_tok, band_rows=band, heads=heads, dim=dim, device=device)
        q_fp8, s_q, k_fp8, s_k, v_fp8_perm, s_v = prequant_qkv_fp8_triton(q, k, v, out_bufs=runner.prequant_bufs)

        bias_exp = bias_aligned[None].expand(band, heads, n_tok, n_tok)
        bias_log2_exp = bias_log2[None].expand(band, heads, n_tok, n_tok)

        def fn_bf16(
            _q=q, _k=k, _v=v, _b=bias_exp, _km=km_band, _ov=out_bf16_view,
        ):
            return flash_attention(
                _q, _k, _v, bias=_b, key_mask=_km, mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                backend="cute", out=_ov, batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
            )

        def fn_prequant(_q=q, _k=k, _v=v, _bufs=runner.prequant_bufs):
            return prequant_qkv_fp8_triton(_q, _k, _v, out_bufs=_bufs)

        def fn_fp8_raw(
            _qf=q_fp8, _sq=s_q, _kf=k_fp8, _sk=s_k, _vf=v_fp8_perm, _sv=s_v,
            _n=n_tok, _d=dim, _b=bias_exp, _km=km_band, _ov=out_fp8_view,
        ):
            return launch_flash_fp8(
                _qf, _sq, _kf, _sk, _vf, _sv, tk=_n, d=_d, bias=_b, key_mask=_km,
                mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode, bias_prescaled_log2=False,
                out=_ov, batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
            )

        def fn_fp8_log2(
            _qf=q_fp8, _sq=s_q, _kf=k_fp8, _sk=s_k, _vf=v_fp8_perm, _sv=s_v,
            _n=n_tok, _d=dim, _b=bias_log2_exp, _km=km_band, _ov=out_fp8_view,
        ):
            return launch_flash_fp8(
                _qf, _sq, _kf, _sk, _vf, _sv, tk=_n, d=_d, bias=_b, key_mask=_km,
                mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode, bias_prescaled_log2=True,
                out=_ov, batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
            )

        # Reference output for kernel-level parity.
        ref_out = fn_bf16().detach().float()
        torch.cuda.synchronize(device)

        t_bf16 = _time_cuda_op(fn_bf16, device, warmup=args.warmup, repeats=args.repeats, pci_bus_id=pci_bus)
        det_bf16 = _check_kernel_det_5x(fn_bf16, device)
        t_preq = _time_cuda_op(fn_prequant, device, warmup=args.warmup, repeats=args.repeats, pci_bus_id=pci_bus)

        for arm_name, fn_cand in (("fp8_cute_kernel_rawbias", fn_fp8_raw), ("fp8_cute_kernel_log2bias", fn_fp8_log2)):
            det_c = _check_kernel_det_5x(fn_cand, device)
            cand_out = fn_cand().detach().float()
            torch.cuda.synchronize(device)
            diff = cand_out - ref_out
            rel_l2 = float(diff.norm().item() / max(float(ref_out.norm().item()), 1e-12))
            max_abs = float(diff.abs().max().item())
            finite = bool(torch.isfinite(cand_out).all().item())
            t_c = _time_cuda_op(fn_cand, device, warmup=args.warmup, repeats=args.repeats, pci_bus_id=pci_bus)
            spd_kern = round(t_bf16["median_ms"] / t_c["median_ms"], 4) if t_c["median_ms"] > 0.0 else None
            comb_ms = t_c["median_ms"] + t_preq["median_ms"]
            spd_comb = round(t_bf16["median_ms"] / comb_ms, 4) if comb_ms > 0.0 else None
            row = {
                "case": case_name,
                "tokens": n_tok,
                "band_rows": band,
                "input_origin": origin,
                "arm": arm_name,
                "bf16_cute_kernel_ms": t_bf16["median_ms"],
                "bf16_det_5x_ok": det_bf16,
                "prequant_triton_ms": t_preq["median_ms"],
                "kernel_speedup_vs_bf16_cute": spd_kern,
                "kernel_plus_prequant_speedup_vs_bf16_cute": spd_comb,
                "deterministic_5x": det_c,
                "accuracy": {
                    "finite": finite,
                    "rel_l2_vs_bf16_cute": round(rel_l2, 6),
                    "max_abs_vs_bf16_cute": round(max_abs, 6),
                },
                **t_c,
            }
            kernel_rows.append(row)
            _log(
                f"kernel {case_name}/{arm_name}: bf16={t_bf16['median_ms']:.3f}ms "
                f"fp8={t_c['median_ms']:.3f}ms ({spd_kern}x) +preq={t_preq['median_ms']:.3f}ms "
                f"(comb={spd_comb}x) spread={t_c['spread_pct']:.2f}% rel_l2={rel_l2:.4f} det5={det_c}"
            )

        del proj, q, k, v, bias_aligned, bias_log2, out_bf16_buf, out_fp8_buf, runner, attn_bands, pair_mask, w_start
        gc.collect()
        torch.cuda.empty_cache()

    return precheck, kernel_rows


def run_fullop_stage(
    args: argparse.Namespace,
    device: torch.device,
    card_info: dict[str, Any],
    *,
    partial_report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run paired full-op AF3 ``TriAttn`` A/B timing (``fp8_cute_fullop`` vs shipping ``bf16_cute``)."""
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    orientations = [o.strip() for o in args.orientations.split(",") if o.strip()]
    fullop_rows: list[dict[str, Any]] = []
    pci_bus = card_info.get("pci_bus_id")

    for case_name in cases:
        t_case0 = time.perf_counter()
        act_cpu, pair_mask, w_start, w_end, origin = _load_case(
            case_name, args.prepared_dir, args.weights, device, synthetic=args.synthetic
        )
        n_tok = int(act_cpu.shape[0])
        _log(f"loaded fullop case={case_name} tokens={n_tok} origin={origin} in {time.perf_counter() - t_case0:.1f}s")
        act_saved_pin = act_cpu.pin_memory()
        del act_cpu
        act_work = torch.empty((n_tok, n_tok, 128), device=device, dtype=torch.bfloat16)
        runner = FP8CuteTriAttnRunner(
            n_tok=n_tok, band_rows=int(args.band_rows), heads=int(w_start.num_heads), dim=32, device=device
        )

        for orient in orientations:
            transpose = orient == "ending"
            w_op = w_end if transpose else w_start
            ref_out_cpu: torch.Tensor | None = None
            base_ms: float | None = None

            def _run_bf16_full(_act=act_work, _pm=pair_mask, _tr=transpose, _w=w_op) -> torch.Tensor:
                return triangle_attention(
                    _act,
                    _pm,
                    _w,
                    transpose=_tr,
                    band_rows=int(args.band_rows),
                    backend="cute",
                    fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                    key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
                    bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
                    mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                )

            def _run_fp8_full(_runner=runner, _act=act_work, _pm=pair_mask, _tr=transpose, _w=w_op) -> torch.Tensor:
                return _runner.run_full_op(
                    _act,
                    _pm,
                    _w,
                    transpose=_tr,
                    bias_prescaled_log2=True,
                    batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
                )

            def _reset_work(_act=act_work, _pin=act_saved_pin) -> None:
                _act.copy_(_pin, non_blocking=False)

            arm_fns: list[tuple[str, Callable[[], torch.Tensor]]] = [
                ("bf16_cute", _run_bf16_full),
                ("fp8_cute_fullop", _run_fp8_full),
            ]

            for arm_name, run_fn in arm_fns:
                t_arm0 = time.perf_counter()
                _log(f"start fullop {case_name}/{orient}/{arm_name} (n={n_tok})")
                det_ok = _check_determinism_5x(run_fn, act_saved_pin, act_work, device)
                act_work.copy_(act_saved_pin, non_blocking=False)
                run_fn()
                torch.cuda.synchronize(device)
                if arm_name == "bf16_cute":
                    ref_out_cpu = act_work.detach().cpu()
                    acc_metrics = {
                        "finite": bool(torch.isfinite(ref_out_cpu).all().item()),
                        "rel_rmse": 0.0,
                        "diag_rel_rmse": 0.0,
                        "max_abs": 0.0,
                        "cosine_sim": 1.0,
                    }
                    parity_ok = acc_metrics["finite"]
                else:
                    assert ref_out_cpu is not None
                    acc_metrics = _sampled_accuracy_metrics(act_work, ref_out_cpu)
                    parity_ok = bool(acc_metrics["finite"] and acc_metrics["rel_rmse"] <= MAX_FULLOP_REL_RMSE)

                t_rec = _time_cuda_op(
                    run_fn,
                    device,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    reset_fn=_reset_work,
                    pci_bus_id=pci_bus,
                )
                if arm_name == "bf16_cute":
                    base_ms = float(t_rec["median_ms"])
                spd = round(base_ms / t_rec["median_ms"], 4) if (base_ms and t_rec["median_ms"] > 0.0) else None
                row = {
                    "case": case_name,
                    "tokens": n_tok,
                    "orientation": orient,
                    "arm": arm_name,
                    "band_rows": int(args.band_rows),
                    "input_origin": origin,
                    "deterministic_5x": det_ok,
                    "parity_ok": parity_ok,
                    "speedup_vs_bf16_cute": spd,
                    "accuracy": acc_metrics,
                    **t_rec,
                }
                fullop_rows.append(row)
                _log(
                    f"done  fullop {case_name}/{orient}/{arm_name}: med={t_rec['median_ms']:.2f}ms "
                    f"spd={spd}x spread={t_rec['spread_pct']:.2f}% rmse={acc_metrics['rel_rmse']:.5f} "
                    f"det5={det_ok} peak={t_rec['peak_alloc_gib']:.2f}GiB wall={time.perf_counter() - t_arm0:.1f}s"
                )
                if args.out is not None and partial_report is not None:
                    _write_json_atomic(args.out, {**partial_report, "partial": True, "fullop_rows": fullop_rows})

            del ref_out_cpu
        del act_saved_pin, act_work, pair_mask, w_start, w_end, runner
        gc.collect()
        torch.cuda.empty_cache()

    return fullop_rows


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 78 (Decision 10a): Pure-Bulk CuTe DSL FP8 TriAttn Trial")
    p.add_argument("--stage", choices=("check", "kernel", "fullop", "all"), default="check")
    p.add_argument("--node", type=str, default=None)
    p.add_argument("--card", type=str, default=None)
    p.add_argument("--cases", type=str, default=",".join(DEFAULT_CASES))
    p.add_argument("--orientations", type=str, default=",".join(DEFAULT_ORIENTATIONS))
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)
    report: dict[str, Any] = {
        "trial": "gate78_fp8_cute_triattn_sm120",
        "stage": args.stage,
        "git_head": _git_head(),
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
        "cute_dsl_version": cute_dsl_version(),
        "smem_default": compute_fp8_cute_smem_bytes(),
    }

    if args.stage == "check":
        res = run_cpu_self_check()
        report.update(res)
        report["wall_total_s"] = round(time.perf_counter() - t0, 3)
        if args.out is not None:
            _write_json_atomic(args.out, report)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    device = torch.device(args.device)
    check_cute_device(device)
    torch.cuda.set_device(device)
    card_info = _validate_card_pin(args.node, args.card, device)
    report["card"] = card_info
    _log(f"card={card_info['device_name']} bus={card_info['pci_bus_id']} sm={card_info['sm']}")

    if args.stage == "all":
        cpu_chk = run_cpu_self_check()
        report["cpu_check"] = cpu_chk
        _log(f"cpu_check passed={cpu_chk['passed']}")

    if args.stage in ("kernel", "all"):
        precheck, kernel_rows = run_kernel_stage(args, device, card_info)
        report["precheck"] = precheck
        report["kernel_rows"] = kernel_rows
        report["parity_ok"] = bool(precheck["passed"])

    if args.stage in ("fullop", "all"):
        if "precheck" not in report:
            precheck = run_gpu_kernel_precheck(device)
            report["precheck"] = precheck
            report["parity_ok"] = bool(precheck["passed"])
        fullop_rows = run_fullop_stage(args, device, card_info, partial_report=report)
        report["fullop_rows"] = fullop_rows
        report["verdict"] = evaluate_gate78_verdict(report)
        report["passed"] = bool(report["verdict"]["passed"])
    else:
        report["passed"] = bool(report.get("precheck", {}).get("passed", False))

    report["partial"] = False
    report["wall_total_s"] = round(time.perf_counter() - t0, 2)
    if args.out is not None:
        _write_json_atomic(args.out, report)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
