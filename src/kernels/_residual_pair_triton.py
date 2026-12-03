"""Triton kernels for Layer 1 trunk residual-pair packing and unpacking.

Import only through ``triton_launcher`` from ``src/kernels/residual_pair.py``.
Supports:
  - ``mxfp8_i4lo``: GPU ``MXFP8 E4M3 1x32`` (132 B/pair) + host ``INT4 1x32`` (72 B/pair)
  - ``int4_i8lo``:  GPU ``INT4 1x32`` (72 B/pair) + host ``INT8 1x32`` (136 B/pair)
and provides both full base+residual unpack, zero-PCIe GPU-base-only unpack, and fused add+pack.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from src.kernels import constants
from src.kernels._triton_common import launch_kernel

# Named constants wrapped as tl.constexpr so Triton kernels inline them cleanly.
GROUP_SIZE = tl.constexpr(constants.RESIDUAL_PAIR_GROUP)
NUM_GROUPS = tl.constexpr(constants.RESIDUAL_PAIR_NUM_GROUPS)
HALF_GROUP = tl.constexpr(constants.RESIDUAL_PAIR_GROUP // 2)
E4M3_MAX = tl.constexpr(constants.RESIDUAL_PAIR_E4M3_MAX)
FP16_MAX = tl.constexpr(constants.RESIDUAL_PAIR_FP16_MAX)
INT4_QMAX = tl.constexpr(constants.RESIDUAL_PAIR_INT4_QMAX)
INT8_QMAX = tl.constexpr(constants.RESIDUAL_PAIR_INT8_QMAX)
INT4_BIAS = tl.constexpr(float(constants.RESIDUAL_PAIR_INT4_BIAS))
INT4_BIAS_INT = tl.constexpr(constants.RESIDUAL_PAIR_INT4_BIAS)
INT8_BIAS = tl.constexpr(constants.RESIDUAL_PAIR_INT8_BIAS)
UE8M0_MIN = tl.constexpr(constants.RESIDUAL_PAIR_UE8M0_MIN)
UE8M0_MAX = tl.constexpr(constants.RESIDUAL_PAIR_UE8M0_MAX)
SCALE_FLOOR_LO = tl.constexpr(constants.RESIDUAL_PAIR_SCALE_FLOOR_LO)
AMAX_FLOOR_MXFP8 = tl.constexpr(constants.RESIDUAL_PAIR_AMAX_FLOOR_MXFP8)
BLOCK_P = tl.constexpr(constants.RESIDUAL_PAIR_BLOCK_P)
CHANNELS = tl.constexpr(constants.RESIDUAL_PAIR_CHANNELS)
HALF_CHANNELS = tl.constexpr(constants.RESIDUAL_PAIR_CHANNELS // 2)


@triton.jit
def _round_even(x, qmax):
    """IEEE round-to-nearest-even clamped to ``[-qmax, qmax]``."""
    xc = tl.minimum(tl.maximum(x, -qmax), qmax)
    f = tl.floor(xc)
    frac = xc - f
    is_odd = (f.to(tl.int32) & 1) != 0
    return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)


@triton.jit
def _pack_u4_nibbles(vals, p_mask, z_row, g, ZLO_ptr):
    """Quantize and nibble-pack a ``[BLOCK_P, 32]`` vector into INT4 with FP16 scale."""
    amax = tl.max(tl.abs(vals), axis=1)
    raw_s = tl.minimum(tl.maximum(tl.div_rn(amax, tl.full((), INT4_QMAX, tl.float32)), SCALE_FLOOR_LO), FP16_MAX)
    s_f16 = raw_s.to(tl.float16)
    s = s_f16.to(tl.float32)
    safe_s = tl.where(s > 0.0, s, 1.0)
    q = tl.where((s > 0.0)[:, None], _round_even(tl.div_rn(vals, safe_s[:, None]), INT4_QMAX), 0.0)
    q_u4 = (q + INT4_BIAS).to(tl.int32)
    qe, qo = tl.split(tl.reshape(q_u4, (BLOCK_P, HALF_GROUP, 2)))
    packed = (qe | (qo << 4)).to(tl.uint8)
    offs_16 = tl.arange(0, HALF_GROUP).to(tl.int64)
    tl.store(ZLO_ptr + z_row[:, None] + (g * HALF_GROUP + offs_16)[None, :], packed, mask=p_mask[:, None])
    return s_f16, q * s[:, None]


@triton.jit
def _unpack_u4_nibbles(Z_ptr, z_row, s_ptr, s_row, scale_offset, g, p_mask):
    """Unpack 16 packed uint8 bytes + FP16 scale into ``[BLOCK_P, 32]`` float32."""
    offs_16 = tl.arange(0, HALF_GROUP).to(tl.int64)
    packed = tl.load(Z_ptr + z_row[:, None] + (g * HALF_GROUP + offs_16)[None, :], mask=p_mask[:, None], other=0x77)
    packed_i = packed.to(tl.int32)
    q_even = ((packed_i & 0x0F) - INT4_BIAS_INT).to(tl.float32)
    q_odd = (((packed_i >> 4) & 0x0F) - INT4_BIAS_INT).to(tl.float32)
    q = tl.interleave(q_even, q_odd)
    s = tl.load(s_ptr + s_row + scale_offset + g, mask=p_mask, other=0.0).to(tl.float32)
    return q, s


@triton.jit
def _quantize_store_mxfp8_i4lo(
    x, p_mask, i0, i1, g,
    ZHI_FP8_ptr, ZHI_U8_ptr, ZLO_U8_ptr, ZLO_F16_ptr,
    sh0, sh1, sl0, sl1, slf0, slf1,
):
    offs_32 = tl.arange(0, GROUP_SIZE).to(tl.int64)
    amax = tl.max(tl.abs(x), axis=1)
    ratio = tl.div_rn(tl.maximum(amax, AMAX_FLOOR_MXFP8), tl.full((), E4M3_MAX, tl.float32))
    bits = ratio.to(tl.int32, bitcast=True)
    exp_f = (bits >> 23) & 0xFF
    has_mant = ((bits & 0x7FFFFF) != 0).to(tl.int32)
    ue_i32 = tl.minimum(tl.maximum(exp_f + has_mant, UE8M0_MIN), UE8M0_MAX)
    scale_hi = (ue_i32 << 23).to(tl.float32, bitcast=True)

    x_scaled = tl.minimum(tl.maximum(tl.div_rn(x, scale_hi[:, None]), -E4M3_MAX), E4M3_MAX)
    q_fp8 = x_scaled.to(tl.float8e4nv)
    x_hi = q_fp8.to(tl.float32) * scale_hi[:, None]

    hi_row = i0 * sh0 + i1 * sh1
    tl.store(ZHI_FP8_ptr + hi_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], q_fp8, mask=p_mask[:, None])
    tl.store(ZHI_U8_ptr + hi_row + CHANNELS + g, ue_i32.to(tl.uint8), mask=p_mask)

    lo_row = i0 * sl0 + i1 * sl1
    s_lo_f16, _ = _pack_u4_nibbles(x - x_hi, p_mask, lo_row, g, ZLO_U8_ptr)
    lof_row = i0 * slf0 + i1 * slf1
    tl.store(ZLO_F16_ptr + lof_row + GROUP_SIZE + g, s_lo_f16, mask=p_mask)


@triton.jit
def _quantize_store_int4_i8lo(
    x, p_mask, i0, i1, g,
    ZHI_U8_ptr, ZHI_F16_ptr, ZLO_U8_ptr, ZLO_F16_ptr,
    sh0, sh1, shf0, shf1, sl0, sl1, slf0, slf1,
):
    offs_32 = tl.arange(0, GROUP_SIZE).to(tl.int64)
    hi_row = i0 * sh0 + i1 * sh1
    s_hi_f16, x_hi = _pack_u4_nibbles(x, p_mask, hi_row, g, ZHI_U8_ptr)
    hif_row = i0 * shf0 + i1 * shf1
    tl.store(ZHI_F16_ptr + hif_row + GROUP_SIZE + g, s_hi_f16, mask=p_mask)

    rem = x - x_hi
    r_amax = tl.max(tl.abs(rem), axis=1)
    raw_sl = tl.minimum(tl.maximum(tl.div_rn(r_amax, tl.full((), INT8_QMAX, tl.float32)), SCALE_FLOOR_LO), FP16_MAX)
    s_lo_f16 = raw_sl.to(tl.float16)
    s_lo = s_lo_f16.to(tl.float32)
    safe_sl = tl.where(s_lo > 0.0, s_lo, 1.0)
    q_lo = tl.where((s_lo > 0.0)[:, None], _round_even(tl.div_rn(rem, safe_sl[:, None]), INT8_QMAX), 0.0)
    q_lo_u8 = (q_lo.to(tl.int32) + INT8_BIAS).to(tl.uint8)

    lo_row = i0 * sl0 + i1 * sl1
    tl.store(ZLO_U8_ptr + lo_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], q_lo_u8, mask=p_mask[:, None])
    lof_row = i0 * slf0 + i1 * slf1
    tl.store(ZLO_F16_ptr + lof_row + HALF_CHANNELS + g, s_lo_f16, mask=p_mask)


@triton.jit(do_not_specialize=[
    "sx0", "sx1", "sd0", "sd1", "sh0", "sh1", "sl0", "sl1", "slf0", "slf1", "D1", "M",
])
def _pack_mxfp8_i4lo_kernel(
    X_ptr, D_ptr,
    ZHI_FP8_ptr, ZHI_U8_ptr, ZLO_U8_ptr, ZLO_F16_ptr,
    sx0, sx1, sd0, sd1, sh0, sh1, sl0, sl1, slf0, slf1,
    D1, M,
    HAS_DELTA: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_p = pid // NUM_GROUPS
    g = pid % NUM_GROUPS
    p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    p_mask = p_offs < M
    i0 = p_offs // D1
    i1 = p_offs % D1
    offs_32 = tl.arange(0, GROUP_SIZE).to(tl.int64)

    x_row = i0 * sx0 + i1 * sx1
    x = tl.load(X_ptr + x_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], mask=p_mask[:, None], other=0.0).to(
        tl.float32
    )
    if HAS_DELTA:
        d_row = i0 * sd0 + i1 * sd1
        delta = tl.load(
            D_ptr + d_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], mask=p_mask[:, None], other=0.0
        ).to(tl.float32)
        x = x + delta
    _quantize_store_mxfp8_i4lo(
        x, p_mask, i0, i1, g,
        ZHI_FP8_ptr, ZHI_U8_ptr, ZLO_U8_ptr, ZLO_F16_ptr,
        sh0, sh1, sl0, sl1, slf0, slf1,
    )


@triton.jit(do_not_specialize=[
    "sh0", "sh1", "sl0", "sl1", "slf0", "slf1", "so0", "so1", "D1", "M",
])
def _unpack_mxfp8_i4lo_kernel(
    ZHI_FP8_ptr, ZHI_U8_ptr, ZLO_U8_ptr, ZLO_F16_ptr, OUT_ptr,
    sh0, sh1, sl0, sl1, slf0, slf1, so0, so1,
    D1, M,
    HAS_LO: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_p = pid // NUM_GROUPS
    g = pid % NUM_GROUPS
    p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    p_mask = p_offs < M
    i0 = p_offs // D1
    i1 = p_offs % D1
    offs_32 = tl.arange(0, GROUP_SIZE).to(tl.int64)

    hi_row = i0 * sh0 + i1 * sh1
    q_fp8 = tl.load(
        ZHI_FP8_ptr + hi_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], mask=p_mask[:, None], other=0.0
    ).to(tl.float32)
    ue_i32 = tl.load(ZHI_U8_ptr + hi_row + CHANNELS + g, mask=p_mask, other=127).to(tl.int32)
    scale_hi = (ue_i32 << 23).to(tl.float32, bitcast=True)
    rec = q_fp8 * scale_hi[:, None]
    if HAS_LO:
        lo_row = i0 * sl0 + i1 * sl1
        lof_row = i0 * slf0 + i1 * slf1
        q_lo, s_lo = _unpack_u4_nibbles(ZLO_U8_ptr, lo_row, ZLO_F16_ptr, lof_row, GROUP_SIZE, g, p_mask)
        rec = rec + q_lo * s_lo[:, None]

    out_row = i0 * so0 + i1 * so1
    tl.store(OUT_ptr + out_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], rec.to(tl.bfloat16), mask=p_mask[:, None])


@triton.jit(do_not_specialize=[
    "sx0", "sx1", "sd0", "sd1", "sh0", "sh1", "shf0", "shf1", "sl0", "sl1", "slf0", "slf1", "D1", "M",
])
def _pack_int4_i8lo_kernel(
    X_ptr, D_ptr,
    ZHI_U8_ptr, ZHI_F16_ptr, ZLO_U8_ptr, ZLO_F16_ptr,
    sx0, sx1, sd0, sd1, sh0, sh1, shf0, shf1, sl0, sl1, slf0, slf1,
    D1, M,
    HAS_DELTA: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_p = pid // NUM_GROUPS
    g = pid % NUM_GROUPS
    p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    p_mask = p_offs < M
    i0 = p_offs // D1
    i1 = p_offs % D1
    offs_32 = tl.arange(0, GROUP_SIZE).to(tl.int64)

    x_row = i0 * sx0 + i1 * sx1
    x = tl.load(X_ptr + x_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], mask=p_mask[:, None], other=0.0).to(
        tl.float32
    )
    if HAS_DELTA:
        d_row = i0 * sd0 + i1 * sd1
        delta = tl.load(
            D_ptr + d_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], mask=p_mask[:, None], other=0.0
        ).to(tl.float32)
        x = x + delta
    _quantize_store_int4_i8lo(
        x, p_mask, i0, i1, g,
        ZHI_U8_ptr, ZHI_F16_ptr, ZLO_U8_ptr, ZLO_F16_ptr,
        sh0, sh1, shf0, shf1, sl0, sl1, slf0, slf1,
    )


@triton.jit(do_not_specialize=[
    "sh0", "sh1", "shf0", "shf1", "sl0", "sl1", "slf0", "slf1", "so0", "so1", "D1", "M",
])
def _unpack_int4_i8lo_kernel(
    ZHI_U8_ptr, ZHI_F16_ptr, ZLO_U8_ptr, ZLO_F16_ptr, OUT_ptr,
    sh0, sh1, shf0, shf1, sl0, sl1, slf0, slf1, so0, so1,
    D1, M,
    HAS_LO: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_p = pid // NUM_GROUPS
    g = pid % NUM_GROUPS
    p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    p_mask = p_offs < M
    i0 = p_offs // D1
    i1 = p_offs % D1
    offs_32 = tl.arange(0, GROUP_SIZE).to(tl.int64)

    hi_row = i0 * sh0 + i1 * sh1
    hif_row = i0 * shf0 + i1 * shf1
    q_hi, s_hi = _unpack_u4_nibbles(ZHI_U8_ptr, hi_row, ZHI_F16_ptr, hif_row, GROUP_SIZE, g, p_mask)
    rec = q_hi * s_hi[:, None]
    if HAS_LO:
        lo_row = i0 * sl0 + i1 * sl1
        q_lo_u8 = tl.load(
            ZLO_U8_ptr + lo_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], mask=p_mask[:, None], other=128
        ).to(tl.int32)
        q_lo = (q_lo_u8 - INT8_BIAS).to(tl.float32)
        lof_row = i0 * slf0 + i1 * slf1
        s_lo = tl.load(ZLO_F16_ptr + lof_row + HALF_CHANNELS + g, mask=p_mask, other=0.0).to(tl.float32)
        rec = rec + q_lo * s_lo[:, None]

    out_row = i0 * so0 + i1 * so1
    tl.store(OUT_ptr + out_row[:, None] + (g * GROUP_SIZE + offs_32)[None, :], rec.to(tl.bfloat16), mask=p_mask[:, None])


def _grid(d0: int, d1: int) -> tuple[int]:
    m = d0 * d1
    return (constants.RESIDUAL_PAIR_NUM_GROUPS * ((m + constants.RESIDUAL_PAIR_BLOCK_P - 1) // constants.RESIDUAL_PAIR_BLOCK_P),)


def pack_residual_pair_band_triton(
    band: torch.Tensor,
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    *,
    fmt: str,
    delta_band: torch.Tensor | None = None,
) -> None:
    d0, d1, _ = band.shape
    m = d0 * d1
    grid = _grid(d0, d1)
    has_delta = delta_band is not None
    delta = delta_band if has_delta else band
    zlo_f16 = z_lo_band.view(torch.float16)
    if fmt == "mxfp8_i4lo":
        zhi_fp8 = z_hi_slice.view(torch.float8_e4m3fn)
        launch_kernel(
            _pack_mxfp8_i4lo_kernel, grid, band.device,
            band, delta, zhi_fp8, z_hi_slice, z_lo_band, zlo_f16,
            band.stride(0), band.stride(1), delta.stride(0), delta.stride(1),
            z_hi_slice.stride(0), z_hi_slice.stride(1),
            z_lo_band.stride(0), z_lo_band.stride(1), zlo_f16.stride(0), zlo_f16.stride(1),
            d1, m, HAS_DELTA=has_delta, num_warps=4,
        )
        return
    zhi_f16 = z_hi_slice.view(torch.float16)
    launch_kernel(
        _pack_int4_i8lo_kernel, grid, band.device,
        band, delta, z_hi_slice, zhi_f16, z_lo_band, zlo_f16,
        band.stride(0), band.stride(1), delta.stride(0), delta.stride(1),
        z_hi_slice.stride(0), z_hi_slice.stride(1), zhi_f16.stride(0), zhi_f16.stride(1),
        z_lo_band.stride(0), z_lo_band.stride(1), zlo_f16.stride(0), zlo_f16.stride(1),
        d1, m, HAS_DELTA=has_delta, num_warps=4,
    )


def unpack_residual_pair_band_triton(
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor | None,
    *,
    out: torch.Tensor,
    fmt: str,
) -> torch.Tensor:
    d0, d1, _ = out.shape
    m = d0 * d1
    grid = _grid(d0, d1)
    has_lo = z_lo_band is not None
    lo_u8 = z_lo_band if has_lo else z_hi_slice
    lo_f16 = lo_u8.view(torch.float16)
    if fmt == "mxfp8_i4lo":
        zhi_fp8 = z_hi_slice.view(torch.float8_e4m3fn)
        launch_kernel(
            _unpack_mxfp8_i4lo_kernel, grid, out.device,
            zhi_fp8, z_hi_slice, lo_u8, lo_f16, out,
            z_hi_slice.stride(0), z_hi_slice.stride(1),
            lo_u8.stride(0), lo_u8.stride(1), lo_f16.stride(0), lo_f16.stride(1),
            out.stride(0), out.stride(1),
            d1, m, HAS_LO=has_lo, num_warps=4,
        )
        return out
    zhi_f16 = z_hi_slice.view(torch.float16)
    launch_kernel(
        _unpack_int4_i8lo_kernel, grid, out.device,
        z_hi_slice, zhi_f16, lo_u8, lo_f16, out,
        z_hi_slice.stride(0), z_hi_slice.stride(1), zhi_f16.stride(0), zhi_f16.stride(1),
        lo_u8.stride(0), lo_u8.stride(1), lo_f16.stride(0), lo_f16.stride(1),
        out.stride(0), out.stride(1),
        d1, m, HAS_LO=has_lo, num_warps=4,
    )
    return out
