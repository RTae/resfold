"""Pure CUTLASS CuTe DSL kernels for Layer 1 trunk residual-pair quantization (SM90+ / Blackwell SM120).

Drop-in parity with ``src/kernels/_residual_pair_triton.py``: zero Triton imports,
zero shape-dependent recompilation, 64-bit byte addressing, and zero host syncs.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from src.kernels import constants
from src.kernels._cute_common import ceil_div, current_cu_stream, get_compiled
from src.kernels._cute_dsl_primitives import (
    abs_f32,
    clamp_f32,
    cvt_rn_satfinite_e4m3x2_f32,
    div_rn_f32,
    f16_u16_to_f32,
    f32_as_i32,
    f32_to_f16_u16,
    f32_to_s32_rni,
    group8_max_f32,
    i32_as_f32,
    ld_global_b32,
    ld_global_u8,
    ld_global_u16,
    ld_global_v2_b32,
    max_f32,
    pack_bf16x2_f32,
    s32_to_f32,
    st_global_b32,
    st_global_u8,
    st_global_u16,
    st_global_v2_b32,
    unpack_bf16x2_f32,
    unpack_e4m3x2_f32,
)

_COMPILED_RP: dict = {}
_WARPS_PER_CTA = 4
_THREADS_PER_CTA = _WARPS_PER_CTA * 32


@cute.jit
def _pack_u4_4ch(r0, r1, r2, r3):
    """Quantize 4 channels per lane (8 lanes = 1x32 group) to INT4+7 nibbles and FP16 scale."""
    amax_loc = max_f32(max_f32(abs_f32(r0), abs_f32(r1)), max_f32(abs_f32(r2), abs_f32(r3)))
    amax = group8_max_f32(amax_loc)
    raw_s = clamp_f32(
        div_rn_f32(amax, cutlass.Float32(constants.RESIDUAL_PAIR_INT4_QMAX)),
        constants.RESIDUAL_PAIR_SCALE_FLOOR_LO,
        constants.RESIDUAL_PAIR_FP16_MAX,
    )
    s_u16 = f32_to_f16_u16(raw_s)
    s = f16_u16_to_f32(s_u16)
    inv_pos = s > cutlass.Float32(0.0)
    safe_s = s if inv_pos else cutlass.Float32(1.0)
    q0 = cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
    q1 = cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
    q2 = cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
    q3 = cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
    dq0 = cutlass.Float32(0.0)
    dq1 = cutlass.Float32(0.0)
    dq2 = cutlass.Float32(0.0)
    dq3 = cutlass.Float32(0.0)
    if inv_pos:
        qmax = cutlass.Float32(constants.RESIDUAL_PAIR_INT4_QMAX)
        n0 = clamp_f32(div_rn_f32(r0, safe_s), -qmax, qmax)
        n1 = clamp_f32(div_rn_f32(r1, safe_s), -qmax, qmax)
        n2 = clamp_f32(div_rn_f32(r2, safe_s), -qmax, qmax)
        n3 = clamp_f32(div_rn_f32(r3, safe_s), -qmax, qmax)
        i0 = f32_to_s32_rni(n0)
        i1 = f32_to_s32_rni(n1)
        i2 = f32_to_s32_rni(n2)
        i3 = f32_to_s32_rni(n3)
        if i0 < -7:
            i0 = cutlass.Int32(-7)
        if i0 > 7:
            i0 = cutlass.Int32(7)
        if i1 < -7:
            i1 = cutlass.Int32(-7)
        if i1 > 7:
            i1 = cutlass.Int32(7)
        if i2 < -7:
            i2 = cutlass.Int32(-7)
        if i2 > 7:
            i2 = cutlass.Int32(7)
        if i3 < -7:
            i3 = cutlass.Int32(-7)
        if i3 > 7:
            i3 = cutlass.Int32(7)
        q0 = i0 + cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
        q1 = i1 + cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
        q2 = i2 + cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
        q3 = i3 + cutlass.Int32(constants.RESIDUAL_PAIR_INT4_BIAS)
        dq0 = s32_to_f32(i0) * s
        dq1 = s32_to_f32(i1) * s
        dq2 = s32_to_f32(i2) * s
        dq3 = s32_to_f32(i3) * s
    packed_u16 = (q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8)
    return s_u16, packed_u16, dq0, dq1, dq2, dq3


class _PackResidualPairKernel:
    """Pack ``[D0, D1, 128]`` BF16 (+ optional delta) -> hi + lo pair grids."""

    def __init__(self, *, is_mxfp8: bool, has_delta: bool) -> None:
        self.is_mxfp8 = is_mxfp8
        self.has_delta = has_delta

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        d_ptr: cutlass.Int64,
        hi_ptr: cutlass.Int64,
        lo_ptr: cutlass.Int64,
        sx0: cutlass.Int64,
        sx1: cutlass.Int64,
        sd0: cutlass.Int64,
        sd1: cutlass.Int64,
        sh0: cutlass.Int64,
        sh1: cutlass.Int64,
        sl0: cutlass.Int64,
        sl1: cutlass.Int64,
        d1: cutlass.Int64,
        m_pairs: cutlass.Int64,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr, d_ptr, hi_ptr, lo_ptr, sx0, sx1, sd0, sd1, sh0, sh1, sl0, sl1, d1, m_pairs
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS_PER_CTA, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_ptr: cutlass.Int64,
        d_ptr: cutlass.Int64,
        hi_ptr: cutlass.Int64,
        lo_ptr: cutlass.Int64,
        sx0: cutlass.Int64,
        sx1: cutlass.Int64,
        sd0: cutlass.Int64,
        sd1: cutlass.Int64,
        sh0: cutlass.Int64,
        sh1: cutlass.Int64,
        sl0: cutlass.Int64,
        sl1: cutlass.Int64,
        d1: cutlass.Int64,
        m_pairs: cutlass.Int64,
    ):
        pid_x, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx >> 5
        lane = tidx & 31
        pair_idx = cutlass.Int64(pid_x) * cutlass.Int64(_WARPS_PER_CTA) + cutlass.Int64(warp)
        if pair_idx < m_pairs:
            i0 = pair_idx // d1
            i1 = pair_idx - i0 * d1
            g = lane >> 3
            sub = lane & 7
            g64 = cutlass.Int64(g)
            sub64 = cutlass.Int64(sub)
            ch_byte = (g64 * cutlass.Int64(32) + sub64 * cutlass.Int64(4)) * cutlass.Int64(2)

            w0, w1 = ld_global_v2_b32(x_ptr + i0 * sx0 + i1 * sx1 + ch_byte)
            x0, x1 = unpack_bf16x2_f32(w0)
            x2, x3 = unpack_bf16x2_f32(w1)
            if cutlass.const_expr(self.has_delta):
                dw0, dw1 = ld_global_v2_b32(d_ptr + i0 * sd0 + i1 * sd1 + ch_byte)
                dx0, dx1 = unpack_bf16x2_f32(dw0)
                dx2, dx3 = unpack_bf16x2_f32(dw1)
                x0 = x0 + dx0
                x1 = x1 + dx1
                x2 = x2 + dx2
                x3 = x3 + dx3

            pair_hi = hi_ptr + i0 * sh0 + i1 * sh1
            pair_lo = lo_ptr + i0 * sl0 + i1 * sl1

            if cutlass.const_expr(self.is_mxfp8):
                amax_loc = max_f32(max_f32(abs_f32(x0), abs_f32(x1)), max_f32(abs_f32(x2), abs_f32(x3)))
                amax = group8_max_f32(amax_loc)
                ratio = div_rn_f32(
                    max_f32(amax, cutlass.Float32(constants.RESIDUAL_PAIR_AMAX_FLOOR_MXFP8)),
                    cutlass.Float32(constants.RESIDUAL_PAIR_E4M3_MAX),
                )
                bits = f32_as_i32(ratio)
                exp_f = (bits >> 23) & 0xFF
                has_mant = cutlass.Int32(1) if (bits & 0x7FFFFF) != 0 else cutlass.Int32(0)
                ue = exp_f + has_mant
                if ue < constants.RESIDUAL_PAIR_UE8M0_MIN:
                    ue = cutlass.Int32(constants.RESIDUAL_PAIR_UE8M0_MIN)
                if ue > constants.RESIDUAL_PAIR_UE8M0_MAX:
                    ue = cutlass.Int32(constants.RESIDUAL_PAIR_UE8M0_MAX)
                scale_hi = i32_as_f32(ue << 23)
                emax = cutlass.Float32(constants.RESIDUAL_PAIR_E4M3_MAX)
                xs0 = clamp_f32(div_rn_f32(x0, scale_hi), -emax, emax)
                xs1 = clamp_f32(div_rn_f32(x1, scale_hi), -emax, emax)
                xs2 = clamp_f32(div_rn_f32(x2, scale_hi), -emax, emax)
                xs3 = clamp_f32(div_rn_f32(x3, scale_hi), -emax, emax)
                q01 = cvt_rn_satfinite_e4m3x2_f32(xs0, xs1)
                q23 = cvt_rn_satfinite_e4m3x2_f32(xs2, xs3)
                st_global_b32(pair_hi + g64 * cutlass.Int64(32) + sub64 * cutlass.Int64(4), q01 | (q23 << 16))
                if sub == 0:
                    st_global_u8(pair_hi + cutlass.Int64(128) + g64, ue)

                d0, d1f = unpack_e4m3x2_f32(q01)
                d2, d3 = unpack_e4m3x2_f32(q23)
                r0 = x0 - d0 * scale_hi
                r1 = x1 - d1f * scale_hi
                r2 = x2 - d2 * scale_hi
                r3 = x3 - d3 * scale_hi
                sl_u16, lo_u16, _, _, _, _ = _pack_u4_4ch(r0, r1, r2, r3)
                st_global_u16(pair_lo + g64 * cutlass.Int64(16) + sub64 * cutlass.Int64(2), lo_u16)
                if sub == 0:
                    st_global_u16(pair_lo + cutlass.Int64(64) + g64 * cutlass.Int64(2), sl_u16)
            else:
                sh_u16, hi_u16, hx0, hx1, hx2, hx3 = _pack_u4_4ch(x0, x1, x2, x3)
                st_global_u16(pair_hi + g64 * cutlass.Int64(16) + sub64 * cutlass.Int64(2), hi_u16)
                if sub == 0:
                    st_global_u16(pair_hi + cutlass.Int64(64) + g64 * cutlass.Int64(2), sh_u16)

                r0 = x0 - hx0
                r1 = x1 - hx1
                r2 = x2 - hx2
                r3 = x3 - hx3
                rmax_loc = max_f32(max_f32(abs_f32(r0), abs_f32(r1)), max_f32(abs_f32(r2), abs_f32(r3)))
                rmax = group8_max_f32(rmax_loc)
                raw_sl = clamp_f32(
                    div_rn_f32(rmax, cutlass.Float32(constants.RESIDUAL_PAIR_INT8_QMAX)),
                    constants.RESIDUAL_PAIR_SCALE_FLOOR_LO,
                    constants.RESIDUAL_PAIR_FP16_MAX,
                )
                sl_u16 = f32_to_f16_u16(raw_sl)
                s_lo = f16_u16_to_f32(sl_u16)
                lo_pos = s_lo > cutlass.Float32(0.0)
                safe_sl = s_lo if lo_pos else cutlass.Float32(1.0)
                q0 = cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                q1 = cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                q2 = cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                q3 = cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                if lo_pos:
                    q8max = cutlass.Float32(constants.RESIDUAL_PAIR_INT8_QMAX)
                    j0 = f32_to_s32_rni(clamp_f32(div_rn_f32(r0, safe_sl), -q8max, q8max))
                    j1 = f32_to_s32_rni(clamp_f32(div_rn_f32(r1, safe_sl), -q8max, q8max))
                    j2 = f32_to_s32_rni(clamp_f32(div_rn_f32(r2, safe_sl), -q8max, q8max))
                    j3 = f32_to_s32_rni(clamp_f32(div_rn_f32(r3, safe_sl), -q8max, q8max))
                    if j0 < -127:
                        j0 = cutlass.Int32(-127)
                    if j0 > 127:
                        j0 = cutlass.Int32(127)
                    if j1 < -127:
                        j1 = cutlass.Int32(-127)
                    if j1 > 127:
                        j1 = cutlass.Int32(127)
                    if j2 < -127:
                        j2 = cutlass.Int32(-127)
                    if j2 > 127:
                        j2 = cutlass.Int32(127)
                    if j3 < -127:
                        j3 = cutlass.Int32(-127)
                    if j3 > 127:
                        j3 = cutlass.Int32(127)
                    q0 = j0 + cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                    q1 = j1 + cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                    q2 = j2 + cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                    q3 = j3 + cutlass.Int32(constants.RESIDUAL_PAIR_INT8_BIAS)
                word_lo = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
                st_global_b32(pair_lo + g64 * cutlass.Int64(32) + sub64 * cutlass.Int64(4), word_lo)
                if sub == 0:
                    st_global_u16(pair_lo + cutlass.Int64(128) + g64 * cutlass.Int64(2), sl_u16)


class _UnpackResidualPairKernel:
    """Unpack hi (+ optional lo) pair grids -> contiguous ``[D0, D1, 128]`` BF16."""

    def __init__(self, *, is_mxfp8: bool, has_lo: bool) -> None:
        self.is_mxfp8 = is_mxfp8
        self.has_lo = has_lo

    @cute.jit
    def __call__(
        self,
        hi_ptr: cutlass.Int64,
        lo_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        sh0: cutlass.Int64,
        sh1: cutlass.Int64,
        sl0: cutlass.Int64,
        sl1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        d1: cutlass.Int64,
        m_pairs: cutlass.Int64,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hi_ptr, lo_ptr, out_ptr, sh0, sh1, sl0, sl1, so0, so1, d1, m_pairs
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS_PER_CTA, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        hi_ptr: cutlass.Int64,
        lo_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        sh0: cutlass.Int64,
        sh1: cutlass.Int64,
        sl0: cutlass.Int64,
        sl1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        d1: cutlass.Int64,
        m_pairs: cutlass.Int64,
    ):
        pid_x, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx >> 5
        lane = tidx & 31
        pair_idx = cutlass.Int64(pid_x) * cutlass.Int64(_WARPS_PER_CTA) + cutlass.Int64(warp)
        if pair_idx < m_pairs:
            i0 = pair_idx // d1
            i1 = pair_idx - i0 * d1
            g = lane >> 3
            sub = lane & 7
            g64 = cutlass.Int64(g)
            sub64 = cutlass.Int64(sub)
            ch_byte = (g64 * cutlass.Int64(32) + sub64 * cutlass.Int64(4)) * cutlass.Int64(2)

            pair_hi = hi_ptr + i0 * sh0 + i1 * sh1
            pair_lo = lo_ptr + i0 * sl0 + i1 * sl1
            pair_out = out_ptr + i0 * so0 + i1 * so1

            if cutlass.const_expr(self.is_mxfp8):
                word = ld_global_b32(pair_hi + g64 * cutlass.Int64(32) + sub64 * cutlass.Int64(4))
                ue = ld_global_u8(pair_hi + cutlass.Int64(128) + g64)
                scale_hi = i32_as_f32(ue << 23)
                d0, d1f = unpack_e4m3x2_f32(word & 0xFFFF)
                d2, d3 = unpack_e4m3x2_f32((word >> 16) & 0xFFFF)
                r0 = d0 * scale_hi
                r1 = d1f * scale_hi
                r2 = d2 * scale_hi
                r3 = d3 * scale_hi
                if cutlass.const_expr(self.has_lo):
                    lo_u16 = ld_global_u16(pair_lo + g64 * cutlass.Int64(16) + sub64 * cutlass.Int64(2))
                    s_lo = f16_u16_to_f32(ld_global_u16(pair_lo + cutlass.Int64(64) + g64 * cutlass.Int64(2)))
                    b0 = lo_u16 & 0xFF
                    b1 = (lo_u16 >> 8) & 0xFF
                    r0 = r0 + s32_to_f32((b0 & 15) - 7) * s_lo
                    r1 = r1 + s32_to_f32(((b0 >> 4) & 15) - 7) * s_lo
                    r2 = r2 + s32_to_f32((b1 & 15) - 7) * s_lo
                    r3 = r3 + s32_to_f32(((b1 >> 4) & 15) - 7) * s_lo
            else:
                hi_u16 = ld_global_u16(pair_hi + g64 * cutlass.Int64(16) + sub64 * cutlass.Int64(2))
                s_hi = f16_u16_to_f32(ld_global_u16(pair_hi + cutlass.Int64(64) + g64 * cutlass.Int64(2)))
                b0 = hi_u16 & 0xFF
                b1 = (hi_u16 >> 8) & 0xFF
                r0 = s32_to_f32((b0 & 15) - 7) * s_hi
                r1 = s32_to_f32(((b0 >> 4) & 15) - 7) * s_hi
                r2 = s32_to_f32((b1 & 15) - 7) * s_hi
                r3 = s32_to_f32(((b1 >> 4) & 15) - 7) * s_hi
                if cutlass.const_expr(self.has_lo):
                    word_lo = ld_global_b32(pair_lo + g64 * cutlass.Int64(32) + sub64 * cutlass.Int64(4))
                    s_lo = f16_u16_to_f32(ld_global_u16(pair_lo + cutlass.Int64(128) + g64 * cutlass.Int64(2)))
                    r0 = r0 + s32_to_f32((word_lo & 0xFF) - 128) * s_lo
                    r1 = r1 + s32_to_f32(((word_lo >> 8) & 0xFF) - 128) * s_lo
                    r2 = r2 + s32_to_f32(((word_lo >> 16) & 0xFF) - 128) * s_lo
                    r3 = r3 + s32_to_f32(((word_lo >> 24) & 0xFF) - 128) * s_lo

            out0 = pack_bf16x2_f32(r0, r1)
            out1 = pack_bf16x2_f32(r2, r3)
            st_global_v2_b32(pair_out + ch_byte, out0, out1)


def pack_residual_pair_band_cute(
    band,
    z_hi_slice,
    z_lo_band,
    *,
    fmt: str,
    delta_band=None,
) -> None:
    """Launch CuTe kernel packing ``band`` (+ optional ``delta_band``) into ``z_hi_slice`` and ``z_lo_band``."""
    d0, d1, _ = band.shape
    m = d0 * d1
    is_mxfp8 = fmt == "mxfp8_i4lo"
    has_delta = delta_band is not None
    delta = delta_band if has_delta else band
    key = ("pack", is_mxfp8, has_delta)
    stream = current_cu_stream(band.device)
    grid_x = ceil_div(m, _WARPS_PER_CTA)
    args = (
        cutlass.Int64(band.data_ptr()),
        cutlass.Int64(delta.data_ptr()),
        cutlass.Int64(z_hi_slice.data_ptr()),
        cutlass.Int64(z_lo_band.data_ptr()),
        cutlass.Int64(band.stride(0) * band.element_size()),
        cutlass.Int64(band.stride(1) * band.element_size()),
        cutlass.Int64(delta.stride(0) * delta.element_size()),
        cutlass.Int64(delta.stride(1) * delta.element_size()),
        cutlass.Int64(z_hi_slice.stride(0)),
        cutlass.Int64(z_hi_slice.stride(1)),
        cutlass.Int64(z_lo_band.stride(0)),
        cutlass.Int64(z_lo_band.stride(1)),
        cutlass.Int64(d1),
        cutlass.Int64(m),
        cutlass.Int32(grid_x),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_RP,
        key,
        lambda: _PackResidualPairKernel(is_mxfp8=is_mxfp8, has_delta=has_delta),
        *args,
    )
    compiled(*args)


def unpack_residual_pair_band_cute(
    z_hi_slice,
    z_lo_band,
    *,
    out,
    fmt: str,
):
    """Launch CuTe kernel unpacking ``z_hi_slice`` (+ optional ``z_lo_band``) into ``out``."""
    d0, d1, _ = out.shape
    m = d0 * d1
    is_mxfp8 = fmt == "mxfp8_i4lo"
    has_lo = z_lo_band is not None
    lo = z_lo_band if has_lo else z_hi_slice
    key = ("unpack", is_mxfp8, has_lo)
    stream = current_cu_stream(out.device)
    grid_x = ceil_div(m, _WARPS_PER_CTA)
    args = (
        cutlass.Int64(z_hi_slice.data_ptr()),
        cutlass.Int64(lo.data_ptr()),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int64(z_hi_slice.stride(0)),
        cutlass.Int64(z_hi_slice.stride(1)),
        cutlass.Int64(lo.stride(0)),
        cutlass.Int64(lo.stride(1)),
        cutlass.Int64(out.stride(0) * out.element_size()),
        cutlass.Int64(out.stride(1) * out.element_size()),
        cutlass.Int64(d1),
        cutlass.Int64(m),
        cutlass.Int32(grid_x),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_RP,
        key,
        lambda: _UnpackResidualPairKernel(is_mxfp8=is_mxfp8, has_lo=has_lo),
        *args,
    )
    compiled(*args)
    return out
