"""Pure CUTLASS CuTe DSL fused linear kernels (SM90+ / Blackwell SM120).

Drop-in parity with ``src/kernels/_linear_triton.py``:
- ``ln_linear(x, scale, offset, weight, bias, out, eps, fast_variance)`` where ``x`` and ``out``
  are 3D ``[A, B, *]``, ``weight`` is ``[C, Nout]``, and rows use 2-level ``(outer, inner)`` offsets.
- ``gated_projection(o, gate, weight, residual, out)`` where ``o`` and ``gate`` are 2D ``[M, K]``,
  ``residual`` and ``out`` are 3D ``[A, B, Nout]`` (``A * B == M``), updating strided bands in-place
  without copying.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch

from src.kernels import constants
from src.kernels._cute_common import DTYPE_FP32, ceil_div, dtype_code, launch_compiled, raw_cuda_stream
from src.kernels._cute_dsl_primitives import (
    cp_async_cg_16_pred,
    cp_async_commit,
    cp_async_wait_group_0,
    div_rn_f32,
    group16_sum_f32,
    i32_as_f32,
    ld_elem_f32,
    ld_global_f32,
    ld_global_v2_b32,
    ld_global_v4_b32,
    ld_shared_f32,
    ld_shared_half_as_f32,
    ld_shared_i64,
    ld_shared_v4_b32,
    ldmatrix_m8n8_x4_b16,
    ldmatrix_m8n8_x4_trans_b16,
    max_f32,
    mma_m16n8k16_f32,
    pack_halfx2_f32,
    round_to_dtype_f32,
    sigmoid_approx_f32,
    sigmoid_f32,
    smem_ptr_u32,
    sqrt_rn_f32,
    st_elem_f32,
    st_global_b32,
    st_global_v4_b32,
    st_shared_b32,
    st_shared_f32,
    st_shared_half_from_f32,
    st_shared_i64,
    st_shared_v2_b32,
    st_shared_v4_b32,
    unpack_halfx2_f32,
    warp_sum_f32,
)

_COMPILED_LIN: dict = {}
_WARPS_32 = 4
_THREADS_32 = _WARPS_32 * 32
_WARPS_16 = 8
_THREADS_16 = _WARPS_16 * 32
_WARPS_SMALL_N16 = 4
_THREADS_SMALL_N16 = _WARPS_SMALL_N16 * 32

# 16-bit MMA tile (BF16 / FP16): BM=64, BN=64, BK=32, 8 warps (4x2), swizzled SMEM + ldmatrix + cp.async
_BM_16 = 64
_BN_16 = 64
_BK_16 = 32
_LN_HDR_WORDS_16 = 384  # sXPtr[64](512B) + sOPtr[64](512B) + sMean[64](256B) + sRstd[64](256B) = 1536 B
_SX_SLAB_WORDS_16 = 1024  # [64, 32] x 2B = 4096 B
_SW_STAGE_WORDS_16 = 1024  # [32, 64] x 2B = 4096 B
_WORDS_16_CACHED = _LN_HDR_WORDS_16 + 4 * _SX_SLAB_WORDS_16 + 2 * _SW_STAGE_WORDS_16  # 6528 words (26,112 B)
_WORDS_16_STREAM = _LN_HDR_WORDS_16 + _SX_SLAB_WORDS_16 + 2 * _SW_STAGE_WORDS_16  # 3456 words (13,824 B)
_LN_SMALLN16_HDR_WORDS = 256  # sXPtr[64](512B) + sOPtr[64](512B) = 1024 B
_SW_SMALLN16_SLAB_WORDS = 256  # [32, 16] x 2B = 1024 B
_WORDS_16_SMALLN16 = (
    _LN_SMALLN16_HDR_WORDS + 4 * _SX_SLAB_WORDS_16 + 4 * _SW_SMALLN16_SLAB_WORDS
)  # 5376 words (21,504 B)
_GP_HDR_WORDS_16 = 256  # sRPtr[64](512B) + sOPtr[64](512B) = 1024 B
_GP_WORDS_16_CACHED = _GP_HDR_WORDS_16 + 4 * _SX_SLAB_WORDS_16 + 2 * _SW_STAGE_WORDS_16  # 6400 words (25,600 B)
_GP_WORDS_16_STREAM = _GP_HDR_WORDS_16 + _SX_SLAB_WORDS_16 + 2 * _SW_STAGE_WORDS_16  # 3328 words (13,312 B)

# IEEE FP32 FMA tile: [32, 64, 16]
_BM_32 = 32
_BN_32 = 64
_BK_32 = 16
_SX_STRIDE_32 = 20  # 32 x 20 floats
_SW_STRIDE_32 = 68  # 16 x 68 floats (16B aligned rows)
_WORDS_STATS_32 = 64  # sMean[32] + sRstd[32]
_WORDS_32 = _WORDS_STATS_32 + _BM_32 * _SX_STRIDE_32 + _BK_32 * _SW_STRIDE_32  # 1792 words (7,168 B)


def _make_linear_smem(words: int):
    @cute.struct
    class _LinearSmem:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, words], 128]

    return _LinearSmem


@cute.jit
def _compute_ln_stats(
    x_ptr: cutlass.Int64,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    M: cutlass.Int32,
    inner64: cutlass.Int64,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    x_s0: cutlass.Int64,
    x_s1: cutlass.Int64,
    x_s2: cutlass.Int64,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    bm: int,
    in_dt: int,
    in_bytes: int,
    fast_variance: bool,
):
    # Phase 1: LayerNorm statistics (mean & rstd in FP32)
    rows_per_warp = bm // _WARPS_32
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    c_iters = (C + 31) // 32
    for rr in cutlass.range_constexpr(rows_per_warp):
        mr = warp * rows_per_warp + rr
        m = m0 + mr
        mean_val = cutlass.Float32(0.0)
        rstd_val = cutlass.Float32(0.0)
        if m < M:
            m64 = cutlass.Int64(m)
            outer = m64 // inner64
            inner = m64 - outer * inner64
            row_ptr = x_ptr + (outer * x_s0 + inner * x_s1) * cutlass.Int64(in_bytes)
            sum_x = cutlass.Float32(0.0)
            sum_xx = cutlass.Float32(0.0)
            for ct_m in cutlass.range(c_iters, unroll=1):
                c_m = ct_m * 32 + lane
                if c_m < C:
                    v_m = ld_elem_f32(row_ptr + cutlass.Int64(c_m) * x_s2 * cutlass.Int64(in_bytes), in_dt)
                    sum_x = sum_x + v_m
                    if cutlass.const_expr(fast_variance):
                        sum_xx = sum_xx + v_m * v_m
            mean_val = warp_sum_f32(sum_x) * inv_c
            if cutlass.const_expr(fast_variance):
                mean_xx = warp_sum_f32(sum_xx) * inv_c
                var = max_f32(mean_xx - mean_val * mean_val, cutlass.Float32(0.0))
            else:
                sum_sq = cutlass.Float32(0.0)
                for ct_v in cutlass.range(c_iters, unroll=1):
                    c_v = ct_v * 32 + lane
                    if c_v < C:
                        v_v = ld_elem_f32(
                            row_ptr + cutlass.Int64(c_v) * x_s2 * cutlass.Int64(in_bytes), in_dt
                        )
                        d_v = v_v - mean_val
                        sum_sq = sum_sq + d_v * d_v
                var = warp_sum_f32(sum_sq) * inv_c
            rstd_val = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var + eps))
        if lane == 0:
            st_shared_f32(smean_u32 + mr * 4, mean_val)
            st_shared_f32(srstd_u32 + mr * 4, rstd_val)

    cute.arch.sync_threads()


@cute.jit
def _compute_ln_stats_ptrs(
    sx_ptr_u32: cutlass.Int32,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    x_s2: cutlass.Int64,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    in_dt: int,
    fast_variance: bool,
    vec_x: bool,
):
    rows_per_warp = _BM_16 // _WARPS_16
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    for rr in cutlass.range_constexpr(rows_per_warp):
        mr = warp * rows_per_warp + rr
        m = m0 + mr
        mean_val = cutlass.Float32(0.0)
        rstd_val = cutlass.Float32(0.0)
        if m < M:
            row_ptr = ld_shared_i64(sx_ptr_u32 + mr * 8)
            sum_x = cutlass.Float32(0.0)
            sum_xx = cutlass.Float32(0.0)
            if cutlass.const_expr(vec_x):
                c_iters4 = (C + 127) // 128
                for ct_m4 in cutlass.range(c_iters4, unroll=1):
                    c_m4 = ct_m4 * 128 + lane * 4
                    if c_m4 < C:
                        w0, w1 = ld_global_v2_b32(row_ptr + cutlass.Int64(c_m4) * cutlass.Int64(2))
                        v0, v1 = unpack_halfx2_f32(w0, in_dt)
                        v2, v3 = unpack_halfx2_f32(w1, in_dt)
                        sum_x = sum_x + (v0 + v1 + v2 + v3)
                        if cutlass.const_expr(fast_variance):
                            sum_xx = sum_xx + (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
            else:
                c_iters = (C + 31) // 32
                for ct_m1 in cutlass.range(c_iters, unroll=1):
                    c_m1 = ct_m1 * 32 + lane
                    if c_m1 < C:
                        v_m = ld_elem_f32(row_ptr + cutlass.Int64(c_m1) * x_s2 * cutlass.Int64(2), in_dt)
                        sum_x = sum_x + v_m
                        if cutlass.const_expr(fast_variance):
                            sum_xx = sum_xx + v_m * v_m
            mean_val = warp_sum_f32(sum_x) * inv_c
            if cutlass.const_expr(fast_variance):
                mean_xx = warp_sum_f32(sum_xx) * inv_c
                var = max_f32(mean_xx - mean_val * mean_val, cutlass.Float32(0.0))
            else:
                sum_sq = cutlass.Float32(0.0)
                if cutlass.const_expr(vec_x):
                    c_iters4v = (C + 127) // 128
                    for ct_v4 in cutlass.range(c_iters4v, unroll=1):
                        c_v4 = ct_v4 * 128 + lane * 4
                        if c_v4 < C:
                            w0v, w1v = ld_global_v2_b32(row_ptr + cutlass.Int64(c_v4) * cutlass.Int64(2))
                            u0, u1 = unpack_halfx2_f32(w0v, in_dt)
                            u2, u3 = unpack_halfx2_f32(w1v, in_dt)
                            d0, d1, d2, d3 = u0 - mean_val, u1 - mean_val, u2 - mean_val, u3 - mean_val
                            sum_sq = sum_sq + (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
                else:
                    c_itersv = (C + 31) // 32
                    for ct_v1 in cutlass.range(c_itersv, unroll=1):
                        c_v1 = ct_v1 * 32 + lane
                        if c_v1 < C:
                            v_v = ld_elem_f32(row_ptr + cutlass.Int64(c_v1) * x_s2 * cutlass.Int64(2), in_dt)
                            d_v = v_v - mean_val
                            sum_sq = sum_sq + d_v * d_v
                var = warp_sum_f32(sum_sq) * inv_c
            rstd_val = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var + eps))
        if lane == 0:
            st_shared_f32(smean_u32 + mr * 4, mean_val)
            st_shared_f32(srstd_u32 + mr * 4, rstd_val)
    cute.arch.sync_threads()


@cute.jit
def _ln_fill_sx_cached_vec(
    sx_ptr_u32: cutlass.Int32,
    sx_u32: cutlass.Int32,
    scale_ptr: cutlass.Int64,
    offset_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    scale_s0: cutlass.Int64,
    offset_s0: cutlass.Int64,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    scale_dt: int,
    offset_dt: int,
    scale_bytes: int,
    offset_bytes: int,
    has_scale: bool,
    has_offset: bool,
    fast_variance: bool,
):
    c_base = lane * 4
    in_c = c_base < C
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    sc0 = cutlass.Float32(1.0)
    sc1 = cutlass.Float32(1.0)
    sc2 = cutlass.Float32(1.0)
    sc3 = cutlass.Float32(1.0)
    of0 = cutlass.Float32(0.0)
    of1 = cutlass.Float32(0.0)
    of2 = cutlass.Float32(0.0)
    of3 = cutlass.Float32(0.0)
    if in_c:
        if cutlass.const_expr(has_scale):
            sc0 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 0) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc1 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 1) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc2 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 2) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc3 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 3) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
        if cutlass.const_expr(has_offset):
            of0 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 0) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of1 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 1) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of2 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 2) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of3 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 3) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)

    slab = lane >> 3
    half_in_slab = lane & 7
    chk = half_in_slab >> 1
    sub_half = half_in_slab & 1
    c_byte_off = cutlass.Int64(c_base) * cutlass.Int64(2)

    for rr in cutlass.range_constexpr(8):
        mr = warp * 8 + rr
        m = m0 + mr
        swz_c = chk ^ ((mr >> 1) & 3)
        smem_addr = sx_u32 + slab * 4096 + mr * 64 + swz_c * 16 + sub_half * 8
        p01 = cutlass.Int32(0)
        p23 = cutlass.Int32(0)
        if m < M:
            x0 = cutlass.Float32(0.0)
            x1 = cutlass.Float32(0.0)
            x2 = cutlass.Float32(0.0)
            x3 = cutlass.Float32(0.0)
            if in_c:
                row_ptr = ld_shared_i64(sx_ptr_u32 + mr * 8)
                w0, w1 = ld_global_v2_b32(row_ptr + c_byte_off)
                x0, x1 = unpack_halfx2_f32(w0, in_dt)
                x2, x3 = unpack_halfx2_f32(w1, in_dt)
            mean_v = warp_sum_f32(x0 + x1 + x2 + x3) * inv_c
            var_v = cutlass.Float32(0.0)
            if cutlass.const_expr(fast_variance):
                var_v = max_f32(warp_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * inv_c - mean_v * mean_v, cutlass.Float32(0.0))
            else:
                d_sq = cutlass.Float32(0.0)
                if in_c:
                    d0, d1, d2, d3 = x0 - mean_v, x1 - mean_v, x2 - mean_v, x3 - mean_v
                    d_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                var_v = warp_sum_f32(d_sq) * inv_c
            rstd_v = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var_v + eps))
            if in_c:
                p01 = pack_halfx2_f32((x0 - mean_v) * rstd_v * sc0 + of0, (x1 - mean_v) * rstd_v * sc1 + of1, w_dt)
                p23 = pack_halfx2_f32((x2 - mean_v) * rstd_v * sc2 + of2, (x3 - mean_v) * rstd_v * sc3 + of3, w_dt)
        st_shared_v2_b32(smem_addr, p01, p23)
    cute.arch.sync_threads()


@cute.jit
def _ln_fill_sx_cached_v16(
    sx_ptr_u32: cutlass.Int32,
    sx_u32: cutlass.Int32,
    scale_ptr: cutlass.Int64,
    offset_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    scale_s0: cutlass.Int64,
    offset_s0: cutlass.Int64,
    m0: cutlass.Int32,
    tidx: cutlass.Int32,
    iters: int,
    row_step: int,
    in_dt: int,
    w_dt: int,
    scale_dt: int,
    offset_dt: int,
    scale_bytes: int,
    offset_bytes: int,
    has_scale: bool,
    has_offset: bool,
    fast_variance: bool,
):
    row_grp = tidx >> 4
    sub = tidx & 15
    c_base = sub * 8
    in_c = c_base < C
    slab = sub >> 2
    chk = sub & 3
    c_byte_off = cutlass.Int64(c_base) * cutlass.Int64(2)
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))

    sc0 = cutlass.Float32(1.0)
    sc1 = cutlass.Float32(1.0)
    sc2 = cutlass.Float32(1.0)
    sc3 = cutlass.Float32(1.0)
    sc4 = cutlass.Float32(1.0)
    sc5 = cutlass.Float32(1.0)
    sc6 = cutlass.Float32(1.0)
    sc7 = cutlass.Float32(1.0)
    of0 = cutlass.Float32(0.0)
    of1 = cutlass.Float32(0.0)
    of2 = cutlass.Float32(0.0)
    of3 = cutlass.Float32(0.0)
    of4 = cutlass.Float32(0.0)
    of5 = cutlass.Float32(0.0)
    of6 = cutlass.Float32(0.0)
    of7 = cutlass.Float32(0.0)
    if in_c:
        if cutlass.const_expr(has_scale):
            sc0 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 0) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc1 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 1) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc2 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 2) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc3 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 3) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc4 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 4) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc5 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 5) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc6 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 6) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc7 = ld_elem_f32(scale_ptr + cutlass.Int64(c_base + 7) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
        if cutlass.const_expr(has_offset):
            of0 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 0) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of1 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 1) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of2 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 2) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of3 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 3) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of4 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 4) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of5 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 5) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of6 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 6) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of7 = ld_elem_f32(offset_ptr + cutlass.Int64(c_base + 7) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)

    for rr in cutlass.range_constexpr(iters):
        mr = rr * row_step + row_grp
        in_m = m0 + mr < M
        swz_c = chk ^ ((mr >> 1) & 3)
        smem_addr = sx_u32 + slab * 4096 + mr * 64 + swz_c * 16
        x0 = cutlass.Float32(0.0)
        x1 = cutlass.Float32(0.0)
        x2 = cutlass.Float32(0.0)
        x3 = cutlass.Float32(0.0)
        x4 = cutlass.Float32(0.0)
        x5 = cutlass.Float32(0.0)
        x6 = cutlass.Float32(0.0)
        x7 = cutlass.Float32(0.0)
        p0 = cutlass.Int32(0)
        p1 = cutlass.Int32(0)
        p2 = cutlass.Int32(0)
        p3 = cutlass.Int32(0)
        if in_m and in_c:
            row_ptr = ld_shared_i64(sx_ptr_u32 + mr * 8)
            w0, w1, w2, w3 = ld_global_v4_b32(row_ptr + c_byte_off)
            x0, x1 = unpack_halfx2_f32(w0, in_dt)
            x2, x3 = unpack_halfx2_f32(w1, in_dt)
            x4, x5 = unpack_halfx2_f32(w2, in_dt)
            x6, x7 = unpack_halfx2_f32(w3, in_dt)

        # Unconditional warp-uniform participation keeps full-warp shfl.sync safe on odd M.
        mean_v = group16_sum_f32(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7) * inv_c
        var_v = cutlass.Float32(0.0)
        if cutlass.const_expr(fast_variance):
            sum_xx = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
            var_v = max_f32(group16_sum_f32(sum_xx) * inv_c - mean_v * mean_v, cutlass.Float32(0.0))
        else:
            d_sq = cutlass.Float32(0.0)
            if in_m and in_c:
                d0, d1, d2, d3 = x0 - mean_v, x1 - mean_v, x2 - mean_v, x3 - mean_v
                d4, d5, d6, d7 = x4 - mean_v, x5 - mean_v, x6 - mean_v, x7 - mean_v
                d_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7
            var_v = group16_sum_f32(d_sq) * inv_c
        rstd_v = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var_v + eps))
        if in_m and in_c:
            p0 = pack_halfx2_f32((x0 - mean_v) * rstd_v * sc0 + of0, (x1 - mean_v) * rstd_v * sc1 + of1, w_dt)
            p1 = pack_halfx2_f32((x2 - mean_v) * rstd_v * sc2 + of2, (x3 - mean_v) * rstd_v * sc3 + of3, w_dt)
            p2 = pack_halfx2_f32((x4 - mean_v) * rstd_v * sc4 + of4, (x5 - mean_v) * rstd_v * sc5 + of5, w_dt)
            p3 = pack_halfx2_f32((x6 - mean_v) * rstd_v * sc6 + of6, (x7 - mean_v) * rstd_v * sc7 + of7, w_dt)
        st_shared_v4_b32(smem_addr, p0, p1, p2, p3)
    cute.arch.sync_threads()


@cute.jit
def _ln_fill_sx_cached_v16_8w(
    sx_ptr_u32: cutlass.Int32,
    sx_u32: cutlass.Int32,
    scale_ptr: cutlass.Int64,
    offset_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    scale_s0: cutlass.Int64,
    offset_s0: cutlass.Int64,
    m0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    scale_dt: int,
    offset_dt: int,
    scale_bytes: int,
    offset_bytes: int,
    has_scale: bool,
    has_offset: bool,
    fast_variance: bool,
):
    _ln_fill_sx_cached_v16(
        sx_ptr_u32, sx_u32, scale_ptr, offset_ptr, M, C, eps, scale_s0, offset_s0,
        m0, tidx, 4, 16, in_dt, w_dt, scale_dt, offset_dt,
        scale_bytes, offset_bytes, has_scale, has_offset, fast_variance,
    )


@cute.jit
def _ln_fill_sx_cached_v16_4w(
    sx_ptr_u32: cutlass.Int32,
    sx_u32: cutlass.Int32,
    scale_ptr: cutlass.Int64,
    offset_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    scale_s0: cutlass.Int64,
    offset_s0: cutlass.Int64,
    m0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    scale_dt: int,
    offset_dt: int,
    scale_bytes: int,
    offset_bytes: int,
    has_scale: bool,
    has_offset: bool,
    fast_variance: bool,
):
    _ln_fill_sx_cached_v16(
        sx_ptr_u32, sx_u32, scale_ptr, offset_ptr, M, C, eps, scale_s0, offset_s0,
        m0, tidx, 8, 8, in_dt, w_dt, scale_dt, offset_dt,
        scale_bytes, offset_bytes, has_scale, has_offset, fast_variance,
    )


@cute.jit
def _ln_fill_sx_slab_scalar(
    sx_ptr_u32: cutlass.Int32,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    sx_slab_u32: cutlass.Int32,
    scale_ptr: cutlass.Int64,
    offset_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    x_s2: cutlass.Int64,
    scale_s0: cutlass.Int64,
    offset_s0: cutlass.Int64,
    m0: cutlass.Int32,
    c0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    scale_dt: int,
    offset_dt: int,
    scale_bytes: int,
    offset_bytes: int,
    has_scale: bool,
    has_offset: bool,
):
    for it_x in cutlass.range_constexpr(8):
        flat_x = tidx + it_x * _THREADS_16
        mr_x = flat_x >> 5
        mk_x = flat_x & 31
        m16 = m0 + mr_x
        cx16 = c0 + mk_x
        val16 = cutlass.Float32(0.0)
        if m16 < M and cx16 < C:
            row_ptr = ld_shared_i64(sx_ptr_u32 + mr_x * 8)
            vx16 = ld_elem_f32(row_ptr + cutlass.Int64(cx16) * x_s2 * cutlass.Int64(2), in_dt)
            mean_r16 = ld_shared_f32(smean_u32 + mr_x * 4)
            rstd_r16 = ld_shared_f32(srstd_u32 + mr_x * 4)
            vn16 = (vx16 - mean_r16) * rstd_r16
            if cutlass.const_expr(has_scale):
                vn16 = vn16 * ld_elem_f32(scale_ptr + cutlass.Int64(cx16) * scale_s0 * cutlass.Int64(scale_bytes), scale_dt)
            if cutlass.const_expr(has_offset):
                vn16 = vn16 + ld_elem_f32(offset_ptr + cutlass.Int64(cx16) * offset_s0 * cutlass.Int64(offset_bytes), offset_dt)
            val16 = vn16
        swz_c = (mk_x >> 3) ^ ((mr_x >> 1) & 3)
        st_shared_half_from_f32(sx_slab_u32 + mr_x * 64 + swz_c * 16 + (mk_x & 7) * 2, val16, w_dt)


@cute.jit
def _ln_load_w_async(
    w_ptr: cutlass.Int64,
    sw_stage_u32: cutlass.Int32,
    c0: cutlass.Int32,
    n0: cutlass.Int32,
    C: cutlass.Int32,
    N: cutlass.Int32,
    w_s0: cutlass.Int64,
    tidx: cutlass.Int32,
):
    k_loc = tidx >> 3
    n_chunk = tidx & 7
    swz_c = n_chunk ^ (k_loc & 7)
    smem_addr = sw_stage_u32 + (k_loc * 8 + swz_c) * 16
    ck = c0 + k_loc
    cn = n0 + n_chunk * 8
    in_bounds = (ck < C) and (cn < N)
    safe_ck = cutlass.Int64(ck) if in_bounds else cutlass.Int64(0)
    safe_cn = cutlass.Int64(cn) if in_bounds else cutlass.Int64(0)
    valid_i32 = cutlass.Int32(1) if in_bounds else cutlass.Int32(0)
    cp_async_cg_16_pred(smem_addr, w_ptr + (safe_ck * w_s0 + safe_cn) * cutlass.Int64(2), valid_i32)


@cute.jit
def _ln_load_w_scalar(
    w_ptr: cutlass.Int64,
    sw_stage_u32: cutlass.Int32,
    c0: cutlass.Int32,
    n0: cutlass.Int32,
    C: cutlass.Int32,
    N: cutlass.Int32,
    w_s0: cutlass.Int64,
    w_s1: cutlass.Int64,
    w_dt: int,
    w_bytes: int,
    tidx: cutlass.Int32,
):
    for it_w in cutlass.range_constexpr(8):
        flat_w = tidx + it_w * _THREADS_16
        nk = flat_w >> 6
        nc = flat_w & 63
        cw = c0 + nk
        nw = n0 + nc
        wv = cutlass.Float32(0.0)
        if cw < C and nw < N:
            wv = ld_elem_f32(w_ptr + (cutlass.Int64(cw) * w_s0 + cutlass.Int64(nw) * w_s1) * cutlass.Int64(w_bytes), w_dt)
        swz_c = (nc >> 3) ^ (nk & 7)
        st_shared_half_from_f32(sw_stage_u32 + (nk * 8 + swz_c) * 16 + (nc & 7) * 2, wv, w_dt)


@cute.jit
def _ln_mma_k32(
    sx_slab_u32: cutlass.Int32,
    sw_stage_u32: cutlass.Int32,
    acc: cute.Tensor,
    warp_r: cutlass.Int32,
    warp_c: cutlass.Int32,
    lane: cutlass.Int32,
    w_dt: int,
):
    bk_sub = lane & 15
    lane_hi = lane >> 4
    n_chunk_base = warp_c * 4 + lane_hi
    ar_loc = warp_r * 16 + bk_sub
    for ks in cutlass.range_constexpr(2):
        bk0 = ks * 16 + bk_sub
        bk_swz = bk0 & 7
        b00, b01, b10, b11 = ldmatrix_m8n8_x4_trans_b16(
            sw_stage_u32 + (bk0 * 8 + (n_chunk_base ^ bk_swz)) * 16
        )
        b20, b21, b30, b31 = ldmatrix_m8n8_x4_trans_b16(
            sw_stage_u32 + (bk0 * 8 + ((n_chunk_base + 2) ^ bk_swz)) * 16
        )
        k_chunk = ks * 2 + lane_hi
        a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
            sx_slab_u32 + (ar_loc * 4 + (k_chunk ^ ((ar_loc >> 1) & 3))) * 16
        )
        d0, d1, d2, d3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, b00, b01, acc[0], acc[1], acc[2], acc[3])
        acc[0], acc[1], acc[2], acc[3] = d0, d1, d2, d3
        d0, d1, d2, d3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, b10, b11, acc[4], acc[5], acc[6], acc[7])
        acc[4], acc[5], acc[6], acc[7] = d0, d1, d2, d3
        d0, d1, d2, d3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, b20, b21, acc[8], acc[9], acc[10], acc[11])
        acc[8], acc[9], acc[10], acc[11] = d0, d1, d2, d3
        d0, d1, d2, d3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, b30, b31, acc[12], acc[13], acc[14], acc[15])
        acc[12], acc[13], acc[14], acc[15] = d0, d1, d2, d3


@cute.jit
def _ln_store_tail8(
    row_out_ptr: cutlass.Int64,
    sw_b_u32: cutlass.Int32,
    g_col: cutlass.Int32,
    N: cutlass.Int32,
    o_s2: cutlass.Int64,
    out_dt: int,
    out_bytes: int,
):
    for j in cutlass.range_constexpr(8):
        col = g_col + j
        if col < N:
            val = ld_shared_half_as_f32(sw_b_u32 + j * 2, out_dt)
            st_elem_f32(row_out_ptr + cutlass.Int64(col) * o_s2 * cutlass.Int64(out_bytes), val, out_dt)


@cute.jit
def _gp_store_tail8(
    row_out_ptr: cutlass.Int64,
    row_res_ptr: cutlass.Int64,
    sw_b_u32: cutlass.Int32,
    g_col: cutlass.Int32,
    N: cutlass.Int32,
    r_s2: cutlass.Int64,
    out_s2: cutlass.Int64,
    res_dt: int,
    out_dt: int,
    res_bytes: int,
    out_bytes: int,
    has_residual: bool,
):
    for j in cutlass.range_constexpr(8):
        col = g_col + j
        if col < N:
            val = ld_shared_half_as_f32(sw_b_u32 + j * 2, out_dt)
            if cutlass.const_expr(has_residual):
                val = ld_elem_f32(row_res_ptr + cutlass.Int64(col) * r_s2 * cutlass.Int64(res_bytes), res_dt) + val
            st_elem_f32(row_out_ptr + cutlass.Int64(col) * out_s2 * cutlass.Int64(out_bytes), val, out_dt)


class _LnLinearKernel:
    """LayerNorm + Linear ``out = LN(x) @ weight + bias`` with 2-level ``[A, B, *]`` addressing."""

    def __init__(
        self,
        in_dt: int,
        w_dt: int,
        out_dt: int,
        scale_dt: int,
        offset_dt: int,
        bias_dt: int,
        has_scale: bool,
        has_offset: bool,
        has_bias: bool,
        fast_variance: bool,
        cached: bool = True,
        vec_x: bool = False,
        vec_x16: bool = False,
        vec_w: bool = False,
        vec_out16: bool = False,
        vec_out_t16: bool = False,
    ):
        self.in_dt = int(in_dt)
        self.w_dt = int(w_dt)
        self.out_dt = int(out_dt)
        self.scale_dt = int(scale_dt)
        self.offset_dt = int(offset_dt)
        self.bias_dt = int(bias_dt)
        self.has_scale = bool(has_scale)
        self.has_offset = bool(has_offset)
        self.has_bias = bool(has_bias)
        self.fast_variance = bool(fast_variance)
        self.cached = bool(cached)
        self.vec_x = bool(vec_x)
        self.vec_x16 = bool(vec_x16)
        self.vec_w = bool(vec_w)
        self.vec_out16 = bool(vec_out16)
        self.vec_out_t16 = bool(vec_out_t16)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        self.words = _WORDS_32 if self.is_fp32 else (_WORDS_16_CACHED if self.cached else _WORDS_16_STREAM)
        self.in_bytes = 4 if self.in_dt == DTYPE_FP32 else 2
        self.w_bytes = 4 if self.w_dt == DTYPE_FP32 else 2
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.scale_bytes = 4 if self.scale_dt == DTYPE_FP32 else 2
        self.offset_bytes = 4 if self.offset_dt == DTYPE_FP32 else 2
        self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2
        self.storage = None

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        N: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        scale_s0: cutlass.Int64,
        offset_s0: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        bias_s0: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_n: cutlass.Int32,
        split_n_blocks: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_linear_smem(self.words)
        if cutlass.const_expr(self.is_fp32):
            self.kernel_fp32(
                x_ptr,
                scale_ptr,
                offset_ptr,
                w_ptr,
                bias_ptr,
                out_ptr,
                M,
                INNER,
                C,
                N,
                eps,
                x_s0,
                x_s1,
                x_s2,
                scale_s0,
                offset_s0,
                w_s0,
                w_s1,
                bias_s0,
                o_s0,
                o_s1,
                o_s2,
                num_n,
            ).launch(grid=[grid_x, 1, 1], block=[_THREADS_32, 1, 1], stream=stream)
        else:
            self.kernel_fp16(
                x_ptr,
                scale_ptr,
                offset_ptr,
                w_ptr,
                bias_ptr,
                out_ptr,
                M,
                INNER,
                C,
                N,
                eps,
                x_s0,
                x_s1,
                x_s2,
                scale_s0,
                offset_s0,
                w_s0,
                w_s1,
                bias_s0,
                o_s0,
                o_s1,
                o_s2,
                num_n,
                split_n_blocks,
            ).launch(grid=[grid_x, 1, 1], block=[_THREADS_16, 1, 1], stream=stream)

    @cute.kernel
    def kernel_fp32(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        N: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        scale_s0: cutlass.Int64,
        offset_s0: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        bias_s0: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        pid_m = pid // num_n
        pid_n = pid % num_n
        m0 = pid_m * self.bm
        n0 = pid_n * self.bn

        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        smean_u32 = smem_u32
        srstd_u32 = smem_u32 + self.bm * 4
        sx_u32 = smem_u32 + self.bm * 8
        sw_u32 = sx_u32 + (self.bm * _SX_STRIDE_32) * 4

        _compute_ln_stats(
            x_ptr, smean_u32, srstd_u32, M, inner64, C, eps, x_s0, x_s1, x_s2, m0, warp, lane,
            self.bm, self.in_dt, self.in_bytes, self.fast_variance,
        )

        c_tiles = (C + self.bk - 1) // self.bk
        fp32_warp_r = warp // 2
        fp32_warp_c = warp & 1
        fp32_tr = lane >> 3
        fp32_tc = lane & 7
        fp32_col_loc = fp32_warp_c * 32 + fp32_tc * 4
        acc32 = cute.make_rmem_tensor((16,), cutlass.Float32)
        acc32.fill(0.0)
        for c_blk32 in cutlass.range(c_tiles, unroll=1):
            c0_32 = c_blk32 * _BK_32
            for it_x in cutlass.range_constexpr(4):
                flat_x = tidx + it_x * _THREADS_32
                mr_x = flat_x // _BK_32
                mk_x = flat_x % _BK_32
                m32 = m0 + mr_x
                cx32 = c0_32 + mk_x
                val32 = cutlass.Float32(0.0)
                if m32 < M and cx32 < C:
                    m64_x = cutlass.Int64(m32)
                    outer_x = m64_x // inner64
                    inner_x = m64_x - outer_x * inner64
                    vx32 = ld_global_f32(
                        x_ptr + (outer_x * x_s0 + inner_x * x_s1 + cutlass.Int64(cx32) * x_s2) * cutlass.Int64(4)
                    )
                    mean_r32 = ld_shared_f32(smean_u32 + mr_x * 4)
                    rstd_r32 = ld_shared_f32(srstd_u32 + mr_x * 4)
                    vn32 = (vx32 - mean_r32) * rstd_r32
                    if cutlass.const_expr(self.has_scale):
                        sc32 = ld_elem_f32(
                            scale_ptr + cutlass.Int64(cx32) * scale_s0 * cutlass.Int64(self.scale_bytes),
                            self.scale_dt,
                        )
                        vn32 = vn32 * sc32
                    if cutlass.const_expr(self.has_offset):
                        of32 = ld_elem_f32(
                            offset_ptr + cutlass.Int64(cx32) * offset_s0 * cutlass.Int64(self.offset_bytes),
                            self.offset_dt,
                        )
                        vn32 = vn32 + of32
                    val32 = vn32
                st_shared_f32(sx_u32 + (mr_x * _SX_STRIDE_32 + mk_x) * 4, val32)

            for it_w in cutlass.range_constexpr(8):
                flat_w = tidx + it_w * _THREADS_32
                nk_w = flat_w // _BN_32
                nc_w = flat_w % _BN_32
                cw32 = c0_32 + nk_w
                nw32 = n0 + nc_w
                wv32 = cutlass.Float32(0.0)
                if cw32 < C and nw32 < N:
                    wv32 = ld_elem_f32(
                        w_ptr + (cutlass.Int64(cw32) * w_s0 + cutlass.Int64(nw32) * w_s1) * cutlass.Int64(self.w_bytes),
                        self.w_dt,
                    )
                st_shared_f32(sw_u32 + (nk_w * _SW_STRIDE_32 + nc_w) * 4, wv32)

            cute.arch.sync_threads()

            for kk in cutlass.range_constexpr(_BK_32):
                w0_i, w1_i, w2_i, w3_i = ld_shared_v4_b32(sw_u32 + (kk * _SW_STRIDE_32 + fp32_col_loc) * 4)
                b0 = i32_as_f32(w0_i)
                b1 = i32_as_f32(w1_i)
                b2 = i32_as_f32(w2_i)
                b3 = i32_as_f32(w3_i)
                for k_rr in cutlass.range_constexpr(4):
                    mr_k = fp32_warp_r * 16 + k_rr * 4 + fp32_tr
                    a = ld_shared_f32(sx_u32 + (mr_k * _SX_STRIDE_32 + kk) * 4)
                    k_base = k_rr * 4
                    acc32[k_base + 0] = acc32[k_base + 0] + a * b0
                    acc32[k_base + 1] = acc32[k_base + 1] + a * b1
                    acc32[k_base + 2] = acc32[k_base + 2] + a * b2
                    acc32[k_base + 3] = acc32[k_base + 3] + a * b3

            cute.arch.sync_threads()

        ep32_col_base = n0 + fp32_col_loc
        for ep_rr in cutlass.range_constexpr(4):
            ep_m = m0 + fp32_warp_r * 16 + ep_rr * 4 + fp32_tr
            if ep_m < M:
                ep_m64 = cutlass.Int64(ep_m)
                ep_outer = ep_m64 // inner64
                ep_inner = ep_m64 - ep_outer * inner64
                ep_row_ptr = out_ptr + (ep_outer * o_s0 + ep_inner * o_s1) * cutlass.Int64(self.out_bytes)
                ep_base = ep_rr * 4
                for ep_coff in cutlass.range_constexpr(4):
                    ep_col = ep32_col_base + ep_coff
                    if ep_col < N:
                        ep_val = round_to_dtype_f32(acc32[ep_base + ep_coff], self.out_dt)
                        if cutlass.const_expr(self.has_bias):
                            bv = ld_elem_f32(
                                bias_ptr + cutlass.Int64(ep_col) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                self.bias_dt,
                            )
                            ep_val = ep_val + bv
                        st_elem_f32(
                            ep_row_ptr + cutlass.Int64(ep_col) * o_s2 * cutlass.Int64(self.out_bytes),
                            ep_val,
                            self.out_dt,
                        )

    @cute.kernel
    def kernel_fp16(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        N: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        scale_s0: cutlass.Int64,
        offset_s0: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        bias_s0: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_n: cutlass.Int32,
        split_n_blocks: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        pid_m = pid // split_n_blocks
        pid_n = pid - pid_m * split_n_blocks
        m0 = pid_m * _BM_16
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sx_ptr_u32 = smem_u32
        so_ptr_u32 = smem_u32 + 512
        smean_u32 = smem_u32 + 1024
        srstd_u32 = smem_u32 + 1280
        sx_u32 = smem_u32 + _LN_HDR_WORDS_16 * 4
        sw_slabs = 4 if cutlass.const_expr(self.cached) else 1
        sw0_u32 = sx_u32 + sw_slabs * _SX_SLAB_WORDS_16 * 4

        # Phase 0: precompute [64] 2-level row pointers once per CTA (zero 64-bit div in inner loops)
        if tidx < _BM_16:
            m_row = m0 + tidx
            xr_p = cutlass.Int64(0)
            or_p = cutlass.Int64(0)
            if m_row < M:
                mr64 = cutlass.Int64(m_row)
                outer_r = mr64 // inner64
                inner_r = mr64 - outer_r * inner64
                xr_p = x_ptr + (outer_r * x_s0 + inner_r * x_s1) * cutlass.Int64(2)
                or_p = out_ptr + (outer_r * o_s0 + inner_r * o_s1) * cutlass.Int64(self.out_bytes)
            st_shared_i64(sx_ptr_u32 + tidx * 8, xr_p)
            st_shared_i64(so_ptr_u32 + tidx * 8, or_p)
        cute.arch.sync_threads()

        # Phase 1: compute LayerNorm once per CTA (+ populate swizzled sX when C <= 128)
        c_tiles = (C + _BK_16 - 1) // _BK_16
        if cutlass.const_expr(self.cached and self.vec_x16):
            _ln_fill_sx_cached_v16_8w(
                sx_ptr_u32, sx_u32, scale_ptr, offset_ptr, M, C, eps, scale_s0, offset_s0,
                m0, tidx, self.in_dt, self.w_dt, self.scale_dt, self.offset_dt,
                self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset, self.fast_variance,
            )
        elif cutlass.const_expr(self.cached and self.vec_x):
            _ln_fill_sx_cached_vec(
                sx_ptr_u32, sx_u32, scale_ptr, offset_ptr, M, C, eps, scale_s0, offset_s0,
                m0, warp, lane, self.in_dt, self.w_dt, self.scale_dt, self.offset_dt,
                self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset, self.fast_variance,
            )
        else:
            _compute_ln_stats_ptrs(
                sx_ptr_u32, smean_u32, srstd_u32, M, C, eps, x_s2, m0, warp, lane,
                self.in_dt, self.fast_variance, self.vec_x,
            )
            if cutlass.const_expr(self.cached):
                for sc_blk in cutlass.range(c_tiles, unroll=1):
                    _ln_fill_sx_slab_scalar(
                        sx_ptr_u32, smean_u32, srstd_u32, sx_u32 + sc_blk * _SX_SLAB_WORDS_16 * 4,
                        scale_ptr, offset_ptr, M, C, x_s2, scale_s0, offset_s0,
                        m0, sc_blk * _BK_16, tidx, self.in_dt, self.w_dt, self.scale_dt, self.offset_dt,
                        self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset,
                    )
                cute.arch.sync_threads()

        h16_warp_r = warp >> 1
        h16_warp_c = warp & 1
        h16_gid = lane >> 2
        h16_tid = lane & 3

        # Phase 2+3: loop over output blocks nb reusing cached LN stats / sX
        nb_begin = cutlass.Int32(0) if split_n_blocks == 1 else pid_n
        nb_count = num_n if split_n_blocks == 1 else cutlass.Int32(1)
        for nb_i in cutlass.range(nb_count, unroll=1):
            nb = nb_begin + nb_i
            n0 = nb * _BN_16
            acc16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc16.fill(0.0)

            if cutlass.const_expr(self.cached and self.vec_w):
                _ln_load_w_async(w_ptr, sw0_u32, 0, n0, C, N, w_s0, tidx)
                cp_async_commit()
                for c_blk16 in cutlass.range(c_tiles, unroll=1):
                    cur_st = c_blk16 & 1
                    nxt_st = cur_st ^ 1
                    sw_cur = sw0_u32 + cur_st * (_SW_STAGE_WORDS_16 * 4)
                    sw_nxt = sw0_u32 + nxt_st * (_SW_STAGE_WORDS_16 * 4)
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    if c_blk16 + 1 < c_tiles:
                        _ln_load_w_async(w_ptr, sw_nxt, (c_blk16 + 1) * _BK_16, n0, C, N, w_s0, tidx)
                        cp_async_commit()
                    if n0 + h16_warp_c * 32 < N:
                        _ln_mma_k32(sx_u32 + c_blk16 * _SX_SLAB_WORDS_16 * 4, sw_cur, acc16, h16_warp_r, h16_warp_c, lane, self.w_dt)
            else:
                for c_blk16 in cutlass.range(c_tiles, unroll=1):
                    c0_16 = c_blk16 * _BK_16
                    if cutlass.const_expr(not self.cached):
                        _ln_fill_sx_slab_scalar(
                            sx_ptr_u32, smean_u32, srstd_u32, sx_u32,
                            scale_ptr, offset_ptr, M, C, x_s2, scale_s0, offset_s0,
                            m0, c0_16, tidx, self.in_dt, self.w_dt, self.scale_dt, self.offset_dt,
                            self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset,
                        )
                    if cutlass.const_expr(self.vec_w):
                        _ln_load_w_async(w_ptr, sw0_u32, c0_16, n0, C, N, w_s0, tidx)
                        cp_async_commit()
                        cp_async_wait_group_0()
                    else:
                        _ln_load_w_scalar(w_ptr, sw0_u32, c0_16, n0, C, N, w_s0, w_s1, self.w_dt, self.w_bytes, tidx)
                    cute.arch.sync_threads()
                    sx_slab = (sx_u32 + c_blk16 * _SX_SLAB_WORDS_16 * 4) if cutlass.const_expr(self.cached) else sx_u32
                    if n0 + h16_warp_c * 32 < N:
                        _ln_mma_k32(sx_slab, sw0_u32, acc16, h16_warp_r, h16_warp_c, lane, self.w_dt)
                    cute.arch.sync_threads()

            if cutlass.const_expr(self.out_dt != DTYPE_FP32):
                cute.arch.sync_threads()
                mr_lo = h16_warp_r * 16 + h16_gid
                mr_hi = mr_lo + 8
                if cutlass.const_expr(self.vec_out_t16):
                    if h16_warp_c == 0:
                        for ep_nj in cutlass.range_constexpr(4):
                            col_loc0 = ep_nj * 8 + 2 * h16_tid
                            col_loc1 = col_loc0 + 1
                            ep_base = ep_nj * 4
                            if col_loc0 < N:
                                b0_val = cutlass.Float32(0.0)
                                if cutlass.const_expr(self.has_bias):
                                    b0_val = ld_elem_f32(
                                        bias_ptr + cutlass.Int64(col_loc0) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                        self.bias_dt,
                                    )
                                st_shared_half_from_f32(
                                    sw0_u32 + (col_loc0 * 72 + mr_lo) * 2,
                                    round_to_dtype_f32(acc16[ep_base + 0], self.out_dt) + b0_val,
                                    self.out_dt,
                                )
                                st_shared_half_from_f32(
                                    sw0_u32 + (col_loc0 * 72 + mr_hi) * 2,
                                    round_to_dtype_f32(acc16[ep_base + 2], self.out_dt) + b0_val,
                                    self.out_dt,
                                )
                            if col_loc1 < N:
                                b1_val = cutlass.Float32(0.0)
                                if cutlass.const_expr(self.has_bias):
                                    b1_val = ld_elem_f32(
                                        bias_ptr + cutlass.Int64(col_loc1) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                        self.bias_dt,
                                    )
                                st_shared_half_from_f32(
                                    sw0_u32 + (col_loc1 * 72 + mr_lo) * 2,
                                    round_to_dtype_f32(acc16[ep_base + 1], self.out_dt) + b1_val,
                                    self.out_dt,
                                )
                                st_shared_half_from_f32(
                                    sw0_u32 + (col_loc1 * 72 + mr_hi) * 2,
                                    round_to_dtype_f32(acc16[ep_base + 3], self.out_dt) + b1_val,
                                    self.out_dt,
                                )
                    cute.arch.sync_threads()

                    col_t = tidx >> 3
                    r_loc = (tidx & 7) * 8
                    if col_t < N and m0 + r_loc < M:
                        row0_ptr = ld_shared_i64(so_ptr_u32)
                        dst = row0_ptr + (cutlass.Int64(col_t) * o_s2 + cutlass.Int64(r_loc)) * cutlass.Int64(2)
                        if m0 + r_loc + 7 < M:
                            v0, v1, v2, v3 = ld_shared_v4_b32(sw0_u32 + (col_t * 72 + r_loc) * 2)
                            st_global_v4_b32(dst, v0, v1, v2, v3)
                        else:
                            for j_t in cutlass.range_constexpr(8):
                                if m0 + r_loc + j_t < M:
                                    val_t = ld_shared_half_as_f32(
                                        sw0_u32 + (col_t * 72 + r_loc + j_t) * 2, self.out_dt
                                    )
                                    st_elem_f32(
                                        dst + cutlass.Int64(j_t) * cutlass.Int64(2), val_t, self.out_dt
                                    )
                else:
                    pair_in_chk = h16_tid * 4
                    for ep_nj in cutlass.range_constexpr(4):
                        col_loc0 = h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                        ep_c0 = n0 + col_loc0
                        ep_c1 = ep_c0 + 1
                        ep_base = ep_nj * 4
                        b0_val = cutlass.Float32(0.0)
                        b1_val = cutlass.Float32(0.0)
                        if cutlass.const_expr(self.has_bias):
                            if ep_c0 < N:
                                b0_val = ld_elem_f32(
                                    bias_ptr + cutlass.Int64(ep_c0) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                    self.bias_dt,
                                )
                            if ep_c1 < N:
                                b1_val = ld_elem_f32(
                                    bias_ptr + cutlass.Int64(ep_c1) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                    self.bias_dt,
                                )
                        col_chk = col_loc0 >> 3
                        y0_v = round_to_dtype_f32(acc16[ep_base + 0], self.out_dt) + b0_val
                        y1_v = round_to_dtype_f32(acc16[ep_base + 1], self.out_dt) + b1_val
                        y2_v = round_to_dtype_f32(acc16[ep_base + 2], self.out_dt) + b0_val
                        y3_v = round_to_dtype_f32(acc16[ep_base + 3], self.out_dt) + b1_val
                        swz_lo = col_chk ^ (mr_lo & 7)
                        swz_hi = col_chk ^ (mr_hi & 7)
                        st_shared_b32(
                            sw0_u32 + (mr_lo * 8 + swz_lo) * 16 + pair_in_chk,
                            pack_halfx2_f32(y0_v, y1_v, self.out_dt),
                        )
                        st_shared_b32(
                            sw0_u32 + (mr_hi * 8 + swz_hi) * 16 + pair_in_chk,
                            pack_halfx2_f32(y2_v, y3_v, self.out_dt),
                        )
                    cute.arch.sync_threads()

                    for it_ep in cutlass.range_constexpr(2):
                        chunk_idx = tidx + it_ep * _THREADS_16
                        mr = chunk_idx >> 3
                        chk = chunk_idx & 7
                        g_row = m0 + mr
                        g_col = n0 + chk * 8
                        if g_row < M and g_col < N:
                            row_ptr = ld_shared_i64(so_ptr_u32 + mr * 8)
                            sw_b_u32 = sw0_u32 + (mr * 8 + (chk ^ (mr & 7))) * 16
                            if cutlass.const_expr(self.vec_out16):
                                if g_col + 7 < N:
                                    v0, v1, v2, v3 = ld_shared_v4_b32(sw_b_u32)
                                    st_global_v4_b32(
                                        row_ptr + cutlass.Int64(g_col) * cutlass.Int64(2), v0, v1, v2, v3
                                    )
                                else:
                                    _ln_store_tail8(row_ptr, sw_b_u32, g_col, N, o_s2, self.out_dt, self.out_bytes)
                            else:
                                _ln_store_tail8(row_ptr, sw_b_u32, g_col, N, o_s2, self.out_dt, self.out_bytes)
            else:
                mr_lo = h16_warp_r * 16 + h16_gid
                mr_hi = mr_lo + 8
                r_lo = m0 + mr_lo
                r_hi = m0 + mr_hi
                for ep_nj in cutlass.range_constexpr(4):
                    ep_c0 = n0 + h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                    ep_c1 = ep_c0 + 1
                    ep_base = ep_nj * 4
                    b0_val = cutlass.Float32(0.0)
                    b1_val = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.has_bias):
                        if ep_c0 < N:
                            b0_val = ld_elem_f32(
                                bias_ptr + cutlass.Int64(ep_c0) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                self.bias_dt,
                            )
                        if ep_c1 < N:
                            b1_val = ld_elem_f32(
                                bias_ptr + cutlass.Int64(ep_c1) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                self.bias_dt,
                            )
                    if r_lo < M:
                        row_ptr_lo = ld_shared_i64(so_ptr_u32 + mr_lo * 8)
                        if ep_c0 < N:
                            st_elem_f32(
                                row_ptr_lo + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 0] + b0_val,
                                self.out_dt,
                            )
                        if ep_c1 < N:
                            st_elem_f32(
                                row_ptr_lo + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 1] + b1_val,
                                self.out_dt,
                            )
                    if r_hi < M:
                        row_ptr_hi = ld_shared_i64(so_ptr_u32 + mr_hi * 8)
                        if ep_c0 < N:
                            st_elem_f32(
                                row_ptr_hi + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 2] + b0_val,
                                self.out_dt,
                            )
                        if ep_c1 < N:
                            st_elem_f32(
                                row_ptr_hi + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 3] + b1_val,
                                self.out_dt,
                            )
            if nb_i + 1 < nb_count:
                cute.arch.sync_threads()


@cute.jit
def _gp_fill_sx_cached_vec(
    o_ptr: cutlass.Int64,
    gate_ptr: cutlass.Int64,
    sx_u32: cutlass.Int32,
    M: cutlass.Int32,
    K: cutlass.Int32,
    o_s0: cutlass.Int64,
    g_s0: cutlass.Int64,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    in_dt: int,
    g_dt: int,
    w_dt: int,
    has_gate: bool,
):
    c_base = lane * 4
    in_k = c_base < K
    slab = lane >> 3
    half_in_slab = lane & 7
    chk = half_in_slab >> 1
    sub_half = half_in_slab & 1
    k64 = cutlass.Int64(c_base)

    for rr in cutlass.range_constexpr(8):
        mr = warp * 8 + rr
        m = m0 + mr
        swz_c = chk ^ ((mr >> 1) & 3)
        smem_addr = sx_u32 + slab * 4096 + mr * 64 + swz_c * 16 + sub_half * 8
        p01 = cutlass.Int32(0)
        p23 = cutlass.Int32(0)
        if m < M and in_k:
            m64 = cutlass.Int64(m)
            wo0, wo1 = ld_global_v2_b32(o_ptr + (m64 * o_s0 + k64) * cutlass.Int64(2))
            v0, v1 = unpack_halfx2_f32(wo0, in_dt)
            v2, v3 = unpack_halfx2_f32(wo1, in_dt)
            if cutlass.const_expr(has_gate):
                wg0, wg1 = ld_global_v2_b32(gate_ptr + (m64 * g_s0 + k64) * cutlass.Int64(2))
                g0, g1 = unpack_halfx2_f32(wg0, g_dt)
                g2, g3 = unpack_halfx2_f32(wg1, g_dt)
                v0 = round_to_dtype_f32(v0 * round_to_dtype_f32(sigmoid_approx_f32(g0), in_dt), in_dt)
                v1 = round_to_dtype_f32(v1 * round_to_dtype_f32(sigmoid_approx_f32(g1), in_dt), in_dt)
                v2 = round_to_dtype_f32(v2 * round_to_dtype_f32(sigmoid_approx_f32(g2), in_dt), in_dt)
                v3 = round_to_dtype_f32(v3 * round_to_dtype_f32(sigmoid_approx_f32(g3), in_dt), in_dt)
            p01 = pack_halfx2_f32(v0, v1, w_dt)
            p23 = pack_halfx2_f32(v2, v3, w_dt)
        st_shared_v2_b32(smem_addr, p01, p23)
    cute.arch.sync_threads()


@cute.jit
def _gp_fill_sx_cached_v16_8w(
    o_ptr: cutlass.Int64,
    gate_ptr: cutlass.Int64,
    sx_u32: cutlass.Int32,
    M: cutlass.Int32,
    K: cutlass.Int32,
    o_s0: cutlass.Int64,
    g_s0: cutlass.Int64,
    m0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    g_dt: int,
    w_dt: int,
    has_gate: bool,
):
    row_grp = tidx >> 4
    k_chk16 = tidx & 15
    in_k = k_chk16 * 8 < K
    slab = k_chk16 >> 2
    chk = k_chk16 & 3
    k64 = cutlass.Int64(k_chk16 * 8)

    for rr in cutlass.range_constexpr(4):
        mr = rr * 16 + row_grp
        m = m0 + mr
        swz_c = chk ^ ((mr >> 1) & 3)
        smem_addr = sx_u32 + slab * 4096 + mr * 64 + swz_c * 16
        p0 = cutlass.Int32(0)
        p1 = cutlass.Int32(0)
        p2 = cutlass.Int32(0)
        p3 = cutlass.Int32(0)
        if m < M and in_k:
            m64 = cutlass.Int64(m)
            o0, o1, o2, o3 = ld_global_v4_b32(o_ptr + (m64 * o_s0 + k64) * cutlass.Int64(2))
            if cutlass.const_expr(has_gate):
                g0, g1, g2, g3 = ld_global_v4_b32(gate_ptr + (m64 * g_s0 + k64) * cutlass.Int64(2))
                vo0, vo1 = unpack_halfx2_f32(o0, in_dt)
                vg0, vg1 = unpack_halfx2_f32(g0, g_dt)
                p0 = pack_halfx2_f32(
                    round_to_dtype_f32(vo0 * round_to_dtype_f32(sigmoid_approx_f32(vg0), in_dt), in_dt),
                    round_to_dtype_f32(vo1 * round_to_dtype_f32(sigmoid_approx_f32(vg1), in_dt), in_dt),
                    w_dt,
                )
                vo2, vo3 = unpack_halfx2_f32(o1, in_dt)
                vg2, vg3 = unpack_halfx2_f32(g1, g_dt)
                p1 = pack_halfx2_f32(
                    round_to_dtype_f32(vo2 * round_to_dtype_f32(sigmoid_approx_f32(vg2), in_dt), in_dt),
                    round_to_dtype_f32(vo3 * round_to_dtype_f32(sigmoid_approx_f32(vg3), in_dt), in_dt),
                    w_dt,
                )
                vo4, vo5 = unpack_halfx2_f32(o2, in_dt)
                vg4, vg5 = unpack_halfx2_f32(g2, g_dt)
                p2 = pack_halfx2_f32(
                    round_to_dtype_f32(vo4 * round_to_dtype_f32(sigmoid_approx_f32(vg4), in_dt), in_dt),
                    round_to_dtype_f32(vo5 * round_to_dtype_f32(sigmoid_approx_f32(vg5), in_dt), in_dt),
                    w_dt,
                )
                vo6, vo7 = unpack_halfx2_f32(o3, in_dt)
                vg6, vg7 = unpack_halfx2_f32(g3, g_dt)
                p3 = pack_halfx2_f32(
                    round_to_dtype_f32(vo6 * round_to_dtype_f32(sigmoid_approx_f32(vg6), in_dt), in_dt),
                    round_to_dtype_f32(vo7 * round_to_dtype_f32(sigmoid_approx_f32(vg7), in_dt), in_dt),
                    w_dt,
                )
            elif cutlass.const_expr(in_dt == w_dt):
                p0, p1, p2, p3 = o0, o1, o2, o3
            else:
                vo0, vo1 = unpack_halfx2_f32(o0, in_dt)
                vo2, vo3 = unpack_halfx2_f32(o1, in_dt)
                vo4, vo5 = unpack_halfx2_f32(o2, in_dt)
                vo6, vo7 = unpack_halfx2_f32(o3, in_dt)
                p0 = pack_halfx2_f32(vo0, vo1, w_dt)
                p1 = pack_halfx2_f32(vo2, vo3, w_dt)
                p2 = pack_halfx2_f32(vo4, vo5, w_dt)
                p3 = pack_halfx2_f32(vo6, vo7, w_dt)
        st_shared_v4_b32(smem_addr, p0, p1, p2, p3)
    cute.arch.sync_threads()


@cute.jit
def _gp_fill_sx_slab_vec(
    o_ptr: cutlass.Int64,
    gate_ptr: cutlass.Int64,
    sx_slab_u32: cutlass.Int32,
    M: cutlass.Int32,
    K: cutlass.Int32,
    o_s0: cutlass.Int64,
    g_s0: cutlass.Int64,
    m0: cutlass.Int32,
    k0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    g_dt: int,
    w_dt: int,
    has_gate: bool,
):
    for it in cutlass.range_constexpr(2):
        v_idx = tidx + it * _THREADS_16
        mr = v_idx >> 3
        sub8 = v_idx & 7
        chk = sub8 >> 1
        sub_half = sub8 & 1
        swz_c = chk ^ ((mr >> 1) & 3)
        smem_addr = sx_slab_u32 + mr * 64 + swz_c * 16 + sub_half * 8
        m_glob = m0 + mr
        k_glob = k0 + sub8 * 4
        p01 = cutlass.Int32(0)
        p23 = cutlass.Int32(0)
        if m_glob < M and k_glob < K:
            m64 = cutlass.Int64(m_glob)
            k64 = cutlass.Int64(k_glob)
            wo0, wo1 = ld_global_v2_b32(o_ptr + (m64 * o_s0 + k64) * cutlass.Int64(2))
            v0, v1 = unpack_halfx2_f32(wo0, in_dt)
            v2, v3 = unpack_halfx2_f32(wo1, in_dt)
            if cutlass.const_expr(has_gate):
                wg0, wg1 = ld_global_v2_b32(gate_ptr + (m64 * g_s0 + k64) * cutlass.Int64(2))
                g0, g1 = unpack_halfx2_f32(wg0, g_dt)
                g2, g3 = unpack_halfx2_f32(wg1, g_dt)
                v0 = round_to_dtype_f32(v0 * round_to_dtype_f32(sigmoid_approx_f32(g0), in_dt), in_dt)
                v1 = round_to_dtype_f32(v1 * round_to_dtype_f32(sigmoid_approx_f32(g1), in_dt), in_dt)
                v2 = round_to_dtype_f32(v2 * round_to_dtype_f32(sigmoid_approx_f32(g2), in_dt), in_dt)
                v3 = round_to_dtype_f32(v3 * round_to_dtype_f32(sigmoid_approx_f32(g3), in_dt), in_dt)
            p01 = pack_halfx2_f32(v0, v1, w_dt)
            p23 = pack_halfx2_f32(v2, v3, w_dt)
        st_shared_v2_b32(smem_addr, p01, p23)


@cute.jit
def _gp_fill_sx_slab_scalar(
    o_ptr: cutlass.Int64,
    gate_ptr: cutlass.Int64,
    sx_slab_u32: cutlass.Int32,
    M: cutlass.Int32,
    K: cutlass.Int32,
    o_s0: cutlass.Int64,
    o_s1: cutlass.Int64,
    g_s0: cutlass.Int64,
    g_s1: cutlass.Int64,
    m0: cutlass.Int32,
    k0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    g_dt: int,
    w_dt: int,
    in_bytes: int,
    g_bytes: int,
    has_gate: bool,
):
    for it_x in cutlass.range_constexpr(8):
        flat_x = tidx + it_x * _THREADS_16
        mr_x = flat_x >> 5
        mk_x = flat_x & 31
        m16 = m0 + mr_x
        kx16 = k0 + mk_x
        val16 = cutlass.Float32(0.0)
        if m16 < M and kx16 < K:
            m64 = cutlass.Int64(m16)
            k64 = cutlass.Int64(kx16)
            vo = ld_elem_f32(o_ptr + (m64 * o_s0 + k64 * o_s1) * cutlass.Int64(in_bytes), in_dt)
            if cutlass.const_expr(has_gate):
                vg = ld_elem_f32(gate_ptr + (m64 * g_s0 + k64 * g_s1) * cutlass.Int64(g_bytes), g_dt)
                s = round_to_dtype_f32(sigmoid_approx_f32(vg), in_dt)
                vo = round_to_dtype_f32(vo * s, in_dt)
            val16 = vo
        swz_c = (mk_x >> 3) ^ ((mr_x >> 1) & 3)
        st_shared_half_from_f32(sx_slab_u32 + mr_x * 64 + swz_c * 16 + (mk_x & 7) * 2, val16, w_dt)


class _GatedProjectionKernel:
    """``out = (o * sigmoid(gate)) @ weight + residual`` (2D inputs ``o``/``gate``, 3D ``residual``/``out``)."""

    def __init__(
        self,
        in_dt: int,
        g_dt: int,
        w_dt: int,
        res_dt: int,
        out_dt: int,
        has_gate: bool,
        has_residual: bool,
        cached: bool = True,
        vec_og: bool = False,
        vec_og16: bool = False,
        vec_w: bool = False,
        vec_ro16: bool = False,
    ):
        self.in_dt = int(in_dt)
        self.g_dt = int(g_dt)
        self.w_dt = int(w_dt)
        self.res_dt = int(res_dt)
        self.out_dt = int(out_dt)
        self.has_gate = bool(has_gate)
        self.has_residual = bool(has_residual)
        self.cached = bool(cached)
        self.vec_og = bool(vec_og)
        self.vec_og16 = bool(vec_og16)
        self.vec_w = bool(vec_w)
        self.vec_ro16 = bool(vec_ro16)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        self.words = _WORDS_32 if self.is_fp32 else (_GP_WORDS_16_CACHED if self.cached else _GP_WORDS_16_STREAM)
        self.in_bytes = 4 if self.in_dt == DTYPE_FP32 else 2
        self.g_bytes = 4 if self.g_dt == DTYPE_FP32 else 2
        self.w_bytes = 4 if self.w_dt == DTYPE_FP32 else 2
        self.res_bytes = 4 if self.res_dt == DTYPE_FP32 else 2
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.storage = None

    @cute.jit
    def __call__(
        self,
        o_ptr: cutlass.Int64,
        gate_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        res_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        K: cutlass.Int32,
        N: cutlass.Int32,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        g_s0: cutlass.Int64,
        g_s1: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        r_s0: cutlass.Int64,
        r_s1: cutlass.Int64,
        r_s2: cutlass.Int64,
        out_s0: cutlass.Int64,
        out_s1: cutlass.Int64,
        out_s2: cutlass.Int64,
        num_n: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_linear_smem(self.words)
        if cutlass.const_expr(self.is_fp32):
            self.kernel_fp32(
                o_ptr,
                gate_ptr,
                w_ptr,
                res_ptr,
                out_ptr,
                M,
                INNER,
                K,
                N,
                o_s0,
                o_s1,
                g_s0,
                g_s1,
                w_s0,
                w_s1,
                r_s0,
                r_s1,
                r_s2,
                out_s0,
                out_s1,
                out_s2,
                num_n,
            ).launch(grid=[grid_x, 1, 1], block=[_THREADS_32, 1, 1], stream=stream)
        else:
            self.kernel_fp16(
                o_ptr,
                gate_ptr,
                w_ptr,
                res_ptr,
                out_ptr,
                M,
                INNER,
                K,
                N,
                o_s0,
                o_s1,
                g_s0,
                g_s1,
                w_s0,
                w_s1,
                r_s0,
                r_s1,
                r_s2,
                out_s0,
                out_s1,
                out_s2,
                num_n,
            ).launch(grid=[grid_x, 1, 1], block=[_THREADS_16, 1, 1], stream=stream)

    @cute.kernel
    def kernel_fp32(
        self,
        o_ptr: cutlass.Int64,
        gate_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        res_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        K: cutlass.Int32,
        N: cutlass.Int32,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        g_s0: cutlass.Int64,
        g_s1: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        r_s0: cutlass.Int64,
        r_s1: cutlass.Int64,
        r_s2: cutlass.Int64,
        out_s0: cutlass.Int64,
        out_s1: cutlass.Int64,
        out_s2: cutlass.Int64,
        num_n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        pid_m = pid // num_n
        pid_n = pid % num_n
        m0 = pid_m * self.bm
        n0 = pid_n * self.bn

        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sx_u32 = smem_u32
        sw_u32 = smem_u32 + (self.bm * _SX_STRIDE_32) * 4

        k_tiles = (K + self.bk - 1) // self.bk
        fp32_warp_r = warp // 2
        fp32_warp_c = warp & 1
        fp32_tr = lane >> 3
        fp32_tc = lane & 7
        fp32_col_loc = fp32_warp_c * 32 + fp32_tc * 4
        acc32 = cute.make_rmem_tensor((16,), cutlass.Float32)
        acc32.fill(0.0)
        for k_blk32 in cutlass.range(k_tiles, unroll=1):
            k0_32 = k_blk32 * _BK_32
            for it_x in cutlass.range_constexpr(4):
                flat_x = tidx + it_x * _THREADS_32
                mr_x = flat_x // _BK_32
                mk_x = flat_x % _BK_32
                m32 = m0 + mr_x
                k32 = k0_32 + mk_x
                val32 = cutlass.Float32(0.0)
                if m32 < M and k32 < K:
                    m64_32 = cutlass.Int64(m32)
                    k64_32 = cutlass.Int64(k32)
                    vo = ld_global_f32(o_ptr + (m64_32 * o_s0 + k64_32 * o_s1) * cutlass.Int64(4))
                    if cutlass.const_expr(self.has_gate):
                        vg = ld_elem_f32(
                            gate_ptr + (m64_32 * g_s0 + k64_32 * g_s1) * cutlass.Int64(self.g_bytes),
                            self.g_dt,
                        )
                        s = round_to_dtype_f32(sigmoid_f32(vg), self.in_dt)
                        vo = round_to_dtype_f32(vo * s, self.in_dt)
                    val32 = vo
                st_shared_f32(sx_u32 + (mr_x * _SX_STRIDE_32 + mk_x) * 4, val32)

            for it_w in cutlass.range_constexpr(8):
                flat_w = tidx + it_w * _THREADS_32
                nk_w = flat_w // _BN_32
                nc_w = flat_w % _BN_32
                kw32 = k0_32 + nk_w
                nw32 = n0 + nc_w
                wv32 = cutlass.Float32(0.0)
                if kw32 < K and nw32 < N:
                    wv32 = ld_elem_f32(
                        w_ptr + (cutlass.Int64(kw32) * w_s0 + cutlass.Int64(nw32) * w_s1) * cutlass.Int64(self.w_bytes),
                        self.w_dt,
                    )
                st_shared_f32(sw_u32 + (nk_w * _SW_STRIDE_32 + nc_w) * 4, wv32)

            cute.arch.sync_threads()

            for kk in cutlass.range_constexpr(_BK_32):
                w0_i, w1_i, w2_i, w3_i = ld_shared_v4_b32(sw_u32 + (kk * _SW_STRIDE_32 + fp32_col_loc) * 4)
                b0 = i32_as_f32(w0_i)
                b1 = i32_as_f32(w1_i)
                b2 = i32_as_f32(w2_i)
                b3 = i32_as_f32(w3_i)
                for k_rr in cutlass.range_constexpr(4):
                    mr_k = fp32_warp_r * 16 + k_rr * 4 + fp32_tr
                    a = ld_shared_f32(sx_u32 + (mr_k * _SX_STRIDE_32 + kk) * 4)
                    k_base = k_rr * 4
                    acc32[k_base + 0] = acc32[k_base + 0] + a * b0
                    acc32[k_base + 1] = acc32[k_base + 1] + a * b1
                    acc32[k_base + 2] = acc32[k_base + 2] + a * b2
                    acc32[k_base + 3] = acc32[k_base + 3] + a * b3

            cute.arch.sync_threads()

        ep32_col_base = n0 + fp32_col_loc
        for ep_rr in cutlass.range_constexpr(4):
            ep_m = m0 + fp32_warp_r * 16 + ep_rr * 4 + fp32_tr
            if ep_m < M:
                ep_m64 = cutlass.Int64(ep_m)
                ep_outer = ep_m64 // inner64
                ep_inner = ep_m64 - ep_outer * inner64
                ep_row_out = out_ptr + (ep_outer * out_s0 + ep_inner * out_s1) * cutlass.Int64(self.out_bytes)
                ep_row_res = res_ptr + (ep_outer * r_s0 + ep_inner * r_s1) * cutlass.Int64(self.res_bytes)
                ep_base = ep_rr * 4
                for ep_coff in cutlass.range_constexpr(4):
                    ep_col = ep32_col_base + ep_coff
                    if ep_col < N:
                        y = round_to_dtype_f32(acc32[ep_base + ep_coff], self.out_dt)
                        if cutlass.const_expr(self.has_residual):
                            rv = ld_elem_f32(
                                ep_row_res + cutlass.Int64(ep_col) * r_s2 * cutlass.Int64(self.res_bytes),
                                self.res_dt,
                            )
                            y = rv + y
                        st_elem_f32(
                            ep_row_out + cutlass.Int64(ep_col) * out_s2 * cutlass.Int64(self.out_bytes),
                            y,
                            self.out_dt,
                        )

    @cute.kernel
    def kernel_fp16(
        self,
        o_ptr: cutlass.Int64,
        gate_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        res_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        K: cutlass.Int32,
        N: cutlass.Int32,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        g_s0: cutlass.Int64,
        g_s1: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        r_s0: cutlass.Int64,
        r_s1: cutlass.Int64,
        r_s2: cutlass.Int64,
        out_s0: cutlass.Int64,
        out_s1: cutlass.Int64,
        out_s2: cutlass.Int64,
        num_n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, _, _ = cute.arch.block_idx()

        m0 = pid_m * _BM_16
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sr_ptr_u32 = smem_u32
        so_ptr_u32 = smem_u32 + 512
        sx_u32 = smem_u32 + _GP_HDR_WORDS_16 * 4
        sw_slabs = 4 if cutlass.const_expr(self.cached) else 1
        sw0_u32 = sx_u32 + sw_slabs * _SX_SLAB_WORDS_16 * 4

        # Phase 0: precompute [64] 2-level row pointers once per CTA for residual & out
        if tidx < _BM_16:
            m_row = m0 + tidx
            rr_p = cutlass.Int64(0)
            or_p = cutlass.Int64(0)
            if m_row < M:
                mr64 = cutlass.Int64(m_row)
                outer_r = mr64 // inner64
                inner_r = mr64 - outer_r * inner64
                if cutlass.const_expr(self.has_residual):
                    rr_p = res_ptr + (outer_r * r_s0 + inner_r * r_s1) * cutlass.Int64(self.res_bytes)
                or_p = out_ptr + (outer_r * out_s0 + inner_r * out_s1) * cutlass.Int64(self.out_bytes)
            st_shared_i64(sr_ptr_u32 + tidx * 8, rr_p)
            st_shared_i64(so_ptr_u32 + tidx * 8, or_p)
        cute.arch.sync_threads()

        # Phase 1: gate & pack sX once per CTA when K <= 128
        k_tiles = (K + _BK_16 - 1) // _BK_16
        if cutlass.const_expr(self.cached):
            if cutlass.const_expr(self.vec_og16):
                _gp_fill_sx_cached_v16_8w(
                    o_ptr, gate_ptr, sx_u32, M, K, o_s0, g_s0, m0, tidx,
                    self.in_dt, self.g_dt, self.w_dt, self.has_gate,
                )
            elif cutlass.const_expr(self.vec_og):
                _gp_fill_sx_cached_vec(
                    o_ptr, gate_ptr, sx_u32, M, K, o_s0, g_s0, m0, warp, lane,
                    self.in_dt, self.g_dt, self.w_dt, self.has_gate,
                )
            else:
                for sk_blk in cutlass.range(k_tiles, unroll=1):
                    _gp_fill_sx_slab_scalar(
                        o_ptr, gate_ptr, sx_u32 + sk_blk * _SX_SLAB_WORDS_16 * 4, M, K,
                        o_s0, o_s1, g_s0, g_s1, m0, sk_blk * _BK_16, tidx,
                        self.in_dt, self.g_dt, self.w_dt, self.in_bytes, self.g_bytes, self.has_gate,
                    )
                cute.arch.sync_threads()

        h16_warp_r = warp >> 1
        h16_warp_c = warp & 1
        h16_gid = lane >> 2
        h16_tid = lane & 3

        # Phase 2+3: loop over output blocks nb = 0 .. num_n - 1 reusing cached sX
        for nb in cutlass.range(num_n, unroll=1):
            n0 = nb * _BN_16
            acc16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc16.fill(0.0)

            if cutlass.const_expr(self.cached and self.vec_w):
                _ln_load_w_async(w_ptr, sw0_u32, 0, n0, K, N, w_s0, tidx)
                cp_async_commit()
                for k_blk16 in cutlass.range(k_tiles, unroll=1):
                    cur_st = k_blk16 & 1
                    nxt_st = cur_st ^ 1
                    sw_cur = sw0_u32 + cur_st * (_SW_STAGE_WORDS_16 * 4)
                    sw_nxt = sw0_u32 + nxt_st * (_SW_STAGE_WORDS_16 * 4)
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    if k_blk16 + 1 < k_tiles:
                        _ln_load_w_async(w_ptr, sw_nxt, (k_blk16 + 1) * _BK_16, n0, K, N, w_s0, tidx)
                        cp_async_commit()
                    _ln_mma_k32(sx_u32 + k_blk16 * _SX_SLAB_WORDS_16 * 4, sw_cur, acc16, h16_warp_r, h16_warp_c, lane, self.w_dt)
            else:
                for k_blk16 in cutlass.range(k_tiles, unroll=1):
                    c0_16 = k_blk16 * _BK_16
                    if cutlass.const_expr(not self.cached):
                        if cutlass.const_expr(self.vec_og):
                            _gp_fill_sx_slab_vec(
                                o_ptr, gate_ptr, sx_u32, M, K, o_s0, g_s0, m0, c0_16, tidx,
                                self.in_dt, self.g_dt, self.w_dt, self.has_gate,
                            )
                        else:
                            _gp_fill_sx_slab_scalar(
                                o_ptr, gate_ptr, sx_u32, M, K, o_s0, o_s1, g_s0, g_s1, m0, c0_16, tidx,
                                self.in_dt, self.g_dt, self.w_dt, self.in_bytes, self.g_bytes, self.has_gate,
                            )
                    if cutlass.const_expr(self.vec_w):
                        _ln_load_w_async(w_ptr, sw0_u32, c0_16, n0, K, N, w_s0, tidx)
                        cp_async_commit()
                        cp_async_wait_group_0()
                    else:
                        _ln_load_w_scalar(w_ptr, sw0_u32, c0_16, n0, K, N, w_s0, w_s1, self.w_dt, self.w_bytes, tidx)
                    cute.arch.sync_threads()
                    sx_slab = (sx_u32 + k_blk16 * _SX_SLAB_WORDS_16 * 4) if cutlass.const_expr(self.cached) else sx_u32
                    _ln_mma_k32(sx_slab, sw0_u32, acc16, h16_warp_r, h16_warp_c, lane, self.w_dt)
                    cute.arch.sync_threads()

            if cutlass.const_expr(self.out_dt != DTYPE_FP32):
                cute.arch.sync_threads()
                mr_lo = h16_warp_r * 16 + h16_gid
                mr_hi = mr_lo + 8
                pair_in_chk = h16_tid * 4
                for ep_nj in cutlass.range_constexpr(4):
                    col_loc0 = h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                    col_chk = col_loc0 >> 3
                    ep_base = ep_nj * 4
                    swz_lo = col_chk ^ (mr_lo & 7)
                    swz_hi = col_chk ^ (mr_hi & 7)
                    st_shared_b32(
                        sw0_u32 + (mr_lo * 8 + swz_lo) * 16 + pair_in_chk,
                        pack_halfx2_f32(
                            round_to_dtype_f32(acc16[ep_base + 0], self.out_dt),
                            round_to_dtype_f32(acc16[ep_base + 1], self.out_dt),
                            self.out_dt,
                        ),
                    )
                    st_shared_b32(
                        sw0_u32 + (mr_hi * 8 + swz_hi) * 16 + pair_in_chk,
                        pack_halfx2_f32(
                            round_to_dtype_f32(acc16[ep_base + 2], self.out_dt),
                            round_to_dtype_f32(acc16[ep_base + 3], self.out_dt),
                            self.out_dt,
                        ),
                    )
                cute.arch.sync_threads()

                for it_ep in cutlass.range_constexpr(2):
                    chunk_idx = tidx + it_ep * _THREADS_16
                    mr = chunk_idx >> 3
                    chk = chunk_idx & 7
                    g_row = m0 + mr
                    g_col = n0 + chk * 8
                    if g_row < M and g_col < N:
                        row_out_ptr = ld_shared_i64(so_ptr_u32 + mr * 8)
                        row_res_ptr = ld_shared_i64(sr_ptr_u32 + mr * 8)
                        sw_b_u32 = sw0_u32 + (mr * 8 + (chk ^ (mr & 7))) * 16
                        if cutlass.const_expr(self.vec_ro16):
                            if g_col + 7 < N:
                                v0, v1, v2, v3 = ld_shared_v4_b32(sw_b_u32)
                                if cutlass.const_expr(self.has_residual):
                                    r0, r1, r2, r3 = ld_global_v4_b32(
                                        row_res_ptr + cutlass.Int64(g_col) * cutlass.Int64(2)
                                    )
                                    a0, a1 = unpack_halfx2_f32(v0, self.out_dt)
                                    b0, b1 = unpack_halfx2_f32(r0, self.res_dt)
                                    v0 = pack_halfx2_f32(b0 + a0, b1 + a1, self.out_dt)
                                    a2, a3 = unpack_halfx2_f32(v1, self.out_dt)
                                    b2, b3 = unpack_halfx2_f32(r1, self.res_dt)
                                    v1 = pack_halfx2_f32(b2 + a2, b3 + a3, self.out_dt)
                                    a4, a5 = unpack_halfx2_f32(v2, self.out_dt)
                                    b4, b5 = unpack_halfx2_f32(r2, self.res_dt)
                                    v2 = pack_halfx2_f32(b4 + a4, b5 + a5, self.out_dt)
                                    a6, a7 = unpack_halfx2_f32(v3, self.out_dt)
                                    b6, b7 = unpack_halfx2_f32(r3, self.res_dt)
                                    v3 = pack_halfx2_f32(b6 + a6, b7 + a7, self.out_dt)
                                st_global_v4_b32(
                                    row_out_ptr + cutlass.Int64(g_col) * cutlass.Int64(2), v0, v1, v2, v3
                                )
                            else:
                                _gp_store_tail8(
                                    row_out_ptr, row_res_ptr, sw_b_u32, g_col, N,
                                    r_s2, out_s2, self.res_dt, self.out_dt, self.res_bytes, self.out_bytes,
                                    self.has_residual,
                                )
                        else:
                            _gp_store_tail8(
                                row_out_ptr, row_res_ptr, sw_b_u32, g_col, N,
                                r_s2, out_s2, self.res_dt, self.out_dt, self.res_bytes, self.out_bytes,
                                self.has_residual,
                            )
            else:
                mr_lo = h16_warp_r * 16 + h16_gid
                mr_hi = mr_lo + 8
                r_lo = m0 + mr_lo
                r_hi = m0 + mr_hi
                for ep_nj in cutlass.range_constexpr(4):
                    c0 = n0 + h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                    c1 = c0 + 1
                    ep_base = ep_nj * 4
                    if r_lo < M:
                        row_out_lo = ld_shared_i64(so_ptr_u32 + mr_lo * 8)
                        row_res_lo = ld_shared_i64(sr_ptr_u32 + mr_lo * 8)
                        if c0 < N:
                            v0_s = acc16[ep_base + 0]
                            if cutlass.const_expr(self.has_residual):
                                v0_s = ld_elem_f32(row_res_lo + cutlass.Int64(c0) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt) + v0_s
                            st_elem_f32(row_out_lo + cutlass.Int64(c0) * out_s2 * cutlass.Int64(self.out_bytes), v0_s, self.out_dt)
                        if c1 < N:
                            v1_s = acc16[ep_base + 1]
                            if cutlass.const_expr(self.has_residual):
                                v1_s = ld_elem_f32(row_res_lo + cutlass.Int64(c1) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt) + v1_s
                            st_elem_f32(row_out_lo + cutlass.Int64(c1) * out_s2 * cutlass.Int64(self.out_bytes), v1_s, self.out_dt)
                    if r_hi < M:
                        row_out_hi = ld_shared_i64(so_ptr_u32 + mr_hi * 8)
                        row_res_hi = ld_shared_i64(sr_ptr_u32 + mr_hi * 8)
                        if c0 < N:
                            v2_s = acc16[ep_base + 2]
                            if cutlass.const_expr(self.has_residual):
                                v2_s = ld_elem_f32(row_res_hi + cutlass.Int64(c0) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt) + v2_s
                            st_elem_f32(row_out_hi + cutlass.Int64(c0) * out_s2 * cutlass.Int64(self.out_bytes), v2_s, self.out_dt)
                        if c1 < N:
                            v3_s = acc16[ep_base + 3]
                            if cutlass.const_expr(self.has_residual):
                                v3_s = ld_elem_f32(row_res_hi + cutlass.Int64(c1) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt) + v3_s
                            st_elem_f32(row_out_hi + cutlass.Int64(c1) * out_s2 * cutlass.Int64(self.out_bytes), v3_s, self.out_dt)
            if nb + 1 < num_n:
                cute.arch.sync_threads()


def _ln_linear_vec_out_t16_conditions(
    is_fp32: bool,
    out_dt: int,
    vec_out16: bool,
    n_out: int,
    b: int,
    out: torch.Tensor,
) -> bool:
    return (
        (not is_fp32)
        and (out_dt != DTYPE_FP32)
        and (not vec_out16)
        and (n_out <= 32)
        and (out.stride(1) == 1)
        and ((out.data_ptr() % 16) == 0)
        and ((out.stride(0) * 2) % 16 == 0)
        and ((out.stride(2) * 2) % 16 == 0)
        and ((b % _BM_16) == 0)
    )


class _LnLinearSmallN16Kernel:
    """Specialized 128-thread LayerNorm + Linear for ``C <= 128``, ``N <= 16``, 16-bit weights."""

    def __init__(
        self,
        in_dt: int,
        w_dt: int,
        out_dt: int,
        scale_dt: int,
        offset_dt: int,
        bias_dt: int,
        has_scale: bool,
        has_offset: bool,
        has_bias: bool,
        fast_variance: bool,
        vec_w: bool = False,
        vec_out_pair: bool = False,
        vec_out_t16: bool = False,
    ):
        self.in_dt = int(in_dt)
        self.w_dt = int(w_dt)
        self.out_dt = int(out_dt)
        self.scale_dt = int(scale_dt)
        self.offset_dt = int(offset_dt)
        self.bias_dt = int(bias_dt)
        self.has_scale = bool(has_scale)
        self.has_offset = bool(has_offset)
        self.has_bias = bool(has_bias)
        self.fast_variance = bool(fast_variance)
        self.vec_w = bool(vec_w)
        self.vec_out_pair = bool(vec_out_pair)
        self.vec_out_t16 = bool(vec_out_t16)
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.scale_bytes = 4 if self.scale_dt == DTYPE_FP32 else 2
        self.offset_bytes = 4 if self.offset_dt == DTYPE_FP32 else 2
        self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2
        self.storage = None

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        N: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        scale_s0: cutlass.Int64,
        offset_s0: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        bias_s0: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_linear_smem(_WORDS_16_SMALLN16)
        self.kernel(
            x_ptr,
            scale_ptr,
            offset_ptr,
            w_ptr,
            bias_ptr,
            out_ptr,
            M,
            INNER,
            C,
            N,
            eps,
            x_s0,
            x_s1,
            scale_s0,
            offset_s0,
            w_s0,
            w_s1,
            bias_s0,
            o_s0,
            o_s1,
            o_s2,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS_SMALL_N16, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        N: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        scale_s0: cutlass.Int64,
        offset_s0: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        bias_s0: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, _, _ = cute.arch.block_idx()

        m0 = pid_m * _BM_16
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sx_ptr_u32 = smem_u32
        so_ptr_u32 = smem_u32 + 512
        sx_u32 = smem_u32 + _LN_SMALLN16_HDR_WORDS * 4
        sw_u32 = sx_u32 + 4 * _SX_SLAB_WORDS_16 * 4

        # Phase 0: precompute row pointers and cooperatively load full W[C<=128, N<=16] once
        if tidx < _BM_16:
            m_row = m0 + tidx
            xr_p = cutlass.Int64(0)
            or_p = cutlass.Int64(0)
            if m_row < M:
                mr64 = cutlass.Int64(m_row)
                outer_r = mr64 // inner64
                inner_r = mr64 - outer_r * inner64
                xr_p = x_ptr + (outer_r * x_s0 + inner_r * x_s1) * cutlass.Int64(2)
                or_p = out_ptr + (outer_r * o_s0 + inner_r * o_s1) * cutlass.Int64(self.out_bytes)
            st_shared_i64(sx_ptr_u32 + tidx * 8, xr_p)
            st_shared_i64(so_ptr_u32 + tidx * 8, or_p)

        slab = tidx >> 5
        bk = tidx & 31
        c_w = tidx
        if cutlass.const_expr(self.vec_w):
            for n_chk in cutlass.range_constexpr(2):
                swz_c = n_chk ^ ((bk >> 2) & 1)
                smem_w_addr = sw_u32 + slab * 1024 + bk * 32 + swz_c * 16
                p0 = cutlass.Int32(0)
                p1 = cutlass.Int32(0)
                p2 = cutlass.Int32(0)
                p3 = cutlass.Int32(0)
                if c_w < C and n_chk * 8 < N:
                    p0, p1, p2, p3 = ld_global_v4_b32(
                        w_ptr + (cutlass.Int64(c_w) * w_s0 + cutlass.Int64(n_chk * 8)) * cutlass.Int64(2)
                    )
                st_shared_v4_b32(smem_w_addr, p0, p1, p2, p3)
        else:
            for n_chk in cutlass.range_constexpr(2):
                swz_c = n_chk ^ ((bk >> 2) & 1)
                st_shared_v4_b32(
                    sw_u32 + slab * 1024 + bk * 32 + swz_c * 16,
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                )
            if c_w < C:
                for nc in cutlass.range_constexpr(16):
                    if nc < N:
                        wv = ld_elem_f32(
                            w_ptr + (cutlass.Int64(c_w) * w_s0 + cutlass.Int64(nc) * w_s1) * cutlass.Int64(2),
                            self.w_dt,
                        )
                        swz_nc = (nc >> 3) ^ ((bk >> 2) & 1)
                        st_shared_half_from_f32(
                            sw_u32 + slab * 1024 + bk * 32 + swz_nc * 16 + (nc & 7) * 2,
                            wv,
                            self.w_dt,
                        )
        cute.arch.sync_threads()

        # Phase 1: single-pass 16-threads/row cached LayerNorm -> swizzled sX
        _ln_fill_sx_cached_v16_4w(
            sx_ptr_u32, sx_u32, scale_ptr, offset_ptr, M, C, eps, scale_s0, offset_s0,
            m0, tidx, self.in_dt, self.w_dt, self.scale_dt, self.offset_dt,
            self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset, self.fast_variance,
        )

        # Phase 2: 0-barrier MMA across all K slabs (4 warps cover 16 rows each x 16 cols)
        acc16 = cute.make_rmem_tensor((8,), cutlass.Float32)
        acc16.fill(0.0)
        c_tiles = (C + _BK_16 - 1) // _BK_16
        bk_sub = lane & 15
        lane_hi = lane >> 4
        ar_loc = warp * 16 + bk_sub
        for c_blk in cutlass.range(c_tiles, unroll=1):
            sx_slab = sx_u32 + c_blk * (_SX_SLAB_WORDS_16 * 4)
            sw_slab = sw_u32 + c_blk * (_SW_SMALLN16_SLAB_WORDS * 4)
            for ks in cutlass.range_constexpr(2):
                bk0 = ks * 16 + bk_sub
                b00, b01, b10, b11 = ldmatrix_m8n8_x4_trans_b16(
                    sw_slab + bk0 * 32 + (lane_hi ^ ((bk0 >> 2) & 1)) * 16
                )
                k_chunk = ks * 2 + lane_hi
                a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
                    sx_slab + (ar_loc * 4 + (k_chunk ^ ((ar_loc >> 1) & 3))) * 16
                )
                d0, d1, d2, d3 = mma_m16n8k16_f32(
                    self.w_dt, a0, a1, a2, a3, b00, b01, acc16[0], acc16[1], acc16[2], acc16[3]
                )
                acc16[0], acc16[1], acc16[2], acc16[3] = d0, d1, d2, d3
                d0, d1, d2, d3 = mma_m16n8k16_f32(
                    self.w_dt, a0, a1, a2, a3, b10, b11, acc16[4], acc16[5], acc16[6], acc16[7]
                )
                acc16[4], acc16[5], acc16[6], acc16[7] = d0, d1, d2, d3

        # Phase 3: epilogue (transposed vector coalescing, direct 32-bit packed pairs, or scalar)
        gid = lane >> 2
        tid = lane & 3
        mr_lo = warp * 16 + gid
        mr_hi = mr_lo + 8
        if cutlass.const_expr((self.out_dt != DTYPE_FP32) and self.vec_out_t16):
            cute.arch.sync_threads()
            for ep_nj in cutlass.range_constexpr(2):
                col_loc0 = ep_nj * 8 + 2 * tid
                col_loc1 = col_loc0 + 1
                ep_base = ep_nj * 4
                if col_loc0 < N:
                    b0_val = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.has_bias):
                        b0_val = ld_elem_f32(
                            bias_ptr + cutlass.Int64(col_loc0) * bias_s0 * cutlass.Int64(self.bias_bytes),
                            self.bias_dt,
                        )
                    st_shared_half_from_f32(
                        sx_u32 + (col_loc0 * 72 + mr_lo) * 2,
                        round_to_dtype_f32(acc16[ep_base + 0], self.out_dt) + b0_val,
                        self.out_dt,
                    )
                    st_shared_half_from_f32(
                        sx_u32 + (col_loc0 * 72 + mr_hi) * 2,
                        round_to_dtype_f32(acc16[ep_base + 2], self.out_dt) + b0_val,
                        self.out_dt,
                    )
                if col_loc1 < N:
                    b1_val = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.has_bias):
                        b1_val = ld_elem_f32(
                            bias_ptr + cutlass.Int64(col_loc1) * bias_s0 * cutlass.Int64(self.bias_bytes),
                            self.bias_dt,
                        )
                    st_shared_half_from_f32(
                        sx_u32 + (col_loc1 * 72 + mr_lo) * 2,
                        round_to_dtype_f32(acc16[ep_base + 1], self.out_dt) + b1_val,
                        self.out_dt,
                    )
                    st_shared_half_from_f32(
                        sx_u32 + (col_loc1 * 72 + mr_hi) * 2,
                        round_to_dtype_f32(acc16[ep_base + 3], self.out_dt) + b1_val,
                        self.out_dt,
                    )
            cute.arch.sync_threads()

            col_t = tidx >> 3
            r_loc = (tidx & 7) * 8
            if col_t < N and m0 + r_loc < M:
                row0_ptr = ld_shared_i64(so_ptr_u32)
                dst = row0_ptr + (cutlass.Int64(col_t) * o_s2 + cutlass.Int64(r_loc)) * cutlass.Int64(2)
                if m0 + r_loc + 7 < M:
                    v0, v1, v2, v3 = ld_shared_v4_b32(sx_u32 + (col_t * 72 + r_loc) * 2)
                    st_global_v4_b32(dst, v0, v1, v2, v3)
                else:
                    for j_t in cutlass.range_constexpr(8):
                        if m0 + r_loc + j_t < M:
                            val_t = ld_shared_half_as_f32(
                                sx_u32 + (col_t * 72 + r_loc + j_t) * 2, self.out_dt
                            )
                            st_elem_f32(dst + cutlass.Int64(j_t) * cutlass.Int64(2), val_t, self.out_dt)
        elif cutlass.const_expr((self.out_dt != DTYPE_FP32) and self.vec_out_pair):
            r_lo = m0 + mr_lo
            r_hi = m0 + mr_hi
            row_ptr_lo = ld_shared_i64(so_ptr_u32 + mr_lo * 8) if r_lo < M else cutlass.Int64(0)
            row_ptr_hi = ld_shared_i64(so_ptr_u32 + mr_hi * 8) if r_hi < M else cutlass.Int64(0)
            for ep_nj in cutlass.range_constexpr(2):
                ep_c0 = ep_nj * 8 + 2 * tid
                ep_c1 = ep_c0 + 1
                ep_base = ep_nj * 4
                if ep_c0 < N:
                    b0_val = cutlass.Float32(0.0)
                    b1_val = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.has_bias):
                        b0_val = ld_elem_f32(
                            bias_ptr + cutlass.Int64(ep_c0) * bias_s0 * cutlass.Int64(self.bias_bytes),
                            self.bias_dt,
                        )
                        b1_val = ld_elem_f32(
                            bias_ptr + cutlass.Int64(ep_c1) * bias_s0 * cutlass.Int64(self.bias_bytes),
                            self.bias_dt,
                        )
                    if r_lo < M:
                        st_global_b32(
                            row_ptr_lo + cutlass.Int64(ep_c0) * cutlass.Int64(2),
                            pack_halfx2_f32(
                                round_to_dtype_f32(acc16[ep_base + 0], self.out_dt) + b0_val,
                                round_to_dtype_f32(acc16[ep_base + 1], self.out_dt) + b1_val,
                                self.out_dt,
                            ),
                        )
                    if r_hi < M:
                        st_global_b32(
                            row_ptr_hi + cutlass.Int64(ep_c0) * cutlass.Int64(2),
                            pack_halfx2_f32(
                                round_to_dtype_f32(acc16[ep_base + 2], self.out_dt) + b0_val,
                                round_to_dtype_f32(acc16[ep_base + 3], self.out_dt) + b1_val,
                                self.out_dt,
                            ),
                        )
        else:
            r_lo = m0 + mr_lo
            r_hi = m0 + mr_hi
            row_ptr_lo = ld_shared_i64(so_ptr_u32 + mr_lo * 8) if r_lo < M else cutlass.Int64(0)
            row_ptr_hi = ld_shared_i64(so_ptr_u32 + mr_hi * 8) if r_hi < M else cutlass.Int64(0)
            for ep_nj in cutlass.range_constexpr(2):
                ep_c0 = ep_nj * 8 + 2 * tid
                ep_c1 = ep_c0 + 1
                ep_base = ep_nj * 4
                b0_val = cutlass.Float32(0.0)
                b1_val = cutlass.Float32(0.0)
                if cutlass.const_expr(self.has_bias):
                    if ep_c0 < N:
                        b0_val = ld_elem_f32(
                            bias_ptr + cutlass.Int64(ep_c0) * bias_s0 * cutlass.Int64(self.bias_bytes),
                            self.bias_dt,
                        )
                    if ep_c1 < N:
                        b1_val = ld_elem_f32(
                            bias_ptr + cutlass.Int64(ep_c1) * bias_s0 * cutlass.Int64(self.bias_bytes),
                            self.bias_dt,
                        )
                if r_lo < M:
                    if ep_c0 < N:
                        v_lo0 = (
                            round_to_dtype_f32(acc16[ep_base + 0], self.out_dt)
                            if cutlass.const_expr(self.out_dt != DTYPE_FP32)
                            else acc16[ep_base + 0]
                        ) + b0_val
                        st_elem_f32(
                            row_ptr_lo + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(self.out_bytes),
                            v_lo0,
                            self.out_dt,
                        )
                    if ep_c1 < N:
                        v_lo1 = (
                            round_to_dtype_f32(acc16[ep_base + 1], self.out_dt)
                            if cutlass.const_expr(self.out_dt != DTYPE_FP32)
                            else acc16[ep_base + 1]
                        ) + b1_val
                        st_elem_f32(
                            row_ptr_lo + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(self.out_bytes),
                            v_lo1,
                            self.out_dt,
                        )
                if r_hi < M:
                    if ep_c0 < N:
                        v_hi0 = (
                            round_to_dtype_f32(acc16[ep_base + 2], self.out_dt)
                            if cutlass.const_expr(self.out_dt != DTYPE_FP32)
                            else acc16[ep_base + 2]
                        ) + b0_val
                        st_elem_f32(
                            row_ptr_hi + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(self.out_bytes),
                            v_hi0,
                            self.out_dt,
                        )
                    if ep_c1 < N:
                        v_hi1 = (
                            round_to_dtype_f32(acc16[ep_base + 3], self.out_dt)
                            if cutlass.const_expr(self.out_dt != DTYPE_FP32)
                            else acc16[ep_base + 3]
                        ) + b1_val
                        st_elem_f32(
                            row_ptr_hi + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(self.out_bytes),
                            v_hi1,
                            self.out_dt,
                        )


def ln_linear(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    offset: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    eps: float,
    fast_variance: bool,
    block_m: int = constants.LINEAR_BLOCK_M,
    block_n: int = constants.LINEAR_BLOCK_N,
    num_warps: int = constants.LINEAR_NUM_WARPS,
) -> torch.Tensor:
    """Launch fused LayerNorm + Linear via pure CuTe DSL; ``x`` and ``out`` are ``[A, B, *]``."""
    del block_m, block_n, num_warps
    a, b, c = (int(v) for v in x.shape)
    n_out = int(weight.shape[1])
    m = a * b
    if m == 0 or n_out == 0:
        return out

    in_dt = dtype_code(x.dtype)
    w_dt = dtype_code(weight.dtype)
    out_dt = dtype_code(out.dtype)
    has_scale = scale is not None
    has_offset = offset is not None
    has_bias = bias is not None
    scale_dt = dtype_code(scale.dtype) if has_scale else in_dt
    offset_dt = dtype_code(offset.dtype) if has_offset else in_dt
    bias_dt = dtype_code(bias.dtype) if has_bias else out_dt

    is_fp32 = in_dt == DTYPE_FP32
    cached = (not is_fp32) and (c <= 128)
    vec_x = (
        (not is_fp32)
        and (x.stride(2) == 1)
        and ((x.data_ptr() % 8) == 0)
        and ((x.stride(1) * 2) % 8 == 0)
        and ((x.stride(0) * 2) % 8 == 0)
        and ((c % 4) == 0)
    )
    vec_x16 = (
        vec_x
        and ((x.data_ptr() % 16) == 0)
        and ((x.stride(1) * 2) % 16 == 0)
        and ((x.stride(0) * 2) % 16 == 0)
        and ((c % 8) == 0)
    )
    vec_w = (
        (not is_fp32)
        and (w_dt != DTYPE_FP32)
        and (weight.stride(1) == 1)
        and ((weight.data_ptr() % 16) == 0)
        and ((weight.stride(0) * 2) % 16 == 0)
        and ((n_out % 8) == 0)
    )
    vec_out16 = (
        (not is_fp32)
        and (out_dt != DTYPE_FP32)
        and (out.stride(2) == 1)
        and ((out.data_ptr() % 16) == 0)
        and ((out.stride(1) * 2) % 16 == 0)
        and ((out.stride(0) * 2) % 16 == 0)
    )
    vec_out_t16 = _ln_linear_vec_out_t16_conditions(is_fp32, out_dt, vec_out16, n_out, b, out)
    vec_out_pair = (
        (not is_fp32)
        and (out_dt != DTYPE_FP32)
        and (not vec_out_t16)
        and (out.stride(2) == 1)
        and ((out.data_ptr() % 4) == 0)
        and ((out.stride(1) * 2) % 4 == 0)
        and ((out.stride(0) * 2) % 4 == 0)
        and ((n_out % 2) == 0)
    )

    sc_ptr = int(scale.data_ptr()) if has_scale else 0
    sc_s0 = int(scale.stride(0)) if has_scale else 0
    of_ptr = int(offset.data_ptr()) if has_offset else 0
    of_s0 = int(offset.stride(0)) if has_offset else 0
    bi_ptr = int(bias.data_ptr()) if has_bias else 0
    bi_s0 = int(bias.stride(0)) if has_bias else 0
    stream = raw_cuda_stream(out.device)

    small_n16 = (not is_fp32) and cached and (n_out <= 16) and (w_dt != DTYPE_FP32) and vec_x16
    if small_n16:
        grid_m = ceil_div(m, _BM_16)
        key_s = (
            "ln_linear_small_n16",
            in_dt,
            w_dt,
            out_dt,
            scale_dt,
            offset_dt,
            bias_dt,
            has_scale,
            has_offset,
            has_bias,
            bool(fast_variance),
            vec_w,
            vec_out_pair,
            vec_out_t16,
        )
        launch_compiled(
            _COMPILED_LIN,
            key_s,
            lambda: _LnLinearSmallN16Kernel(
                in_dt, w_dt, out_dt, scale_dt, offset_dt, bias_dt, has_scale, has_offset, has_bias,
                bool(fast_variance), vec_w, vec_out_pair, vec_out_t16,
            ),
            "qqqqqqiiiifqqqqqqqqqqiQ",
            x.data_ptr(),
            sc_ptr,
            of_ptr,
            weight.data_ptr(),
            bi_ptr,
            out.data_ptr(),
            m,
            b,
            c,
            n_out,
            float(eps),
            int(x.stride(0)),
            int(x.stride(1)),
            sc_s0,
            of_s0,
            int(weight.stride(0)),
            int(weight.stride(1)),
            bi_s0,
            int(out.stride(0)),
            int(out.stride(1)),
            int(out.stride(2)),
            grid_m,
            stream,
        )
        return out

    bm = _BM_32 if is_fp32 else _BM_16
    bn = _BN_32 if is_fp32 else _BN_16
    grid_m = ceil_div(m, bm)
    grid_n = ceil_div(n_out, bn)
    split_n_blocks = grid_n if ((not is_fp32) and grid_m < 192 and grid_n > 1) else 1
    grid_x = (grid_m * grid_n) if is_fp32 else (grid_m * split_n_blocks)

    key = (
        "ln_linear",
        in_dt,
        w_dt,
        out_dt,
        scale_dt,
        offset_dt,
        bias_dt,
        has_scale,
        has_offset,
        has_bias,
        bool(fast_variance),
        cached,
        vec_x,
        vec_x16,
        vec_w,
        vec_out16,
        vec_out_t16,
    )
    launch_compiled(
        _COMPILED_LIN,
        key,
        lambda: _LnLinearKernel(
            in_dt, w_dt, out_dt, scale_dt, offset_dt, bias_dt, has_scale, has_offset, has_bias,
            bool(fast_variance), cached, vec_x, vec_x16, vec_w, vec_out16, vec_out_t16,
        ),
        "qqqqqqiiiifqqqqqqqqqqqiiiQ",
        x.data_ptr(),
        sc_ptr,
        of_ptr,
        weight.data_ptr(),
        bi_ptr,
        out.data_ptr(),
        m,
        b,
        c,
        n_out,
        float(eps),
        int(x.stride(0)),
        int(x.stride(1)),
        int(x.stride(2)),
        sc_s0,
        of_s0,
        int(weight.stride(0)),
        int(weight.stride(1)),
        bi_s0,
        int(out.stride(0)),
        int(out.stride(1)),
        int(out.stride(2)),
        grid_n,
        split_n_blocks,
        grid_x,
        stream,
    )
    return out


def gated_projection(
    o: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor,
    block_m: int = constants.LINEAR_BLOCK_M,
    block_n: int = constants.LINEAR_BLOCK_N,
    num_warps: int = constants.LINEAR_NUM_WARPS,
) -> torch.Tensor:
    """Launch ``out = (o * sigmoid(gate)) @ weight + residual`` via pure CuTe DSL; ``o`` is ``[M, K]``, ``out`` is ``[A, B, Nout]``."""
    del block_m, block_n, num_warps
    m, k = (int(v) for v in o.shape)
    n_out = int(weight.shape[1])
    a, b, _ = (int(v) for v in out.shape)
    if a * b != m:
        raise ValueError(f"out outer extent {a}*{b} must equal o.shape[0]={m}")
    if m == 0 or n_out == 0:
        return out

    in_dt = dtype_code(o.dtype)
    w_dt = dtype_code(weight.dtype)
    out_dt = dtype_code(out.dtype)
    has_gate = gate is not None
    has_residual = residual is not None
    g_dt = dtype_code(gate.dtype) if has_gate else in_dt
    res_dt = dtype_code(residual.dtype) if has_residual else out_dt

    if has_gate:
        g_ptr = int(gate.data_ptr())
        g_s0, g_s1 = int(gate.stride(0)), int(gate.stride(1))
    else:
        g_ptr = 0
        g_s0 = g_s1 = 0

    if has_residual:
        r_ptr = int(residual.data_ptr())
        r_s0, r_s1, r_s2 = int(residual.stride(0)), int(residual.stride(1)), int(residual.stride(2))
    else:
        r_ptr = 0
        r_s0 = r_s1 = r_s2 = 0

    is_fp32 = in_dt == DTYPE_FP32
    cached = (not is_fp32) and (k <= 128)
    vec_og = (
        (not is_fp32)
        and (o.stride(1) == 1)
        and ((o.data_ptr() % 8) == 0)
        and ((o.stride(0) * 2) % 8 == 0)
        and ((k % 4) == 0)
        and (
            (not has_gate)
            or (
                (g_dt == in_dt)
                and (gate.stride(1) == 1)
                and ((gate.data_ptr() % 8) == 0)
                and ((gate.stride(0) * 2) % 8 == 0)
            )
        )
    )
    vec_og16 = (
        vec_og
        and ((o.data_ptr() % 16) == 0)
        and ((o.stride(0) * 2) % 16 == 0)
        and ((k % 8) == 0)
        and (
            (not has_gate)
            or (
                ((gate.data_ptr() % 16) == 0)
                and ((gate.stride(0) * 2) % 16 == 0)
            )
        )
    )
    vec_w = (
        (not is_fp32)
        and (w_dt != DTYPE_FP32)
        and (weight.stride(1) == 1)
        and ((weight.data_ptr() % 16) == 0)
        and ((weight.stride(0) * 2) % 16 == 0)
        and ((n_out % 8) == 0)
    )
    vec_ro16 = (
        (not is_fp32)
        and (out_dt != DTYPE_FP32)
        and (out.stride(2) == 1)
        and ((out.data_ptr() % 16) == 0)
        and ((out.stride(1) * 2) % 16 == 0)
        and ((out.stride(0) * 2) % 16 == 0)
        and (
            (not has_residual)
            or (
                (res_dt != DTYPE_FP32)
                and (residual.stride(2) == 1)
                and ((residual.data_ptr() % 16) == 0)
                and ((residual.stride(1) * 2) % 16 == 0)
                and ((residual.stride(0) * 2) % 16 == 0)
            )
        )
    )

    bm = _BM_32 if is_fp32 else _BM_16
    bn = _BN_32 if is_fp32 else _BN_16
    grid_m = ceil_div(m, bm)
    grid_n = ceil_div(n_out, bn)
    grid_x = (grid_m * grid_n) if is_fp32 else grid_m
    stream = raw_cuda_stream(out.device)

    key = (
        "gated_proj", in_dt, g_dt, w_dt, res_dt, out_dt, has_gate, has_residual, cached,
        vec_og, vec_og16, vec_w, vec_ro16,
    )
    launch_compiled(
        _COMPILED_LIN,
        key,
        lambda: _GatedProjectionKernel(
            in_dt, g_dt, w_dt, res_dt, out_dt, has_gate, has_residual, cached,
            vec_og, vec_og16, vec_w, vec_ro16,
        ),
        "qqqqqiiiiqqqqqqqqqqqqiiQ",
        o.data_ptr(),
        g_ptr,
        weight.data_ptr(),
        r_ptr,
        out.data_ptr(),
        m,
        b,
        k,
        n_out,
        int(o.stride(0)),
        int(o.stride(1)),
        g_s0,
        g_s1,
        int(weight.stride(0)),
        int(weight.stride(1)),
        r_s0,
        r_s1,
        r_s2,
        int(out.stride(0)),
        int(out.stride(1)),
        int(out.stride(2)),
        grid_n,
        grid_x,
        stream,
    )
    return out
