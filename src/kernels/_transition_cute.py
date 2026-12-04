"""Pure CUTLASS CuTe DSL fused transition kernel (SM90+ / Blackwell SM120).

Drop-in parity with ``src/kernels/_transition_triton.py``:
``y = (act(LN(x) @ w1[:, 0, :]) * (LN(x) @ w1[:, 1, :])) @ w2 (+ x if residual)``.
Supports BF16/FP16 (MMA ``m16n8k16``) and FP32 (IEEE FMA), fast or two-pass
LayerNorm variance, SiLU (``swish=True``) or ReLU (``swish=False``), and arbitrary
``[M, C]`` / ``[C, 2, I]`` / ``[I, C]`` strides.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch

from src.kernels._cute_common import DTYPE_FP32, ceil_div, current_cu_stream, dtype_code, get_compiled
from src.kernels._cute_dsl_primitives import (
    cp_async_cg_16_pred,
    cp_async_commit,
    cp_async_wait_group_0,
    div_rn_f32,
    i32_as_f32,
    ld_elem_f32,
    ld_global_b32,
    ld_global_v2_b32,
    ld_shared_f32,
    ld_shared_v4_b32,
    ldmatrix_m8n8_x4_b16,
    ldmatrix_m8n8_x4_trans_b16,
    max_f32,
    mma_m16n8k16_f32,
    pack_halfx2_f32,
    round_to_dtype_f32,
    sigmoid_f32,
    silu_f32,
    smem_ptr_u32,
    sqrt_rn_f32,
    st_elem_f32,
    st_global_b32,
    st_shared_b32,
    st_shared_f32,
    st_shared_half_from_f32,
    st_shared_v2_b32,
    unpack_halfx2_f32,
    warp_sum_f32,
)

_COMPILED_TRANS: dict = {}

# 16-bit config: 8 warps = 256 threads
_WARPS_16 = 8
_THREADS_16 = _WARPS_16 * 32
_BM_16 = 64
_BI_16 = 64
_BK_16 = 32
_BN_16 = 128
_SLAB_WORDS_16 = 1024  # [64, 32] or [32, 64] halves = 4,096 B
_WORK_WORDS_16 = 4 * _SLAB_WORDS_16  # Stage 1: 2 stages of (sW1g, sW1u); Stage 2: sH[2 slabs] + sW2[2 halves]
_C_CACHE_MAX = 256  # Cache normalized x[BM, C] in SMEM when C <= 256

# FP32 config: 4 warps = 128 threads
_WARPS_32 = 4
_THREADS_32 = _WARPS_32 * 32
_BM_32 = 32
_BI_32 = 32
_BK_32 = 16
_BN_32 = 64
_SX_STRIDE_32 = 20  # 32 x 20 floats
_SW1_STRIDE_32 = 36  # 16 x 36 floats (2 matrices side by side)
_SH_STRIDE_32 = 36  # 32 x 36 floats
_SW2_STRIDE_32 = 68  # 32 x 68 floats (16B aligned rows)

# Fixed worst-case SMEM sizes (<= 101,376 B RTX 4090 / SM120 opt-in limit)
_WORDS_16_CACHED_128 = 128 + 4 * _SLAB_WORDS_16 + _WORK_WORDS_16  # 8,320 words (33,280 B)
_WORDS_16_CACHED_256 = 128 + 8 * _SLAB_WORDS_16 + _WORK_WORDS_16  # 12,416 words (49,664 B)
_WORDS_16_STREAM = 128 + _SLAB_WORDS_16 + _WORK_WORDS_16  # 5,248 words (20,992 B)
# FP32: 64 + 32*20 + 2*(16*36) + 32*36 + 32*68 = 5184 words (20,736 B)
_WORDS_32 = 64 + _BM_32 * _SX_STRIDE_32 + 2 * (_BK_32 * _SW1_STRIDE_32) + _BM_32 * _SH_STRIDE_32 + _BI_32 * _SW2_STRIDE_32


def _make_trans_smem(words: int):
    @cute.struct
    class _TransSmem:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, words], 128]

    return _TransSmem


@cute.jit
def _compute_ln_stats(
    x_ptr: cutlass.Int64,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    x_s0: cutlass.Int64,
    x_s1: cutlass.Int64,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    bm: int,
    warps: int,
    in_dt: int,
    in_bytes: int,
    fast_variance: bool,
):
    # Compute LayerNorm statistics for this block's rows
    rows_per_warp = bm // warps
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    c_iters = (C + 31) // 32
    for rr in cutlass.range_constexpr(rows_per_warp):
        mr = warp * rows_per_warp + rr
        m = m0 + mr
        mean_val = cutlass.Float32(0.0)
        rstd_val = cutlass.Float32(0.0)
        if m < M:
            row_ptr = x_ptr + cutlass.Int64(m) * x_s0 * cutlass.Int64(in_bytes)
            sum_x = cutlass.Float32(0.0)
            sum_xx = cutlass.Float32(0.0)
            for ct_m in cutlass.range(c_iters, unroll=1):
                c_m = ct_m * 32 + lane
                if c_m < C:
                    v_m = ld_elem_f32(row_ptr + cutlass.Int64(c_m) * x_s1 * cutlass.Int64(in_bytes), in_dt)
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
                            row_ptr + cutlass.Int64(c_v) * x_s1 * cutlass.Int64(in_bytes), in_dt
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
def _trans_fill_sx_cached_vec(
    x_ptr: cutlass.Int64,
    sx_u32: cutlass.Int32,
    scale_ptr: cutlass.Int64,
    offset_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    x_s0: cutlass.Int64,
    sc_s0: cutlass.Int64,
    of_s0: cutlass.Int64,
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
    x_slabs: int,
):
    c0 = lane * 4
    in_c0 = c0 < C
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))

    sc0 = cutlass.Float32(1.0)
    sc1 = cutlass.Float32(1.0)
    sc2 = cutlass.Float32(1.0)
    sc3 = cutlass.Float32(1.0)
    of0 = cutlass.Float32(0.0)
    of1 = cutlass.Float32(0.0)
    of2 = cutlass.Float32(0.0)
    of3 = cutlass.Float32(0.0)
    if in_c0:
        if cutlass.const_expr(has_scale):
            sc0 = ld_elem_f32(scale_ptr + cutlass.Int64(c0 + 0) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc1 = ld_elem_f32(scale_ptr + cutlass.Int64(c0 + 1) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc2 = ld_elem_f32(scale_ptr + cutlass.Int64(c0 + 2) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
            sc3 = ld_elem_f32(scale_ptr + cutlass.Int64(c0 + 3) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
        if cutlass.const_expr(has_offset):
            of0 = ld_elem_f32(offset_ptr + cutlass.Int64(c0 + 0) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of1 = ld_elem_f32(offset_ptr + cutlass.Int64(c0 + 1) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of2 = ld_elem_f32(offset_ptr + cutlass.Int64(c0 + 2) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
            of3 = ld_elem_f32(offset_ptr + cutlass.Int64(c0 + 3) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)

    c1 = 128 + lane * 4
    in_c1 = c1 < C
    sc4 = cutlass.Float32(1.0)
    sc5 = cutlass.Float32(1.0)
    sc6 = cutlass.Float32(1.0)
    sc7 = cutlass.Float32(1.0)
    of4 = cutlass.Float32(0.0)
    of5 = cutlass.Float32(0.0)
    of6 = cutlass.Float32(0.0)
    of7 = cutlass.Float32(0.0)
    if cutlass.const_expr(x_slabs == 8):
        if in_c1:
            if cutlass.const_expr(has_scale):
                sc4 = ld_elem_f32(scale_ptr + cutlass.Int64(c1 + 0) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                sc5 = ld_elem_f32(scale_ptr + cutlass.Int64(c1 + 1) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                sc6 = ld_elem_f32(scale_ptr + cutlass.Int64(c1 + 2) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                sc7 = ld_elem_f32(scale_ptr + cutlass.Int64(c1 + 3) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
            if cutlass.const_expr(has_offset):
                of4 = ld_elem_f32(offset_ptr + cutlass.Int64(c1 + 0) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                of5 = ld_elem_f32(offset_ptr + cutlass.Int64(c1 + 1) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                of6 = ld_elem_f32(offset_ptr + cutlass.Int64(c1 + 2) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                of7 = ld_elem_f32(offset_ptr + cutlass.Int64(c1 + 3) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)

    slab = lane >> 3
    half_in_slab = lane & 7
    chk = half_in_slab >> 1
    sub_half = half_in_slab & 1
    c0_byte = cutlass.Int64(c0) * cutlass.Int64(2)
    c1_byte = cutlass.Int64(c1) * cutlass.Int64(2)

    for rr in cutlass.range_constexpr(8):
        mr = warp * 8 + rr
        m = m0 + mr
        swz_c = chk ^ ((mr >> 1) & 3)
        smem_addr0 = sx_u32 + slab * 4096 + mr * 64 + swz_c * 16 + sub_half * 8
        smem_addr1 = smem_addr0 + 4 * 4096
        p01 = cutlass.Int32(0)
        p23 = cutlass.Int32(0)
        p45 = cutlass.Int32(0)
        p67 = cutlass.Int32(0)
        if m < M:
            row_ptr = x_ptr + cutlass.Int64(m) * x_s0 * cutlass.Int64(2)
            x0 = cutlass.Float32(0.0)
            x1 = cutlass.Float32(0.0)
            x2 = cutlass.Float32(0.0)
            x3 = cutlass.Float32(0.0)
            if in_c0:
                w0, w1 = ld_global_v2_b32(row_ptr + c0_byte)
                x0, x1 = unpack_halfx2_f32(w0, in_dt)
                x2, x3 = unpack_halfx2_f32(w1, in_dt)
            x4 = cutlass.Float32(0.0)
            x5 = cutlass.Float32(0.0)
            x6 = cutlass.Float32(0.0)
            x7 = cutlass.Float32(0.0)
            if cutlass.const_expr(x_slabs == 8):
                if in_c1:
                    w2, w3 = ld_global_v2_b32(row_ptr + c1_byte)
                    x4, x5 = unpack_halfx2_f32(w2, in_dt)
                    x6, x7 = unpack_halfx2_f32(w3, in_dt)
            sx_loc = x0 + x1 + x2 + x3
            if cutlass.const_expr(x_slabs == 8):
                sx_loc = sx_loc + (x4 + x5 + x6 + x7)
            mean_v = warp_sum_f32(sx_loc) * inv_c
            var_v = cutlass.Float32(0.0)
            if cutlass.const_expr(fast_variance):
                sxx_loc = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                if cutlass.const_expr(x_slabs == 8):
                    sxx_loc = sxx_loc + (x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7)
                var_v = max_f32(warp_sum_f32(sxx_loc) * inv_c - mean_v * mean_v, cutlass.Float32(0.0))
            else:
                d_sq = cutlass.Float32(0.0)
                if in_c0:
                    d0, d1, d2, d3 = x0 - mean_v, x1 - mean_v, x2 - mean_v, x3 - mean_v
                    d_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                if cutlass.const_expr(x_slabs == 8):
                    if in_c1:
                        d4, d5, d6, d7 = x4 - mean_v, x5 - mean_v, x6 - mean_v, x7 - mean_v
                        d_sq = d_sq + (d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7)
                var_v = warp_sum_f32(d_sq) * inv_c
            rstd_v = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var_v + eps))
            if in_c0:
                p01 = pack_halfx2_f32((x0 - mean_v) * rstd_v * sc0 + of0, (x1 - mean_v) * rstd_v * sc1 + of1, w_dt)
                p23 = pack_halfx2_f32((x2 - mean_v) * rstd_v * sc2 + of2, (x3 - mean_v) * rstd_v * sc3 + of3, w_dt)
            if cutlass.const_expr(x_slabs == 8):
                if in_c1:
                    p45 = pack_halfx2_f32((x4 - mean_v) * rstd_v * sc4 + of4, (x5 - mean_v) * rstd_v * sc5 + of5, w_dt)
                    p67 = pack_halfx2_f32((x6 - mean_v) * rstd_v * sc6 + of6, (x7 - mean_v) * rstd_v * sc7 + of7, w_dt)
        st_shared_v2_b32(smem_addr0, p01, p23)
        if cutlass.const_expr(x_slabs == 8):
            st_shared_v2_b32(smem_addr1, p45, p67)
    cute.arch.sync_threads()


@cute.jit
def _trans_compute_ln_stats_vec(
    x_ptr: cutlass.Int64,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    x_s0: cutlass.Int64,
    x_s1: cutlass.Int64,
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
            row_ptr = x_ptr + cutlass.Int64(m) * x_s0 * cutlass.Int64(2)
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
                c_iters1 = (C + 31) // 32
                for ct_m1 in cutlass.range(c_iters1, unroll=1):
                    c_m1 = ct_m1 * 32 + lane
                    if c_m1 < C:
                        v_m = ld_elem_f32(row_ptr + cutlass.Int64(c_m1) * x_s1 * cutlass.Int64(2), in_dt)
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
                    c_iters1v = (C + 31) // 32
                    for ct_v1 in cutlass.range(c_iters1v, unroll=1):
                        c_v1 = ct_v1 * 32 + lane
                        if c_v1 < C:
                            v_v = ld_elem_f32(row_ptr + cutlass.Int64(c_v1) * x_s1 * cutlass.Int64(2), in_dt)
                            d_v = v_v - mean_val
                            sum_sq = sum_sq + d_v * d_v
                var = warp_sum_f32(sum_sq) * inv_c
            rstd_val = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var + eps))
        if lane == 0:
            st_shared_f32(smean_u32 + mr * 4, mean_val)
            st_shared_f32(srstd_u32 + mr * 4, rstd_val)
    cute.arch.sync_threads()


@cute.jit
def _trans_fill_sx_slab(
    x_ptr: cutlass.Int64,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    sx_slab_u32: cutlass.Int32,
    scale_ptr: cutlass.Int64,
    offset_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    x_s0: cutlass.Int64,
    x_s1: cutlass.Int64,
    sc_s0: cutlass.Int64,
    of_s0: cutlass.Int64,
    m0: cutlass.Int32,
    c0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    w1_dt: int,
    scale_dt: int,
    offset_dt: int,
    scale_bytes: int,
    offset_bytes: int,
    has_scale: bool,
    has_offset: bool,
    vec_x: bool,
):
    if cutlass.const_expr(vec_x):
        for it in cutlass.range_constexpr(2):
            v_idx = tidx + it * _THREADS_16
            mr = v_idx >> 3
            sub8 = v_idx & 7
            chk = sub8 >> 1
            sub_half = sub8 & 1
            swz_c = chk ^ ((mr >> 1) & 3)
            smem_addr = sx_slab_u32 + mr * 64 + swz_c * 16 + sub_half * 8
            m_glob = m0 + mr
            c_glob = c0 + sub8 * 4
            p01 = cutlass.Int32(0)
            p23 = cutlass.Int32(0)
            if m_glob < M and c_glob < C:
                w0, w1 = ld_global_v2_b32(
                    x_ptr + (cutlass.Int64(m_glob) * x_s0 + cutlass.Int64(c_glob)) * cutlass.Int64(2)
                )
                x0, x1 = unpack_halfx2_f32(w0, in_dt)
                x2, x3 = unpack_halfx2_f32(w1, in_dt)
                mean_r = ld_shared_f32(smean_u32 + mr * 4)
                rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                v0 = (x0 - mean_r) * rstd_r
                v1 = (x1 - mean_r) * rstd_r
                v2 = (x2 - mean_r) * rstd_r
                v3 = (x3 - mean_r) * rstd_r
                if cutlass.const_expr(has_scale):
                    c64 = cutlass.Int64(c_glob)
                    v0 = v0 * ld_elem_f32(scale_ptr + (c64 + cutlass.Int64(0)) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                    v1 = v1 * ld_elem_f32(scale_ptr + (c64 + cutlass.Int64(1)) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                    v2 = v2 * ld_elem_f32(scale_ptr + (c64 + cutlass.Int64(2)) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                    v3 = v3 * ld_elem_f32(scale_ptr + (c64 + cutlass.Int64(3)) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                if cutlass.const_expr(has_offset):
                    c64o = cutlass.Int64(c_glob)
                    v0 = v0 + ld_elem_f32(offset_ptr + (c64o + cutlass.Int64(0)) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                    v1 = v1 + ld_elem_f32(offset_ptr + (c64o + cutlass.Int64(1)) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                    v2 = v2 + ld_elem_f32(offset_ptr + (c64o + cutlass.Int64(2)) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                    v3 = v3 + ld_elem_f32(offset_ptr + (c64o + cutlass.Int64(3)) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                p01 = pack_halfx2_f32(v0, v1, w1_dt)
                p23 = pack_halfx2_f32(v2, v3, w1_dt)
            st_shared_v2_b32(smem_addr, p01, p23)
    else:
        for it_x in cutlass.range_constexpr(8):
            fl_x = tidx + it_x * _THREADS_16
            mr_x = fl_x >> 5
            mk_x = fl_x & 31
            mx16 = m0 + mr_x
            cx16 = c0 + mk_x
            val_s = cutlass.Float32(0.0)
            if mx16 < M and cx16 < C:
                vx = ld_elem_f32(
                    x_ptr + (cutlass.Int64(mx16) * x_s0 + cutlass.Int64(cx16) * x_s1) * cutlass.Int64(2), in_dt
                )
                mean_r16 = ld_shared_f32(smean_u32 + mr_x * 4)
                rstd_r16 = ld_shared_f32(srstd_u32 + mr_x * 4)
                vn = (vx - mean_r16) * rstd_r16
                if cutlass.const_expr(has_scale):
                    vn = vn * ld_elem_f32(scale_ptr + cutlass.Int64(cx16) * sc_s0 * cutlass.Int64(scale_bytes), scale_dt)
                if cutlass.const_expr(has_offset):
                    vn = vn + ld_elem_f32(offset_ptr + cutlass.Int64(cx16) * of_s0 * cutlass.Int64(offset_bytes), offset_dt)
                val_s = vn
            swz_c = (mk_x >> 3) ^ ((mr_x >> 1) & 3)
            st_shared_half_from_f32(sx_slab_u32 + mr_x * 64 + swz_c * 16 + (mk_x & 7) * 2, val_s, w1_dt)


@cute.jit
def _trans_load_w1_async(
    w1_ptr: cutlass.Int64,
    sw1g_u32: cutlass.Int32,
    sw1u_u32: cutlass.Int32,
    c0: cutlass.Int32,
    i0: cutlass.Int32,
    C: cutlass.Int32,
    inter_dim: cutlass.Int32,
    w1_s0: cutlass.Int64,
    w1_s1: cutlass.Int64,
    tidx: cutlass.Int32,
):
    k_loc = tidx >> 3
    n_chunk = tidx & 7
    swz_c = n_chunk ^ (k_loc & 7)
    smem_off = (k_loc * 8 + swz_c) * 16
    ck = c0 + k_loc
    ci = i0 + n_chunk * 8
    in_bounds = (ck < C) and (ci < inter_dim)
    safe_ck = cutlass.Int64(ck) if in_bounds else cutlass.Int64(0)
    safe_ci = cutlass.Int64(ci) if in_bounds else cutlass.Int64(0)
    valid_i32 = cutlass.Int32(1) if in_bounds else cutlass.Int32(0)
    base = w1_ptr + (safe_ck * w1_s0 + safe_ci) * cutlass.Int64(2)
    cp_async_cg_16_pred(sw1g_u32 + smem_off, base, valid_i32)
    cp_async_cg_16_pred(sw1u_u32 + smem_off, base + w1_s1 * cutlass.Int64(2), valid_i32)


@cute.jit
def _trans_load_w1_scalar(
    w1_ptr: cutlass.Int64,
    sw1g_u32: cutlass.Int32,
    sw1u_u32: cutlass.Int32,
    c0: cutlass.Int32,
    i0: cutlass.Int32,
    C: cutlass.Int32,
    inter_dim: cutlass.Int32,
    w1_s0: cutlass.Int64,
    w1_s1: cutlass.Int64,
    w1_s2: cutlass.Int64,
    w1_dt: int,
    tidx: cutlass.Int32,
):
    w1_1_bytes = w1_s1 * cutlass.Int64(2)
    for it_w in cutlass.range_constexpr(8):
        flat_w = tidx + it_w * _THREADS_16
        nk = flat_w >> 6
        nc = flat_w & 63
        cw = c0 + nk
        iw = i0 + nc
        vg = cutlass.Float32(0.0)
        vu = cutlass.Float32(0.0)
        if cw < C and iw < inter_dim:
            base = w1_ptr + (cutlass.Int64(cw) * w1_s0 + cutlass.Int64(iw) * w1_s2) * cutlass.Int64(2)
            vg = ld_elem_f32(base, w1_dt)
            vu = ld_elem_f32(base + w1_1_bytes, w1_dt)
        swz_c = (nc >> 3) ^ (nk & 7)
        smem_off = (nk * 8 + swz_c) * 16 + (nc & 7) * 2
        st_shared_half_from_f32(sw1g_u32 + smem_off, vg, w1_dt)
        st_shared_half_from_f32(sw1u_u32 + smem_off, vu, w1_dt)


@cute.jit
def _trans_s1_mma_k32(
    sx_slab_u32: cutlass.Int32,
    sw1g_u32: cutlass.Int32,
    sw1u_u32: cutlass.Int32,
    acc_g: cute.Tensor,
    acc_u: cute.Tensor,
    warp_r1: cutlass.Int32,
    warp_i1: cutlass.Int32,
    lane: cutlass.Int32,
    w1_dt: int,
):
    bk_sub = lane & 15
    lane_hi = lane >> 4
    ar_loc = warp_r1 * 16 + bk_sub
    n_chunk_base = warp_i1 * 4 + lane_hi
    for ks in cutlass.range_constexpr(2):
        k_chunk = ks * 2 + lane_hi
        a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
            sx_slab_u32 + (ar_loc * 4 + (k_chunk ^ ((ar_loc >> 1) & 3))) * 16
        )
        bk0 = ks * 16 + bk_sub
        bk_swz = bk0 & 7
        off_b0 = (bk0 * 8 + (n_chunk_base ^ bk_swz)) * 16
        off_b1 = (bk0 * 8 + ((n_chunk_base + 2) ^ bk_swz)) * 16
        g00, g01, g10, g11 = ldmatrix_m8n8_x4_trans_b16(sw1g_u32 + off_b0)
        g20, g21, g30, g31 = ldmatrix_m8n8_x4_trans_b16(sw1g_u32 + off_b1)
        u00, u01, u10, u11 = ldmatrix_m8n8_x4_trans_b16(sw1u_u32 + off_b0)
        u20, u21, u30, u31 = ldmatrix_m8n8_x4_trans_b16(sw1u_u32 + off_b1)

        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, g00, g01, acc_g[0], acc_g[1], acc_g[2], acc_g[3])
        acc_g[0], acc_g[1], acc_g[2], acc_g[3] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, g10, g11, acc_g[4], acc_g[5], acc_g[6], acc_g[7])
        acc_g[4], acc_g[5], acc_g[6], acc_g[7] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, g20, g21, acc_g[8], acc_g[9], acc_g[10], acc_g[11])
        acc_g[8], acc_g[9], acc_g[10], acc_g[11] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, g30, g31, acc_g[12], acc_g[13], acc_g[14], acc_g[15])
        acc_g[12], acc_g[13], acc_g[14], acc_g[15] = dg0, dg1, dg2, dg3

        du0, du1, du2, du3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, u00, u01, acc_u[0], acc_u[1], acc_u[2], acc_u[3])
        acc_u[0], acc_u[1], acc_u[2], acc_u[3] = du0, du1, du2, du3
        du0, du1, du2, du3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, u10, u11, acc_u[4], acc_u[5], acc_u[6], acc_u[7])
        acc_u[4], acc_u[5], acc_u[6], acc_u[7] = du0, du1, du2, du3
        du0, du1, du2, du3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, u20, u21, acc_u[8], acc_u[9], acc_u[10], acc_u[11])
        acc_u[8], acc_u[9], acc_u[10], acc_u[11] = du0, du1, du2, du3
        du0, du1, du2, du3 = mma_m16n8k16_f32(w1_dt, a0, a1, a2, a3, u30, u31, acc_u[12], acc_u[13], acc_u[14], acc_u[15])
        acc_u[12], acc_u[13], acc_u[14], acc_u[15] = du0, du1, du2, du3


@cute.jit
def _trans_load_w2_async(
    w2_ptr: cutlass.Int64,
    sw2_u32: cutlass.Int32,
    i0_slab: cutlass.Int32,
    n0: cutlass.Int32,
    inter_dim: cutlass.Int32,
    C: cutlass.Int32,
    w2_s0: cutlass.Int64,
    tidx: cutlass.Int32,
):
    k_loc = tidx >> 3
    n_chunk = tidx & 7
    swz_c = n_chunk ^ (k_loc & 7)
    smem_off = (k_loc * 8 + swz_c) * 16
    ii = i0_slab + k_loc
    ii_ok = ii < inter_dim

    c_lo = n0 + n_chunk * 8
    ok_lo = ii_ok and (c_lo < C)
    sii_lo = cutlass.Int64(ii) if ok_lo else cutlass.Int64(0)
    sc_lo = cutlass.Int64(c_lo) if ok_lo else cutlass.Int64(0)
    val_lo = cutlass.Int32(1) if ok_lo else cutlass.Int32(0)
    cp_async_cg_16_pred(sw2_u32 + smem_off, w2_ptr + (sii_lo * w2_s0 + sc_lo) * cutlass.Int64(2), val_lo)

    c_hi = n0 + 64 + n_chunk * 8
    ok_hi = ii_ok and (c_hi < C)
    sii_hi = cutlass.Int64(ii) if ok_hi else cutlass.Int64(0)
    sc_hi = cutlass.Int64(c_hi) if ok_hi else cutlass.Int64(0)
    val_hi = cutlass.Int32(1) if ok_hi else cutlass.Int32(0)
    cp_async_cg_16_pred(sw2_u32 + 4096 + smem_off, w2_ptr + (sii_hi * w2_s0 + sc_hi) * cutlass.Int64(2), val_hi)


@cute.jit
def _trans_load_w2_scalar(
    w2_ptr: cutlass.Int64,
    sw2_u32: cutlass.Int32,
    i0_slab: cutlass.Int32,
    n0: cutlass.Int32,
    inter_dim: cutlass.Int32,
    C: cutlass.Int32,
    w2_s0: cutlass.Int64,
    w2_s1: cutlass.Int64,
    w2_dt: int,
    tidx: cutlass.Int32,
):
    for it_w in cutlass.range_constexpr(16):
        flat_w = tidx + it_w * _THREADS_16
        ki = flat_w >> 7
        nc = flat_w & 127
        ii = i0_slab + ki
        c_glob = n0 + nc
        vw = cutlass.Float32(0.0)
        if ii < inter_dim and c_glob < C:
            vw = ld_elem_f32(w2_ptr + (cutlass.Int64(ii) * w2_s0 + cutlass.Int64(c_glob)) * cutlass.Int64(2), w2_dt)
        half = nc >> 6
        nc_sub = nc & 63
        swz_c = (nc_sub >> 3) ^ (ki & 7)
        st_shared_half_from_f32(sw2_u32 + half * 4096 + (ki * 8 + swz_c) * 16 + (nc_sub & 7) * 2, vw, w2_dt)


@cute.jit
def _trans_s2_mma_k32(
    sh_slab_u32: cutlass.Int32,
    sw2_half_u32: cutlass.Int32,
    acc_out: cute.Tensor,
    warp_r2: cutlass.Int32,
    wc_sub: cutlass.Int32,
    lane: cutlass.Int32,
    w2_dt: int,
):
    bk_sub = lane & 15
    lane_hi = lane >> 4
    n_chunk_base = wc_sub * 4 + lane_hi
    ar_sub = warp_r2 * 32 + bk_sub
    for ks in cutlass.range_constexpr(2):
        bk0 = ks * 16 + bk_sub
        bk_swz = bk0 & 7
        b00, b01, b10, b11 = ldmatrix_m8n8_x4_trans_b16(
            sw2_half_u32 + (bk0 * 8 + (n_chunk_base ^ bk_swz)) * 16
        )
        b20, b21, b30, b31 = ldmatrix_m8n8_x4_trans_b16(
            sw2_half_u32 + (bk0 * 8 + ((n_chunk_base + 2) ^ bk_swz)) * 16
        )
        k_chunk = ks * 2 + lane_hi
        for mi2 in cutlass.range_constexpr(2):
            ar_loc = ar_sub + mi2 * 16
            a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
                sh_slab_u32 + (ar_loc * 4 + (k_chunk ^ ((ar_loc >> 1) & 3))) * 16
            )
            kb = mi2 * 16
            do0, do1, do2, do3 = mma_m16n8k16_f32(w2_dt, a0, a1, a2, a3, b00, b01, acc_out[kb + 0], acc_out[kb + 1], acc_out[kb + 2], acc_out[kb + 3])
            acc_out[kb + 0], acc_out[kb + 1], acc_out[kb + 2], acc_out[kb + 3] = do0, do1, do2, do3
            do0, do1, do2, do3 = mma_m16n8k16_f32(w2_dt, a0, a1, a2, a3, b10, b11, acc_out[kb + 4], acc_out[kb + 5], acc_out[kb + 6], acc_out[kb + 7])
            acc_out[kb + 4], acc_out[kb + 5], acc_out[kb + 6], acc_out[kb + 7] = do0, do1, do2, do3
            do0, do1, do2, do3 = mma_m16n8k16_f32(w2_dt, a0, a1, a2, a3, b20, b21, acc_out[kb + 8], acc_out[kb + 9], acc_out[kb + 10], acc_out[kb + 11])
            acc_out[kb + 8], acc_out[kb + 9], acc_out[kb + 10], acc_out[kb + 11] = do0, do1, do2, do3
            do0, do1, do2, do3 = mma_m16n8k16_f32(w2_dt, a0, a1, a2, a3, b30, b31, acc_out[kb + 12], acc_out[kb + 13], acc_out[kb + 14], acc_out[kb + 15])
            acc_out[kb + 12], acc_out[kb + 13], acc_out[kb + 14], acc_out[kb + 15] = do0, do1, do2, do3


class _TransitionKernel:
    """Fused LayerNorm -> gated transition -> projection (+ optional residual)."""

    def __init__(
        self,
        in_dt: int,
        w1_dt: int,
        w2_dt: int,
        out_dt: int,
        scale_dt: int,
        offset_dt: int,
        has_scale: bool,
        has_offset: bool,
        swish: bool,
        fast_variance: bool,
        apply_residual: bool,
        x_slabs: int,
        vec_x: bool = False,
        vec_w: bool = False,
        vec_out: bool = False,
    ):
        self.in_dt = int(in_dt)
        self.w1_dt = int(w1_dt)
        self.w2_dt = int(w2_dt)
        self.out_dt = int(out_dt)
        self.scale_dt = int(scale_dt)
        self.offset_dt = int(offset_dt)
        self.has_scale = bool(has_scale)
        self.has_offset = bool(has_offset)
        self.swish = bool(swish)
        self.fast_variance = bool(fast_variance)
        self.apply_residual = bool(apply_residual)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.x_slabs = 0 if self.is_fp32 else int(x_slabs)
        self.vec_x = bool(vec_x)
        self.vec_w = bool(vec_w)
        self.vec_out = bool(vec_out)
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.threads = _THREADS_32 if self.is_fp32 else _THREADS_16
        self.warps = _WARPS_32 if self.is_fp32 else _WARPS_16
        if self.is_fp32:
            self.words = _WORDS_32
        elif self.x_slabs == 8:
            self.words = _WORDS_16_CACHED_256
        elif self.x_slabs == 4:
            self.words = _WORDS_16_CACHED_128
        else:
            self.words = _WORDS_16_STREAM
        self.in_bytes = 4 if self.in_dt == DTYPE_FP32 else 2
        self.w1_bytes = 4 if self.w1_dt == DTYPE_FP32 else 2
        self.w2_bytes = 4 if self.w2_dt == DTYPE_FP32 else 2
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.scale_bytes = 4 if self.scale_dt == DTYPE_FP32 else 2
        self.offset_bytes = 4 if self.offset_dt == DTYPE_FP32 else 2
        self.storage = None

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w1_ptr: cutlass.Int64,
        w2_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        C: cutlass.Int32,
        inter_dim: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        sc_s0: cutlass.Int64,
        of_s0: cutlass.Int64,
        w1_s0: cutlass.Int64,
        w1_s1: cutlass.Int64,
        w1_s2: cutlass.Int64,
        w2_s0: cutlass.Int64,
        w2_s1: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        grid_m: cutlass.Int32,
        grid_n: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_trans_smem(self.words)
        if cutlass.const_expr(self.is_fp32):
            self.kernel_fp32(
                x_ptr,
                scale_ptr,
                offset_ptr,
                w1_ptr,
                w2_ptr,
                out_ptr,
                M,
                C,
                inter_dim,
                eps,
                x_s0,
                x_s1,
                sc_s0,
                of_s0,
                w1_s0,
                w1_s1,
                w1_s2,
                w2_s0,
                w2_s1,
                o_s0,
                o_s1,
            ).launch(grid=[grid_m, grid_n, 1], block=[self.threads, 1, 1], stream=stream)
        else:
            self.kernel_fp16(
                x_ptr,
                scale_ptr,
                offset_ptr,
                w1_ptr,
                w2_ptr,
                out_ptr,
                M,
                C,
                inter_dim,
                eps,
                x_s0,
                x_s1,
                sc_s0,
                of_s0,
                w1_s0,
                w1_s1,
                w1_s2,
                w2_s0,
                w2_s1,
                o_s0,
                o_s1,
            ).launch(grid=[grid_m, grid_n, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel_fp32(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w1_ptr: cutlass.Int64,
        w2_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        C: cutlass.Int32,
        inter_dim: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        sc_s0: cutlass.Int64,
        of_s0: cutlass.Int64,
        w1_s0: cutlass.Int64,
        w1_s1: cutlass.Int64,
        w1_s2: cutlass.Int64,
        w2_s0: cutlass.Int64,
        w2_s1: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, pid_n, _ = cute.arch.block_idx()

        m0 = pid_m * self.bm
        n0 = pid_n * self.bn
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        smean_u32 = smem_u32
        srstd_u32 = smem_u32 + self.bm * 4
        rest_u32 = smem_u32 + self.bm * 8

        _compute_ln_stats(
            x_ptr, smean_u32, srstd_u32, M, C, eps, x_s0, x_s1, m0, warp, lane,
            self.bm, self.warps, self.in_dt, self.in_bytes, self.fast_variance,
        )

        i_tiles = (inter_dim + 31) // 32
        fp32_warp_r = warp // 2
        fp32_warp_i = warp & 1
        fp32_warp_c = warp & 1
        fp32_tr = lane >> 2
        fp32_tc = lane & 3
        fp32_col_loc = fp32_warp_i * 16 + fp32_tc * 4
        fp32_r_lo = fp32_warp_r * 16 + fp32_tr
        fp32_r_hi = fp32_r_lo + 8
        fp32_tr2 = lane >> 3
        fp32_tc2 = lane & 7
        fp32_cb2 = fp32_warp_c * 32 + fp32_tc2 * 4

        sx_u32 = rest_u32
        sw1g_u32 = sx_u32 + (_BM_32 * _SX_STRIDE_32) * 4
        sw1u_u32 = sw1g_u32 + (_BK_32 * _SW1_STRIDE_32) * 4
        sh_u32 = sw1u_u32 + (_BK_32 * _SW1_STRIDE_32) * 4
        sw2_u32 = sh_u32 + (_BM_32 * _SH_STRIDE_32) * 4

        acc_out32 = cute.make_rmem_tensor((16,), cutlass.Float32)
        acc_out32.fill(0.0)
        c_tiles = (C + _BK_32 - 1) // _BK_32

        for i_blk in cutlass.range(i_tiles, unroll=1):
            i0 = i_blk * _BI_32
            acc_g = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_u = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_g.fill(0.0)
            acc_u.fill(0.0)

            for c_blk in cutlass.range(c_tiles, unroll=1):
                c0 = c_blk * _BK_32
                # Load & normalize [32, 16] X -> sX
                for it1_x in cutlass.range_constexpr(4):
                    fl1_x = tidx + it1_x * _THREADS_32
                    mr1 = fl1_x // _BK_32
                    mk1 = fl1_x % _BK_32
                    mx32 = m0 + mr1
                    cx32 = c0 + mk1
                    val32 = cutlass.Float32(0.0)
                    if mx32 < M and cx32 < C:
                        vx32 = ld_elem_f32(
                            x_ptr + (cutlass.Int64(mx32) * x_s0 + cutlass.Int64(cx32) * x_s1) * cutlass.Int64(4),
                            self.in_dt,
                        )
                        mean_r32 = ld_shared_f32(smean_u32 + mr1 * 4)
                        rstd_r32 = ld_shared_f32(srstd_u32 + mr1 * 4)
                        vn32 = (vx32 - mean_r32) * rstd_r32
                        if cutlass.const_expr(self.has_scale):
                            vn32 = vn32 * ld_elem_f32(
                                scale_ptr + cutlass.Int64(cx32) * sc_s0 * cutlass.Int64(self.scale_bytes),
                                self.scale_dt,
                            )
                        if cutlass.const_expr(self.has_offset):
                            vn32 = vn32 + ld_elem_f32(
                                offset_ptr + cutlass.Int64(cx32) * of_s0 * cutlass.Int64(self.offset_bytes),
                                self.offset_dt,
                            )
                        val32 = vn32
                    st_shared_f32(sx_u32 + (mr1 * _SX_STRIDE_32 + mk1) * 4, val32)

                # Load [16, 32] W1 gate & up -> sW1g, sW1u
                for it1_w in cutlass.range_constexpr(4):
                    fl1_w = tidx + it1_w * _THREADS_32
                    ck1 = fl1_w // _BI_32
                    ci1 = fl1_w % _BI_32
                    cw1 = c0 + ck1
                    ii1 = i0 + ci1
                    vg1 = cutlass.Float32(0.0)
                    vu1 = cutlass.Float32(0.0)
                    if cw1 < C and ii1 < inter_dim:
                        base_w1_1 = w1_ptr + (cutlass.Int64(cw1) * w1_s0 + cutlass.Int64(ii1) * w1_s2) * cutlass.Int64(
                            self.w1_bytes
                        )
                        vg1 = ld_elem_f32(base_w1_1, self.w1_dt)
                        vu1 = ld_elem_f32(base_w1_1 + w1_s1 * cutlass.Int64(self.w1_bytes), self.w1_dt)
                    st_shared_f32(sw1g_u32 + (ck1 * _SW1_STRIDE_32 + ci1) * 4, vg1)
                    st_shared_f32(sw1u_u32 + (ck1 * _SW1_STRIDE_32 + ci1) * 4, vu1)

                cute.arch.sync_threads()

                # 4 warps = 2x2 over [32, 32], each warp handles [16, 16]: tr=lane>>2 (0..7), tc=lane&3 (0..3)
                for kk1 in cutlass.range_constexpr(_BK_32):
                    a_lo = ld_shared_f32(sx_u32 + (fp32_r_lo * _SX_STRIDE_32 + kk1) * 4)
                    a_hi = ld_shared_f32(sx_u32 + (fp32_r_hi * _SX_STRIDE_32 + kk1) * 4)
                    g1_0, g1_1, g1_2, g1_3 = ld_shared_v4_b32(sw1g_u32 + (kk1 * _SW1_STRIDE_32 + fp32_col_loc) * 4)
                    u1_0, u1_1, u1_2, u1_3 = ld_shared_v4_b32(sw1u_u32 + (kk1 * _SW1_STRIDE_32 + fp32_col_loc) * 4)
                    gf0, gf1, gf2, gf3 = i32_as_f32(g1_0), i32_as_f32(g1_1), i32_as_f32(g1_2), i32_as_f32(g1_3)
                    uf0, uf1, uf2, uf3 = i32_as_f32(u1_0), i32_as_f32(u1_1), i32_as_f32(u1_2), i32_as_f32(u1_3)
                    acc_g[0] = acc_g[0] + a_lo * gf0
                    acc_g[1] = acc_g[1] + a_lo * gf1
                    acc_g[2] = acc_g[2] + a_lo * gf2
                    acc_g[3] = acc_g[3] + a_lo * gf3
                    acc_g[4] = acc_g[4] + a_hi * gf0
                    acc_g[5] = acc_g[5] + a_hi * gf1
                    acc_g[6] = acc_g[6] + a_hi * gf2
                    acc_g[7] = acc_g[7] + a_hi * gf3
                    acc_u[0] = acc_u[0] + a_lo * uf0
                    acc_u[1] = acc_u[1] + a_lo * uf1
                    acc_u[2] = acc_u[2] + a_lo * uf2
                    acc_u[3] = acc_u[3] + a_lo * uf3
                    acc_u[4] = acc_u[4] + a_hi * uf0
                    acc_u[5] = acc_u[5] + a_hi * uf1
                    acc_u[6] = acc_u[6] + a_hi * uf2
                    acc_u[7] = acc_u[7] + a_hi * uf3

                cute.arch.sync_threads()

            # Write activated h = act(g) * u into sH[32, 32] (sigmoid when swish=False; zero when ii >= I)
            for q1 in cutlass.range_constexpr(4):
                col_h = i0 + fp32_col_loc + q1
                g_lo = round_to_dtype_f32(acc_g[q1], self.in_dt)
                u_lo = round_to_dtype_f32(acc_u[q1], self.in_dt)
                act_lo = silu_f32(g_lo) if cutlass.const_expr(self.swish) else sigmoid_f32(g_lo)
                h_lo = (act_lo * u_lo) if col_h < inter_dim else cutlass.Float32(0.0)
                st_shared_f32(sh_u32 + (fp32_r_lo * _SH_STRIDE_32 + fp32_col_loc + q1) * 4, h_lo)
                g_hi = round_to_dtype_f32(acc_g[4 + q1], self.in_dt)
                u_hi = round_to_dtype_f32(acc_u[4 + q1], self.in_dt)
                act_hi = silu_f32(g_hi) if cutlass.const_expr(self.swish) else sigmoid_f32(g_hi)
                h_hi = (act_hi * u_hi) if col_h < inter_dim else cutlass.Float32(0.0)
                st_shared_f32(sh_u32 + (fp32_r_hi * _SH_STRIDE_32 + fp32_col_loc + q1) * 4, h_hi)

            # Load W2[32, 64] -> sW2
            for it_w2 in cutlass.range_constexpr(16):  # 32 * 64 = 2048 elems -> 16/thread
                fl_w2 = tidx + it_w2 * _THREADS_32
                ki2 = fl_w2 // _BN_32
                nc2 = fl_w2 % _BN_32
                ii2 = i0 + ki2
                n2 = n0 + nc2
                vw2 = cutlass.Float32(0.0)
                if ii2 < inter_dim and n2 < C:
                    vw2 = ld_elem_f32(
                        w2_ptr + (cutlass.Int64(ii2) * w2_s0 + cutlass.Int64(n2) * w2_s1) * cutlass.Int64(self.w2_bytes),
                        self.w2_dt,
                    )
                st_shared_f32(sw2_u32 + (ki2 * _SW2_STRIDE_32 + nc2) * 4, vw2)

            cute.arch.sync_threads()

            # Multiply sH[32, 32] @ sW2[32, 64] -> acc_out32[16] (2x2 warps, 4x4 per thread)
            for kk2 in cutlass.range_constexpr(_BI_32):
                w0_i, w1_i, w2_i, w3_i = ld_shared_v4_b32(sw2_u32 + (kk2 * _SW2_STRIDE_32 + fp32_cb2) * 4)
                b0, b1, b2, b3 = i32_as_f32(w0_i), i32_as_f32(w1_i), i32_as_f32(w2_i), i32_as_f32(w3_i)
                for rr2 in cutlass.range_constexpr(4):
                    mr2 = fp32_warp_r * 16 + rr2 * 4 + fp32_tr2
                    a = ld_shared_f32(sh_u32 + (mr2 * _SH_STRIDE_32 + kk2) * 4)
                    b_out2 = rr2 * 4
                    acc_out32[b_out2 + 0] = acc_out32[b_out2 + 0] + a * b0
                    acc_out32[b_out2 + 1] = acc_out32[b_out2 + 1] + a * b1
                    acc_out32[b_out2 + 2] = acc_out32[b_out2 + 2] + a * b2
                    acc_out32[b_out2 + 3] = acc_out32[b_out2 + 3] + a * b3

            cute.arch.sync_threads()

        # Epilogue FP32
        ep32_col_base = n0 + fp32_cb2
        for ep_rr in cutlass.range_constexpr(4):
            ep_m = m0 + fp32_warp_r * 16 + ep_rr * 4 + fp32_tr2
            if ep_m < M:
                ep32_row_out = out_ptr + cutlass.Int64(ep_m) * o_s0 * cutlass.Int64(self.out_bytes)
                ep32_row_x = x_ptr + cutlass.Int64(ep_m) * x_s0 * cutlass.Int64(self.in_bytes)
                ep_base = ep_rr * 4
                for ep_coff in cutlass.range_constexpr(4):
                    ep_col = ep32_col_base + ep_coff
                    if ep_col < C:
                        ep_val = round_to_dtype_f32(acc_out32[ep_base + ep_coff], self.out_dt)
                        if cutlass.const_expr(self.apply_residual):
                            ep_val = ep_val + ld_elem_f32(
                                ep32_row_x + cutlass.Int64(ep_col) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                            )
                        st_elem_f32(
                            ep32_row_out + cutlass.Int64(ep_col) * o_s1 * cutlass.Int64(self.out_bytes),
                            ep_val,
                            self.out_dt,
                        )

    @cute.kernel
    def kernel_fp16(
        self,
        x_ptr: cutlass.Int64,
        scale_ptr: cutlass.Int64,
        offset_ptr: cutlass.Int64,
        w1_ptr: cutlass.Int64,
        w2_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        C: cutlass.Int32,
        inter_dim: cutlass.Int32,
        eps: cutlass.Float32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        sc_s0: cutlass.Int64,
        of_s0: cutlass.Int64,
        w1_s0: cutlass.Int64,
        w1_s1: cutlass.Int64,
        w1_s2: cutlass.Int64,
        w2_s0: cutlass.Int64,
        w2_s1: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, pid_n, _ = cute.arch.block_idx()

        m0 = pid_m * _BM_16
        n0 = pid_n * _BN_16
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        smean_u32 = smem_u32
        srstd_u32 = smem_u32 + 256
        sx_u32 = smem_u32 + 512
        work_u32 = sx_u32 + self.x_slabs * _SLAB_WORDS_16 * 4
        # Stage 1 reuses work_u32 as 2 stages of (sW1g, sW1u); Stage 2 reuses work_u32 as sH[2 slabs] + sW2[2 halves]
        sh_u32 = work_u32
        sw2_u32 = work_u32 + 2 * _SLAB_WORDS_16 * 4

        c_tiles = (C + _BK_16 - 1) // _BK_16
        if cutlass.const_expr(self.x_slabs > 1):
            if cutlass.const_expr(self.vec_x and (self.w1_dt == self.in_dt)):
                _trans_fill_sx_cached_vec(
                    x_ptr, sx_u32, scale_ptr, offset_ptr, M, C, eps, x_s0, sc_s0, of_s0,
                    m0, warp, lane, self.in_dt, self.w1_dt, self.scale_dt, self.offset_dt,
                    self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset,
                    self.fast_variance, self.x_slabs,
                )
            else:
                _trans_compute_ln_stats_vec(
                    x_ptr, smean_u32, srstd_u32, M, C, eps, x_s0, x_s1, m0, warp, lane,
                    self.in_dt, self.fast_variance, self.vec_x,
                )
                for sc_blk in cutlass.range(c_tiles, unroll=1):
                    _trans_fill_sx_slab(
                        x_ptr, smean_u32, srstd_u32, sx_u32 + sc_blk * _SLAB_WORDS_16 * 4,
                        scale_ptr, offset_ptr, M, C, x_s0, x_s1, sc_s0, of_s0,
                        m0, sc_blk * _BK_16, tidx, self.in_dt, self.w1_dt, self.scale_dt, self.offset_dt,
                        self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset, self.vec_x,
                    )
                cute.arch.sync_threads()
        else:
            _trans_compute_ln_stats_vec(
                x_ptr, smean_u32, srstd_u32, M, C, eps, x_s0, x_s1, m0, warp, lane,
                self.in_dt, self.fast_variance, self.vec_x,
            )

        i_tiles = (inter_dim + _BI_16 - 1) // _BI_16
        warp_r1 = warp // 2
        warp_i1 = warp & 1
        warp_r2 = warp // 4
        warp_c2 = warp & 3
        gid = lane >> 2
        tid = lane & 3

        acc_out16 = cute.make_rmem_tensor((32,), cutlass.Float32)
        acc_out16.fill(0.0)

        for i_blk16 in cutlass.range(i_tiles, unroll=1):
            i0_16 = i_blk16 * _BI_16
            acc_g16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc_u16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc_g16.fill(0.0)
            acc_u16.fill(0.0)

            if cutlass.const_expr((self.x_slabs > 1) and self.vec_w):
                _trans_load_w1_async(
                    w1_ptr, work_u32, work_u32 + _SLAB_WORDS_16 * 4, 0, i0_16, C, inter_dim, w1_s0, w1_s1, tidx
                )
                cp_async_commit()
                for c_blk16 in cutlass.range(c_tiles, unroll=1):
                    cur_st = c_blk16 & 1
                    nxt_st = cur_st ^ 1
                    sw1g_cur = work_u32 + cur_st * (2 * _SLAB_WORDS_16 * 4)
                    sw1u_cur = sw1g_cur + _SLAB_WORDS_16 * 4
                    sw1g_nxt = work_u32 + nxt_st * (2 * _SLAB_WORDS_16 * 4)
                    sw1u_nxt = sw1g_nxt + _SLAB_WORDS_16 * 4
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    if c_blk16 + 1 < c_tiles:
                        _trans_load_w1_async(
                            w1_ptr, sw1g_nxt, sw1u_nxt, (c_blk16 + 1) * _BK_16, i0_16,
                            C, inter_dim, w1_s0, w1_s1, tidx,
                        )
                        cp_async_commit()
                    _trans_s1_mma_k32(
                        sx_u32 + c_blk16 * _SLAB_WORDS_16 * 4, sw1g_cur, sw1u_cur,
                        acc_g16, acc_u16, warp_r1, warp_i1, lane, self.w1_dt,
                    )
            else:
                sw1g0_u32 = work_u32
                sw1u0_u32 = work_u32 + _SLAB_WORDS_16 * 4
                for c_blk16 in cutlass.range(c_tiles, unroll=1):
                    c0_16 = c_blk16 * _BK_16
                    if cutlass.const_expr(self.x_slabs == 1):
                        _trans_fill_sx_slab(
                            x_ptr, smean_u32, srstd_u32, sx_u32,
                            scale_ptr, offset_ptr, M, C, x_s0, x_s1, sc_s0, of_s0,
                            m0, c0_16, tidx, self.in_dt, self.w1_dt, self.scale_dt, self.offset_dt,
                            self.scale_bytes, self.offset_bytes, self.has_scale, self.has_offset, self.vec_x,
                        )
                    if cutlass.const_expr(self.vec_w):
                        _trans_load_w1_async(
                            w1_ptr, sw1g0_u32, sw1u0_u32, c0_16, i0_16, C, inter_dim, w1_s0, w1_s1, tidx
                        )
                        cp_async_commit()
                        cp_async_wait_group_0()
                    else:
                        _trans_load_w1_scalar(
                            w1_ptr, sw1g0_u32, sw1u0_u32, c0_16, i0_16, C, inter_dim,
                            w1_s0, w1_s1, w1_s2, self.w1_dt, tidx,
                        )
                    cute.arch.sync_threads()
                    sx_slab = (sx_u32 + c_blk16 * _SLAB_WORDS_16 * 4) if cutlass.const_expr(self.x_slabs > 1) else sx_u32
                    _trans_s1_mma_k32(sx_slab, sw1g0_u32, sw1u0_u32, acc_g16, acc_u16, warp_r1, warp_i1, lane, self.w1_dt)
                    cute.arch.sync_threads()

            # Ensure all warps finish Stage 1 reads of work_u32 before reusing work_u32 for sH + sW2
            cute.arch.sync_threads()

            if cutlass.const_expr(self.vec_w):
                _trans_load_w2_async(w2_ptr, sw2_u32, i0_16, n0, inter_dim, C, w2_s0, tidx)
                cp_async_commit()

            # Write activated sH[64, 64] directly into swizzled Stage 2 layout (2 slabs of [64, 32])
            sh_slab = sh_u32 + warp_i1 * 4096
            mr_lo = warp_r1 * 16 + gid
            mr_hi = mr_lo + 8
            row_swz = (mr_lo >> 1) & 3
            c_glob_base = i0_16 + warp_i1 * 32
            for nj_act in cutlass.range_constexpr(4):
                c0_sub = nj_act * 8 + 2 * tid
                c1_sub = c0_sub + 1
                b_act = nj_act * 4
                g00 = round_to_dtype_f32(acc_g16[b_act + 0], self.w1_dt)
                u00 = round_to_dtype_f32(acc_u16[b_act + 0], self.w1_dt)
                g01 = round_to_dtype_f32(acc_g16[b_act + 1], self.w1_dt)
                u01 = round_to_dtype_f32(acc_u16[b_act + 1], self.w1_dt)
                g10 = round_to_dtype_f32(acc_g16[b_act + 2], self.w1_dt)
                u10 = round_to_dtype_f32(acc_u16[b_act + 2], self.w1_dt)
                g11 = round_to_dtype_f32(acc_g16[b_act + 3], self.w1_dt)
                u11 = round_to_dtype_f32(acc_u16[b_act + 3], self.w1_dt)
                v00 = (silu_f32(g00) if cutlass.const_expr(self.swish) else sigmoid_f32(g00)) * u00
                v01 = (silu_f32(g01) if cutlass.const_expr(self.swish) else sigmoid_f32(g01)) * u01
                v10 = (silu_f32(g10) if cutlass.const_expr(self.swish) else sigmoid_f32(g10)) * u10
                v11 = (silu_f32(g11) if cutlass.const_expr(self.swish) else sigmoid_f32(g11)) * u11
                if c_glob_base + c0_sub >= inter_dim:
                    v00 = cutlass.Float32(0.0)
                    v10 = cutlass.Float32(0.0)
                if c_glob_base + c1_sub >= inter_dim:
                    v01 = cutlass.Float32(0.0)
                    v11 = cutlass.Float32(0.0)
                swz_h = nj_act ^ row_swz
                off_lo = mr_lo * 64 + swz_h * 16 + tid * 4
                off_hi = mr_hi * 64 + swz_h * 16 + tid * 4
                st_shared_b32(sh_slab + off_lo, pack_halfx2_f32(v00, v01, self.w2_dt))
                st_shared_b32(sh_slab + off_hi, pack_halfx2_f32(v10, v11, self.w2_dt))

            if cutlass.const_expr(self.vec_w):
                cp_async_wait_group_0()
            else:
                _trans_load_w2_scalar(w2_ptr, sw2_u32, i0_16, n0, inter_dim, C, w2_s0, w2_s1, self.w2_dt, tidx)
            cute.arch.sync_threads()

            # Stage 2 slab 0: sh[64, 0:32] @ sw2[0:32, n0:n0+128]
            sw2_warp = sw2_u32 + (warp_c2 >> 1) * 4096
            wc_sub = warp_c2 & 1
            _trans_s2_mma_k32(sh_u32, sw2_warp, acc_out16, warp_r2, wc_sub, lane, self.w2_dt)

            # Stage 2 slab 1: sh[64, 32:64] @ sw2[32:64, n0:n0+128]
            if i0_16 + 32 < inter_dim:
                cute.arch.sync_threads()
                if cutlass.const_expr(self.vec_w):
                    _trans_load_w2_async(w2_ptr, sw2_u32, i0_16 + 32, n0, inter_dim, C, w2_s0, tidx)
                    cp_async_commit()
                    cp_async_wait_group_0()
                else:
                    _trans_load_w2_scalar(w2_ptr, sw2_u32, i0_16 + 32, n0, inter_dim, C, w2_s0, w2_s1, self.w2_dt, tidx)
                cute.arch.sync_threads()
                _trans_s2_mma_k32(sh_u32 + 4096, sw2_warp, acc_out16, warp_r2, wc_sub, lane, self.w2_dt)

            if i_blk16 + 1 < i_tiles:
                cute.arch.sync_threads()

        # Epilogue 16-bit
        for ep_mi in cutlass.range_constexpr(2):
            r_lo = m0 + warp_r2 * 32 + ep_mi * 16 + gid
            r_hi = r_lo + 8
            for ep_nj in cutlass.range_constexpr(4):
                ep_c0 = n0 + warp_c2 * 32 + ep_nj * 8 + 2 * tid
                ep_c1 = ep_c0 + 1
                ep_base = (ep_mi * 4 + ep_nj) * 4
                if r_lo < M:
                    row_out_lo = out_ptr + cutlass.Int64(r_lo) * o_s0 * cutlass.Int64(self.out_bytes)
                    row_x_lo = x_ptr + cutlass.Int64(r_lo) * x_s0 * cutlass.Int64(self.in_bytes)
                    if cutlass.const_expr(self.vec_out):
                        if ep_c0 < C:
                            v0_v = round_to_dtype_f32(acc_out16[ep_base + 0], self.out_dt)
                            v1_v = round_to_dtype_f32(acc_out16[ep_base + 1], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                rx_lo = ld_global_b32(row_x_lo + cutlass.Int64(ep_c0) * cutlass.Int64(2))
                                r0_v, r1_v = unpack_halfx2_f32(rx_lo, self.in_dt)
                                v0_v = r0_v + v0_v
                                v1_v = r1_v + v1_v
                            st_global_b32(
                                row_out_lo + cutlass.Int64(ep_c0) * cutlass.Int64(2),
                                pack_halfx2_f32(v0_v, v1_v, self.out_dt),
                            )
                    else:
                        if ep_c0 < C:
                            v0_s = round_to_dtype_f32(acc_out16[ep_base + 0], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v0_s = v0_s + ld_elem_f32(
                                    row_x_lo + cutlass.Int64(ep_c0) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out_lo + cutlass.Int64(ep_c0) * o_s1 * cutlass.Int64(self.out_bytes), v0_s, self.out_dt)
                        if ep_c1 < C:
                            v1_s = round_to_dtype_f32(acc_out16[ep_base + 1], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v1_s = v1_s + ld_elem_f32(
                                    row_x_lo + cutlass.Int64(ep_c1) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out_lo + cutlass.Int64(ep_c1) * o_s1 * cutlass.Int64(self.out_bytes), v1_s, self.out_dt)
                if r_hi < M:
                    row_out_hi = out_ptr + cutlass.Int64(r_hi) * o_s0 * cutlass.Int64(self.out_bytes)
                    row_x_hi = x_ptr + cutlass.Int64(r_hi) * x_s0 * cutlass.Int64(self.in_bytes)
                    if cutlass.const_expr(self.vec_out):
                        if ep_c0 < C:
                            v2_v = round_to_dtype_f32(acc_out16[ep_base + 2], self.out_dt)
                            v3_v = round_to_dtype_f32(acc_out16[ep_base + 3], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                rx_hi = ld_global_b32(row_x_hi + cutlass.Int64(ep_c0) * cutlass.Int64(2))
                                r2_v, r3_v = unpack_halfx2_f32(rx_hi, self.in_dt)
                                v2_v = r2_v + v2_v
                                v3_v = r3_v + v3_v
                            st_global_b32(
                                row_out_hi + cutlass.Int64(ep_c0) * cutlass.Int64(2),
                                pack_halfx2_f32(v2_v, v3_v, self.out_dt),
                            )
                    else:
                        if ep_c0 < C:
                            v2_s = round_to_dtype_f32(acc_out16[ep_base + 2], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v2_s = v2_s + ld_elem_f32(
                                    row_x_hi + cutlass.Int64(ep_c0) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out_hi + cutlass.Int64(ep_c0) * o_s1 * cutlass.Int64(self.out_bytes), v2_s, self.out_dt)
                        if ep_c1 < C:
                            v3_s = round_to_dtype_f32(acc_out16[ep_base + 3], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v3_s = v3_s + ld_elem_f32(
                                    row_x_hi + cutlass.Int64(ep_c1) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out_hi + cutlass.Int64(ep_c1) * o_s1 * cutlass.Int64(self.out_bytes), v3_s, self.out_dt)


def launch(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    offset: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    swish: bool,
    eps: float,
    fast_variance: bool,
    block_m: int,
    block_i: int,
    block_c: int,
    *,
    residual: bool = False,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Launch fused LayerNorm + gated transition + projection via pure CuTe DSL."""
    del block_m, block_i, block_c, num_warps, num_stages  # Fixed SM90/SM120 CuTe schedules
    M, C = int(x.shape[0]), int(x.shape[1])
    inter_dim = int(w1.shape[2])
    if M == 0 or C == 0:
        return x if residual else torch.empty_like(x)

    in_dt = dtype_code(x.dtype)
    w1_dt = dtype_code(w1.dtype)
    w2_dt = dtype_code(w2.dtype)
    has_scale = scale is not None
    has_offset = offset is not None
    scale_dt = dtype_code(scale.dtype) if has_scale else in_dt
    offset_dt = dtype_code(offset.dtype) if has_offset else in_dt

    bm = _BM_32 if in_dt == DTYPE_FP32 else _BM_16
    bn = _BN_32 if in_dt == DTYPE_FP32 else _BN_16
    grid_m = ceil_div(M, bm)
    grid_n = ceil_div(C, bn)

    # Guard cross-CTA in-place residual race when C > BN (grid_n > 1)
    if residual and grid_n > 1:
        out = torch.empty_like(x)
        apply_res_in_kernel = False
    elif residual:
        out = x
        apply_res_in_kernel = True
    else:
        out = torch.empty_like(x)
        apply_res_in_kernel = False

    is_fp32 = in_dt == DTYPE_FP32
    x_slabs = 0 if is_fp32 else (4 if C <= 128 else (8 if C <= 256 else 1))
    out_dt = dtype_code(out.dtype)
    vec_x = (
        (not is_fp32)
        and (x.stride(1) == 1)
        and ((x.data_ptr() % 8) == 0)
        and ((x.stride(0) * 2) % 8 == 0)
        and ((C % 4) == 0)
    )
    vec_w = (
        (not is_fp32)
        and (w1_dt == in_dt)
        and (w2_dt == in_dt)
        and (w1.stride(2) == 1)
        and ((w1.data_ptr() % 16) == 0)
        and ((w1.stride(0) * 2) % 16 == 0)
        and ((w1.stride(1) * 2) % 16 == 0)
        and ((inter_dim % 8) == 0)
        and (w2.stride(1) == 1)
        and ((w2.data_ptr() % 16) == 0)
        and ((w2.stride(0) * 2) % 16 == 0)
        and ((C % 8) == 0)
    )
    vec_out = (
        (not is_fp32)
        and (out_dt != DTYPE_FP32)
        and (out.stride(1) == 1)
        and ((out.data_ptr() % 4) == 0)
        and ((out.stride(0) * 2) % 4 == 0)
        and ((C % 2) == 0)
        and (
            (not apply_res_in_kernel)
            or (
                (x.stride(1) == 1)
                and ((x.data_ptr() % 4) == 0)
                and ((x.stride(0) * 2) % 4 == 0)
            )
        )
    )
    stream = current_cu_stream(x.device)

    sc_ptr = cutlass.Int64(scale.data_ptr()) if has_scale else cutlass.Int64(0)
    sc_s0 = cutlass.Int64(scale.stride(0)) if has_scale else cutlass.Int64(0)
    of_ptr = cutlass.Int64(offset.data_ptr()) if has_offset else cutlass.Int64(0)
    of_s0 = cutlass.Int64(offset.stride(0)) if has_offset else cutlass.Int64(0)

    key = (
        in_dt,
        w1_dt,
        w2_dt,
        out_dt,
        scale_dt,
        offset_dt,
        has_scale,
        has_offset,
        bool(swish),
        bool(fast_variance),
        apply_res_in_kernel,
        x_slabs,
        vec_x,
        vec_w,
        vec_out,
    )
    args = (
        cutlass.Int64(x.data_ptr()),
        sc_ptr,
        of_ptr,
        cutlass.Int64(w1.data_ptr()),
        cutlass.Int64(w2.data_ptr()),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(M),
        cutlass.Int32(C),
        cutlass.Int32(inter_dim),
        cutlass.Float32(float(eps)),
        cutlass.Int64(x.stride(0)),
        cutlass.Int64(x.stride(1)),
        sc_s0,
        of_s0,
        cutlass.Int64(w1.stride(0)),
        cutlass.Int64(w1.stride(1)),
        cutlass.Int64(w1.stride(2)),
        cutlass.Int64(w2.stride(0)),
        cutlass.Int64(w2.stride(1)),
        cutlass.Int64(out.stride(0)),
        cutlass.Int64(out.stride(1)),
        cutlass.Int32(grid_m),
        cutlass.Int32(grid_n),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_TRANS,
        key,
        lambda: _TransitionKernel(
            in_dt,
            w1_dt,
            w2_dt,
            out_dt,
            scale_dt,
            offset_dt,
            has_scale,
            has_offset,
            bool(swish),
            bool(fast_variance),
            apply_res_in_kernel,
            x_slabs,
            vec_x,
            vec_w,
            vec_out,
        ),
        *args,
    )
    compiled(*args)

    if residual and grid_n > 1:
        x.add_(out)
        return x
    return out
