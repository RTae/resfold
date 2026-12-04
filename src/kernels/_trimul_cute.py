"""Pure CUTLASS CuTe DSL triangle multiplication stage kernels (SM90+ / Blackwell SM120).

Drop-in parity with ``src/kernels/_trimul_triton.py``:
- ``project(x, ln_scale, ln_offset, glu, mask, *, fast_variance, out=None)``
- ``contract(a, b, out=None)``
- ``epilogue(cij, x, ln_scale, ln_offset, center_scale, center_offset, w_out, w_gate, out, residual, *, fast_variance)``
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch

from src.kernels import constants
from src.kernels._cute_common import DTYPE_FP32, ceil_div, current_cu_stream, dtype_code, get_compiled
from src.kernels._cute_dsl_primitives import (
    cp_async_cg_16_pred,
    cp_async_commit,
    cp_async_wait_group_0,
    cp_async_wait_group_1,
    div_rn_f32,
    i32_as_f32,
    ld_elem_f32,
    ld_global_v2_b32,
    ld_global_v4_b32,
    ld_shared_f32,
    ld_shared_half_as_f32,
    ld_shared_i64,
    ld_shared_u16,
    ld_shared_v2_b32,
    ld_shared_v4_b32,
    ldmatrix_m8n8_x4_b16,
    ldmatrix_m8n8_x4_trans_b16,
    max_f32,
    mma_m16n8k16_f32,
    pack_halfx2_f32,
    round_to_dtype_f32,
    sigmoid_f32,
    smem_ptr_u32,
    sqrt_rn_f32,
    st_elem_f32,
    st_global_b32,
    st_global_u16,
    st_global_v4_b32,
    st_shared_b32,
    st_shared_f32,
    st_shared_half_from_f32,
    st_shared_i64,
    st_shared_v2_b32,
    unpack_halfx2_f32,
    warp_sum_f32,
)

_COMPILED_TM: dict = {}

# Shared thread config (4 warps for FP32; 8 warps for 16-bit kernels)
_WARPS_4 = 4
_THREADS_4 = _WARPS_4 * 32
_WARPS_8 = 8
_THREADS_8 = _WARPS_8 * 32

# Project / Epilogue tile geometry
_BM_16 = 64
_BN_16 = 64
_BK_16 = 32
_SLAB_WORDS_16 = 1024  # [64, 32] or [32, 64] 16-bit slab = 4,096 B
_PROJ_HDR_WORDS_16_CACHED = 192  # sXPtr[64](512B) + sMask[64](256B) = 768 B
_PROJ_HDR_WORDS_16 = 320  # sXPtr[64](512B) + sMask[64](256B) + sMean[64](256B) + sRstd[64](256B) = 1,280 B
_PROJ_SOUT_WORDS_16 = 64 * 36  # [64 cols, 72 halves] 16B-aligned transpose epilogue = 2,304 words (9,216 B)
_EPI_HDR_WORDS_16_CACHED = 256  # sXPtr[64](512B) + sOPtr[64](512B) = 1,024 B
_EPI_HDR_WORDS_16_CACHED_FB = 384  # + sxMean[64](256B) + sxRstd[64](256B) = 1,536 B
_EPI_HDR_WORDS_16 = 512  # sXPtr[64](512B) + sOPtr[64](512B) + st/sx Mean/Rstd[64*4](1024B) = 2,048 B

_BM_32 = 32
_BN_32 = 32
_BK_32 = 16
_S_CACHE_F32_STRIDE = constants.TRIMUL_CHANNEL_CHUNK + 4  # 132 floats
_SX_STREAM_F32_STRIDE = 20  # 32 x 20 floats
_SW_F32_STRIDE = 36  # 16 x 36 floats (16B aligned rows)

# Contract tile geometry
_CON_BM_16 = 128
_CON_BN_16 = 128
_CON_BK_16 = 32
_CON_STAGE_BYTES_16 = (_CON_BM_16 * _CON_BK_16 + _CON_BK_16 * _CON_BN_16) * 2  # 16,384 B
_CON_SB_OFF_16 = _CON_BM_16 * _CON_BK_16 * 2  # 8,192 B
_CON_WORDS_16_STG1 = _CON_STAGE_BYTES_16 // 4  # 4,096 words (16,384 B)
_CON_WORDS_16_STG3 = 3 * _CON_WORDS_16_STG1  # 12,288 words (49,152 B)
_CON_BM_32 = 32
_CON_BN_32 = 64
_CON_BK_32 = 16
_CON_SB_F32_STRIDE = 68

# Conservative SMEM word allocations (all well <= 101,376 B)
_PROJ_WORDS_16_CACHED = _PROJ_HDR_WORDS_16_CACHED + 4 * _SLAB_WORDS_16 + 4 * _SLAB_WORDS_16  # 8,384 words (33,536 B)
_PROJ_WORDS_16_CACHED_FB = _PROJ_HDR_WORDS_16 + 4 * _SLAB_WORDS_16 + 4 * _SLAB_WORDS_16  # 8,512 words (34,048 B)
_PROJ_WORDS_16_STREAM = _PROJ_HDR_WORDS_16 + _SLAB_WORDS_16 + _PROJ_SOUT_WORDS_16  # 3,648 words (14,592 B)
_PROJ_WORDS_32_CACHED = 64 + 32 + _BM_32 * _S_CACHE_F32_STRIDE + 2 * (_BK_32 * _SW_F32_STRIDE)
_PROJ_WORDS_32_STREAM = 64 + 32 + _BM_32 * _SX_STREAM_F32_STRIDE + 2 * (_BK_32 * _SW_F32_STRIDE)

_CON_WORDS_16 = _CON_WORDS_16_STG3  # 12,288 words (49,152 B)
_CON_WORDS_32 = _CON_BM_32 * _SX_STREAM_F32_STRIDE + _CON_BK_32 * _CON_SB_F32_STRIDE  # 1728 words (6,912 B)

_EPI_WORDS_16_CACHED = _EPI_HDR_WORDS_16_CACHED + 12 * _SLAB_WORDS_16  # 12,544 words (50,176 B)
_EPI_WORDS_16_CACHED_FB = _EPI_HDR_WORDS_16_CACHED_FB + 12 * _SLAB_WORDS_16  # 12,672 words (50,688 B)
_EPI_WORDS_16_STREAM = _EPI_HDR_WORDS_16 + 4 * _SLAB_WORDS_16  # 4,608 words (18,432 B)
_EPI_WORDS_32_CACHED = 128 + 2 * (_BM_32 * _S_CACHE_F32_STRIDE) + 2 * (_BK_32 * _SW_F32_STRIDE)  # 9728 words
_EPI_WORDS_32_STREAM = 128 + 2 * (_BM_32 * _SX_STREAM_F32_STRIDE) + 2 * (_BK_32 * _SW_F32_STRIDE)  # 2560 words


def _as_f32_contig(t: torch.Tensor) -> torch.Tensor:
    return t if (t.dtype == torch.float32 and t.is_contiguous()) else t.float().contiguous()


def _trimul_chunked(c: int) -> bool:
    """Validate triangle multiplication channel count without importing Triton."""
    if c <= constants.TRIMUL_CHANNEL_CHUNK:
        if c < 1 or (c & (c - 1)):
            raise ValueError(f"C at most {constants.TRIMUL_CHANNEL_CHUNK} must be a power of 2, got {c}")
        return False
    if c % constants.TRIMUL_CHANNEL_CHUNK:
        raise ValueError(f"C above {constants.TRIMUL_CHANNEL_CHUNK} must be a multiple of "
                         f"{constants.TRIMUL_CHANNEL_CHUNK}, got {c}")
    return True


def _make_tm_smem(words: int):
    @cute.struct
    class _TrimulSmem:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, words], 128]

    return _TrimulSmem


@cute.jit
def _compute_ln_and_mask(
    x_ptr: cutlass.Int64,
    mask_ptr: cutlass.Int64,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    smask_u32: cutlass.Int32,
    M: cutlass.Int32,
    inner64: cutlass.Int64,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    x_s0: cutlass.Int64,
    x_s1: cutlass.Int64,
    x_s2: cutlass.Int64,
    m_s0: cutlass.Int64,
    m_s1: cutlass.Int64,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    bm: int,
    in_dt: int,
    in_bytes: int,
    mask_dt: int,
    mask_bytes: int,
    fast_variance: bool,
):
    # Compute LayerNorm stats and cache row masks
    rows_per_warp = bm // _WARPS_4
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    c_iters = (C + 31) // 32
    for rr in cutlass.range_constexpr(rows_per_warp):
        mr = warp * rows_per_warp + rr
        m = m0 + mr
        mean_val = cutlass.Float32(0.0)
        rstd_val = cutlass.Float32(0.0)
        keep_val = cutlass.Float32(0.0)
        if m < M:
            m64 = cutlass.Int64(m)
            outer = m64 // inner64
            inner = m64 - outer * inner64
            row_ptr = x_ptr + (outer * x_s0 + inner * x_s1) * cutlass.Int64(in_bytes)
            if lane == 0:
                keep_val = ld_elem_f32(
                    mask_ptr + (outer * m_s0 + inner * m_s1) * cutlass.Int64(mask_bytes),
                    mask_dt,
                )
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
            st_shared_f32(smask_u32 + mr * 4, keep_val)

    cute.arch.sync_threads()


@cute.jit
def _tm_fill_sx_cached_vec(
    sx_ptr_u32: cutlass.Int32,
    sx_u32: cutlass.Int32,
    sc_ptr: cutlass.Int64,
    of_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    sc_dt: int,
    sc_bytes: int,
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
        sc0 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 0) * cutlass.Int64(sc_bytes), sc_dt)
        sc1 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 1) * cutlass.Int64(sc_bytes), sc_dt)
        sc2 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 2) * cutlass.Int64(sc_bytes), sc_dt)
        sc3 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 3) * cutlass.Int64(sc_bytes), sc_dt)
        of0 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 0) * cutlass.Int64(sc_bytes), sc_dt)
        of1 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 1) * cutlass.Int64(sc_bytes), sc_dt)
        of2 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 2) * cutlass.Int64(sc_bytes), sc_dt)
        of3 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 3) * cutlass.Int64(sc_bytes), sc_dt)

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
                var_v = max_f32(
                    warp_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * inv_c - mean_v * mean_v,
                    cutlass.Float32(0.0),
                )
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
def _tm_load_sx_cached_async_8w(
    x_ptr: cutlass.Int64,
    sx_ptr_u32: cutlass.Int32,
    sx_u32: cutlass.Int32,
    M: cutlass.Int32,
    C: cutlass.Int32,
    m0: cutlass.Int32,
    tidx: cutlass.Int32,
):
    for it in cutlass.range_constexpr(4):
        chunk_idx = tidx + it * _THREADS_8
        mr = chunk_idx >> 4
        k_chk16 = chunk_idx & 15
        c_glob = k_chk16 * 8
        slab = k_chk16 >> 2
        chk = k_chk16 & 3
        swz_c = chk ^ ((mr >> 1) & 3)
        smem_addr = sx_u32 + slab * 4096 + mr * 64 + swz_c * 16
        in_bounds = (m0 + mr < M) and (c_glob < C)
        row_ptr = ld_shared_i64(sx_ptr_u32 + mr * 8)
        safe_src = (row_ptr + cutlass.Int64(c_glob) * cutlass.Int64(2)) if in_bounds else x_ptr
        valid_i32 = cutlass.Int32(1) if in_bounds else cutlass.Int32(0)
        cp_async_cg_16_pred(smem_addr, safe_src, valid_i32)


@cute.jit
def _tm_norm_sx_inplace_8w(
    sx_u32: cutlass.Int32,
    sc_ptr: cutlass.Int64,
    of_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    sc_dt: int,
    sc_bytes: int,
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
        sc0 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 0) * cutlass.Int64(sc_bytes), sc_dt)
        sc1 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 1) * cutlass.Int64(sc_bytes), sc_dt)
        sc2 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 2) * cutlass.Int64(sc_bytes), sc_dt)
        sc3 = ld_elem_f32(sc_ptr + cutlass.Int64(c_base + 3) * cutlass.Int64(sc_bytes), sc_dt)
        of0 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 0) * cutlass.Int64(sc_bytes), sc_dt)
        of1 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 1) * cutlass.Int64(sc_bytes), sc_dt)
        of2 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 2) * cutlass.Int64(sc_bytes), sc_dt)
        of3 = ld_elem_f32(of_ptr + cutlass.Int64(c_base + 3) * cutlass.Int64(sc_bytes), sc_dt)

    slab = lane >> 3
    half_in_slab = lane & 7
    chk = half_in_slab >> 1
    sub_half = half_in_slab & 1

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
                w0, w1 = ld_shared_v2_b32(smem_addr)
                x0, x1 = unpack_halfx2_f32(w0, in_dt)
                x2, x3 = unpack_halfx2_f32(w1, in_dt)
            mean_v = warp_sum_f32(x0 + x1 + x2 + x3) * inv_c
            var_v = cutlass.Float32(0.0)
            if cutlass.const_expr(fast_variance):
                var_v = max_f32(
                    warp_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * inv_c - mean_v * mean_v,
                    cutlass.Float32(0.0),
                )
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


@cute.jit
def _tm_compute_ln_stats_ptrs(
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
    rows_per_warp = _BM_16 // _WARPS_8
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
def _tm_fill_sx_slab_scalar(
    sx_ptr_u32: cutlass.Int32,
    smean_u32: cutlass.Int32,
    srstd_u32: cutlass.Int32,
    sx_slab_u32: cutlass.Int32,
    sc_ptr: cutlass.Int64,
    of_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    x_s2: cutlass.Int64,
    m0: cutlass.Int32,
    c0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    sc_dt: int,
    sc_bytes: int,
):
    for it_x in cutlass.range_constexpr(8):
        flat_x = tidx + it_x * _THREADS_8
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
            sc16 = ld_elem_f32(sc_ptr + cutlass.Int64(cx16) * cutlass.Int64(sc_bytes), sc_dt)
            of16 = ld_elem_f32(of_ptr + cutlass.Int64(cx16) * cutlass.Int64(sc_bytes), sc_dt)
            val16 = (vx16 - mean_r16) * rstd_r16 * sc16 + of16
        swz_c = (mk_x >> 3) ^ ((mr_x >> 1) & 3)
        st_shared_half_from_f32(sx_slab_u32 + mr_x * 64 + swz_c * 16 + (mk_x & 7) * 2, val16, w_dt)


@cute.jit
def _tm_load_glu_async(
    glu_ptr: cutlass.Int64,
    swg_u32: cutlass.Int32,
    swp_u32: cutlass.Int32,
    c0: cutlass.Int32,
    n0: cutlass.Int32,
    C: cutlass.Int32,
    NOUT: cutlass.Int32,
    g_s0: cutlass.Int64,
    g_s1: cutlass.Int64,
    tidx: cutlass.Int32,
):
    g1_bytes = g_s1 * cutlass.Int64(2)
    chunk_idx = tidx
    k_loc = chunk_idx >> 3
    n_chunk = chunk_idx & 7
    swz_c = n_chunk ^ (k_loc & 7)
    smem_off = (k_loc * 8 + swz_c) * 16
    ck = c0 + k_loc
    cn = n0 + n_chunk * 8
    in_bounds = (ck < C) and (cn < NOUT)
    safe_ck = cutlass.Int64(ck) if in_bounds else cutlass.Int64(0)
    safe_cn = cutlass.Int64(cn) if in_bounds else cutlass.Int64(0)
    valid_i32 = cutlass.Int32(1) if in_bounds else cutlass.Int32(0)
    base = glu_ptr + (safe_ck * g_s0 + safe_cn) * cutlass.Int64(2)
    cp_async_cg_16_pred(swg_u32 + smem_off, base, valid_i32)
    cp_async_cg_16_pred(swp_u32 + smem_off, base + g1_bytes, valid_i32)


@cute.jit
def _tm_load_glu_scalar(
    glu_ptr: cutlass.Int64,
    swg_u32: cutlass.Int32,
    swp_u32: cutlass.Int32,
    c0: cutlass.Int32,
    n0: cutlass.Int32,
    C: cutlass.Int32,
    NOUT: cutlass.Int32,
    g_s0: cutlass.Int64,
    g_s1: cutlass.Int64,
    g_s2: cutlass.Int64,
    w_dt: int,
    tidx: cutlass.Int32,
):
    g1_bytes = g_s1 * cutlass.Int64(2)
    for it_w in cutlass.range_constexpr(8):
        flat_w = tidx + it_w * _THREADS_8
        nk = flat_w >> 6
        nc = flat_w & 63
        cw = c0 + nk
        nw = n0 + nc
        vg = cutlass.Float32(0.0)
        vp = cutlass.Float32(0.0)
        if cw < C and nw < NOUT:
            base = glu_ptr + (cutlass.Int64(cw) * g_s0 + cutlass.Int64(nw) * g_s2) * cutlass.Int64(2)
            vg = ld_elem_f32(base, w_dt)
            vp = ld_elem_f32(base + g1_bytes, w_dt)
        swz_c = (nc >> 3) ^ (nk & 7)
        smem_off = (nk * 8 + swz_c) * 16 + (nc & 7) * 2
        st_shared_half_from_f32(swg_u32 + smem_off, vg, w_dt)
        st_shared_half_from_f32(swp_u32 + smem_off, vp, w_dt)


@cute.jit
def _tm_proj_mma_k32(
    sx_slab_u32: cutlass.Int32,
    swg_u32: cutlass.Int32,
    swp_u32: cutlass.Int32,
    acc_g: cute.Tensor,
    acc_p: cute.Tensor,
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
        off_b0 = (bk0 * 8 + (n_chunk_base ^ bk_swz)) * 16
        off_b1 = (bk0 * 8 + ((n_chunk_base + 2) ^ bk_swz)) * 16
        g00, g01, g10, g11 = ldmatrix_m8n8_x4_trans_b16(swg_u32 + off_b0)
        g20, g21, g30, g31 = ldmatrix_m8n8_x4_trans_b16(swg_u32 + off_b1)
        p00, p01, p10, p11 = ldmatrix_m8n8_x4_trans_b16(swp_u32 + off_b0)
        p20, p21, p30, p31 = ldmatrix_m8n8_x4_trans_b16(swp_u32 + off_b1)
        k_chunk = ks * 2 + lane_hi
        a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
            sx_slab_u32 + (ar_loc * 4 + (k_chunk ^ ((ar_loc >> 1) & 3))) * 16
        )
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, g00, g01, acc_g[0], acc_g[1], acc_g[2], acc_g[3])
        acc_g[0], acc_g[1], acc_g[2], acc_g[3] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, g10, g11, acc_g[4], acc_g[5], acc_g[6], acc_g[7])
        acc_g[4], acc_g[5], acc_g[6], acc_g[7] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, g20, g21, acc_g[8], acc_g[9], acc_g[10], acc_g[11])
        acc_g[8], acc_g[9], acc_g[10], acc_g[11] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, g30, g31, acc_g[12], acc_g[13], acc_g[14], acc_g[15])
        acc_g[12], acc_g[13], acc_g[14], acc_g[15] = dg0, dg1, dg2, dg3

        dp0, dp1, dp2, dp3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, p00, p01, acc_p[0], acc_p[1], acc_p[2], acc_p[3])
        acc_p[0], acc_p[1], acc_p[2], acc_p[3] = dp0, dp1, dp2, dp3
        dp0, dp1, dp2, dp3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, p10, p11, acc_p[4], acc_p[5], acc_p[6], acc_p[7])
        acc_p[4], acc_p[5], acc_p[6], acc_p[7] = dp0, dp1, dp2, dp3
        dp0, dp1, dp2, dp3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, p20, p21, acc_p[8], acc_p[9], acc_p[10], acc_p[11])
        acc_p[8], acc_p[9], acc_p[10], acc_p[11] = dp0, dp1, dp2, dp3
        dp0, dp1, dp2, dp3 = mma_m16n8k16_f32(w_dt, a0, a1, a2, a3, p30, p31, acc_p[12], acc_p[13], acc_p[14], acc_p[15])
        acc_p[12], acc_p[13], acc_p[14], acc_p[15] = dp0, dp1, dp2, dp3


@cute.jit
def _tm_proj_store_tail8(
    col_base: cutlass.Int64,
    sout_u32: cutlass.Int32,
    s_off_b: cutlass.Int32,
    g_row: cutlass.Int32,
    M: cutlass.Int32,
    o_s1: cutlass.Int64,
):
    for rr_ep in cutlass.range_constexpr(8):
        if g_row + rr_ep < M:
            st_global_u16(
                col_base + cutlass.Int64(g_row + rr_ep) * o_s1 * cutlass.Int64(2),
                ld_shared_u16(sout_u32 + s_off_b + rr_ep * 2),
            )


class _TrimulProjectKernel:
    """Fused LayerNorm + masked sigmoid GLU -> channel-major ``out[Nout, A * B]``."""

    def __init__(
        self,
        in_dt: int,
        w_dt: int,
        mask_dt: int,
        out_dt: int,
        sc_dt: int,
        of_dt: int,
        fast_variance: bool,
        chunked: bool,
        vec_x: bool = False,
        vec_x16: bool = False,
        vec_w: bool = False,
        vec_out16: bool = False,
    ):
        self.in_dt = int(in_dt)
        self.w_dt = int(w_dt)
        self.mask_dt = int(mask_dt)
        self.out_dt = int(out_dt)
        self.sc_dt = int(sc_dt)
        self.of_dt = int(of_dt)
        self.fast_variance = bool(fast_variance)
        self.chunked = bool(chunked)
        self.vec_x = bool(vec_x)
        self.vec_x16 = bool(vec_x16)
        self.vec_w = bool(vec_w)
        self.vec_out16 = bool(vec_out16)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        if self.is_fp32:
            self.hdr_words = 0
            self.words = _PROJ_WORDS_32_STREAM if self.chunked else _PROJ_WORDS_32_CACHED
        elif self.chunked:
            self.hdr_words = _PROJ_HDR_WORDS_16
            self.words = _PROJ_WORDS_16_STREAM
        elif self.vec_x16 or self.vec_x:
            self.hdr_words = _PROJ_HDR_WORDS_16_CACHED
            self.words = _PROJ_WORDS_16_CACHED
        else:
            self.hdr_words = _PROJ_HDR_WORDS_16
            self.words = _PROJ_WORDS_16_CACHED_FB
        self.in_bytes = 4 if self.in_dt == DTYPE_FP32 else 2
        self.w_bytes = 4 if self.w_dt == DTYPE_FP32 else 2
        self.mask_bytes = 4 if self.mask_dt == DTYPE_FP32 else 2
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.sc_bytes = 4 if self.sc_dt == DTYPE_FP32 else 2
        self.of_bytes = 4 if self.of_dt == DTYPE_FP32 else 2
        self.storage = None

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        sc_ptr: cutlass.Int64,
        of_ptr: cutlass.Int64,
        glu_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        NOUT: cutlass.Int32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        m_s0: cutlass.Int64,
        m_s1: cutlass.Int64,
        g_s0: cutlass.Int64,
        g_s1: cutlass.Int64,
        g_s2: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        grid_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_tm_smem(self.words)
        if cutlass.const_expr(self.is_fp32):
            self.kernel_fp32(
                x_ptr, sc_ptr, of_ptr, glu_ptr, mask_ptr, out_ptr,
                M, INNER, C, NOUT,
                x_s0, x_s1, x_s2, m_s0, m_s1, g_s0, g_s1, g_s2, o_s0, o_s1,
            ).launch(grid=[grid_m, 1, 1], block=[_THREADS_4, 1, 1], stream=stream)
        else:
            self.kernel_fp16(
                x_ptr, sc_ptr, of_ptr, glu_ptr, mask_ptr, out_ptr,
                M, INNER, C, NOUT,
                x_s0, x_s1, x_s2, m_s0, m_s1, g_s0, g_s1, g_s2, o_s0, o_s1,
            ).launch(grid=[grid_m, 1, 1], block=[_THREADS_8, 1, 1], stream=stream)

    @cute.kernel
    def kernel_fp32(
        self,
        x_ptr: cutlass.Int64,
        sc_ptr: cutlass.Int64,
        of_ptr: cutlass.Int64,
        glu_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        NOUT: cutlass.Int32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        m_s0: cutlass.Int64,
        m_s1: cutlass.Int64,
        g_s0: cutlass.Int64,
        g_s1: cutlass.Int64,
        g_s2: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, _, _ = cute.arch.block_idx()

        m0 = pid_m * self.bm
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)
        eps = cutlass.Float32(constants.LAYER_NORM_EPS)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        smean_u32 = smem_u32
        srstd_u32 = smem_u32 + self.bm * 4
        smask_u32 = smem_u32 + self.bm * 8
        rest_u32 = smem_u32 + self.bm * 12

        _compute_ln_and_mask(
            x_ptr, mask_ptr, smean_u32, srstd_u32, smask_u32,
            M, inner64, C, eps, x_s0, x_s1, x_s2, m_s0, m_s1, m0, warp, lane,
            self.bm, self.in_dt, self.in_bytes, self.mask_dt, self.mask_bytes, self.fast_variance,
        )

        n_blocks = (NOUT + self.bn - 1) // self.bn
        c_tiles = (C + self.bk - 1) // self.bk

        fp32_warp_r = warp // 2
        fp32_warp_n = warp & 1
        fp32_tr = lane >> 2
        fp32_tc = lane & 3
        fp32_col_loc = fp32_warp_n * 16 + fp32_tc * 4
        fp32_r_lo_loc = fp32_warp_r * 16 + fp32_tr
        fp32_r_hi_loc = fp32_r_lo_loc + 8

        sx_u32 = rest_u32
        sx_stride = _SX_STREAM_F32_STRIDE if cutlass.const_expr(self.chunked) else _S_CACHE_F32_STRIDE
        swg_u32 = sx_u32 + (_BM_32 * sx_stride) * 4
        swp_u32 = swg_u32 + (_BK_32 * _SW_F32_STRIDE) * 4

        if cutlass.const_expr(not self.chunked):
            # Normalize [32, C] once into sX
            for pmr in cutlass.range_constexpr(_BM_32):
                pm = m0 + pmr
                pmean_r = ld_shared_f32(smean_u32 + pmr * 4)
                prstd_r = ld_shared_f32(srstd_u32 + pmr * 4)
                pc = tidx
                pval32 = cutlass.Float32(0.0)
                if pm < M and pc < C:
                    pm64 = cutlass.Int64(pm)
                    p_outer = pm64 // inner64
                    p_inner = pm64 - p_outer * inner64
                    pvx = ld_elem_f32(
                        x_ptr + (p_outer * x_s0 + p_inner * x_s1 + cutlass.Int64(pc) * x_s2) * cutlass.Int64(4),
                        self.in_dt,
                    )
                    psc = ld_elem_f32(sc_ptr + cutlass.Int64(pc) * cutlass.Int64(self.sc_bytes), self.sc_dt)
                    pof = ld_elem_f32(of_ptr + cutlass.Int64(pc) * cutlass.Int64(self.of_bytes), self.of_dt)
                    pval32 = (pvx - pmean_r) * prstd_r * psc + pof
                if pc < constants.TRIMUL_CHANNEL_CHUNK:
                    st_shared_f32(sx_u32 + (pmr * _S_CACHE_F32_STRIDE + pc) * 4, pval32)
            cute.arch.sync_threads()

        for nb in cutlass.range(n_blocks, unroll=1):
            n0 = nb * _BN_32
            acc_g32 = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_p32 = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_g32.fill(0.0)
            acc_p32.fill(0.0)

            for cb in cutlass.range(c_tiles, unroll=1):
                c0 = cb * _BK_32
                if cutlass.const_expr(self.chunked):
                    for it_x in cutlass.range_constexpr(4):
                        flat_x = tidx + it_x * _THREADS_4
                        mr_x = flat_x // _BK_32
                        mk_x = flat_x % _BK_32
                        mx32 = m0 + mr_x
                        cx32 = c0 + mk_x
                        val32 = cutlass.Float32(0.0)
                        if mx32 < M and cx32 < C:
                            m64_32 = cutlass.Int64(mx32)
                            out32 = m64_32 // inner64
                            in32 = m64_32 - out32 * inner64
                            vx_cb = ld_elem_f32(
                                x_ptr + (out32 * x_s0 + in32 * x_s1 + cutlass.Int64(cx32) * x_s2) * cutlass.Int64(4),
                                self.in_dt,
                            )
                            mean_cb = ld_shared_f32(smean_u32 + mr_x * 4)
                            rstd_cb = ld_shared_f32(srstd_u32 + mr_x * 4)
                            sc_cb = ld_elem_f32(sc_ptr + cutlass.Int64(cx32) * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            of_cb = ld_elem_f32(of_ptr + cutlass.Int64(cx32) * cutlass.Int64(self.of_bytes), self.of_dt)
                            val32 = (vx_cb - mean_cb) * rstd_cb * sc_cb + of_cb
                        st_shared_f32(sx_u32 + (mr_x * _SX_STREAM_F32_STRIDE + mk_x) * 4, val32)

                # Load [16, 32] glu gate & proj weights -> sWg, sWp
                for it_w in cutlass.range_constexpr(4):
                    flat_w = tidx + it_w * _THREADS_4
                    ck_w = flat_w // _BN_32
                    cn_w = flat_w % _BN_32
                    cw32 = c0 + ck_w
                    nw32 = n0 + cn_w
                    vg_w = cutlass.Float32(0.0)
                    vp_w = cutlass.Float32(0.0)
                    if cw32 < C and nw32 < NOUT:
                        ptr_g = glu_ptr + (
                            cutlass.Int64(cw32) * g_s0 + cutlass.Int64(nw32) * g_s2
                        ) * cutlass.Int64(self.w_bytes)
                        vg_w = ld_elem_f32(ptr_g, self.w_dt)
                        vp_w = ld_elem_f32(ptr_g + g_s1 * cutlass.Int64(self.w_bytes), self.w_dt)
                    st_shared_f32(swg_u32 + (ck_w * _SW_F32_STRIDE + cn_w) * 4, vg_w)
                    st_shared_f32(swp_u32 + (ck_w * _SW_F32_STRIDE + cn_w) * 4, vp_w)

                cute.arch.sync_threads()

                c_off_base = cutlass.Int32(0) if cutlass.const_expr(self.chunked) else c0
                for kk in cutlass.range_constexpr(_BK_32):
                    a_lo = ld_shared_f32(sx_u32 + (fp32_r_lo_loc * sx_stride + c_off_base + kk) * 4)
                    a_hi = ld_shared_f32(sx_u32 + (fp32_r_hi_loc * sx_stride + c_off_base + kk) * 4)
                    g0, g1, g2, g3 = ld_shared_v4_b32(swg_u32 + (kk * _SW_F32_STRIDE + fp32_col_loc) * 4)
                    p0, p1, p2, p3 = ld_shared_v4_b32(swp_u32 + (kk * _SW_F32_STRIDE + fp32_col_loc) * 4)
                    gf0, gf1, gf2, gf3 = i32_as_f32(g0), i32_as_f32(g1), i32_as_f32(g2), i32_as_f32(g3)
                    pf0, pf1, pf2, pf3 = i32_as_f32(p0), i32_as_f32(p1), i32_as_f32(p2), i32_as_f32(p3)
                    acc_g32[0] = acc_g32[0] + a_lo * gf0
                    acc_g32[1] = acc_g32[1] + a_lo * gf1
                    acc_g32[2] = acc_g32[2] + a_lo * gf2
                    acc_g32[3] = acc_g32[3] + a_lo * gf3
                    acc_g32[4] = acc_g32[4] + a_hi * gf0
                    acc_g32[5] = acc_g32[5] + a_hi * gf1
                    acc_g32[6] = acc_g32[6] + a_hi * gf2
                    acc_g32[7] = acc_g32[7] + a_hi * gf3
                    acc_p32[0] = acc_p32[0] + a_lo * pf0
                    acc_p32[1] = acc_p32[1] + a_lo * pf1
                    acc_p32[2] = acc_p32[2] + a_lo * pf2
                    acc_p32[3] = acc_p32[3] + a_lo * pf3
                    acc_p32[4] = acc_p32[4] + a_hi * pf0
                    acc_p32[5] = acc_p32[5] + a_hi * pf1
                    acc_p32[6] = acc_p32[6] + a_hi * pf2
                    acc_p32[7] = acc_p32[7] + a_hi * pf3

                cute.arch.sync_threads()

            ep32_col_base = n0 + fp32_col_loc
            ep32_r_lo = m0 + fp32_r_lo_loc
            ep32_r_hi = m0 + fp32_r_hi_loc
            keep_lo = ld_shared_f32(smask_u32 + fp32_r_lo_loc * 4)
            keep_hi = ld_shared_f32(smask_u32 + fp32_r_hi_loc * 4)
            for ep_q in cutlass.range_constexpr(4):
                ep_col = ep32_col_base + ep_q
                if ep_col < NOUT:
                    if ep32_r_lo < M:
                        val_lo = (
                            sigmoid_f32(round_to_dtype_f32(acc_g32[ep_q], self.w_dt))
                            * round_to_dtype_f32(acc_p32[ep_q], self.w_dt)
                            * keep_lo
                        )
                        ptr_lo = out_ptr + (cutlass.Int64(ep_col) * o_s0 + cutlass.Int64(ep32_r_lo) * o_s1) * cutlass.Int64(
                            self.out_bytes
                        )
                        st_elem_f32(ptr_lo, val_lo, self.out_dt)
                    if ep32_r_hi < M:
                        val_hi = (
                            sigmoid_f32(round_to_dtype_f32(acc_g32[4 + ep_q], self.w_dt))
                            * round_to_dtype_f32(acc_p32[4 + ep_q], self.w_dt)
                            * keep_hi
                        )
                        ptr_hi = out_ptr + (cutlass.Int64(ep_col) * o_s0 + cutlass.Int64(ep32_r_hi) * o_s1) * cutlass.Int64(
                            self.out_bytes
                        )
                        st_elem_f32(ptr_hi, val_hi, self.out_dt)

    @cute.kernel
    def kernel_fp16(
        self,
        x_ptr: cutlass.Int64,
        sc_ptr: cutlass.Int64,
        of_ptr: cutlass.Int64,
        glu_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        NOUT: cutlass.Int32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        m_s0: cutlass.Int64,
        m_s1: cutlass.Int64,
        g_s0: cutlass.Int64,
        g_s1: cutlass.Int64,
        g_s2: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, _, _ = cute.arch.block_idx()

        m0 = pid_m * _BM_16
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)
        eps = cutlass.Float32(constants.LAYER_NORM_EPS)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sx_ptr_u32 = smem_u32
        smask_u32 = smem_u32 + 512
        smean_u32 = smem_u32 + 768
        srstd_u32 = smem_u32 + 1024
        sx_u32 = smem_u32 + self.hdr_words * 4
        sx_slabs = 4 if cutlass.const_expr(not self.chunked) else 1
        sw0_u32 = sx_u32 + sx_slabs * _SLAB_WORDS_16 * 4

        # Phase 0: precompute [64] 2-level X row pointers and cache mask values
        if tidx < _BM_16:
            m_row = m0 + tidx
            xr_p = cutlass.Int64(0)
            keep_v = cutlass.Float32(0.0)
            if m_row < M:
                mr64 = cutlass.Int64(m_row)
                outer_r = mr64 // inner64
                inner_r = mr64 - outer_r * inner64
                xr_p = x_ptr + (outer_r * x_s0 + inner_r * x_s1) * cutlass.Int64(2)
                keep_v = ld_elem_f32(
                    mask_ptr + (outer_r * m_s0 + inner_r * m_s1) * cutlass.Int64(self.mask_bytes),
                    self.mask_dt,
                )
            st_shared_i64(sx_ptr_u32 + tidx * 8, xr_p)
            st_shared_f32(smask_u32 + tidx * 4, keep_v)
        cute.arch.sync_threads()

        c_tiles = (C + _BK_16 - 1) // _BK_16
        if cutlass.const_expr(not self.chunked):
            if cutlass.const_expr(self.vec_x16):
                _tm_load_sx_cached_async_8w(x_ptr, sx_ptr_u32, sx_u32, M, C, m0, tidx)
                cp_async_commit()
                cp_async_wait_group_0()
                cute.arch.sync_threads()
                _tm_norm_sx_inplace_8w(
                    sx_u32, sc_ptr, of_ptr, M, C, eps, m0, warp, lane,
                    self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes, self.fast_variance,
                )
                cute.arch.sync_threads()
            elif cutlass.const_expr(self.vec_x):
                _tm_fill_sx_cached_vec(
                    sx_ptr_u32, sx_u32, sc_ptr, of_ptr, M, C, eps, m0, warp, lane,
                    self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes, self.fast_variance,
                )
            else:
                _tm_compute_ln_stats_ptrs(
                    sx_ptr_u32, smean_u32, srstd_u32, M, C, eps, x_s2, m0, warp, lane,
                    self.in_dt, self.fast_variance, self.vec_x,
                )
                for sc_blk in cutlass.range(c_tiles, unroll=1):
                    _tm_fill_sx_slab_scalar(
                        sx_ptr_u32, smean_u32, srstd_u32, sx_u32 + sc_blk * _SLAB_WORDS_16 * 4,
                        sc_ptr, of_ptr, M, C, x_s2, m0, sc_blk * _BK_16, tidx,
                        self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes,
                    )
                cute.arch.sync_threads()
        else:
            _tm_compute_ln_stats_ptrs(
                sx_ptr_u32, smean_u32, srstd_u32, M, C, eps, x_s2, m0, warp, lane,
                self.in_dt, self.fast_variance, self.vec_x,
            )

        n_blocks = (NOUT + _BN_16 - 1) // _BN_16
        h16_warp_r = warp >> 1
        h16_warp_c = warp & 1
        h16_gid = lane >> 2
        h16_tid = lane & 3

        for nb in cutlass.range(n_blocks, unroll=1):
            n0 = nb * _BN_16
            acc_g16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc_p16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc_g16.fill(0.0)
            acc_p16.fill(0.0)

            if cutlass.const_expr((not self.chunked) and self.vec_w):
                _tm_load_glu_async(glu_ptr, sw0_u32, sw0_u32 + _SLAB_WORDS_16 * 4, 0, n0, C, NOUT, g_s0, g_s1, tidx)
                cp_async_commit()
                for cb in cutlass.range(c_tiles, unroll=1):
                    cur_st = cb & 1
                    nxt_st = cur_st ^ 1
                    swg_cur = sw0_u32 + cur_st * (2 * _SLAB_WORDS_16 * 4)
                    swp_cur = swg_cur + _SLAB_WORDS_16 * 4
                    swg_nxt = sw0_u32 + nxt_st * (2 * _SLAB_WORDS_16 * 4)
                    swp_nxt = swg_nxt + _SLAB_WORDS_16 * 4
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    if cb + 1 < c_tiles:
                        _tm_load_glu_async(
                            glu_ptr, swg_nxt, swp_nxt, (cb + 1) * _BK_16, n0, C, NOUT, g_s0, g_s1, tidx
                        )
                        cp_async_commit()
                    _tm_proj_mma_k32(
                        sx_u32 + cb * _SLAB_WORDS_16 * 4, swg_cur, swp_cur,
                        acc_g16, acc_p16, h16_warp_r, h16_warp_c, lane, self.w_dt,
                    )
            else:
                swg0_u32 = sw0_u32
                swp0_u32 = sw0_u32 + _SLAB_WORDS_16 * 4
                for cb in cutlass.range(c_tiles, unroll=1):
                    c0 = cb * _BK_16
                    if cutlass.const_expr(self.chunked):
                        _tm_fill_sx_slab_scalar(
                            sx_ptr_u32, smean_u32, srstd_u32, sx_u32,
                            sc_ptr, of_ptr, M, C, x_s2, m0, c0, tidx,
                            self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes,
                        )
                    if cutlass.const_expr(self.vec_w):
                        _tm_load_glu_async(glu_ptr, swg0_u32, swp0_u32, c0, n0, C, NOUT, g_s0, g_s1, tidx)
                        cp_async_commit()
                        cp_async_wait_group_0()
                    else:
                        _tm_load_glu_scalar(glu_ptr, swg0_u32, swp0_u32, c0, n0, C, NOUT, g_s0, g_s1, g_s2, self.w_dt, tidx)
                    cute.arch.sync_threads()
                    sx_slab = (sx_u32 + cb * _SLAB_WORDS_16 * 4) if cutlass.const_expr(not self.chunked) else sx_u32
                    _tm_proj_mma_k32(sx_slab, swg0_u32, swp0_u32, acc_g16, acc_p16, h16_warp_r, h16_warp_c, lane, self.w_dt)
                    cute.arch.sync_threads()

            # Phase 3: Coalesced SMEM transpose epilogue -> channel-major out[col, row]
            if cutlass.const_expr(self.out_dt != DTYPE_FP32):
                cute.arch.sync_threads()
                sout_u32 = sw0_u32
                mr_lo = h16_warp_r * 16 + h16_gid
                mr_hi = mr_lo + 8
                keep_lo = ld_shared_f32(smask_u32 + mr_lo * 4)
                keep_hi = ld_shared_f32(smask_u32 + mr_hi * 4)
                for ep_nj in cutlass.range_constexpr(4):
                    col_loc0 = h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                    col_loc1 = col_loc0 + 1
                    ep_base = ep_nj * 4
                    if n0 + col_loc0 < NOUT:
                        v00 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 0], self.w_dt)) * round_to_dtype_f32(
                            acc_p16[ep_base + 0], self.w_dt
                        ) * keep_lo
                        v10 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 2], self.w_dt)) * round_to_dtype_f32(
                            acc_p16[ep_base + 2], self.w_dt
                        ) * keep_hi
                        st_shared_half_from_f32(sout_u32 + (col_loc0 * 72 + mr_lo) * 2, v00, self.out_dt)
                        st_shared_half_from_f32(sout_u32 + (col_loc0 * 72 + mr_hi) * 2, v10, self.out_dt)
                    if n0 + col_loc1 < NOUT:
                        v01 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 1], self.w_dt)) * round_to_dtype_f32(
                            acc_p16[ep_base + 1], self.w_dt
                        ) * keep_lo
                        v11 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 3], self.w_dt)) * round_to_dtype_f32(
                            acc_p16[ep_base + 3], self.w_dt
                        ) * keep_hi
                        st_shared_half_from_f32(sout_u32 + (col_loc1 * 72 + mr_lo) * 2, v01, self.out_dt)
                        st_shared_half_from_f32(sout_u32 + (col_loc1 * 72 + mr_hi) * 2, v11, self.out_dt)
                cute.arch.sync_threads()

                for it_ep in cutlass.range_constexpr(2):
                    grp = tidx + it_ep * _THREADS_8
                    col_loc = grp >> 3
                    r_loc = (grp & 7) * 8
                    g_col = n0 + col_loc
                    g_row = m0 + r_loc
                    s_off_b = (col_loc * 72 + r_loc) * 2
                    if g_col < NOUT and g_row < M:
                        col_base = out_ptr + cutlass.Int64(g_col) * o_s0 * cutlass.Int64(2)
                        if cutlass.const_expr(self.vec_out16):
                            if g_row + 7 < M:
                                v0, v1, v2, v3 = ld_shared_v4_b32(sout_u32 + s_off_b)
                                st_global_v4_b32(
                                    col_base + cutlass.Int64(g_row) * cutlass.Int64(2), v0, v1, v2, v3
                                )
                            else:
                                _tm_proj_store_tail8(col_base, sout_u32, s_off_b, g_row, M, o_s1)
                        else:
                            _tm_proj_store_tail8(col_base, sout_u32, s_off_b, g_row, M, o_s1)
            else:
                mr_lo = h16_warp_r * 16 + h16_gid
                mr_hi = mr_lo + 8
                r_lo = m0 + mr_lo
                r_hi = m0 + mr_hi
                keep_lo = ld_shared_f32(smask_u32 + mr_lo * 4)
                keep_hi = ld_shared_f32(smask_u32 + mr_hi * 4)
                for ep_nj in cutlass.range_constexpr(4):
                    col_loc0 = n0 + h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                    col_loc1 = col_loc0 + 1
                    ep_base = ep_nj * 4
                    if col_loc0 < NOUT:
                        cbase0 = out_ptr + cutlass.Int64(col_loc0) * o_s0 * cutlass.Int64(4)
                        if r_lo < M:
                            v00 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 0], self.w_dt)) * round_to_dtype_f32(
                                acc_p16[ep_base + 0], self.w_dt
                            ) * keep_lo
                            st_elem_f32(cbase0 + cutlass.Int64(r_lo) * o_s1 * cutlass.Int64(4), v00, self.out_dt)
                        if r_hi < M:
                            v10 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 2], self.w_dt)) * round_to_dtype_f32(
                                acc_p16[ep_base + 2], self.w_dt
                            ) * keep_hi
                            st_elem_f32(cbase0 + cutlass.Int64(r_hi) * o_s1 * cutlass.Int64(4), v10, self.out_dt)
                    if col_loc1 < NOUT:
                        cbase1 = out_ptr + cutlass.Int64(col_loc1) * o_s0 * cutlass.Int64(4)
                        if r_lo < M:
                            v01 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 1], self.w_dt)) * round_to_dtype_f32(
                                acc_p16[ep_base + 1], self.w_dt
                            ) * keep_lo
                            st_elem_f32(cbase1 + cutlass.Int64(r_lo) * o_s1 * cutlass.Int64(4), v01, self.out_dt)
                        if r_hi < M:
                            v11 = sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 3], self.w_dt)) * round_to_dtype_f32(
                                acc_p16[ep_base + 3], self.w_dt
                            ) * keep_hi
                            st_elem_f32(cbase1 + cutlass.Int64(r_hi) * o_s1 * cutlass.Int64(4), v11, self.out_dt)
            if nb + 1 < n_blocks:
                cute.arch.sync_threads()


@cute.jit
def _tm_load_stage_async(
    az_base: cutlass.Int64,
    bz_base: cutlass.Int64,
    stage_u32: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    k0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    a_s1: cutlass.Int64,
    a_s2: cutlass.Int64,
    b_s1: cutlass.Int64,
    b_s2: cutlass.Int64,
    tidx: cutlass.Int32,
    a_mode: int,
    b_mode: int,
):
    sa_u32 = stage_u32
    sb_u32 = stage_u32 + _CON_SB_OFF_16
    for it in cutlass.range_constexpr(2):
        chunk_idx = tidx + it * _THREADS_8
        if cutlass.const_expr(a_mode == 0):
            m_loc = chunk_idx >> 2
            k_chk = chunk_idx & 3
            swz_a = k_chk ^ ((m_loc >> 1) & 3)
            smem_a = sa_u32 + (m_loc * 4 + swz_a) * 16
            am = m0 + m_loc
            ak = k0 + k_chk * 8
            ok_a = (am < M) and (ak < K)
            sm_a = cutlass.Int64(am) if ok_a else cutlass.Int64(0)
            sk_a = cutlass.Int64(ak) if ok_a else cutlass.Int64(0)
            va_i32 = cutlass.Int32(1) if ok_a else cutlass.Int32(0)
            cp_async_cg_16_pred(smem_a, az_base + (sm_a * a_s1 + sk_a) * cutlass.Int64(2), va_i32)
        else:
            pan_a = chunk_idx >> 8
            in_pa = chunk_idx & 255
            k_loc_a = in_pa >> 3
            m_chk_a = in_pa & 7
            swz_a = m_chk_a ^ (k_loc_a & 7)
            smem_a = sa_u32 + pan_a * 4096 + (k_loc_a * 8 + swz_a) * 16
            ak = k0 + k_loc_a
            am = m0 + pan_a * 64 + m_chk_a * 8
            ok_a = (ak < K) and (am < M)
            sk_a = cutlass.Int64(ak) if ok_a else cutlass.Int64(0)
            sm_a = cutlass.Int64(am) if ok_a else cutlass.Int64(0)
            va_i32 = cutlass.Int32(1) if ok_a else cutlass.Int32(0)
            cp_async_cg_16_pred(smem_a, az_base + (sk_a * a_s2 + sm_a) * cutlass.Int64(2), va_i32)

        if cutlass.const_expr(b_mode == 0):
            pan_b = chunk_idx >> 8
            in_pb = chunk_idx & 255
            k_loc_b = in_pb >> 3
            n_chk_b = in_pb & 7
            swz_b = n_chk_b ^ (k_loc_b & 7)
            smem_b = sb_u32 + pan_b * 4096 + (k_loc_b * 8 + swz_b) * 16
            bk = k0 + k_loc_b
            bn = n0 + pan_b * 64 + n_chk_b * 8
            ok_b = (bk < K) and (bn < N)
            sk_b = cutlass.Int64(bk) if ok_b else cutlass.Int64(0)
            sn_b = cutlass.Int64(bn) if ok_b else cutlass.Int64(0)
            vb_i32 = cutlass.Int32(1) if ok_b else cutlass.Int32(0)
            cp_async_cg_16_pred(smem_b, bz_base + (sk_b * b_s1 + sn_b) * cutlass.Int64(2), vb_i32)
        else:
            n_loc = chunk_idx >> 2
            k_chk_b = chunk_idx & 3
            swz_b = k_chk_b ^ ((n_loc >> 1) & 3)
            smem_b = sb_u32 + (n_loc * 4 + swz_b) * 16
            bn = n0 + n_loc
            bk = k0 + k_chk_b * 8
            ok_b = (bn < N) and (bk < K)
            sn_b = cutlass.Int64(bn) if ok_b else cutlass.Int64(0)
            sk_b = cutlass.Int64(bk) if ok_b else cutlass.Int64(0)
            vb_i32 = cutlass.Int32(1) if ok_b else cutlass.Int32(0)
            cp_async_cg_16_pred(smem_b, bz_base + (sk_b + sn_b * b_s2) * cutlass.Int64(2), vb_i32)


@cute.jit
def _tm_load_stage_generic(
    az_base: cutlass.Int64,
    bz_base: cutlass.Int64,
    stage_u32: cutlass.Int32,
    m0: cutlass.Int32,
    n0: cutlass.Int32,
    k0: cutlass.Int32,
    M: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    a_s1: cutlass.Int64,
    a_s2: cutlass.Int64,
    b_s1: cutlass.Int64,
    b_s2: cutlass.Int64,
    tidx: cutlass.Int32,
    a_dt: int,
    b_dt: int,
    a_bytes: int,
    b_bytes: int,
):
    sa_u32 = stage_u32
    sb_u32 = stage_u32 + _CON_SB_OFF_16
    for it in cutlass.range_constexpr(16):
        flat = tidx + it * _THREADS_8
        mr_a = flat >> 5
        mk_a = flat & 31
        am = m0 + mr_a
        ak = k0 + mk_a
        va = cutlass.Float32(0.0)
        if am < M and ak < K:
            va = ld_elem_f32(az_base + (cutlass.Int64(am) * a_s1 + cutlass.Int64(ak) * a_s2) * cutlass.Int64(a_bytes), a_dt)
        swz_a = (mk_a >> 3) ^ ((mr_a >> 1) & 3)
        st_shared_half_from_f32(sa_u32 + (mr_a * 4 + swz_a) * 16 + (mk_a & 7) * 2, va, a_dt)

        bk_loc = flat >> 7
        bn_loc = flat & 127
        bk = k0 + bk_loc
        bn = n0 + bn_loc
        vb = cutlass.Float32(0.0)
        if bk < K and bn < N:
            vb = ld_elem_f32(bz_base + (cutlass.Int64(bk) * b_s1 + cutlass.Int64(bn) * b_s2) * cutlass.Int64(b_bytes), b_dt)
        swz_b = (bk_loc >> 3) ^ ((bn_loc >> 1) & 3)
        st_shared_half_from_f32(sb_u32 + (bn_loc * 4 + swz_b) * 16 + (bk_loc & 7) * 2, vb, a_dt)


@cute.jit
def _tm_mma_k32(
    stage_u32: cutlass.Int32,
    acc: cute.Tensor,
    warp_r: cutlass.Int32,
    warp_c: cutlass.Int32,
    lane: cutlass.Int32,
    a_dt: int,
    a_mode: int,
    b_mode: int,
):
    sa_u32 = stage_u32
    sb_u32 = stage_u32 + _CON_SB_OFF_16
    lane_sub16 = lane & 15
    lane_hi = lane >> 4
    lane_mid = (lane >> 3) & 1
    lane_trans_k = (lane_hi << 3) | (lane & 7)
    b_panel_base = sb_u32 + (warp_c >> 1) * 4096
    b_nchunk_base = (warp_c & 1) * 4 + lane_hi
    b_n_loc_base = warp_c * 32 + lane_trans_k

    for ks in cutlass.range_constexpr(2):
        if cutlass.const_expr(b_mode == 0):
            bk0 = ks * 16 + lane_sub16
            bk_swz = bk0 & 7
            b00, b01, b10, b11 = ldmatrix_m8n8_x4_trans_b16(
                b_panel_base + (bk0 * 8 + (b_nchunk_base ^ bk_swz)) * 16
            )
            b20, b21, b30, b31 = ldmatrix_m8n8_x4_trans_b16(
                b_panel_base + (bk0 * 8 + ((b_nchunk_base + 2) ^ bk_swz)) * 16
            )
        else:
            bk_chk = ks * 2 + lane_mid
            b00, b01, b10, b11 = ldmatrix_m8n8_x4_b16(
                sb_u32 + (b_n_loc_base * 4 + (bk_chk ^ ((b_n_loc_base >> 1) & 3))) * 16
            )
            b_n_loc1 = b_n_loc_base + 16
            b20, b21, b30, b31 = ldmatrix_m8n8_x4_b16(
                sb_u32 + (b_n_loc1 * 4 + (bk_chk ^ ((b_n_loc1 >> 1) & 3))) * 16
            )

        for k_mi in cutlass.range_constexpr(4):
            if cutlass.const_expr(a_mode == 1):
                ak_loc = ks * 16 + lane_trans_k
                am_chk = k_mi * 2 + lane_mid
                a0, a1, a2, a3 = ldmatrix_m8n8_x4_trans_b16(
                    sa_u32 + warp_r * 4096 + (ak_loc * 8 + (am_chk ^ (ak_loc & 7))) * 16
                )
            else:
                ar_loc = warp_r * 64 + k_mi * 16 + lane_sub16
                ak_chk = ks * 2 + lane_hi
                a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
                    sa_u32 + (ar_loc * 4 + (ak_chk ^ ((ar_loc >> 1) & 3))) * 16
                )

            kb = k_mi * 16
            d0, d1, d2, d3 = mma_m16n8k16_f32(a_dt, a0, a1, a2, a3, b00, b01, acc[kb + 0], acc[kb + 1], acc[kb + 2], acc[kb + 3])
            acc[kb + 0], acc[kb + 1], acc[kb + 2], acc[kb + 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = mma_m16n8k16_f32(a_dt, a0, a1, a2, a3, b10, b11, acc[kb + 4], acc[kb + 5], acc[kb + 6], acc[kb + 7])
            acc[kb + 4], acc[kb + 5], acc[kb + 6], acc[kb + 7] = d0, d1, d2, d3
            d0, d1, d2, d3 = mma_m16n8k16_f32(a_dt, a0, a1, a2, a3, b20, b21, acc[kb + 8], acc[kb + 9], acc[kb + 10], acc[kb + 11])
            acc[kb + 8], acc[kb + 9], acc[kb + 10], acc[kb + 11] = d0, d1, d2, d3
            d0, d1, d2, d3 = mma_m16n8k16_f32(a_dt, a0, a1, a2, a3, b30, b31, acc[kb + 12], acc[kb + 13], acc[kb + 14], acc[kb + 15])
            acc[kb + 12], acc[kb + 13], acc[kb + 14], acc[kb + 15] = d0, d1, d2, d3


class _TrimulContractKernel:
    """Batched GEMM ``out[z] = a[z] @ b[z]`` with fixed ascending K-order and ``GROUP_M=8`` swizzle."""

    def __init__(self, a_dt: int, b_dt: int, out_dt: int, a_mode: int = 2, b_mode: int = 2, vec_out: bool = False):
        self.a_dt = int(a_dt)
        self.b_dt = int(b_dt)
        self.out_dt = int(out_dt)
        self.a_mode = int(a_mode)
        self.b_mode = int(b_mode)
        self.vec_out = bool(vec_out)
        self.is_fp32 = self.a_dt == DTYPE_FP32
        self.use_async = (not self.is_fp32) and (self.a_mode != 2) and (self.b_mode != 2)
        self.bm = _CON_BM_32 if self.is_fp32 else _CON_BM_16
        self.bn = _CON_BN_32 if self.is_fp32 else _CON_BN_16
        self.bk = _CON_BK_32 if self.is_fp32 else _CON_BK_16
        self.threads = _THREADS_4 if self.is_fp32 else _THREADS_8
        self.words = _CON_WORDS_32 if self.is_fp32 else (_CON_WORDS_16_STG3 if self.use_async else _CON_WORDS_16_STG1)
        self.a_bytes = 4 if self.a_dt == DTYPE_FP32 else 2
        self.b_bytes = 4 if self.b_dt == DTYPE_FP32 else 2
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.storage = None

    @cute.jit
    def __call__(
        self,
        a_ptr: cutlass.Int64,
        b_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
        Z: cutlass.Int32,
        a_s0: cutlass.Int64,
        a_s1: cutlass.Int64,
        a_s2: cutlass.Int64,
        b_s0: cutlass.Int64,
        b_s1: cutlass.Int64,
        b_s2: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_tm_smem(self.words)
        if cutlass.const_expr(self.is_fp32):
            self.kernel_fp32(
                a_ptr, b_ptr, out_ptr, M, N, K,
                a_s0, a_s1, a_s2, b_s0, b_s1, b_s2, o_s0, o_s1, o_s2,
                num_m, num_n,
            ).launch(grid=[grid_x, Z, 1], block=[self.threads, 1, 1], stream=stream)
        else:
            self.kernel_fp16(
                a_ptr, b_ptr, out_ptr, M, N, K,
                a_s0, a_s1, a_s2, b_s0, b_s1, b_s2, o_s0, o_s1, o_s2,
                num_m, num_n,
            ).launch(grid=[grid_x, Z, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel_fp32(
        self,
        a_ptr: cutlass.Int64,
        b_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
        a_s0: cutlass.Int64,
        a_s1: cutlass.Int64,
        a_s2: cutlass.Int64,
        b_s0: cutlass.Int64,
        b_s1: cutlass.Int64,
        b_s2: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, z, _ = cute.arch.block_idx()

        group_m = cutlass.Int32(constants.TRIMUL_GROUP_M)
        group = group_m * num_n
        first_m = (pid // group) * group_m
        rem_m = num_m - first_m
        size_m = rem_m if rem_m < group_m else group_m
        in_grp = pid % group
        pid_m = first_m + (in_grp % size_m)
        pid_n = in_grp // size_m
        m0 = pid_m * self.bm
        n0 = pid_n * self.bn

        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        z64 = cutlass.Int64(z)

        az_base = a_ptr + z64 * a_s0 * cutlass.Int64(self.a_bytes)
        bz_base = b_ptr + z64 * b_s0 * cutlass.Int64(self.b_bytes)
        oz_base = out_ptr + z64 * o_s0 * cutlass.Int64(self.out_bytes)

        storage = utils.SmemAllocator().allocate(self.storage)
        sa_u32 = smem_ptr_u32(storage.buf.data_ptr())
        k_tiles = (K + self.bk - 1) // self.bk

        fp32_warp_r = warp // 2
        fp32_warp_c = warp & 1
        fp32_tr = lane >> 3
        fp32_tc = lane & 7
        fp32_col_loc = fp32_warp_c * 32 + fp32_tc * 4
        sb_u32 = sa_u32 + (_CON_BM_32 * _SX_STREAM_F32_STRIDE) * 4
        acc32 = cute.make_rmem_tensor((16,), cutlass.Float32)
        acc32.fill(0.0)
        for k_blk32 in cutlass.range(k_tiles, unroll=1):
            k0 = k_blk32 * _CON_BK_32
            for it_a in cutlass.range_constexpr(4):
                flat_a = tidx + it_a * _THREADS_4
                k_mr = flat_a // _CON_BK_32
                mk_a = flat_a % _CON_BK_32
                mx32 = m0 + k_mr
                kx32 = k0 + mk_a
                va = cutlass.Float32(0.0)
                if mx32 < M and kx32 < K:
                    va = ld_elem_f32(
                        az_base + (cutlass.Int64(mx32) * a_s1 + cutlass.Int64(kx32) * a_s2) * cutlass.Int64(4),
                        self.a_dt,
                    )
                st_shared_f32(sa_u32 + (k_mr * _SX_STREAM_F32_STRIDE + mk_a) * 4, va)

            for it_b in cutlass.range_constexpr(8):
                flat_b = tidx + it_b * _THREADS_4
                kr_b = flat_b // _CON_BN_32
                nc_b = flat_b % _CON_BN_32
                kb32 = k0 + kr_b
                nb32 = n0 + nc_b
                vb = cutlass.Float32(0.0)
                if kb32 < K and nb32 < N:
                    vb = ld_elem_f32(
                        bz_base + (cutlass.Int64(kb32) * b_s1 + cutlass.Int64(nb32) * b_s2) * cutlass.Int64(4),
                        self.b_dt,
                    )
                st_shared_f32(sb_u32 + (kr_b * _CON_SB_F32_STRIDE + nc_b) * 4, vb)

            cute.arch.sync_threads()

            for kk in cutlass.range_constexpr(_CON_BK_32):
                b0_i, b1_i, b2_i, b3_i = ld_shared_v4_b32(sb_u32 + (kk * _CON_SB_F32_STRIDE + fp32_col_loc) * 4)
                b0, b1, b2, b3 = i32_as_f32(b0_i), i32_as_f32(b1_i), i32_as_f32(b2_i), i32_as_f32(b3_i)
                for k_rr in cutlass.range_constexpr(4):
                    mr_k = fp32_warp_r * 16 + k_rr * 4 + fp32_tr
                    a_val = ld_shared_f32(sa_u32 + (mr_k * _SX_STREAM_F32_STRIDE + kk) * 4)
                    k_base = k_rr * 4
                    acc32[k_base + 0] = acc32[k_base + 0] + a_val * b0
                    acc32[k_base + 1] = acc32[k_base + 1] + a_val * b1
                    acc32[k_base + 2] = acc32[k_base + 2] + a_val * b2
                    acc32[k_base + 3] = acc32[k_base + 3] + a_val * b3

            cute.arch.sync_threads()

        ep32_col_base = n0 + fp32_col_loc
        for ep_rr in cutlass.range_constexpr(4):
            ep_m = m0 + fp32_warp_r * 16 + ep_rr * 4 + fp32_tr
            if ep_m < M:
                ep32_row_ptr = oz_base + cutlass.Int64(ep_m) * o_s1 * cutlass.Int64(self.out_bytes)
                ep_base = ep_rr * 4
                for ep_coff in cutlass.range_constexpr(4):
                    ep_col = ep32_col_base + ep_coff
                    if ep_col < N:
                        st_elem_f32(
                            ep32_row_ptr + cutlass.Int64(ep_col) * o_s2 * cutlass.Int64(self.out_bytes),
                            acc32[ep_base + ep_coff],
                            self.out_dt,
                        )

    @cute.kernel
    def kernel_fp16(
        self,
        a_ptr: cutlass.Int64,
        b_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
        a_s0: cutlass.Int64,
        a_s1: cutlass.Int64,
        a_s2: cutlass.Int64,
        b_s0: cutlass.Int64,
        b_s1: cutlass.Int64,
        b_s2: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, z, _ = cute.arch.block_idx()

        group_m = cutlass.Int32(constants.TRIMUL_GROUP_M)
        group = group_m * num_n
        first_m = (pid // group) * group_m
        rem_m = num_m - first_m
        size_m = rem_m if rem_m < group_m else group_m
        in_grp = pid % group
        pid_m = first_m + (in_grp % size_m)
        pid_n = in_grp // size_m
        m0 = pid_m * _CON_BM_16
        n0 = pid_n * _CON_BN_16

        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        z64 = cutlass.Int64(z)

        az_base = a_ptr + z64 * a_s0 * cutlass.Int64(self.a_bytes)
        bz_base = b_ptr + z64 * b_s0 * cutlass.Int64(self.b_bytes)
        oz_base = out_ptr + z64 * o_s0 * cutlass.Int64(self.out_bytes)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        k_tiles = (K + _CON_BK_16 - 1) // _CON_BK_16

        h16_warp_r = warp // 4  # 0..1 (64 rows/warp)
        h16_warp_c = warp & 3   # 0..3 (32 cols/warp)
        h16_gid = lane >> 2
        h16_tid = lane & 3
        acc16 = cute.make_rmem_tensor((64,), cutlass.Float32)
        acc16.fill(0.0)

        if cutlass.const_expr(self.use_async):
            s_cur = cutlass.Int32(0)
            s_nxt = cutlass.Int32(1)
            s_issue = cutlass.Int32(2)
            if k_tiles > 0:
                _tm_load_stage_async(
                    az_base, bz_base, smem_u32, m0, n0, cutlass.Int32(0), M, N, K,
                    a_s1, a_s2, b_s1, b_s2, tidx, self.a_mode, self.b_mode,
                )
                cp_async_commit()
                if k_tiles > 1:
                    _tm_load_stage_async(
                        az_base, bz_base, smem_u32 + _CON_STAGE_BYTES_16, m0, n0, cutlass.Int32(_CON_BK_16), M, N, K,
                        a_s1, a_s2, b_s1, b_s2, tidx, self.a_mode, self.b_mode,
                    )
                cp_async_commit()

            for k_blk16 in cutlass.range(k_tiles, unroll=1):
                cp_async_wait_group_1()
                cute.arch.sync_threads()
                if k_blk16 + 2 < k_tiles:
                    _tm_load_stage_async(
                        az_base, bz_base, smem_u32 + s_issue * _CON_STAGE_BYTES_16, m0, n0,
                        (k_blk16 + 2) * _CON_BK_16, M, N, K,
                        a_s1, a_s2, b_s1, b_s2, tidx, self.a_mode, self.b_mode,
                    )
                cp_async_commit()
                _tm_mma_k32(
                    smem_u32 + s_cur * _CON_STAGE_BYTES_16, acc16, h16_warp_r, h16_warp_c, lane,
                    self.a_dt, self.a_mode, self.b_mode,
                )
                old_cur = s_cur
                s_cur = s_nxt
                s_nxt = s_issue
                s_issue = old_cur
            cp_async_wait_group_0()
        else:
            for k_blk16 in cutlass.range(k_tiles, unroll=1):
                _tm_load_stage_generic(
                    az_base, bz_base, smem_u32, m0, n0, k_blk16 * _CON_BK_16, M, N, K,
                    a_s1, a_s2, b_s1, b_s2, tidx, self.a_dt, self.b_dt, self.a_bytes, self.b_bytes,
                )
                cute.arch.sync_threads()
                _tm_mma_k32(smem_u32, acc16, h16_warp_r, h16_warp_c, lane, self.a_dt, 2, 2)
                cute.arch.sync_threads()

        for ep_mi in cutlass.range_constexpr(4):
            ep_rlo = m0 + h16_warp_r * 64 + ep_mi * 16 + h16_gid
            ep_rhi = ep_rlo + 8
            for ep_nj in cutlass.range_constexpr(4):
                ep_c0 = n0 + h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                ep_c1 = ep_c0 + 1
                ep_base = (ep_mi * 4 + ep_nj) * 4
                if ep_rlo < M:
                    row_ptr_lo = oz_base + cutlass.Int64(ep_rlo) * o_s1 * cutlass.Int64(self.out_bytes)
                    if cutlass.const_expr(self.vec_out):
                        if ep_c0 < N:
                            st_global_b32(
                                row_ptr_lo + cutlass.Int64(ep_c0) * cutlass.Int64(2),
                                pack_halfx2_f32(acc16[ep_base + 0], acc16[ep_base + 1], self.out_dt),
                            )
                    else:
                        if ep_c0 < N:
                            st_elem_f32(
                                row_ptr_lo + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 0],
                                self.out_dt,
                            )
                        if ep_c1 < N:
                            st_elem_f32(
                                row_ptr_lo + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 1],
                                self.out_dt,
                            )
                if ep_rhi < M:
                    row_ptr_hi = oz_base + cutlass.Int64(ep_rhi) * o_s1 * cutlass.Int64(self.out_bytes)
                    if cutlass.const_expr(self.vec_out):
                        if ep_c0 < N:
                            st_global_b32(
                                row_ptr_hi + cutlass.Int64(ep_c0) * cutlass.Int64(2),
                                pack_halfx2_f32(acc16[ep_base + 2], acc16[ep_base + 3], self.out_dt),
                            )
                    else:
                        if ep_c0 < N:
                            st_elem_f32(
                                row_ptr_hi + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 2],
                                self.out_dt,
                            )
                        if ep_c1 < N:
                            st_elem_f32(
                                row_ptr_hi + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc16[ep_base + 3],
                                self.out_dt,
                            )


@cute.jit
def _compute_dual_ln_stats(
    cij_ptr: cutlass.Int64,
    x_ptr: cutlass.Int64,
    st_mean_u32: cutlass.Int32,
    st_rstd_u32: cutlass.Int32,
    sx_mean_u32: cutlass.Int32,
    sx_rstd_u32: cutlass.Int32,
    M: cutlass.Int32,
    inner64: cutlass.Int64,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    cij_s0: cutlass.Int64,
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
    rows_per_warp = bm // _WARPS_4
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    c_iters = (C + 31) // 32
    for rr in cutlass.range_constexpr(rows_per_warp):
        mr = warp * rows_per_warp + rr
        m = m0 + mr
        tm = cutlass.Float32(0.0)
        tr = cutlass.Float32(0.0)
        xm = cutlass.Float32(0.0)
        xr = cutlass.Float32(0.0)
        if m < M:
            m64 = cutlass.Int64(m)
            outer = m64 // inner64
            inner = m64 - outer * inner64
            x_row_ptr = x_ptr + (outer * x_s0 + inner * x_s1) * cutlass.Int64(in_bytes)
            c_col_ptr = cij_ptr + m64 * cutlass.Int64(in_bytes)

            sum_t = cutlass.Float32(0.0)
            sum_tt = cutlass.Float32(0.0)
            sum_x = cutlass.Float32(0.0)
            sum_xx = cutlass.Float32(0.0)
            for ct_m in cutlass.range(c_iters, unroll=1):
                c_m = ct_m * 32 + lane
                if c_m < C:
                    c64_m = cutlass.Int64(c_m)
                    vt_m = ld_elem_f32(c_col_ptr + c64_m * cij_s0 * cutlass.Int64(in_bytes), in_dt)
                    vx_m = ld_elem_f32(x_row_ptr + c64_m * x_s2 * cutlass.Int64(in_bytes), in_dt)
                    sum_t = sum_t + vt_m
                    sum_x = sum_x + vx_m
                    if cutlass.const_expr(fast_variance):
                        sum_tt = sum_tt + vt_m * vt_m
                        sum_xx = sum_xx + vx_m * vx_m
            tm = warp_sum_f32(sum_t) * inv_c
            xm = warp_sum_f32(sum_x) * inv_c
            if cutlass.const_expr(fast_variance):
                vt_var = max_f32(warp_sum_f32(sum_tt) * inv_c - tm * tm, cutlass.Float32(0.0))
                vx_var = max_f32(warp_sum_f32(sum_xx) * inv_c - xm * xm, cutlass.Float32(0.0))
            else:
                dt_sq = cutlass.Float32(0.0)
                dx_sq = cutlass.Float32(0.0)
                for ct_v in cutlass.range(c_iters, unroll=1):
                    c_v = ct_v * 32 + lane
                    if c_v < C:
                        c64_v = cutlass.Int64(c_v)
                        vt_v = ld_elem_f32(c_col_ptr + c64_v * cij_s0 * cutlass.Int64(in_bytes), in_dt)
                        vx_v = ld_elem_f32(x_row_ptr + c64_v * x_s2 * cutlass.Int64(in_bytes), in_dt)
                        dt_sq = dt_sq + (vt_v - tm) * (vt_v - tm)
                        dx_sq = dx_sq + (vx_v - xm) * (vx_v - xm)
                vt_var = warp_sum_f32(dt_sq) * inv_c
                vx_var = warp_sum_f32(dx_sq) * inv_c
            tr = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(vt_var + eps))
            xr = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(vx_var + eps))
        if lane == 0:
            st_shared_f32(st_mean_u32 + mr * 4, tm)
            st_shared_f32(st_rstd_u32 + mr * 4, tr)
            st_shared_f32(sx_mean_u32 + mr * 4, xm)
            st_shared_f32(sx_rstd_u32 + mr * 4, xr)

    cute.arch.sync_threads()


@cute.jit
def _tm_load_cij_to_smem_async(
    cij_ptr: cutlass.Int64,
    stmp_u32: cutlass.Int32,
    m0: cutlass.Int32,
    M: cutlass.Int32,
    C: cutlass.Int32,
    cij_s0: cutlass.Int64,
    tidx: cutlass.Int32,
):
    for it in cutlass.range_constexpr(4):
        chunk_idx = tidx + it * _THREADS_8
        c_loc = chunk_idx >> 3
        m_chk = chunk_idx & 7
        swz_m = m_chk ^ (c_loc & 7)
        smem_addr = stmp_u32 + (c_loc * 8 + swz_m) * 16
        gm = m0 + m_chk * 8
        in_bounds = (c_loc < C) and (gm < M)
        safe_c = cutlass.Int64(c_loc) if in_bounds else cutlass.Int64(0)
        safe_m = cutlass.Int64(gm) if in_bounds else cutlass.Int64(0)
        valid_i32 = cutlass.Int32(1) if in_bounds else cutlass.Int32(0)
        cp_async_cg_16_pred(smem_addr, cij_ptr + (safe_c * cij_s0 + safe_m) * cutlass.Int64(2), valid_i32)


@cute.jit
def _tm_load_cij_to_smem_scalar(
    cij_ptr: cutlass.Int64,
    stmp_u32: cutlass.Int32,
    m0: cutlass.Int32,
    M: cutlass.Int32,
    C: cutlass.Int32,
    cij_s0: cutlass.Int64,
    in_dt: int,
    tidx: cutlass.Int32,
):
    for it in cutlass.range_constexpr(32):
        flat = tidx + it * _THREADS_8
        c_loc = flat >> 6
        mr = flat & 63
        gm = m0 + mr
        val = cutlass.Float32(0.0)
        if c_loc < C and gm < M:
            val = ld_elem_f32(cij_ptr + (cutlass.Int64(c_loc) * cij_s0 + cutlass.Int64(gm)) * cutlass.Int64(2), in_dt)
        swz_m = (mr >> 3) ^ (c_loc & 7)
        st_shared_half_from_f32(stmp_u32 + (c_loc * 8 + swz_m) * 16 + (mr & 7) * 2, val, in_dt)


@cute.jit
def _tm_norm_cij_smem_to_st(
    stmp_u32: cutlass.Int32,
    st_u32: cutlass.Int32,
    csc_ptr: cutlass.Int64,
    cof_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    sc_dt: int,
    sc_bytes: int,
    fast_variance: bool,
):
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    ck0 = lane
    ck1 = 32 + lane
    ck2 = 64 + lane
    ck3 = 96 + lane
    in_k0 = ck0 < C
    in_k1 = ck1 < C
    in_k2 = ck2 < C
    in_k3 = ck3 < C

    sc0 = ld_elem_f32(csc_ptr + cutlass.Int64(ck0) * cutlass.Int64(sc_bytes), sc_dt) if in_k0 else cutlass.Float32(1.0)
    sc1 = ld_elem_f32(csc_ptr + cutlass.Int64(ck1) * cutlass.Int64(sc_bytes), sc_dt) if in_k1 else cutlass.Float32(1.0)
    sc2 = ld_elem_f32(csc_ptr + cutlass.Int64(ck2) * cutlass.Int64(sc_bytes), sc_dt) if in_k2 else cutlass.Float32(1.0)
    sc3 = ld_elem_f32(csc_ptr + cutlass.Int64(ck3) * cutlass.Int64(sc_bytes), sc_dt) if in_k3 else cutlass.Float32(1.0)
    of0 = ld_elem_f32(cof_ptr + cutlass.Int64(ck0) * cutlass.Int64(sc_bytes), sc_dt) if in_k0 else cutlass.Float32(0.0)
    of1 = ld_elem_f32(cof_ptr + cutlass.Int64(ck1) * cutlass.Int64(sc_bytes), sc_dt) if in_k1 else cutlass.Float32(0.0)
    of2 = ld_elem_f32(cof_ptr + cutlass.Int64(ck2) * cutlass.Int64(sc_bytes), sc_dt) if in_k2 else cutlass.Float32(0.0)
    of3 = ld_elem_f32(cof_ptr + cutlass.Int64(ck3) * cutlass.Int64(sc_bytes), sc_dt) if in_k3 else cutlass.Float32(0.0)

    k_chk = lane >> 3
    k_sub = lane & 7
    swz_k0 = ck0 & 7
    swz_k1 = ck1 & 7
    swz_k2 = ck2 & 7
    swz_k3 = ck3 & 7

    for rr in cutlass.range_constexpr(8):
        mr = warp * 8 + rr
        m = m0 + mr
        m_chk = mr >> 3
        m_sub_b = (mr & 7) * 2
        swz_out = k_chk ^ ((mr >> 1) & 3)
        st_off = mr * 64 + swz_out * 16 + k_sub * 2

        out0 = cutlass.Float32(0.0)
        out1 = cutlass.Float32(0.0)
        out2 = cutlass.Float32(0.0)
        out3 = cutlass.Float32(0.0)
        if m < M:
            t0 = ld_shared_half_as_f32(stmp_u32 + (ck0 * 8 + (m_chk ^ swz_k0)) * 16 + m_sub_b, in_dt) if in_k0 else cutlass.Float32(0.0)
            t1 = ld_shared_half_as_f32(stmp_u32 + (ck1 * 8 + (m_chk ^ swz_k1)) * 16 + m_sub_b, in_dt) if in_k1 else cutlass.Float32(0.0)
            t2 = ld_shared_half_as_f32(stmp_u32 + (ck2 * 8 + (m_chk ^ swz_k2)) * 16 + m_sub_b, in_dt) if in_k2 else cutlass.Float32(0.0)
            t3 = ld_shared_half_as_f32(stmp_u32 + (ck3 * 8 + (m_chk ^ swz_k3)) * 16 + m_sub_b, in_dt) if in_k3 else cutlass.Float32(0.0)
            mean_t = warp_sum_f32(t0 + t1 + t2 + t3) * inv_c
            var_t = cutlass.Float32(0.0)
            if cutlass.const_expr(fast_variance):
                var_t = max_f32(
                    warp_sum_f32(t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3) * inv_c - mean_t * mean_t,
                    cutlass.Float32(0.0),
                )
            else:
                d0 = (t0 - mean_t) if in_k0 else cutlass.Float32(0.0)
                d1 = (t1 - mean_t) if in_k1 else cutlass.Float32(0.0)
                d2 = (t2 - mean_t) if in_k2 else cutlass.Float32(0.0)
                d3 = (t3 - mean_t) if in_k3 else cutlass.Float32(0.0)
                var_t = warp_sum_f32(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * inv_c
            rstd_t = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var_t + eps))
            if in_k0:
                out0 = (t0 - mean_t) * rstd_t * sc0 + of0
            if in_k1:
                out1 = (t1 - mean_t) * rstd_t * sc1 + of1
            if in_k2:
                out2 = (t2 - mean_t) * rstd_t * sc2 + of2
            if in_k3:
                out3 = (t3 - mean_t) * rstd_t * sc3 + of3
        st_shared_half_from_f32(st_u32 + 0 * 4096 + st_off, out0, w_dt)
        st_shared_half_from_f32(st_u32 + 1 * 4096 + st_off, out1, w_dt)
        st_shared_half_from_f32(st_u32 + 2 * 4096 + st_off, out2, w_dt)
        st_shared_half_from_f32(st_u32 + 3 * 4096 + st_off, out3, w_dt)


@cute.jit
def _tm_compute_dual_ln_stats_ptrs(
    cij_ptr: cutlass.Int64,
    sx_ptr_u32: cutlass.Int32,
    st_mean_u32: cutlass.Int32,
    st_rstd_u32: cutlass.Int32,
    sx_mean_u32: cutlass.Int32,
    sx_rstd_u32: cutlass.Int32,
    M: cutlass.Int32,
    C: cutlass.Int32,
    eps: cutlass.Float32,
    cij_s0: cutlass.Int64,
    x_s2: cutlass.Int64,
    m0: cutlass.Int32,
    warp: cutlass.Int32,
    lane: cutlass.Int32,
    in_dt: int,
    fast_variance: bool,
    vec_x: bool,
):
    rows_per_warp = _BM_16 // _WARPS_8
    inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
    c_iters = (C + 31) // 32
    for rr in cutlass.range_constexpr(rows_per_warp):
        mr = warp * rows_per_warp + rr
        m = m0 + mr
        tm = cutlass.Float32(0.0)
        tr = cutlass.Float32(0.0)
        xm = cutlass.Float32(0.0)
        xr = cutlass.Float32(0.0)
        if m < M:
            m64 = cutlass.Int64(m)
            x_row_ptr = ld_shared_i64(sx_ptr_u32 + mr * 8)
            c_col_ptr = cij_ptr + m64 * cutlass.Int64(2)
            sum_t = cutlass.Float32(0.0)
            sum_tt = cutlass.Float32(0.0)
            sum_x = cutlass.Float32(0.0)
            sum_xx = cutlass.Float32(0.0)
            for ct_m in cutlass.range(c_iters, unroll=1):
                c_m = ct_m * 32 + lane
                if c_m < C:
                    c64_m = cutlass.Int64(c_m)
                    vt_m = ld_elem_f32(c_col_ptr + c64_m * cij_s0 * cutlass.Int64(2), in_dt)
                    sum_t = sum_t + vt_m
                    if cutlass.const_expr(fast_variance):
                        sum_tt = sum_tt + vt_m * vt_m
            if cutlass.const_expr(vec_x):
                c_iters4 = (C + 127) // 128
                for ct_m4 in cutlass.range(c_iters4, unroll=1):
                    c_m4 = ct_m4 * 128 + lane * 4
                    if c_m4 < C:
                        w0, w1 = ld_global_v2_b32(x_row_ptr + cutlass.Int64(c_m4) * cutlass.Int64(2))
                        v0, v1 = unpack_halfx2_f32(w0, in_dt)
                        v2, v3 = unpack_halfx2_f32(w1, in_dt)
                        sum_x = sum_x + (v0 + v1 + v2 + v3)
                        if cutlass.const_expr(fast_variance):
                            sum_xx = sum_xx + (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
            else:
                for ct_xm in cutlass.range(c_iters, unroll=1):
                    c_xm = ct_xm * 32 + lane
                    if c_xm < C:
                        vx_m = ld_elem_f32(x_row_ptr + cutlass.Int64(c_xm) * x_s2 * cutlass.Int64(2), in_dt)
                        sum_x = sum_x + vx_m
                        if cutlass.const_expr(fast_variance):
                            sum_xx = sum_xx + vx_m * vx_m
            tm = warp_sum_f32(sum_t) * inv_c
            xm = warp_sum_f32(sum_x) * inv_c
            if cutlass.const_expr(fast_variance):
                vt_var = max_f32(warp_sum_f32(sum_tt) * inv_c - tm * tm, cutlass.Float32(0.0))
                vx_var = max_f32(warp_sum_f32(sum_xx) * inv_c - xm * xm, cutlass.Float32(0.0))
            else:
                dt_sq = cutlass.Float32(0.0)
                dx_sq = cutlass.Float32(0.0)
                for ct_v in cutlass.range(c_iters, unroll=1):
                    c_v = ct_v * 32 + lane
                    if c_v < C:
                        c64_v = cutlass.Int64(c_v)
                        vt_v = ld_elem_f32(c_col_ptr + c64_v * cij_s0 * cutlass.Int64(2), in_dt)
                        dt_sq = dt_sq + (vt_v - tm) * (vt_v - tm)
                if cutlass.const_expr(vec_x):
                    c_iters4v = (C + 127) // 128
                    for ct_v4 in cutlass.range(c_iters4v, unroll=1):
                        c_v4 = ct_v4 * 128 + lane * 4
                        if c_v4 < C:
                            w0v, w1v = ld_global_v2_b32(x_row_ptr + cutlass.Int64(c_v4) * cutlass.Int64(2))
                            u0, u1 = unpack_halfx2_f32(w0v, in_dt)
                            u2, u3 = unpack_halfx2_f32(w1v, in_dt)
                            d0, d1, d2, d3 = u0 - xm, u1 - xm, u2 - xm, u3 - xm
                            dx_sq = dx_sq + (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
                else:
                    for ct_xv in cutlass.range(c_iters, unroll=1):
                        c_xv = ct_xv * 32 + lane
                        if c_xv < C:
                            vx_v = ld_elem_f32(x_row_ptr + cutlass.Int64(c_xv) * x_s2 * cutlass.Int64(2), in_dt)
                            dx_sq = dx_sq + (vx_v - xm) * (vx_v - xm)
                vt_var = warp_sum_f32(dt_sq) * inv_c
                vx_var = warp_sum_f32(dx_sq) * inv_c
            tr = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(vt_var + eps))
            xr = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(vx_var + eps))
        if lane == 0:
            st_shared_f32(st_mean_u32 + mr * 4, tm)
            st_shared_f32(st_rstd_u32 + mr * 4, tr)
            st_shared_f32(sx_mean_u32 + mr * 4, xm)
            st_shared_f32(sx_rstd_u32 + mr * 4, xr)
    cute.arch.sync_threads()


@cute.jit
def _tm_fill_st_sx_slab_scalar(
    cij_ptr: cutlass.Int64,
    sx_ptr_u32: cutlass.Int32,
    st_mean_u32: cutlass.Int32,
    st_rstd_u32: cutlass.Int32,
    sx_mean_u32: cutlass.Int32,
    sx_rstd_u32: cutlass.Int32,
    st_slab_u32: cutlass.Int32,
    sx_slab_u32: cutlass.Int32,
    lsc_ptr: cutlass.Int64,
    lof_ptr: cutlass.Int64,
    csc_ptr: cutlass.Int64,
    cof_ptr: cutlass.Int64,
    M: cutlass.Int32,
    C: cutlass.Int32,
    cij_s0: cutlass.Int64,
    x_s2: cutlass.Int64,
    m0: cutlass.Int32,
    c0: cutlass.Int32,
    tidx: cutlass.Int32,
    in_dt: int,
    w_dt: int,
    sc_dt: int,
    sc_bytes: int,
):
    for it_x in cutlass.range_constexpr(8):
        flat_x = tidx + it_x * _THREADS_8
        mr_x = flat_x >> 5
        mk_x = flat_x & 31
        mx16 = m0 + mr_x
        cx16 = c0 + mk_x
        vt_n16 = cutlass.Float32(0.0)
        vx_n16 = cutlass.Float32(0.0)
        if mx16 < M and cx16 < C:
            mx64 = cutlass.Int64(mx16)
            cx64 = cutlass.Int64(cx16)
            x_row_ptr = ld_shared_i64(sx_ptr_u32 + mr_x * 8)
            tm_cb = ld_shared_f32(st_mean_u32 + mr_x * 4)
            tr_cb = ld_shared_f32(st_rstd_u32 + mr_x * 4)
            xm_cb = ld_shared_f32(sx_mean_u32 + mr_x * 4)
            xr_cb = ld_shared_f32(sx_rstd_u32 + mr_x * 4)
            vt_cb = ld_elem_f32(cij_ptr + (cx64 * cij_s0 + mx64) * cutlass.Int64(2), in_dt)
            vx_cb = ld_elem_f32(x_row_ptr + cx64 * x_s2 * cutlass.Int64(2), in_dt)
            csc_cb = ld_elem_f32(csc_ptr + cx64 * cutlass.Int64(sc_bytes), sc_dt)
            cof_cb = ld_elem_f32(cof_ptr + cx64 * cutlass.Int64(sc_bytes), sc_dt)
            lsc_cb = ld_elem_f32(lsc_ptr + cx64 * cutlass.Int64(sc_bytes), sc_dt)
            lof_cb = ld_elem_f32(lof_ptr + cx64 * cutlass.Int64(sc_bytes), sc_dt)
            vt_n16 = (vt_cb - tm_cb) * tr_cb * csc_cb + cof_cb
            vx_n16 = (vx_cb - xm_cb) * xr_cb * lsc_cb + lof_cb
        swz_c = (mk_x >> 3) ^ ((mr_x >> 1) & 3)
        smem_off = mr_x * 64 + swz_c * 16 + (mk_x & 7) * 2
        st_shared_half_from_f32(st_slab_u32 + smem_off, vt_n16, w_dt)
        st_shared_half_from_f32(sx_slab_u32 + smem_off, vx_n16, w_dt)


@cute.jit
def _tm_load_w2_async(
    wo_ptr: cutlass.Int64,
    wg_ptr: cutlass.Int64,
    swo_u32: cutlass.Int32,
    swg_u32: cutlass.Int32,
    c0: cutlass.Int32,
    n0: cutlass.Int32,
    C: cutlass.Int32,
    wo_s0: cutlass.Int64,
    wg_s0: cutlass.Int64,
    tidx: cutlass.Int32,
):
    chunk_idx = tidx
    k_loc = chunk_idx >> 3
    n_chunk = chunk_idx & 7
    swz_c = n_chunk ^ (k_loc & 7)
    smem_off = (k_loc * 8 + swz_c) * 16
    ck = c0 + k_loc
    cn = n0 + n_chunk * 8
    in_bounds = (ck < C) and (cn < C)
    safe_ck = cutlass.Int64(ck) if in_bounds else cutlass.Int64(0)
    safe_cn = cutlass.Int64(cn) if in_bounds else cutlass.Int64(0)
    valid_i32 = cutlass.Int32(1) if in_bounds else cutlass.Int32(0)
    cp_async_cg_16_pred(swo_u32 + smem_off, wo_ptr + (safe_ck * wo_s0 + safe_cn) * cutlass.Int64(2), valid_i32)
    cp_async_cg_16_pred(swg_u32 + smem_off, wg_ptr + (safe_ck * wg_s0 + safe_cn) * cutlass.Int64(2), valid_i32)


@cute.jit
def _tm_load_w2_scalar(
    wo_ptr: cutlass.Int64,
    wg_ptr: cutlass.Int64,
    swo_u32: cutlass.Int32,
    swg_u32: cutlass.Int32,
    c0: cutlass.Int32,
    n0: cutlass.Int32,
    C: cutlass.Int32,
    wo_s0: cutlass.Int64,
    wo_s1: cutlass.Int64,
    wg_s0: cutlass.Int64,
    wg_s1: cutlass.Int64,
    w_dt: int,
    tidx: cutlass.Int32,
):
    for it_w in cutlass.range_constexpr(8):
        flat_w = tidx + it_w * _THREADS_8
        nk = flat_w >> 6
        nc = flat_w & 63
        cw = c0 + nk
        nw = n0 + nc
        vo = cutlass.Float32(0.0)
        vg = cutlass.Float32(0.0)
        if cw < C and nw < C:
            cw64 = cutlass.Int64(cw)
            nw64 = cutlass.Int64(nw)
            vo = ld_elem_f32(wo_ptr + (cw64 * wo_s0 + nw64 * wo_s1) * cutlass.Int64(2), w_dt)
            vg = ld_elem_f32(wg_ptr + (cw64 * wg_s0 + nw64 * wg_s1) * cutlass.Int64(2), w_dt)
        swz_c = (nc >> 3) ^ (nk & 7)
        smem_off = (nk * 8 + swz_c) * 16 + (nc & 7) * 2
        st_shared_half_from_f32(swo_u32 + smem_off, vo, w_dt)
        st_shared_half_from_f32(swg_u32 + smem_off, vg, w_dt)


@cute.jit
def _tm_epi_mma_k32(
    st_slab_u32: cutlass.Int32,
    sx_slab_u32: cutlass.Int32,
    swo_u32: cutlass.Int32,
    swg_u32: cutlass.Int32,
    acc_o: cute.Tensor,
    acc_g: cute.Tensor,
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
        off_b0 = (bk0 * 8 + (n_chunk_base ^ bk_swz)) * 16
        off_b1 = (bk0 * 8 + ((n_chunk_base + 2) ^ bk_swz)) * 16
        o00, o01, o10, o11 = ldmatrix_m8n8_x4_trans_b16(swo_u32 + off_b0)
        o20, o21, o30, o31 = ldmatrix_m8n8_x4_trans_b16(swo_u32 + off_b1)
        g00, g01, g10, g11 = ldmatrix_m8n8_x4_trans_b16(swg_u32 + off_b0)
        g20, g21, g30, g31 = ldmatrix_m8n8_x4_trans_b16(swg_u32 + off_b1)
        k_chunk = ks * 2 + lane_hi
        off_a = (ar_loc * 4 + (k_chunk ^ ((ar_loc >> 1) & 3))) * 16
        t0, t1, t2, t3 = ldmatrix_m8n8_x4_b16(st_slab_u32 + off_a)
        x0, x1, x2, x3 = ldmatrix_m8n8_x4_b16(sx_slab_u32 + off_a)
        do0, do1, do2, do3 = mma_m16n8k16_f32(w_dt, t0, t1, t2, t3, o00, o01, acc_o[0], acc_o[1], acc_o[2], acc_o[3])
        acc_o[0], acc_o[1], acc_o[2], acc_o[3] = do0, do1, do2, do3
        do0, do1, do2, do3 = mma_m16n8k16_f32(w_dt, t0, t1, t2, t3, o10, o11, acc_o[4], acc_o[5], acc_o[6], acc_o[7])
        acc_o[4], acc_o[5], acc_o[6], acc_o[7] = do0, do1, do2, do3
        do0, do1, do2, do3 = mma_m16n8k16_f32(w_dt, t0, t1, t2, t3, o20, o21, acc_o[8], acc_o[9], acc_o[10], acc_o[11])
        acc_o[8], acc_o[9], acc_o[10], acc_o[11] = do0, do1, do2, do3
        do0, do1, do2, do3 = mma_m16n8k16_f32(w_dt, t0, t1, t2, t3, o30, o31, acc_o[12], acc_o[13], acc_o[14], acc_o[15])
        acc_o[12], acc_o[13], acc_o[14], acc_o[15] = do0, do1, do2, do3

        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, x0, x1, x2, x3, g00, g01, acc_g[0], acc_g[1], acc_g[2], acc_g[3])
        acc_g[0], acc_g[1], acc_g[2], acc_g[3] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, x0, x1, x2, x3, g10, g11, acc_g[4], acc_g[5], acc_g[6], acc_g[7])
        acc_g[4], acc_g[5], acc_g[6], acc_g[7] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, x0, x1, x2, x3, g20, g21, acc_g[8], acc_g[9], acc_g[10], acc_g[11])
        acc_g[8], acc_g[9], acc_g[10], acc_g[11] = dg0, dg1, dg2, dg3
        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(w_dt, x0, x1, x2, x3, g30, g31, acc_g[12], acc_g[13], acc_g[14], acc_g[15])
        acc_g[12], acc_g[13], acc_g[14], acc_g[15] = dg0, dg1, dg2, dg3


@cute.jit
def _tm_epi_store_tail8(
    row_out_ptr: cutlass.Int64,
    row_x_ptr: cutlass.Int64,
    sw_b_u32: cutlass.Int32,
    g_col: cutlass.Int32,
    C: cutlass.Int32,
    x_s2: cutlass.Int64,
    o_s2: cutlass.Int64,
    in_dt: int,
    out_dt: int,
    has_res: bool,
):
    in_b = cutlass.Int64(4 if in_dt == DTYPE_FP32 else 2)
    out_b = cutlass.Int64(4 if out_dt == DTYPE_FP32 else 2)
    for j in cutlass.range_constexpr(8):
        col = g_col + j
        if col < C:
            val = ld_shared_half_as_f32(sw_b_u32 + j * 2, out_dt)
            if cutlass.const_expr(has_res):
                val = val + ld_elem_f32(row_x_ptr + cutlass.Int64(col) * x_s2 * in_b, in_dt)
            st_elem_f32(row_out_ptr + cutlass.Int64(col) * o_s2 * out_b, val, out_dt)


class _TrimulEpilogueKernel:
    """Center LayerNorm(cij^T) @ Wout * sigmoid(InLayerNorm(x) @ Wgate) (+ x if residual)."""

    def __init__(
        self,
        in_dt: int,
        w_dt: int,
        out_dt: int,
        sc_dt: int,
        fast_variance: bool,
        has_res: bool,
        chunked: bool,
        vec_cij: bool = False,
        vec_x: bool = False,
        vec_x16: bool = False,
        vec_w: bool = False,
        vec_ro16: bool = False,
    ):
        self.in_dt = int(in_dt)
        self.w_dt = int(w_dt)
        self.out_dt = int(out_dt)
        self.sc_dt = int(sc_dt)
        self.fast_variance = bool(fast_variance)
        self.has_res = bool(has_res)
        self.chunked = bool(chunked)
        self.vec_cij = bool(vec_cij)
        self.vec_x = bool(vec_x)
        self.vec_x16 = bool(vec_x16)
        self.vec_w = bool(vec_w)
        self.vec_ro16 = bool(vec_ro16)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        if self.is_fp32:
            self.hdr_words = 0
            self.words = _EPI_WORDS_32_STREAM if self.chunked else _EPI_WORDS_32_CACHED
        elif self.chunked:
            self.hdr_words = _EPI_HDR_WORDS_16
            self.words = _EPI_WORDS_16_STREAM
        elif self.vec_x16 or self.vec_x:
            self.hdr_words = _EPI_HDR_WORDS_16_CACHED
            self.words = _EPI_WORDS_16_CACHED
        else:
            self.hdr_words = _EPI_HDR_WORDS_16_CACHED_FB
            self.words = _EPI_WORDS_16_CACHED_FB
        self.in_bytes = 4 if self.in_dt == DTYPE_FP32 else 2
        self.w_bytes = 4 if self.w_dt == DTYPE_FP32 else 2
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.sc_bytes = 4 if self.sc_dt == DTYPE_FP32 else 2
        self.storage = None

    @cute.jit
    def __call__(
        self,
        cij_ptr: cutlass.Int64,
        x_ptr: cutlass.Int64,
        lsc_ptr: cutlass.Int64,
        lof_ptr: cutlass.Int64,
        csc_ptr: cutlass.Int64,
        cof_ptr: cutlass.Int64,
        wo_ptr: cutlass.Int64,
        wg_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        cij_s0: cutlass.Int64,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        wo_s0: cutlass.Int64,
        wo_s1: cutlass.Int64,
        wg_s0: cutlass.Int64,
        wg_s1: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        grid_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_tm_smem(self.words)
        if cutlass.const_expr(self.is_fp32):
            self.kernel_fp32(
                cij_ptr, x_ptr, lsc_ptr, lof_ptr, csc_ptr, cof_ptr, wo_ptr, wg_ptr, out_ptr,
                M, INNER, C, cij_s0, x_s0, x_s1, x_s2, wo_s0, wo_s1, wg_s0, wg_s1, o_s0, o_s1, o_s2,
            ).launch(grid=[grid_m, 1, 1], block=[_THREADS_4, 1, 1], stream=stream)
        else:
            self.kernel_fp16(
                cij_ptr, x_ptr, lsc_ptr, lof_ptr, csc_ptr, cof_ptr, wo_ptr, wg_ptr, out_ptr,
                M, INNER, C, cij_s0, x_s0, x_s1, x_s2, wo_s0, wo_s1, wg_s0, wg_s1, o_s0, o_s1, o_s2,
            ).launch(grid=[grid_m, 1, 1], block=[_THREADS_8, 1, 1], stream=stream)

    @cute.kernel
    def kernel_fp32(
        self,
        cij_ptr: cutlass.Int64,
        x_ptr: cutlass.Int64,
        lsc_ptr: cutlass.Int64,
        lof_ptr: cutlass.Int64,
        csc_ptr: cutlass.Int64,
        cof_ptr: cutlass.Int64,
        wo_ptr: cutlass.Int64,
        wg_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        cij_s0: cutlass.Int64,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        wo_s0: cutlass.Int64,
        wo_s1: cutlass.Int64,
        wg_s0: cutlass.Int64,
        wg_s1: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_m, _, _ = cute.arch.block_idx()

        m0 = pid_m * self.bm
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)
        eps = cutlass.Float32(constants.LAYER_NORM_EPS)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        st_mean_u32 = smem_u32
        st_rstd_u32 = smem_u32 + self.bm * 4
        sx_mean_u32 = smem_u32 + self.bm * 8
        sx_rstd_u32 = smem_u32 + self.bm * 12
        rest_u32 = smem_u32 + self.bm * 16

        _compute_dual_ln_stats(
            cij_ptr, x_ptr, st_mean_u32, st_rstd_u32, sx_mean_u32, sx_rstd_u32,
            M, inner64, C, eps, cij_s0, x_s0, x_s1, x_s2, m0, warp, lane,
            self.bm, self.in_dt, self.in_bytes, self.fast_variance,
        )

        n_blocks = (C + self.bn - 1) // self.bn
        c_tiles = (C + self.bk - 1) // self.bk

        fp32_warp_r = warp // 2
        fp32_warp_n = warp & 1
        fp32_tr = lane >> 2
        fp32_tc = lane & 3
        fp32_col_loc = fp32_warp_n * 16 + fp32_tc * 4
        fp32_r_lo_loc = fp32_warp_r * 16 + fp32_tr
        fp32_r_hi_loc = fp32_r_lo_loc + 8

        sx_stride = _SX_STREAM_F32_STRIDE if cutlass.const_expr(self.chunked) else _S_CACHE_F32_STRIDE
        st_u32 = rest_u32
        sx_u32 = st_u32 + (_BM_32 * sx_stride) * 4
        swo_u32 = sx_u32 + (_BM_32 * sx_stride) * 4
        swg_u32 = swo_u32 + (_BK_32 * _SW_F32_STRIDE) * 4

        if cutlass.const_expr(not self.chunked):
            # Cache both normalized cij^T and x in SMEM before any in-place write to out
            for pmr in cutlass.range_constexpr(_BM_32):
                pm = m0 + pmr
                p_tm_r = ld_shared_f32(st_mean_u32 + pmr * 4)
                p_tr_r = ld_shared_f32(st_rstd_u32 + pmr * 4)
                p_xm_r = ld_shared_f32(sx_mean_u32 + pmr * 4)
                p_xr_r = ld_shared_f32(sx_rstd_u32 + pmr * 4)
                pc = tidx
                pvt_n = cutlass.Float32(0.0)
                pvx_n = cutlass.Float32(0.0)
                if pm < M and pc < C:
                    pm64 = cutlass.Int64(pm)
                    pc64 = cutlass.Int64(pc)
                    p_outer = pm64 // inner64
                    p_inner = pm64 - p_outer * inner64
                    p_vt = ld_elem_f32(cij_ptr + (pc64 * cij_s0 + pm64) * cutlass.Int64(4), self.in_dt)
                    p_vx = ld_elem_f32(
                        x_ptr + (p_outer * x_s0 + p_inner * x_s1 + pc64 * x_s2) * cutlass.Int64(4), self.in_dt
                    )
                    p_csc = ld_elem_f32(csc_ptr + pc64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                    p_cof = ld_elem_f32(cof_ptr + pc64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                    p_lsc = ld_elem_f32(lsc_ptr + pc64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                    p_lof = ld_elem_f32(lof_ptr + pc64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                    pvt_n = (p_vt - p_tm_r) * p_tr_r * p_csc + p_cof
                    pvx_n = (p_vx - p_xm_r) * p_xr_r * p_lsc + p_lof
                if pc < constants.TRIMUL_CHANNEL_CHUNK:
                    st_shared_f32(st_u32 + (pmr * sx_stride + pc) * 4, pvt_n)
                    st_shared_f32(sx_u32 + (pmr * sx_stride + pc) * 4, pvx_n)
            cute.arch.sync_threads()

        for nb in cutlass.range(n_blocks, unroll=1):
            n0 = nb * _BN_32
            acc_o32 = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_g32 = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_o32.fill(0.0)
            acc_g32.fill(0.0)

            for cb in cutlass.range(c_tiles, unroll=1):
                c0 = cb * _BK_32
                if cutlass.const_expr(self.chunked):
                    for it_x in cutlass.range_constexpr(4):
                        flat_x = tidx + it_x * _THREADS_4
                        mr_x = flat_x // _BK_32
                        mk_x = flat_x % _BK_32
                        mx32 = m0 + mr_x
                        cx32 = c0 + mk_x
                        vt_n32 = cutlass.Float32(0.0)
                        vx_n32 = cutlass.Float32(0.0)
                        if mx32 < M and cx32 < C:
                            mx64 = cutlass.Int64(mx32)
                            cx64 = cutlass.Int64(cx32)
                            out32 = mx64 // inner64
                            in32 = mx64 - out32 * inner64
                            tm_cb = ld_shared_f32(st_mean_u32 + mr_x * 4)
                            tr_cb = ld_shared_f32(st_rstd_u32 + mr_x * 4)
                            xm_cb = ld_shared_f32(sx_mean_u32 + mr_x * 4)
                            xr_cb = ld_shared_f32(sx_rstd_u32 + mr_x * 4)
                            vt_cb = ld_elem_f32(cij_ptr + (cx64 * cij_s0 + mx64) * cutlass.Int64(4), self.in_dt)
                            vx_cb = ld_elem_f32(
                                x_ptr + (out32 * x_s0 + in32 * x_s1 + cx64 * x_s2) * cutlass.Int64(4),
                                self.in_dt,
                            )
                            csc_cb = ld_elem_f32(csc_ptr + cx64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            cof_cb = ld_elem_f32(cof_ptr + cx64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            lsc_cb = ld_elem_f32(lsc_ptr + cx64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            lof_cb = ld_elem_f32(lof_ptr + cx64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            vt_n32 = (vt_cb - tm_cb) * tr_cb * csc_cb + cof_cb
                            vx_n32 = (vx_cb - xm_cb) * xr_cb * lsc_cb + lof_cb
                        st_shared_f32(st_u32 + (mr_x * sx_stride + mk_x) * 4, vt_n32)
                        st_shared_f32(sx_u32 + (mr_x * sx_stride + mk_x) * 4, vx_n32)

                for it_w in cutlass.range_constexpr(4):
                    flat_w = tidx + it_w * _THREADS_4
                    ck_w = flat_w // _BN_32
                    cn_w = flat_w % _BN_32
                    cw32 = c0 + ck_w
                    nw32 = n0 + cn_w
                    vo_w = cutlass.Float32(0.0)
                    vg_w = cutlass.Float32(0.0)
                    if cw32 < C and nw32 < C:
                        cw64 = cutlass.Int64(cw32)
                        nw64 = cutlass.Int64(nw32)
                        vo_w = ld_elem_f32(wo_ptr + (cw64 * wo_s0 + nw64 * wo_s1) * cutlass.Int64(self.w_bytes), self.w_dt)
                        vg_w = ld_elem_f32(wg_ptr + (cw64 * wg_s0 + nw64 * wg_s1) * cutlass.Int64(self.w_bytes), self.w_dt)
                    st_shared_f32(swo_u32 + (ck_w * _SW_F32_STRIDE + cn_w) * 4, vo_w)
                    st_shared_f32(swg_u32 + (ck_w * _SW_F32_STRIDE + cn_w) * 4, vg_w)

                cute.arch.sync_threads()

                c_off_base = c0 if cutlass.const_expr(not self.chunked) else cutlass.Int32(0)
                for kk in cutlass.range_constexpr(_BK_32):
                    t_lo = ld_shared_f32(st_u32 + (fp32_r_lo_loc * sx_stride + c_off_base + kk) * 4)
                    t_hi = ld_shared_f32(st_u32 + (fp32_r_hi_loc * sx_stride + c_off_base + kk) * 4)
                    x_lo = ld_shared_f32(sx_u32 + (fp32_r_lo_loc * sx_stride + c_off_base + kk) * 4)
                    x_hi = ld_shared_f32(sx_u32 + (fp32_r_hi_loc * sx_stride + c_off_base + kk) * 4)
                    o0, o1, o2, o3 = ld_shared_v4_b32(swo_u32 + (kk * _SW_F32_STRIDE + fp32_col_loc) * 4)
                    g0, g1, g2, g3 = ld_shared_v4_b32(swg_u32 + (kk * _SW_F32_STRIDE + fp32_col_loc) * 4)
                    of0, of1, of2, of3 = i32_as_f32(o0), i32_as_f32(o1), i32_as_f32(o2), i32_as_f32(o3)
                    gf0, gf1, gf2, gf3 = i32_as_f32(g0), i32_as_f32(g1), i32_as_f32(g2), i32_as_f32(g3)
                    acc_o32[0] = acc_o32[0] + t_lo * of0
                    acc_o32[1] = acc_o32[1] + t_lo * of1
                    acc_o32[2] = acc_o32[2] + t_lo * of2
                    acc_o32[3] = acc_o32[3] + t_lo * of3
                    acc_o32[4] = acc_o32[4] + t_hi * of0
                    acc_o32[5] = acc_o32[5] + t_hi * of1
                    acc_o32[6] = acc_o32[6] + t_hi * of2
                    acc_o32[7] = acc_o32[7] + t_hi * of3
                    acc_g32[0] = acc_g32[0] + x_lo * gf0
                    acc_g32[1] = acc_g32[1] + x_lo * gf1
                    acc_g32[2] = acc_g32[2] + x_lo * gf2
                    acc_g32[3] = acc_g32[3] + x_lo * gf3
                    acc_g32[4] = acc_g32[4] + x_hi * gf0
                    acc_g32[5] = acc_g32[5] + x_hi * gf1
                    acc_g32[6] = acc_g32[6] + x_hi * gf2
                    acc_g32[7] = acc_g32[7] + x_hi * gf3

                cute.arch.sync_threads()

            ep32_col_base = n0 + fp32_col_loc
            ep32_r_lo = m0 + fp32_r_lo_loc
            ep32_r_hi = m0 + fp32_r_hi_loc
            for ep_q in cutlass.range_constexpr(4):
                ep_col = ep32_col_base + ep_q
                if ep_col < C:
                    ep_col64 = cutlass.Int64(ep_col)
                    if ep32_r_lo < M:
                        rlo64 = cutlass.Int64(ep32_r_lo)
                        outer_lo = rlo64 // inner64
                        inner_lo = rlo64 - outer_lo * inner64
                        y0 = round_to_dtype_f32(
                            round_to_dtype_f32(acc_o32[ep_q], self.out_dt)
                            * sigmoid_f32(round_to_dtype_f32(acc_g32[ep_q], self.out_dt)),
                            self.out_dt,
                        )
                        if cutlass.const_expr(self.has_res):
                            y0 = y0 + ld_elem_f32(
                                x_ptr + (outer_lo * x_s0 + inner_lo * x_s1 + ep_col64 * x_s2) * cutlass.Int64(self.in_bytes),
                                self.in_dt,
                            )
                        st_elem_f32(
                            out_ptr + (outer_lo * o_s0 + inner_lo * o_s1 + ep_col64 * o_s2) * cutlass.Int64(self.out_bytes),
                            y0,
                            self.out_dt,
                        )
                    if ep32_r_hi < M:
                        rhi64 = cutlass.Int64(ep32_r_hi)
                        outer_hi = rhi64 // inner64
                        inner_hi = rhi64 - outer_hi * inner64
                        y1 = round_to_dtype_f32(
                            round_to_dtype_f32(acc_o32[4 + ep_q], self.out_dt)
                            * sigmoid_f32(round_to_dtype_f32(acc_g32[4 + ep_q], self.out_dt)),
                            self.out_dt,
                        )
                        if cutlass.const_expr(self.has_res):
                            y1 = y1 + ld_elem_f32(
                                x_ptr + (outer_hi * x_s0 + inner_hi * x_s1 + ep_col64 * x_s2) * cutlass.Int64(self.in_bytes),
                                self.in_dt,
                            )
                        st_elem_f32(
                            out_ptr + (outer_hi * o_s0 + inner_hi * o_s1 + ep_col64 * o_s2) * cutlass.Int64(self.out_bytes),
                            y1,
                            self.out_dt,
                        )

    @cute.kernel
    def kernel_fp16(
        self,
        cij_ptr: cutlass.Int64,
        x_ptr: cutlass.Int64,
        lsc_ptr: cutlass.Int64,
        lof_ptr: cutlass.Int64,
        csc_ptr: cutlass.Int64,
        cof_ptr: cutlass.Int64,
        wo_ptr: cutlass.Int64,
        wg_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        C: cutlass.Int32,
        cij_s0: cutlass.Int64,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        wo_s0: cutlass.Int64,
        wo_s1: cutlass.Int64,
        wg_s0: cutlass.Int64,
        wg_s1: cutlass.Int64,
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
        eps = cutlass.Float32(constants.LAYER_NORM_EPS)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sx_ptr_u32 = smem_u32
        so_ptr_u32 = smem_u32 + 512
        st_mean_u32 = smem_u32 + 1024
        st_rstd_u32 = smem_u32 + 1280
        sx_mean_u32 = smem_u32 + (1536 if cutlass.const_expr(self.chunked) else 1024)
        sx_rstd_u32 = sx_mean_u32 + 256
        st_u32 = smem_u32 + self.hdr_words * 4
        slabs = 4 if cutlass.const_expr(not self.chunked) else 1
        sx_u32 = st_u32 + slabs * _SLAB_WORDS_16 * 4
        sw0_u32 = sx_u32 + slabs * _SLAB_WORDS_16 * 4

        # Phase 0: precompute [64] 2-level X and OUT row pointers once per CTA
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

        c_tiles = (C + _BK_16 - 1) // _BK_16
        if cutlass.const_expr(not self.chunked):
            if cutlass.const_expr(self.vec_cij and self.vec_x16):
                _tm_load_cij_to_smem_async(cij_ptr, sw0_u32, m0, M, C, cij_s0, tidx)
                _tm_load_sx_cached_async_8w(x_ptr, sx_ptr_u32, sx_u32, M, C, m0, tidx)
                cp_async_commit()
                cp_async_wait_group_0()
                cute.arch.sync_threads()

                _tm_norm_cij_smem_to_st(
                    sw0_u32, st_u32, csc_ptr, cof_ptr, M, C, eps, m0, warp, lane,
                    self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes, self.fast_variance,
                )
                _tm_norm_sx_inplace_8w(
                    sx_u32, lsc_ptr, lof_ptr, M, C, eps, m0, warp, lane,
                    self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes, self.fast_variance,
                )
                cute.arch.sync_threads()
            else:
                if cutlass.const_expr(self.vec_cij):
                    _tm_load_cij_to_smem_async(cij_ptr, sw0_u32, m0, M, C, cij_s0, tidx)
                    cp_async_commit()
                    cp_async_wait_group_0()
                else:
                    _tm_load_cij_to_smem_scalar(cij_ptr, sw0_u32, m0, M, C, cij_s0, self.in_dt, tidx)
                cute.arch.sync_threads()

                _tm_norm_cij_smem_to_st(
                    sw0_u32, st_u32, csc_ptr, cof_ptr, M, C, eps, m0, warp, lane,
                    self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes, self.fast_variance,
                )
                cute.arch.sync_threads()

                if cutlass.const_expr(self.vec_x16):
                    _tm_load_sx_cached_async_8w(x_ptr, sx_ptr_u32, sx_u32, M, C, m0, tidx)
                    cp_async_commit()
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    _tm_norm_sx_inplace_8w(
                        sx_u32, lsc_ptr, lof_ptr, M, C, eps, m0, warp, lane,
                        self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes, self.fast_variance,
                    )
                    cute.arch.sync_threads()
                elif cutlass.const_expr(self.vec_x):
                    _tm_fill_sx_cached_vec(
                        sx_ptr_u32, sx_u32, lsc_ptr, lof_ptr, M, C, eps, m0, warp, lane,
                        self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes, self.fast_variance,
                    )
                else:
                    _tm_compute_ln_stats_ptrs(
                        sx_ptr_u32, sx_mean_u32, sx_rstd_u32, M, C, eps, x_s2, m0, warp, lane,
                        self.in_dt, self.fast_variance, self.vec_x,
                    )
                    for sc_blk in cutlass.range(c_tiles, unroll=1):
                        _tm_fill_sx_slab_scalar(
                            sx_ptr_u32, sx_mean_u32, sx_rstd_u32, sx_u32 + sc_blk * _SLAB_WORDS_16 * 4,
                            lsc_ptr, lof_ptr, M, C, x_s2, m0, sc_blk * _BK_16, tidx,
                            self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes,
                        )
                    cute.arch.sync_threads()
        else:
            _tm_compute_dual_ln_stats_ptrs(
                cij_ptr, sx_ptr_u32, st_mean_u32, st_rstd_u32, sx_mean_u32, sx_rstd_u32,
                M, C, eps, cij_s0, x_s2, m0, warp, lane, self.in_dt, self.fast_variance, self.vec_x,
            )

        n_blocks = (C + _BN_16 - 1) // _BN_16
        h16_warp_r = warp >> 1
        h16_warp_c = warp & 1
        h16_gid = lane >> 2
        h16_tid = lane & 3

        for nb in cutlass.range(n_blocks, unroll=1):
            n0 = nb * _BN_16
            acc_o16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc_g16 = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc_o16.fill(0.0)
            acc_g16.fill(0.0)

            if cutlass.const_expr((not self.chunked) and self.vec_w):
                _tm_load_w2_async(wo_ptr, wg_ptr, sw0_u32, sw0_u32 + _SLAB_WORDS_16 * 4, 0, n0, C, wo_s0, wg_s0, tidx)
                cp_async_commit()
                for cb in cutlass.range(c_tiles, unroll=1):
                    cur_st = cb & 1
                    nxt_st = cur_st ^ 1
                    swo_cur = sw0_u32 + cur_st * (2 * _SLAB_WORDS_16 * 4)
                    swg_cur = swo_cur + _SLAB_WORDS_16 * 4
                    swo_nxt = sw0_u32 + nxt_st * (2 * _SLAB_WORDS_16 * 4)
                    swg_nxt = swo_nxt + _SLAB_WORDS_16 * 4
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    if cb + 1 < c_tiles:
                        _tm_load_w2_async(
                            wo_ptr, wg_ptr, swo_nxt, swg_nxt, (cb + 1) * _BK_16, n0, C, wo_s0, wg_s0, tidx
                        )
                        cp_async_commit()
                    _tm_epi_mma_k32(
                        st_u32 + cb * _SLAB_WORDS_16 * 4,
                        sx_u32 + cb * _SLAB_WORDS_16 * 4,
                        swo_cur,
                        swg_cur,
                        acc_o16,
                        acc_g16,
                        h16_warp_r,
                        h16_warp_c,
                        lane,
                        self.w_dt,
                    )
            else:
                swo0_u32 = sw0_u32
                swg0_u32 = sw0_u32 + _SLAB_WORDS_16 * 4
                for cb in cutlass.range(c_tiles, unroll=1):
                    c0 = cb * _BK_16
                    if cutlass.const_expr(self.chunked):
                        _tm_fill_st_sx_slab_scalar(
                            cij_ptr, sx_ptr_u32, st_mean_u32, st_rstd_u32, sx_mean_u32, sx_rstd_u32,
                            st_u32, sx_u32, lsc_ptr, lof_ptr, csc_ptr, cof_ptr,
                            M, C, cij_s0, x_s2, m0, c0, tidx, self.in_dt, self.w_dt, self.sc_dt, self.sc_bytes,
                        )
                    if cutlass.const_expr(self.vec_w):
                        _tm_load_w2_async(wo_ptr, wg_ptr, swo0_u32, swg0_u32, c0, n0, C, wo_s0, wg_s0, tidx)
                        cp_async_commit()
                        cp_async_wait_group_0()
                    else:
                        _tm_load_w2_scalar(
                            wo_ptr, wg_ptr, swo0_u32, swg0_u32, c0, n0, C, wo_s0, wo_s1, wg_s0, wg_s1, self.w_dt, tidx
                        )
                    cute.arch.sync_threads()
                    st_slab = (st_u32 + cb * _SLAB_WORDS_16 * 4) if cutlass.const_expr(not self.chunked) else st_u32
                    sx_slab = (sx_u32 + cb * _SLAB_WORDS_16 * 4) if cutlass.const_expr(not self.chunked) else sx_u32
                    _tm_epi_mma_k32(st_slab, sx_slab, swo0_u32, swg0_u32, acc_o16, acc_g16, h16_warp_r, h16_warp_c, lane, self.w_dt)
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
                    y0_v = round_to_dtype_f32(
                        round_to_dtype_f32(acc_o16[ep_base + 0], self.out_dt)
                        * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 0], self.out_dt)),
                        self.out_dt,
                    )
                    y1_v = round_to_dtype_f32(
                        round_to_dtype_f32(acc_o16[ep_base + 1], self.out_dt)
                        * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 1], self.out_dt)),
                        self.out_dt,
                    )
                    y2_v = round_to_dtype_f32(
                        round_to_dtype_f32(acc_o16[ep_base + 2], self.out_dt)
                        * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 2], self.out_dt)),
                        self.out_dt,
                    )
                    y3_v = round_to_dtype_f32(
                        round_to_dtype_f32(acc_o16[ep_base + 3], self.out_dt)
                        * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 3], self.out_dt)),
                        self.out_dt,
                    )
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
                    chunk_idx = tidx + it_ep * _THREADS_8
                    mr = chunk_idx >> 3
                    chk = chunk_idx & 7
                    g_row = m0 + mr
                    g_col = n0 + chk * 8
                    if g_row < M and g_col < C:
                        row_out_ptr = ld_shared_i64(so_ptr_u32 + mr * 8)
                        row_x_ptr = ld_shared_i64(sx_ptr_u32 + mr * 8)
                        sw_b_u32 = sw0_u32 + (mr * 8 + (chk ^ (mr & 7))) * 16
                        if cutlass.const_expr(self.vec_ro16):
                            if g_col + 7 < C:
                                v0, v1, v2, v3 = ld_shared_v4_b32(sw_b_u32)
                                if cutlass.const_expr(self.has_res):
                                    r0, r1, r2, r3 = ld_global_v4_b32(
                                        row_x_ptr + cutlass.Int64(g_col) * cutlass.Int64(2)
                                    )
                                    a0, a1 = unpack_halfx2_f32(v0, self.out_dt)
                                    b0, b1 = unpack_halfx2_f32(r0, self.in_dt)
                                    v0 = pack_halfx2_f32(a0 + b0, a1 + b1, self.out_dt)
                                    a2, a3 = unpack_halfx2_f32(v1, self.out_dt)
                                    b2, b3 = unpack_halfx2_f32(r1, self.in_dt)
                                    v1 = pack_halfx2_f32(a2 + b2, a3 + b3, self.out_dt)
                                    a4, a5 = unpack_halfx2_f32(v2, self.out_dt)
                                    b4, b5 = unpack_halfx2_f32(r2, self.in_dt)
                                    v2 = pack_halfx2_f32(a4 + b4, a5 + b5, self.out_dt)
                                    a6, a7 = unpack_halfx2_f32(v3, self.out_dt)
                                    b6, b7 = unpack_halfx2_f32(r3, self.in_dt)
                                    v3 = pack_halfx2_f32(a6 + b6, a7 + b7, self.out_dt)
                                st_global_v4_b32(
                                    row_out_ptr + cutlass.Int64(g_col) * cutlass.Int64(2), v0, v1, v2, v3
                                )
                            else:
                                _tm_epi_store_tail8(
                                    row_out_ptr, row_x_ptr, sw_b_u32, g_col, C, x_s2, o_s2,
                                    self.in_dt, self.out_dt, self.has_res,
                                )
                        else:
                            _tm_epi_store_tail8(
                                row_out_ptr, row_x_ptr, sw_b_u32, g_col, C, x_s2, o_s2,
                                self.in_dt, self.out_dt, self.has_res,
                            )
            else:
                mr_lo = h16_warp_r * 16 + h16_gid
                mr_hi = mr_lo + 8
                r_lo = m0 + mr_lo
                r_hi = m0 + mr_hi
                for ep_nj in cutlass.range_constexpr(4):
                    ep_c0 = n0 + h16_warp_c * 32 + ep_nj * 8 + 2 * h16_tid
                    ep_c1 = ep_c0 + 1
                    ep_base = ep_nj * 4
                    if r_lo < M:
                        row_out_lo = ld_shared_i64(so_ptr_u32 + mr_lo * 8)
                        row_x_lo = ld_shared_i64(sx_ptr_u32 + mr_lo * 8)
                        if ep_c0 < C:
                            y0_s = round_to_dtype_f32(
                                round_to_dtype_f32(acc_o16[ep_base + 0], self.out_dt)
                                * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 0], self.out_dt)),
                                self.out_dt,
                            )
                            if cutlass.const_expr(self.has_res):
                                y0_s = y0_s + ld_elem_f32(
                                    row_x_lo + cutlass.Int64(ep_c0) * x_s2 * cutlass.Int64(2), self.in_dt
                                )
                            st_elem_f32(
                                row_out_lo + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(4), y0_s, self.out_dt
                            )
                        if ep_c1 < C:
                            y1_s = round_to_dtype_f32(
                                round_to_dtype_f32(acc_o16[ep_base + 1], self.out_dt)
                                * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 1], self.out_dt)),
                                self.out_dt,
                            )
                            if cutlass.const_expr(self.has_res):
                                y1_s = y1_s + ld_elem_f32(
                                    row_x_lo + cutlass.Int64(ep_c1) * x_s2 * cutlass.Int64(2), self.in_dt
                                )
                            st_elem_f32(
                                row_out_lo + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(4), y1_s, self.out_dt
                            )
                    if r_hi < M:
                        row_out_hi = ld_shared_i64(so_ptr_u32 + mr_hi * 8)
                        row_x_hi = ld_shared_i64(sx_ptr_u32 + mr_hi * 8)
                        if ep_c0 < C:
                            y2_s = round_to_dtype_f32(
                                round_to_dtype_f32(acc_o16[ep_base + 2], self.out_dt)
                                * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 2], self.out_dt)),
                                self.out_dt,
                            )
                            if cutlass.const_expr(self.has_res):
                                y2_s = y2_s + ld_elem_f32(
                                    row_x_hi + cutlass.Int64(ep_c0) * x_s2 * cutlass.Int64(2), self.in_dt
                                )
                            st_elem_f32(
                                row_out_hi + cutlass.Int64(ep_c0) * o_s2 * cutlass.Int64(4), y2_s, self.out_dt
                            )
                        if ep_c1 < C:
                            y3_s = round_to_dtype_f32(
                                round_to_dtype_f32(acc_o16[ep_base + 3], self.out_dt)
                                * sigmoid_f32(round_to_dtype_f32(acc_g16[ep_base + 3], self.out_dt)),
                                self.out_dt,
                            )
                            if cutlass.const_expr(self.has_res):
                                y3_s = y3_s + ld_elem_f32(
                                    row_x_hi + cutlass.Int64(ep_c1) * x_s2 * cutlass.Int64(2), self.in_dt
                                )
                            st_elem_f32(
                                row_out_hi + cutlass.Int64(ep_c1) * o_s2 * cutlass.Int64(4), y3_s, self.out_dt
                            )
            if nb + 1 < n_blocks:
                cute.arch.sync_threads()


def project(
    x: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    glu: torch.Tensor,
    mask: torch.Tensor,
    *,
    fast_variance: bool,
    block_m: int = constants.TRIMUL_PROJECT_BLOCK_M,
    block_n: int = constants.TRIMUL_PROJECT_BLOCK_N,
    num_warps: int = constants.TRIMUL_NUM_WARPS,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """LayerNorm + masked sigmoid GLU written channel-major ``[Nout, A * B]``."""
    del block_m, block_n, num_warps
    a, b, c = (int(v) for v in x.shape)
    n_out = int(glu.shape[2])
    chunked = _trimul_chunked(c)
    m = a * b
    if out is None:
        out = torch.empty((n_out, m), device=x.device, dtype=x.dtype)
    elif tuple(out.shape) != (n_out, m) or out.stride(1) != 1 or out.dtype != x.dtype:
        raise ValueError(
            f"out must be a {x.dtype} tensor of shape {(n_out, m)} with unit stride along its rows, "
            f"got {out.dtype} {tuple(out.shape)} with strides {out.stride()}"
        )
    if m == 0 or n_out == 0:
        return out

    sc = _as_f32_contig(ln_scale)
    of = _as_f32_contig(ln_offset)
    in_dt = dtype_code(x.dtype)
    w_dt = dtype_code(glu.dtype)
    mask_dt = dtype_code(mask.dtype)
    out_dt = dtype_code(out.dtype)
    sc_dt = dtype_code(sc.dtype)
    of_dt = dtype_code(of.dtype)
    is_fp32 = in_dt == DTYPE_FP32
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
        and (glu.stride(2) == 1)
        and ((glu.data_ptr() % 16) == 0)
        and ((glu.stride(0) * 2) % 16 == 0)
        and ((glu.stride(1) * 2) % 16 == 0)
        and ((n_out % 8) == 0)
    )
    vec_out16 = (
        (not is_fp32)
        and (out_dt != DTYPE_FP32)
        and (out.stride(1) == 1)
        and ((out.data_ptr() % 16) == 0)
        and ((out.stride(0) * 2) % 16 == 0)
    )
    bm = _BM_32 if is_fp32 else _BM_16
    grid_m = ceil_div(m, bm)
    stream = current_cu_stream(out.device)

    key = (
        "proj", in_dt, w_dt, mask_dt, out_dt, sc_dt, of_dt, bool(fast_variance), chunked,
        vec_x, vec_x16, vec_w, vec_out16,
    )
    args = (
        cutlass.Int64(x.data_ptr()),
        cutlass.Int64(sc.data_ptr()),
        cutlass.Int64(of.data_ptr()),
        cutlass.Int64(glu.data_ptr()),
        cutlass.Int64(mask.data_ptr()),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(m),
        cutlass.Int32(b),
        cutlass.Int32(c),
        cutlass.Int32(n_out),
        cutlass.Int64(x.stride(0)),
        cutlass.Int64(x.stride(1)),
        cutlass.Int64(x.stride(2)),
        cutlass.Int64(mask.stride(0)),
        cutlass.Int64(mask.stride(1)),
        cutlass.Int64(glu.stride(0)),
        cutlass.Int64(glu.stride(1)),
        cutlass.Int64(glu.stride(2)),
        cutlass.Int64(out.stride(0)),
        cutlass.Int64(out.stride(1)),
        cutlass.Int32(grid_m),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_TM,
        key,
        lambda: _TrimulProjectKernel(
            in_dt, w_dt, mask_dt, out_dt, sc_dt, of_dt, bool(fast_variance), chunked,
            vec_x, vec_x16, vec_w, vec_out16,
        ),
        *args,
    )
    compiled(*args)
    return out


def contract(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Batched contraction ``out[z] = a[z] @ b[z]`` in fixed ascending K-order."""
    z, m, k = (int(v) for v in a.shape)
    n = int(b.shape[2])
    if tuple(b.shape[:2]) != (z, k):
        raise ValueError(f"a {tuple(a.shape)} and b {tuple(b.shape)} do not chain")
    if out is None:
        out = torch.empty((z, m, n), device=a.device, dtype=a.dtype)
    if z == 0 or m == 0 or n == 0:
        return out

    a_dt = dtype_code(a.dtype)
    b_dt = dtype_code(b.dtype)
    out_dt = dtype_code(out.dtype)
    is_fp32 = a_dt == DTYPE_FP32

    def _is_16b_vec(ptr_b: int, s0: int, s_other: int, contig_dim: int) -> bool:
        return (
            (not is_fp32)
            and ((ptr_b % 16) == 0)
            and ((s0 * 2) % 16 == 0)
            and ((s_other * 2) % 16 == 0)
            and ((contig_dim % 8) == 0)
        )

    if not is_fp32 and a.stride(2) == 1 and _is_16b_vec(a.data_ptr(), a.stride(0), a.stride(1), k):
        a_mode = 0
    elif not is_fp32 and a.stride(1) == 1 and _is_16b_vec(a.data_ptr(), a.stride(0), a.stride(2), m):
        a_mode = 1
    else:
        a_mode = 2

    if not is_fp32 and b.stride(2) == 1 and _is_16b_vec(b.data_ptr(), b.stride(0), b.stride(1), n):
        b_mode = 0
    elif not is_fp32 and b.stride(1) == 1 and _is_16b_vec(b.data_ptr(), b.stride(0), b.stride(2), k):
        b_mode = 1
    else:
        b_mode = 2

    vec_out = (
        (not is_fp32)
        and (out.stride(2) == 1)
        and ((out.data_ptr() % 4) == 0)
        and ((out.stride(0) * 2) % 4 == 0)
        and ((out.stride(1) * 2) % 4 == 0)
        and ((n % 2) == 0)
    )

    bm = _CON_BM_32 if is_fp32 else _CON_BM_16
    bn = _CON_BN_32 if is_fp32 else _CON_BN_16
    num_m = ceil_div(m, bm)
    num_n = ceil_div(n, bn)
    grid_x = num_m * num_n
    stream = current_cu_stream(out.device)

    key = ("contract", a_dt, b_dt, out_dt, a_mode, b_mode, vec_out)
    args = (
        cutlass.Int64(a.data_ptr()),
        cutlass.Int64(b.data_ptr()),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(m),
        cutlass.Int32(n),
        cutlass.Int32(k),
        cutlass.Int32(z),
        cutlass.Int64(a.stride(0)),
        cutlass.Int64(a.stride(1)),
        cutlass.Int64(a.stride(2)),
        cutlass.Int64(b.stride(0)),
        cutlass.Int64(b.stride(1)),
        cutlass.Int64(b.stride(2)),
        cutlass.Int64(out.stride(0)),
        cutlass.Int64(out.stride(1)),
        cutlass.Int64(out.stride(2)),
        cutlass.Int32(num_m),
        cutlass.Int32(num_n),
        cutlass.Int32(grid_x),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_TM,
        key,
        lambda: _TrimulContractKernel(a_dt, b_dt, out_dt, a_mode, b_mode, vec_out),
        *args,
    )
    compiled(*args)
    return out


def epilogue(
    cij: torch.Tensor,
    x: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    center_scale: torch.Tensor,
    center_offset: torch.Tensor,
    w_out: torch.Tensor,
    w_gate: torch.Tensor,
    out: torch.Tensor,
    residual: bool,
    *,
    fast_variance: bool,
    block_m: int = constants.TRIMUL_EPILOGUE_BLOCK_M,
    block_n: int = constants.TRIMUL_EPILOGUE_BLOCK_N,
    num_warps: int = constants.TRIMUL_NUM_WARPS,
) -> torch.Tensor:
    """Triangle multiplication epilogue: center LayerNorm -> out projection * sigmoid(gate) (+ residual)."""
    del block_m, block_n, num_warps
    c, m = (int(v) for v in cij.shape)
    a, b = int(x.shape[0]), int(x.shape[1])
    chunked = _trimul_chunked(c)
    if cij.stride(1) != 1:
        raise ValueError("cij must be contiguous along its rows (stride(1) == 1)")
    if m == 0 or c == 0:
        return out

    lsc = _as_f32_contig(ln_scale)
    lof = _as_f32_contig(ln_offset)
    csc = _as_f32_contig(center_scale)
    cof = _as_f32_contig(center_offset)

    in_dt = dtype_code(x.dtype)
    w_dt = dtype_code(w_out.dtype)
    out_dt = dtype_code(out.dtype)
    sc_dt = dtype_code(lsc.dtype)
    is_fp32 = in_dt == DTYPE_FP32
    vec_x_base = (
        (not is_fp32)
        and (x.stride(2) == 1)
        and ((x.data_ptr() % 8) == 0)
        and ((x.stride(1) * 2) % 8 == 0)
        and ((x.stride(0) * 2) % 8 == 0)
        and ((c % 4) == 0)
    )
    vec_x16_base = (
        vec_x_base
        and ((x.data_ptr() % 16) == 0)
        and ((x.stride(1) * 2) % 16 == 0)
        and ((x.stride(0) * 2) % 16 == 0)
        and ((c % 8) == 0)
    )
    vec_w = (
        (not is_fp32)
        and (w_dt != DTYPE_FP32)
        and (w_out.stride(1) == 1)
        and ((w_out.data_ptr() % 16) == 0)
        and ((w_out.stride(0) * 2) % 16 == 0)
        and (w_gate.stride(1) == 1)
        and ((w_gate.data_ptr() % 16) == 0)
        and ((w_gate.stride(0) * 2) % 16 == 0)
        and ((c % 8) == 0)
    )
    vec_ro16 = (
        (not is_fp32)
        and (out_dt != DTYPE_FP32)
        and (out.stride(2) == 1)
        and ((out.data_ptr() % 16) == 0)
        and ((out.stride(1) * 2) % 16 == 0)
        and ((out.stride(0) * 2) % 16 == 0)
        and (
            (not residual)
            or (
                (in_dt != DTYPE_FP32)
                and (x.stride(2) == 1)
                and ((x.data_ptr() % 16) == 0)
                and ((x.stride(1) * 2) % 16 == 0)
                and ((x.stride(0) * 2) % 16 == 0)
            )
        )
    )
    bm = _BM_32 if is_fp32 else _BM_16
    stream = current_cu_stream(out.device)

    def _run(cij_rows: torch.Tensor, x_rows: torch.Tensor, out_rows: torch.Tensor) -> None:
        m_sub = int(cij_rows.shape[1])
        grid_m = ceil_div(m_sub, bm)
        vec_cij = (
            (not is_fp32)
            and (in_dt != DTYPE_FP32)
            and (cij_rows.stride(1) == 1)
            and ((cij_rows.data_ptr() % 16) == 0)
            and ((cij_rows.stride(0) * 2) % 16 == 0)
            and ((m_sub % 8) == 0)
        )
        vec_x = vec_x_base and ((x_rows.data_ptr() % 8) == 0) and ((x_rows.stride(0) * 2) % 8 == 0)
        vec_x16 = vec_x16_base and ((x_rows.data_ptr() % 16) == 0) and ((x_rows.stride(0) * 2) % 16 == 0)
        vec_ro16_sub = (
            vec_ro16
            and ((out_rows.data_ptr() % 16) == 0)
            and ((out_rows.stride(0) * 2) % 16 == 0)
            and ((not residual) or (((x_rows.data_ptr() % 16) == 0) and ((x_rows.stride(0) * 2) % 16 == 0)))
        )
        key = (
            "epi", in_dt, w_dt, out_dt, sc_dt, bool(fast_variance), bool(residual), chunked,
            vec_cij, vec_x, vec_x16, vec_w, vec_ro16_sub,
        )
        args = (
            cutlass.Int64(cij_rows.data_ptr()),
            cutlass.Int64(x_rows.data_ptr()),
            cutlass.Int64(lsc.data_ptr()),
            cutlass.Int64(lof.data_ptr()),
            cutlass.Int64(csc.data_ptr()),
            cutlass.Int64(cof.data_ptr()),
            cutlass.Int64(w_out.data_ptr()),
            cutlass.Int64(w_gate.data_ptr()),
            cutlass.Int64(out_rows.data_ptr()),
            cutlass.Int32(m_sub),
            cutlass.Int32(b),
            cutlass.Int32(c),
            cutlass.Int64(cij_rows.stride(0)),
            cutlass.Int64(x_rows.stride(0)),
            cutlass.Int64(x_rows.stride(1)),
            cutlass.Int64(x_rows.stride(2)),
            cutlass.Int64(w_out.stride(0)),
            cutlass.Int64(w_out.stride(1)),
            cutlass.Int64(w_gate.stride(0)),
            cutlass.Int64(w_gate.stride(1)),
            cutlass.Int64(out_rows.stride(0)),
            cutlass.Int64(out_rows.stride(1)),
            cutlass.Int64(out_rows.stride(2)),
            cutlass.Int32(grid_m),
            stream,
        )
        compiled = get_compiled(
            _COMPILED_TM,
            key,
            lambda: _TrimulEpilogueKernel(
                in_dt, w_dt, out_dt, sc_dt, bool(fast_variance), bool(residual), chunked,
                vec_cij, vec_x, vec_x16, vec_w, vec_ro16_sub,
            ),
            *args,
        )
        compiled(*args)

    if not (chunked and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()):
        _run(cij, x, out)
        return out

    outer = max(1, constants.TRIMUL_CHUNKED_EPILOGUE_ROWS // b)
    scratch = torch.empty((min(outer, a), b, c), device=x.device, dtype=out.dtype)
    for a0 in range(0, a, outer):
        a1 = min(a0 + outer, a)
        _run(cij[:, a0 * b : a1 * b], x[a0:a1], scratch[: a1 - a0])
        out[a0:a1].copy_(scratch[: a1 - a0])
    del scratch
    return out
