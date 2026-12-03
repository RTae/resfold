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
    div_rn_f32,
    i32_as_f32,
    ld_elem_f32,
    ld_shared_b32,
    ld_shared_f32,
    ld_shared_v4_b32,
    max_f32,
    mma_m16n8k16_f32,
    round_to_dtype_f32,
    sigmoid_f32,
    smem_ptr_u32,
    sqrt_rn_f32,
    st_elem_f32,
    st_shared_f32,
    st_shared_half_from_f32,
    warp_sum_f32,
)

_COMPILED_TM: dict = {}

# Shared thread config (4 warps for project/epilogue/FP32 contract; 8 warps for 16-bit contract)
_WARPS_4 = 4
_THREADS_4 = _WARPS_4 * 32
_WARPS_8 = 8
_THREADS_8 = _WARPS_8 * 32

# Project / Epilogue tile geometry
_BM_16 = 64
_BN_16 = 32
_BK_16 = 32
_S_CACHE_HALVES_U32 = (constants.TRIMUL_CHANNEL_CHUNK + 8) // 2  # 68 u32 words (0 bank conflicts)
_S_STREAM_HALVES_U32 = 20  # 40 halves = 20 u32 words

_BM_32 = 32
_BN_32 = 32
_BK_32 = 16
_S_CACHE_F32_STRIDE = constants.TRIMUL_CHANNEL_CHUNK + 4  # 132 floats
_SX_STREAM_F32_STRIDE = 20  # 32 x 20 floats
_SW_F32_STRIDE = 36  # 16 x 36 floats (16B aligned rows)

# Contract tile geometry
_CON_BM_16 = 64
_CON_BN_16 = 128
_CON_BK_16 = 32
_CON_BM_32 = 32
_CON_BN_32 = 64
_CON_BK_32 = 16
_CON_SB_F32_STRIDE = 68

# Conservative SMEM word allocations (all well <= 101,376 B)
_PROJ_WORDS_16_CACHED = 128 + 64 + _BM_16 * _S_CACHE_HALVES_U32 + 2 * (_BN_16 * _S_STREAM_HALVES_U32)
_PROJ_WORDS_16_STREAM = 128 + 64 + _BM_16 * _S_STREAM_HALVES_U32 + 2 * (_BN_16 * _S_STREAM_HALVES_U32)
_PROJ_WORDS_32_CACHED = 64 + 32 + _BM_32 * _S_CACHE_F32_STRIDE + 2 * (_BK_32 * _SW_F32_STRIDE)
_PROJ_WORDS_32_STREAM = 64 + 32 + _BM_32 * _SX_STREAM_F32_STRIDE + 2 * (_BK_32 * _SW_F32_STRIDE)

_CON_WORDS_16 = _CON_BM_16 * _S_STREAM_HALVES_U32 + _CON_BN_16 * _S_STREAM_HALVES_U32  # 3840 words (15,360 B)
_CON_WORDS_32 = _CON_BM_32 * _SX_STREAM_F32_STRIDE + _CON_BK_32 * _CON_SB_F32_STRIDE  # 1728 words (6,912 B)

_EPI_WORDS_16_CACHED = 256 + 2 * (_BM_16 * _S_CACHE_HALVES_U32) + 2 * (_BN_16 * _S_STREAM_HALVES_U32)  # 10240 words
_EPI_WORDS_16_STREAM = 256 + 2 * (_BM_16 * _S_STREAM_HALVES_U32) + 2 * (_BN_16 * _S_STREAM_HALVES_U32)  # 4096 words
_EPI_WORDS_32_CACHED = 128 + 2 * (_BM_32 * _S_CACHE_F32_STRIDE) + 2 * (_BK_32 * _SW_F32_STRIDE)  # 9728 words
_EPI_WORDS_32_STREAM = 128 + 2 * (_BM_32 * _SX_STREAM_F32_STRIDE) + 2 * (_BK_32 * _SW_F32_STRIDE)  # 2560 words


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


class _TrimulProjectKernel:
    """Fused LayerNorm + masked sigmoid GLU -> channel-major ``out[Nout, A * B]``."""

    def __init__(self, in_dt: int, w_dt: int, mask_dt: int, out_dt: int, sc_dt: int, of_dt: int,
                 fast_variance: bool, chunked: bool):
        self.in_dt = int(in_dt)
        self.w_dt = int(w_dt)
        self.mask_dt = int(mask_dt)
        self.out_dt = int(out_dt)
        self.sc_dt = int(sc_dt)
        self.of_dt = int(of_dt)
        self.fast_variance = bool(fast_variance)
        self.chunked = bool(chunked)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        if self.is_fp32:
            self.words = _PROJ_WORDS_32_STREAM if self.chunked else _PROJ_WORDS_32_CACHED
        else:
            self.words = _PROJ_WORDS_16_STREAM if self.chunked else _PROJ_WORDS_16_CACHED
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
        self.kernel(
            x_ptr, sc_ptr, of_ptr, glu_ptr, mask_ptr, out_ptr,
            M, INNER, C, NOUT,
            x_s0, x_s1, x_s2, m_s0, m_s1, g_s0, g_s1, g_s2, o_s0, o_s1,
        ).launch(grid=[grid_m, 1, 1], block=[_THREADS_4, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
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

        # Compute LayerNorm stats and cache row masks
        rows_per_warp = self.bm // _WARPS_4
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
                row_ptr = x_ptr + (outer * x_s0 + inner * x_s1) * cutlass.Int64(self.in_bytes)
                if lane == 0:
                    keep_val = ld_elem_f32(
                        mask_ptr + (outer * m_s0 + inner * m_s1) * cutlass.Int64(self.mask_bytes),
                        self.mask_dt,
                    )
                sum_x = cutlass.Float32(0.0)
                sum_xx = cutlass.Float32(0.0)
                for ct in cutlass.range(c_iters, unroll=1):
                    c = ct * 32 + lane
                    if c < C:
                        v = ld_elem_f32(row_ptr + cutlass.Int64(c) * x_s2 * cutlass.Int64(self.in_bytes), self.in_dt)
                        sum_x = sum_x + v
                        if cutlass.const_expr(self.fast_variance):
                            sum_xx = sum_xx + v * v
                mean_val = warp_sum_f32(sum_x) * inv_c
                if cutlass.const_expr(self.fast_variance):
                    mean_xx = warp_sum_f32(sum_xx) * inv_c
                    var = max_f32(mean_xx - mean_val * mean_val, cutlass.Float32(0.0))
                else:
                    sum_sq = cutlass.Float32(0.0)
                    for ct in cutlass.range(c_iters, unroll=1):
                        c = ct * 32 + lane
                        if c < C:
                            v = ld_elem_f32(
                                row_ptr + cutlass.Int64(c) * x_s2 * cutlass.Int64(self.in_bytes), self.in_dt
                            )
                            d = v - mean_val
                            sum_sq = sum_sq + d * d
                    var = warp_sum_f32(sum_sq) * inv_c
                rstd_val = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var + eps))
            if lane == 0:
                st_shared_f32(smean_u32 + mr * 4, mean_val)
                st_shared_f32(srstd_u32 + mr * 4, rstd_val)
                st_shared_f32(smask_u32 + mr * 4, keep_val)

        cute.arch.sync_threads()

        n_blocks = (NOUT + self.bn - 1) // self.bn
        c_tiles = (C + self.bk - 1) // self.bk

        if cutlass.const_expr(self.is_fp32):
            sx_u32 = rest_u32
            sx_stride = _SX_STREAM_F32_STRIDE if cutlass.const_expr(self.chunked) else _S_CACHE_F32_STRIDE
            swg_u32 = sx_u32 + (_BM_32 * sx_stride) * 4
            swp_u32 = swg_u32 + (_BK_32 * _SW_F32_STRIDE) * 4

            if cutlass.const_expr(not self.chunked):
                # Normalize [32, C] once into sX
                for mr in cutlass.range_constexpr(_BM_32):
                    m = m0 + mr
                    mean_r = ld_shared_f32(smean_u32 + mr * 4)
                    rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                    c = tidx
                    val = cutlass.Float32(0.0)
                    if m < M and c < C:
                        m64 = cutlass.Int64(m)
                        outer = m64 // inner64
                        inner = m64 - outer * inner64
                        vx = ld_elem_f32(
                            x_ptr + (outer * x_s0 + inner * x_s1 + cutlass.Int64(c) * x_s2) * cutlass.Int64(4),
                            self.in_dt,
                        )
                        sc = ld_elem_f32(sc_ptr + cutlass.Int64(c) * cutlass.Int64(self.sc_bytes), self.sc_dt)
                        of = ld_elem_f32(of_ptr + cutlass.Int64(c) * cutlass.Int64(self.of_bytes), self.of_dt)
                        val = (vx - mean_r) * rstd_r * sc + of
                    if c < constants.TRIMUL_CHANNEL_CHUNK:
                        st_shared_f32(sx_u32 + (mr * _S_CACHE_F32_STRIDE + c) * 4, val)
                cute.arch.sync_threads()

            for nb in cutlass.range(n_blocks, unroll=1):
                n0 = nb * _BN_32
                acc_g = cute.make_rmem_tensor((8,), cutlass.Float32)
                acc_p = cute.make_rmem_tensor((8,), cutlass.Float32)
                acc_g.fill(0.0)
                acc_p.fill(0.0)

                for cb in cutlass.range(c_tiles, unroll=1):
                    c0 = cb * _BK_32
                    if cutlass.const_expr(self.chunked):
                        for it in cutlass.range_constexpr(4):
                            flat = tidx + it * _THREADS_4
                            mr = flat // _BK_32
                            mk = flat % _BK_32
                            m = m0 + mr
                            c = c0 + mk
                            val = cutlass.Float32(0.0)
                            if m < M and c < C:
                                m64 = cutlass.Int64(m)
                                outer = m64 // inner64
                                inner = m64 - outer * inner64
                                vx = ld_elem_f32(
                                    x_ptr + (outer * x_s0 + inner * x_s1 + cutlass.Int64(c) * x_s2) * cutlass.Int64(4),
                                    self.in_dt,
                                )
                                mean_r = ld_shared_f32(smean_u32 + mr * 4)
                                rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                                sc = ld_elem_f32(sc_ptr + cutlass.Int64(c) * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                of = ld_elem_f32(of_ptr + cutlass.Int64(c) * cutlass.Int64(self.of_bytes), self.of_dt)
                                val = (vx - mean_r) * rstd_r * sc + of
                            st_shared_f32(sx_u32 + (mr * _SX_STREAM_F32_STRIDE + mk) * 4, val)

                    # Load [16, 32] glu gate & proj weights -> sWg, sWp
                    for it in cutlass.range_constexpr(4):
                        flat = tidx + it * _THREADS_4
                        ck = flat // _BN_32
                        cn = flat % _BN_32
                        c = c0 + ck
                        n = n0 + cn
                        vg = cutlass.Float32(0.0)
                        vp = cutlass.Float32(0.0)
                        if c < C and n < NOUT:
                            ptr_g = glu_ptr + (
                                cutlass.Int64(c) * g_s0 + cutlass.Int64(n) * g_s2
                            ) * cutlass.Int64(self.w_bytes)
                            vg = ld_elem_f32(ptr_g, self.w_dt)
                            vp = ld_elem_f32(ptr_g + g_s1 * cutlass.Int64(self.w_bytes), self.w_dt)
                        st_shared_f32(swg_u32 + (ck * _SW_F32_STRIDE + cn) * 4, vg)
                        st_shared_f32(swp_u32 + (ck * _SW_F32_STRIDE + cn) * 4, vp)

                    cute.arch.sync_threads()

                    warp_r = warp // 2
                    warp_n = warp & 1
                    tr = lane >> 2
                    tc = lane & 3
                    col_base = warp_n * 16 + tc * 4
                    r_lo = warp_r * 16 + tr
                    r_hi = r_lo + 8
                    c_off_base = cutlass.Int32(0) if cutlass.const_expr(self.chunked) else c0
                    for kk in cutlass.range_constexpr(_BK_32):
                        a_lo = ld_shared_f32(sx_u32 + (r_lo * sx_stride + c_off_base + kk) * 4)
                        a_hi = ld_shared_f32(sx_u32 + (r_hi * sx_stride + c_off_base + kk) * 4)
                        g0, g1, g2, g3 = ld_shared_v4_b32(swg_u32 + (kk * _SW_F32_STRIDE + col_base) * 4)
                        p0, p1, p2, p3 = ld_shared_v4_b32(swp_u32 + (kk * _SW_F32_STRIDE + col_base) * 4)
                        gf0, gf1, gf2, gf3 = i32_as_f32(g0), i32_as_f32(g1), i32_as_f32(g2), i32_as_f32(g3)
                        pf0, pf1, pf2, pf3 = i32_as_f32(p0), i32_as_f32(p1), i32_as_f32(p2), i32_as_f32(p3)
                        acc_g[0] = acc_g[0] + a_lo * gf0
                        acc_g[1] = acc_g[1] + a_lo * gf1
                        acc_g[2] = acc_g[2] + a_lo * gf2
                        acc_g[3] = acc_g[3] + a_lo * gf3
                        acc_g[4] = acc_g[4] + a_hi * gf0
                        acc_g[5] = acc_g[5] + a_hi * gf1
                        acc_g[6] = acc_g[6] + a_hi * gf2
                        acc_g[7] = acc_g[7] + a_hi * gf3
                        acc_p[0] = acc_p[0] + a_lo * pf0
                        acc_p[1] = acc_p[1] + a_lo * pf1
                        acc_p[2] = acc_p[2] + a_lo * pf2
                        acc_p[3] = acc_p[3] + a_lo * pf3
                        acc_p[4] = acc_p[4] + a_hi * pf0
                        acc_p[5] = acc_p[5] + a_hi * pf1
                        acc_p[6] = acc_p[6] + a_hi * pf2
                        acc_p[7] = acc_p[7] + a_hi * pf3

                    cute.arch.sync_threads()

                warp_r = warp // 2
                warp_n = warp & 1
                tr = lane >> 2
                tc = lane & 3
                col_base = n0 + warp_n * 16 + tc * 4
                r_lo_loc = warp_r * 16 + tr
                r_hi_loc = r_lo_loc + 8
                r_lo = m0 + r_lo_loc
                r_hi = m0 + r_hi_loc
                keep_lo = ld_shared_f32(smask_u32 + r_lo_loc * 4)
                keep_hi = ld_shared_f32(smask_u32 + r_hi_loc * 4)
                for q in cutlass.range_constexpr(4):
                    col = col_base + q
                    if col < NOUT:
                        if r_lo < M:
                            val_lo = (
                                sigmoid_f32(round_to_dtype_f32(acc_g[q], self.w_dt))
                                * round_to_dtype_f32(acc_p[q], self.w_dt)
                                * keep_lo
                            )
                            ptr = out_ptr + (cutlass.Int64(col) * o_s0 + cutlass.Int64(r_lo) * o_s1) * cutlass.Int64(
                                self.out_bytes
                            )
                            st_elem_f32(ptr, val_lo, self.out_dt)
                        if r_hi < M:
                            val_hi = (
                                sigmoid_f32(round_to_dtype_f32(acc_g[4 + q], self.w_dt))
                                * round_to_dtype_f32(acc_p[4 + q], self.w_dt)
                                * keep_hi
                            )
                            ptr = out_ptr + (cutlass.Int64(col) * o_s0 + cutlass.Int64(r_hi) * o_s1) * cutlass.Int64(
                                self.out_bytes
                            )
                            st_elem_f32(ptr, val_hi, self.out_dt)
        else:
            # 16-bit BF16/FP16: [BM=64, BN=32, BK=32], 4 warps = 2x2 over [64, 32] (32x16/warp -> 16+16 accs)
            sx_u32 = rest_u32
            sx_stride_u32 = _S_STREAM_HALVES_U32 if cutlass.const_expr(self.chunked) else _S_CACHE_HALVES_U32
            swg_u32 = sx_u32 + (_BM_16 * sx_stride_u32) * 4
            swp_u32 = swg_u32 + (_BN_16 * _S_STREAM_HALVES_U32) * 4

            if cutlass.const_expr(not self.chunked):
                c_end = C if C < constants.TRIMUL_CHANNEL_CHUNK else constants.TRIMUL_CHANNEL_CHUNK
                for mr in cutlass.range_constexpr(_BM_16):
                    m = m0 + mr
                    mean_r = ld_shared_f32(smean_u32 + mr * 4)
                    rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                    c = tidx
                    if c < _BM_16 * 2:  # tidx < 128 == TRIMUL_CHANNEL_CHUNK
                        val = cutlass.Float32(0.0)
                        if m < M and c < c_end:
                            m64 = cutlass.Int64(m)
                            outer = m64 // inner64
                            inner = m64 - outer * inner64
                            vx = ld_elem_f32(
                                x_ptr + (outer * x_s0 + inner * x_s1 + cutlass.Int64(c) * x_s2) * cutlass.Int64(
                                    self.in_bytes
                                ),
                                self.in_dt,
                            )
                            sc = ld_elem_f32(sc_ptr + cutlass.Int64(c) * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            of = ld_elem_f32(of_ptr + cutlass.Int64(c) * cutlass.Int64(self.of_bytes), self.of_dt)
                            val = (vx - mean_r) * rstd_r * sc + of
                        st_shared_half_from_f32(sx_u32 + (mr * (sx_stride_u32 * 2) + c) * 2, val, self.w_dt)
                cute.arch.sync_threads()

            for nb in cutlass.range(n_blocks, unroll=1):
                n0 = nb * _BN_16
                acc_g = cute.make_rmem_tensor((16,), cutlass.Float32)
                acc_p = cute.make_rmem_tensor((16,), cutlass.Float32)
                acc_g.fill(0.0)
                acc_p.fill(0.0)

                for cb in cutlass.range(c_tiles, unroll=1):
                    c0 = cb * _BK_16
                    if cutlass.const_expr(self.chunked):
                        for it in cutlass.range_constexpr(16):
                            flat = tidx + it * _THREADS_4
                            mr = flat // _BK_16
                            mk = flat % _BK_16
                            m = m0 + mr
                            c = c0 + mk
                            val = cutlass.Float32(0.0)
                            if m < M and c < C:
                                m64 = cutlass.Int64(m)
                                outer = m64 // inner64
                                inner = m64 - outer * inner64
                                vx = ld_elem_f32(
                                    x_ptr + (outer * x_s0 + inner * x_s1 + cutlass.Int64(c) * x_s2) * cutlass.Int64(
                                        self.in_bytes
                                    ),
                                    self.in_dt,
                                )
                                mean_r = ld_shared_f32(smean_u32 + mr * 4)
                                rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                                sc = ld_elem_f32(sc_ptr + cutlass.Int64(c) * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                of = ld_elem_f32(of_ptr + cutlass.Int64(c) * cutlass.Int64(self.of_bytes), self.of_dt)
                                val = (vx - mean_r) * rstd_r * sc + of
                            st_shared_half_from_f32(sx_u32 + (mr * (sx_stride_u32 * 2) + mk) * 2, val, self.w_dt)

                    # Load [32, 32] glu gate & proj weights -> transposed [32, 32] in sWg, sWp (8 elems/thread)
                    for it in cutlass.range_constexpr(8):
                        flat = tidx + it * _THREADS_4
                        ck = flat // _BN_16
                        cn = flat % _BN_16
                        c = c0 + ck
                        n = n0 + cn
                        vg = cutlass.Float32(0.0)
                        vp = cutlass.Float32(0.0)
                        if c < C and n < NOUT:
                            ptr_g = glu_ptr + (
                                cutlass.Int64(c) * g_s0 + cutlass.Int64(n) * g_s2
                            ) * cutlass.Int64(self.w_bytes)
                            vg = ld_elem_f32(ptr_g, self.w_dt)
                            vp = ld_elem_f32(ptr_g + g_s1 * cutlass.Int64(self.w_bytes), self.w_dt)
                        st_shared_half_from_f32(swg_u32 + (cn * (_S_STREAM_HALVES_U32 * 2) + ck) * 2, vg, self.w_dt)
                        st_shared_half_from_f32(swp_u32 + (cn * (_S_STREAM_HALVES_U32 * 2) + ck) * 2, vp, self.w_dt)

                    cute.arch.sync_threads()

                    warp_r = warp // 2  # 0..1 -> 32 rows (mi=0..1)
                    warp_n = warp & 1   # 0..1 -> 16 cols (nj=0..1)
                    gid = lane >> 2
                    tid = lane & 3
                    c_u32_base = (c0 // 2) if cutlass.const_expr(not self.chunked) else cutlass.Int32(0)
                    for ks in cutlass.range_constexpr(2):
                        k_u32 = ks * 8
                        for mi in cutlass.range_constexpr(2):
                            sr0 = warp_r * 32 + mi * 16 + gid
                            sr1 = sr0 + 8
                            a0 = ld_shared_b32(sx_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                            a1 = ld_shared_b32(sx_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                            a2 = ld_shared_b32(sx_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                            a3 = ld_shared_b32(sx_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                            for nj in cutlass.range_constexpr(2):
                                sn = warp_n * 16 + nj * 8 + gid
                                g0 = ld_shared_b32(swg_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid) * 4)
                                g1 = ld_shared_b32(swg_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid + 4) * 4)
                                p0 = ld_shared_b32(swp_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid) * 4)
                                p1 = ld_shared_b32(swp_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid + 4) * 4)
                                base = (mi * 2 + nj) * 4
                                dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(
                                    self.w_dt,
                                    a0, a1, a2, a3, g0, g1,
                                    acc_g[base + 0], acc_g[base + 1], acc_g[base + 2], acc_g[base + 3],
                                )
                                dp0, dp1, dp2, dp3 = mma_m16n8k16_f32(
                                    self.w_dt,
                                    a0, a1, a2, a3, p0, p1,
                                    acc_p[base + 0], acc_p[base + 1], acc_p[base + 2], acc_p[base + 3],
                                )
                                acc_g[base + 0], acc_g[base + 1], acc_g[base + 2], acc_g[base + 3] = dg0, dg1, dg2, dg3
                                acc_p[base + 0], acc_p[base + 1], acc_p[base + 2], acc_p[base + 3] = dp0, dp1, dp2, dp3

                    cute.arch.sync_threads()

                # Epilogue -> channel-major out[col, m]
                warp_r = warp // 2
                warp_n = warp & 1
                gid = lane >> 2
                tid = lane & 3
                for mi in cutlass.range_constexpr(2):
                    r_lo_loc = warp_r * 32 + mi * 16 + gid
                    r_hi_loc = r_lo_loc + 8
                    r_lo = m0 + r_lo_loc
                    r_hi = m0 + r_hi_loc
                    keep_lo = ld_shared_f32(smask_u32 + r_lo_loc * 4)
                    keep_hi = ld_shared_f32(smask_u32 + r_hi_loc * 4)
                    for nj in cutlass.range_constexpr(2):
                        c0 = n0 + warp_n * 16 + nj * 8 + 2 * tid
                        c1 = c0 + 1
                        base = (mi * 2 + nj) * 4
                        if r_lo < M:
                            if c0 < NOUT:
                                v0 = sigmoid_f32(round_to_dtype_f32(acc_g[base + 0], self.w_dt)) * round_to_dtype_f32(
                                    acc_p[base + 0], self.w_dt
                                ) * keep_lo
                                st_elem_f32(
                                    out_ptr + (cutlass.Int64(c0) * o_s0 + cutlass.Int64(r_lo) * o_s1) * cutlass.Int64(
                                        self.out_bytes
                                    ),
                                    v0,
                                    self.out_dt,
                                )
                            if c1 < NOUT:
                                v1 = sigmoid_f32(round_to_dtype_f32(acc_g[base + 1], self.w_dt)) * round_to_dtype_f32(
                                    acc_p[base + 1], self.w_dt
                                ) * keep_lo
                                st_elem_f32(
                                    out_ptr + (cutlass.Int64(c1) * o_s0 + cutlass.Int64(r_lo) * o_s1) * cutlass.Int64(
                                        self.out_bytes
                                    ),
                                    v1,
                                    self.out_dt,
                                )
                        if r_hi < M:
                            if c0 < NOUT:
                                v2 = sigmoid_f32(round_to_dtype_f32(acc_g[base + 2], self.w_dt)) * round_to_dtype_f32(
                                    acc_p[base + 2], self.w_dt
                                ) * keep_hi
                                st_elem_f32(
                                    out_ptr + (cutlass.Int64(c0) * o_s0 + cutlass.Int64(r_hi) * o_s1) * cutlass.Int64(
                                        self.out_bytes
                                    ),
                                    v2,
                                    self.out_dt,
                                )
                            if c1 < NOUT:
                                v3 = sigmoid_f32(round_to_dtype_f32(acc_g[base + 3], self.w_dt)) * round_to_dtype_f32(
                                    acc_p[base + 3], self.w_dt
                                ) * keep_hi
                                st_elem_f32(
                                    out_ptr + (cutlass.Int64(c1) * o_s0 + cutlass.Int64(r_hi) * o_s1) * cutlass.Int64(
                                        self.out_bytes
                                    ),
                                    v3,
                                    self.out_dt,
                                )


class _TrimulContractKernel:
    """Batched GEMM ``out[z] = a[z] @ b[z]`` with fixed ascending K-order and ``GROUP_M=8`` swizzle."""

    def __init__(self, a_dt: int, b_dt: int, out_dt: int):
        self.a_dt = int(a_dt)
        self.b_dt = int(b_dt)
        self.out_dt = int(out_dt)
        self.is_fp32 = self.a_dt == DTYPE_FP32
        self.bm = _CON_BM_32 if self.is_fp32 else _CON_BM_16
        self.bn = _CON_BN_32 if self.is_fp32 else _CON_BN_16
        self.bk = _CON_BK_32 if self.is_fp32 else _CON_BK_16
        self.threads = _THREADS_4 if self.is_fp32 else _THREADS_8
        self.words = _CON_WORDS_32 if self.is_fp32 else _CON_WORDS_16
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
        self.kernel(
            a_ptr, b_ptr, out_ptr, M, N, K,
            a_s0, a_s1, a_s2, b_s0, b_s1, b_s2, o_s0, o_s1, o_s2,
            num_m, num_n,
        ).launch(grid=[grid_x, Z, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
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

        if cutlass.const_expr(self.is_fp32):
            sb_u32 = sa_u32 + (_CON_BM_32 * _SX_STREAM_F32_STRIDE) * 4
            acc = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc.fill(0.0)
            for k_blk in cutlass.range(k_tiles, unroll=1):
                k0 = k_blk * _CON_BK_32
                for it in cutlass.range_constexpr(4):
                    flat = tidx + it * _THREADS_4
                    mr = flat // _CON_BK_32
                    mk = flat % _CON_BK_32
                    m = m0 + mr
                    k = k0 + mk
                    va = cutlass.Float32(0.0)
                    if m < M and k < K:
                        va = ld_elem_f32(
                            az_base + (cutlass.Int64(m) * a_s1 + cutlass.Int64(k) * a_s2) * cutlass.Int64(4),
                            self.a_dt,
                        )
                    st_shared_f32(sa_u32 + (mr * _SX_STREAM_F32_STRIDE + mk) * 4, va)

                for it in cutlass.range_constexpr(8):
                    flat = tidx + it * _THREADS_4
                    kr = flat // _CON_BN_32
                    nc = flat % _CON_BN_32
                    k = k0 + kr
                    n = n0 + nc
                    vb = cutlass.Float32(0.0)
                    if k < K and n < N:
                        vb = ld_elem_f32(
                            bz_base + (cutlass.Int64(k) * b_s1 + cutlass.Int64(n) * b_s2) * cutlass.Int64(4),
                            self.b_dt,
                        )
                    st_shared_f32(sb_u32 + (kr * _CON_SB_F32_STRIDE + nc) * 4, vb)

                cute.arch.sync_threads()

                warp_r = warp // 2
                warp_c = warp & 1
                tr = lane >> 3
                tc = lane & 7
                col_base = warp_c * 32 + tc * 4
                for kk in cutlass.range_constexpr(_CON_BK_32):
                    b0_i, b1_i, b2_i, b3_i = ld_shared_v4_b32(sb_u32 + (kk * _CON_SB_F32_STRIDE + col_base) * 4)
                    b0, b1, b2, b3 = i32_as_f32(b0_i), i32_as_f32(b1_i), i32_as_f32(b2_i), i32_as_f32(b3_i)
                    for rr in cutlass.range_constexpr(4):
                        mr = warp_r * 16 + rr * 4 + tr
                        a_val = ld_shared_f32(sa_u32 + (mr * _SX_STREAM_F32_STRIDE + kk) * 4)
                        base = rr * 4
                        acc[base + 0] = acc[base + 0] + a_val * b0
                        acc[base + 1] = acc[base + 1] + a_val * b1
                        acc[base + 2] = acc[base + 2] + a_val * b2
                        acc[base + 3] = acc[base + 3] + a_val * b3

                cute.arch.sync_threads()

            warp_r = warp // 2
            warp_c = warp & 1
            tr = lane >> 3
            tc = lane & 7
            col_base = n0 + warp_c * 32 + tc * 4
            for rr in cutlass.range_constexpr(4):
                m = m0 + warp_r * 16 + rr * 4 + tr
                if m < M:
                    row_ptr = oz_base + cutlass.Int64(m) * o_s1 * cutlass.Int64(self.out_bytes)
                    base = rr * 4
                    for c_off in cutlass.range_constexpr(4):
                        col = col_base + c_off
                        if col < N:
                            st_elem_f32(
                                row_ptr + cutlass.Int64(col) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc[base + c_off],
                                self.out_dt,
                            )
        else:
            sb_u32 = sa_u32 + (_CON_BM_16 * _S_STREAM_HALVES_U32) * 4
            acc = cute.make_rmem_tensor((32,), cutlass.Float32)
            acc.fill(0.0)
            for k_blk in cutlass.range(k_tiles, unroll=1):
                k0 = k_blk * _CON_BK_16
                # Load A[64, 32] (8 elements per thread across 256 threads)
                for it in cutlass.range_constexpr(8):
                    flat = tidx + it * _THREADS_8
                    mr = flat // _CON_BK_16
                    mk = flat % _CON_BK_16
                    m = m0 + mr
                    k = k0 + mk
                    va = cutlass.Float32(0.0)
                    if m < M and k < K:
                        va = ld_elem_f32(
                            az_base + (cutlass.Int64(m) * a_s1 + cutlass.Int64(k) * a_s2) * cutlass.Int64(self.a_bytes),
                            self.a_dt,
                        )
                    st_shared_half_from_f32(sa_u32 + (mr * (_S_STREAM_HALVES_U32 * 2) + mk) * 2, va, self.a_dt)

                # Load B[32, 128] -> transposed [128, 32] in sB (16 elements per thread)
                for it in cutlass.range_constexpr(16):
                    flat = tidx + it * _THREADS_8
                    kr = flat // _CON_BN_16
                    nc = flat % _CON_BN_16
                    k = k0 + kr
                    n = n0 + nc
                    vb = cutlass.Float32(0.0)
                    if k < K and n < N:
                        vb = ld_elem_f32(
                            bz_base + (cutlass.Int64(k) * b_s1 + cutlass.Int64(n) * b_s2) * cutlass.Int64(self.b_bytes),
                            self.b_dt,
                        )
                    st_shared_half_from_f32(sb_u32 + (nc * (_S_STREAM_HALVES_U32 * 2) + kr) * 2, vb, self.b_dt)

                cute.arch.sync_threads()

                warp_r = warp // 4  # 0..1 (32 rows)
                warp_c = warp & 3   # 0..3 (32 cols)
                gid = lane >> 2
                tid = lane & 3
                for ks in cutlass.range_constexpr(2):
                    k_u32 = ks * 8
                    for mi in cutlass.range_constexpr(2):
                        sr0 = warp_r * 32 + mi * 16 + gid
                        sr1 = sr0 + 8
                        a0 = ld_shared_b32(sa_u32 + (sr0 * _S_STREAM_HALVES_U32 + k_u32 + tid) * 4)
                        a1 = ld_shared_b32(sa_u32 + (sr1 * _S_STREAM_HALVES_U32 + k_u32 + tid) * 4)
                        a2 = ld_shared_b32(sa_u32 + (sr0 * _S_STREAM_HALVES_U32 + k_u32 + tid + 4) * 4)
                        a3 = ld_shared_b32(sa_u32 + (sr1 * _S_STREAM_HALVES_U32 + k_u32 + tid + 4) * 4)
                        for nj in cutlass.range_constexpr(4):
                            sn = warp_c * 32 + nj * 8 + gid
                            b0 = ld_shared_b32(sb_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid) * 4)
                            b1 = ld_shared_b32(sb_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid + 4) * 4)
                            base = (mi * 4 + nj) * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32(
                                self.a_dt,
                                a0, a1, a2, a3, b0, b1,
                                acc[base + 0], acc[base + 1], acc[base + 2], acc[base + 3],
                            )
                            acc[base + 0], acc[base + 1], acc[base + 2], acc[base + 3] = d0, d1, d2, d3

                cute.arch.sync_threads()

            warp_r = warp // 4
            warp_c = warp & 3
            gid = lane >> 2
            tid = lane & 3
            for mi in cutlass.range_constexpr(2):
                r_lo = m0 + warp_r * 32 + mi * 16 + gid
                r_hi = r_lo + 8
                for nj in cutlass.range_constexpr(4):
                    c0 = n0 + warp_c * 32 + nj * 8 + 2 * tid
                    c1 = c0 + 1
                    base = (mi * 4 + nj) * 4
                    if r_lo < M:
                        row_ptr = oz_base + cutlass.Int64(r_lo) * o_s1 * cutlass.Int64(self.out_bytes)
                        if c0 < N:
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc[base + 0],
                                self.out_dt,
                            )
                        if c1 < N:
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc[base + 1],
                                self.out_dt,
                            )
                    if r_hi < M:
                        row_ptr = oz_base + cutlass.Int64(r_hi) * o_s1 * cutlass.Int64(self.out_bytes)
                        if c0 < N:
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc[base + 2],
                                self.out_dt,
                            )
                        if c1 < N:
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                acc[base + 3],
                                self.out_dt,
                            )


class _TrimulEpilogueKernel:
    """Center LayerNorm(cij^T) @ Wout * sigmoid(InLayerNorm(x) @ Wgate) (+ x if residual)."""

    def __init__(self, in_dt: int, w_dt: int, out_dt: int, sc_dt: int, fast_variance: bool,
                 has_res: bool, chunked: bool):
        self.in_dt = int(in_dt)
        self.w_dt = int(w_dt)
        self.out_dt = int(out_dt)
        self.sc_dt = int(sc_dt)
        self.fast_variance = bool(fast_variance)
        self.has_res = bool(has_res)
        self.chunked = bool(chunked)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        if self.is_fp32:
            self.words = _EPI_WORDS_32_STREAM if self.chunked else _EPI_WORDS_32_CACHED
        else:
            self.words = _EPI_WORDS_16_STREAM if self.chunked else _EPI_WORDS_16_CACHED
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
        self.kernel(
            cij_ptr, x_ptr, lsc_ptr, lof_ptr, csc_ptr, cof_ptr, wo_ptr, wg_ptr, out_ptr,
            M, INNER, C, cij_s0, x_s0, x_s1, x_s2, wo_s0, wo_s1, wg_s0, wg_s1, o_s0, o_s1, o_s2,
        ).launch(grid=[grid_m, 1, 1], block=[_THREADS_4, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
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

        rows_per_warp = self.bm // _WARPS_4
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
                x_row_ptr = x_ptr + (outer * x_s0 + inner * x_s1) * cutlass.Int64(self.in_bytes)
                c_col_ptr = cij_ptr + m64 * cutlass.Int64(self.in_bytes)

                sum_t = cutlass.Float32(0.0)
                sum_tt = cutlass.Float32(0.0)
                sum_x = cutlass.Float32(0.0)
                sum_xx = cutlass.Float32(0.0)
                for ct in cutlass.range(c_iters, unroll=1):
                    c = ct * 32 + lane
                    if c < C:
                        c64 = cutlass.Int64(c)
                        vt = ld_elem_f32(c_col_ptr + c64 * cij_s0 * cutlass.Int64(self.in_bytes), self.in_dt)
                        vx = ld_elem_f32(x_row_ptr + c64 * x_s2 * cutlass.Int64(self.in_bytes), self.in_dt)
                        sum_t = sum_t + vt
                        sum_x = sum_x + vx
                        if cutlass.const_expr(self.fast_variance):
                            sum_tt = sum_tt + vt * vt
                            sum_xx = sum_xx + vx * vx
                tm = warp_sum_f32(sum_t) * inv_c
                xm = warp_sum_f32(sum_x) * inv_c
                if cutlass.const_expr(self.fast_variance):
                    vt_var = max_f32(warp_sum_f32(sum_tt) * inv_c - tm * tm, cutlass.Float32(0.0))
                    vx_var = max_f32(warp_sum_f32(sum_xx) * inv_c - xm * xm, cutlass.Float32(0.0))
                else:
                    dt_sq = cutlass.Float32(0.0)
                    dx_sq = cutlass.Float32(0.0)
                    for ct in cutlass.range(c_iters, unroll=1):
                        c = ct * 32 + lane
                        if c < C:
                            c64 = cutlass.Int64(c)
                            vt = ld_elem_f32(c_col_ptr + c64 * cij_s0 * cutlass.Int64(self.in_bytes), self.in_dt)
                            vx = ld_elem_f32(x_row_ptr + c64 * x_s2 * cutlass.Int64(self.in_bytes), self.in_dt)
                            dt_sq = dt_sq + (vt - tm) * (vt - tm)
                            dx_sq = dx_sq + (vx - xm) * (vx - xm)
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

        n_blocks = (C + self.bn - 1) // self.bn
        c_tiles = (C + self.bk - 1) // self.bk

        if cutlass.const_expr(self.is_fp32):
            sx_stride = _SX_STREAM_F32_STRIDE if cutlass.const_expr(self.chunked) else _S_CACHE_F32_STRIDE
            st_u32 = rest_u32
            sx_u32 = st_u32 + (_BM_32 * sx_stride) * 4
            swo_u32 = sx_u32 + (_BM_32 * sx_stride) * 4
            swg_u32 = swo_u32 + (_BK_32 * _SW_F32_STRIDE) * 4

            if cutlass.const_expr(not self.chunked):
                # Cache both normalized cij^T and x in SMEM before any in-place write to out
                for mr in cutlass.range_constexpr(_BM_32):
                    m = m0 + mr
                    tm_r = ld_shared_f32(st_mean_u32 + mr * 4)
                    tr_r = ld_shared_f32(st_rstd_u32 + mr * 4)
                    xm_r = ld_shared_f32(sx_mean_u32 + mr * 4)
                    xr_r = ld_shared_f32(sx_rstd_u32 + mr * 4)
                    c = tidx
                    vt_n = cutlass.Float32(0.0)
                    vx_n = cutlass.Float32(0.0)
                    if m < M and c < C:
                        m64 = cutlass.Int64(m)
                        c64 = cutlass.Int64(c)
                        outer = m64 // inner64
                        inner = m64 - outer * inner64
                        vt = ld_elem_f32(cij_ptr + (c64 * cij_s0 + m64) * cutlass.Int64(4), self.in_dt)
                        vx = ld_elem_f32(
                            x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(4), self.in_dt
                        )
                        csc = ld_elem_f32(csc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                        cof = ld_elem_f32(cof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                        lsc = ld_elem_f32(lsc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                        lof = ld_elem_f32(lof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                        vt_n = (vt - tm_r) * tr_r * csc + cof
                        vx_n = (vx - xm_r) * xr_r * lsc + lof
                    if c < constants.TRIMUL_CHANNEL_CHUNK:
                        st_shared_f32(st_u32 + (mr * sx_stride + c) * 4, vt_n)
                        st_shared_f32(sx_u32 + (mr * sx_stride + c) * 4, vx_n)
                cute.arch.sync_threads()

            for nb in cutlass.range(n_blocks, unroll=1):
                n0 = nb * _BN_32
                acc_o = cute.make_rmem_tensor((8,), cutlass.Float32)
                acc_g = cute.make_rmem_tensor((8,), cutlass.Float32)
                acc_o.fill(0.0)
                acc_g.fill(0.0)

                for cb in cutlass.range(c_tiles, unroll=1):
                    c0 = cb * _BK_32
                    if cutlass.const_expr(self.chunked):
                        for it in cutlass.range_constexpr(4):
                            flat = tidx + it * _THREADS_4
                            mr = flat // _BK_32
                            mk = flat % _BK_32
                            m = m0 + mr
                            c = c0 + mk
                            vt_n = cutlass.Float32(0.0)
                            vx_n = cutlass.Float32(0.0)
                            if m < M and c < C:
                                m64 = cutlass.Int64(m)
                                c64 = cutlass.Int64(c)
                                outer = m64 // inner64
                                inner = m64 - outer * inner64
                                tm_r = ld_shared_f32(st_mean_u32 + mr * 4)
                                tr_r = ld_shared_f32(st_rstd_u32 + mr * 4)
                                xm_r = ld_shared_f32(sx_mean_u32 + mr * 4)
                                xr_r = ld_shared_f32(sx_rstd_u32 + mr * 4)
                                vt = ld_elem_f32(cij_ptr + (c64 * cij_s0 + m64) * cutlass.Int64(4), self.in_dt)
                                vx = ld_elem_f32(
                                    x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(4),
                                    self.in_dt,
                                )
                                csc = ld_elem_f32(csc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                cof = ld_elem_f32(cof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                lsc = ld_elem_f32(lsc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                lof = ld_elem_f32(lof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                vt_n = (vt - tm_r) * tr_r * csc + cof
                                vx_n = (vx - xm_r) * xr_r * lsc + lof
                            st_shared_f32(st_u32 + (mr * sx_stride + mk) * 4, vt_n)
                            st_shared_f32(sx_u32 + (mr * sx_stride + mk) * 4, vx_n)

                    for it in cutlass.range_constexpr(4):
                        flat = tidx + it * _THREADS_4
                        ck = flat // _BN_32
                        cn = flat % _BN_32
                        c = c0 + ck
                        n = n0 + cn
                        vo = cutlass.Float32(0.0)
                        vg = cutlass.Float32(0.0)
                        if c < C and n < C:
                            c64 = cutlass.Int64(c)
                            n64 = cutlass.Int64(n)
                            vo = ld_elem_f32(wo_ptr + (c64 * wo_s0 + n64 * wo_s1) * cutlass.Int64(self.w_bytes), self.w_dt)
                            vg = ld_elem_f32(wg_ptr + (c64 * wg_s0 + n64 * wg_s1) * cutlass.Int64(self.w_bytes), self.w_dt)
                        st_shared_f32(swo_u32 + (ck * _SW_F32_STRIDE + cn) * 4, vo)
                        st_shared_f32(swg_u32 + (ck * _SW_F32_STRIDE + cn) * 4, vg)

                    cute.arch.sync_threads()

                    warp_r = warp // 2
                    warp_n = warp & 1
                    tr = lane >> 2
                    tc = lane & 3
                    col_base = warp_n * 16 + tc * 4
                    r_lo = warp_r * 16 + tr
                    r_hi = r_lo + 8
                    c_off_base = c0 if cutlass.const_expr(not self.chunked) else cutlass.Int32(0)
                    for kk in cutlass.range_constexpr(_BK_32):
                        t_lo = ld_shared_f32(st_u32 + (r_lo * sx_stride + c_off_base + kk) * 4)
                        t_hi = ld_shared_f32(st_u32 + (r_hi * sx_stride + c_off_base + kk) * 4)
                        x_lo = ld_shared_f32(sx_u32 + (r_lo * sx_stride + c_off_base + kk) * 4)
                        x_hi = ld_shared_f32(sx_u32 + (r_hi * sx_stride + c_off_base + kk) * 4)
                        o0, o1, o2, o3 = ld_shared_v4_b32(swo_u32 + (kk * _SW_F32_STRIDE + col_base) * 4)
                        g0, g1, g2, g3 = ld_shared_v4_b32(swg_u32 + (kk * _SW_F32_STRIDE + col_base) * 4)
                        of0, of1, of2, of3 = i32_as_f32(o0), i32_as_f32(o1), i32_as_f32(o2), i32_as_f32(o3)
                        gf0, gf1, gf2, gf3 = i32_as_f32(g0), i32_as_f32(g1), i32_as_f32(g2), i32_as_f32(g3)
                        acc_o[0] = acc_o[0] + t_lo * of0
                        acc_o[1] = acc_o[1] + t_lo * of1
                        acc_o[2] = acc_o[2] + t_lo * of2
                        acc_o[3] = acc_o[3] + t_lo * of3
                        acc_o[4] = acc_o[4] + t_hi * of0
                        acc_o[5] = acc_o[5] + t_hi * of1
                        acc_o[6] = acc_o[6] + t_hi * of2
                        acc_o[7] = acc_o[7] + t_hi * of3
                        acc_g[0] = acc_g[0] + x_lo * gf0
                        acc_g[1] = acc_g[1] + x_lo * gf1
                        acc_g[2] = acc_g[2] + x_lo * gf2
                        acc_g[3] = acc_g[3] + x_lo * gf3
                        acc_g[4] = acc_g[4] + x_hi * gf0
                        acc_g[5] = acc_g[5] + x_hi * gf1
                        acc_g[6] = acc_g[6] + x_hi * gf2
                        acc_g[7] = acc_g[7] + x_hi * gf3

                    cute.arch.sync_threads()

                warp_r = warp // 2
                warp_n = warp & 1
                tr = lane >> 2
                tc = lane & 3
                col_base = n0 + warp_n * 16 + tc * 4
                r_lo = m0 + warp_r * 16 + tr
                r_hi = r_lo + 8
                for q in cutlass.range_constexpr(4):
                    col = col_base + q
                    if col < C:
                        col64 = cutlass.Int64(col)
                        if r_lo < M:
                            r64 = cutlass.Int64(r_lo)
                            outer = r64 // inner64
                            inner = r64 - outer * inner64
                            y0 = round_to_dtype_f32(
                                round_to_dtype_f32(acc_o[q], self.out_dt)
                                * sigmoid_f32(round_to_dtype_f32(acc_g[q], self.out_dt)),
                                self.out_dt,
                            )
                            if cutlass.const_expr(self.has_res):
                                y0 = y0 + ld_elem_f32(
                                    x_ptr + (outer * x_s0 + inner * x_s1 + col64 * x_s2) * cutlass.Int64(self.in_bytes),
                                    self.in_dt,
                                )
                            st_elem_f32(
                                out_ptr + (outer * o_s0 + inner * o_s1 + col64 * o_s2) * cutlass.Int64(self.out_bytes),
                                y0,
                                self.out_dt,
                            )
                        if r_hi < M:
                            r64 = cutlass.Int64(r_hi)
                            outer = r64 // inner64
                            inner = r64 - outer * inner64
                            y1 = round_to_dtype_f32(
                                round_to_dtype_f32(acc_o[4 + q], self.out_dt)
                                * sigmoid_f32(round_to_dtype_f32(acc_g[4 + q], self.out_dt)),
                                self.out_dt,
                            )
                            if cutlass.const_expr(self.has_res):
                                y1 = y1 + ld_elem_f32(
                                    x_ptr + (outer * x_s0 + inner * x_s1 + col64 * x_s2) * cutlass.Int64(self.in_bytes),
                                    self.in_dt,
                                )
                            st_elem_f32(
                                out_ptr + (outer * o_s0 + inner * o_s1 + col64 * o_s2) * cutlass.Int64(self.out_bytes),
                                y1,
                                self.out_dt,
                            )
        else:
            # 16-bit BF16/FP16: [BM=64, BN=32, BK=32], 4 warps = 2x2 over [64, 32]
            sx_stride_u32 = _S_STREAM_HALVES_U32 if cutlass.const_expr(self.chunked) else _S_CACHE_HALVES_U32
            st_u32 = rest_u32
            sx_u32 = st_u32 + (_BM_16 * sx_stride_u32) * 4
            swo_u32 = sx_u32 + (_BM_16 * sx_stride_u32) * 4
            swg_u32 = swo_u32 + (_BN_16 * _S_STREAM_HALVES_U32) * 4

            if cutlass.const_expr(not self.chunked):
                c_end = C if C < constants.TRIMUL_CHANNEL_CHUNK else constants.TRIMUL_CHANNEL_CHUNK
                for mr in cutlass.range_constexpr(_BM_16):
                    m = m0 + mr
                    tm_r = ld_shared_f32(st_mean_u32 + mr * 4)
                    tr_r = ld_shared_f32(st_rstd_u32 + mr * 4)
                    xm_r = ld_shared_f32(sx_mean_u32 + mr * 4)
                    xr_r = ld_shared_f32(sx_rstd_u32 + mr * 4)
                    c = tidx
                    if c < constants.TRIMUL_CHANNEL_CHUNK:
                        vt_n = cutlass.Float32(0.0)
                        vx_n = cutlass.Float32(0.0)
                        if m < M and c < c_end:
                            m64 = cutlass.Int64(m)
                            c64 = cutlass.Int64(c)
                            outer = m64 // inner64
                            inner = m64 - outer * inner64
                            vt = ld_elem_f32(cij_ptr + (c64 * cij_s0 + m64) * cutlass.Int64(self.in_bytes), self.in_dt)
                            vx = ld_elem_f32(
                                x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(self.in_bytes),
                                self.in_dt,
                            )
                            csc = ld_elem_f32(csc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            cof = ld_elem_f32(cof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            lsc = ld_elem_f32(lsc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            lof = ld_elem_f32(lof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                            vt_n = (vt - tm_r) * tr_r * csc + cof
                            vx_n = (vx - xm_r) * xr_r * lsc + lof
                        st_shared_half_from_f32(st_u32 + (mr * (sx_stride_u32 * 2) + c) * 2, vt_n, self.w_dt)
                        st_shared_half_from_f32(sx_u32 + (mr * (sx_stride_u32 * 2) + c) * 2, vx_n, self.w_dt)
                cute.arch.sync_threads()

            for nb in cutlass.range(n_blocks, unroll=1):
                n0 = nb * _BN_16
                acc_o = cute.make_rmem_tensor((16,), cutlass.Float32)
                acc_g = cute.make_rmem_tensor((16,), cutlass.Float32)
                acc_o.fill(0.0)
                acc_g.fill(0.0)

                for cb in cutlass.range(c_tiles, unroll=1):
                    c0 = cb * _BK_16
                    if cutlass.const_expr(self.chunked):
                        for it in cutlass.range_constexpr(16):
                            flat = tidx + it * _THREADS_4
                            mr = flat // _BK_16
                            mk = flat % _BK_16
                            m = m0 + mr
                            c = c0 + mk
                            vt_n = cutlass.Float32(0.0)
                            vx_n = cutlass.Float32(0.0)
                            if m < M and c < C:
                                m64 = cutlass.Int64(m)
                                c64 = cutlass.Int64(c)
                                outer = m64 // inner64
                                inner = m64 - outer * inner64
                                tm_r = ld_shared_f32(st_mean_u32 + mr * 4)
                                tr_r = ld_shared_f32(st_rstd_u32 + mr * 4)
                                xm_r = ld_shared_f32(sx_mean_u32 + mr * 4)
                                xr_r = ld_shared_f32(sx_rstd_u32 + mr * 4)
                                vt = ld_elem_f32(
                                    cij_ptr + (c64 * cij_s0 + m64) * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                                vx = ld_elem_f32(
                                    x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(self.in_bytes),
                                    self.in_dt,
                                )
                                csc = ld_elem_f32(csc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                cof = ld_elem_f32(cof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                lsc = ld_elem_f32(lsc_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                lof = ld_elem_f32(lof_ptr + c64 * cutlass.Int64(self.sc_bytes), self.sc_dt)
                                vt_n = (vt - tm_r) * tr_r * csc + cof
                                vx_n = (vx - xm_r) * xr_r * lsc + lof
                            st_shared_half_from_f32(st_u32 + (mr * (sx_stride_u32 * 2) + mk) * 2, vt_n, self.w_dt)
                            st_shared_half_from_f32(sx_u32 + (mr * (sx_stride_u32 * 2) + mk) * 2, vx_n, self.w_dt)

                    for it in cutlass.range_constexpr(8):
                        flat = tidx + it * _THREADS_4
                        ck = flat // _BN_16
                        cn = flat % _BN_16
                        c = c0 + ck
                        n = n0 + cn
                        vo = cutlass.Float32(0.0)
                        vg = cutlass.Float32(0.0)
                        if c < C and n < C:
                            c64 = cutlass.Int64(c)
                            n64 = cutlass.Int64(n)
                            vo = ld_elem_f32(wo_ptr + (c64 * wo_s0 + n64 * wo_s1) * cutlass.Int64(self.w_bytes), self.w_dt)
                            vg = ld_elem_f32(wg_ptr + (c64 * wg_s0 + n64 * wg_s1) * cutlass.Int64(self.w_bytes), self.w_dt)
                        st_shared_half_from_f32(swo_u32 + (cn * (_S_STREAM_HALVES_U32 * 2) + ck) * 2, vo, self.w_dt)
                        st_shared_half_from_f32(swg_u32 + (cn * (_S_STREAM_HALVES_U32 * 2) + ck) * 2, vg, self.w_dt)

                    cute.arch.sync_threads()

                    warp_r = warp // 2
                    warp_n = warp & 1
                    gid = lane >> 2
                    tid = lane & 3
                    c_u32_base = (c0 // 2) if cutlass.const_expr(not self.chunked) else cutlass.Int32(0)
                    for ks in cutlass.range_constexpr(2):
                        k_u32 = ks * 8
                        for mi in cutlass.range_constexpr(2):
                            sr0 = warp_r * 32 + mi * 16 + gid
                            sr1 = sr0 + 8
                            t0 = ld_shared_b32(st_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                            t1 = ld_shared_b32(st_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                            t2 = ld_shared_b32(st_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                            t3 = ld_shared_b32(st_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                            x0 = ld_shared_b32(sx_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                            x1 = ld_shared_b32(sx_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                            x2 = ld_shared_b32(sx_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                            x3 = ld_shared_b32(sx_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                            for nj in cutlass.range_constexpr(2):
                                sn = warp_n * 16 + nj * 8 + gid
                                o0 = ld_shared_b32(swo_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid) * 4)
                                o1 = ld_shared_b32(swo_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid + 4) * 4)
                                g0 = ld_shared_b32(swg_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid) * 4)
                                g1 = ld_shared_b32(swg_u32 + (sn * _S_STREAM_HALVES_U32 + k_u32 + tid + 4) * 4)
                                base = (mi * 2 + nj) * 4
                                do0, do1, do2, do3 = mma_m16n8k16_f32(
                                    self.w_dt, t0, t1, t2, t3, o0, o1,
                                    acc_o[base + 0], acc_o[base + 1], acc_o[base + 2], acc_o[base + 3],
                                )
                                dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(
                                    self.w_dt, x0, x1, x2, x3, g0, g1,
                                    acc_g[base + 0], acc_g[base + 1], acc_g[base + 2], acc_g[base + 3],
                                )
                                acc_o[base + 0], acc_o[base + 1], acc_o[base + 2], acc_o[base + 3] = do0, do1, do2, do3
                                acc_g[base + 0], acc_g[base + 1], acc_g[base + 2], acc_g[base + 3] = dg0, dg1, dg2, dg3

                    cute.arch.sync_threads()

                warp_r = warp // 2
                warp_n = warp & 1
                gid = lane >> 2
                tid = lane & 3
                for mi in cutlass.range_constexpr(2):
                    r_lo = m0 + warp_r * 32 + mi * 16 + gid
                    r_hi = r_lo + 8
                    for nj in cutlass.range_constexpr(2):
                        c0 = n0 + warp_n * 16 + nj * 8 + 2 * tid
                        c1 = c0 + 1
                        base = (mi * 2 + nj) * 4
                        if r_lo < M:
                            r64 = cutlass.Int64(r_lo)
                            outer = r64 // inner64
                            inner = r64 - outer * inner64
                            if c0 < C:
                                c64 = cutlass.Int64(c0)
                                y0 = round_to_dtype_f32(
                                    round_to_dtype_f32(acc_o[base + 0], self.out_dt)
                                    * sigmoid_f32(round_to_dtype_f32(acc_g[base + 0], self.out_dt)),
                                    self.out_dt,
                                )
                                if cutlass.const_expr(self.has_res):
                                    y0 = y0 + ld_elem_f32(
                                        x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(self.in_bytes),
                                        self.in_dt,
                                    )
                                st_elem_f32(
                                    out_ptr + (outer * o_s0 + inner * o_s1 + c64 * o_s2) * cutlass.Int64(self.out_bytes),
                                    y0,
                                    self.out_dt,
                                )
                            if c1 < C:
                                c64 = cutlass.Int64(c1)
                                y1 = round_to_dtype_f32(
                                    round_to_dtype_f32(acc_o[base + 1], self.out_dt)
                                    * sigmoid_f32(round_to_dtype_f32(acc_g[base + 1], self.out_dt)),
                                    self.out_dt,
                                )
                                if cutlass.const_expr(self.has_res):
                                    y1 = y1 + ld_elem_f32(
                                        x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(self.in_bytes),
                                        self.in_dt,
                                    )
                                st_elem_f32(
                                    out_ptr + (outer * o_s0 + inner * o_s1 + c64 * o_s2) * cutlass.Int64(self.out_bytes),
                                    y1,
                                    self.out_dt,
                                )
                        if r_hi < M:
                            r64 = cutlass.Int64(r_hi)
                            outer = r64 // inner64
                            inner = r64 - outer * inner64
                            if c0 < C:
                                c64 = cutlass.Int64(c0)
                                y2 = round_to_dtype_f32(
                                    round_to_dtype_f32(acc_o[base + 2], self.out_dt)
                                    * sigmoid_f32(round_to_dtype_f32(acc_g[base + 2], self.out_dt)),
                                    self.out_dt,
                                )
                                if cutlass.const_expr(self.has_res):
                                    y2 = y2 + ld_elem_f32(
                                        x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(self.in_bytes),
                                        self.in_dt,
                                    )
                                st_elem_f32(
                                    out_ptr + (outer * o_s0 + inner * o_s1 + c64 * o_s2) * cutlass.Int64(self.out_bytes),
                                    y2,
                                    self.out_dt,
                                )
                            if c1 < C:
                                c64 = cutlass.Int64(c1)
                                y3 = round_to_dtype_f32(
                                    round_to_dtype_f32(acc_o[base + 3], self.out_dt)
                                    * sigmoid_f32(round_to_dtype_f32(acc_g[base + 3], self.out_dt)),
                                    self.out_dt,
                                )
                                if cutlass.const_expr(self.has_res):
                                    y3 = y3 + ld_elem_f32(
                                        x_ptr + (outer * x_s0 + inner * x_s1 + c64 * x_s2) * cutlass.Int64(self.in_bytes),
                                        self.in_dt,
                                    )
                                st_elem_f32(
                                    out_ptr + (outer * o_s0 + inner * o_s1 + c64 * o_s2) * cutlass.Int64(self.out_bytes),
                                    y3,
                                    self.out_dt,
                                )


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

    sc = ln_scale.float().contiguous()
    of = ln_offset.float().contiguous()
    in_dt = dtype_code(x.dtype)
    w_dt = dtype_code(glu.dtype)
    mask_dt = dtype_code(mask.dtype)
    out_dt = dtype_code(out.dtype)
    sc_dt = dtype_code(sc.dtype)
    of_dt = dtype_code(of.dtype)
    bm = _BM_32 if in_dt == DTYPE_FP32 else _BM_16
    grid_m = ceil_div(m, bm)
    stream = current_cu_stream(out.device)

    key = ("proj", in_dt, w_dt, mask_dt, out_dt, sc_dt, of_dt, bool(fast_variance), chunked)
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
        lambda: _TrimulProjectKernel(in_dt, w_dt, mask_dt, out_dt, sc_dt, of_dt, bool(fast_variance), chunked),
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
    bm = _CON_BM_32 if a_dt == DTYPE_FP32 else _CON_BM_16
    bn = _CON_BN_32 if a_dt == DTYPE_FP32 else _CON_BN_16
    num_m = ceil_div(m, bm)
    num_n = ceil_div(n, bn)
    grid_x = num_m * num_n
    stream = current_cu_stream(out.device)

    key = ("contract", a_dt, b_dt, out_dt)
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
        lambda: _TrimulContractKernel(a_dt, b_dt, out_dt),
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

    lsc = ln_scale.float().contiguous()
    lof = ln_offset.float().contiguous()
    csc = center_scale.float().contiguous()
    cof = center_offset.float().contiguous()

    in_dt = dtype_code(x.dtype)
    w_dt = dtype_code(w_out.dtype)
    out_dt = dtype_code(out.dtype)
    sc_dt = dtype_code(lsc.dtype)
    bm = _BM_32 if in_dt == DTYPE_FP32 else _BM_16
    stream = current_cu_stream(out.device)

    def _run(cij_rows: torch.Tensor, x_rows: torch.Tensor, out_rows: torch.Tensor) -> None:
        m_sub = int(cij_rows.shape[1])
        grid_m = ceil_div(m_sub, bm)
        key = ("epi", in_dt, w_dt, out_dt, sc_dt, bool(fast_variance), bool(residual), chunked)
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
            lambda: _TrimulEpilogueKernel(in_dt, w_dt, out_dt, sc_dt, bool(fast_variance), bool(residual), chunked),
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
