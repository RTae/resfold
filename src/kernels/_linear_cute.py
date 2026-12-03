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
from src.kernels._cute_common import DTYPE_FP32, ceil_div, current_cu_stream, dtype_code, get_compiled
from src.kernels._cute_dsl_primitives import (
    div_rn_f32,
    i32_as_f32,
    ld_elem_f32,
    ld_global_f32,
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

_COMPILED_LIN: dict = {}
_WARPS = 4
_THREADS = _WARPS * 32

# 16-bit MMA tile (BF16 / FP16): [64, 64, 32]
_BM_16 = 64
_BN_16 = 64
_BK_16 = 32
_STRIDE_U32_16 = 20  # 40 halves = 20 u32 words per row (0 bank conflicts for m16n8k16)
_WORDS_STATS_16 = 128  # sMean[64] + sRstd[64]
_WORDS_16 = _WORDS_STATS_16 + _BM_16 * _STRIDE_U32_16 + _BN_16 * _STRIDE_U32_16  # 2688 words (10,752 B)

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
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        self.words = _WORDS_32 if self.is_fp32 else _WORDS_16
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
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_linear_smem(self.words)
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
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream)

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
        sw_u32 = sx_u32 + (self.bm * (_SX_STRIDE_32 if self.is_fp32 else _STRIDE_U32_16)) * 4

        # Phase 1: LayerNorm statistics (mean & rstd in FP32)
        rows_per_warp = self.bm // _WARPS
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
                row_ptr = x_ptr + (outer * x_s0 + inner * x_s1) * cutlass.Int64(self.in_bytes)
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

        cute.arch.sync_threads()

        c_tiles = (C + self.bk - 1) // self.bk

        if cutlass.const_expr(self.is_fp32):
            acc = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc.fill(0.0)
            for c_blk in cutlass.range(c_tiles, unroll=1):
                c0 = c_blk * _BK_32
                for it in cutlass.range_constexpr(4):
                    flat = tidx + it * _THREADS
                    mr = flat // _BK_32
                    mk = flat % _BK_32
                    m = m0 + mr
                    c = c0 + mk
                    val = cutlass.Float32(0.0)
                    if m < M and c < C:
                        m64 = cutlass.Int64(m)
                        outer = m64 // inner64
                        inner = m64 - outer * inner64
                        vx = ld_global_f32(
                            x_ptr + (outer * x_s0 + inner * x_s1 + cutlass.Int64(c) * x_s2) * cutlass.Int64(4)
                        )
                        mean_r = ld_shared_f32(smean_u32 + mr * 4)
                        rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                        vn = (vx - mean_r) * rstd_r
                        if cutlass.const_expr(self.has_scale):
                            sc = ld_elem_f32(
                                scale_ptr + cutlass.Int64(c) * scale_s0 * cutlass.Int64(self.scale_bytes),
                                self.scale_dt,
                            )
                            vn = vn * sc
                        if cutlass.const_expr(self.has_offset):
                            of = ld_elem_f32(
                                offset_ptr + cutlass.Int64(c) * offset_s0 * cutlass.Int64(self.offset_bytes),
                                self.offset_dt,
                            )
                            vn = vn + of
                        val = vn
                    st_shared_f32(sx_u32 + (mr * _SX_STRIDE_32 + mk) * 4, val)

                for it in cutlass.range_constexpr(8):
                    flat = tidx + it * _THREADS
                    nk = flat // _BN_32
                    nc = flat % _BN_32
                    c = c0 + nk
                    n = n0 + nc
                    wv = cutlass.Float32(0.0)
                    if c < C and n < N:
                        wv = ld_elem_f32(
                            w_ptr + (cutlass.Int64(c) * w_s0 + cutlass.Int64(n) * w_s1) * cutlass.Int64(self.w_bytes),
                            self.w_dt,
                        )
                    st_shared_f32(sw_u32 + (nk * _SW_STRIDE_32 + nc) * 4, wv)

                cute.arch.sync_threads()

                warp_r = warp // 2
                warp_c = warp & 1
                tr = lane >> 3
                tc = lane & 7
                col_base = warp_c * 32 + tc * 4
                for kk in cutlass.range_constexpr(_BK_32):
                    w0_i, w1_i, w2_i, w3_i = ld_shared_v4_b32(sw_u32 + (kk * _SW_STRIDE_32 + col_base) * 4)
                    b0 = i32_as_f32(w0_i)
                    b1 = i32_as_f32(w1_i)
                    b2 = i32_as_f32(w2_i)
                    b3 = i32_as_f32(w3_i)
                    for rr in cutlass.range_constexpr(4):
                        mr = warp_r * 16 + rr * 4 + tr
                        a = ld_shared_f32(sx_u32 + (mr * _SX_STRIDE_32 + kk) * 4)
                        base = rr * 4
                        acc[base + 0] = acc[base + 0] + a * b0
                        acc[base + 1] = acc[base + 1] + a * b1
                        acc[base + 2] = acc[base + 2] + a * b2
                        acc[base + 3] = acc[base + 3] + a * b3

                cute.arch.sync_threads()

            warp_r = warp // 2
            warp_c = warp & 1
            tr = lane >> 3
            tc = lane & 7
            col_base = n0 + warp_c * 32 + tc * 4
            for rr in cutlass.range_constexpr(4):
                m = m0 + warp_r * 16 + rr * 4 + tr
                if m < M:
                    m64 = cutlass.Int64(m)
                    outer = m64 // inner64
                    inner = m64 - outer * inner64
                    row_ptr = out_ptr + (outer * o_s0 + inner * o_s1) * cutlass.Int64(self.out_bytes)
                    base = rr * 4
                    for c_off in cutlass.range_constexpr(4):
                        col = col_base + c_off
                        if col < N:
                            val = round_to_dtype_f32(acc[base + c_off], self.out_dt)
                            if cutlass.const_expr(self.has_bias):
                                bv = ld_elem_f32(
                                    bias_ptr + cutlass.Int64(col) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                    self.bias_dt,
                                )
                                val = val + bv
                            st_elem_f32(
                                row_ptr + cutlass.Int64(col) * o_s2 * cutlass.Int64(self.out_bytes),
                                val,
                                self.out_dt,
                            )
        else:
            acc = cute.make_rmem_tensor((32,), cutlass.Float32)
            acc.fill(0.0)
            for c_blk in cutlass.range(c_tiles, unroll=1):
                c0 = c_blk * _BK_16
                for it in cutlass.range_constexpr(16):
                    flat = tidx + it * _THREADS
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
                        vn = (vx - mean_r) * rstd_r
                        if cutlass.const_expr(self.has_scale):
                            sc = ld_elem_f32(
                                scale_ptr + cutlass.Int64(c) * scale_s0 * cutlass.Int64(self.scale_bytes),
                                self.scale_dt,
                            )
                            vn = vn * sc
                        if cutlass.const_expr(self.has_offset):
                            of = ld_elem_f32(
                                offset_ptr + cutlass.Int64(c) * offset_s0 * cutlass.Int64(self.offset_bytes),
                                self.offset_dt,
                            )
                            vn = vn + of
                        val = vn
                    st_shared_half_from_f32(sx_u32 + (mr * (_STRIDE_U32_16 * 2) + mk) * 2, val, self.w_dt)

                for it in cutlass.range_constexpr(16):
                    flat = tidx + it * _THREADS
                    nk = flat // _BN_16
                    nc = flat % _BN_16
                    c = c0 + nk
                    n = n0 + nc
                    wv = cutlass.Float32(0.0)
                    if c < C and n < N:
                        wv = ld_elem_f32(
                            w_ptr + (cutlass.Int64(c) * w_s0 + cutlass.Int64(n) * w_s1) * cutlass.Int64(self.w_bytes),
                            self.w_dt,
                        )
                    st_shared_half_from_f32(sw_u32 + (nc * (_STRIDE_U32_16 * 2) + nk) * 2, wv, self.w_dt)

                cute.arch.sync_threads()

                warp_r = warp // 2
                warp_c = warp & 1
                gid = lane >> 2
                tid = lane & 3
                for ks in cutlass.range_constexpr(2):
                    k_u32 = ks * 8
                    for mi in cutlass.range_constexpr(2):
                        sr0 = warp_r * 32 + mi * 16 + gid
                        sr1 = sr0 + 8
                        a0 = ld_shared_b32(sx_u32 + (sr0 * _STRIDE_U32_16 + k_u32 + tid) * 4)
                        a1 = ld_shared_b32(sx_u32 + (sr1 * _STRIDE_U32_16 + k_u32 + tid) * 4)
                        a2 = ld_shared_b32(sx_u32 + (sr0 * _STRIDE_U32_16 + k_u32 + tid + 4) * 4)
                        a3 = ld_shared_b32(sx_u32 + (sr1 * _STRIDE_U32_16 + k_u32 + tid + 4) * 4)
                        for nj in cutlass.range_constexpr(4):
                            sn = warp_c * 32 + nj * 8 + gid
                            b0 = ld_shared_b32(sw_u32 + (sn * _STRIDE_U32_16 + k_u32 + tid) * 4)
                            b1 = ld_shared_b32(sw_u32 + (sn * _STRIDE_U32_16 + k_u32 + tid + 4) * 4)
                            base = (mi * 4 + nj) * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32(
                                self.w_dt,
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                                acc[base + 0],
                                acc[base + 1],
                                acc[base + 2],
                                acc[base + 3],
                            )
                            acc[base + 0] = d0
                            acc[base + 1] = d1
                            acc[base + 2] = d2
                            acc[base + 3] = d3

                cute.arch.sync_threads()

            warp_r = warp // 2
            warp_c = warp & 1
            gid = lane >> 2
            tid = lane & 3
            for mi in cutlass.range_constexpr(2):
                r_lo = m0 + warp_r * 32 + mi * 16 + gid
                r_hi = r_lo + 8
                for nj in cutlass.range_constexpr(4):
                    c0 = n0 + warp_c * 32 + nj * 8 + 2 * tid
                    c1 = c0 + 1
                    base = (mi * 4 + nj) * 4
                    b0_val = cutlass.Float32(0.0)
                    b1_val = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.has_bias):
                        if c0 < N:
                            b0_val = ld_elem_f32(
                                bias_ptr + cutlass.Int64(c0) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                self.bias_dt,
                            )
                        if c1 < N:
                            b1_val = ld_elem_f32(
                                bias_ptr + cutlass.Int64(c1) * bias_s0 * cutlass.Int64(self.bias_bytes),
                                self.bias_dt,
                            )
                    if r_lo < M:
                        r64 = cutlass.Int64(r_lo)
                        outer = r64 // inner64
                        inner = r64 - outer * inner64
                        row_ptr = out_ptr + (outer * o_s0 + inner * o_s1) * cutlass.Int64(self.out_bytes)
                        if c0 < N:
                            y0 = round_to_dtype_f32(acc[base + 0], self.out_dt)
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                y0 + b0_val,
                                self.out_dt,
                            )
                        if c1 < N:
                            y1 = round_to_dtype_f32(acc[base + 1], self.out_dt)
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                y1 + b1_val,
                                self.out_dt,
                            )
                    if r_hi < M:
                        r64 = cutlass.Int64(r_hi)
                        outer = r64 // inner64
                        inner = r64 - outer * inner64
                        row_ptr = out_ptr + (outer * o_s0 + inner * o_s1) * cutlass.Int64(self.out_bytes)
                        if c0 < N:
                            y2 = round_to_dtype_f32(acc[base + 2], self.out_dt)
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_bytes),
                                y2 + b0_val,
                                self.out_dt,
                            )
                        if c1 < N:
                            y3 = round_to_dtype_f32(acc[base + 3], self.out_dt)
                            st_elem_f32(
                                row_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_bytes),
                                y3 + b1_val,
                                self.out_dt,
                            )


class _GatedProjectionKernel:
    """``out = (o * sigmoid(gate)) @ weight + residual`` (2D inputs ``o``/``gate``, 3D ``residual``/``out``)."""

    def __init__(self, in_dt: int, g_dt: int, w_dt: int, res_dt: int, out_dt: int, has_gate: bool, has_residual: bool):
        self.in_dt = int(in_dt)
        self.g_dt = int(g_dt)
        self.w_dt = int(w_dt)
        self.res_dt = int(res_dt)
        self.out_dt = int(out_dt)
        self.has_gate = bool(has_gate)
        self.has_residual = bool(has_residual)
        self.is_fp32 = self.in_dt == DTYPE_FP32
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.bk = _BK_32 if self.is_fp32 else _BK_16
        self.words = _WORDS_32 if self.is_fp32 else _WORDS_16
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
        self.kernel(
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
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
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
        sw_u32 = smem_u32 + (self.bm * (_SX_STRIDE_32 if self.is_fp32 else _STRIDE_U32_16)) * 4

        k_tiles = (K + self.bk - 1) // self.bk

        if cutlass.const_expr(self.is_fp32):
            acc = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc.fill(0.0)
            for k_blk in cutlass.range(k_tiles, unroll=1):
                k0 = k_blk * _BK_32
                for it in cutlass.range_constexpr(4):
                    flat = tidx + it * _THREADS
                    mr = flat // _BK_32
                    mk = flat % _BK_32
                    m = m0 + mr
                    k = k0 + mk
                    val = cutlass.Float32(0.0)
                    if m < M and k < K:
                        m64 = cutlass.Int64(m)
                        k64 = cutlass.Int64(k)
                        vo = ld_global_f32(o_ptr + (m64 * o_s0 + k64 * o_s1) * cutlass.Int64(4))
                        if cutlass.const_expr(self.has_gate):
                            vg = ld_elem_f32(
                                gate_ptr + (m64 * g_s0 + k64 * g_s1) * cutlass.Int64(self.g_bytes),
                                self.g_dt,
                            )
                            s = round_to_dtype_f32(sigmoid_f32(vg), self.in_dt)
                            vo = round_to_dtype_f32(vo * s, self.in_dt)
                        val = vo
                    st_shared_f32(sx_u32 + (mr * _SX_STRIDE_32 + mk) * 4, val)

                for it in cutlass.range_constexpr(8):
                    flat = tidx + it * _THREADS
                    nk = flat // _BN_32
                    nc = flat % _BN_32
                    k = k0 + nk
                    n = n0 + nc
                    wv = cutlass.Float32(0.0)
                    if k < K and n < N:
                        wv = ld_elem_f32(
                            w_ptr + (cutlass.Int64(k) * w_s0 + cutlass.Int64(n) * w_s1) * cutlass.Int64(self.w_bytes),
                            self.w_dt,
                        )
                    st_shared_f32(sw_u32 + (nk * _SW_STRIDE_32 + nc) * 4, wv)

                cute.arch.sync_threads()

                warp_r = warp // 2
                warp_c = warp & 1
                tr = lane >> 3
                tc = lane & 7
                col_base = warp_c * 32 + tc * 4
                for kk in cutlass.range_constexpr(_BK_32):
                    w0_i, w1_i, w2_i, w3_i = ld_shared_v4_b32(sw_u32 + (kk * _SW_STRIDE_32 + col_base) * 4)
                    b0 = i32_as_f32(w0_i)
                    b1 = i32_as_f32(w1_i)
                    b2 = i32_as_f32(w2_i)
                    b3 = i32_as_f32(w3_i)
                    for rr in cutlass.range_constexpr(4):
                        mr = warp_r * 16 + rr * 4 + tr
                        a = ld_shared_f32(sx_u32 + (mr * _SX_STRIDE_32 + kk) * 4)
                        base = rr * 4
                        acc[base + 0] = acc[base + 0] + a * b0
                        acc[base + 1] = acc[base + 1] + a * b1
                        acc[base + 2] = acc[base + 2] + a * b2
                        acc[base + 3] = acc[base + 3] + a * b3

                cute.arch.sync_threads()

            warp_r = warp // 2
            warp_c = warp & 1
            tr = lane >> 3
            tc = lane & 7
            col_base = n0 + warp_c * 32 + tc * 4
            for rr in cutlass.range_constexpr(4):
                m = m0 + warp_r * 16 + rr * 4 + tr
                if m < M:
                    m64 = cutlass.Int64(m)
                    outer = m64 // inner64
                    inner = m64 - outer * inner64
                    row_out = out_ptr + (outer * out_s0 + inner * out_s1) * cutlass.Int64(self.out_bytes)
                    row_res = res_ptr + (outer * r_s0 + inner * r_s1) * cutlass.Int64(self.res_bytes)
                    base = rr * 4
                    for c_off in cutlass.range_constexpr(4):
                        col = col_base + c_off
                        if col < N:
                            y = round_to_dtype_f32(acc[base + c_off], self.out_dt)
                            if cutlass.const_expr(self.has_residual):
                                rv = ld_elem_f32(
                                    row_res + cutlass.Int64(col) * r_s2 * cutlass.Int64(self.res_bytes),
                                    self.res_dt,
                                )
                                y = rv + y
                            st_elem_f32(
                                row_out + cutlass.Int64(col) * out_s2 * cutlass.Int64(self.out_bytes),
                                y,
                                self.out_dt,
                            )
        else:
            acc = cute.make_rmem_tensor((32,), cutlass.Float32)
            acc.fill(0.0)
            for k_blk in cutlass.range(k_tiles, unroll=1):
                k0 = k_blk * _BK_16
                for it in cutlass.range_constexpr(16):
                    flat = tidx + it * _THREADS
                    mr = flat // _BK_16
                    mk = flat % _BK_16
                    m = m0 + mr
                    k = k0 + mk
                    val = cutlass.Float32(0.0)
                    if m < M and k < K:
                        m64 = cutlass.Int64(m)
                        k64 = cutlass.Int64(k)
                        vo = ld_elem_f32(
                            o_ptr + (m64 * o_s0 + k64 * o_s1) * cutlass.Int64(self.in_bytes),
                            self.in_dt,
                        )
                        if cutlass.const_expr(self.has_gate):
                            vg = ld_elem_f32(
                                gate_ptr + (m64 * g_s0 + k64 * g_s1) * cutlass.Int64(self.g_bytes),
                                self.g_dt,
                            )
                            s = round_to_dtype_f32(sigmoid_f32(vg), self.in_dt)
                            vo = round_to_dtype_f32(vo * s, self.in_dt)
                        val = vo
                    st_shared_half_from_f32(sx_u32 + (mr * (_STRIDE_U32_16 * 2) + mk) * 2, val, self.w_dt)

                for it in cutlass.range_constexpr(16):
                    flat = tidx + it * _THREADS
                    nk = flat // _BN_16
                    nc = flat % _BN_16
                    k = k0 + nk
                    n = n0 + nc
                    wv = cutlass.Float32(0.0)
                    if k < K and n < N:
                        wv = ld_elem_f32(
                            w_ptr + (cutlass.Int64(k) * w_s0 + cutlass.Int64(n) * w_s1) * cutlass.Int64(self.w_bytes),
                            self.w_dt,
                        )
                    st_shared_half_from_f32(sw_u32 + (nc * (_STRIDE_U32_16 * 2) + nk) * 2, wv, self.w_dt)

                cute.arch.sync_threads()

                warp_r = warp // 2
                warp_c = warp & 1
                gid = lane >> 2
                tid = lane & 3
                for ks in cutlass.range_constexpr(2):
                    k_u32 = ks * 8
                    for mi in cutlass.range_constexpr(2):
                        sr0 = warp_r * 32 + mi * 16 + gid
                        sr1 = sr0 + 8
                        a0 = ld_shared_b32(sx_u32 + (sr0 * _STRIDE_U32_16 + k_u32 + tid) * 4)
                        a1 = ld_shared_b32(sx_u32 + (sr1 * _STRIDE_U32_16 + k_u32 + tid) * 4)
                        a2 = ld_shared_b32(sx_u32 + (sr0 * _STRIDE_U32_16 + k_u32 + tid + 4) * 4)
                        a3 = ld_shared_b32(sx_u32 + (sr1 * _STRIDE_U32_16 + k_u32 + tid + 4) * 4)
                        for nj in cutlass.range_constexpr(4):
                            sn = warp_c * 32 + nj * 8 + gid
                            b0 = ld_shared_b32(sw_u32 + (sn * _STRIDE_U32_16 + k_u32 + tid) * 4)
                            b1 = ld_shared_b32(sw_u32 + (sn * _STRIDE_U32_16 + k_u32 + tid + 4) * 4)
                            base = (mi * 4 + nj) * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32(
                                self.w_dt,
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                                acc[base + 0],
                                acc[base + 1],
                                acc[base + 2],
                                acc[base + 3],
                            )
                            acc[base + 0] = d0
                            acc[base + 1] = d1
                            acc[base + 2] = d2
                            acc[base + 3] = d3

                cute.arch.sync_threads()

            warp_r = warp // 2
            warp_c = warp & 1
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
                        r64 = cutlass.Int64(r_lo)
                        outer = r64 // inner64
                        inner = r64 - outer * inner64
                        row_out = out_ptr + (outer * out_s0 + inner * out_s1) * cutlass.Int64(self.out_bytes)
                        row_res = res_ptr + (outer * r_s0 + inner * r_s1) * cutlass.Int64(self.res_bytes)
                        if c0 < N:
                            v0 = round_to_dtype_f32(acc[base + 0], self.out_dt)
                            if cutlass.const_expr(self.has_residual):
                                v0 = v0 + ld_elem_f32(
                                    row_res + cutlass.Int64(c0) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c0) * out_s2 * cutlass.Int64(self.out_bytes), v0, self.out_dt)
                        if c1 < N:
                            v1 = round_to_dtype_f32(acc[base + 1], self.out_dt)
                            if cutlass.const_expr(self.has_residual):
                                v1 = v1 + ld_elem_f32(
                                    row_res + cutlass.Int64(c1) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c1) * out_s2 * cutlass.Int64(self.out_bytes), v1, self.out_dt)
                    if r_hi < M:
                        r64 = cutlass.Int64(r_hi)
                        outer = r64 // inner64
                        inner = r64 - outer * inner64
                        row_out = out_ptr + (outer * out_s0 + inner * out_s1) * cutlass.Int64(self.out_bytes)
                        row_res = res_ptr + (outer * r_s0 + inner * r_s1) * cutlass.Int64(self.res_bytes)
                        if c0 < N:
                            v2 = round_to_dtype_f32(acc[base + 2], self.out_dt)
                            if cutlass.const_expr(self.has_residual):
                                v2 = v2 + ld_elem_f32(
                                    row_res + cutlass.Int64(c0) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c0) * out_s2 * cutlass.Int64(self.out_bytes), v2, self.out_dt)
                        if c1 < N:
                            v3 = round_to_dtype_f32(acc[base + 3], self.out_dt)
                            if cutlass.const_expr(self.has_residual):
                                v3 = v3 + ld_elem_f32(
                                    row_res + cutlass.Int64(c1) * r_s2 * cutlass.Int64(self.res_bytes), self.res_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c1) * out_s2 * cutlass.Int64(self.out_bytes), v3, self.out_dt)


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

    bm = _BM_32 if in_dt == DTYPE_FP32 else _BM_16
    bn = _BN_32 if in_dt == DTYPE_FP32 else _BN_16
    grid_m = ceil_div(m, bm)
    grid_n = ceil_div(n_out, bn)
    grid_x = grid_m * grid_n
    stream = current_cu_stream(out.device)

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
    )
    sc_ptr = cutlass.Int64(scale.data_ptr()) if has_scale else cutlass.Int64(0)
    sc_s0 = cutlass.Int64(scale.stride(0)) if has_scale else cutlass.Int64(0)
    of_ptr = cutlass.Int64(offset.data_ptr()) if has_offset else cutlass.Int64(0)
    of_s0 = cutlass.Int64(offset.stride(0)) if has_offset else cutlass.Int64(0)
    bi_ptr = cutlass.Int64(bias.data_ptr()) if has_bias else cutlass.Int64(0)
    bi_s0 = cutlass.Int64(bias.stride(0)) if has_bias else cutlass.Int64(0)

    args = (
        cutlass.Int64(x.data_ptr()),
        sc_ptr,
        of_ptr,
        cutlass.Int64(weight.data_ptr()),
        bi_ptr,
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(m),
        cutlass.Int32(b),
        cutlass.Int32(c),
        cutlass.Int32(n_out),
        cutlass.Float32(float(eps)),
        cutlass.Int64(x.stride(0)),
        cutlass.Int64(x.stride(1)),
        cutlass.Int64(x.stride(2)),
        sc_s0,
        of_s0,
        cutlass.Int64(weight.stride(0)),
        cutlass.Int64(weight.stride(1)),
        bi_s0,
        cutlass.Int64(out.stride(0)),
        cutlass.Int64(out.stride(1)),
        cutlass.Int64(out.stride(2)),
        cutlass.Int32(grid_n),
        cutlass.Int32(grid_x),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_LIN,
        key,
        lambda: _LnLinearKernel(
            in_dt, w_dt, out_dt, scale_dt, offset_dt, bias_dt, has_scale, has_offset, has_bias, bool(fast_variance)
        ),
        *args,
    )
    compiled(*args)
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
        g_ptr = cutlass.Int64(gate.data_ptr())
        g_s0, g_s1 = int(gate.stride(0)), int(gate.stride(1))
    else:
        g_ptr = cutlass.Int64(0)
        g_s0 = g_s1 = 0

    if has_residual:
        r_ptr = cutlass.Int64(residual.data_ptr())
        r_s0, r_s1, r_s2 = int(residual.stride(0)), int(residual.stride(1)), int(residual.stride(2))
    else:
        r_ptr = cutlass.Int64(0)
        r_s0 = r_s1 = r_s2 = 0

    bm = _BM_32 if in_dt == DTYPE_FP32 else _BM_16
    bn = _BN_32 if in_dt == DTYPE_FP32 else _BN_16
    grid_m = ceil_div(m, bm)
    grid_n = ceil_div(n_out, bn)
    grid_x = grid_m * grid_n
    stream = current_cu_stream(out.device)

    key = ("gated_proj", in_dt, g_dt, w_dt, res_dt, out_dt, has_gate, has_residual)
    args = (
        cutlass.Int64(o.data_ptr()),
        g_ptr,
        cutlass.Int64(weight.data_ptr()),
        r_ptr,
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(m),
        cutlass.Int32(b),
        cutlass.Int32(k),
        cutlass.Int32(n_out),
        cutlass.Int64(o.stride(0)),
        cutlass.Int64(o.stride(1)),
        cutlass.Int64(g_s0),
        cutlass.Int64(g_s1),
        cutlass.Int64(weight.stride(0)),
        cutlass.Int64(weight.stride(1)),
        cutlass.Int64(r_s0),
        cutlass.Int64(r_s1),
        cutlass.Int64(r_s2),
        cutlass.Int64(out.stride(0)),
        cutlass.Int64(out.stride(1)),
        cutlass.Int64(out.stride(2)),
        cutlass.Int32(grid_n),
        cutlass.Int32(grid_x),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_LIN,
        key,
        lambda: _GatedProjectionKernel(in_dt, g_dt, w_dt, res_dt, out_dt, has_gate, has_residual),
        *args,
    )
    compiled(*args)
    return out
