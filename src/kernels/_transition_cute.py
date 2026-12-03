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
    silu_f32,
    smem_ptr_u32,
    sqrt_rn_f32,
    st_elem_f32,
    st_shared_f32,
    st_shared_half_from_f32,
    warp_sum_f32,
)

_COMPILED_TRANS: dict = {}

# 16-bit config: 8 warps = 256 threads
_WARPS_16 = 8
_THREADS_16 = _WARPS_16 * 32
_BM_16 = 64
_BI_16 = 32
_BK_16 = 32
_BN_16 = 128
_S_H_STRIDE_16 = 20  # 40 halves = 20 u32 words per row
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
# 16-bit cache_x=True: 128 stats + 64*(256+8)/2=8448 (sX_cache) + 2*(32*20)=1280 (sW1) + 64*20=1280 (sH) + 128*20=2560 (sW2)
# Reuse sW1 / (sH + sW2): union size max(1280, 2560) + 1280 = 3840 -> total 12416 words (49,664 B)
_WORDS_16_CACHED = 128 + _BM_16 * ((_C_CACHE_MAX + 8) // 2) + _BM_16 * _S_H_STRIDE_16 + _BN_16 * _S_H_STRIDE_16
# 16-bit stream: 128 + 64*20 + 2*(32*20) + 64*20 + 128*20 = 6528 words (26,112 B)
_WORDS_16_STREAM = 128 + _BM_16 * _S_H_STRIDE_16 + 2 * (_BI_16 * _S_H_STRIDE_16) + _BM_16 * _S_H_STRIDE_16 + _BN_16 * _S_H_STRIDE_16
# FP32: 64 + 32*20 + 2*(16*36) + 32*36 + 32*68 = 5184 words (20,736 B)
_WORDS_32 = 64 + _BM_32 * _SX_STRIDE_32 + 2 * (_BK_32 * _SW1_STRIDE_32) + _BM_32 * _SH_STRIDE_32 + _BI_32 * _SW2_STRIDE_32


def _make_trans_smem(words: int):
    @cute.struct
    class _TransSmem:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, words], 128]

    return _TransSmem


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
        cache_x: bool,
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
        self.cache_x = bool(cache_x) and (not self.is_fp32)
        self.bm = _BM_32 if self.is_fp32 else _BM_16
        self.bn = _BN_32 if self.is_fp32 else _BN_16
        self.threads = _THREADS_32 if self.is_fp32 else _THREADS_16
        self.warps = _WARPS_32 if self.is_fp32 else _WARPS_16
        if self.is_fp32:
            self.words = _WORDS_32
        elif self.cache_x:
            self.words = _WORDS_16_CACHED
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
        self.kernel(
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
    def kernel(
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

        # Compute LayerNorm statistics for this block's rows
        rows_per_warp = self.bm // self.warps
        inv_c = div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(C))
        c_iters = (C + 31) // 32
        for rr in cutlass.range_constexpr(rows_per_warp):
            mr = warp * rows_per_warp + rr
            m = m0 + mr
            mean_val = cutlass.Float32(0.0)
            rstd_val = cutlass.Float32(0.0)
            if m < M:
                row_ptr = x_ptr + cutlass.Int64(m) * x_s0 * cutlass.Int64(self.in_bytes)
                sum_x = cutlass.Float32(0.0)
                sum_xx = cutlass.Float32(0.0)
                for ct in cutlass.range(c_iters, unroll=1):
                    c = ct * 32 + lane
                    if c < C:
                        v = ld_elem_f32(row_ptr + cutlass.Int64(c) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt)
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
                                row_ptr + cutlass.Int64(c) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                            )
                            d = v - mean_val
                            sum_sq = sum_sq + d * d
                    var = warp_sum_f32(sum_sq) * inv_c
                rstd_val = div_rn_f32(cutlass.Float32(1.0), sqrt_rn_f32(var + eps))
            if lane == 0:
                st_shared_f32(smean_u32 + mr * 4, mean_val)
                st_shared_f32(srstd_u32 + mr * 4, rstd_val)

        cute.arch.sync_threads()

        i_tiles = (inter_dim + 31) // 32

        if cutlass.const_expr(self.is_fp32):
            sx_u32 = rest_u32
            sw1g_u32 = sx_u32 + (_BM_32 * _SX_STRIDE_32) * 4
            sw1u_u32 = sw1g_u32 + (_BK_32 * _SW1_STRIDE_32) * 4
            sh_u32 = sw1u_u32 + (_BK_32 * _SW1_STRIDE_32) * 4
            sw2_u32 = sh_u32 + (_BM_32 * _SH_STRIDE_32) * 4

            acc_out = cute.make_rmem_tensor((16,), cutlass.Float32)
            acc_out.fill(0.0)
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
                    for it in cutlass.range_constexpr(4):
                        flat = tidx + it * _THREADS_32
                        mr = flat // _BK_32
                        mk = flat % _BK_32
                        m = m0 + mr
                        c = c0 + mk
                        val = cutlass.Float32(0.0)
                        if m < M and c < C:
                            vx = ld_elem_f32(
                                x_ptr + (cutlass.Int64(m) * x_s0 + cutlass.Int64(c) * x_s1) * cutlass.Int64(4),
                                self.in_dt,
                            )
                            mean_r = ld_shared_f32(smean_u32 + mr * 4)
                            rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                            vn = (vx - mean_r) * rstd_r
                            if cutlass.const_expr(self.has_scale):
                                vn = vn * ld_elem_f32(
                                    scale_ptr + cutlass.Int64(c) * sc_s0 * cutlass.Int64(self.scale_bytes),
                                    self.scale_dt,
                                )
                            if cutlass.const_expr(self.has_offset):
                                vn = vn + ld_elem_f32(
                                    offset_ptr + cutlass.Int64(c) * of_s0 * cutlass.Int64(self.offset_bytes),
                                    self.offset_dt,
                                )
                            val = vn
                        st_shared_f32(sx_u32 + (mr * _SX_STRIDE_32 + mk) * 4, val)

                    # Load [16, 32] W1 gate & up -> sW1g, sW1u
                    for it in cutlass.range_constexpr(4):
                        flat = tidx + it * _THREADS_32
                        ck = flat // _BI_32
                        ci = flat % _BI_32
                        c = c0 + ck
                        ii = i0 + ci
                        vg = cutlass.Float32(0.0)
                        vu = cutlass.Float32(0.0)
                        if c < C and ii < inter_dim:
                            base_w1 = w1_ptr + (cutlass.Int64(c) * w1_s0 + cutlass.Int64(ii) * w1_s2) * cutlass.Int64(
                                self.w1_bytes
                            )
                            vg = ld_elem_f32(base_w1, self.w1_dt)
                            vu = ld_elem_f32(base_w1 + w1_s1 * cutlass.Int64(self.w1_bytes), self.w1_dt)
                        st_shared_f32(sw1g_u32 + (ck * _SW1_STRIDE_32 + ci) * 4, vg)
                        st_shared_f32(sw1u_u32 + (ck * _SW1_STRIDE_32 + ci) * 4, vu)

                    cute.arch.sync_threads()

                    # 4 warps = 2x2 over [32, 32], each warp handles [16, 16]: tr=lane>>2 (0..7), tc=lane&3 (0..3)
                    warp_r = warp // 2
                    warp_i = warp & 1
                    tr = lane >> 2
                    tc = lane & 3
                    col_base = warp_i * 16 + tc * 4
                    r_lo = warp_r * 16 + tr
                    r_hi = r_lo + 8
                    for kk in cutlass.range_constexpr(_BK_32):
                        a_lo = ld_shared_f32(sx_u32 + (r_lo * _SX_STRIDE_32 + kk) * 4)
                        a_hi = ld_shared_f32(sx_u32 + (r_hi * _SX_STRIDE_32 + kk) * 4)
                        g0, g1, g2, g3 = ld_shared_v4_b32(sw1g_u32 + (kk * _SW1_STRIDE_32 + col_base) * 4)
                        u0, u1, u2, u3 = ld_shared_v4_b32(sw1u_u32 + (kk * _SW1_STRIDE_32 + col_base) * 4)
                        gf0, gf1, gf2, gf3 = i32_as_f32(g0), i32_as_f32(g1), i32_as_f32(g2), i32_as_f32(g3)
                        uf0, uf1, uf2, uf3 = i32_as_f32(u0), i32_as_f32(u1), i32_as_f32(u2), i32_as_f32(u3)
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
                warp_r = warp // 2
                warp_i = warp & 1
                tr = lane >> 2
                tc = lane & 3
                col_base = warp_i * 16 + tc * 4
                r_lo = warp_r * 16 + tr
                r_hi = r_lo + 8
                for q in cutlass.range_constexpr(4):
                    col = i0 + col_base + q
                    g_lo = round_to_dtype_f32(acc_g[q], self.in_dt)
                    u_lo = round_to_dtype_f32(acc_u[q], self.in_dt)
                    act_lo = silu_f32(g_lo) if cutlass.const_expr(self.swish) else sigmoid_f32(g_lo)
                    h_lo = (act_lo * u_lo) if col < inter_dim else cutlass.Float32(0.0)
                    st_shared_f32(sh_u32 + (r_lo * _SH_STRIDE_32 + col_base + q) * 4, h_lo)
                    g_hi = round_to_dtype_f32(acc_g[4 + q], self.in_dt)
                    u_hi = round_to_dtype_f32(acc_u[4 + q], self.in_dt)
                    act_hi = silu_f32(g_hi) if cutlass.const_expr(self.swish) else sigmoid_f32(g_hi)
                    h_hi = (act_hi * u_hi) if col < inter_dim else cutlass.Float32(0.0)
                    st_shared_f32(sh_u32 + (r_hi * _SH_STRIDE_32 + col_base + q) * 4, h_hi)

                # Load W2[32, 64] -> sW2
                for it in cutlass.range_constexpr(16):  # 32 * 64 = 2048 elems -> 16/thread
                    flat = tidx + it * _THREADS_32
                    ki = flat // _BN_32
                    nc = flat % _BN_32
                    ii = i0 + ki
                    n = n0 + nc
                    vw2 = cutlass.Float32(0.0)
                    if ii < inter_dim and n < C:
                        vw2 = ld_elem_f32(
                            w2_ptr + (cutlass.Int64(ii) * w2_s0 + cutlass.Int64(n) * w2_s1) * cutlass.Int64(self.w2_bytes),
                            self.w2_dt,
                        )
                    st_shared_f32(sw2_u32 + (ki * _SW2_STRIDE_32 + nc) * 4, vw2)

                cute.arch.sync_threads()

                # Multiply sH[32, 32] @ sW2[32, 64] -> acc_out[16] (2x2 warps, 4x4 per thread)
                warp_c = warp & 1
                tr2 = lane >> 3
                tc2 = lane & 7
                cb2 = warp_c * 32 + tc2 * 4
                for kk in cutlass.range_constexpr(_BI_32):
                    w0_i, w1_i, w2_i, w3_i = ld_shared_v4_b32(sw2_u32 + (kk * _SW2_STRIDE_32 + cb2) * 4)
                    b0, b1, b2, b3 = i32_as_f32(w0_i), i32_as_f32(w1_i), i32_as_f32(w2_i), i32_as_f32(w3_i)
                    for rr in cutlass.range_constexpr(4):
                        mr = warp_r * 16 + rr * 4 + tr2
                        a = ld_shared_f32(sh_u32 + (mr * _SH_STRIDE_32 + kk) * 4)
                        base = rr * 4
                        acc_out[base + 0] = acc_out[base + 0] + a * b0
                        acc_out[base + 1] = acc_out[base + 1] + a * b1
                        acc_out[base + 2] = acc_out[base + 2] + a * b2
                        acc_out[base + 3] = acc_out[base + 3] + a * b3

                cute.arch.sync_threads()

            # Epilogue FP32
            warp_r = warp // 2
            warp_c = warp & 1
            tr2 = lane >> 3
            tc2 = lane & 7
            col_base = n0 + warp_c * 32 + tc2 * 4
            for rr in cutlass.range_constexpr(4):
                m = m0 + warp_r * 16 + rr * 4 + tr2
                if m < M:
                    row_out = out_ptr + cutlass.Int64(m) * o_s0 * cutlass.Int64(self.out_bytes)
                    row_x = x_ptr + cutlass.Int64(m) * x_s0 * cutlass.Int64(self.in_bytes)
                    base = rr * 4
                    for c_off in cutlass.range_constexpr(4):
                        col = col_base + c_off
                        if col < C:
                            val = round_to_dtype_f32(acc_out[base + c_off], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                val = val + ld_elem_f32(
                                    row_x + cutlass.Int64(col) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(
                                row_out + cutlass.Int64(col) * o_s1 * cutlass.Int64(self.out_bytes),
                                val,
                                self.out_dt,
                            )
        else:
            # 16-bit BF16 / FP16 with 8 warps = 256 threads
            acc_out = cute.make_rmem_tensor((32,), cutlass.Float32)
            acc_out.fill(0.0)

            sx_cache_stride_u32 = (_C_CACHE_MAX + 8) // 2  # 132 u32 words per row
            if cutlass.const_expr(self.cache_x):
                sx_base_u32 = rest_u32
                after_x_u32 = sx_base_u32 + (_BM_16 * sx_cache_stride_u32) * 4
                sh_u32 = after_x_u32
                sw2_u32 = sh_u32 + (_BM_16 * _S_H_STRIDE_16) * 4
                sw1g_u32 = sw2_u32  # disjoint phase
                sw1u_u32 = sw1g_u32 + (_BI_16 * _S_H_STRIDE_16) * 4
                # Pre-normalize entire [64, C] row block into SMEM once
                c_steps = (C + _THREADS_16 - 1) // _THREADS_16
                for mr in cutlass.range_constexpr(_BM_16):
                    m = m0 + mr
                    mean_r = ld_shared_f32(smean_u32 + mr * 4)
                    rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                    for ct in cutlass.range(c_steps, unroll=1):
                        c = ct * _THREADS_16 + tidx
                        if c < _C_CACHE_MAX:
                            val = cutlass.Float32(0.0)
                            if m < M and c < C:
                                vx = ld_elem_f32(
                                    x_ptr + (cutlass.Int64(m) * x_s0 + cutlass.Int64(c) * x_s1) * cutlass.Int64(self.in_bytes),
                                    self.in_dt,
                                )
                                vn = (vx - mean_r) * rstd_r
                                if cutlass.const_expr(self.has_scale):
                                    vn = vn * ld_elem_f32(
                                        scale_ptr + cutlass.Int64(c) * sc_s0 * cutlass.Int64(self.scale_bytes),
                                        self.scale_dt,
                                    )
                                if cutlass.const_expr(self.has_offset):
                                    vn = vn + ld_elem_f32(
                                        offset_ptr + cutlass.Int64(c) * of_s0 * cutlass.Int64(self.offset_bytes),
                                        self.offset_dt,
                                    )
                                val = vn
                            st_shared_half_from_f32(sx_base_u32 + (mr * (sx_cache_stride_u32 * 2) + c) * 2, val, self.in_dt)
                cute.arch.sync_threads()
            else:
                sx_base_u32 = rest_u32
                sw1g_u32 = sx_base_u32 + (_BM_16 * _S_H_STRIDE_16) * 4
                sw1u_u32 = sw1g_u32 + (_BI_16 * _S_H_STRIDE_16) * 4
                sh_u32 = sw1u_u32 + (_BI_16 * _S_H_STRIDE_16) * 4
                sw2_u32 = sh_u32 + (_BM_16 * _S_H_STRIDE_16) * 4

            c_tiles = (C + _BK_16 - 1) // _BK_16

            for i_blk in cutlass.range(i_tiles, unroll=1):
                i0 = i_blk * _BI_16
                acc_g = cute.make_rmem_tensor((8,), cutlass.Float32)
                acc_u = cute.make_rmem_tensor((8,), cutlass.Float32)
                acc_g.fill(0.0)
                acc_u.fill(0.0)

                for c_blk in cutlass.range(c_tiles, unroll=1):
                    c0 = c_blk * _BK_16
                    if cutlass.const_expr(not self.cache_x):
                        # Load & normalize [64, 32] X -> sx_base_u32 (8 elements per thread across 256 threads)
                        for it in cutlass.range_constexpr(8):
                            flat = tidx + it * _THREADS_16
                            mr = flat // _BK_16
                            mk = flat % _BK_16
                            m = m0 + mr
                            c = c0 + mk
                            val = cutlass.Float32(0.0)
                            if m < M and c < C:
                                vx = ld_elem_f32(
                                    x_ptr + (cutlass.Int64(m) * x_s0 + cutlass.Int64(c) * x_s1) * cutlass.Int64(self.in_bytes),
                                    self.in_dt,
                                )
                                mean_r = ld_shared_f32(smean_u32 + mr * 4)
                                rstd_r = ld_shared_f32(srstd_u32 + mr * 4)
                                vn = (vx - mean_r) * rstd_r
                                if cutlass.const_expr(self.has_scale):
                                    vn = vn * ld_elem_f32(
                                        scale_ptr + cutlass.Int64(c) * sc_s0 * cutlass.Int64(self.scale_bytes),
                                        self.scale_dt,
                                    )
                                if cutlass.const_expr(self.has_offset):
                                    vn = vn + ld_elem_f32(
                                        offset_ptr + cutlass.Int64(c) * of_s0 * cutlass.Int64(self.offset_bytes),
                                        self.offset_dt,
                                    )
                                val = vn
                            st_shared_half_from_f32(sx_base_u32 + (mr * (_S_H_STRIDE_16 * 2) + mk) * 2, val, self.in_dt)

                    # Load W1[32, 32] gate & up -> transposed [32, 32] in sW1g, sW1u (4 elems per thread)
                    for it in cutlass.range_constexpr(4):
                        flat = tidx + it * _THREADS_16
                        ck = flat // _BI_16
                        ci = flat % _BI_16
                        c = c0 + ck
                        ii = i0 + ci
                        vg = cutlass.Float32(0.0)
                        vu = cutlass.Float32(0.0)
                        if c < C and ii < inter_dim:
                            base_w1 = w1_ptr + (cutlass.Int64(c) * w1_s0 + cutlass.Int64(ii) * w1_s2) * cutlass.Int64(
                                self.w1_bytes
                            )
                            vg = ld_elem_f32(base_w1, self.w1_dt)
                            vu = ld_elem_f32(base_w1 + w1_s1 * cutlass.Int64(self.w1_bytes), self.w1_dt)
                        st_shared_half_from_f32(sw1g_u32 + (ci * (_S_H_STRIDE_16 * 2) + ck) * 2, vg, self.in_dt)
                        st_shared_half_from_f32(sw1u_u32 + (ci * (_S_H_STRIDE_16 * 2) + ck) * 2, vu, self.in_dt)

                    cute.arch.sync_threads()

                    # 8 warps arranged 4 x 2 over [64, 32]: warp_r1 = warp // 2 (16 rows), warp_i1 = warp & 1 (16 cols = 2 x n8)
                    warp_r1 = warp // 2
                    warp_i1 = warp & 1
                    gid = lane >> 2
                    tid = lane & 3
                    sx_stride_u32 = sx_cache_stride_u32 if cutlass.const_expr(self.cache_x) else _S_H_STRIDE_16
                    c_u32_base = (c0 // 2) if cutlass.const_expr(self.cache_x) else cutlass.Int32(0)
                    for ks in cutlass.range_constexpr(2):
                        k_u32 = ks * 8
                        sr0 = warp_r1 * 16 + gid
                        sr1 = sr0 + 8
                        a0 = ld_shared_b32(sx_base_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                        a1 = ld_shared_b32(sx_base_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid) * 4)
                        a2 = ld_shared_b32(sx_base_u32 + (sr0 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                        a3 = ld_shared_b32(sx_base_u32 + (sr1 * sx_stride_u32 + c_u32_base + k_u32 + tid + 4) * 4)
                        for nj in cutlass.range_constexpr(2):
                            sn = warp_i1 * 16 + nj * 8 + gid
                            g0 = ld_shared_b32(sw1g_u32 + (sn * _S_H_STRIDE_16 + k_u32 + tid) * 4)
                            g1 = ld_shared_b32(sw1g_u32 + (sn * _S_H_STRIDE_16 + k_u32 + tid + 4) * 4)
                            u0 = ld_shared_b32(sw1u_u32 + (sn * _S_H_STRIDE_16 + k_u32 + tid) * 4)
                            u1 = ld_shared_b32(sw1u_u32 + (sn * _S_H_STRIDE_16 + k_u32 + tid + 4) * 4)
                            base = nj * 4
                            dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(
                                self.in_dt,
                                a0,
                                a1,
                                a2,
                                a3,
                                g0,
                                g1,
                                acc_g[base + 0],
                                acc_g[base + 1],
                                acc_g[base + 2],
                                acc_g[base + 3],
                            )
                            du0, du1, du2, du3 = mma_m16n8k16_f32(
                                self.in_dt,
                                a0,
                                a1,
                                a2,
                                a3,
                                u0,
                                u1,
                                acc_u[base + 0],
                                acc_u[base + 1],
                                acc_u[base + 2],
                                acc_u[base + 3],
                            )
                            acc_g[base + 0] = dg0
                            acc_g[base + 1] = dg1
                            acc_g[base + 2] = dg2
                            acc_g[base + 3] = dg3
                            acc_u[base + 0] = du0
                            acc_u[base + 1] = du1
                            acc_u[base + 2] = du2
                            acc_u[base + 3] = du3

                    cute.arch.sync_threads()

                # Write activated sH[64, 32] in 16-bit (masking out ii >= I with zero padding)
                warp_r1 = warp // 2
                warp_i1 = warp & 1
                gid = lane >> 2
                tid = lane & 3
                r_lo_loc = warp_r1 * 16 + gid
                r_hi_loc = r_lo_loc + 8
                for nj in cutlass.range_constexpr(2):
                    c0_loc = warp_i1 * 16 + nj * 8 + 2 * tid
                    c1_loc = c0_loc + 1
                    base = nj * 4
                    g00 = round_to_dtype_f32(acc_g[base + 0], self.in_dt)
                    u00 = round_to_dtype_f32(acc_u[base + 0], self.in_dt)
                    g01 = round_to_dtype_f32(acc_g[base + 1], self.in_dt)
                    u01 = round_to_dtype_f32(acc_u[base + 1], self.in_dt)
                    g10 = round_to_dtype_f32(acc_g[base + 2], self.in_dt)
                    u10 = round_to_dtype_f32(acc_u[base + 2], self.in_dt)
                    g11 = round_to_dtype_f32(acc_g[base + 3], self.in_dt)
                    u11 = round_to_dtype_f32(acc_u[base + 3], self.in_dt)
                    v00 = (silu_f32(g00) if cutlass.const_expr(self.swish) else sigmoid_f32(g00)) * u00
                    v01 = (silu_f32(g01) if cutlass.const_expr(self.swish) else sigmoid_f32(g01)) * u01
                    v10 = (silu_f32(g10) if cutlass.const_expr(self.swish) else sigmoid_f32(g10)) * u10
                    v11 = (silu_f32(g11) if cutlass.const_expr(self.swish) else sigmoid_f32(g11)) * u11
                    if i0 + c0_loc >= inter_dim:
                        v00 = cutlass.Float32(0.0)
                        v10 = cutlass.Float32(0.0)
                    if i0 + c1_loc >= inter_dim:
                        v01 = cutlass.Float32(0.0)
                        v11 = cutlass.Float32(0.0)
                    st_shared_half_from_f32(sh_u32 + (r_lo_loc * (_S_H_STRIDE_16 * 2) + c0_loc) * 2, v00, self.w2_dt)
                    st_shared_half_from_f32(sh_u32 + (r_lo_loc * (_S_H_STRIDE_16 * 2) + c1_loc) * 2, v01, self.w2_dt)
                    st_shared_half_from_f32(sh_u32 + (r_hi_loc * (_S_H_STRIDE_16 * 2) + c0_loc) * 2, v10, self.w2_dt)
                    st_shared_half_from_f32(sh_u32 + (r_hi_loc * (_S_H_STRIDE_16 * 2) + c1_loc) * 2, v11, self.w2_dt)

                # Load W2[32, 128] -> transposed [128, 32] halves in sW2 (16 elements per thread)
                for it in cutlass.range_constexpr(16):
                    flat = tidx + it * _THREADS_16
                    ki = flat // _BN_16
                    nc = flat % _BN_16
                    ii = i0 + ki
                    n = n0 + nc
                    vw2 = cutlass.Float32(0.0)
                    if ii < inter_dim and n < C:
                        vw2 = ld_elem_f32(
                            w2_ptr + (cutlass.Int64(ii) * w2_s0 + cutlass.Int64(n) * w2_s1) * cutlass.Int64(self.w2_bytes),
                            self.w2_dt,
                        )
                    st_shared_half_from_f32(sw2_u32 + (nc * (_S_H_STRIDE_16 * 2) + ki) * 2, vw2, self.in_dt)

                cute.arch.sync_threads()

                # Stage 2: 8 warps arranged 2 x 4 over [64, 128] -> each warp computes [32, 32] (2x4 m16n8k16)
                warp_r2 = warp // 4  # 0..1
                warp_c2 = warp & 3  # 0..3
                for ks in cutlass.range_constexpr(2):
                    k_u32 = ks * 8
                    for mi in cutlass.range_constexpr(2):
                        sr0 = warp_r2 * 32 + mi * 16 + gid
                        sr1 = sr0 + 8
                        a0 = ld_shared_b32(sh_u32 + (sr0 * _S_H_STRIDE_16 + k_u32 + tid) * 4)
                        a1 = ld_shared_b32(sh_u32 + (sr1 * _S_H_STRIDE_16 + k_u32 + tid) * 4)
                        a2 = ld_shared_b32(sh_u32 + (sr0 * _S_H_STRIDE_16 + k_u32 + tid + 4) * 4)
                        a3 = ld_shared_b32(sh_u32 + (sr1 * _S_H_STRIDE_16 + k_u32 + tid + 4) * 4)
                        for nj in cutlass.range_constexpr(4):
                            sn = warp_c2 * 32 + nj * 8 + gid
                            b0 = ld_shared_b32(sw2_u32 + (sn * _S_H_STRIDE_16 + k_u32 + tid) * 4)
                            b1 = ld_shared_b32(sw2_u32 + (sn * _S_H_STRIDE_16 + k_u32 + tid + 4) * 4)
                            base = (mi * 4 + nj) * 4
                            d0, d1, d2, d3 = mma_m16n8k16_f32(
                                self.in_dt,
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                                acc_out[base + 0],
                                acc_out[base + 1],
                                acc_out[base + 2],
                                acc_out[base + 3],
                            )
                            acc_out[base + 0] = d0
                            acc_out[base + 1] = d1
                            acc_out[base + 2] = d2
                            acc_out[base + 3] = d3

                cute.arch.sync_threads()

            # Epilogue 16-bit
            warp_r2 = warp // 4
            warp_c2 = warp & 3
            gid = lane >> 2
            tid = lane & 3
            for mi in cutlass.range_constexpr(2):
                r_lo = m0 + warp_r2 * 32 + mi * 16 + gid
                r_hi = r_lo + 8
                for nj in cutlass.range_constexpr(4):
                    c0 = n0 + warp_c2 * 32 + nj * 8 + 2 * tid
                    c1 = c0 + 1
                    base = (mi * 4 + nj) * 4
                    if r_lo < M:
                        row_out = out_ptr + cutlass.Int64(r_lo) * o_s0 * cutlass.Int64(self.out_bytes)
                        row_x = x_ptr + cutlass.Int64(r_lo) * x_s0 * cutlass.Int64(self.in_bytes)
                        if c0 < C:
                            v0 = round_to_dtype_f32(acc_out[base + 0], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v0 = v0 + ld_elem_f32(
                                    row_x + cutlass.Int64(c0) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c0) * o_s1 * cutlass.Int64(self.out_bytes), v0, self.out_dt)
                        if c1 < C:
                            v1 = round_to_dtype_f32(acc_out[base + 1], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v1 = v1 + ld_elem_f32(
                                    row_x + cutlass.Int64(c1) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c1) * o_s1 * cutlass.Int64(self.out_bytes), v1, self.out_dt)
                    if r_hi < M:
                        row_out = out_ptr + cutlass.Int64(r_hi) * o_s0 * cutlass.Int64(self.out_bytes)
                        row_x = x_ptr + cutlass.Int64(r_hi) * x_s0 * cutlass.Int64(self.in_bytes)
                        if c0 < C:
                            v2 = round_to_dtype_f32(acc_out[base + 2], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v2 = v2 + ld_elem_f32(
                                    row_x + cutlass.Int64(c0) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c0) * o_s1 * cutlass.Int64(self.out_bytes), v2, self.out_dt)
                        if c1 < C:
                            v3 = round_to_dtype_f32(acc_out[base + 3], self.out_dt)
                            if cutlass.const_expr(self.apply_residual):
                                v3 = v3 + ld_elem_f32(
                                    row_x + cutlass.Int64(c1) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                                )
                            st_elem_f32(row_out + cutlass.Int64(c1) * o_s1 * cutlass.Int64(self.out_bytes), v3, self.out_dt)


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

    out_dt = dtype_code(out.dtype)
    cache_x = (in_dt != DTYPE_FP32) and (C <= _C_CACHE_MAX)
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
        cache_x,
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
            cache_x,
        ),
        *args,
    )
    compiled(*args)

    if residual and grid_n > 1:
        x.add_(out)
        return x
    return out
