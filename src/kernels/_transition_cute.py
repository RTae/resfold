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
        h16_warp_r1 = warp // 2
        h16_warp_i1 = warp & 1
        h16_warp_r2 = warp // 4  # 0..1
        h16_warp_c2 = warp & 3   # 0..3
        h16_gid = lane >> 2
        h16_tid = lane & 3

        acc_out16 = cute.make_rmem_tensor((32,), cutlass.Float32)
        acc_out16.fill(0.0)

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
            for cmr in cutlass.range_constexpr(_BM_16):
                cm = m0 + cmr
                mean_c16 = ld_shared_f32(smean_u32 + cmr * 4)
                rstd_c16 = ld_shared_f32(srstd_u32 + cmr * 4)
                for ct_c in cutlass.range(c_steps, unroll=1):
                    cc = ct_c * _THREADS_16 + tidx
                    if cc < _C_CACHE_MAX:
                        val_c16 = cutlass.Float32(0.0)
                        if cm < M and cc < C:
                            vx_c16 = ld_elem_f32(
                                x_ptr + (cutlass.Int64(cm) * x_s0 + cutlass.Int64(cc) * x_s1) * cutlass.Int64(self.in_bytes),
                                self.in_dt,
                            )
                            vn_c16 = (vx_c16 - mean_c16) * rstd_c16
                            if cutlass.const_expr(self.has_scale):
                                vn_c16 = vn_c16 * ld_elem_f32(
                                    scale_ptr + cutlass.Int64(cc) * sc_s0 * cutlass.Int64(self.scale_bytes),
                                    self.scale_dt,
                                )
                            if cutlass.const_expr(self.has_offset):
                                vn_c16 = vn_c16 + ld_elem_f32(
                                    offset_ptr + cutlass.Int64(cc) * of_s0 * cutlass.Int64(self.offset_bytes),
                                    self.offset_dt,
                                )
                            val_c16 = vn_c16
                        st_shared_half_from_f32(sx_base_u32 + (cmr * (sx_cache_stride_u32 * 2) + cc) * 2, val_c16, self.in_dt)
            cute.arch.sync_threads()
        else:
            sx_base_u32 = rest_u32
            sw1g_u32 = sx_base_u32 + (_BM_16 * _S_H_STRIDE_16) * 4
            sw1u_u32 = sw1g_u32 + (_BI_16 * _S_H_STRIDE_16) * 4
            sh_u32 = sw1u_u32 + (_BI_16 * _S_H_STRIDE_16) * 4
            sw2_u32 = sh_u32 + (_BM_16 * _S_H_STRIDE_16) * 4

        c_tiles = (C + _BK_16 - 1) // _BK_16

        for i_blk16 in cutlass.range(i_tiles, unroll=1):
            i0_16 = i_blk16 * _BI_16
            acc_g16 = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_u16 = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_g16.fill(0.0)
            acc_u16.fill(0.0)

            for c_blk16 in cutlass.range(c_tiles, unroll=1):
                c0_16 = c_blk16 * _BK_16
                if cutlass.const_expr(not self.cache_x):
                    # Load & normalize [64, 32] X -> sx_base_u32 (8 elements per thread across 256 threads)
                    for it1_x in cutlass.range_constexpr(8):
                        fl1_x = tidx + it1_x * _THREADS_16
                        mr1 = fl1_x // _BK_16
                        mk1 = fl1_x % _BK_16
                        mx16 = m0 + mr1
                        cx16 = c0_16 + mk1
                        val_s16 = cutlass.Float32(0.0)
                        if mx16 < M and cx16 < C:
                            vx16 = ld_elem_f32(
                                x_ptr + (cutlass.Int64(mx16) * x_s0 + cutlass.Int64(cx16) * x_s1) * cutlass.Int64(self.in_bytes),
                                self.in_dt,
                            )
                            mean_r16 = ld_shared_f32(smean_u32 + mr1 * 4)
                            rstd_r16 = ld_shared_f32(srstd_u32 + mr1 * 4)
                            vn16 = (vx16 - mean_r16) * rstd_r16
                            if cutlass.const_expr(self.has_scale):
                                vn16 = vn16 * ld_elem_f32(
                                    scale_ptr + cutlass.Int64(cx16) * sc_s0 * cutlass.Int64(self.scale_bytes),
                                    self.scale_dt,
                                )
                            if cutlass.const_expr(self.has_offset):
                                vn16 = vn16 + ld_elem_f32(
                                    offset_ptr + cutlass.Int64(cx16) * of_s0 * cutlass.Int64(self.offset_bytes),
                                    self.offset_dt,
                                )
                            val_s16 = vn16
                        st_shared_half_from_f32(sx_base_u32 + (mr1 * (_S_H_STRIDE_16 * 2) + mk1) * 2, val_s16, self.in_dt)

                # Load W1[32, 32] gate & up -> transposed [32, 32] in sW1g, sW1u (4 elems per thread)
                for it1_w in cutlass.range_constexpr(4):
                    fl1_w = tidx + it1_w * _THREADS_16
                    ck1 = fl1_w // _BI_16
                    ci1 = fl1_w % _BI_16
                    cw1 = c0_16 + ck1
                    ii1 = i0_16 + ci1
                    vg1 = cutlass.Float32(0.0)
                    vu1 = cutlass.Float32(0.0)
                    if cw1 < C and ii1 < inter_dim:
                        base_w1_1 = w1_ptr + (cutlass.Int64(cw1) * w1_s0 + cutlass.Int64(ii1) * w1_s2) * cutlass.Int64(
                            self.w1_bytes
                        )
                        vg1 = ld_elem_f32(base_w1_1, self.w1_dt)
                        vu1 = ld_elem_f32(base_w1_1 + w1_s1 * cutlass.Int64(self.w1_bytes), self.w1_dt)
                    st_shared_half_from_f32(sw1g_u32 + (ci1 * (_S_H_STRIDE_16 * 2) + ck1) * 2, vg1, self.in_dt)
                    st_shared_half_from_f32(sw1u_u32 + (ci1 * (_S_H_STRIDE_16 * 2) + ck1) * 2, vu1, self.in_dt)

                cute.arch.sync_threads()

                # 8 warps arranged 4 x 2 over [64, 32]: warp_r1 = warp // 2 (16 rows), warp_i1 = warp & 1 (16 cols = 2 x n8)
                sx_stride_u32 = sx_cache_stride_u32 if cutlass.const_expr(self.cache_x) else _S_H_STRIDE_16
                c_u32_base = (c0_16 // 2) if cutlass.const_expr(self.cache_x) else cutlass.Int32(0)
                for ks1 in cutlass.range_constexpr(2):
                    ku1 = ks1 * 8
                    sr1_0 = h16_warp_r1 * 16 + h16_gid
                    sr1_1 = sr1_0 + 8
                    a1_0 = ld_shared_b32(sx_base_u32 + (sr1_0 * sx_stride_u32 + c_u32_base + ku1 + h16_tid) * 4)
                    a1_1 = ld_shared_b32(sx_base_u32 + (sr1_1 * sx_stride_u32 + c_u32_base + ku1 + h16_tid) * 4)
                    a1_2 = ld_shared_b32(sx_base_u32 + (sr1_0 * sx_stride_u32 + c_u32_base + ku1 + h16_tid + 4) * 4)
                    a1_3 = ld_shared_b32(sx_base_u32 + (sr1_1 * sx_stride_u32 + c_u32_base + ku1 + h16_tid + 4) * 4)
                    for nj1 in cutlass.range_constexpr(2):
                        sn1 = h16_warp_i1 * 16 + nj1 * 8 + h16_gid
                        g1_0 = ld_shared_b32(sw1g_u32 + (sn1 * _S_H_STRIDE_16 + ku1 + h16_tid) * 4)
                        g1_1 = ld_shared_b32(sw1g_u32 + (sn1 * _S_H_STRIDE_16 + ku1 + h16_tid + 4) * 4)
                        u1_0 = ld_shared_b32(sw1u_u32 + (sn1 * _S_H_STRIDE_16 + ku1 + h16_tid) * 4)
                        u1_1 = ld_shared_b32(sw1u_u32 + (sn1 * _S_H_STRIDE_16 + ku1 + h16_tid + 4) * 4)
                        b1_off = nj1 * 4
                        dg0, dg1, dg2, dg3 = mma_m16n8k16_f32(
                            self.in_dt,
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            g1_0,
                            g1_1,
                            acc_g16[b1_off + 0],
                            acc_g16[b1_off + 1],
                            acc_g16[b1_off + 2],
                            acc_g16[b1_off + 3],
                        )
                        du0, du1, du2, du3 = mma_m16n8k16_f32(
                            self.in_dt,
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            u1_0,
                            u1_1,
                            acc_u16[b1_off + 0],
                            acc_u16[b1_off + 1],
                            acc_u16[b1_off + 2],
                            acc_u16[b1_off + 3],
                        )
                        acc_g16[b1_off + 0] = dg0
                        acc_g16[b1_off + 1] = dg1
                        acc_g16[b1_off + 2] = dg2
                        acc_g16[b1_off + 3] = dg3
                        acc_u16[b1_off + 0] = du0
                        acc_u16[b1_off + 1] = du1
                        acc_u16[b1_off + 2] = du2
                        acc_u16[b1_off + 3] = du3

                cute.arch.sync_threads()

            # Write activated sH[64, 32] in 16-bit (masking out ii >= I with zero padding)
            r_lo_loc = h16_warp_r1 * 16 + h16_gid
            r_hi_loc = r_lo_loc + 8
            for nj_act in cutlass.range_constexpr(2):
                c0_loc = h16_warp_i1 * 16 + nj_act * 8 + 2 * h16_tid
                c1_loc = c0_loc + 1
                b_act = nj_act * 4
                g00 = round_to_dtype_f32(acc_g16[b_act + 0], self.in_dt)
                u00 = round_to_dtype_f32(acc_u16[b_act + 0], self.in_dt)
                g01 = round_to_dtype_f32(acc_g16[b_act + 1], self.in_dt)
                u01 = round_to_dtype_f32(acc_u16[b_act + 1], self.in_dt)
                g10 = round_to_dtype_f32(acc_g16[b_act + 2], self.in_dt)
                u10 = round_to_dtype_f32(acc_u16[b_act + 2], self.in_dt)
                g11 = round_to_dtype_f32(acc_g16[b_act + 3], self.in_dt)
                u11 = round_to_dtype_f32(acc_u16[b_act + 3], self.in_dt)
                v00 = (silu_f32(g00) if cutlass.const_expr(self.swish) else sigmoid_f32(g00)) * u00
                v01 = (silu_f32(g01) if cutlass.const_expr(self.swish) else sigmoid_f32(g01)) * u01
                v10 = (silu_f32(g10) if cutlass.const_expr(self.swish) else sigmoid_f32(g10)) * u10
                v11 = (silu_f32(g11) if cutlass.const_expr(self.swish) else sigmoid_f32(g11)) * u11
                if i0_16 + c0_loc >= inter_dim:
                    v00 = cutlass.Float32(0.0)
                    v10 = cutlass.Float32(0.0)
                if i0_16 + c1_loc >= inter_dim:
                    v01 = cutlass.Float32(0.0)
                    v11 = cutlass.Float32(0.0)
                st_shared_half_from_f32(sh_u32 + (r_lo_loc * (_S_H_STRIDE_16 * 2) + c0_loc) * 2, v00, self.w2_dt)
                st_shared_half_from_f32(sh_u32 + (r_lo_loc * (_S_H_STRIDE_16 * 2) + c1_loc) * 2, v01, self.w2_dt)
                st_shared_half_from_f32(sh_u32 + (r_hi_loc * (_S_H_STRIDE_16 * 2) + c0_loc) * 2, v10, self.w2_dt)
                st_shared_half_from_f32(sh_u32 + (r_hi_loc * (_S_H_STRIDE_16 * 2) + c1_loc) * 2, v11, self.w2_dt)

            # Load W2[32, 128] -> transposed [128, 32] halves in sW2 (16 elements per thread)
            for it2_w in cutlass.range_constexpr(16):
                fl2_w = tidx + it2_w * _THREADS_16
                ki2 = fl2_w // _BN_16
                nc2 = fl2_w % _BN_16
                ii2 = i0_16 + ki2
                n2 = n0 + nc2
                vw2 = cutlass.Float32(0.0)
                if ii2 < inter_dim and n2 < C:
                    vw2 = ld_elem_f32(
                        w2_ptr + (cutlass.Int64(ii2) * w2_s0 + cutlass.Int64(n2) * w2_s1) * cutlass.Int64(self.w2_bytes),
                        self.w2_dt,
                    )
                st_shared_half_from_f32(sw2_u32 + (nc2 * (_S_H_STRIDE_16 * 2) + ki2) * 2, vw2, self.in_dt)

            cute.arch.sync_threads()

            # Stage 2: 8 warps arranged 2 x 4 over [64, 128] -> each warp computes [32, 32] (2x4 m16n8k16)
            for ks2 in cutlass.range_constexpr(2):
                ku2 = ks2 * 8
                for mi2 in cutlass.range_constexpr(2):
                    sr2_0 = h16_warp_r2 * 32 + mi2 * 16 + h16_gid
                    sr2_1 = sr2_0 + 8
                    a2_0 = ld_shared_b32(sh_u32 + (sr2_0 * _S_H_STRIDE_16 + ku2 + h16_tid) * 4)
                    a2_1 = ld_shared_b32(sh_u32 + (sr2_1 * _S_H_STRIDE_16 + ku2 + h16_tid) * 4)
                    a2_2 = ld_shared_b32(sh_u32 + (sr2_0 * _S_H_STRIDE_16 + ku2 + h16_tid + 4) * 4)
                    a2_3 = ld_shared_b32(sh_u32 + (sr2_1 * _S_H_STRIDE_16 + ku2 + h16_tid + 4) * 4)
                    for nj2 in cutlass.range_constexpr(4):
                        sn2 = h16_warp_c2 * 32 + nj2 * 8 + h16_gid
                        b2_0 = ld_shared_b32(sw2_u32 + (sn2 * _S_H_STRIDE_16 + ku2 + h16_tid) * 4)
                        b2_1 = ld_shared_b32(sw2_u32 + (sn2 * _S_H_STRIDE_16 + ku2 + h16_tid + 4) * 4)
                        b2_off = (mi2 * 4 + nj2) * 4
                        d0, d1, d2, d3 = mma_m16n8k16_f32(
                            self.in_dt,
                            a2_0,
                            a2_1,
                            a2_2,
                            a2_3,
                            b2_0,
                            b2_1,
                            acc_out16[b2_off + 0],
                            acc_out16[b2_off + 1],
                            acc_out16[b2_off + 2],
                            acc_out16[b2_off + 3],
                        )
                        acc_out16[b2_off + 0] = d0
                        acc_out16[b2_off + 1] = d1
                        acc_out16[b2_off + 2] = d2
                        acc_out16[b2_off + 3] = d3

            cute.arch.sync_threads()

        # Epilogue 16-bit
        for ep_mi in cutlass.range_constexpr(2):
            r_lo = m0 + h16_warp_r2 * 32 + ep_mi * 16 + h16_gid
            r_hi = r_lo + 8
            for ep_nj in cutlass.range_constexpr(4):
                ep_c0 = n0 + h16_warp_c2 * 32 + ep_nj * 8 + 2 * h16_tid
                ep_c1 = ep_c0 + 1
                ep_base = (ep_mi * 4 + ep_nj) * 4
                if r_lo < M:
                    row_out_lo = out_ptr + cutlass.Int64(r_lo) * o_s0 * cutlass.Int64(self.out_bytes)
                    row_x_lo = x_ptr + cutlass.Int64(r_lo) * x_s0 * cutlass.Int64(self.in_bytes)
                    if ep_c0 < C:
                        v0 = round_to_dtype_f32(acc_out16[ep_base + 0], self.out_dt)
                        if cutlass.const_expr(self.apply_residual):
                            v0 = v0 + ld_elem_f32(
                                row_x_lo + cutlass.Int64(ep_c0) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                            )
                        st_elem_f32(row_out_lo + cutlass.Int64(ep_c0) * o_s1 * cutlass.Int64(self.out_bytes), v0, self.out_dt)
                    if ep_c1 < C:
                        v1 = round_to_dtype_f32(acc_out16[ep_base + 1], self.out_dt)
                        if cutlass.const_expr(self.apply_residual):
                            v1 = v1 + ld_elem_f32(
                                row_x_lo + cutlass.Int64(ep_c1) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                            )
                        st_elem_f32(row_out_lo + cutlass.Int64(ep_c1) * o_s1 * cutlass.Int64(self.out_bytes), v1, self.out_dt)
                if r_hi < M:
                    row_out_hi = out_ptr + cutlass.Int64(r_hi) * o_s0 * cutlass.Int64(self.out_bytes)
                    row_x_hi = x_ptr + cutlass.Int64(r_hi) * x_s0 * cutlass.Int64(self.in_bytes)
                    if ep_c0 < C:
                        v2 = round_to_dtype_f32(acc_out16[ep_base + 2], self.out_dt)
                        if cutlass.const_expr(self.apply_residual):
                            v2 = v2 + ld_elem_f32(
                                row_x_hi + cutlass.Int64(ep_c0) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                            )
                        st_elem_f32(row_out_hi + cutlass.Int64(ep_c0) * o_s1 * cutlass.Int64(self.out_bytes), v2, self.out_dt)
                    if ep_c1 < C:
                        v3 = round_to_dtype_f32(acc_out16[ep_base + 3], self.out_dt)
                        if cutlass.const_expr(self.apply_residual):
                            v3 = v3 + ld_elem_f32(
                                row_x_hi + cutlass.Int64(ep_c1) * x_s1 * cutlass.Int64(self.in_bytes), self.in_dt
                            )
                        st_elem_f32(row_out_hi + cutlass.Int64(ep_c1) * o_s1 * cutlass.Int64(self.out_bytes), v3, self.out_dt)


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
