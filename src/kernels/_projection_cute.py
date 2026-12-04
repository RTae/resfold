"""Pure CUTLASS CuTe DSL fixed-tile projection kernel (SM90+ / Blackwell SM120).

Drop-in parity with ``src/kernels/_projection_triton.py``:
- Fixed ``(block_m=64, block_n=16, block_k=32)`` tile and deterministic ascending ``K`` order.
- 1D flattened ``M = A * B`` CTA grid with 2-level ``(outer, inner)`` row addressing.
- ``weight`` shape ``[K, Nout]``; ``allow_tf32=True`` uses ``mma.sync.m16n8k8.tf32.tf32``,
  ``allow_tf32=False`` uses exact IEEE FP32 FMA accumulation.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch

from src.kernels._cute_common import DTYPE_FP32, ceil_div, dtype_code, launch_compiled, raw_cuda_stream
from src.kernels._cute_dsl_primitives import (
    f32_as_i32,
    f32_to_tf32_bits,
    i32_as_f32,
    ld_elem_f32,
    ld_global_f32,
    ld_global_v4_b32,
    ld_shared_b32,
    ld_shared_f32,
    ld_shared_i64,
    ld_shared_v4_b32,
    mma_m16n8k8_tf32_f32,
    pack_halfx2_f32,
    smem_ptr_u32,
    st_elem_f32,
    st_global_b32,
    st_global_v4_b32,
    st_shared_b32,
    st_shared_f32,
    st_shared_i64,
    st_shared_v4_b32,
    unpack_halfx2_f32,
)

_COMPILED_PROJ: dict = {}
_BM = 64
_BN = 16
_BK = 32
_WARPS = 4
_THREADS = _WARPS * 32
_HDR_WORDS = 256  # sXPtr[64](512B) + sOPtr[64](512B) = 1,024 B
_SX_STRIDE = 36  # 64 x 36 = 2304 floats (padding removes shared bank conflicts)
_SW_STRIDE_TF32 = 36  # 16 x 36 = 576 floats ([n_loc, k_loc])
_SW_STRIDE_IEEE = 20  # 32 x 20 = 640 floats ([k_loc, n_loc], 16B aligned per row for v4 loads)
_STAGE_WORDS = _BM * _SX_STRIDE + _BK * _SW_STRIDE_IEEE  # 2,944 words (11,776 B)
_SMEM_WORDS = _HDR_WORDS + 2 * _STAGE_WORDS  # 6,144 words (24,576 B <= 101,376 B)


def _make_proj_smem(words: int):
    @cute.struct
    class _ProjSmem:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, words], 128]

    return _ProjSmem


class _ProjectionKernel:
    """Fixed 64x16x32 batched projection ``out[a, b, n] = sum_k x[a, b, k] * weight[k, n]``."""

    def __init__(
        self,
        allow_tf32: bool,
        x_dt: int,
        out_dt: int,
        vec_x: bool = False,
        vec_w: bool = False,
        vec_out: bool = False,
    ):
        self.allow_tf32 = bool(allow_tf32)
        self.x_dt = int(x_dt)
        self.out_dt = int(out_dt)
        self.vec_x = bool(vec_x)
        self.vec_w = bool(vec_w)
        self.vec_out = bool(vec_out)
        self.x_elem_bytes = 2 if self.x_dt in (0, 1) else 4
        self.out_elem_bytes = 2 if self.out_dt in (0, 1) else 4
        self.storage = None

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        K: cutlass.Int32,
        Nout: cutlass.Int32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_n: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_proj_smem(_SMEM_WORDS)
        self.kernel(
            x_ptr,
            w_ptr,
            out_ptr,
            M,
            INNER,
            K,
            Nout,
            x_s0,
            x_s1,
            x_s2,
            w_s0,
            w_s1,
            o_s0,
            o_s1,
            o_s2,
            num_n,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        M: cutlass.Int32,
        INNER: cutlass.Int32,
        K: cutlass.Int32,
        Nout: cutlass.Int32,
        x_s0: cutlass.Int64,
        x_s1: cutlass.Int64,
        x_s2: cutlass.Int64,
        w_s0: cutlass.Int64,
        w_s1: cutlass.Int64,
        o_s0: cutlass.Int64,
        o_s1: cutlass.Int64,
        o_s2: cutlass.Int64,
        num_n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        pid_m = pid // num_n
        pid_n = pid % num_n
        m0 = pid_m * _BM
        n0 = pid_n * _BN

        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        inner64 = cutlass.Int64(INNER)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sx_ptr_u32 = smem_u32
        so_ptr_u32 = smem_u32 + 512
        sx_u32 = smem_u32 + _HDR_WORDS * 4
        sw_u32 = sx_u32 + (_BM * _SX_STRIDE) * 4

        # Phase 0: precompute [64] 2-level X and OUT row base pointers once per CTA
        if tidx < _BM:
            m_row = m0 + tidx
            xr_p = cutlass.Int64(0)
            or_p = cutlass.Int64(0)
            if m_row < M:
                mr64 = cutlass.Int64(m_row)
                outer_r = mr64 // inner64
                inner_r = mr64 - outer_r * inner64
                xr_p = x_ptr + (outer_r * x_s0 + inner_r * x_s1) * cutlass.Int64(self.x_elem_bytes)
                or_p = out_ptr + (outer_r * o_s0 + inner_r * o_s1) * cutlass.Int64(self.out_elem_bytes)
            st_shared_i64(sx_ptr_u32 + tidx * 8, xr_p)
            st_shared_i64(so_ptr_u32 + tidx * 8, or_p)
        cute.arch.sync_threads()

        acc = cute.make_rmem_tensor((8,), cutlass.Float32)
        acc.fill(0.0)

        k_tiles = (K + _BK - 1) // _BK

        for k_blk in cutlass.range(k_tiles, unroll=1):
            k0 = k_blk * _BK
            stage = k_blk & 1
            stage_byte_off = stage * (_STAGE_WORDS * 4)
            sx_cur = sx_u32 + stage_byte_off
            sw_cur = sw_u32 + stage_byte_off

            # Load X tile [64, 32] into shared memory via precomputed row pointers
            if cutlass.const_expr(self.vec_x and (self.x_dt == DTYPE_FP32)):
                for it in cutlass.range_constexpr(4):
                    chunk = tidx + it * _THREADS
                    mr = chunk >> 3
                    mk = (chunk & 7) * 4
                    m = m0 + mr
                    k = k0 + mk
                    w0 = cutlass.Int32(0)
                    w1 = cutlass.Int32(0)
                    w2 = cutlass.Int32(0)
                    w3 = cutlass.Int32(0)
                    if m < M and k < K:
                        row_x = ld_shared_i64(sx_ptr_u32 + mr * 8)
                        w0, w1, w2, w3 = ld_global_v4_b32(row_x + cutlass.Int64(k) * cutlass.Int64(4))
                        if cutlass.const_expr(self.allow_tf32):
                            w0 = f32_to_tf32_bits(i32_as_f32(w0))
                            w1 = f32_to_tf32_bits(i32_as_f32(w1))
                            w2 = f32_to_tf32_bits(i32_as_f32(w2))
                            w3 = f32_to_tf32_bits(i32_as_f32(w3))
                    st_shared_v4_b32(sx_cur + (mr * _SX_STRIDE + mk) * 4, w0, w1, w2, w3)
            elif cutlass.const_expr(self.vec_x):
                for it in cutlass.range_constexpr(2):
                    chunk = tidx + it * _THREADS
                    mr = chunk >> 2
                    mk = (chunk & 3) * 8
                    m = m0 + mr
                    k = k0 + mk
                    x0 = cutlass.Int32(0)
                    x1 = cutlass.Int32(0)
                    x2 = cutlass.Int32(0)
                    x3 = cutlass.Int32(0)
                    x4 = cutlass.Int32(0)
                    x5 = cutlass.Int32(0)
                    x6 = cutlass.Int32(0)
                    x7 = cutlass.Int32(0)
                    if m < M and k < K:
                        row_x = ld_shared_i64(sx_ptr_u32 + mr * 8)
                        p0, p1, p2, p3 = ld_global_v4_b32(row_x + cutlass.Int64(k) * cutlass.Int64(2))
                        v0, v1 = unpack_halfx2_f32(p0, self.x_dt)
                        v2, v3 = unpack_halfx2_f32(p1, self.x_dt)
                        v4, v5 = unpack_halfx2_f32(p2, self.x_dt)
                        v6, v7 = unpack_halfx2_f32(p3, self.x_dt)
                        if cutlass.const_expr(self.allow_tf32):
                            x0, x1 = f32_to_tf32_bits(v0), f32_to_tf32_bits(v1)
                            x2, x3 = f32_to_tf32_bits(v2), f32_to_tf32_bits(v3)
                            x4, x5 = f32_to_tf32_bits(v4), f32_to_tf32_bits(v5)
                            x6, x7 = f32_to_tf32_bits(v6), f32_to_tf32_bits(v7)
                        else:
                            x0, x1 = f32_as_i32(v0), f32_as_i32(v1)
                            x2, x3 = f32_as_i32(v2), f32_as_i32(v3)
                            x4, x5 = f32_as_i32(v4), f32_as_i32(v5)
                            x6, x7 = f32_as_i32(v6), f32_as_i32(v7)
                    st_shared_v4_b32(sx_cur + (mr * _SX_STRIDE + mk) * 4, x0, x1, x2, x3)
                    st_shared_v4_b32(sx_cur + (mr * _SX_STRIDE + mk + 4) * 4, x4, x5, x6, x7)
            else:
                for it in cutlass.range_constexpr(16):
                    flat = tidx + it * _THREADS
                    mr = flat // _BK
                    mk = flat % _BK
                    m = m0 + mr
                    k = k0 + mk
                    val = cutlass.Float32(0.0)
                    if m < M and k < K:
                        row_x = ld_shared_i64(sx_ptr_u32 + mr * 8)
                        val = ld_elem_f32(
                            row_x + cutlass.Int64(k) * x_s2 * cutlass.Int64(self.x_elem_bytes),
                            self.x_dt,
                        )
                    if cutlass.const_expr(self.allow_tf32):
                        st_shared_b32(sx_cur + (mr * _SX_STRIDE + mk) * 4, f32_to_tf32_bits(val))
                    else:
                        st_shared_f32(sx_cur + (mr * _SX_STRIDE + mk) * 4, val)

            # Load W[k, n] tile [32, 16] into shared memory
            if cutlass.const_expr(self.vec_w):
                nk = tidx >> 2
                nr = (tidx & 3) * 4
                k = k0 + nk
                n = n0 + nr
                w0_i = cutlass.Int32(0)
                w1_i = cutlass.Int32(0)
                w2_i = cutlass.Int32(0)
                w3_i = cutlass.Int32(0)
                if k < K and n < Nout:
                    w0_i, w1_i, w2_i, w3_i = ld_global_v4_b32(
                        w_ptr + (cutlass.Int64(k) * w_s0 + cutlass.Int64(n)) * cutlass.Int64(4)
                    )
                if cutlass.const_expr(self.allow_tf32):
                    st_shared_b32(sw_cur + ((nr + 0) * _SW_STRIDE_TF32 + nk) * 4, f32_to_tf32_bits(i32_as_f32(w0_i)))
                    st_shared_b32(sw_cur + ((nr + 1) * _SW_STRIDE_TF32 + nk) * 4, f32_to_tf32_bits(i32_as_f32(w1_i)))
                    st_shared_b32(sw_cur + ((nr + 2) * _SW_STRIDE_TF32 + nk) * 4, f32_to_tf32_bits(i32_as_f32(w2_i)))
                    st_shared_b32(sw_cur + ((nr + 3) * _SW_STRIDE_TF32 + nk) * 4, f32_to_tf32_bits(i32_as_f32(w3_i)))
                else:
                    st_shared_v4_b32(sw_cur + (nk * _SW_STRIDE_IEEE + nr) * 4, w0_i, w1_i, w2_i, w3_i)
            else:
                for it in cutlass.range_constexpr(4):
                    flat = tidx + it * _THREADS
                    nk = flat // _BN
                    nr = flat % _BN
                    k = k0 + nk
                    n = n0 + nr
                    val = cutlass.Float32(0.0)
                    if k < K and n < Nout:
                        w_lptr = w_ptr + (cutlass.Int64(k) * w_s0 + cutlass.Int64(n) * w_s1) * cutlass.Int64(4)
                        val = ld_global_f32(w_lptr)
                    if cutlass.const_expr(self.allow_tf32):
                        st_shared_b32(sw_cur + (nr * _SW_STRIDE_TF32 + nk) * 4, f32_to_tf32_bits(val))
                    else:
                        st_shared_f32(sw_cur + (nk * _SW_STRIDE_IEEE + nr) * 4, val)

            cute.arch.sync_threads()

            if cutlass.const_expr(self.allow_tf32):
                k_gid = lane >> 2
                k_tid = lane & 3
                sx_w = sx_cur + (warp * 16 * _SX_STRIDE) * 4
                for kk_idx in cutlass.range_constexpr(4):
                    kk = kk_idx * 8
                    r0_off = (k_gid * _SX_STRIDE + kk + k_tid) * 4
                    r1_off = ((k_gid + 8) * _SX_STRIDE + kk + k_tid) * 4
                    a0 = ld_shared_b32(sx_w + r0_off)
                    a1 = ld_shared_b32(sx_w + r1_off)
                    a2 = ld_shared_b32(sx_w + r0_off + 16)
                    a3 = ld_shared_b32(sx_w + r1_off + 16)
                    for k_j in cutlass.range_constexpr(2):
                        n_off = k_j * 8
                        w0_off = ((n_off + k_gid) * _SW_STRIDE_TF32 + kk + k_tid) * 4
                        b0 = ld_shared_b32(sw_cur + w0_off)
                        b1 = ld_shared_b32(sw_cur + w0_off + 16)
                        k_base = k_j * 4
                        d0, d1, d2, d3 = mma_m16n8k8_tf32_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            acc[k_base + 0],
                            acc[k_base + 1],
                            acc[k_base + 2],
                            acc[k_base + 3],
                        )
                        acc[k_base + 0] = d0
                        acc[k_base + 1] = d1
                        acc[k_base + 2] = d2
                        acc[k_base + 3] = d3
            else:
                k_tr = lane >> 2
                k_tc = lane & 3
                k_col_base = k_tc * 4
                r_lo_loc = warp * 16 + k_tr
                r_hi_loc = r_lo_loc + 8
                sx_lo = sx_cur + (r_lo_loc * _SX_STRIDE) * 4
                sx_hi = sx_cur + (r_hi_loc * _SX_STRIDE) * 4
                sw_c = sw_cur + k_col_base * 4
                for kk in cutlass.range_constexpr(_BK):
                    a_lo = ld_shared_f32(sx_lo + kk * 4)
                    a_hi = ld_shared_f32(sx_hi + kk * 4)
                    w0_i, w1_i, w2_i, w3_i = ld_shared_v4_b32(sw_c + (kk * _SW_STRIDE_IEEE) * 4)
                    b0 = i32_as_f32(w0_i)
                    b1 = i32_as_f32(w1_i)
                    b2 = i32_as_f32(w2_i)
                    b3 = i32_as_f32(w3_i)
                    acc[0] = acc[0] + a_lo * b0
                    acc[1] = acc[1] + a_lo * b1
                    acc[2] = acc[2] + a_lo * b2
                    acc[3] = acc[3] + a_lo * b3
                    acc[4] = acc[4] + a_hi * b0
                    acc[5] = acc[5] + a_hi * b1
                    acc[6] = acc[6] + a_hi * b2
                    acc[7] = acc[7] + a_hi * b3

        if cutlass.const_expr(self.allow_tf32):
            gid = lane >> 2
            tid = lane & 3
            mr_lo = warp * 16 + gid
            mr_hi = mr_lo + 8
            r_lo = m0 + mr_lo
            r_hi = m0 + mr_hi
            for j in cutlass.range_constexpr(2):
                c0 = n0 + j * 8 + 2 * tid
                c1 = c0 + 1
                base = j * 4
                if r_lo < M:
                    row_lo_ptr = ld_shared_i64(so_ptr_u32 + mr_lo * 8)
                    if cutlass.const_expr(self.vec_out and (self.out_dt != DTYPE_FP32)):
                        if c0 < Nout:
                            st_global_b32(
                                row_lo_ptr + cutlass.Int64(c0) * cutlass.Int64(2),
                                pack_halfx2_f32(acc[base + 0], acc[base + 1], self.out_dt),
                            )
                    else:
                        if c0 < Nout:
                            st_elem_f32(
                                row_lo_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                                acc[base + 0],
                                self.out_dt,
                            )
                        if c1 < Nout:
                            st_elem_f32(
                                row_lo_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                                acc[base + 1],
                                self.out_dt,
                            )
                if r_hi < M:
                    row_hi_ptr = ld_shared_i64(so_ptr_u32 + mr_hi * 8)
                    if cutlass.const_expr(self.vec_out and (self.out_dt != DTYPE_FP32)):
                        if c0 < Nout:
                            st_global_b32(
                                row_hi_ptr + cutlass.Int64(c0) * cutlass.Int64(2),
                                pack_halfx2_f32(acc[base + 2], acc[base + 3], self.out_dt),
                            )
                    else:
                        if c0 < Nout:
                            st_elem_f32(
                                row_hi_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                                acc[base + 2],
                                self.out_dt,
                            )
                        if c1 < Nout:
                            st_elem_f32(
                                row_hi_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                                acc[base + 3],
                                self.out_dt,
                            )
        else:
            tr = lane >> 2
            tc = lane & 3
            col_base = n0 + tc * 4
            mr_lo_ie = warp * 16 + tr
            mr_hi_ie = mr_lo_ie + 8
            r_lo_ie = m0 + mr_lo_ie
            r_hi_ie = m0 + mr_hi_ie
            if r_lo_ie < M:
                ie_row_lo_ptr = ld_shared_i64(so_ptr_u32 + mr_lo_ie * 8)
                if cutlass.const_expr(self.vec_out and (self.out_dt == DTYPE_FP32)):
                    if col_base < Nout:
                        st_global_v4_b32(
                            ie_row_lo_ptr + cutlass.Int64(col_base) * cutlass.Int64(4),
                            f32_as_i32(acc[0]), f32_as_i32(acc[1]), f32_as_i32(acc[2]), f32_as_i32(acc[3]),
                        )
                else:
                    for c_off_lo in cutlass.range_constexpr(4):
                        col_lo = col_base + c_off_lo
                        if col_lo < Nout:
                            st_elem_f32(
                                ie_row_lo_ptr + cutlass.Int64(col_lo) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                                acc[c_off_lo],
                                self.out_dt,
                            )
            if r_hi_ie < M:
                ie_row_hi_ptr = ld_shared_i64(so_ptr_u32 + mr_hi_ie * 8)
                if cutlass.const_expr(self.vec_out and (self.out_dt == DTYPE_FP32)):
                    if col_base < Nout:
                        st_global_v4_b32(
                            ie_row_hi_ptr + cutlass.Int64(col_base) * cutlass.Int64(4),
                            f32_as_i32(acc[4]), f32_as_i32(acc[5]), f32_as_i32(acc[6]), f32_as_i32(acc[7]),
                        )
                else:
                    for c_off_hi in cutlass.range_constexpr(4):
                        col_hi = col_base + c_off_hi
                        if col_hi < Nout:
                            st_elem_f32(
                                ie_row_hi_ptr + cutlass.Int64(col_hi) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                                acc[4 + c_off_hi],
                                self.out_dt,
                            )


def project(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    allow_tf32: bool,
    tile: dict,
) -> torch.Tensor:
    """Run fixed ``64x16x32`` projection ``out = x @ weight`` (``weight`` is ``[K, Nout]``) on SM90+/SM120."""
    tile_spec = (int(tile["block_m"]), int(tile["block_n"]), int(tile["block_k"]))
    if tile_spec != (_BM, _BN, _BK):
        raise ValueError(f"CuTe fixed-tile projection expects tile {(_BM, _BN, _BK)}, got {tile_spec!r}")
    A, B, K = (int(v) for v in x.shape)
    Nout = int(weight.shape[1])
    M = A * B
    if M == 0 or Nout == 0:
        return out
    w_f32 = weight if weight.dtype == torch.float32 else weight.to(torch.float32)
    x_dt = dtype_code(x.dtype)
    out_dt = dtype_code(out.dtype)
    use_tf32 = bool(allow_tf32)
    xs = x.stride()
    ws = w_f32.stride()
    os = out.stride()
    x_bytes = 4 if x_dt == DTYPE_FP32 else 2
    x_k_chunk = 4 if x_dt == DTYPE_FP32 else 8
    out_bytes = 4 if out_dt == DTYPE_FP32 else 2
    vec_x = (
        (xs[2] == 1)
        and ((x.data_ptr() % 16) == 0)
        and ((xs[0] * x_bytes) % 16 == 0)
        and ((xs[1] * x_bytes) % 16 == 0)
        and ((K % x_k_chunk) == 0)
    )
    vec_w = (
        (ws[1] == 1)
        and ((w_f32.data_ptr() % 16) == 0)
        and ((ws[0] * 4) % 16 == 0)
        and ((Nout % 4) == 0)
    )
    vec_out = (
        (os[2] == 1)
        and ((out.data_ptr() % 16) == 0)
        and ((os[0] * out_bytes) % 16 == 0)
        and ((os[1] * out_bytes) % 16 == 0)
        and ((Nout % 4) == 0)
    )
    key = (use_tf32, x_dt, out_dt, vec_x, vec_w, vec_out)
    grid_m = ceil_div(M, _BM)
    grid_n = ceil_div(Nout, _BN)
    grid_x = grid_m * grid_n
    stream = raw_cuda_stream(out.device)

    launch_compiled(
        _COMPILED_PROJ,
        key,
        lambda: _ProjectionKernel(use_tf32, x_dt, out_dt, vec_x, vec_w, vec_out),
        "qqqiiiiqqqqqqqqiiQ",
        x.data_ptr(),
        w_f32.data_ptr(),
        out.data_ptr(),
        M,
        B,
        K,
        Nout,
        int(xs[0]),
        int(xs[1]),
        int(xs[2]),
        int(ws[0]),
        int(ws[1]),
        int(os[0]),
        int(os[1]),
        int(os[2]),
        grid_n,
        grid_x,
        stream,
    )
    return out
