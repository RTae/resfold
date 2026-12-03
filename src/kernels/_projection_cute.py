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

from src.kernels._cute_common import ceil_div, current_cu_stream, dtype_code, get_compiled
from src.kernels._cute_dsl_primitives import (
    f32_to_tf32_bits,
    i32_as_f32,
    ld_elem_f32,
    ld_global_f32,
    ld_shared_f32,
    ld_shared_v4_b32,
    mma_m16n8k8_tf32_f32,
    smem_ptr_u32,
    st_elem_f32,
    st_shared_f32,
)

_COMPILED_PROJ: dict = {}
_BM = 64
_BN = 16
_BK = 32
_WARPS = 4
_THREADS = _WARPS * 32
_SX_STRIDE = 36  # 64 x 36 = 2304 floats (padding removes shared bank conflicts)
_SW_STRIDE_TF32 = 36  # 16 x 36 = 576 floats ([n_loc, k_loc])
_SW_STRIDE_IEEE = 20  # 32 x 20 = 640 floats ([k_loc, n_loc], 16B aligned per row for v4 loads)
_SMEM_WORDS = _BM * _SX_STRIDE + _BK * _SW_STRIDE_IEEE  # 2944 words (11,776 B <= 101,376 B)


def _make_proj_smem(words: int):
    @cute.struct
    class _ProjSmem:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, words], 128]

    return _ProjSmem


class _ProjectionKernel:
    """Fixed 64x16x32 batched projection ``out[a, b, n] = sum_k x[a, b, k] * weight[k, n]``."""

    def __init__(self, allow_tf32: bool, x_dt: int, out_dt: int):
        self.allow_tf32 = bool(allow_tf32)
        self.x_dt = int(x_dt)
        self.out_dt = int(out_dt)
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
        sx_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sw_u32 = sx_u32 + (_BM * _SX_STRIDE) * 4

        acc = cute.make_rmem_tensor((8,), cutlass.Float32)
        acc.fill(0.0)

        k_tiles = (K + _BK - 1) // _BK

        for k_blk in cutlass.range(k_tiles, unroll=1):
            k0 = k_blk * _BK

            # Load X tile [64, 32] into shared memory via 2-level row addressing
            for it in cutlass.range_constexpr(16):
                flat = tidx + it * _THREADS
                mr = flat // _BK
                mk = flat % _BK
                m = m0 + mr
                k = k0 + mk
                val = cutlass.Float32(0.0)
                if m < M and k < K:
                    m64 = cutlass.Int64(m)
                    outer = m64 // inner64
                    inner = m64 - outer * inner64
                    ptr = x_ptr + (
                        outer * x_s0 + inner * x_s1 + cutlass.Int64(k) * x_s2
                    ) * cutlass.Int64(self.x_elem_bytes)
                    val = ld_elem_f32(ptr, self.x_dt)
                st_shared_f32(sx_u32 + (mr * _SX_STRIDE + mk) * 4, val)

            # Load W[k, n] tile [32, 16] into shared memory (4 elements per thread)
            for it in cutlass.range_constexpr(4):
                flat = tidx + it * _THREADS
                nk = flat // _BN
                nr = flat % _BN
                k = k0 + nk
                n = n0 + nr
                val = cutlass.Float32(0.0)
                if k < K and n < Nout:
                    ptr = w_ptr + (cutlass.Int64(k) * w_s0 + cutlass.Int64(n) * w_s1) * cutlass.Int64(4)
                    val = ld_global_f32(ptr)
                if cutlass.const_expr(self.allow_tf32):
                    st_shared_f32(sw_u32 + (nr * _SW_STRIDE_TF32 + nk) * 4, val)
                else:
                    st_shared_f32(sw_u32 + (nk * _SW_STRIDE_IEEE + nr) * 4, val)

            cute.arch.sync_threads()

            if cutlass.const_expr(self.allow_tf32):
                gid = lane >> 2
                tid = lane & 3
                sx_w = sx_u32 + (warp * 16 * _SX_STRIDE) * 4
                for kk_idx in cutlass.range_constexpr(4):
                    kk = kk_idx * 8
                    r0_off = (gid * _SX_STRIDE + kk + tid) * 4
                    r1_off = ((gid + 8) * _SX_STRIDE + kk + tid) * 4
                    a0 = f32_to_tf32_bits(ld_shared_f32(sx_w + r0_off))
                    a1 = f32_to_tf32_bits(ld_shared_f32(sx_w + r1_off))
                    a2 = f32_to_tf32_bits(ld_shared_f32(sx_w + r0_off + 16))
                    a3 = f32_to_tf32_bits(ld_shared_f32(sx_w + r1_off + 16))
                    for j in cutlass.range_constexpr(2):
                        n_off = j * 8
                        w0_off = ((n_off + gid) * _SW_STRIDE_TF32 + kk + tid) * 4
                        b0 = f32_to_tf32_bits(ld_shared_f32(sw_u32 + w0_off))
                        b1 = f32_to_tf32_bits(ld_shared_f32(sw_u32 + w0_off + 16))
                        base = j * 4
                        d0, d1, d2, d3 = mma_m16n8k8_tf32_f32(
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
            else:
                tr = lane >> 2
                tc = lane & 3
                col_base = tc * 4
                r_lo_loc = warp * 16 + tr
                r_hi_loc = r_lo_loc + 8
                sx_lo = sx_u32 + (r_lo_loc * _SX_STRIDE) * 4
                sx_hi = sx_u32 + (r_hi_loc * _SX_STRIDE) * 4
                sw_c = sw_u32 + col_base * 4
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

            cute.arch.sync_threads()

        if cutlass.const_expr(self.allow_tf32):
            gid = lane >> 2
            tid = lane & 3
            r_lo = m0 + warp * 16 + gid
            r_hi = r_lo + 8
            for j in cutlass.range_constexpr(2):
                c0 = n0 + j * 8 + 2 * tid
                c1 = c0 + 1
                base = j * 4
                if r_lo < M:
                    r64 = cutlass.Int64(r_lo)
                    outer = r64 // inner64
                    inner = r64 - outer * inner64
                    row_ptr = out_ptr + (outer * o_s0 + inner * o_s1) * cutlass.Int64(self.out_elem_bytes)
                    if c0 < Nout:
                        st_elem_f32(
                            row_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                            acc[base + 0],
                            self.out_dt,
                        )
                    if c1 < Nout:
                        st_elem_f32(
                            row_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                            acc[base + 1],
                            self.out_dt,
                        )
                if r_hi < M:
                    r64 = cutlass.Int64(r_hi)
                    outer = r64 // inner64
                    inner = r64 - outer * inner64
                    row_ptr = out_ptr + (outer * o_s0 + inner * o_s1) * cutlass.Int64(self.out_elem_bytes)
                    if c0 < Nout:
                        st_elem_f32(
                            row_ptr + cutlass.Int64(c0) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                            acc[base + 2],
                            self.out_dt,
                        )
                    if c1 < Nout:
                        st_elem_f32(
                            row_ptr + cutlass.Int64(c1) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                            acc[base + 3],
                            self.out_dt,
                        )
        else:
            tr = lane >> 2
            tc = lane & 3
            col_base = n0 + tc * 4
            r_lo = m0 + warp * 16 + tr
            r_hi = r_lo + 8
            if r_lo < M:
                r64 = cutlass.Int64(r_lo)
                outer = r64 // inner64
                inner = r64 - outer * inner64
                row_ptr = out_ptr + (outer * o_s0 + inner * o_s1) * cutlass.Int64(self.out_elem_bytes)
                for c_off in cutlass.range_constexpr(4):
                    col = col_base + c_off
                    if col < Nout:
                        st_elem_f32(
                            row_ptr + cutlass.Int64(col) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                            acc[c_off],
                            self.out_dt,
                        )
            if r_hi < M:
                r64 = cutlass.Int64(r_hi)
                outer = r64 // inner64
                inner = r64 - outer * inner64
                row_ptr = out_ptr + (outer * o_s0 + inner * o_s1) * cutlass.Int64(self.out_elem_bytes)
                for c_off in cutlass.range_constexpr(4):
                    col = col_base + c_off
                    if col < Nout:
                        st_elem_f32(
                            row_ptr + cutlass.Int64(col) * o_s2 * cutlass.Int64(self.out_elem_bytes),
                            acc[4 + c_off],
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
    key = (use_tf32, x_dt, out_dt)
    xs = x.stride()
    ws = w_f32.stride()
    os = out.stride()
    grid_m = ceil_div(M, _BM)
    grid_n = ceil_div(Nout, _BN)
    grid_x = grid_m * grid_n
    stream = current_cu_stream(out.device)

    args = (
        cutlass.Int64(x.data_ptr()),
        cutlass.Int64(w_f32.data_ptr()),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(M),
        cutlass.Int32(B),
        cutlass.Int32(K),
        cutlass.Int32(Nout),
        cutlass.Int64(xs[0]),
        cutlass.Int64(xs[1]),
        cutlass.Int64(xs[2]),
        cutlass.Int64(ws[0]),
        cutlass.Int64(ws[1]),
        cutlass.Int64(os[0]),
        cutlass.Int64(os[1]),
        cutlass.Int64(os[2]),
        cutlass.Int32(grid_n),
        cutlass.Int32(grid_x),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_PROJ,
        key,
        lambda: _ProjectionKernel(use_tf32, x_dt, out_dt),
        *args,
    )
    compiled(*args)
    return out
