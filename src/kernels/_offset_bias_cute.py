"""Pure CUTLASS CuTe DSL indirect table-indexed FlashAttention kernel (SM90+ / SM120).

Promoted from ``benchmarks/kernels/_gate104_offset_l_orb_cute.py`` for VirtualFold exact
``D = 48`` diffusion attention over compact ``[H, K_phys, L, L_stride]`` pair-bias tables:

  - Inputs: ``Q, K, V, OUT [B, H, M, L, D]`` (FP32), ``bias_table [H, K_phys, L, L_stride]``
    (FP32, BF16, or FP16), ``block_lut [M, M]`` (Int32), optional ``key_mask [B, M, L]`` (UInt8).
  - Grid order (slowest -> fastest): head ``h`` -> query tile ``pid_iq`` -> copy ``u`` ->
    sample ``b`` so all ``B`` samples L2-broadcast the same bias tile and ``bias_table[h]``
    stays L2-resident across all ``NQ * M * B`` CTAs.
  - Imports cleanly in CPU-only environments (such as macOS without ``nvidia-cutlass-dsl``)
    and fails clearly on :func:`launch` if CUDA SM90+ or CuTe DSL is unavailable. Zero Triton
    imports, zero silent fallbacks.
"""

import torch

from src.kernels import constants
from src.kernels._cute_common import (
    DTYPE_FP32,
    ceil_div,
    check_cute_device,
    dtype_code,
    launch_compiled,
    make_aligned_smem_struct,
    raw_cuda_stream,
)

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils

    from src.kernels._cute_dsl_primitives import (
        div_rn_f32,
        exp2_f32,
        f32_as_i32,
        f32_to_tf32_bits,
        i32_as_f32,
        ld_elem_f32,
        ld_global_b32,
        ld_global_u8,
        ld_shared_f32,
        max_f32,
        mma_m16n8k8_tf32_f32,
        quad_max_f32,
        quad_sum_f32,
        shfl_idx_f32,
        smem_ptr_u32,
        st_elem_f32,
        st_shared_f32,
    )

    _HAS_CUTE_DSL = True
    _CUTE_IMPORT_ERROR: ImportError | None = None
except ImportError as _exc:
    _HAS_CUTE_DSL = False
    _CUTE_IMPORT_ERROR = _exc

    class _UnavailableCute:
        jit = staticmethod(lambda fn: fn)
        kernel = staticmethod(lambda fn: fn)

    class _UnavailableTypes:
        Int64 = int
        Int32 = int
        Float32 = float
        CUstream = int

    cuda = _UnavailableTypes  # type: ignore[assignment]
    cutlass = _UnavailableTypes  # type: ignore[assignment]
    cute = _UnavailableCute  # type: ignore[assignment]
    utils = None  # type: ignore[assignment]

__all__ = ["estimate_smem_bytes", "launch"]

_COMPILED_OFFSET_BIAS: dict = {}
_WARPS = 4
_THREADS = _WARPS * 32
_BQ = 64
_BK_32 = 32
_NEGINF_BITS = -8388608  # 0xFF800000 (-inf in signed int32)


def estimate_smem_bytes(d: int, *, allow_tf32: bool = False) -> int:
    """Return shared memory bytes per CTA for FP32 indirect table-indexed FlashAttention."""
    if isinstance(d, bool) or int(d) < 1:
        raise ValueError(f"head dimension d must be a positive integer, got {d!r}")
    d_tiles = ceil_div(int(d), 16)
    d_pad = d_tiles * 16
    d_stride = d_pad + 4  # 16B aligned floats per row
    v_stride_tf32 = _BK_32 + 4  # 36 floats ([d, k] transposed)
    v_stride_ieee = d_pad + 4  # [k, d] row-major
    sq_words = _BQ * d_stride
    sk_words = _BK_32 * d_stride
    sv_words = (d_pad * v_stride_tf32) if allow_tf32 else (_BK_32 * v_stride_ieee)
    skv_words = sk_words if sk_words >= sv_words else sv_words
    sp_words = (_BQ * (_BK_32 + 4)) if allow_tf32 else 0
    words = sq_words + skv_words + sp_words + 64
    return words * 4


class _OffsetBiasFlashFwd32Kernel:
    """Pure CuTe DSL FP32 indirect table-indexed FlashAttention kernel (exact IEEE or TF32 MMA)."""

    def __init__(
        self,
        bias_dt: int,
        d_tiles: int,
        allow_tf32: bool,
        has_mask: bool,
        additive: bool,
        out_dt: int = DTYPE_FP32,
    ):
        self.bias_dt = int(bias_dt)
        self.out_dt = int(out_dt)
        self.out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        self.d_tiles = int(d_tiles)
        self.d_pad = self.d_tiles * 16
        self.allow_tf32 = bool(allow_tf32)
        self.has_mask = bool(has_mask)
        self.additive = bool(additive)
        self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2

        # Exact SMEM layout matching _FlashFwd32Kernel (src/kernels/_flash_cute.py).
        self.d_stride = self.d_pad + 4
        self.v_stride_tf32 = _BK_32 + 4
        self.v_stride_ieee = self.d_pad + 4

        sq_words = _BQ * self.d_stride
        sk_words = _BK_32 * self.d_stride
        sv_words = (self.d_pad * self.v_stride_tf32) if self.allow_tf32 else (_BK_32 * self.v_stride_ieee)
        skv_words = sk_words if sk_words >= sv_words else sv_words
        sp_words = (_BQ * (_BK_32 + 4)) if self.allow_tf32 else 0
        self.words = sq_words + skv_words + sp_words + 64
        if self.words * 4 > constants.RTX_4090_SHARED_MEMORY:
            raise ValueError(
                f"CuTe FP32 offset-bias flash attention shared memory {self.words * 4} B exceeds "
                f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B (d_pad={self.d_pad})"
            )
        self.storage = None

    @cute.jit
    def __call__(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        lut_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        B: cutlass.Int32,
        H: cutlass.Int32,
        M: cutlass.Int32,
        L: cutlass.Int32,
        D: cutlass.Int32,
        NQ: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        sq0: cutlass.Int64,
        sq1: cutlass.Int64,
        sq2: cutlass.Int64,
        sq3: cutlass.Int64,
        sq4: cutlass.Int64,
        sk0: cutlass.Int64,
        sk1: cutlass.Int64,
        sk2: cutlass.Int64,
        sk3: cutlass.Int64,
        sk4: cutlass.Int64,
        sv0: cutlass.Int64,
        sv1: cutlass.Int64,
        sv2: cutlass.Int64,
        sv3: cutlass.Int64,
        sv4: cutlass.Int64,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        sb3: cutlass.Int64,
        sl0: cutlass.Int64,
        sl1: cutlass.Int64,
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        sm2: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        so4: cutlass.Int64,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = make_aligned_smem_struct(self.words)
        self.kernel(
            q_ptr, k_ptr, v_ptr, bias_ptr, lut_ptr, mask_ptr, out_ptr,
            B, H, M, L, D, NQ, scale, mask_value,
            sq0, sq1, sq2, sq3, sq4,
            sk0, sk1, sk2, sk3, sk4,
            sv0, sv1, sv2, sv3, sv4,
            sb0, sb1, sb2, sb3,
            sl0, sl1,
            sm0, sm1, sm2,
            so0, so1, so2, so3, so4,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        lut_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        B: cutlass.Int32,
        H: cutlass.Int32,
        M: cutlass.Int32,
        L: cutlass.Int32,
        D: cutlass.Int32,
        NQ: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        sq0: cutlass.Int64,
        sq1: cutlass.Int64,
        sq2: cutlass.Int64,
        sq3: cutlass.Int64,
        sq4: cutlass.Int64,
        sk0: cutlass.Int64,
        sk1: cutlass.Int64,
        sk2: cutlass.Int64,
        sk3: cutlass.Int64,
        sk4: cutlass.Int64,
        sv0: cutlass.Int64,
        sv1: cutlass.Int64,
        sv2: cutlass.Int64,
        sv3: cutlass.Int64,
        sv4: cutlass.Int64,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        sb3: cutlass.Int64,
        sl0: cutlass.Int64,
        sl1: cutlass.Int64,
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        sm2: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        so4: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_x, _, _ = cute.arch.block_idx()

        # Grid order (slowest -> fastest): head h -> query tile pid_iq -> copy u -> sample b.
        per_iq = M * B
        per_head = NQ * per_iq
        h = pid_x // per_head
        rem = pid_x - h * per_head
        pid_iq = rem // per_iq
        rem2 = rem - pid_iq * per_iq
        u = rem2 // B
        b = rem2 - u * B

        q0 = pid_iq * _BQ
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        gid = lane >> 2
        tid = lane & 3

        b64 = cutlass.Int64(b)
        h64 = cutlass.Int64(h)
        u64 = cutlass.Int64(u)
        neg_inf = i32_as_f32(cutlass.Int32(_NEGINF_BITS))
        flt_min = cutlass.Float32(constants.FLOAT32_MIN)
        log2_e = cutlass.Float32(constants.LOG2_E)
        qk_scale = scale * log2_e
        add_mask = mask_value * log2_e

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sq_u32 = smem_u32
        skv_u32 = sq_u32 + (_BQ * self.d_stride) * 4
        sk_words = _BK_32 * self.d_stride
        sv_words = (self.d_pad * self.v_stride_tf32) if self.allow_tf32 else (_BK_32 * self.v_stride_ieee)
        skv_words = sk_words if sk_words >= sv_words else sv_words
        sp_u32 = skv_u32 + skv_words * 4
        sp_words = (_BQ * (_BK_32 + 4)) if self.allow_tf32 else 0
        smask_u32 = sp_u32 + sp_words * 4

        # Load Q[b, h, u, q0:q0+64, 0:D] into sQ once before iterating over all M key copies.
        qb = q_ptr + (b64 * sq0 + h64 * sq1 + u64 * sq2) * cutlass.Int64(4)
        q_elems = _BQ * self.d_pad
        q_iters = (q_elems + _THREADS - 1) // _THREADS
        for it in cutlass.range(q_iters, unroll=1):
            flat = tidx + it * _THREADS
            if flat < q_elems:
                qr = flat // self.d_pad
                qd = flat % self.d_pad
                qg = q0 + qr
                vq = cutlass.Float32(0.0)
                if qg < L and qd < D:
                    vq = ld_elem_f32(
                        qb + (cutlass.Int64(qg) * sq3 + cutlass.Int64(qd) * sq4) * cutlass.Int64(4),
                        DTYPE_FP32,
                    )
                st_shared_f32(sq_u32 + (qr * self.d_stride + qd) * 4, vq)

        cute.arch.sync_threads()

        ob = out_ptr + (b64 * so0 + h64 * so1 + u64 * so2) * cutlass.Int64(self.out_bytes)
        sq_w = sq_u32 + (warp * 16 * self.d_stride) * 4
        row_lo_loc = warp * 16 + gid
        row_hi_loc = row_lo_loc + 8
        qg_lo = q0 + row_lo_loc
        qg_hi = q0 + row_hi_loc

        m_prev0 = neg_inf
        m_prev1 = neg_inf
        l_acc0 = cutlass.Float32(0.0)
        l_acc1 = cutlass.Float32(0.0)
        d_n8 = self.d_tiles * 2
        acc_o = cute.make_rmem_tensor((d_n8 * 4,), cutlass.Float32)
        acc_o.fill(0.0)

        k_tiles = (L + _BK_32 - 1) // _BK_32
        kv_elems = _BK_32 * self.d_pad
        kv_iters = (kv_elems + _THREADS - 1) // _THREADS

        for v in cutlass.range(M, unroll=1):
            v64 = cutlass.Int64(v)
            phys_id = cute.arch.make_warp_uniform(
                ld_global_b32(lut_ptr + (u64 * sl0 + v64 * sl1) * cutlass.Int64(4))
            )
            phys64 = cutlass.Int64(phys_id)
            kb = k_ptr + (b64 * sk0 + h64 * sk1 + v64 * sk2) * cutlass.Int64(4)
            vb = v_ptr + (b64 * sv0 + h64 * sv1 + v64 * sv2) * cutlass.Int64(4)
            bb = bias_ptr + (h64 * sb0 + phys64 * sb1) * cutlass.Int64(self.bias_bytes)
            mb = mask_ptr + b64 * sm0 + v64 * sm1

            for k_blk in cutlass.range(k_tiles, unroll=1):
                k0 = k_blk * _BK_32

                # Load K[b, h, v, k0:k0+32, 0:D] into sKV + MASK[b, v, k0:k0+32] into sMask.
                for it_k in cutlass.range(kv_iters, unroll=1):
                    flat_k = tidx + it_k * _THREADS
                    if flat_k < kv_elems:
                        kr_k = flat_k // self.d_pad
                        kd_k = flat_k % self.d_pad
                        kg_k = k0 + kr_k
                        vk = cutlass.Float32(0.0)
                        if kg_k < L and kd_k < D:
                            vk = ld_elem_f32(
                                kb + (cutlass.Int64(kg_k) * sk3 + cutlass.Int64(kd_k) * sk4) * cutlass.Int64(4),
                                DTYPE_FP32,
                            )
                        st_shared_f32(skv_u32 + (kr_k * self.d_stride + kd_k) * 4, vk)

                if cutlass.const_expr(self.has_mask):
                    if tidx < _BK_32:
                        kg_m = k0 + tidx
                        keep_i = cutlass.Int32(0)
                        if kg_m < L:
                            if ld_global_u8(mb + cutlass.Int64(kg_m) * sm2) != 0:
                                keep_i = cutlass.Int32(1)
                        st_shared_f32(smask_u32 + tidx * 4, i32_as_f32(keep_i))

                cute.arch.sync_threads()

                # Compute Q @ K^T [16, 32] -> 4 n8 tiles = 16 floats.
                scores = cute.make_rmem_tensor((16,), cutlass.Float32)
                scores.fill(0.0)

                if cutlass.const_expr(self.allow_tf32):
                    k8_steps = self.d_pad // 8
                    for dk in cutlass.range_constexpr(k8_steps):
                        d_off = dk * 8
                        a0 = f32_to_tf32_bits(ld_shared_f32(sq_w + (gid * self.d_stride + d_off + tid) * 4))
                        a1 = f32_to_tf32_bits(ld_shared_f32(sq_w + ((gid + 8) * self.d_stride + d_off + tid) * 4))
                        a2 = f32_to_tf32_bits(ld_shared_f32(sq_w + (gid * self.d_stride + d_off + tid + 4) * 4))
                        a3 = f32_to_tf32_bits(
                            ld_shared_f32(sq_w + ((gid + 8) * self.d_stride + d_off + tid + 4) * 4)
                        )
                        for kj in cutlass.range_constexpr(4):
                            sk_row = kj * 8 + gid
                            b0 = f32_to_tf32_bits(
                                ld_shared_f32(skv_u32 + (sk_row * self.d_stride + d_off + tid) * 4)
                            )
                            b1 = f32_to_tf32_bits(
                                ld_shared_f32(skv_u32 + (sk_row * self.d_stride + d_off + tid + 4) * 4)
                            )
                            base = kj * 4
                            s0, s1, s2, s3 = mma_m16n8k8_tf32_f32(
                                a0, a1, a2, a3, b0, b1,
                                scores[base + 0], scores[base + 1], scores[base + 2], scores[base + 3],
                            )
                            scores[base + 0], scores[base + 1], scores[base + 2], scores[base + 3] = (
                                s0, s1, s2, s3,
                            )
                else:
                    for dd in cutlass.range(D, unroll=1):
                        ql = ld_shared_f32(sq_w + (gid * self.d_stride + dd) * 4)
                        qh = ld_shared_f32(sq_w + ((gid + 8) * self.d_stride + dd) * 4)
                        for kj_q in cutlass.range_constexpr(4):
                            qk_loc0 = kj_q * 8 + 2 * tid
                            qk_loc1 = qk_loc0 + 1
                            kl = ld_shared_f32(skv_u32 + (qk_loc0 * self.d_stride + dd) * 4)
                            kh = ld_shared_f32(skv_u32 + (qk_loc1 * self.d_stride + dd) * 4)
                            scores[kj_q * 4 + 0] = scores[kj_q * 4 + 0] + ql * kl
                            scores[kj_q * 4 + 1] = scores[kj_q * 4 + 1] + ql * kh
                            scores[kj_q * 4 + 2] = scores[kj_q * 4 + 2] + qh * kl
                            scores[kj_q * 4 + 3] = scores[kj_q * 4 + 3] + qh * kh

                cute.arch.sync_threads()

                # Load V[b, h, v, k0:k0+32, 0:D] into sKV (reusing K's SMEM buffer).
                for it_v in cutlass.range(kv_iters, unroll=1):
                    flat_v = tidx + it_v * _THREADS
                    if flat_v < kv_elems:
                        kr_v = flat_v // self.d_pad
                        kd_v = flat_v % self.d_pad
                        kg_v = k0 + kr_v
                        vv = cutlass.Float32(0.0)
                        if kg_v < L and kd_v < D:
                            vv = ld_elem_f32(
                                vb + (cutlass.Int64(kg_v) * sv3 + cutlass.Int64(kd_v) * sv4) * cutlass.Int64(4),
                                DTYPE_FP32,
                            )
                        if cutlass.const_expr(self.allow_tf32):
                            st_shared_f32(skv_u32 + (kd_v * self.v_stride_tf32 + kr_v) * 4, vv)
                        else:
                            st_shared_f32(skv_u32 + (kr_v * self.v_stride_ieee + kd_v) * 4, vv)

                # Add bias_table[h, phys_id, qg, kg], apply mask, and update online softmax stats.
                rmax0 = neg_inf
                rmax1 = neg_inf
                for kj in cutlass.range_constexpr(4):
                    base = kj * 4
                    k_loc0 = kj * 8 + 2 * tid
                    k_loc1 = k_loc0 + 1
                    kg0 = k0 + k_loc0
                    kg1 = k0 + k_loc1
                    sv00 = scores[base + 0] * qk_scale
                    sv01 = scores[base + 1] * qk_scale
                    sv10 = scores[base + 2] * qk_scale
                    sv11 = scores[base + 3] * qk_scale

                    if qg_lo < L:
                        r_bb_lo = bb + cutlass.Int64(qg_lo) * sb2 * cutlass.Int64(self.bias_bytes)
                        if kg0 < L:
                            sv00 = sv00 + ld_elem_f32(
                                r_bb_lo + cutlass.Int64(kg0) * sb3 * cutlass.Int64(self.bias_bytes), self.bias_dt
                            ) * log2_e
                        if kg1 < L:
                            sv01 = sv01 + ld_elem_f32(
                                r_bb_lo + cutlass.Int64(kg1) * sb3 * cutlass.Int64(self.bias_bytes), self.bias_dt
                            ) * log2_e
                    if qg_hi < L:
                        r_bb_hi = bb + cutlass.Int64(qg_hi) * sb2 * cutlass.Int64(self.bias_bytes)
                        if kg0 < L:
                            sv10 = sv10 + ld_elem_f32(
                                r_bb_hi + cutlass.Int64(kg0) * sb3 * cutlass.Int64(self.bias_bytes), self.bias_dt
                            ) * log2_e
                        if kg1 < L:
                            sv11 = sv11 + ld_elem_f32(
                                r_bb_hi + cutlass.Int64(kg1) * sb3 * cutlass.Int64(self.bias_bytes), self.bias_dt
                            ) * log2_e

                    if cutlass.const_expr(self.has_mask):
                        kp0 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc0 * 4))
                        kp1 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc1 * 4))
                        if kp0 == 0:
                            if cutlass.const_expr(self.additive):
                                sv00 = sv00 - add_mask
                                sv10 = sv10 - add_mask
                            else:
                                sv00 = flt_min
                                sv10 = flt_min
                        if kp1 == 0:
                            if cutlass.const_expr(self.additive):
                                sv01 = sv01 - add_mask
                                sv11 = sv11 - add_mask
                            else:
                                sv01 = flt_min
                                sv11 = flt_min

                    if kg0 >= L:
                        sv00 = neg_inf
                        sv10 = neg_inf
                    if kg1 >= L:
                        sv01 = neg_inf
                        sv11 = neg_inf

                    scores[base + 0] = sv00
                    scores[base + 1] = sv01
                    scores[base + 2] = sv10
                    scores[base + 3] = sv11
                    rmax0 = max_f32(rmax0, max_f32(sv00, sv01))
                    rmax1 = max_f32(rmax1, max_f32(sv10, sv11))

                rmax0 = quad_max_f32(rmax0)
                rmax1 = quad_max_f32(rmax1)
                m_new0 = max_f32(m_prev0, rmax0)
                m_new1 = max_f32(m_prev1, rmax1)

                all_inf0 = f32_as_i32(m_new0) == cutlass.Int32(_NEGINF_BITS)
                all_inf1 = f32_as_i32(m_new1) == cutlass.Int32(_NEGINF_BITS)
                prev_inf0 = f32_as_i32(m_prev0) == cutlass.Int32(_NEGINF_BITS)
                prev_inf1 = f32_as_i32(m_prev1) == cutlass.Int32(_NEGINF_BITS)
                alpha0 = cutlass.Float32(cutlass.select_(all_inf0 | prev_inf0, 0.0, exp2_f32(m_prev0 - m_new0)))
                alpha1 = cutlass.Float32(cutlass.select_(all_inf1 | prev_inf1, 0.0, exp2_f32(m_prev1 - m_new1)))

                rsum0 = cutlass.Float32(0.0)
                rsum1 = cutlass.Float32(0.0)
                for kj in cutlass.range_constexpr(4):
                    base = kj * 4
                    k_loc0 = kj * 8 + 2 * tid
                    k_loc1 = k_loc0 + 1
                    p00 = cutlass.Float32(cutlass.select_(all_inf0, 0.0, exp2_f32(scores[base + 0] - m_new0)))
                    p01 = cutlass.Float32(cutlass.select_(all_inf0, 0.0, exp2_f32(scores[base + 1] - m_new0)))
                    p10 = cutlass.Float32(cutlass.select_(all_inf1, 0.0, exp2_f32(scores[base + 2] - m_new1)))
                    p11 = cutlass.Float32(cutlass.select_(all_inf1, 0.0, exp2_f32(scores[base + 3] - m_new1)))
                    scores[base + 0] = p00
                    scores[base + 1] = p01
                    scores[base + 2] = p10
                    scores[base + 3] = p11
                    if cutlass.const_expr(self.allow_tf32):
                        st_shared_f32(sp_u32 + (row_lo_loc * (_BK_32 + 4) + k_loc0) * 4, p00)
                        st_shared_f32(sp_u32 + (row_lo_loc * (_BK_32 + 4) + k_loc1) * 4, p01)
                        st_shared_f32(sp_u32 + (row_hi_loc * (_BK_32 + 4) + k_loc0) * 4, p10)
                        st_shared_f32(sp_u32 + (row_hi_loc * (_BK_32 + 4) + k_loc1) * 4, p11)
                    rsum0 = rsum0 + p00 + p01
                    rsum1 = rsum1 + p10 + p11

                l_acc0 = l_acc0 * alpha0 + quad_sum_f32(rsum0)
                l_acc1 = l_acc1 * alpha1 + quad_sum_f32(rsum1)
                m_prev0 = m_new0
                m_prev1 = m_new1

                for dj in cutlass.range_constexpr(d_n8):
                    db = dj * 4
                    acc_o[db + 0] = acc_o[db + 0] * alpha0
                    acc_o[db + 1] = acc_o[db + 1] * alpha0
                    acc_o[db + 2] = acc_o[db + 2] * alpha1
                    acc_o[db + 3] = acc_o[db + 3] * alpha1

                cute.arch.sync_threads()

                if cutlass.const_expr(self.allow_tf32):
                    sp_w = sp_u32 + (warp * 16 * (_BK_32 + 4)) * 4
                    for ks in cutlass.range_constexpr(4):
                        k_off = ks * 8
                        a0 = f32_to_tf32_bits(ld_shared_f32(sp_w + (gid * (_BK_32 + 4) + k_off + tid) * 4))
                        a1 = f32_to_tf32_bits(ld_shared_f32(sp_w + ((gid + 8) * (_BK_32 + 4) + k_off + tid) * 4))
                        a2 = f32_to_tf32_bits(ld_shared_f32(sp_w + (gid * (_BK_32 + 4) + k_off + tid + 4) * 4))
                        a3 = f32_to_tf32_bits(
                            ld_shared_f32(sp_w + ((gid + 8) * (_BK_32 + 4) + k_off + tid + 4) * 4)
                        )
                        for dj in cutlass.range_constexpr(d_n8):
                            sn = dj * 8 + gid
                            b0 = f32_to_tf32_bits(
                                ld_shared_f32(skv_u32 + (sn * self.v_stride_tf32 + k_off + tid) * 4)
                            )
                            b1 = f32_to_tf32_bits(
                                ld_shared_f32(skv_u32 + (sn * self.v_stride_tf32 + k_off + tid + 4) * 4)
                            )
                            db = dj * 4
                            do0, do1, do2, do3 = mma_m16n8k8_tf32_f32(
                                a0, a1, a2, a3, b0, b1,
                                acc_o[db + 0], acc_o[db + 1], acc_o[db + 2], acc_o[db + 3],
                            )
                            acc_o[db + 0], acc_o[db + 1], acc_o[db + 2], acc_o[db + 3] = (
                                do0, do1, do2, do3,
                            )
                else:
                    for kj in cutlass.range_constexpr(4):
                        base = kj * 4
                        p00 = scores[base + 0]
                        p01 = scores[base + 1]
                        p10 = scores[base + 2]
                        p11 = scores[base + 3]
                        for src_tid in cutlass.range(4, unroll=1):
                            src_lane = gid * 4 + src_tid
                            kk0 = kj * 8 + 2 * src_tid
                            kk1 = kk0 + 1
                            w_lo0 = shfl_idx_f32(p00, src_lane)
                            w_lo1 = shfl_idx_f32(p01, src_lane)
                            w_hi0 = shfl_idx_f32(p10, src_lane)
                            w_hi1 = shfl_idx_f32(p11, src_lane)
                            for dj_v in cutlass.range_constexpr(d_n8):
                                d0_v = dj_v * 8 + 2 * tid
                                d1_v = d0_v + 1
                                v00 = ld_shared_f32(skv_u32 + (kk0 * self.v_stride_ieee + d0_v) * 4)
                                v01 = ld_shared_f32(skv_u32 + (kk0 * self.v_stride_ieee + d1_v) * 4)
                                v10 = ld_shared_f32(skv_u32 + (kk1 * self.v_stride_ieee + d0_v) * 4)
                                v11 = ld_shared_f32(skv_u32 + (kk1 * self.v_stride_ieee + d1_v) * 4)
                                acc_o[dj_v * 4 + 0] = acc_o[dj_v * 4 + 0] + w_lo0 * v00 + w_lo1 * v10
                                acc_o[dj_v * 4 + 1] = acc_o[dj_v * 4 + 1] + w_lo0 * v01 + w_lo1 * v11
                                acc_o[dj_v * 4 + 2] = acc_o[dj_v * 4 + 2] + w_hi0 * v00 + w_hi1 * v10
                                acc_o[dj_v * 4 + 3] = acc_o[dj_v * 4 + 3] + w_hi0 * v01 + w_hi1 * v11

                cute.arch.sync_threads()

        inv_l0 = cutlass.Float32(
            cutlass.select_(l_acc0 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), l_acc0), 0.0)
        )
        inv_l1 = cutlass.Float32(
            cutlass.select_(l_acc1 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), l_acc1), 0.0)
        )
        for ep_dj in cutlass.range_constexpr(d_n8):
            ep_d0 = ep_dj * 8 + 2 * tid
            ep_d1 = ep_d0 + 1
            ep_db = ep_dj * 4
            if qg_lo < L:
                rptr_lo = ob + cutlass.Int64(qg_lo) * so3 * cutlass.Int64(self.out_bytes)
                if ep_d0 < D:
                    st_elem_f32(
                        rptr_lo + cutlass.Int64(ep_d0) * so4 * cutlass.Int64(self.out_bytes),
                        acc_o[ep_db + 0] * inv_l0,
                        self.out_dt,
                    )
                if ep_d1 < D:
                    st_elem_f32(
                        rptr_lo + cutlass.Int64(ep_d1) * so4 * cutlass.Int64(self.out_bytes),
                        acc_o[ep_db + 1] * inv_l0,
                        self.out_dt,
                    )
            if qg_hi < L:
                rptr_hi = ob + cutlass.Int64(qg_hi) * so3 * cutlass.Int64(self.out_bytes)
                if ep_d0 < D:
                    st_elem_f32(
                        rptr_hi + cutlass.Int64(ep_d0) * so4 * cutlass.Int64(self.out_bytes),
                        acc_o[ep_db + 2] * inv_l1,
                        self.out_dt,
                    )
                if ep_d1 < D:
                    st_elem_f32(
                        rptr_hi + cutlass.Int64(ep_d1) * so4 * cutlass.Int64(self.out_bytes),
                        acc_o[ep_db + 3] * inv_l1,
                        self.out_dt,
                    )


def launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_table: torch.Tensor,
    block_lut: torch.Tensor,
    key_mask: torch.Tensor | None,
    scale: float,
    additive: bool,
    mask_value: float,
    allow_tf32: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch FP32 indirect table-indexed FlashAttention via pure CUTLASS CuTe DSL."""
    check_cute_device(q.device)
    if not _HAS_CUTE_DSL:
        raise RuntimeError(
            "CUTLASS CuTe offset-bias attention requires nvidia-cutlass-dsl and cuda-python; no fallback"
        ) from _CUTE_IMPORT_ERROR
    if q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32:
        raise NotImplementedError(
            f"_offset_bias_cute.launch supports FP32 Q/K/V only, got "
            f"q={q.dtype}, k={k.dtype}, v={v.dtype}; no fallback"
        )
    batch, heads, m, unit_len, d = (int(x) for x in q.shape)
    if out is None:
        out = torch.empty((batch, heads, m, unit_len, d), device=q.device, dtype=v.dtype)
    if batch == 0 or heads == 0 or m == 0 or unit_len == 0 or d == 0:
        return out

    bias_dt = dtype_code(bias_table.dtype)
    out_dt = dtype_code(out.dtype)
    lut_i32 = (
        block_lut
        if (block_lut.dtype == torch.int32 and block_lut.device == q.device)
        else block_lut.to(device=q.device, dtype=torch.int32)
    )
    has_mask = key_mask is not None
    if has_mask:
        if key_mask.dtype == torch.uint8 and key_mask.device == q.device:
            mask_arg = key_mask
        elif key_mask.dtype == torch.bool and key_mask.device == q.device:
            mask_arg = key_mask.to(torch.uint8)
        else:
            mask_arg = (key_mask.to(device=q.device) != 0).to(torch.uint8)
        mask_strides = mask_arg.stride()
    else:
        mask_arg = q
        mask_strides = (0, 0, 0)

    d_tiles = ceil_div(d, 16)
    nq = ceil_div(unit_len, _BQ)
    grid_x = heads * nq * m * batch
    stream = raw_cuda_stream(q.device)

    key = ("offset_bias_flash32", bias_dt, out_dt, d_tiles, bool(allow_tf32), has_mask, bool(additive))
    launch_compiled(
        _COMPILED_OFFSET_BIAS,
        key,
        lambda: _OffsetBiasFlashFwd32Kernel(
            bias_dt, d_tiles, bool(allow_tf32), has_mask, bool(additive), out_dt=out_dt,
        ),
        "qqqqqqqiiiiiiffqqqqqqqqqqqqqqqqqqqqqqqqqqqqqiQ",
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        bias_table.data_ptr(),
        lut_i32.data_ptr(),
        mask_arg.data_ptr(),
        out.data_ptr(),
        batch,
        heads,
        m,
        unit_len,
        d,
        nq,
        float(scale),
        float(mask_value),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        q.stride(4),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        k.stride(4),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        v.stride(4),
        bias_table.stride(0),
        bias_table.stride(1),
        bias_table.stride(2),
        bias_table.stride(3),
        lut_i32.stride(0),
        lut_i32.stride(1),
        mask_strides[0],
        mask_strides[1],
        mask_strides[2],
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        out.stride(4),
        grid_x,
        stream,
        device=q.device,
    )
    return out
