"""Pure CUTLASS CuTe DSL FlashAttention and SM90 bias stager (SM90+ / Blackwell SM120).

Drop-in parity with ``src/kernels/_flash_triton.py`` and ``stage_bias_fp16`` in
``src/kernels/triattn_cute.py``:
- ``launch(q, k, v, bias, key_mask, scale, additive, mask_value, block_q, block_k, ...)``
- ``stage_bias_fp16(bias, inv_scale, key_valid, staged)``
Zero Triton imports, zero silent fallbacks.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch

from src.kernels import constants
from src.kernels._cute_common import DTYPE_FP32, ceil_div, current_cu_stream, dtype_code, get_compiled
from src.kernels._cute_dsl_primitives import (
    abs_f32,
    clamp_f32,
    div_rn_f32,
    exp2_f32,
    f32_as_i32,
    f32_to_tf32_bits,
    i32_as_f32,
    ld_elem_f32,
    ld_global_u8,
    ld_shared_b32,
    ld_shared_f32,
    max_f32,
    mma_m16n8k8_tf32_f32,
    mma_m16n8k16_f32,
    pack_f16x2_f32,
    pack_halfx2_f32,
    quad_max_f32,
    quad_sum_f32,
    shfl_idx_f32,
    smem_ptr_u32,
    st_elem_f32,
    st_global_v4_b32,
    st_shared_f32,
    st_shared_half_from_f32,
)

_COMPILED_FLASH: dict = {}
_ROWS = (1, 2, 3)
_WARPS = 4
_THREADS = _WARPS * 32
_BQ = 64
_BK_16 = 64
_BK_32 = 32
_NEGINF_BITS = -8388608  # 0xFF800000 (-inf in signed int32)
_POSINF_BITS = 2139095040  # 0x7F800000 (+inf)
_SM90_QUERY_TILE = 128
_SM90_KEY_TILE = 128


def _make_flash_smem(words: int):
    @cute.struct
    class _FlashSmem:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, words], 128]

    return _FlashSmem


@cute.jit
def _compute_tile_coords(
    pid_x: cutlass.Int32,
    pid_y: cutlass.Int32,
    H: cutlass.Int32,
    NUM_B: cutlass.Int32,
    NQ: cutlass.Int32,
    G: cutlass.Int32,
    grouped: bool,
):
    """Map CTA grid indices to ``(pid_q, blk_or_b, h)`` matching ``_flash_triton._program_tile``."""
    if cutlass.const_expr(grouped):
        per_head = NUM_B * NQ
        h = pid_x // per_head
        r = pid_x - h * per_head
        per_group = G * NQ
        gi = r // per_group
        g0 = gi * G
        rem = NUM_B - g0
        gs = rem if rem < G else G
        r2 = r - gi * per_group
        pid_q = r2 // gs
        blk_or_b = g0 + (r2 % gs)
        return pid_q, blk_or_b, h
    else:
        pid_q = pid_x
        blk_or_b = pid_y // H
        h = pid_y % H
        return pid_q, blk_or_b, h


class _FlashFwd16Kernel:
    """16-bit (BF16/FP16) FlashAttention with optional shared bias and ``R in (1, 2, 3)`` row blocks."""

    def __init__(
        self,
        in_dt: int,
        bias_dt: int,
        out_dt: int,
        d_tiles: int,
        rows: int,
        has_bias: bool,
        has_mask: bool,
        additive: bool,
        grouped: bool,
    ):
        self.in_dt = int(in_dt)
        self.bias_dt = int(bias_dt)
        self.out_dt = int(out_dt)
        self.d_tiles = int(d_tiles)
        self.d_pad = self.d_tiles * 16
        self.rows = int(rows)
        self.has_bias = bool(has_bias)
        self.has_mask = bool(has_mask)
        self.additive = bool(additive)
        self.grouped = bool(grouped)
        self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2

        self.d_stride_u32 = (self.d_pad + 8) // 2  # Odd multiple of 4 words -> 0 bank conflicts
        self.v_stride_u32 = (_BK_16 + 8) // 2  # 36 u32 words per row
        self.bias_stride_f32 = _BK_16 + 4  # 68 floats

        sq_words = self.rows * _BQ * self.d_stride_u32
        sk_words = _BK_16 * self.d_stride_u32
        sv_words = self.d_pad * self.v_stride_u32
        skv_words = sk_words if sk_words >= sv_words else sv_words
        sbias_words = (_BQ * self.bias_stride_f32) if (self.rows > 1 or self.has_bias) else 0
        # Add 64 words for key_mask cache
        self.words = sq_words + skv_words + sbias_words + 64
        self.storage = None

    @cute.jit
    def __call__(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        B: cutlass.Int32,
        H: cutlass.Int32,
        TQ: cutlass.Int32,
        TK: cutlass.Int32,
        D: cutlass.Int32,
        NUM_B: cutlass.Int32,
        NQ: cutlass.Int32,
        G: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        sq0: cutlass.Int64,
        sq1: cutlass.Int64,
        sq2: cutlass.Int64,
        sq3: cutlass.Int64,
        sk0: cutlass.Int64,
        sk1: cutlass.Int64,
        sk2: cutlass.Int64,
        sk3: cutlass.Int64,
        sv0: cutlass.Int64,
        sv1: cutlass.Int64,
        sv2: cutlass.Int64,
        sv3: cutlass.Int64,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        sb3: cutlass.Int64,
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_flash_smem(self.words)
        self.kernel(
            q_ptr, k_ptr, v_ptr, bias_ptr, mask_ptr, out_ptr,
            B, H, TQ, TK, D, NUM_B, NQ, G, scale, mask_value,
            sq0, sq1, sq2, sq3, sk0, sk1, sk2, sk3, sv0, sv1, sv2, sv3,
            sb0, sb1, sb2, sb3, sm0, sm1, so0, so1, so2, so3,
        ).launch(grid=[grid_x, grid_y, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        B: cutlass.Int32,
        H: cutlass.Int32,
        TQ: cutlass.Int32,
        TK: cutlass.Int32,
        D: cutlass.Int32,
        NUM_B: cutlass.Int32,
        NQ: cutlass.Int32,
        G: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        sq0: cutlass.Int64,
        sq1: cutlass.Int64,
        sq2: cutlass.Int64,
        sq3: cutlass.Int64,
        sk0: cutlass.Int64,
        sk1: cutlass.Int64,
        sk2: cutlass.Int64,
        sk3: cutlass.Int64,
        sv0: cutlass.Int64,
        sv1: cutlass.Int64,
        sv2: cutlass.Int64,
        sv3: cutlass.Int64,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        sb3: cutlass.Int64,
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_x, pid_y, _ = cute.arch.block_idx()

        pid_q, blk_or_b, h = _compute_tile_coords(pid_x, pid_y, H, NUM_B, NQ, G, self.grouped)
        q0 = pid_q * _BQ
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        gid = lane >> 2
        tid = lane & 3

        h64 = cutlass.Int64(h)
        neg_inf = i32_as_f32(cutlass.Int32(_NEGINF_BITS))
        flt_min = cutlass.Float32(constants.FLOAT32_MIN)
        log2_e = cutlass.Float32(constants.LOG2_E)
        qk_scale = scale * log2_e
        add_mask = mask_value * log2_e

        if cutlass.const_expr(self.rows > 1):
            b_base = blk_or_b * self.rows
            rem_b = B - b_base
            count = cutlass.Int32(cutlass.select_(rem_b < self.rows, rem_b, cutlass.Int32(self.rows)))
        else:
            b_base = blk_or_b
            count = cutlass.Int32(1)

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sq_stride_words = _BQ * self.d_stride_u32
        sq_base_u32 = smem_u32
        skv_u32 = smem_u32 + (self.rows * sq_stride_words) * 4
        sk_words = _BK_16 * self.d_stride_u32
        sv_words = self.d_pad * self.v_stride_u32
        skv_words = sk_words if sk_words >= sv_words else sv_words
        sbias_u32 = skv_u32 + skv_words * 4
        use_sbias = (self.rows > 1) or self.has_bias
        sbias_words = (_BQ * self.bias_stride_f32) if use_sbias else 0
        smask_u32 = sbias_u32 + sbias_words * 4

        # Preload Q[r] tiles into sQ
        q_elems = _BQ * self.d_pad
        q_iters = (q_elems + _THREADS - 1) // _THREADS
        for p_r in cutlass.range_constexpr(self.rows):
            p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
            p_qb = q_ptr + (cutlass.Int64(p_br) * sq0 + h64 * sq1) * cutlass.Int64(2)
            sq_r = sq_base_u32 + (p_r * sq_stride_words) * 4
            for p_it in cutlass.range_constexpr(q_iters):
                p_flat = tidx + p_it * _THREADS
                if p_flat < q_elems:
                    p_qr = p_flat // self.d_pad
                    p_qd = p_flat % self.d_pad
                    p_qg = q0 + p_qr
                    p_vq = cutlass.Float32(0.0)
                    if p_qg < TQ and p_qd < D:
                        p_vq = ld_elem_f32(
                            p_qb + (cutlass.Int64(p_qg) * sq2 + cutlass.Int64(p_qd) * sq3) * cutlass.Int64(2),
                            self.in_dt,
                        )
                    st_shared_half_from_f32(sq_r + (p_qr * (self.d_stride_u32 * 2) + p_qd) * 2, p_vq, self.in_dt)

        cute.arch.sync_threads()

        # Accumulators in RMEM across r in [0..rows-1]
        d_n8 = self.d_tiles * 2
        acc_stride = d_n8 * 4
        acc_o = cute.make_rmem_tensor((self.rows * acc_stride,), cutlass.Float32)
        m_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
        l_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
        acc_o.fill(0.0)
        for ri in cutlass.range_constexpr(self.rows * 2):
            m_reg[ri] = neg_inf
        l_reg.fill(0.0)

        k_tiles = (TK + _BK_16 - 1) // _BK_16
        kv_elems = _BK_16 * self.d_pad
        kv_iters = (kv_elems + _THREADS - 1) // _THREADS

        for k_blk in cutlass.range(k_tiles, unroll=1):
            k0 = k_blk * _BK_16

            # Cache shared bias tile [64, 64] into sBias once per k_blk if bias is present
            if cutlass.const_expr(self.has_bias):
                # Read bias from b0 (if batch stride == 0 it serves all R entries; if R == 1 it is exact b0)
                bb = bias_ptr + (cutlass.Int64(b_base) * sb0 + h64 * sb1) * cutlass.Int64(self.bias_bytes)
                for it in cutlass.range_constexpr(32):  # 64 * 64 / 128 = 32
                    flat = tidx + it * _THREADS
                    qr = flat // _BK_16
                    kc = flat % _BK_16
                    qg = q0 + qr
                    kg = k0 + kc
                    bv = cutlass.Float32(0.0)
                    if qg < TQ and kg < TK:
                        bv = ld_elem_f32(
                            bb + (cutlass.Int64(qg) * sb2 + cutlass.Int64(kg) * sb3) * cutlass.Int64(self.bias_bytes),
                            self.bias_dt,
                        )
                    st_shared_f32(sbias_u32 + (qr * self.bias_stride_f32 + kc) * 4, bv)

            for r_idx in cutlass.range_constexpr(self.rows):
                br = b_base + cutlass.Int32(cutlass.select_(r_idx < count, cutlass.Int32(r_idx), count - 1))
                br64 = cutlass.Int64(br)
                kb = k_ptr + (br64 * sk0 + h64 * sk1) * cutlass.Int64(2)
                vb = v_ptr + (br64 * sv0 + h64 * sv1) * cutlass.Int64(2)
                mb = mask_ptr + br64 * sm0

                # Load K[64, d_pad] into sK and key_mask[64] into sMask
                for it_k in cutlass.range_constexpr(kv_iters):
                    flat_k = tidx + it_k * _THREADS
                    if flat_k < kv_elems:
                        kr_k = flat_k // self.d_pad
                        kd_k = flat_k % self.d_pad
                        kg_k = k0 + kr_k
                        vk = cutlass.Float32(0.0)
                        if kg_k < TK and kd_k < D:
                            vk = ld_elem_f32(
                                kb + (cutlass.Int64(kg_k) * sk2 + cutlass.Int64(kd_k) * sk3) * cutlass.Int64(2),
                                self.in_dt,
                            )
                        st_shared_half_from_f32(skv_u32 + (kr_k * (self.d_stride_u32 * 2) + kd_k) * 2, vk, self.in_dt)

                if cutlass.const_expr(self.has_mask):
                    if tidx < _BK_16:
                        kg_m = k0 + tidx
                        keep_i = cutlass.Int32(0)
                        if kg_m < TK:
                            kv_u8 = ld_global_u8(mb + cutlass.Int64(kg_m) * sm1)
                            if kv_u8 != 0:
                                keep_i = cutlass.Int32(1)
                        st_shared_f32(smask_u32 + tidx * 4, i32_as_f32(keep_i))

                cute.arch.sync_threads()

                # Compute S = Q @ K^T [16, 64] -> 8 n8 tiles = 32 score registers per lane
                scores = cute.make_rmem_tensor((32,), cutlass.Float32)
                scores.fill(0.0)
                sq_w = sq_base_u32 + (r_idx * sq_stride_words + warp * 16 * self.d_stride_u32) * 4
                for d_tile in cutlass.range_constexpr(self.d_tiles):
                    d_u32 = d_tile * 8
                    a0 = ld_shared_b32(sq_w + (gid * self.d_stride_u32 + d_u32 + tid) * 4)
                    a1 = ld_shared_b32(sq_w + ((gid + 8) * self.d_stride_u32 + d_u32 + tid) * 4)
                    a2 = ld_shared_b32(sq_w + (gid * self.d_stride_u32 + d_u32 + tid + 4) * 4)
                    a3 = ld_shared_b32(sq_w + ((gid + 8) * self.d_stride_u32 + d_u32 + tid + 4) * 4)
                    for kj in cutlass.range_constexpr(8):
                        sk_row = kj * 8 + gid
                        b0 = ld_shared_b32(skv_u32 + (sk_row * self.d_stride_u32 + d_u32 + tid) * 4)
                        b1 = ld_shared_b32(skv_u32 + (sk_row * self.d_stride_u32 + d_u32 + tid + 4) * 4)
                        base = kj * 4
                        s0, s1, s2, s3 = mma_m16n8k16_f32(
                            self.in_dt, a0, a1, a2, a3, b0, b1,
                            scores[base + 0], scores[base + 1], scores[base + 2], scores[base + 3],
                        )
                        scores[base + 0], scores[base + 1], scores[base + 2], scores[base + 3] = s0, s1, s2, s3

                # Sync before overwriting sKV with transposed sV
                cute.arch.sync_threads()

                for it_v in cutlass.range_constexpr(kv_iters):
                    flat_v = tidx + it_v * _THREADS
                    if flat_v < kv_elems:
                        kr_v = flat_v // self.d_pad
                        kd_v = flat_v % self.d_pad
                        kg_v = k0 + kr_v
                        vv = cutlass.Float32(0.0)
                        if kg_v < TK and kd_v < D:
                            vv = ld_elem_f32(
                                vb + (cutlass.Int64(kg_v) * sv2 + cutlass.Int64(kd_v) * sv3) * cutlass.Int64(2),
                                self.in_dt,
                            )
                        # Store V transposed as [kd, kr]
                        st_shared_half_from_f32(skv_u32 + (kd_v * (self.v_stride_u32 * 2) + kr_v) * 2, vv, self.in_dt)

                # Apply scale, bias, mask, and bounds on scores while V loads
                row_lo_loc = warp * 16 + gid
                row_hi_loc = row_lo_loc + 8
                rmax0 = neg_inf
                rmax1 = neg_inf
                for kj in cutlass.range_constexpr(8):
                    base = kj * 4
                    k_loc0 = kj * 8 + 2 * tid
                    k_loc1 = k_loc0 + 1
                    kg0 = k0 + k_loc0
                    kg1 = k0 + k_loc1

                    sv00 = scores[base + 0] * qk_scale
                    sv01 = scores[base + 1] * qk_scale
                    sv10 = scores[base + 2] * qk_scale
                    sv11 = scores[base + 3] * qk_scale

                    if cutlass.const_expr(self.has_bias):
                        b00 = ld_shared_f32(sbias_u32 + (row_lo_loc * self.bias_stride_f32 + k_loc0) * 4) * log2_e
                        b01 = ld_shared_f32(sbias_u32 + (row_lo_loc * self.bias_stride_f32 + k_loc1) * 4) * log2_e
                        b10 = ld_shared_f32(sbias_u32 + (row_hi_loc * self.bias_stride_f32 + k_loc0) * 4) * log2_e
                        b11 = ld_shared_f32(sbias_u32 + (row_hi_loc * self.bias_stride_f32 + k_loc1) * 4) * log2_e
                        sv00 = sv00 + b00
                        sv01 = sv01 + b01
                        sv10 = sv10 + b10
                        sv11 = sv11 + b11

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

                    if kg0 >= TK:
                        sv00 = neg_inf
                        sv10 = neg_inf
                    if kg1 >= TK:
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
                m_prev0 = m_reg[r_idx * 2 + 0]
                m_prev1 = m_reg[r_idx * 2 + 1]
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
                for kj in cutlass.range_constexpr(8):
                    base = kj * 4
                    sv00 = scores[base + 0]
                    sv01 = scores[base + 1]
                    sv10 = scores[base + 2]
                    sv11 = scores[base + 3]
                    p00 = cutlass.Float32(cutlass.select_(all_inf0, 0.0, exp2_f32(sv00 - m_new0)))
                    p01 = cutlass.Float32(cutlass.select_(all_inf0, 0.0, exp2_f32(sv01 - m_new0)))
                    p10 = cutlass.Float32(cutlass.select_(all_inf1, 0.0, exp2_f32(sv10 - m_new1)))
                    p11 = cutlass.Float32(cutlass.select_(all_inf1, 0.0, exp2_f32(sv11 - m_new1)))
                    scores[base + 0] = p00
                    scores[base + 1] = p01
                    scores[base + 2] = p10
                    scores[base + 3] = p11
                    rsum0 = rsum0 + p00 + p01
                    rsum1 = rsum1 + p10 + p11

                l_reg[r_idx * 2 + 0] = l_reg[r_idx * 2 + 0] * alpha0 + quad_sum_f32(rsum0)
                l_reg[r_idx * 2 + 1] = l_reg[r_idx * 2 + 1] * alpha1 + quad_sum_f32(rsum1)
                m_reg[r_idx * 2 + 0] = m_new0
                m_reg[r_idx * 2 + 1] = m_new1

                acc_base = r_idx * acc_stride
                for dj in cutlass.range_constexpr(d_n8):
                    db = acc_base + dj * 4
                    acc_o[db + 0] = acc_o[db + 0] * alpha0
                    acc_o[db + 1] = acc_o[db + 1] * alpha0
                    acc_o[db + 2] = acc_o[db + 2] * alpha1
                    acc_o[db + 3] = acc_o[db + 3] * alpha1

                # Wait for sV stores before P @ V MMA
                cute.arch.sync_threads()

                for ks in cutlass.range_constexpr(4):
                    b_lo = (ks * 2) * 4
                    b_hi = (ks * 2 + 1) * 4
                    pa0 = pack_halfx2_f32(scores[b_lo + 0], scores[b_lo + 1], self.in_dt)
                    pa1 = pack_halfx2_f32(scores[b_lo + 2], scores[b_lo + 3], self.in_dt)
                    pa2 = pack_halfx2_f32(scores[b_hi + 0], scores[b_hi + 1], self.in_dt)
                    pa3 = pack_halfx2_f32(scores[b_hi + 2], scores[b_hi + 3], self.in_dt)
                    k_u32 = ks * 8
                    for dj in cutlass.range_constexpr(d_n8):
                        sn = dj * 8 + gid
                        vb0 = ld_shared_b32(skv_u32 + (sn * self.v_stride_u32 + k_u32 + tid) * 4)
                        vb1 = ld_shared_b32(skv_u32 + (sn * self.v_stride_u32 + k_u32 + tid + 4) * 4)
                        db = acc_base + dj * 4
                        do0, do1, do2, do3 = mma_m16n8k16_f32(
                            self.in_dt, pa0, pa1, pa2, pa3, vb0, vb1,
                            acc_o[db + 0], acc_o[db + 1], acc_o[db + 2], acc_o[db + 3],
                        )
                        acc_o[db + 0], acc_o[db + 1], acc_o[db + 2], acc_o[db + 3] = do0, do1, do2, do3

                cute.arch.sync_threads()

        # Epilogue: out[r] = acc_o[r] / l[r]
        q_row_lo = q0 + warp * 16 + gid
        q_row_hi = q_row_lo + 8
        for ep_r in cutlass.range_constexpr(self.rows):
            if ep_r < count:
                ep_br64 = cutlass.Int64(b_base + ep_r)
                ob = out_ptr + (ep_br64 * so0 + h64 * so1) * cutlass.Int64(2)
                lv0 = l_reg[ep_r * 2 + 0]
                lv1 = l_reg[ep_r * 2 + 1]
                inv_l0 = cutlass.Float32(cutlass.select_(lv0 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv0), 0.0))
                inv_l1 = cutlass.Float32(cutlass.select_(lv1 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv1), 0.0))
                ep_acc_base = ep_r * acc_stride
                for ep_dj in cutlass.range_constexpr(d_n8):
                    d0 = ep_dj * 8 + 2 * tid
                    d1 = d0 + 1
                    ep_db = ep_acc_base + ep_dj * 4
                    if q_row_lo < TQ:
                        rptr_lo = ob + cutlass.Int64(q_row_lo) * so2 * cutlass.Int64(2)
                        if d0 < D:
                            st_elem_f32(rptr_lo + cutlass.Int64(d0) * so3 * cutlass.Int64(2), acc_o[ep_db + 0] * inv_l0, self.out_dt)
                        if d1 < D:
                            st_elem_f32(rptr_lo + cutlass.Int64(d1) * so3 * cutlass.Int64(2), acc_o[ep_db + 1] * inv_l0, self.out_dt)
                    if q_row_hi < TQ:
                        rptr_hi = ob + cutlass.Int64(q_row_hi) * so2 * cutlass.Int64(2)
                        if d0 < D:
                            st_elem_f32(rptr_hi + cutlass.Int64(d0) * so3 * cutlass.Int64(2), acc_o[ep_db + 2] * inv_l1, self.out_dt)
                        if d1 < D:
                            st_elem_f32(rptr_hi + cutlass.Int64(d1) * so3 * cutlass.Int64(2), acc_o[ep_db + 3] * inv_l1, self.out_dt)


class _FlashFwd32Kernel:
    """FP32 FlashAttention (``BLOCK_Q=64, BLOCK_K=32``) supporting ``allow_tf32`` (MMA) or IEEE FMA."""

    def __init__(
        self,
        bias_dt: int,
        d_tiles: int,
        allow_tf32: bool,
        has_bias: bool,
        has_mask: bool,
        additive: bool,
        grouped: bool,
    ):
        self.bias_dt = int(bias_dt)
        self.d_tiles = int(d_tiles)
        self.d_pad = self.d_tiles * 16
        self.allow_tf32 = bool(allow_tf32)
        self.has_bias = bool(has_bias)
        self.has_mask = bool(has_mask)
        self.additive = bool(additive)
        self.grouped = bool(grouped)
        self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2

        self.d_stride = self.d_pad + 4  # 16B aligned floats per row
        self.v_stride_tf32 = _BK_32 + 4  # 36 floats ([d, k] transposed)
        self.v_stride_ieee = self.d_pad + 4  # [k, d] row-major for v4 loads

        sq_words = _BQ * self.d_stride
        sk_words = _BK_32 * self.d_stride
        sv_words = (self.d_pad * self.v_stride_tf32) if self.allow_tf32 else (_BK_32 * self.v_stride_ieee)
        skv_words = sk_words if sk_words >= sv_words else sv_words
        sp_words = (_BQ * (_BK_32 + 4)) if self.allow_tf32 else 0  # sP for TF32 P @ V mma_m16n8k8
        self.words = sq_words + skv_words + sp_words + 64
        self.storage = None

    @cute.jit
    def __call__(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        H: cutlass.Int32,
        TQ: cutlass.Int32,
        TK: cutlass.Int32,
        D: cutlass.Int32,
        NUM_B: cutlass.Int32,
        NQ: cutlass.Int32,
        G: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        sq0: cutlass.Int64,
        sq1: cutlass.Int64,
        sq2: cutlass.Int64,
        sq3: cutlass.Int64,
        sk0: cutlass.Int64,
        sk1: cutlass.Int64,
        sk2: cutlass.Int64,
        sk3: cutlass.Int64,
        sv0: cutlass.Int64,
        sv1: cutlass.Int64,
        sv2: cutlass.Int64,
        sv3: cutlass.Int64,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        sb3: cutlass.Int64,
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = _make_flash_smem(self.words)
        self.kernel(
            q_ptr, k_ptr, v_ptr, bias_ptr, mask_ptr, out_ptr,
            H, TQ, TK, D, NUM_B, NQ, G, scale, mask_value,
            sq0, sq1, sq2, sq3, sk0, sk1, sk2, sk3, sv0, sv1, sv2, sv3,
            sb0, sb1, sb2, sb3, sm0, sm1, so0, so1, so2, so3,
        ).launch(grid=[grid_x, grid_y, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        bias_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        H: cutlass.Int32,
        TQ: cutlass.Int32,
        TK: cutlass.Int32,
        D: cutlass.Int32,
        NUM_B: cutlass.Int32,
        NQ: cutlass.Int32,
        G: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        sq0: cutlass.Int64,
        sq1: cutlass.Int64,
        sq2: cutlass.Int64,
        sq3: cutlass.Int64,
        sk0: cutlass.Int64,
        sk1: cutlass.Int64,
        sk2: cutlass.Int64,
        sk3: cutlass.Int64,
        sv0: cutlass.Int64,
        sv1: cutlass.Int64,
        sv2: cutlass.Int64,
        sv3: cutlass.Int64,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        sb3: cutlass.Int64,
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_x, pid_y, _ = cute.arch.block_idx()

        pid_q, b, h = _compute_tile_coords(pid_x, pid_y, H, NUM_B, NQ, G, self.grouped)
        q0 = pid_q * _BQ
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        gid = lane >> 2
        tid = lane & 3

        b64 = cutlass.Int64(b)
        h64 = cutlass.Int64(h)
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

        # Load Q[64, d_pad] into sQ
        qb = q_ptr + (b64 * sq0 + h64 * sq1) * cutlass.Int64(4)
        q_elems = _BQ * self.d_pad
        q_iters = (q_elems + _THREADS - 1) // _THREADS
        for it in cutlass.range_constexpr(q_iters):
            flat = tidx + it * _THREADS
            if flat < q_elems:
                qr = flat // self.d_pad
                qd = flat % self.d_pad
                qg = q0 + qr
                vq = cutlass.Float32(0.0)
                if qg < TQ and qd < D:
                    vq = ld_elem_f32(
                        qb + (cutlass.Int64(qg) * sq2 + cutlass.Int64(qd) * sq3) * cutlass.Int64(4),
                        DTYPE_FP32,
                    )
                st_shared_f32(sq_u32 + (qr * self.d_stride + qd) * 4, vq)

        cute.arch.sync_threads()

        kb = k_ptr + (b64 * sk0 + h64 * sk1) * cutlass.Int64(4)
        vb = v_ptr + (b64 * sv0 + h64 * sv1) * cutlass.Int64(4)
        bb = bias_ptr + (b64 * sb0 + h64 * sb1) * cutlass.Int64(self.bias_bytes)
        mb = mask_ptr + b64 * sm0
        ob = out_ptr + (b64 * so0 + h64 * so1) * cutlass.Int64(4)

        m_prev0 = neg_inf
        m_prev1 = neg_inf
        l_acc0 = cutlass.Float32(0.0)
        l_acc1 = cutlass.Float32(0.0)
        d_n8 = self.d_tiles * 2
        acc_o = cute.make_rmem_tensor((d_n8 * 4,), cutlass.Float32)
        acc_o.fill(0.0)

        k_tiles = (TK + _BK_32 - 1) // _BK_32
        kv_elems = _BK_32 * self.d_pad
        kv_iters = (kv_elems + _THREADS - 1) // _THREADS

        for k_blk in cutlass.range(k_tiles, unroll=1):
            k0 = k_blk * _BK_32

            # Load K[32, d_pad] into sK + mask[32] into sMask
            for it_k in cutlass.range_constexpr(kv_iters):
                flat_k = tidx + it_k * _THREADS
                if flat_k < kv_elems:
                    kr_k = flat_k // self.d_pad
                    kd_k = flat_k % self.d_pad
                    kg_k = k0 + kr_k
                    vk = cutlass.Float32(0.0)
                    if kg_k < TK and kd_k < D:
                        vk = ld_elem_f32(
                            kb + (cutlass.Int64(kg_k) * sk2 + cutlass.Int64(kd_k) * sk3) * cutlass.Int64(4),
                            DTYPE_FP32,
                        )
                    st_shared_f32(skv_u32 + (kr_k * self.d_stride + kd_k) * 4, vk)

            if cutlass.const_expr(self.has_mask):
                if tidx < _BK_32:
                    kg_m = k0 + tidx
                    keep_i = cutlass.Int32(0)
                    if kg_m < TK:
                        if ld_global_u8(mb + cutlass.Int64(kg_m) * sm1) != 0:
                            keep_i = cutlass.Int32(1)
                    st_shared_f32(smask_u32 + tidx * 4, i32_as_f32(keep_i))

            cute.arch.sync_threads()

            # Compute Q @ K^T [16, 32] -> 4 n8 tiles = 16 floats
            scores = cute.make_rmem_tensor((16,), cutlass.Float32)
            scores.fill(0.0)
            sq_w = sq_u32 + (warp * 16 * self.d_stride) * 4

            if cutlass.const_expr(self.allow_tf32):
                k8_steps = self.d_pad // 8
                for dk in cutlass.range_constexpr(k8_steps):
                    d_off = dk * 8
                    a0 = f32_to_tf32_bits(ld_shared_f32(sq_w + (gid * self.d_stride + d_off + tid) * 4))
                    a1 = f32_to_tf32_bits(ld_shared_f32(sq_w + ((gid + 8) * self.d_stride + d_off + tid) * 4))
                    a2 = f32_to_tf32_bits(ld_shared_f32(sq_w + (gid * self.d_stride + d_off + tid + 4) * 4))
                    a3 = f32_to_tf32_bits(ld_shared_f32(sq_w + ((gid + 8) * self.d_stride + d_off + tid + 4) * 4))
                    for kj in cutlass.range_constexpr(4):
                        sk_row = kj * 8 + gid
                        b0 = f32_to_tf32_bits(ld_shared_f32(skv_u32 + (sk_row * self.d_stride + d_off + tid) * 4))
                        b1 = f32_to_tf32_bits(ld_shared_f32(skv_u32 + (sk_row * self.d_stride + d_off + tid + 4) * 4))
                        base = kj * 4
                        s0, s1, s2, s3 = mma_m16n8k8_tf32_f32(
                            a0, a1, a2, a3, b0, b1,
                            scores[base + 0], scores[base + 1], scores[base + 2], scores[base + 3],
                        )
                        scores[base + 0], scores[base + 1], scores[base + 2], scores[base + 3] = s0, s1, s2, s3
            else:
                # Exact IEEE FP32 Q @ K^T matching m16n8 score coordinates (row=gid/gid+8, k=kj*8+2*tid/+1)
                for kj in cutlass.range_constexpr(4):
                    k_loc0 = kj * 8 + 2 * tid
                    k_loc1 = k_loc0 + 1
                    base = kj * 4
                    acc00 = cutlass.Float32(0.0)
                    acc01 = cutlass.Float32(0.0)
                    acc10 = cutlass.Float32(0.0)
                    acc11 = cutlass.Float32(0.0)
                    for dd in cutlass.range_constexpr(self.d_pad):
                        if dd < D:
                            ql = ld_shared_f32(sq_w + (gid * self.d_stride + dd) * 4)
                            qh = ld_shared_f32(sq_w + ((gid + 8) * self.d_stride + dd) * 4)
                            kl = ld_shared_f32(skv_u32 + (k_loc0 * self.d_stride + dd) * 4)
                            kh = ld_shared_f32(skv_u32 + (k_loc1 * self.d_stride + dd) * 4)
                            acc00 = acc00 + ql * kl
                            acc01 = acc01 + ql * kh
                            acc10 = acc10 + qh * kl
                            acc11 = acc11 + qh * kh
                    scores[base + 0] = acc00
                    scores[base + 1] = acc01
                    scores[base + 2] = acc10
                    scores[base + 3] = acc11

            cute.arch.sync_threads()

            # Load V[32, d_pad] into sKV
            for it_v in cutlass.range_constexpr(kv_iters):
                flat_v = tidx + it_v * _THREADS
                if flat_v < kv_elems:
                    kr_v = flat_v // self.d_pad
                    kd_v = flat_v % self.d_pad
                    kg_v = k0 + kr_v
                    vv = cutlass.Float32(0.0)
                    if kg_v < TK and kd_v < D:
                        vv = ld_elem_f32(
                            vb + (cutlass.Int64(kg_v) * sv2 + cutlass.Int64(kd_v) * sv3) * cutlass.Int64(4),
                            DTYPE_FP32,
                        )
                    if cutlass.const_expr(self.allow_tf32):
                        st_shared_f32(skv_u32 + (kd_v * self.v_stride_tf32 + kr_v) * 4, vv)
                    else:
                        st_shared_f32(skv_u32 + (kr_v * self.v_stride_ieee + kd_v) * 4, vv)

            row_lo_loc = warp * 16 + gid
            row_hi_loc = row_lo_loc + 8
            qg_lo = q0 + row_lo_loc
            qg_hi = q0 + row_hi_loc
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

                if cutlass.const_expr(self.has_bias):
                    if qg_lo < TQ:
                        r_bb_lo = bb + cutlass.Int64(qg_lo) * sb2 * cutlass.Int64(self.bias_bytes)
                        if kg0 < TK:
                            sv00 = sv00 + ld_elem_f32(
                                r_bb_lo + cutlass.Int64(kg0) * sb3 * cutlass.Int64(self.bias_bytes), self.bias_dt
                            ) * log2_e
                        if kg1 < TK:
                            sv01 = sv01 + ld_elem_f32(
                                r_bb_lo + cutlass.Int64(kg1) * sb3 * cutlass.Int64(self.bias_bytes), self.bias_dt
                            ) * log2_e
                    if qg_hi < TQ:
                        r_bb_hi = bb + cutlass.Int64(qg_hi) * sb2 * cutlass.Int64(self.bias_bytes)
                        if kg0 < TK:
                            sv10 = sv10 + ld_elem_f32(
                                r_bb_hi + cutlass.Int64(kg0) * sb3 * cutlass.Int64(self.bias_bytes), self.bias_dt
                            ) * log2_e
                        if kg1 < TK:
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

                if kg0 >= TK:
                    sv00 = neg_inf
                    sv10 = neg_inf
                if kg1 >= TK:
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
                    a3 = f32_to_tf32_bits(ld_shared_f32(sp_w + ((gid + 8) * (_BK_32 + 4) + k_off + tid + 4) * 4))
                    for dj in cutlass.range_constexpr(d_n8):
                        sn = dj * 8 + gid
                        b0 = f32_to_tf32_bits(ld_shared_f32(skv_u32 + (sn * self.v_stride_tf32 + k_off + tid) * 4))
                        b1 = f32_to_tf32_bits(ld_shared_f32(skv_u32 + (sn * self.v_stride_tf32 + k_off + tid + 4) * 4))
                        db = dj * 4
                        do0, do1, do2, do3 = mma_m16n8k8_tf32_f32(
                            a0, a1, a2, a3, b0, b1,
                            acc_o[db + 0], acc_o[db + 1], acc_o[db + 2], acc_o[db + 3],
                        )
                        acc_o[db + 0], acc_o[db + 1], acc_o[db + 2], acc_o[db + 3] = do0, do1, do2, do3
            else:
                # IEEE FP32 P @ V: warp broadcasts each p_val across the 4-lane quad, coalesced reads across V
                for kj in cutlass.range_constexpr(4):
                    base = kj * 4
                    p00 = scores[base + 0]
                    p01 = scores[base + 1]
                    p10 = scores[base + 2]
                    p11 = scores[base + 3]
                    for src_tid in cutlass.range_constexpr(4):
                        src_lane = gid * 4 + src_tid
                        kk0 = kj * 8 + 2 * src_tid
                        kk1 = kk0 + 1
                        w_lo0 = shfl_idx_f32(p00, src_lane)
                        w_lo1 = shfl_idx_f32(p01, src_lane)
                        w_hi0 = shfl_idx_f32(p10, src_lane)
                        w_hi1 = shfl_idx_f32(p11, src_lane)
                        for dj in cutlass.range_constexpr(d_n8):
                            d0 = dj * 8 + 2 * tid
                            d1 = d0 + 1
                            db = dj * 4
                            v00 = ld_shared_f32(skv_u32 + (kk0 * self.v_stride_ieee + d0) * 4)
                            v01 = ld_shared_f32(skv_u32 + (kk0 * self.v_stride_ieee + d1) * 4)
                            v10 = ld_shared_f32(skv_u32 + (kk1 * self.v_stride_ieee + d0) * 4)
                            v11 = ld_shared_f32(skv_u32 + (kk1 * self.v_stride_ieee + d1) * 4)
                            acc_o[db + 0] = acc_o[db + 0] + w_lo0 * v00 + w_lo1 * v10
                            acc_o[db + 1] = acc_o[db + 1] + w_lo0 * v01 + w_lo1 * v11
                            acc_o[db + 2] = acc_o[db + 2] + w_hi0 * v00 + w_hi1 * v10
                            acc_o[db + 3] = acc_o[db + 3] + w_hi0 * v01 + w_hi1 * v11

            cute.arch.sync_threads()

        inv_l0 = cutlass.Float32(cutlass.select_(l_acc0 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), l_acc0), 0.0))
        inv_l1 = cutlass.Float32(cutlass.select_(l_acc1 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), l_acc1), 0.0))
        q_row_lo = q0 + warp * 16 + gid
        q_row_hi = q_row_lo + 8
        for ep_dj in cutlass.range_constexpr(d_n8):
            ep_d0 = ep_dj * 8 + 2 * tid
            ep_d1 = ep_d0 + 1
            ep_db = ep_dj * 4
            if q_row_lo < TQ:
                rptr_lo = ob + cutlass.Int64(q_row_lo) * so2 * cutlass.Int64(4)
                if ep_d0 < D:
                    st_elem_f32(rptr_lo + cutlass.Int64(ep_d0) * so3 * cutlass.Int64(4), acc_o[ep_db + 0] * inv_l0, DTYPE_FP32)
                if ep_d1 < D:
                    st_elem_f32(rptr_lo + cutlass.Int64(ep_d1) * so3 * cutlass.Int64(4), acc_o[ep_db + 1] * inv_l0, DTYPE_FP32)
            if q_row_hi < TQ:
                rptr_hi = ob + cutlass.Int64(q_row_hi) * so2 * cutlass.Int64(4)
                if ep_d0 < D:
                    st_elem_f32(rptr_hi + cutlass.Int64(ep_d0) * so3 * cutlass.Int64(4), acc_o[ep_db + 2] * inv_l1, DTYPE_FP32)
                if ep_d1 < D:
                    st_elem_f32(rptr_hi + cutlass.Int64(ep_d1) * so3 * cutlass.Int64(4), acc_o[ep_db + 3] * inv_l1, DTYPE_FP32)


class _StageBiasFp16CuteKernel:
    """Pure CuTe DSL kernel staging ``bias / scale`` into ``[H, n_qt, n_kt, 4, 2, 2, 128, 4]`` Int32."""

    def __init__(self, bias_dt: int, has_key_valid: bool):
        self.bias_dt = int(bias_dt)
        self.has_key_valid = bool(has_key_valid)
        self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2

    @cute.jit
    def __call__(
        self,
        bias_ptr: cutlass.Int64,
        kv_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        N: cutlass.Int32,
        n_qt: cutlass.Int32,
        n_kt: cutlass.Int32,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        inv_scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            bias_ptr, kv_ptr, out_ptr, N, n_qt, n_kt, sb0, sb1, sb2, inv_scale
        ).launch(grid=[grid_x, grid_y, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        bias_ptr: cutlass.Int64,
        kv_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        N: cutlass.Int32,
        n_qt: cutlass.Int32,
        n_kt: cutlass.Int32,
        sb0: cutlass.Int64,
        sb1: cutlass.Int64,
        sb2: cutlass.Int64,
        inv_scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_hq, pid_ktc, _ = cute.arch.block_idx()

        h = pid_hq // n_qt
        qt = pid_hq % n_qt
        kt = pid_ktc // 4
        c = pid_ktc % 4

        w = tidx // 32
        lane = tidx & 31
        lr = lane >> 2
        lc = lane & 3

        neg_inf = i32_as_f32(cutlass.Int32(_NEGINF_BITS))
        pos_inf = i32_as_f32(cutlass.Int32(_POSINF_BITS))
        fp16_max = cutlass.Float32(65504.0)
        b_head = bias_ptr + cutlass.Int64(h) * sb0 * cutlass.Int64(self.bias_bytes)
        step_off = (cutlass.Int64(pid_hq) * cutlass.Int64(n_kt) + cutlass.Int64(kt)) * cutlass.Int64(8192)

        for jg in cutlass.range_constexpr(2):
            k_base = kt * _SM90_KEY_TILE + c * 32 + jg * 16 + 2 * lc
            k00 = k_base
            k01 = k_base + 1
            k10 = k_base + 8
            k11 = k_base + 9

            kv00 = k00 < N
            kv01 = k01 < N
            kv10 = k10 < N
            kv11 = k11 < N
            if cutlass.const_expr(self.has_key_valid):
                if kv00:
                    kv00 = ld_global_u8(kv_ptr + cutlass.Int64(k00)) != 0
                if kv01:
                    kv01 = ld_global_u8(kv_ptr + cutlass.Int64(k01)) != 0
                if kv10:
                    kv10 = ld_global_u8(kv_ptr + cutlass.Int64(k10)) != 0
                if kv11:
                    kv11 = ld_global_u8(kv_ptr + cutlass.Int64(k11)) != 0

            for h2 in cutlass.range_constexpr(2):
                qloc = 64 * h2 + 16 * w
                q0_idx = qt * _SM90_QUERY_TILE + qloc + lr
                q1_idx = q0_idx + 8
                q0_in = q0_idx < N
                q1_in = q1_idx < N

                # Row 0 (q0_idx): k00..k11
                f00 = cutlass.Float32(0.0)
                f01 = cutlass.Float32(0.0)
                f02 = cutlass.Float32(0.0)
                f03 = cutlass.Float32(0.0)
                if q0_in:
                    row0 = b_head + cutlass.Int64(q0_idx) * sb1 * cutlass.Int64(self.bias_bytes)
                    if not kv00:
                        f00 = neg_inf
                    else:
                        v00 = ld_elem_f32(row0 + cutlass.Int64(k00) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f00 = clamp_f32(v00, -fp16_max, fp16_max) if abs_f32(v00) < pos_inf else v00
                    if not kv01:
                        f01 = neg_inf
                    else:
                        v01 = ld_elem_f32(row0 + cutlass.Int64(k01) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f01 = clamp_f32(v01, -fp16_max, fp16_max) if abs_f32(v01) < pos_inf else v01
                    if not kv10:
                        f02 = neg_inf
                    else:
                        v02 = ld_elem_f32(row0 + cutlass.Int64(k10) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f02 = clamp_f32(v02, -fp16_max, fp16_max) if abs_f32(v02) < pos_inf else v02
                    if not kv11:
                        f03 = neg_inf
                    else:
                        v03 = ld_elem_f32(row0 + cutlass.Int64(k11) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f03 = clamp_f32(v03, -fp16_max, fp16_max) if abs_f32(v03) < pos_inf else v03

                # Row 1 (q1_idx): k00..k11
                f10 = cutlass.Float32(0.0)
                f11 = cutlass.Float32(0.0)
                f12 = cutlass.Float32(0.0)
                f13 = cutlass.Float32(0.0)
                if q1_in:
                    row1 = b_head + cutlass.Int64(q1_idx) * sb1 * cutlass.Int64(self.bias_bytes)
                    if not kv00:
                        f10 = neg_inf
                    else:
                        v10 = ld_elem_f32(row1 + cutlass.Int64(k00) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f10 = clamp_f32(v10, -fp16_max, fp16_max) if abs_f32(v10) < pos_inf else v10
                    if not kv01:
                        f11 = neg_inf
                    else:
                        v11 = ld_elem_f32(row1 + cutlass.Int64(k01) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f11 = clamp_f32(v11, -fp16_max, fp16_max) if abs_f32(v11) < pos_inf else v11
                    if not kv10:
                        f12 = neg_inf
                    else:
                        v12 = ld_elem_f32(row1 + cutlass.Int64(k10) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f12 = clamp_f32(v12, -fp16_max, fp16_max) if abs_f32(v12) < pos_inf else v12
                    if not kv11:
                        f13 = neg_inf
                    else:
                        v13 = ld_elem_f32(row1 + cutlass.Int64(k11) * sb2 * cutlass.Int64(self.bias_bytes), self.bias_dt) * inv_scale
                        f13 = clamp_f32(v13, -fp16_max, fp16_max) if abs_f32(v13) < pos_inf else v13

                # Out words4 order: (j2=0, i=0), (j2=0, i=1), (j2=1, i=0), (j2=1, i=1)
                w0 = pack_f16x2_f32(f00, f01)
                w1 = pack_f16x2_f32(f10, f11)
                w2 = pack_f16x2_f32(f02, f03)
                w3 = pack_f16x2_f32(f12, f13)

                out_elem = step_off + cutlass.Int64((c * 2 + h2) * 1024 + jg * 512 + (32 * w + lane) * 4)
                st_global_v4_b32(out_ptr + out_elem * cutlass.Int64(4), w0, w1, w2, w3)


def _check_rows(q: torch.Tensor, bias: torch.Tensor | None, rows: int) -> None:
    if isinstance(rows, bool) or rows not in _ROWS:
        raise ValueError(f"rows is None or one of {', '.join(map(str, _ROWS))}, not {rows!r}")
    if q.dtype == torch.float32:
        raise NotImplementedError("the rows kernel runs 16-bit inputs only, and float32 keeps _flash_fwd")
    if bias is None or (bias.shape[0] > 1 and bias.stride(0) != 0):
        raise NotImplementedError("the rows kernel needs one bias shared by the batch entries, with batch stride 0")


def launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    scale: float,
    additive: bool,
    mask_value: float,
    block_q: int,
    block_k: int,
    out: torch.Tensor | None = None,
    num_warps: int = constants.FLASH_NUM_WARPS,
    num_stages: int = constants.FLASH_NUM_STAGES,
    allow_tf32: bool = False,
    *,
    batch_group: int | None = None,
    rows: int | None = None,
) -> torch.Tensor:
    """Launch FlashAttention with additive/where mask and optional shared pair bias via pure CuTe DSL."""
    del block_q, block_k, num_warps, num_stages
    if batch_group is not None and (isinstance(batch_group, bool) or not isinstance(batch_group, int) or batch_group < 1):
        raise ValueError(f"batch_group is None or a whole number of 1 or more, not {batch_group!r}")
    if rows is not None:
        _check_rows(q, bias, rows)

    batch, heads, tq, d = (int(x) for x in q.shape)
    tk = int(k.shape[2])
    if out is None:
        out = torch.empty((batch, heads, tq, d), device=q.device, dtype=q.dtype)
    if batch == 0 or heads == 0 or tq == 0 or d == 0:
        return out

    in_dt = dtype_code(q.dtype)
    out_dt = dtype_code(out.dtype)
    has_bias = bias is not None
    bias_dt = dtype_code(bias.dtype) if has_bias else in_dt
    bias_arg = bias if has_bias else q
    bias_strides = bias.stride() if has_bias else (0, 0, 0, 0)

    has_mask = key_mask is not None
    if has_mask:
        mask_arg = key_mask.to(torch.uint8) if key_mask.dtype == torch.bool else key_mask
        mask_strides = mask_arg.stride()
    else:
        mask_arg = q
        mask_strides = (0, 0)

    grouped = batch_group is not None
    g_val = int(batch_group) if grouped else 1
    d_tiles = ceil_div(d, 16)
    nq = ceil_div(tq, _BQ)
    eff_rows = int(rows) if rows is not None else 1
    num_b = ceil_div(batch, eff_rows) if rows is not None else batch
    grid_x = (heads * num_b * nq) if grouped else nq
    grid_y = 1 if grouped else (num_b * heads)
    stream = current_cu_stream(q.device)

    if in_dt == DTYPE_FP32:
        key = ("flash32", bias_dt, d_tiles, bool(allow_tf32), has_bias, has_mask, bool(additive), grouped)
        args = (
            cutlass.Int64(q.data_ptr()),
            cutlass.Int64(k.data_ptr()),
            cutlass.Int64(v.data_ptr()),
            cutlass.Int64(bias_arg.data_ptr()),
            cutlass.Int64(mask_arg.data_ptr()),
            cutlass.Int64(out.data_ptr()),
            cutlass.Int32(heads),
            cutlass.Int32(tq),
            cutlass.Int32(tk),
            cutlass.Int32(d),
            cutlass.Int32(num_b),
            cutlass.Int32(nq),
            cutlass.Int32(g_val),
            cutlass.Float32(float(scale)),
            cutlass.Float32(float(mask_value)),
            cutlass.Int64(q.stride(0)),
            cutlass.Int64(q.stride(1)),
            cutlass.Int64(q.stride(2)),
            cutlass.Int64(q.stride(3)),
            cutlass.Int64(k.stride(0)),
            cutlass.Int64(k.stride(1)),
            cutlass.Int64(k.stride(2)),
            cutlass.Int64(k.stride(3)),
            cutlass.Int64(v.stride(0)),
            cutlass.Int64(v.stride(1)),
            cutlass.Int64(v.stride(2)),
            cutlass.Int64(v.stride(3)),
            cutlass.Int64(bias_strides[0]),
            cutlass.Int64(bias_strides[1]),
            cutlass.Int64(bias_strides[2]),
            cutlass.Int64(bias_strides[3]),
            cutlass.Int64(mask_strides[0]),
            cutlass.Int64(mask_strides[1]),
            cutlass.Int64(out.stride(0)),
            cutlass.Int64(out.stride(1)),
            cutlass.Int64(out.stride(2)),
            cutlass.Int64(out.stride(3)),
            cutlass.Int32(grid_x),
            cutlass.Int32(grid_y),
            stream,
        )
        compiled = get_compiled(
            _COMPILED_FLASH,
            key,
            lambda: _FlashFwd32Kernel(bias_dt, d_tiles, bool(allow_tf32), has_bias, has_mask, bool(additive), grouped),
            *args,
        )
        compiled(*args)
        return out

    key = ("flash16", in_dt, bias_dt, out_dt, d_tiles, eff_rows, has_bias, has_mask, bool(additive), grouped)
    args = (
        cutlass.Int64(q.data_ptr()),
        cutlass.Int64(k.data_ptr()),
        cutlass.Int64(v.data_ptr()),
        cutlass.Int64(bias_arg.data_ptr()),
        cutlass.Int64(mask_arg.data_ptr()),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(batch),
        cutlass.Int32(heads),
        cutlass.Int32(tq),
        cutlass.Int32(tk),
        cutlass.Int32(d),
        cutlass.Int32(num_b),
        cutlass.Int32(nq),
        cutlass.Int32(g_val),
        cutlass.Float32(float(scale)),
        cutlass.Float32(float(mask_value)),
        cutlass.Int64(q.stride(0)),
        cutlass.Int64(q.stride(1)),
        cutlass.Int64(q.stride(2)),
        cutlass.Int64(q.stride(3)),
        cutlass.Int64(k.stride(0)),
        cutlass.Int64(k.stride(1)),
        cutlass.Int64(k.stride(2)),
        cutlass.Int64(k.stride(3)),
        cutlass.Int64(v.stride(0)),
        cutlass.Int64(v.stride(1)),
        cutlass.Int64(v.stride(2)),
        cutlass.Int64(v.stride(3)),
        cutlass.Int64(bias_strides[0]),
        cutlass.Int64(bias_strides[1]),
        cutlass.Int64(bias_strides[2]),
        cutlass.Int64(bias_strides[3]),
        cutlass.Int64(mask_strides[0]),
        cutlass.Int64(mask_strides[1]),
        cutlass.Int64(out.stride(0)),
        cutlass.Int64(out.stride(1)),
        cutlass.Int64(out.stride(2)),
        cutlass.Int64(out.stride(3)),
        cutlass.Int32(grid_x),
        cutlass.Int32(grid_y),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_FLASH,
        key,
        lambda: _FlashFwd16Kernel(in_dt, bias_dt, out_dt, d_tiles, eff_rows, has_bias, has_mask, bool(additive), grouped),
        *args,
    )
    compiled(*args)
    return out


def stage_bias_fp16(
    bias: torch.Tensor,
    inv_scale: float,
    key_valid: torch.Tensor | None,
    staged: torch.Tensor,
) -> torch.Tensor:
    """Stage ``bias * inv_scale`` into ``[H, n_qt, n_kt, 4, 2, 2, 128, 4]`` Int32 via pure CuTe DSL."""
    heads, n, _ = (int(v) for v in bias.shape)
    if heads == 0 or n == 0:
        return staged
    n_qt = ceil_div(n, _SM90_QUERY_TILE)
    n_kt = ceil_div(n, _SM90_KEY_TILE)
    bias_dt = dtype_code(bias.dtype)
    has_kv = key_valid is not None
    kv_arg = key_valid.to(torch.uint8).contiguous() if has_kv else bias
    grid_x = heads * n_qt
    grid_y = n_kt * 4
    stream = current_cu_stream(staged.device)

    key = ("stage_bias_fp16", bias_dt, has_kv)
    args = (
        cutlass.Int64(bias.data_ptr()),
        cutlass.Int64(kv_arg.data_ptr()),
        cutlass.Int64(staged.data_ptr()),
        cutlass.Int32(n),
        cutlass.Int32(n_qt),
        cutlass.Int32(n_kt),
        cutlass.Int64(bias.stride(0)),
        cutlass.Int64(bias.stride(1)),
        cutlass.Int64(bias.stride(2)),
        cutlass.Float32(float(inv_scale)),
        cutlass.Int32(grid_x),
        cutlass.Int32(grid_y),
        stream,
    )
    compiled = get_compiled(
        _COMPILED_FLASH,
        key,
        lambda: _StageBiasFp16CuteKernel(bias_dt, has_kv),
        *args,
    )
    compiled(*args)
    return staged
