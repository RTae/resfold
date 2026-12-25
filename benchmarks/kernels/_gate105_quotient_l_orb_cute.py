"""Pure CUTLASS CuTe DSL 2x2 Quotient-Block ``L_orb`` FlashAttention Kernel (SM90+ / SM120).

Standalone Gate 105 CuTe DSL kernel strictly outside ``src/``, generalizing
``benchmarks/kernels/_gate104_offset_l_orb_cute.py`` to partial symmetry ``A_m + B_1``
in a single kernel launch with zero extra shared memory and zero ``L_B = 0`` overhead:

  - Partitioned inputs (FP32):
      ``Q_A, K_A, V_A, OUT_A [B, H, M, L_A, D]``
      ``Q_B, K_B, V_B, OUT_B [B, H, L_B, D]`` (optional / empty when ``L_B == 0``)
  - Partitioned static bias tiles (FP32, BF16, or FP16, shared ``bias_dt``):
      ``L_AA [H, K_AA, L_A, L_A_stride]`` indexed by ``LUT_AA [M, M]`` (Int32)
      ``L_AB [H, K_AB, L_A, L_B_stride]`` indexed by ``LUT_AB [M]`` (Int32)
      ``L_BA [H, K_BA, L_B, L_A_stride]`` indexed by ``LUT_BA [M]`` (Int32)
      ``L_BB [H, L_B, L_B_stride]``
    Supports both Case 2a (``K_AB = K_BA = 1``) and Case 2b (``K_AB = K_BA = M``) with identical code.
  - Grid order (slowest -> fastest):
      head ``h`` -> query slot ``pid_q`` (``M * NQ_A + NQ_B``) -> sample ``b``.
    For ``L_B == 0`` (``has_b=False``), all ``B``-region branches compile out via ``cutlass.const_expr``,
    preserving exact ``_OffsetLOrbFlashFwd32Kernel`` grid order, SMEM footprint (``<= 101,376`` B), and PTX.
  - Cleanly importable on CPU-only macOS hosts without CUDA or ``nvidia-cutlass-dsl`` installed;
    ``launch()`` fails closed with ``RuntimeError`` (zero silent fallbacks).
"""

import torch

from src.kernels import constants
from src.kernels._cute_common import (
    DTYPE_FP32,
    ceil_div,
    check_cute_device,
    check_same_device,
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

    _CUTE_AVAILABLE = True
    _CUTE_IMPORT_ERROR = None
except ImportError as _exc:
    cuda = None
    cutlass = None
    cute = None
    utils = None
    _CUTE_AVAILABLE = False
    _CUTE_IMPORT_ERROR = _exc

_COMPILED_QUOTIENT_L_ORB: dict = {}
_WARPS = 4
_THREADS = _WARPS * 32
_BQ = 64
_BK_32 = 32
_NEGINF_BITS = -8388608  # 0xFF800000 (-inf in signed int32)

_LAUNCH_FMT = (
    "qqqq"       # qa_ptr, ka_ptr, va_ptr, outa_ptr
    "qqqq"       # qb_ptr, kb_ptr, vb_ptr, outb_ptr
    "qqqq"       # laa_ptr, lab_ptr, lba_ptr, lbb_ptr
    "qqq"        # lut_aa_ptr, lut_ab_ptr, lut_ba_ptr
    "qq"         # maska_ptr, maskb_ptr
    "iiiiiiii"   # B, H, M, LA, LB, D, NQ_A, NQ_B
    "ff"         # scale, mask_value
    "qqqqq"      # sqa0..sqa4
    "qqqqq"      # ska0..ska4
    "qqqqq"      # sva0..sva4
    "qqqqq"      # soa0..soa4
    "qqqq"       # sqb0..sqb3
    "qqqq"       # skb0..skb3
    "qqqq"       # svb0..svb3
    "qqqq"       # sob0..sob3
    "qqqq"       # sbaa0..sbaa3
    "qqqq"       # sbab0..sbab3
    "qqqq"       # sbba0..sbba3
    "qqq"        # sbbb0..sbbb2
    "qq"         # slaa0, slaa1
    "q"          # slab0
    "q"          # slba0
    "qqq"        # sma0, sma1, sma2
    "qq"         # smb0, smb1
    "i"          # grid_x
    "Q"          # stream
)


def is_available() -> bool:
    """Return True when ``nvidia-cutlass-dsl`` and a CUDA device are both available."""
    return bool(_CUTE_AVAILABLE and torch.cuda.is_available())


def estimate_quotient_l_orb_smem_bytes(d: int, *, allow_tf32: bool = False) -> int:
    """Return exact SMEM byte budget per CTA (identical to ``_OffsetLOrbFlashFwd32Kernel``, zero extra SMEM)."""
    if int(d) < 1:
        raise ValueError(f"head dimension d must be >= 1, got {d}")
    d_tiles = ceil_div(int(d), 16)
    d_pad = d_tiles * 16
    d_stride = d_pad + 4
    v_stride_tf32 = _BK_32 + 4
    v_stride_ieee = d_pad + 4
    sq_words = _BQ * d_stride
    sk_words = _BK_32 * d_stride
    sv_words = (d_pad * v_stride_tf32) if allow_tf32 else (_BK_32 * v_stride_ieee)
    skv_words = sk_words if sk_words >= sv_words else sv_words
    sp_words = (_BQ * (_BK_32 + 4)) if allow_tf32 else 0
    words = sq_words + skv_words + sp_words + 64
    return words * 4


if _CUTE_AVAILABLE:

    class _QuotientLOrbFlashFwd32Kernel:
        """Pure CuTe DSL FP32 2x2 quotient-block ``L_orb`` FlashAttention kernel (exact IEEE or TF32 MMA)."""

        def __init__(
            self,
            bias_dt: int,
            d_tiles: int,
            allow_tf32: bool,
            has_mask: bool,
            additive: bool,
            has_b: bool,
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
            self.has_b = bool(has_b)
            self.bias_bytes = 4 if self.bias_dt == DTYPE_FP32 else 2

            # Exact SMEM layout matching _OffsetLOrbFlashFwd32Kernel (zero extra SMEM).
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
                    f"CuTe FP32 quotient-L_orb flash attention shared memory {self.words * 4} B exceeds "
                    f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B (d_pad={self.d_pad})"
                )
            self.storage = None

        @cute.jit
        def __call__(
            self,
            qa_ptr: cutlass.Int64,
            ka_ptr: cutlass.Int64,
            va_ptr: cutlass.Int64,
            outa_ptr: cutlass.Int64,
            qb_ptr: cutlass.Int64,
            kb_ptr: cutlass.Int64,
            vb_ptr: cutlass.Int64,
            outb_ptr: cutlass.Int64,
            laa_ptr: cutlass.Int64,
            lab_ptr: cutlass.Int64,
            lba_ptr: cutlass.Int64,
            lbb_ptr: cutlass.Int64,
            lut_aa_ptr: cutlass.Int64,
            lut_ab_ptr: cutlass.Int64,
            lut_ba_ptr: cutlass.Int64,
            maska_ptr: cutlass.Int64,
            maskb_ptr: cutlass.Int64,
            B: cutlass.Int32,
            H: cutlass.Int32,
            M: cutlass.Int32,
            LA: cutlass.Int32,
            LB: cutlass.Int32,
            D: cutlass.Int32,
            NQ_A: cutlass.Int32,
            NQ_B: cutlass.Int32,
            scale: cutlass.Float32,
            mask_value: cutlass.Float32,
            sqa0: cutlass.Int64,
            sqa1: cutlass.Int64,
            sqa2: cutlass.Int64,
            sqa3: cutlass.Int64,
            sqa4: cutlass.Int64,
            ska0: cutlass.Int64,
            ska1: cutlass.Int64,
            ska2: cutlass.Int64,
            ska3: cutlass.Int64,
            ska4: cutlass.Int64,
            sva0: cutlass.Int64,
            sva1: cutlass.Int64,
            sva2: cutlass.Int64,
            sva3: cutlass.Int64,
            sva4: cutlass.Int64,
            soa0: cutlass.Int64,
            soa1: cutlass.Int64,
            soa2: cutlass.Int64,
            soa3: cutlass.Int64,
            soa4: cutlass.Int64,
            sqb0: cutlass.Int64,
            sqb1: cutlass.Int64,
            sqb2: cutlass.Int64,
            sqb3: cutlass.Int64,
            skb0: cutlass.Int64,
            skb1: cutlass.Int64,
            skb2: cutlass.Int64,
            skb3: cutlass.Int64,
            svb0: cutlass.Int64,
            svb1: cutlass.Int64,
            svb2: cutlass.Int64,
            svb3: cutlass.Int64,
            sob0: cutlass.Int64,
            sob1: cutlass.Int64,
            sob2: cutlass.Int64,
            sob3: cutlass.Int64,
            sbaa0: cutlass.Int64,
            sbaa1: cutlass.Int64,
            sbaa2: cutlass.Int64,
            sbaa3: cutlass.Int64,
            sbab0: cutlass.Int64,
            sbab1: cutlass.Int64,
            sbab2: cutlass.Int64,
            sbab3: cutlass.Int64,
            sbba0: cutlass.Int64,
            sbba1: cutlass.Int64,
            sbba2: cutlass.Int64,
            sbba3: cutlass.Int64,
            sbbb0: cutlass.Int64,
            sbbb1: cutlass.Int64,
            sbbb2: cutlass.Int64,
            slaa0: cutlass.Int64,
            slaa1: cutlass.Int64,
            slab0: cutlass.Int64,
            slba0: cutlass.Int64,
            sma0: cutlass.Int64,
            sma1: cutlass.Int64,
            sma2: cutlass.Int64,
            smb0: cutlass.Int64,
            smb1: cutlass.Int64,
            grid_x: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            self.storage = make_aligned_smem_struct(self.words)
            self.kernel(
                qa_ptr, ka_ptr, va_ptr, outa_ptr,
                qb_ptr, kb_ptr, vb_ptr, outb_ptr,
                laa_ptr, lab_ptr, lba_ptr, lbb_ptr,
                lut_aa_ptr, lut_ab_ptr, lut_ba_ptr,
                maska_ptr, maskb_ptr,
                B, H, M, LA, LB, D, NQ_A, NQ_B,
                scale, mask_value,
                sqa0, sqa1, sqa2, sqa3, sqa4,
                ska0, ska1, ska2, ska3, ska4,
                sva0, sva1, sva2, sva3, sva4,
                soa0, soa1, soa2, soa3, soa4,
                sqb0, sqb1, sqb2, sqb3,
                skb0, skb1, skb2, skb3,
                svb0, svb1, svb2, svb3,
                sob0, sob1, sob2, sob3,
                sbaa0, sbaa1, sbaa2, sbaa3,
                sbab0, sbab1, sbab2, sbab3,
                sbba0, sbba1, sbba2, sbba3,
                sbbb0, sbbb1, sbbb2,
                slaa0, slaa1, slab0, slba0,
                sma0, sma1, sma2, smb0, smb1,
            ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream)

        @cute.kernel
        def kernel(
            self,
            qa_ptr: cutlass.Int64,
            ka_ptr: cutlass.Int64,
            va_ptr: cutlass.Int64,
            outa_ptr: cutlass.Int64,
            qb_ptr: cutlass.Int64,
            kb_ptr: cutlass.Int64,
            vb_ptr: cutlass.Int64,
            outb_ptr: cutlass.Int64,
            laa_ptr: cutlass.Int64,
            lab_ptr: cutlass.Int64,
            lba_ptr: cutlass.Int64,
            lbb_ptr: cutlass.Int64,
            lut_aa_ptr: cutlass.Int64,
            lut_ab_ptr: cutlass.Int64,
            lut_ba_ptr: cutlass.Int64,
            maska_ptr: cutlass.Int64,
            maskb_ptr: cutlass.Int64,
            B: cutlass.Int32,
            H: cutlass.Int32,
            M: cutlass.Int32,
            LA: cutlass.Int32,
            LB: cutlass.Int32,
            D: cutlass.Int32,
            NQ_A: cutlass.Int32,
            NQ_B: cutlass.Int32,
            scale: cutlass.Float32,
            mask_value: cutlass.Float32,
            sqa0: cutlass.Int64,
            sqa1: cutlass.Int64,
            sqa2: cutlass.Int64,
            sqa3: cutlass.Int64,
            sqa4: cutlass.Int64,
            ska0: cutlass.Int64,
            ska1: cutlass.Int64,
            ska2: cutlass.Int64,
            ska3: cutlass.Int64,
            ska4: cutlass.Int64,
            sva0: cutlass.Int64,
            sva1: cutlass.Int64,
            sva2: cutlass.Int64,
            sva3: cutlass.Int64,
            sva4: cutlass.Int64,
            soa0: cutlass.Int64,
            soa1: cutlass.Int64,
            soa2: cutlass.Int64,
            soa3: cutlass.Int64,
            soa4: cutlass.Int64,
            sqb0: cutlass.Int64,
            sqb1: cutlass.Int64,
            sqb2: cutlass.Int64,
            sqb3: cutlass.Int64,
            skb0: cutlass.Int64,
            skb1: cutlass.Int64,
            skb2: cutlass.Int64,
            skb3: cutlass.Int64,
            svb0: cutlass.Int64,
            svb1: cutlass.Int64,
            svb2: cutlass.Int64,
            svb3: cutlass.Int64,
            sob0: cutlass.Int64,
            sob1: cutlass.Int64,
            sob2: cutlass.Int64,
            sob3: cutlass.Int64,
            sbaa0: cutlass.Int64,
            sbaa1: cutlass.Int64,
            sbaa2: cutlass.Int64,
            sbaa3: cutlass.Int64,
            sbab0: cutlass.Int64,
            sbab1: cutlass.Int64,
            sbab2: cutlass.Int64,
            sbab3: cutlass.Int64,
            sbba0: cutlass.Int64,
            sbba1: cutlass.Int64,
            sbba2: cutlass.Int64,
            sbba3: cutlass.Int64,
            sbbb0: cutlass.Int64,
            sbbb1: cutlass.Int64,
            sbbb2: cutlass.Int64,
            slaa0: cutlass.Int64,
            slaa1: cutlass.Int64,
            slab0: cutlass.Int64,
            slba0: cutlass.Int64,
            sma0: cutlass.Int64,
            sma1: cutlass.Int64,
            sma2: cutlass.Int64,
            smb0: cutlass.Int64,
            smb1: cutlass.Int64,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            pid_x, _, _ = cute.arch.block_idx()

            if cutlass.const_expr(self.has_b):
                m_nqa = M * NQ_A
                q_slots = m_nqa + NQ_B
                per_head = q_slots * B
                h = pid_x // per_head
                rem = pid_x - h * per_head
                pid_q = rem // B
                b = rem - pid_q * B
                is_q_b = pid_q >= m_nqa
                pid_qa_safe = cutlass.Int32(cutlass.select_(is_q_b, cutlass.Int32(0), pid_q))
                pid_iq_a = pid_qa_safe // M
                u = pid_qa_safe - pid_iq_a * M
                pid_iq_b = cutlass.Int32(cutlass.select_(is_q_b, pid_q - m_nqa, cutlass.Int32(0)))
                q0 = cutlass.Int32(cutlass.select_(is_q_b, pid_iq_b, pid_iq_a)) * _BQ
                q_len = cutlass.Int32(cutlass.select_(is_q_b, LB, LA))
            else:
                per_iq = M * B
                per_head = NQ_A * per_iq
                h = pid_x // per_head
                rem = pid_x - h * per_head
                pid_iq = rem // per_iq
                rem2 = rem - pid_iq * per_iq
                u = rem2 // B
                b = rem2 - u * B
                q0 = pid_iq * _BQ
                q_len = LA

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

            # Resolve Q and OUT bases/strides (CTA-uniform across all 128 threads; use Python ternary for Int64).
            if cutlass.const_expr(self.has_b):
                qb_a = qa_ptr + (b64 * sqa0 + h64 * sqa1 + u64 * sqa2) * cutlass.Int64(4)
                qb_b = qb_ptr + (b64 * sqb0 + h64 * sqb1) * cutlass.Int64(4)
                q_base = qb_b if is_q_b else qb_a
                sq_r = sqb2 if is_q_b else sqa3
                sq_d = sqb3 if is_q_b else sqa4

                ob_a = outa_ptr + (b64 * soa0 + h64 * soa1 + u64 * soa2) * cutlass.Int64(self.out_bytes)
                ob_b = outb_ptr + (b64 * sob0 + h64 * sob1) * cutlass.Int64(self.out_bytes)
                ob = ob_b if is_q_b else ob_a
                so_r = sob2 if is_q_b else soa3
                so_d = sob3 if is_q_b else soa4
            else:
                q_base = qa_ptr + (b64 * sqa0 + h64 * sqa1 + u64 * sqa2) * cutlass.Int64(4)
                sq_r = sqa3
                sq_d = sqa4
                ob = outa_ptr + (b64 * soa0 + h64 * soa1 + u64 * soa2) * cutlass.Int64(self.out_bytes)
                so_r = soa3
                so_d = soa4

            # Load Q tile [64, D] into sQ ONCE before iterating over all key segments.
            q_elems = _BQ * self.d_pad
            q_iters = (q_elems + _THREADS - 1) // _THREADS
            for it in cutlass.range(q_iters, unroll=1):
                flat = tidx + it * _THREADS
                if flat < q_elems:
                    qr = flat // self.d_pad
                    qd = flat % self.d_pad
                    qg = q0 + qr
                    vq = cutlass.Float32(0.0)
                    if qg < q_len and qd < D:
                        vq = ld_elem_f32(
                            q_base + (cutlass.Int64(qg) * sq_r + cutlass.Int64(qd) * sq_d) * cutlass.Int64(4),
                            DTYPE_FP32,
                        )
                    st_shared_f32(sq_u32 + (qr * self.d_stride + qd) * 4, vq)

            cute.arch.sync_threads()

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

            k_tiles_a = (LA + _BK_32 - 1) // _BK_32
            k_tiles_b = (LB + _BK_32 - 1) // _BK_32
            kv_elems = _BK_32 * self.d_pad
            kv_iters = (kv_elems + _THREADS - 1) // _THREADS
            num_segs = (M + 1) if cutlass.const_expr(self.has_b) else M

            for seg in cutlass.range(num_segs, unroll=1):
                if cutlass.const_expr(self.has_b):
                    is_k_b = seg == M
                    v_safe = cutlass.Int32(cutlass.select_(is_k_b, cutlass.Int32(0), seg))
                    v64 = cutlass.Int64(v_safe)

                    kb_a = ka_ptr + (b64 * ska0 + h64 * ska1 + v64 * ska2) * cutlass.Int64(4)
                    kb_b = kb_ptr + (b64 * skb0 + h64 * skb1) * cutlass.Int64(4)
                    kb = kb_b if is_k_b else kb_a
                    sk_r = skb2 if is_k_b else ska3
                    sk_d = skb3 if is_k_b else ska4

                    vb_a = va_ptr + (b64 * sva0 + h64 * sva1 + v64 * sva2) * cutlass.Int64(4)
                    vb_b = vb_ptr + (b64 * svb0 + h64 * svb1) * cutlass.Int64(4)
                    vb = vb_b if is_k_b else vb_a
                    sv_r = svb2 if is_k_b else sva3
                    sv_d = svb3 if is_k_b else sva4

                    mb_a = maska_ptr + b64 * sma0 + v64 * sma1
                    mb_b = maskb_ptr + b64 * smb0
                    mb = mb_b if is_k_b else mb_a
                    sm_r = smb1 if is_k_b else sma2

                    k_len = cutlass.Int32(cutlass.select_(is_k_b, LB, LA))
                    k_tiles = cutlass.Int32(cutlass.select_(is_k_b, k_tiles_b, k_tiles_a))

                    # Single warp-uniform LUT lookup across all 4 quadrants (all addresses in bounds).
                    lut_aa_addr = lut_aa_ptr + (u64 * slaa0 + v64 * slaa1) * cutlass.Int64(4)
                    lut_ba_addr = lut_ba_ptr + (v64 * slba0) * cutlass.Int64(4)
                    lut_ab_addr = lut_ab_ptr + (u64 * slab0) * cutlass.Int64(4)
                    lut_ka_addr = lut_ba_addr if is_q_b else lut_aa_addr
                    lut_addr = lut_ab_addr if is_k_b else lut_ka_addr
                    orb_idx = cute.arch.make_warp_uniform(ld_global_b32(lut_addr))
                    orb64 = cutlass.Int64(orb_idx)

                    bb_aa = laa_ptr + (h64 * sbaa0 + orb64 * sbaa1) * cutlass.Int64(self.bias_bytes)
                    bb_ba = lba_ptr + (h64 * sbba0 + orb64 * sbba1) * cutlass.Int64(self.bias_bytes)
                    bb_ab = lab_ptr + (h64 * sbab0 + orb64 * sbab1) * cutlass.Int64(self.bias_bytes)
                    bb_bb = lbb_ptr + (h64 * sbbb0) * cutlass.Int64(self.bias_bytes)
                    bb_ka = bb_ba if is_q_b else bb_aa
                    bb_kb = bb_bb if is_q_b else bb_ab
                    bb = bb_kb if is_k_b else bb_ka

                    sb_r_ka = sbba2 if is_q_b else sbaa2
                    sb_r_kb = sbbb1 if is_q_b else sbab2
                    sb_r = sb_r_kb if is_k_b else sb_r_ka

                    sb_c_ka = sbba3 if is_q_b else sbaa3
                    sb_c_kb = sbbb2 if is_q_b else sbab3
                    sb_c = sb_c_kb if is_k_b else sb_c_ka
                else:
                    v64 = cutlass.Int64(seg)
                    orb_idx = cute.arch.make_warp_uniform(
                        ld_global_b32(lut_aa_ptr + (u64 * slaa0 + v64 * slaa1) * cutlass.Int64(4))
                    )
                    orb64 = cutlass.Int64(orb_idx)
                    kb = ka_ptr + (b64 * ska0 + h64 * ska1 + v64 * ska2) * cutlass.Int64(4)
                    sk_r = ska3
                    sk_d = ska4
                    vb = va_ptr + (b64 * sva0 + h64 * sva1 + v64 * sva2) * cutlass.Int64(4)
                    sv_r = sva3
                    sv_d = sva4
                    bb = laa_ptr + (h64 * sbaa0 + orb64 * sbaa1) * cutlass.Int64(self.bias_bytes)
                    sb_r = sbaa2
                    sb_c = sbaa3
                    mb = maska_ptr + b64 * sma0 + v64 * sma1
                    sm_r = sma2
                    k_len = LA
                    k_tiles = k_tiles_a

                for k_blk in cutlass.range(k_tiles, unroll=1):
                    k0 = k_blk * _BK_32

                    # Load K tile [32, D] into sKV + optional key mask into sMask.
                    for it_k in cutlass.range(kv_iters, unroll=1):
                        flat_k = tidx + it_k * _THREADS
                        if flat_k < kv_elems:
                            kr_k = flat_k // self.d_pad
                            kd_k = flat_k % self.d_pad
                            kg_k = k0 + kr_k
                            vk = cutlass.Float32(0.0)
                            if kg_k < k_len and kd_k < D:
                                vk = ld_elem_f32(
                                    kb + (cutlass.Int64(kg_k) * sk_r + cutlass.Int64(kd_k) * sk_d) * cutlass.Int64(4),
                                    DTYPE_FP32,
                                )
                            st_shared_f32(skv_u32 + (kr_k * self.d_stride + kd_k) * 4, vk)

                    if cutlass.const_expr(self.has_mask):
                        if tidx < _BK_32:
                            kg_m = k0 + tidx
                            keep_i = cutlass.Int32(0)
                            if kg_m < k_len:
                                if ld_global_u8(mb + cutlass.Int64(kg_m) * sm_r) != 0:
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
                                scores[base + 0], scores[base + 1], scores[base + 2], scores[base + 3] = s0, s1, s2, s3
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

                    # Load V tile [32, D] into sKV (reusing K's SMEM buffer).
                    for it_v in cutlass.range(kv_iters, unroll=1):
                        flat_v = tidx + it_v * _THREADS
                        if flat_v < kv_elems:
                            kr_v = flat_v // self.d_pad
                            kd_v = flat_v % self.d_pad
                            kg_v = k0 + kr_v
                            vv = cutlass.Float32(0.0)
                            if kg_v < k_len and kd_v < D:
                                vv = ld_elem_f32(
                                    vb + (cutlass.Int64(kg_v) * sv_r + cutlass.Int64(kd_v) * sv_d) * cutlass.Int64(4),
                                    DTYPE_FP32,
                                )
                            if cutlass.const_expr(self.allow_tf32):
                                st_shared_f32(skv_u32 + (kd_v * self.v_stride_tf32 + kr_v) * 4, vv)
                            else:
                                st_shared_f32(skv_u32 + (kr_v * self.v_stride_ieee + kd_v) * 4, vv)

                    # Add quadrant bias, apply key mask, and update online softmax stats.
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

                        if qg_lo < q_len:
                            r_bb_lo = bb + cutlass.Int64(qg_lo) * sb_r * cutlass.Int64(self.bias_bytes)
                            if kg0 < k_len:
                                sv00 = sv00 + ld_elem_f32(
                                    r_bb_lo + cutlass.Int64(kg0) * sb_c * cutlass.Int64(self.bias_bytes), self.bias_dt
                                ) * log2_e
                            if kg1 < k_len:
                                sv01 = sv01 + ld_elem_f32(
                                    r_bb_lo + cutlass.Int64(kg1) * sb_c * cutlass.Int64(self.bias_bytes), self.bias_dt
                                ) * log2_e
                        if qg_hi < q_len:
                            r_bb_hi = bb + cutlass.Int64(qg_hi) * sb_r * cutlass.Int64(self.bias_bytes)
                            if kg0 < k_len:
                                sv10 = sv10 + ld_elem_f32(
                                    r_bb_hi + cutlass.Int64(kg0) * sb_c * cutlass.Int64(self.bias_bytes), self.bias_dt
                                ) * log2_e
                            if kg1 < k_len:
                                sv11 = sv11 + ld_elem_f32(
                                    r_bb_hi + cutlass.Int64(kg1) * sb_c * cutlass.Int64(self.bias_bytes), self.bias_dt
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

                        if kg0 >= k_len:
                            sv00 = neg_inf
                            sv10 = neg_inf
                        if kg1 >= k_len:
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
                                acc_o[db + 0], acc_o[db + 1], acc_o[db + 2], acc_o[db + 3] = do0, do1, do2, do3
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
                if qg_lo < q_len:
                    rptr_lo = ob + cutlass.Int64(qg_lo) * so_r * cutlass.Int64(self.out_bytes)
                    if ep_d0 < D:
                        st_elem_f32(
                            rptr_lo + cutlass.Int64(ep_d0) * so_d * cutlass.Int64(self.out_bytes),
                            acc_o[ep_db + 0] * inv_l0,
                            self.out_dt,
                        )
                    if ep_d1 < D:
                        st_elem_f32(
                            rptr_lo + cutlass.Int64(ep_d1) * so_d * cutlass.Int64(self.out_bytes),
                            acc_o[ep_db + 1] * inv_l0,
                            self.out_dt,
                        )
                if qg_hi < q_len:
                    rptr_hi = ob + cutlass.Int64(qg_hi) * so_r * cutlass.Int64(self.out_bytes)
                    if ep_d0 < D:
                        st_elem_f32(
                            rptr_hi + cutlass.Int64(ep_d0) * so_d * cutlass.Int64(self.out_bytes),
                            acc_o[ep_db + 2] * inv_l1,
                            self.out_dt,
                        )
                    if ep_d1 < D:
                        st_elem_f32(
                            rptr_hi + cutlass.Int64(ep_d1) * so_d * cutlass.Int64(self.out_bytes),
                            acc_o[ep_db + 3] * inv_l1,
                            self.out_dt,
                        )


def _as_u8_mask(mask: torch.Tensor, device: torch.device) -> torch.Tensor:
    if mask.dtype == torch.uint8 and mask.device == device:
        return mask
    if mask.dtype == torch.bool and mask.device == device:
        return mask.to(torch.uint8)
    return (mask.to(device=device) != 0).to(torch.uint8)


def _validate_launch_tensors(
    q_a: torch.Tensor,
    k_a: torch.Tensor,
    v_a: torch.Tensor,
    l_aa: torch.Tensor,
    lut_aa: torch.Tensor,
    *,
    q_b: torch.Tensor | None = None,
    k_b: torch.Tensor | None = None,
    v_b: torch.Tensor | None = None,
    l_ab: torch.Tensor | None = None,
    l_ba: torch.Tensor | None = None,
    l_bb: torch.Tensor | None = None,
    lut_ab: torch.Tensor | None = None,
    lut_ba: torch.Tensor | None = None,
    mask_a: torch.Tensor | None = None,
    mask_b: torch.Tensor | None = None,
    out_a: torch.Tensor | None = None,
    out_b: torch.Tensor | None = None,
) -> tuple[int, int, int, int, int, int, bool, torch.Tensor, torch.Tensor | None]:
    """Validate shapes and dtypes of all input and caller-supplied output buffers for ``launch()``."""
    if q_a.dtype != torch.float32 or k_a.dtype != torch.float32 or v_a.dtype != torch.float32:
        raise NotImplementedError(
            f"_gate105_quotient_l_orb_cute.launch supports FP32 Q_A/K_A/V_A only, got "
            f"q_a={q_a.dtype}, k_a={k_a.dtype}, v_a={v_a.dtype}; no fallback"
        )
    if q_a.ndim != 5 or k_a.shape != q_a.shape or v_a.shape != q_a.shape:
        raise ValueError(
            f"q_a, k_a, v_a must be matching 5D [B, H, M, L_A, D], got "
            f"{tuple(q_a.shape)}, {tuple(k_a.shape)}, {tuple(v_a.shape)}"
        )
    batch, heads, m, l_a, d = (int(x) for x in q_a.shape)
    if m <= 0 or l_a <= 0:
        raise ValueError(
            f"_gate105_quotient_l_orb_cute.launch requires M >= 1 and L_A >= 1 (got M={m}, L_A={l_a}); "
            f"route M=1 dense_m1 directly to dense attention"
        )

    if l_aa.ndim != 4 or int(l_aa.shape[0]) != heads or int(l_aa.shape[2]) != l_a or int(l_aa.shape[3]) < l_a:
        raise ValueError(f"l_aa shape {tuple(l_aa.shape)} incompatible with H={heads}, L_A={l_a}")
    if tuple(lut_aa.shape) != (m, m):
        raise ValueError(f"lut_aa must have shape {(m, m)}, got {tuple(lut_aa.shape)}")
    if mask_a is not None and tuple(mask_a.shape) != (batch, m, l_a):
        raise ValueError(f"mask_a must have shape {(batch, m, l_a)}, got {tuple(mask_a.shape)}")

    if out_a is None:
        out_a = torch.empty((batch, heads, m, l_a, d), device=q_a.device, dtype=v_a.dtype)
    elif tuple(out_a.shape) != (batch, heads, m, l_a, d):
        raise ValueError(f"out_a must have shape {(batch, heads, m, l_a, d)}, got {tuple(out_a.shape)}")

    if q_b is not None and q_b.ndim != 4:
        raise ValueError(f"q_b must be 4D [B, H, L_B, D], got shape {tuple(q_b.shape)}")
    l_b = 0 if q_b is None else int(q_b.shape[2])
    has_b = l_b > 0
    if has_b:
        if k_b is None or v_b is None or l_ab is None or l_ba is None or l_bb is None or lut_ab is None or lut_ba is None:
            raise ValueError("L_B > 0 requires q_b, k_b, v_b, l_ab, l_ba, l_bb, lut_ab, and lut_ba")
        if q_b.dtype != torch.float32 or k_b.dtype != torch.float32 or v_b.dtype != torch.float32:
            raise NotImplementedError(
                f"_gate105_quotient_l_orb_cute.launch supports FP32 Q_B/K_B/V_B only, got "
                f"q_b={q_b.dtype}, k_b={k_b.dtype}, v_b={v_b.dtype}; no fallback"
            )
        if tuple(q_b.shape) != (batch, heads, l_b, d) or k_b.shape != q_b.shape or v_b.shape != q_b.shape:
            raise ValueError(
                f"q_b, k_b, v_b must have shape {(batch, heads, l_b, d)}, got "
                f"{tuple(q_b.shape)}, {tuple(k_b.shape)}, {tuple(v_b.shape)}"
            )
        if l_ab.ndim != 4 or int(l_ab.shape[0]) != heads or int(l_ab.shape[2]) != l_a or int(l_ab.shape[3]) < l_b:
            raise ValueError(f"l_ab shape {tuple(l_ab.shape)} incompatible with H={heads}, L_A={l_a}, L_B={l_b}")
        if l_ba.ndim != 4 or int(l_ba.shape[0]) != heads or int(l_ba.shape[2]) != l_b or int(l_ba.shape[3]) < l_a:
            raise ValueError(f"l_ba shape {tuple(l_ba.shape)} incompatible with H={heads}, L_B={l_b}, L_A={l_a}")
        if l_bb.ndim != 3 or int(l_bb.shape[0]) != heads or int(l_bb.shape[1]) != l_b or int(l_bb.shape[2]) < l_b:
            raise ValueError(f"l_bb shape {tuple(l_bb.shape)} incompatible with H={heads}, L_B={l_b}")
        if tuple(lut_ab.shape) != (m,) or tuple(lut_ba.shape) != (m,):
            raise ValueError(
                f"lut_ab and lut_ba must have shape {(m,)}, got {tuple(lut_ab.shape)} and {tuple(lut_ba.shape)}"
            )
        if mask_b is not None and tuple(mask_b.shape) != (batch, l_b):
            raise ValueError(f"mask_b must have shape {(batch, l_b)}, got {tuple(mask_b.shape)}")
        if l_ab.dtype != l_aa.dtype or l_ba.dtype != l_aa.dtype or l_bb.dtype != l_aa.dtype:
            raise ValueError(
                f"all four bias quadrants must share dtype, got "
                f"l_aa={l_aa.dtype}, l_ab={l_ab.dtype}, l_ba={l_ba.dtype}, l_bb={l_bb.dtype}"
            )
        if out_b is None:
            out_b = torch.empty((batch, heads, l_b, d), device=q_a.device, dtype=v_b.dtype)
        elif tuple(out_b.shape) != (batch, heads, l_b, d):
            raise ValueError(f"out_b must have shape {(batch, heads, l_b, d)}, got {tuple(out_b.shape)}")
    elif q_b is not None:
        if out_b is None:
            out_b = torch.empty((batch, heads, 0, d), device=q_a.device, dtype=v_a.dtype)
        elif tuple(out_b.shape) != (batch, heads, 0, d):
            raise ValueError(f"out_b must have shape {(batch, heads, 0, d)} when L_B == 0, got {tuple(out_b.shape)}")
    elif out_b is not None:
        raise ValueError(f"out_b was supplied with q_b=None (got shape {tuple(out_b.shape)})")

    return batch, heads, m, l_a, l_b, d, has_b, out_a, out_b


def launch(
    q_a: torch.Tensor,
    k_a: torch.Tensor,
    v_a: torch.Tensor,
    l_aa: torch.Tensor,
    lut_aa: torch.Tensor,
    *,
    q_b: torch.Tensor | None = None,
    k_b: torch.Tensor | None = None,
    v_b: torch.Tensor | None = None,
    l_ab: torch.Tensor | None = None,
    l_ba: torch.Tensor | None = None,
    l_bb: torch.Tensor | None = None,
    lut_ab: torch.Tensor | None = None,
    lut_ba: torch.Tensor | None = None,
    mask_a: torch.Tensor | None = None,
    mask_b: torch.Tensor | None = None,
    scale: float | None = None,
    additive: bool = True,
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    allow_tf32: bool = False,
    out_a: torch.Tensor | None = None,
    out_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch FP32 2x2 quotient-block ``L_orb`` FlashAttention via pure CUTLASS CuTe DSL (fail-closed)."""
    check_cute_device(q_a.device)
    if not _CUTE_AVAILABLE:
        raise RuntimeError(
            "CUTLASS CuTe quotient-L_orb backend requires nvidia-cutlass-dsl and cuda-python; no fallback"
        ) from _CUTE_IMPORT_ERROR

    batch, heads, m, l_a, l_b, d, has_b, out_a, out_b = _validate_launch_tensors(
        q_a,
        k_a,
        v_a,
        l_aa,
        lut_aa,
        q_b=q_b,
        k_b=k_b,
        v_b=v_b,
        l_ab=l_ab,
        l_ba=l_ba,
        l_bb=l_bb,
        lut_ab=lut_ab,
        lut_ba=lut_ba,
        mask_a=mask_a,
        mask_b=mask_b,
        out_a=out_a,
        out_b=out_b,
    )

    if batch == 0 or heads == 0 or d == 0:
        return out_a, out_b

    check_same_device(
        q_a,
        k_a=k_a,
        v_a=v_a,
        l_aa=l_aa,
        out_a=out_a,
        q_b=q_b if has_b else None,
        k_b=k_b if has_b else None,
        v_b=v_b if has_b else None,
        l_ab=l_ab if has_b else None,
        l_ba=l_ba if has_b else None,
        l_bb=l_bb if has_b else None,
        out_b=out_b if has_b else None,
    )

    bias_dt = dtype_code(l_aa.dtype)
    out_dt = dtype_code(out_a.dtype)
    if has_b and out_b is not None and dtype_code(out_b.dtype) != out_dt:
        raise ValueError(f"out_a ({out_a.dtype}) and out_b ({out_b.dtype}) dtypes must match")

    lut_aa_i32 = (
        lut_aa if (lut_aa.dtype == torch.int32 and lut_aa.device == q_a.device)
        else lut_aa.to(device=q_a.device, dtype=torch.int32)
    )
    if has_b:
        assert lut_ab is not None and lut_ba is not None
        lut_ab_i32 = (
            lut_ab if (lut_ab.dtype == torch.int32 and lut_ab.device == q_a.device)
            else lut_ab.to(device=q_a.device, dtype=torch.int32)
        )
        lut_ba_i32 = (
            lut_ba if (lut_ba.dtype == torch.int32 and lut_ba.device == q_a.device)
            else lut_ba.to(device=q_a.device, dtype=torch.int32)
        )
    else:
        lut_ab_i32 = lut_aa_i32
        lut_ba_i32 = lut_aa_i32

    has_mask = (mask_a is not None) or (has_b and mask_b is not None)
    if has_mask:
        maska_arg = (
            _as_u8_mask(mask_a, q_a.device)
            if mask_a is not None
            else torch.ones((batch, m, l_a), device=q_a.device, dtype=torch.uint8)
        )
        sma = maska_arg.stride()
        if has_b:
            maskb_arg = (
                _as_u8_mask(mask_b, q_a.device)
                if mask_b is not None
                else torch.ones((batch, l_b), device=q_a.device, dtype=torch.uint8)
            )
            smb = maskb_arg.stride()
        else:
            maskb_arg = maska_arg
            smb = (0, 0)
    else:
        maska_arg = q_a
        maskb_arg = q_a
        sma = (0, 0, 0)
        smb = (0, 0)

    if has_b:
        assert q_b is not None and k_b is not None and v_b is not None and out_b is not None
        assert l_ab is not None and l_ba is not None and l_bb is not None
        qb_arg, kb_arg, vb_arg, outb_arg = q_b, k_b, v_b, out_b
        lab_arg, lba_arg, lbb_arg = l_ab, l_ba, l_bb
        sqb = qb_arg.stride()
        skb = kb_arg.stride()
        svb = vb_arg.stride()
        sob = outb_arg.stride()
        sbab = lab_arg.stride()
        sbba = lba_arg.stride()
        sbbb = lbb_arg.stride()
        slab0 = lut_ab_i32.stride(0)
        slba0 = lut_ba_i32.stride(0)
    else:
        qb_arg = kb_arg = vb_arg = outb_arg = q_a
        lab_arg = lba_arg = lbb_arg = l_aa
        sqb = skb = svb = sob = (0, 0, 0, 0)
        sbab = sbba = (0, 0, 0, 0)
        sbbb = (0, 0, 0)
        slab0 = slba0 = 0

    eff_scale = (float(d) ** -0.5) if scale is None else float(scale)
    d_tiles = ceil_div(d, 16)
    nq_a = ceil_div(l_a, _BQ)
    nq_b = ceil_div(l_b, _BQ) if has_b else 0
    grid_x = heads * (m * nq_a + nq_b) * batch
    stream = raw_cuda_stream(q_a.device)

    key = (
        "quotient_l_orb_flash32",
        bias_dt,
        out_dt,
        d_tiles,
        bool(allow_tf32),
        has_mask,
        bool(additive),
        has_b,
    )
    launch_compiled(
        _COMPILED_QUOTIENT_L_ORB,
        key,
        lambda: _QuotientLOrbFlashFwd32Kernel(
            bias_dt, d_tiles, bool(allow_tf32), has_mask, bool(additive), has_b, out_dt=out_dt,
        ),
        _LAUNCH_FMT,
        q_a.data_ptr(),
        k_a.data_ptr(),
        v_a.data_ptr(),
        out_a.data_ptr(),
        qb_arg.data_ptr(),
        kb_arg.data_ptr(),
        vb_arg.data_ptr(),
        outb_arg.data_ptr(),
        l_aa.data_ptr(),
        lab_arg.data_ptr(),
        lba_arg.data_ptr(),
        lbb_arg.data_ptr(),
        lut_aa_i32.data_ptr(),
        lut_ab_i32.data_ptr(),
        lut_ba_i32.data_ptr(),
        maska_arg.data_ptr(),
        maskb_arg.data_ptr(),
        batch,
        heads,
        m,
        l_a,
        l_b,
        d,
        nq_a,
        nq_b,
        eff_scale,
        float(mask_value),
        q_a.stride(0),
        q_a.stride(1),
        q_a.stride(2),
        q_a.stride(3),
        q_a.stride(4),
        k_a.stride(0),
        k_a.stride(1),
        k_a.stride(2),
        k_a.stride(3),
        k_a.stride(4),
        v_a.stride(0),
        v_a.stride(1),
        v_a.stride(2),
        v_a.stride(3),
        v_a.stride(4),
        out_a.stride(0),
        out_a.stride(1),
        out_a.stride(2),
        out_a.stride(3),
        out_a.stride(4),
        sqb[0],
        sqb[1],
        sqb[2],
        sqb[3],
        skb[0],
        skb[1],
        skb[2],
        skb[3],
        svb[0],
        svb[1],
        svb[2],
        svb[3],
        sob[0],
        sob[1],
        sob[2],
        sob[3],
        l_aa.stride(0),
        l_aa.stride(1),
        l_aa.stride(2),
        l_aa.stride(3),
        sbab[0],
        sbab[1],
        sbab[2],
        sbab[3],
        sbba[0],
        sbba[1],
        sbba[2],
        sbba[3],
        sbbb[0],
        sbbb[1],
        sbbb[2],
        lut_aa_i32.stride(0),
        lut_aa_i32.stride(1),
        slab0,
        slba0,
        sma[0],
        sma[1],
        sma[2],
        smb[0],
        smb[1],
        grid_x,
        stream,
        device=q_a.device,
    )
    return out_a, out_b
