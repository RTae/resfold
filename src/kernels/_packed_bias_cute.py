"""Pure CUTLASS CuTe DSL packed-bias attention & row-band packers (SM90+ / Blackwell SM120).

Drop-in parity with ``src/kernels/_packed_bias_triton.py``:
- ``launch_pack_int4_rows(bias_rows, out_codes, out_scale, row_start, valid_k)``
- ``launch_pack_u2max_and_residual_rows(bias_rows, out_codes, out_hi, out_step, out_res_codes, out_res_scales, row_start, valid_k)``
- ``launch_attention(q, k, v, base, sparse_res, key_mask, scale, mask_value, *, is_u2max, is_tiered=False, allow_tf32=False, rows=1, out=None)``
Zero Triton imports, zero silent fallbacks.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch

from src.kernels import constants
from src.kernels._cute_common import (
    DTYPE_FP16,
    DTYPE_FP32,
    ceil_div,
    dtype_code,
    launch_compiled,
    make_aligned_smem_struct,
    raw_cuda_stream,
)
from src.kernels._cute_dsl_primitives import (
    abs_f32,
    bf16_u16_to_f32,
    clamp_f32,
    cp_async_cg_16_pred,
    cp_async_commit,
    cp_async_wait_group_0,
    cp_async_wait_group_1,
    div_rn_f32,
    exp2_f32,
    f16_u16_to_f32,
    f32_as_i32,
    f32_to_bf16_u16,
    f32_to_f16_u16,
    f32_to_s32_rni,
    f32_to_tf32_bits,
    group16_max_f32,
    i32_as_f32,
    ld_elem_f32,
    ld_global_b32,
    ld_global_u8,
    ld_shared_f32,
    ldmatrix_m8n8_x4_b16,
    ldmatrix_m8n8_x4_trans_b16,
    max_f32,
    min_f32,
    mma_m16n8k8_tf32_f32,
    mma_m16n8k16_f32,
    pack_halfx2_f32,
    quad_max_f32,
    quad_sum_f32,
    rint_f32,
    s32_to_f32,
    shfl_bfly_i32,
    shfl_idx_f32,
    smem_ptr_u32,
    st_elem_f32,
    st_global_b32,
    st_global_u8,
    st_global_u16,
    st_shared_f32,
    st_shared_half_from_f32,
    warp_max_f32,
    warp_min_f32,
    warp_sum_f32,
)

_COMPILED_PB: dict = {}
_WARPS = 4
_THREADS = _WARPS * 32
_BQ = 64
_BK = 64
_BK_32 = 32
_NEGINF_BITS = -8388608  # 0xFF800000
_POSINF_BITS = 2139095040  # 0x7F800000


# ------------------------------------------------------------------ Row-band packers


class _PackInt4RowsKernel:
    """Pack ``[H, R, N]`` logits in ``16x32`` tiles -> uint8 INT4 codes + FP16 scales."""

    def __init__(self, in_dt: int, has_vk: bool):
        self.in_dt = int(in_dt)
        self.in_bytes = 4 if self.in_dt == DTYPE_FP32 else 2
        self.has_vk = bool(has_vk)

    @cute.jit
    def __call__(
        self,
        bias_ptr: cutlass.Int64,
        vk_ptr: cutlass.Int64,
        out_codes_ptr: cutlass.Int64,
        out_scale_ptr: cutlass.Int64,
        sbh: cutlass.Int64,
        sbr: cutlass.Int64,
        sbk: cutlass.Int64,
        soch: cutlass.Int64,
        socr: cutlass.Int64,
        sock: cutlass.Int64,
        sosh: cutlass.Int64,
        sosr: cutlass.Int64,
        sosg: cutlass.Int64,
        H: cutlass.Int32,
        R: cutlass.Int32,
        N: cutlass.Int32,
        row_start: cutlass.Int32,
        nr_blks: cutlass.Int32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            bias_ptr, vk_ptr, out_codes_ptr, out_scale_ptr,
            sbh, sbr, sbk, soch, socr, sock, sosh, sosr, sosg,
            H, R, N, row_start, nr_blks,
        ).launch(grid=[grid_x, grid_y, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        bias_ptr: cutlass.Int64,
        vk_ptr: cutlass.Int64,
        out_codes_ptr: cutlass.Int64,
        out_scale_ptr: cutlass.Int64,
        sbh: cutlass.Int64,
        sbr: cutlass.Int64,
        sbk: cutlass.Int64,
        soch: cutlass.Int64,
        socr: cutlass.Int64,
        sock: cutlass.Int64,
        sosh: cutlass.Int64,
        sosr: cutlass.Int64,
        sosg: cutlass.Int64,
        H: cutlass.Int32,
        R: cutlass.Int32,
        N: cutlass.Int32,
        row_start: cutlass.Int32,
        nr_blks: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_hr, grp, _ = cute.arch.block_idx()

        h = cutlass.Int64(pid_hr // nr_blks)
        rb = pid_hr % nr_blks
        warp = tidx // 32
        lane = tidx & 31

        k = grp * 32 + lane
        vk = k < N
        if cutlass.const_expr(self.has_vk):
            if vk:
                vk = ld_global_u8(vk_ptr + cutlass.Int64(k)) != 0

        grp64 = cutlass.Int64(grp)
        int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
        fp16_max = cutlass.Float32(constants.PACKED_BIAS_FP16_MAX)
        scale_floor = cutlass.Float32(constants.PACKED_BIAS_SCALE_FLOOR)

        b_head = bias_ptr + h * sbh * cutlass.Int64(self.in_bytes)
        oc_head = out_codes_ptr + h * soch
        os_head = out_scale_ptr + h * sosh * cutlass.Int64(2)

        for rr in cutlass.range_constexpr(4):  # 16 rows / 4 warps = 4 rows/warp
            r_local = rb * 16 + rr * 4 + warp
            r_valid = r_local < R
            x = cutlass.Float32(0.0)
            if r_valid and vk:
                v_raw = ld_elem_f32(
                    b_head + (cutlass.Int64(r_local) * sbr + cutlass.Int64(k) * sbk) * cutlass.Int64(self.in_bytes),
                    self.in_dt,
                )
                # Match Triton .to(tl.float32).to(tl.bfloat16).to(tl.float32)
                x = bf16_u16_to_f32(f32_to_bf16_u16(v_raw))

            amax = warp_max_f32(abs_f32(x))
            nz = amax > cutlass.Float32(0.0)
            raw_scale = min_f32(div_rn_f32(amax, int4_bias), fp16_max) if nz else cutlass.Float32(1.0)
            sc_f16 = f16_u16_to_f32(f32_to_f16_u16(raw_scale))
            scale = (sc_f16 if sc_f16 > cutlass.Float32(0.0) else max_f32(raw_scale, scale_floor)) if nz else cutlass.Float32(1.0)

            q_f = clamp_f32(rint_f32(div_rn_f32(x, scale)), -int4_bias, int4_bias) if nz else cutlass.Float32(0.0)
            q_u4 = f32_to_s32_rni(q_f) + cutlass.Int32(constants.PACKED_BIAS_INT4_BIAS)
            q_odd = shfl_bfly_i32(q_u4, 1)

            if r_valid:
                r_global64 = cutlass.Int64(row_start + r_local)
                if (lane & 1) == 0:
                    p_idx = cutlass.Int64(lane >> 1)
                    packed = (q_u4 & 15) | ((q_odd & 15) << 4)
                    st_global_u8(oc_head + r_global64 * socr + (grp64 * cutlass.Int64(16) + p_idx) * sock, packed)
                if lane == 0:
                    sc_u16 = f32_to_f16_u16(scale) if nz else cutlass.Int32(0)
                    st_global_u16(os_head + (r_global64 * sosr + grp64 * sosg) * cutlass.Int64(2), sc_u16)


class _PackU2MaxAndResidualRowsKernel:
    """Single-pass ``u2_max (1x32)`` base + ``16x16`` INT4 sparse residuals in registers."""

    def __init__(self, in_dt: int, has_vk: bool):
        self.in_dt = int(in_dt)
        self.in_bytes = 4 if self.in_dt == DTYPE_FP32 else 2
        self.has_vk = bool(has_vk)

    @cute.jit
    def __call__(
        self,
        bias_ptr: cutlass.Int64,
        vk_ptr: cutlass.Int64,
        out_codes_ptr: cutlass.Int64,
        out_hi_ptr: cutlass.Int64,
        out_step_ptr: cutlass.Int64,
        out_rc_ptr: cutlass.Int64,
        out_rs_ptr: cutlass.Int64,
        sbh: cutlass.Int64,
        sbr: cutlass.Int64,
        sbk: cutlass.Int64,
        soch: cutlass.Int64,
        socr: cutlass.Int64,
        sock: cutlass.Int64,
        sohh: cutlass.Int64,
        sohr: cutlass.Int64,
        sohg: cutlass.Int64,
        sosh: cutlass.Int64,
        sosr: cutlass.Int64,
        sosg: cutlass.Int64,
        srct: cutlass.Int64,
        srch: cutlass.Int64,
        srcr: cutlass.Int64,
        srck: cutlass.Int64,
        srst: cutlass.Int64,
        srsh: cutlass.Int64,
        srsr: cutlass.Int64,
        H: cutlass.Int32,
        R: cutlass.Int32,
        N: cutlass.Int32,
        NT: cutlass.Int32,
        n_row_tiles: cutlass.Int32,
        row_start: cutlass.Int32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            bias_ptr, vk_ptr, out_codes_ptr, out_hi_ptr, out_step_ptr, out_rc_ptr, out_rs_ptr,
            sbh, sbr, sbk, soch, socr, sock, sohh, sohr, sohg, sosh, sosr, sosg,
            srct, srch, srcr, srck, srst, srsh, srsr,
            H, R, N, NT, n_row_tiles, row_start,
        ).launch(grid=[grid_x, grid_y, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        bias_ptr: cutlass.Int64,
        vk_ptr: cutlass.Int64,
        out_codes_ptr: cutlass.Int64,
        out_hi_ptr: cutlass.Int64,
        out_step_ptr: cutlass.Int64,
        out_rc_ptr: cutlass.Int64,
        out_rs_ptr: cutlass.Int64,
        sbh: cutlass.Int64,
        sbr: cutlass.Int64,
        sbk: cutlass.Int64,
        soch: cutlass.Int64,
        socr: cutlass.Int64,
        sock: cutlass.Int64,
        sohh: cutlass.Int64,
        sohr: cutlass.Int64,
        sohg: cutlass.Int64,
        sosh: cutlass.Int64,
        sosr: cutlass.Int64,
        sosg: cutlass.Int64,
        srct: cutlass.Int64,
        srch: cutlass.Int64,
        srcr: cutlass.Int64,
        srck: cutlass.Int64,
        srst: cutlass.Int64,
        srsh: cutlass.Int64,
        srsr: cutlass.Int64,
        H: cutlass.Int32,
        R: cutlass.Int32,
        N: cutlass.Int32,
        NT: cutlass.Int32,
        n_row_tiles: cutlass.Int32,
        row_start: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid_ht, grp, _ = cute.arch.block_idx()

        h = cutlass.Int64(pid_ht // n_row_tiles)
        ti_local = pid_ht % n_row_tiles
        warp = tidx // 32
        lane = tidx & 31

        k = grp * 32 + lane
        vk = k < N
        if cutlass.const_expr(self.has_vk):
            if vk:
                vk = ld_global_u8(vk_ptr + cutlass.Int64(k)) != 0
        has_v = warp_sum_f32(cutlass.Float32(1.0) if vk else cutlass.Float32(0.0)) > cutlass.Float32(0.0)

        grp64 = cutlass.Int64(grp)
        neg_inf = i32_as_f32(cutlass.Int32(_NEGINF_BITS))
        pos_inf = i32_as_f32(cutlass.Int32(_POSINF_BITS))
        int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
        fp16_max = cutlass.Float32(constants.PACKED_BIAS_FP16_MAX)
        scale_floor = cutlass.Float32(constants.PACKED_BIAS_SCALE_FLOOR)

        b_head = bias_ptr + h * sbh * cutlass.Int64(self.in_bytes)
        oc_head = out_codes_ptr + h * soch
        ohi_head = out_hi_ptr + h * sohh * cutlass.Int64(2)
        ost_head = out_step_ptr + h * sosh * cutlass.Int64(2)

        tj0 = grp * 2
        tj1 = grp * 2 + 1
        in_tj = tj0 < NT if lane < 16 else tj1 < NT
        tj_cur = tj0 if lane < 16 else tj1
        slot_cur = cutlass.Int64(ti_local * NT + tj_cur)

        for rr in cutlass.range_constexpr(4):  # 16 rows / 4 warps = 4 rows/warp
            rq = rr * 4 + warp
            r_local = ti_local * 16 + rq
            r_valid = r_local < R

            x_f32 = cutlass.Float32(0.0)
            if r_valid and vk:
                x_f32 = ld_elem_f32(
                    b_head + (cutlass.Int64(r_local) * sbr + cutlass.Int64(k) * sbk) * cutlass.Int64(self.in_bytes),
                    self.in_dt,
                )
            b_val = bf16_u16_to_f32(f32_to_bf16_u16(x_f32))

            hi_w = warp_max_f32(cutlass.Float32(cutlass.select_(vk, b_val, neg_inf)))
            lo_w = warp_min_f32(cutlass.Float32(cutlass.select_(vk, b_val, pos_inf)))
            hi = cutlass.Float32(cutlass.select_(has_v & r_valid, hi_w, 0.0))
            lo = cutlass.Float32(cutlass.select_(has_v & r_valid, lo_w, 0.0))

            raw_step = max_f32(div_rn_f32(hi - lo, cutlass.Float32(3.0)), scale_floor)
            step_bits = (f32_as_i32(raw_step) + cutlass.Int32(0x0000FFFF)) & cutlass.Int32(-65536)
            step = i32_as_f32(step_bits)
            for _ in cutlass.range_constexpr(4):
                if (hi - cutlass.Float32(3.0) * step) > lo:
                    step = i32_as_f32(f32_as_i32(step) + cutlass.Int32(0x00010000))

            q_f = clamp_f32(rint_f32(div_rn_f32(hi - b_val, step)), cutlass.Float32(0.0), cutlass.Float32(3.0)) if vk else cutlass.Float32(0.0)
            q_i = f32_to_s32_rni(q_f)

            # Pack 4 consecutive 2-bit codes along lane = 4*p + {0, 1, 2, 3}
            q1 = shfl_bfly_i32(q_i, 1)
            q2 = shfl_bfly_i32(q_i, 2)
            q3 = shfl_bfly_i32(q1, 2)
            if r_valid:
                r_global64 = cutlass.Int64(row_start + r_local)
                if (lane & 3) == 0:
                    b_byte = (q_i & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6)
                    b_col = grp64 * cutlass.Int64(8) + cutlass.Int64(lane >> 2)
                    st_global_u8(oc_head + r_global64 * socr + b_col * sock, b_byte)
                if lane == 0:
                    st_global_u16(ohi_head + (r_global64 * sohr + grp64 * sohg) * cutlass.Int64(2), f32_to_bf16_u16(hi))
                    st_global_u16(ost_head + (r_global64 * sosr + grp64 * sosg) * cutlass.Int64(2), f32_to_bf16_u16(step))

            # Single-pass 16x16 INT4 residual across halves (lanes 0..15 -> tj0, lanes 16..31 -> tj1)
            rem = cutlass.Float32(cutlass.select_(r_valid & vk, x_f32 - (hi - s32_to_f32(q_i) * step), 0.0))
            amax_h = group16_max_f32(abs_f32(rem))
            nz = amax_h > cutlass.Float32(0.0)
            raw_sc = min_f32(div_rn_f32(amax_h, int4_bias), fp16_max) if nz else cutlass.Float32(1.0)
            sc_f16 = f16_u16_to_f32(f32_to_f16_u16(raw_sc))
            sc_res = (sc_f16 if sc_f16 > cutlass.Float32(0.0) else max_f32(raw_sc, scale_floor)) if nz else cutlass.Float32(1.0)

            qr_s = clamp_f32(rint_f32(div_rn_f32(rem, sc_res)), -int4_bias, int4_bias) if nz else cutlass.Float32(0.0)
            qr_u4 = f32_to_s32_rni(qr_s) + cutlass.Int32(constants.PACKED_BIAS_INT4_BIAS)
            qr_odd = shfl_bfly_i32(qr_u4, 1)

            if in_tj:
                rq64 = cutlass.Int64(rq)
                if (lane & 1) == 0:
                    rk_byte = cutlass.Int64((lane & 15) >> 1)
                    rc_byte = (qr_u4 & 15) | ((qr_odd & 15) << 4)
                    st_global_u8(out_rc_ptr + slot_cur * srct + h * srch + rq64 * srcr + rk_byte * srck, rc_byte)
                if (lane & 15) == 0:
                    sc_out = f32_to_f16_u16(sc_res) if nz else cutlass.Int32(0)
                    st_global_u16(out_rs_ptr + (slot_cur * srst + h * srsh + rq64 * srsr) * cutlass.Int64(2), sc_out)


# ------------------------------------------------------------------ Packed-bias coordinate decoder helper


@cute.jit
def _decode_i4_pair_l2(
    codes_ptr: cutlass.Int64,
    scale_ptr: cutlass.Int64,
    slot_h: cutlass.Int64,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    sc_h: cutlass.Int64,
    sc_q: cutlass.Int64,
    ss_h: cutlass.Int64,
    ss_q: cutlass.Int64,
    s_dt: int,
):
    """Unpack aligned INT4 base column pair ``(k_c0, k_c0 + 1)`` for query ``q_row`` in log2 units."""
    log2_e = cutlass.Float32(constants.LOG2_E)
    q64 = cutlass.Int64(q_row)
    grp64 = cutlass.Int64(k_c0 >> 5)
    int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
    sb_bytes = cutlass.Int64(4 if s_dt == DTYPE_FP32 else 2)
    byte_idx = cutlass.Int64(k_c0 >> 1)
    p_i4 = ld_global_u8(codes_ptr + slot_h * sc_h + q64 * sc_q + byte_idx)
    sc = ld_elem_f32(scale_ptr + (slot_h * ss_h + q64 * ss_q + grp64) * sb_bytes, s_dt) * log2_e
    v0 = (s32_to_f32(p_i4 & 15) - int4_bias) * sc
    v1 = (s32_to_f32((p_i4 >> 4) & 15) - int4_bias) * sc
    return v0, v1


@cute.jit
def _decode_u2_pair_l2(
    codes_ptr: cutlass.Int64,
    bp0_ptr: cutlass.Int64,
    bp1_ptr: cutlass.Int64,
    slot_h: cutlass.Int64,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    sbc_h: cutlass.Int64,
    sbc_q: cutlass.Int64,
    sbs_h: cutlass.Int64,
    sbs_q: cutlass.Int64,
    bp0_dt: int,
    bp1_dt: int,
):
    """Unpack aligned U2-max base column pair ``(k_c0, k_c0 + 1)`` for query ``q_row`` in log2 units."""
    log2_e = cutlass.Float32(constants.LOG2_E)
    q64 = cutlass.Int64(q_row)
    grp64 = cutlass.Int64(k_c0 >> 5)
    bp0_bytes = cutlass.Int64(4 if bp0_dt == DTYPE_FP32 else 2)
    bp1_bytes = cutlass.Int64(4 if bp1_dt == DTYPE_FP32 else 2)
    hi = ld_elem_f32(bp0_ptr + (slot_h * sbs_h + q64 * sbs_q + grp64) * bp0_bytes, bp0_dt) * log2_e
    st = ld_elem_f32(bp1_ptr + (slot_h * sbs_h + q64 * sbs_q + grp64) * bp1_bytes, bp1_dt) * log2_e
    p_u2 = ld_global_u8(codes_ptr + slot_h * sbc_h + q64 * sbc_q + cutlass.Int64(k_c0 >> 2))
    sh0 = (k_c0 & 2) << 1  # 0 when col%4==0, 4 when col%4==2
    q0 = (p_u2 >> sh0) & 3
    q1 = (p_u2 >> (sh0 + 2)) & 3
    v0 = hi - s32_to_f32(q0) * st
    v1 = hi - s32_to_f32(q1) * st
    return v0, v1


@cute.jit
def _decode_base_pair_l2(
    base_codes_ptr: cutlass.Int64,
    bp0_ptr: cutlass.Int64,
    bp1_ptr: cutlass.Int64,
    i4_codes_ptr: cutlass.Int64,
    i4_scale_ptr: cutlass.Int64,
    slot_h: cutlass.Int64,
    use_int4: cutlass.Int32,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    sbc_h: cutlass.Int64,
    sbc_q: cutlass.Int64,
    sbs_h: cutlass.Int64,
    sbs_q: cutlass.Int64,
    si4c_h: cutlass.Int64,
    si4c_q: cutlass.Int64,
    si4s_h: cutlass.Int64,
    si4s_q: cutlass.Int64,
    base_mode: int,
    bp0_dt: int,
    bp1_dt: int,
    i4s_dt: int,
):
    """Unpack aligned column pair ``(k_c0, k_c0 + 1)`` for query ``q_row`` in log2 units."""
    if cutlass.const_expr(base_mode == 1):
        return _decode_i4_pair_l2(
            base_codes_ptr, bp0_ptr, slot_h, q_row, k_c0, sbc_h, sbc_q, sbs_h, sbs_q, bp0_dt
        )
    elif cutlass.const_expr(base_mode == 0):
        return _decode_u2_pair_l2(
            base_codes_ptr, bp0_ptr, bp1_ptr, slot_h, q_row, k_c0, sbc_h, sbc_q, sbs_h, sbs_q, bp0_dt, bp1_dt
        )
    else:
        v0 = cutlass.Float32(0.0)
        v1 = cutlass.Float32(0.0)
        if use_int4 != 0:
            v0, v1 = _decode_i4_pair_l2(
                i4_codes_ptr, i4_scale_ptr, slot_h, q_row, k_c0, si4c_h, si4c_q, si4s_h, si4s_q, i4s_dt
            )
        else:
            v0, v1 = _decode_u2_pair_l2(
                base_codes_ptr, bp0_ptr, bp1_ptr, slot_h, q_row, k_c0, sbc_h, sbc_q, sbs_h, sbs_q, bp0_dt, bp1_dt
            )
        return v0, v1


@cute.jit
def _decode_sparse_res_pair_l2(
    res_codes_ptr: cutlass.Int64,
    res_scales_ptr: cutlass.Int64,
    slot_map_ptr: cutlass.Int64,
    res_h: cutlass.Int64,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    NT: cutlass.Int32,
    srs_s: cutlass.Int64,
    srs_h: cutlass.Int64,
    srsc_s: cutlass.Int64,
    srsc_h: cutlass.Int64,
    rsc_dt: int,
):
    """Add sparse ``16x16`` INT4 residual log2 logits for ``(q_row, k_c0..k_c0+1)``."""
    tq = cutlass.Int64(q_row >> 4)
    tk = cutlass.Int64(k_c0 >> 4)
    slot = ld_global_b32(slot_map_ptr + (tq * cutlass.Int64(NT) + tk) * cutlass.Int64(4))
    v0 = cutlass.Float32(0.0)
    v1 = cutlass.Float32(0.0)
    if slot >= 0:
        slot64 = cutlass.Int64(slot)
        rq64 = cutlass.Int64(q_row & 15)
        rk_byte = cutlass.Int64((k_c0 & 15) >> 1)
        log2_e = cutlass.Float32(constants.LOG2_E)
        int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
        rp = ld_global_u8(res_codes_ptr + slot64 * srs_s + res_h * srs_h + rq64 * cutlass.Int64(8) + rk_byte)
        rsc_bytes = cutlass.Int64(4 if rsc_dt == DTYPE_FP32 else 2)
        rsc = ld_elem_f32(res_scales_ptr + (slot64 * srsc_s + res_h * srsc_h + rq64) * rsc_bytes, rsc_dt) * log2_e
        v0 = (s32_to_f32(rp & 15) - int4_bias) * rsc
        v1 = (s32_to_f32((rp >> 4) & 15) - int4_bias) * rsc
    return v0, v1


@cute.jit
def _load_base_group_l2(
    bp0_ptr: cutlass.Int64,
    bp1_ptr: cutlass.Int64,
    i4_scale_ptr: cutlass.Int64,
    slot_h: cutlass.Int64,
    use_int4: cutlass.Int32,
    q_row: cutlass.Int32,
    grp64: cutlass.Int64,
    sbs_h: cutlass.Int64,
    sbs_q: cutlass.Int64,
    si4s_h: cutlass.Int64,
    si4s_q: cutlass.Int64,
    base_mode: int,
    bp0_dt: int,
    bp1_dt: int,
    i4s_dt: int,
):
    """Load per-32-key-group base bias parameters once for ``q_row`` in log2 units."""
    log2_e = cutlass.Float32(constants.LOG2_E)
    q64 = cutlass.Int64(q_row)
    if cutlass.const_expr(base_mode == 1):
        sb_bytes = cutlass.Int64(4 if bp0_dt == DTYPE_FP32 else 2)
        sc = ld_elem_f32(bp0_ptr + (slot_h * sbs_h + q64 * sbs_q + grp64) * sb_bytes, bp0_dt) * log2_e
        return sc, cutlass.Float32(0.0)
    elif cutlass.const_expr(base_mode == 0):
        bp0_bytes = cutlass.Int64(4 if bp0_dt == DTYPE_FP32 else 2)
        bp1_bytes = cutlass.Int64(4 if bp1_dt == DTYPE_FP32 else 2)
        hi = ld_elem_f32(bp0_ptr + (slot_h * sbs_h + q64 * sbs_q + grp64) * bp0_bytes, bp0_dt) * log2_e
        st = ld_elem_f32(bp1_ptr + (slot_h * sbs_h + q64 * sbs_q + grp64) * bp1_bytes, bp1_dt) * log2_e
        return hi, st
    else:
        p0 = cutlass.Float32(0.0)
        p1 = cutlass.Float32(0.0)
        if use_int4 != 0:
            sb_bytes = cutlass.Int64(4 if i4s_dt == DTYPE_FP32 else 2)
            p0 = ld_elem_f32(i4_scale_ptr + (slot_h * si4s_h + q64 * si4s_q + grp64) * sb_bytes, i4s_dt) * log2_e
        else:
            bp0_bytes = cutlass.Int64(4 if bp0_dt == DTYPE_FP32 else 2)
            bp1_bytes = cutlass.Int64(4 if bp1_dt == DTYPE_FP32 else 2)
            p0 = ld_elem_f32(bp0_ptr + (slot_h * sbs_h + q64 * sbs_q + grp64) * bp0_bytes, bp0_dt) * log2_e
            p1 = ld_elem_f32(bp1_ptr + (slot_h * sbs_h + q64 * sbs_q + grp64) * bp1_bytes, bp1_dt) * log2_e
        return p0, p1


@cute.jit
def _decode_base_codes_l2(
    base_codes_ptr: cutlass.Int64,
    i4_codes_ptr: cutlass.Int64,
    slot_h: cutlass.Int64,
    use_int4: cutlass.Int32,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    p0: cutlass.Float32,
    p1: cutlass.Float32,
    sbc_h: cutlass.Int64,
    sbc_q: cutlass.Int64,
    si4c_h: cutlass.Int64,
    si4c_q: cutlass.Int64,
    base_mode: int,
):
    """Decode aligned column pair ``(k_c0, k_c0 + 1)`` from preloaded group parameters."""
    q64 = cutlass.Int64(q_row)
    int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
    if cutlass.const_expr(base_mode == 1):
        p_i4 = ld_global_u8(base_codes_ptr + slot_h * sbc_h + q64 * sbc_q + cutlass.Int64(k_c0 >> 1))
        v0 = (s32_to_f32(p_i4 & 15) - int4_bias) * p0
        v1 = (s32_to_f32((p_i4 >> 4) & 15) - int4_bias) * p0
        return v0, v1
    elif cutlass.const_expr(base_mode == 0):
        p_u2 = ld_global_u8(base_codes_ptr + slot_h * sbc_h + q64 * sbc_q + cutlass.Int64(k_c0 >> 2))
        sh0 = (k_c0 & 2) << 1
        q0 = (p_u2 >> sh0) & 3
        q1 = (p_u2 >> (sh0 + 2)) & 3
        return p0 - s32_to_f32(q0) * p1, p0 - s32_to_f32(q1) * p1
    else:
        v0 = cutlass.Float32(0.0)
        v1 = cutlass.Float32(0.0)
        if use_int4 != 0:
            p_i4 = ld_global_u8(i4_codes_ptr + slot_h * si4c_h + q64 * si4c_q + cutlass.Int64(k_c0 >> 1))
            v0 = (s32_to_f32(p_i4 & 15) - int4_bias) * p0
            v1 = (s32_to_f32((p_i4 >> 4) & 15) - int4_bias) * p0
        else:
            p_u2 = ld_global_u8(base_codes_ptr + slot_h * sbc_h + q64 * sbc_q + cutlass.Int64(k_c0 >> 2))
            sh0 = (k_c0 & 2) << 1
            q0 = (p_u2 >> sh0) & 3
            q1 = (p_u2 >> (sh0 + 2)) & 3
            v0 = p0 - s32_to_f32(q0) * p1
            v1 = p0 - s32_to_f32(q1) * p1
        return v0, v1


@cute.jit
def _decode_sparse_res_codes_l2(
    res_codes_ptr: cutlass.Int64,
    res_h: cutlass.Int64,
    slot: cutlass.Int32,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    srs_s: cutlass.Int64,
    srs_h: cutlass.Int64,
    rsc: cutlass.Float32,
):
    """Decode sparse ``16x16`` INT4 residual codes from hoisted tile ``slot`` and row scale ``rsc``."""
    slot64 = cutlass.Int64(slot)
    rq64 = cutlass.Int64(q_row & 15)
    rk_byte = cutlass.Int64((k_c0 & 15) >> 1)
    int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
    rp = ld_global_u8(res_codes_ptr + slot64 * srs_s + res_h * srs_h + rq64 * cutlass.Int64(8) + rk_byte)
    v0 = (s32_to_f32(rp & 15) - int4_bias) * rsc
    v1 = (s32_to_f32((rp >> 4) & 15) - int4_bias) * rsc
    return v0, v1


@cute.jit
def _decode_local_res_pair_l2(
    loc_codes_ptr: cutlass.Int64,
    loc_scales_ptr: cutlass.Int64,
    slot_h: cutlass.Int64,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    local_band: int,
    slc_h: cutlass.Int64,
    slc_t: cutlass.Int64,
    slc_d: cutlass.Int64,
    sls_h: cutlass.Int64,
    sls_t: cutlass.Int64,
    sls_d: cutlass.Int64,
):
    """Add sequence-band ``16x16`` INT4 residual log2 logits for ``(q_row, k_c0..k_c0+1)``."""
    tq = cutlass.Int64(q_row >> 4)
    tk = k_c0 >> 4
    diff = tk - (q_row >> 4) + local_band
    v0 = cutlass.Float32(0.0)
    v1 = cutlass.Float32(0.0)
    if diff >= 0 and diff < (2 * local_band + 1):
        diff64 = cutlass.Int64(diff)
        rq64 = cutlass.Int64(q_row & 15)
        rk_byte = cutlass.Int64((k_c0 & 15) >> 1)
        log2_e = cutlass.Float32(constants.LOG2_E)
        int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
        rp = ld_global_u8(
            loc_codes_ptr + slot_h * slc_h + tq * slc_t + diff64 * slc_d + rq64 * cutlass.Int64(8) + rk_byte
        )
        lsc = ld_elem_f32(
            loc_scales_ptr + (slot_h * sls_h + tq * sls_t + diff64 * sls_d + rq64) * cutlass.Int64(2),
            DTYPE_FP16,
        ) * log2_e
        v0 = (s32_to_f32(rp & 15) - int4_bias) * lsc
        v1 = (s32_to_f32((rp >> 4) & 15) - int4_bias) * lsc
    return v0, v1


@cute.jit
def _decode_local_res_codes_l2(
    loc_codes_ptr: cutlass.Int64,
    slot_h: cutlass.Int64,
    tq64: cutlass.Int64,
    diff64: cutlass.Int64,
    q_row: cutlass.Int32,
    k_c0: cutlass.Int32,
    slc_h: cutlass.Int64,
    slc_t: cutlass.Int64,
    slc_d: cutlass.Int64,
    lsc: cutlass.Float32,
):
    """Decode sequence-band ``16x16`` INT4 residual codes from hoisted ``tq64``, ``diff64``, and scale ``lsc``."""
    rq64 = cutlass.Int64(q_row & 15)
    rk_byte = cutlass.Int64((k_c0 & 15) >> 1)
    int4_bias = cutlass.Float32(float(constants.PACKED_BIAS_INT4_BIAS))
    rp = ld_global_u8(
        loc_codes_ptr + slot_h * slc_h + tq64 * slc_t + diff64 * slc_d + rq64 * cutlass.Int64(8) + rk_byte
    )
    v0 = (s32_to_f32(rp & 15) - int4_bias) * lsc
    v1 = (s32_to_f32((rp >> 4) & 15) - int4_bias) * lsc
    return v0, v1


@cute.jit
def _pb_swz(row: cutlass.Int32, chk: cutlass.Int32, d_chunks: int):
    if cutlass.const_expr(d_chunks == 2):
        return chk ^ ((row >> 2) & 1)
    elif cutlass.const_expr(d_chunks == 4):
        return chk ^ ((row >> 1) & 3)
    else:
        return chk ^ (row & 7)


@cute.jit
def _pb_load_mat_async(
    base_ptr: cutlass.Int64,
    tile_u32: cutlass.Int32,
    row0: cutlass.Int32,
    max_row: cutlass.Int32,
    max_col: cutlass.Int32,
    s_row: cutlass.Int64,
    tidx: cutlass.Int32,
    rows_tile: int,
    d_chunks: int,
):
    iters = (rows_tile * d_chunks) // _THREADS
    for it in cutlass.range_constexpr(iters):
        chunk_idx = tidx + it * _THREADS
        r_loc = chunk_idx // d_chunks
        c_chk = chunk_idx % d_chunks
        swz_c = _pb_swz(r_loc, c_chk, d_chunks)
        smem_addr = tile_u32 + (r_loc * d_chunks + swz_c) * 16
        g_row = row0 + r_loc
        g_col = c_chk * 8
        ok = (g_row < max_row) and (g_col < max_col)
        sr = cutlass.Int64(g_row) if ok else cutlass.Int64(0)
        sc = cutlass.Int64(g_col) if ok else cutlass.Int64(0)
        valid_i32 = cutlass.Int32(1) if ok else cutlass.Int32(0)
        cp_async_cg_16_pred(smem_addr, base_ptr + (sr * s_row + sc) * cutlass.Int64(2), valid_i32)


@cute.jit
def _pb_load_mat_scalar(
    base_ptr: cutlass.Int64,
    tile_u32: cutlass.Int32,
    row0: cutlass.Int32,
    max_row: cutlass.Int32,
    max_col: cutlass.Int32,
    s_row: cutlass.Int64,
    s_col: cutlass.Int64,
    tidx: cutlass.Int32,
    rows_tile: int,
    d_smem: int,
    d_chunks: int,
    in_dt: int,
):
    total_elems = rows_tile * d_smem
    iters = (total_elems + _THREADS - 1) // _THREADS
    for it in cutlass.range_constexpr(iters):
        flat = tidx + it * _THREADS
        if flat < total_elems:
            r_loc = flat // d_smem
            c_loc = flat % d_smem
            g_row = row0 + r_loc
            val = cutlass.Float32(0.0)
            if g_row < max_row and c_loc < max_col:
                val = ld_elem_f32(
                    base_ptr + (cutlass.Int64(g_row) * s_row + cutlass.Int64(c_loc) * s_col) * cutlass.Int64(2),
                    in_dt,
                )
            chk = c_loc >> 3
            swz_c = _pb_swz(r_loc, chk, d_chunks)
            st_shared_half_from_f32(tile_u32 + (r_loc * d_chunks + swz_c) * 16 + (c_loc & 7) * 2, val, in_dt)


# ------------------------------------------------------------------ 16-bit & FP32 Packed-Bias FlashAttention


class _PackedBiasFwd16Kernel:
    """16-bit FlashAttention with swizzled SMEM, cp.async, ldmatrix, and hoisted packed-bias decoding."""

    def __init__(
        self,
        in_dt: int,
        out_dt: int,
        bp0_dt: int,
        bp1_dt: int,
        i4s_dt: int,
        rsc_dt: int,
        d_tiles: int,
        rows: int,
        base_mode: int,
        local_band: int,
        has_res: bool,
        has_head_res_map: bool,
        has_mask: bool,
        vec_q: bool = False,
        vec_kv: bool = False,
        vec_out: bool = False,
        local_all_heads: bool = False,
    ):
        self.in_dt = int(in_dt)
        self.out_dt = int(out_dt)
        self.bp0_dt = int(bp0_dt)
        self.bp1_dt = int(bp1_dt)
        self.i4s_dt = int(i4s_dt)
        self.rsc_dt = int(rsc_dt)
        self.d_tiles = int(d_tiles)
        self.d_pad = self.d_tiles * 16
        d_smem = 16
        while d_smem < self.d_pad:
            d_smem *= 2
        self.d_smem = d_smem
        self.d_chunks = self.d_smem // 8
        self.rows = int(rows)
        self.base_mode = int(base_mode)
        self.local_band = int(local_band)
        self.local_all_heads = bool(local_all_heads)
        self.has_res = bool(has_res)
        self.has_head_res_map = bool(has_head_res_map)
        self.has_mask = bool(has_mask)
        self.vec_q = bool(vec_q)
        self.vec_kv = bool(vec_kv)
        self.vec_out = bool(vec_out)
        self.q_in_reg = (self.rows * self.d_tiles) <= 6

        self.bias_stride_f32 = _BK + 4  # 68
        tile_words = _BQ * (self.d_smem // 2)
        sq_words = 0 if self.q_in_reg else (self.rows * tile_words)
        sk_words = tile_words
        sv_words = tile_words
        sbias_words = (_BQ * self.bias_stride_f32) if self.rows > 1 else 0
        self.words = sq_words + sk_words + sv_words + sbias_words + 64
        self.storage = None

    @cute.jit
    def __call__(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        bc_ptr: cutlass.Int64,
        bp0_ptr: cutlass.Int64,
        bp1_ptr: cutlass.Int64,
        i4c_ptr: cutlass.Int64,
        i4s_ptr: cutlass.Int64,
        ht_ptr: cutlass.Int64,
        hs_ptr: cutlass.Int64,
        lc_ptr: cutlass.Int64,
        ls_ptr: cutlass.Int64,
        rc_ptr: cutlass.Int64,
        rs_ptr: cutlass.Int64,
        sm_ptr: cutlass.Int64,
        bh_ptr: cutlass.Int64,
        hrs_ptr: cutlass.Int64,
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
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        sbc_h: cutlass.Int64,
        sbc_q: cutlass.Int64,
        sbs_h: cutlass.Int64,
        sbs_q: cutlass.Int64,
        si4c_h: cutlass.Int64,
        si4c_q: cutlass.Int64,
        si4s_h: cutlass.Int64,
        si4s_q: cutlass.Int64,
        slc_h: cutlass.Int64,
        slc_t: cutlass.Int64,
        slc_d: cutlass.Int64,
        sls_h: cutlass.Int64,
        sls_t: cutlass.Int64,
        sls_d: cutlass.Int64,
        srs_s: cutlass.Int64,
        srs_h: cutlass.Int64,
        srsc_s: cutlass.Int64,
        srsc_h: cutlass.Int64,
        B: cutlass.Int32,
        H: cutlass.Int32,
        N: cutlass.Int32,
        D: cutlass.Int32,
        NT: cutlass.Int32,
        NQ_BLKS: cutlass.Int32,
        NK_BLKS: cutlass.Int32,
        RBLKS: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = make_aligned_smem_struct(self.words)
        self.kernel(
            q_ptr, k_ptr, v_ptr, mask_ptr, out_ptr,
            bc_ptr, bp0_ptr, bp1_ptr, i4c_ptr, i4s_ptr, ht_ptr, hs_ptr,
            lc_ptr, ls_ptr,
            rc_ptr, rs_ptr, sm_ptr, bh_ptr, hrs_ptr,
            sq0, sq1, sq2, sq3, sk0, sk1, sk2, sk3, sv0, sv1, sv2, sv3, sm0, sm1, so0, so1, so2, so3,
            sbc_h, sbc_q, sbs_h, sbs_q, si4c_h, si4c_q, si4s_h, si4s_q,
            slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
            srs_s, srs_h, srsc_s, srsc_h,
            B, N, D, NT, NQ_BLKS, NK_BLKS, RBLKS, scale, mask_value,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        bc_ptr: cutlass.Int64,
        bp0_ptr: cutlass.Int64,
        bp1_ptr: cutlass.Int64,
        i4c_ptr: cutlass.Int64,
        i4s_ptr: cutlass.Int64,
        ht_ptr: cutlass.Int64,
        hs_ptr: cutlass.Int64,
        lc_ptr: cutlass.Int64,
        ls_ptr: cutlass.Int64,
        rc_ptr: cutlass.Int64,
        rs_ptr: cutlass.Int64,
        sm_ptr: cutlass.Int64,
        bh_ptr: cutlass.Int64,
        hrs_ptr: cutlass.Int64,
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
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        sbc_h: cutlass.Int64,
        sbc_q: cutlass.Int64,
        sbs_h: cutlass.Int64,
        sbs_q: cutlass.Int64,
        si4c_h: cutlass.Int64,
        si4c_q: cutlass.Int64,
        si4s_h: cutlass.Int64,
        si4s_q: cutlass.Int64,
        slc_h: cutlass.Int64,
        slc_t: cutlass.Int64,
        slc_d: cutlass.Int64,
        sls_h: cutlass.Int64,
        sls_t: cutlass.Int64,
        sls_d: cutlass.Int64,
        srs_s: cutlass.Int64,
        srs_h: cutlass.Int64,
        srsc_s: cutlass.Int64,
        srsc_h: cutlass.Int64,
        B: cutlass.Int32,
        N: cutlass.Int32,
        D: cutlass.Int32,
        NT: cutlass.Int32,
        NQ_BLKS: cutlass.Int32,
        NK_BLKS: cutlass.Int32,
        RBLKS: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        per_head = NQ_BLKS * RBLKS
        h_i32 = pid // per_head
        rem = pid - h_i32 * per_head
        pid_q = rem // RBLKS
        rb = rem - pid_q * RBLKS
        h64 = cutlass.Int64(h_i32)

        q0 = pid_q * _BQ
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        gid = lane >> 2
        tid = lane & 3
        lane_sub16 = lane & 15
        lane_hi = lane >> 4
        lane_mid = (lane >> 3) & 1
        lane_trans_k = (lane_hi << 3) | (lane & 7)

        if cutlass.const_expr(self.base_mode == 2):
            tier_h = ld_global_b32(ht_ptr + h64 * cutlass.Int64(4))
            slot_h = cutlass.Int64(ld_global_b32(hs_ptr + h64 * cutlass.Int64(4)))
            use_int4 = cutlass.Int32(1) if tier_h == 2 else cutlass.Int32(0)
        else:
            slot_h = h64
            use_int4 = cutlass.Int32(1) if self.base_mode == 1 else cutlass.Int32(0)
        loc_h = slot_h
        if cutlass.const_expr(self.local_all_heads):
            loc_h = h64

        if cutlass.const_expr(self.has_res):
            if cutlass.const_expr(self.has_head_res_map):
                res_h = cutlass.Int64(ld_global_b32(hrs_ptr + h64 * cutlass.Int64(4)))
                head_has_res = res_h >= 0
            else:
                res_h = h64
                head_has_res = True
        else:
            res_h = h64
            head_has_res = False

        b_base = rb * self.rows
        rem_b = B - b_base
        count = cutlass.Int32(cutlass.select_(rem_b < self.rows, rem_b, cutlass.Int32(self.rows)))

        neg_inf = i32_as_f32(cutlass.Int32(_NEGINF_BITS))
        log2_e = cutlass.Float32(constants.LOG2_E)
        qk_scale = scale * log2_e
        add_mask = mask_value * log2_e

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        tile_words = _BQ * (self.d_smem // 2)
        sq_words = 0 if self.q_in_reg else (self.rows * tile_words)
        sq_base_u32 = smem_u32
        sk_u32 = smem_u32 + sq_words * 4
        sv_u32 = sk_u32 + tile_words * 4
        sbias_u32 = sv_u32 + tile_words * 4
        sbias_words = (_BQ * self.bias_stride_f32) if self.rows > 1 else 0
        smask_u32 = sbias_u32 + sbias_words * 4

        if cutlass.const_expr(self.q_in_reg):
            q_reg = cute.make_rmem_tensor((self.rows * self.d_tiles * 4,), cutlass.Int32)
            for p_r in cutlass.range_constexpr(self.rows):
                p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
                p_qb = q_ptr + (cutlass.Int64(p_br) * sq0 + h64 * sq1) * cutlass.Int64(2)
                if cutlass.const_expr(self.vec_q):
                    _pb_load_mat_async(p_qb, sk_u32, q0, N, D, sq2, tidx, _BQ, self.d_chunks)
                    cp_async_commit()
                    cp_async_wait_group_0()
                else:
                    _pb_load_mat_scalar(
                        p_qb, sk_u32, q0, N, D, sq2, sq3, tidx, _BQ, self.d_smem, self.d_chunks, self.in_dt
                    )
                cute.arch.sync_threads()
                q_pro_row = warp * 16 + lane_sub16
                for qd_t in cutlass.range_constexpr(self.d_tiles):
                    q_pro_chk = qd_t * 2 + lane_hi
                    qa0, qa1, qa2, qa3 = ldmatrix_m8n8_x4_b16(
                        sk_u32 + (q_pro_row * self.d_chunks + _pb_swz(q_pro_row, q_pro_chk, self.d_chunks)) * 16
                    )
                    qb_idx = (p_r * self.d_tiles + qd_t) * 4
                    q_reg[qb_idx + 0] = qa0
                    q_reg[qb_idx + 1] = qa1
                    q_reg[qb_idx + 2] = qa2
                    q_reg[qb_idx + 3] = qa3
                cute.arch.sync_threads()
        else:
            q_reg = cute.make_rmem_tensor((4,), cutlass.Int32)
            q_reg.fill(0)
            for p_r in cutlass.range_constexpr(self.rows):
                p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
                p_qb = q_ptr + (cutlass.Int64(p_br) * sq0 + h64 * sq1) * cutlass.Int64(2)
                sq_r = sq_base_u32 + (p_r * tile_words) * 4
                if cutlass.const_expr(self.vec_q):
                    _pb_load_mat_async(p_qb, sq_r, q0, N, D, sq2, tidx, _BQ, self.d_chunks)
                else:
                    _pb_load_mat_scalar(
                        p_qb, sq_r, q0, N, D, sq2, sq3, tidx, _BQ, self.d_smem, self.d_chunks, self.in_dt
                    )
            if cutlass.const_expr(self.vec_q):
                cp_async_commit()
                cp_async_wait_group_0()
            cute.arch.sync_threads()

        d_n8 = self.d_tiles * 2
        acc_stride = d_n8 * 4
        acc_o = cute.make_rmem_tensor((self.rows * acc_stride,), cutlass.Float32)
        m_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
        l_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
        acc_o.fill(0.0)
        for ri in cutlass.range_constexpr(self.rows * 2):
            m_reg[ri] = neg_inf
        l_reg.fill(0.0)

        for k_blk_idx in cutlass.range(NK_BLKS, unroll=1):
            start = k_blk_idx * _BK
            blk_has_local = cutlass.Int32(0)
            if cutlass.const_expr(self.local_band > 0):
                head_has_local = cutlass.Int32(1)
                if cutlass.const_expr(not self.local_all_heads):
                    if use_int4 != 0:
                        head_has_local = cutlass.Int32(0)
                if head_has_local != 0:
                    max_blk_dist = (self.local_band + 3) // 4
                    blk_dist = pid_q - k_blk_idx
                    if blk_dist >= -max_blk_dist and blk_dist <= max_blk_dist:
                        blk_has_local = cutlass.Int32(1)
            blk_has_res_flag = cutlass.Int32(0)
            if cutlass.const_expr(self.has_res):
                if head_has_res:
                    blk_has_res_flag = ld_global_u8(bh_ptr + cutlass.Int64(pid_q) * cutlass.Int64(NK_BLKS) + cutlass.Int64(k_blk_idx))

            # For R > 1, cooperatively unpack shared [64, 64] log2 bias into SMEM once per k_blk
            if cutlass.const_expr(self.rows > 1):
                for pair_it in cutlass.range_constexpr(16):  # 64 * 32 = 2048 pairs / 128 threads = 16
                    flat_p = tidx + pair_it * _THREADS
                    b_qr_loc = flat_p // 32
                    kp_loc = (flat_p % 32) * 2
                    qg = q0 + b_qr_loc
                    kg = start + kp_loc
                    bv0 = cutlass.Float32(0.0)
                    bv1 = cutlass.Float32(0.0)
                    if qg < N and kg < N:
                        bv0, bv1 = _decode_base_pair_l2(
                            bc_ptr, bp0_ptr, bp1_ptr, i4c_ptr, i4s_ptr, slot_h, use_int4, qg, kg,
                            sbc_h, sbc_q, sbs_h, sbs_q, si4c_h, si4c_q, si4s_h, si4s_q,
                            self.base_mode, self.bp0_dt, self.bp1_dt, self.i4s_dt,
                        )
                        added_local = cutlass.Int32(0)
                        if cutlass.const_expr(self.local_band > 0):
                            if blk_has_local != 0:
                                diff_p = (kg >> 4) - (qg >> 4) + self.local_band
                                if diff_p >= 0 and diff_p < (2 * self.local_band + 1):
                                    loc_v0, loc_v1 = _decode_local_res_pair_l2(
                                        lc_ptr, ls_ptr, loc_h, qg, kg, self.local_band,
                                        slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
                                    )
                                    bv0 = bv0 + loc_v0
                                    bv1 = bv1 + loc_v1
                                    added_local = cutlass.Int32(1)
                        if cutlass.const_expr(self.has_res):
                            if blk_has_res_flag != 0 and added_local == 0:
                                rv0, rv1 = _decode_sparse_res_pair_l2(
                                    rc_ptr, rs_ptr, sm_ptr, res_h, qg, kg, NT,
                                    srs_s, srs_h, srsc_s, srsc_h, self.rsc_dt,
                                )
                                bv0 = bv0 + rv0
                                bv1 = bv1 + rv1
                    st_shared_f32(sbias_u32 + (b_qr_loc * self.bias_stride_f32 + kp_loc) * 4, bv0)
                    st_shared_f32(sbias_u32 + (b_qr_loc * self.bias_stride_f32 + kp_loc + 1) * 4, bv1)

            for r_idx in cutlass.range_constexpr(self.rows):
                br = b_base + cutlass.Int32(cutlass.select_(r_idx < count, cutlass.Int32(r_idx), count - 1))
                br64 = cutlass.Int64(br)
                kb = k_ptr + (br64 * sk0 + h64 * sk1) * cutlass.Int64(2)
                vb = v_ptr + (br64 * sv0 + h64 * sv1) * cutlass.Int64(2)
                mb = mask_ptr + br64 * sm0

                if cutlass.const_expr(self.vec_kv):
                    _pb_load_mat_async(kb, sk_u32, start, N, D, sk2, tidx, _BK, self.d_chunks)
                    cp_async_commit()
                    _pb_load_mat_async(vb, sv_u32, start, N, D, sv2, tidx, _BK, self.d_chunks)
                    cp_async_commit()
                else:
                    _pb_load_mat_scalar(
                        kb, sk_u32, start, N, D, sk2, sk3, tidx, _BK, self.d_smem, self.d_chunks, self.in_dt
                    )
                    _pb_load_mat_scalar(
                        vb, sv_u32, start, N, D, sv2, sv3, tidx, _BK, self.d_smem, self.d_chunks, self.in_dt
                    )

                if cutlass.const_expr(self.has_mask):
                    if tidx < _BK:
                        kg_m = start + tidx
                        keep_i = cutlass.Int32(0)
                        if kg_m < N:
                            if ld_global_u8(mb + cutlass.Int64(kg_m) * sm1) != 0:
                                keep_i = cutlass.Int32(1)
                        st_shared_f32(smask_u32 + tidx * 4, i32_as_f32(keep_i))

                if cutlass.const_expr(self.vec_kv):
                    cp_async_wait_group_1()
                cute.arch.sync_threads()

                scores = cute.make_rmem_tensor((32,), cutlass.Float32)
                scores.fill(0.0)
                sq_r_u32 = sq_base_u32 + (r_idx * tile_words) * 4
                q_mma_row = warp * 16 + lane_sub16
                for d_tile in cutlass.range_constexpr(self.d_tiles):
                    if cutlass.const_expr(self.q_in_reg):
                        qb_r = (r_idx * self.d_tiles + d_tile) * 4
                        a0, a1, a2, a3 = q_reg[qb_r + 0], q_reg[qb_r + 1], q_reg[qb_r + 2], q_reg[qb_r + 3]
                    else:
                        q_mma_chk = d_tile * 2 + lane_hi
                        a0, a1, a2, a3 = ldmatrix_m8n8_x4_b16(
                            sq_r_u32 + (q_mma_row * self.d_chunks + _pb_swz(q_mma_row, q_mma_chk, self.d_chunks)) * 16
                        )
                    kd_chk = d_tile * 2 + lane_mid
                    for kj_pair in cutlass.range_constexpr(4):
                        kr_loc = kj_pair * 16 + lane_trans_k
                        k00, k01, k10, k11 = ldmatrix_m8n8_x4_b16(
                            sk_u32 + (kr_loc * self.d_chunks + _pb_swz(kr_loc, kd_chk, self.d_chunks)) * 16
                        )
                        b0 = (kj_pair * 2) * 4
                        b1 = b0 + 4
                        s0, s1, s2, s3 = mma_m16n8k16_f32(
                            self.in_dt, a0, a1, a2, a3, k00, k01,
                            scores[b0 + 0], scores[b0 + 1], scores[b0 + 2], scores[b0 + 3],
                        )
                        scores[b0 + 0], scores[b0 + 1], scores[b0 + 2], scores[b0 + 3] = s0, s1, s2, s3
                        t0, t1, t2, t3 = mma_m16n8k16_f32(
                            self.in_dt, a0, a1, a2, a3, k10, k11,
                            scores[b1 + 0], scores[b1 + 1], scores[b1 + 2], scores[b1 + 3],
                        )
                        scores[b1 + 0], scores[b1 + 1], scores[b1 + 2], scores[b1 + 3] = t0, t1, t2, t3

                row_lo_loc = warp * 16 + gid
                row_hi_loc = row_lo_loc + 8
                qg_lo = q0 + row_lo_loc
                qg_hi = q0 + row_hi_loc
                rmax0 = neg_inf
                rmax1 = neg_inf
                if cutlass.const_expr(self.rows > 1):
                    for kj in cutlass.range_constexpr(8):
                        base = kj * 4
                        k_loc0 = kj * 8 + 2 * tid
                        k_loc1 = k_loc0 + 1
                        kg0 = start + k_loc0
                        kg1 = start + k_loc1

                        sv00 = scores[base + 0] * qk_scale + ld_shared_f32(sbias_u32 + (row_lo_loc * self.bias_stride_f32 + k_loc0) * 4)
                        sv01 = scores[base + 1] * qk_scale + ld_shared_f32(sbias_u32 + (row_lo_loc * self.bias_stride_f32 + k_loc1) * 4)
                        sv10 = scores[base + 2] * qk_scale + ld_shared_f32(sbias_u32 + (row_hi_loc * self.bias_stride_f32 + k_loc0) * 4)
                        sv11 = scores[base + 3] * qk_scale + ld_shared_f32(sbias_u32 + (row_hi_loc * self.bias_stride_f32 + k_loc1) * 4)

                        if cutlass.const_expr(self.has_mask):
                            kp0 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc0 * 4))
                            kp1 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc1 * 4))
                            if kp0 == 0:
                                sv00 = sv00 - add_mask
                                sv10 = sv10 - add_mask
                            if kp1 == 0:
                                sv01 = sv01 - add_mask
                                sv11 = sv11 - add_mask

                        if kg0 >= N:
                            sv00 = neg_inf
                            sv10 = neg_inf
                        if kg1 >= N:
                            sv01 = neg_inf
                            sv11 = neg_inf

                        scores[base + 0] = sv00
                        scores[base + 1] = sv01
                        scores[base + 2] = sv10
                        scores[base + 3] = sv11
                        rmax0 = max_f32(rmax0, max_f32(sv00, sv01))
                        rmax1 = max_f32(rmax1, max_f32(sv10, sv11))
                else:
                    tq64 = cutlass.Int64((q0 >> 4) + warp)
                    rsc_bytes = cutlass.Int64(4 if self.rsc_dt == DTYPE_FP32 else 2)
                    for g in cutlass.range_constexpr(2):
                        k_g = start + g * 32
                        grp64 = cutlass.Int64(k_g >> 5)
                        plo0 = cutlass.Float32(0.0)
                        plo1 = cutlass.Float32(0.0)
                        phi0 = cutlass.Float32(0.0)
                        phi1 = cutlass.Float32(0.0)
                        if k_g < N:
                            if qg_lo < N:
                                plo0, plo1 = _load_base_group_l2(
                                    bp0_ptr, bp1_ptr, i4s_ptr, slot_h, use_int4, qg_lo, grp64,
                                    sbs_h, sbs_q, si4s_h, si4s_q,
                                    self.base_mode, self.bp0_dt, self.bp1_dt, self.i4s_dt,
                                )
                            if qg_hi < N:
                                phi0, phi1 = _load_base_group_l2(
                                    bp0_ptr, bp1_ptr, i4s_ptr, slot_h, use_int4, qg_hi, grp64,
                                    sbs_h, sbs_q, si4s_h, si4s_q,
                                    self.base_mode, self.bp0_dt, self.bp1_dt, self.i4s_dt,
                                )
                        for sub_t in cutlass.range_constexpr(2):
                            t_idx = g * 2 + sub_t
                            k_t = start + t_idx * 16
                            res_slot = cutlass.Int32(-1)
                            rsc_lo = cutlass.Float32(0.0)
                            rsc_hi = cutlass.Float32(0.0)
                            in_local = cutlass.Int32(0)
                            diff_loc64 = cutlass.Int64(0)
                            lsc_lo = cutlass.Float32(0.0)
                            lsc_hi = cutlass.Float32(0.0)
                            if cutlass.const_expr(self.local_band > 0):
                                if blk_has_local != 0 and k_t < N and qg_lo < N:
                                    diff_loc = cutlass.Int32(k_t >> 4) - cutlass.Int32(tq64) + self.local_band
                                    if diff_loc >= 0 and diff_loc < (2 * self.local_band + 1):
                                        in_local = cutlass.Int32(1)
                                        diff_loc64 = cutlass.Int64(diff_loc)
                                        lsc_lo = ld_elem_f32(
                                            ls_ptr + (loc_h * sls_h + tq64 * sls_t + diff_loc64 * sls_d + cutlass.Int64(qg_lo & 15)) * cutlass.Int64(2),
                                            DTYPE_FP16,
                                        ) * log2_e
                                        if qg_hi < N:
                                            lsc_hi = ld_elem_f32(
                                                ls_ptr + (loc_h * sls_h + tq64 * sls_t + diff_loc64 * sls_d + cutlass.Int64(qg_hi & 15)) * cutlass.Int64(2),
                                                DTYPE_FP16,
                                            ) * log2_e
                            if cutlass.const_expr(self.has_res):
                                if blk_has_res_flag != 0 and in_local == 0 and k_t < N and qg_lo < N:
                                    tk64 = cutlass.Int64(k_t >> 4)
                                    res_slot = ld_global_b32(sm_ptr + (tq64 * cutlass.Int64(NT) + tk64) * cutlass.Int64(4))
                                    if res_slot >= 0:
                                        res_slot64 = cutlass.Int64(res_slot)
                                        rsc_lo = ld_elem_f32(
                                            rs_ptr + (res_slot64 * srsc_s + res_h * srsc_h + cutlass.Int64(qg_lo & 15)) * rsc_bytes,
                                            self.rsc_dt,
                                        ) * log2_e
                                        if qg_hi < N:
                                            rsc_hi = ld_elem_f32(
                                                rs_ptr + (res_slot64 * srsc_s + res_h * srsc_h + cutlass.Int64(qg_hi & 15)) * rsc_bytes,
                                                self.rsc_dt,
                                            ) * log2_e
                            for sub_k in cutlass.range_constexpr(2):
                                kj = t_idx * 2 + sub_k
                                base = kj * 4
                                k_loc0 = kj * 8 + 2 * tid
                                k_loc1 = k_loc0 + 1
                                kg0 = start + k_loc0
                                kg1 = start + k_loc1

                                sv00 = scores[base + 0] * qk_scale
                                sv01 = scores[base + 1] * qk_scale
                                sv10 = scores[base + 2] * qk_scale
                                sv11 = scores[base + 3] * qk_scale

                                if kg0 < N:
                                    if qg_lo < N:
                                        bv00, bv01 = _decode_base_codes_l2(
                                            bc_ptr, i4c_ptr, slot_h, use_int4, qg_lo, kg0, plo0, plo1,
                                            sbc_h, sbc_q, si4c_h, si4c_q, self.base_mode,
                                        )
                                        sv00 = sv00 + bv00
                                        sv01 = sv01 + bv01
                                        if cutlass.const_expr(self.local_band > 0):
                                            if in_local != 0:
                                                lv00, lv01 = _decode_local_res_codes_l2(
                                                    lc_ptr, loc_h, tq64, diff_loc64, qg_lo, kg0,
                                                    slc_h, slc_t, slc_d, lsc_lo,
                                                )
                                                sv00 = sv00 + lv00
                                                sv01 = sv01 + lv01
                                        if cutlass.const_expr(self.has_res):
                                            if res_slot >= 0:
                                                rv00, rv01 = _decode_sparse_res_codes_l2(
                                                    rc_ptr, res_h, res_slot, qg_lo, kg0, srs_s, srs_h, rsc_lo,
                                                )
                                                sv00 = sv00 + rv00
                                                sv01 = sv01 + rv01
                                    if qg_hi < N:
                                        bv10, bv11 = _decode_base_codes_l2(
                                            bc_ptr, i4c_ptr, slot_h, use_int4, qg_hi, kg0, phi0, phi1,
                                            sbc_h, sbc_q, si4c_h, si4c_q, self.base_mode,
                                        )
                                        sv10 = sv10 + bv10
                                        sv11 = sv11 + bv11
                                        if cutlass.const_expr(self.local_band > 0):
                                            if in_local != 0:
                                                lv10, lv11 = _decode_local_res_codes_l2(
                                                    lc_ptr, loc_h, tq64, diff_loc64, qg_hi, kg0,
                                                    slc_h, slc_t, slc_d, lsc_hi,
                                                )
                                                sv10 = sv10 + lv10
                                                sv11 = sv11 + lv11
                                        if cutlass.const_expr(self.has_res):
                                            if res_slot >= 0:
                                                rv10, rv11 = _decode_sparse_res_codes_l2(
                                                    rc_ptr, res_h, res_slot, qg_hi, kg0, srs_s, srs_h, rsc_hi,
                                                )
                                                sv10 = sv10 + rv10
                                                sv11 = sv11 + rv11

                                if cutlass.const_expr(self.has_mask):
                                    kp0 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc0 * 4))
                                    kp1 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc1 * 4))
                                    if kp0 == 0:
                                        sv00 = sv00 - add_mask
                                        sv10 = sv10 - add_mask
                                    if kp1 == 0:
                                        sv01 = sv01 - add_mask
                                        sv11 = sv11 - add_mask

                                if kg0 >= N:
                                    sv00 = neg_inf
                                    sv10 = neg_inf
                                if kg1 >= N:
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
                    p00 = cutlass.Float32(cutlass.select_(all_inf0, 0.0, exp2_f32(scores[base + 0] - m_new0)))
                    p01 = cutlass.Float32(cutlass.select_(all_inf0, 0.0, exp2_f32(scores[base + 1] - m_new0)))
                    p10 = cutlass.Float32(cutlass.select_(all_inf1, 0.0, exp2_f32(scores[base + 2] - m_new1)))
                    p11 = cutlass.Float32(cutlass.select_(all_inf1, 0.0, exp2_f32(scores[base + 3] - m_new1)))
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

                if cutlass.const_expr(self.vec_kv):
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()

                for ks in cutlass.range_constexpr(4):
                    b_lo = (ks * 2) * 4
                    b_hi = (ks * 2 + 1) * 4
                    pa0 = pack_halfx2_f32(scores[b_lo + 0], scores[b_lo + 1], self.in_dt)
                    pa1 = pack_halfx2_f32(scores[b_lo + 2], scores[b_lo + 3], self.in_dt)
                    pa2 = pack_halfx2_f32(scores[b_hi + 0], scores[b_hi + 1], self.in_dt)
                    pa3 = pack_halfx2_f32(scores[b_hi + 2], scores[b_hi + 3], self.in_dt)
                    vk_row = ks * 16 + lane_sub16
                    for dj_pair in cutlass.range_constexpr(self.d_tiles):
                        vd_chk = dj_pair * 2 + lane_hi
                        v00, v01, v10, v11 = ldmatrix_m8n8_x4_trans_b16(
                            sv_u32 + (vk_row * self.d_chunks + _pb_swz(vk_row, vd_chk, self.d_chunks)) * 16
                        )
                        db0 = acc_base + (dj_pair * 2) * 4
                        db1 = db0 + 4
                        do0, do1, do2, do3 = mma_m16n8k16_f32(
                            self.in_dt, pa0, pa1, pa2, pa3, v00, v01,
                            acc_o[db0 + 0], acc_o[db0 + 1], acc_o[db0 + 2], acc_o[db0 + 3],
                        )
                        acc_o[db0 + 0], acc_o[db0 + 1], acc_o[db0 + 2], acc_o[db0 + 3] = do0, do1, do2, do3
                        eo0, eo1, eo2, eo3 = mma_m16n8k16_f32(
                            self.in_dt, pa0, pa1, pa2, pa3, v10, v11,
                            acc_o[db1 + 0], acc_o[db1 + 1], acc_o[db1 + 2], acc_o[db1 + 3],
                        )
                        acc_o[db1 + 0], acc_o[db1 + 1], acc_o[db1 + 2], acc_o[db1 + 3] = eo0, eo1, eo2, eo3

                cute.arch.sync_threads()

        q_row_lo = q0 + warp * 16 + gid
        q_row_hi = q_row_lo + 8
        out_bytes = 4 if self.out_dt == DTYPE_FP32 else 2
        for ep_r in cutlass.range_constexpr(self.rows):
            if ep_r < count:
                ep_br64 = cutlass.Int64(b_base + ep_r)
                ob = out_ptr + (ep_br64 * so0 + h64 * so1) * cutlass.Int64(out_bytes)
                lv0 = l_reg[ep_r * 2 + 0]
                lv1 = l_reg[ep_r * 2 + 1]
                inv_l0 = cutlass.Float32(cutlass.select_(lv0 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv0), 0.0))
                inv_l1 = cutlass.Float32(cutlass.select_(lv1 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv1), 0.0))
                ep_acc_base = ep_r * acc_stride
                for ep_dj in cutlass.range_constexpr(d_n8):
                    d0 = ep_dj * 8 + 2 * tid
                    d1 = d0 + 1
                    ep_db = ep_acc_base + ep_dj * 4
                    if cutlass.const_expr(self.vec_out):
                        if d0 < D:
                            if q_row_lo < N:
                                rptr_lo = ob + cutlass.Int64(q_row_lo) * so2 * cutlass.Int64(2)
                                st_global_b32(
                                    rptr_lo + cutlass.Int64(d0) * cutlass.Int64(2),
                                    pack_halfx2_f32(acc_o[ep_db + 0] * inv_l0, acc_o[ep_db + 1] * inv_l0, self.out_dt),
                                )
                            if q_row_hi < N:
                                rptr_hi = ob + cutlass.Int64(q_row_hi) * so2 * cutlass.Int64(2)
                                st_global_b32(
                                    rptr_hi + cutlass.Int64(d0) * cutlass.Int64(2),
                                    pack_halfx2_f32(acc_o[ep_db + 2] * inv_l1, acc_o[ep_db + 3] * inv_l1, self.out_dt),
                                )
                    else:
                        if q_row_lo < N:
                            rptr_lo = ob + cutlass.Int64(q_row_lo) * so2 * cutlass.Int64(out_bytes)
                            if d0 < D:
                                st_elem_f32(rptr_lo + cutlass.Int64(d0) * so3 * cutlass.Int64(out_bytes), acc_o[ep_db + 0] * inv_l0, self.out_dt)
                            if d1 < D:
                                st_elem_f32(rptr_lo + cutlass.Int64(d1) * so3 * cutlass.Int64(out_bytes), acc_o[ep_db + 1] * inv_l0, self.out_dt)
                        if q_row_hi < N:
                            rptr_hi = ob + cutlass.Int64(q_row_hi) * so2 * cutlass.Int64(out_bytes)
                            if d0 < D:
                                st_elem_f32(rptr_hi + cutlass.Int64(d0) * so3 * cutlass.Int64(out_bytes), acc_o[ep_db + 2] * inv_l1, self.out_dt)
                            if d1 < D:
                                st_elem_f32(rptr_hi + cutlass.Int64(d1) * so3 * cutlass.Int64(out_bytes), acc_o[ep_db + 3] * inv_l1, self.out_dt)


class _PackedBiasFwd32Kernel:
    """FP32 FlashAttention (2 x 32 key sub-blocks per ``NK_BLKS`` tile) with packed base + residual bias."""

    def __init__(
        self,
        bp0_dt: int,
        bp1_dt: int,
        i4s_dt: int,
        rsc_dt: int,
        d_tiles: int,
        rows: int,
        base_mode: int,
        local_band: int,
        allow_tf32: bool,
        has_mask: bool,
        local_all_heads: bool = False,
    ):
        self.bp0_dt = int(bp0_dt)
        self.bp1_dt = int(bp1_dt)
        self.i4s_dt = int(i4s_dt)
        self.rsc_dt = int(rsc_dt)
        self.d_tiles = int(d_tiles)
        self.d_pad = self.d_tiles * 16
        self.rows = int(rows)
        self.base_mode = int(base_mode)
        self.local_band = int(local_band)
        self.local_all_heads = bool(local_all_heads)
        self.allow_tf32 = bool(allow_tf32)
        self.has_mask = bool(has_mask)

        self.d_stride = self.d_pad + 4
        self.v_stride_tf32 = _BK_32 + 4
        self.v_stride_ieee = self.d_pad + 4
        self.bias_stride = _BK_32 + 4
        self.q_shared_all_rows = not (self.rows > 1 and self.d_pad > 64)
        self.sq_slots = self.rows if self.q_shared_all_rows else 1

        sq_words = self.sq_slots * _BQ * self.d_stride
        sk_words = _BK_32 * self.d_stride
        sv_words = (self.d_pad * self.v_stride_tf32) if self.allow_tf32 else (_BK_32 * self.v_stride_ieee)
        skv_words = sk_words if sk_words >= sv_words else sv_words
        sp_words = (_BQ * (_BK_32 + 4)) if self.allow_tf32 else 0
        sbias_words = (_BQ * self.bias_stride) if self.rows > 1 else 0
        self.words = sq_words + skv_words + sp_words + sbias_words + 64
        self.storage = None

    @cute.jit
    def __call__(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        bc_ptr: cutlass.Int64,
        bp0_ptr: cutlass.Int64,
        bp1_ptr: cutlass.Int64,
        i4c_ptr: cutlass.Int64,
        i4s_ptr: cutlass.Int64,
        ht_ptr: cutlass.Int64,
        hs_ptr: cutlass.Int64,
        lc_ptr: cutlass.Int64,
        ls_ptr: cutlass.Int64,
        rc_ptr: cutlass.Int64,
        rs_ptr: cutlass.Int64,
        sm_ptr: cutlass.Int64,
        bh_ptr: cutlass.Int64,
        hrs_ptr: cutlass.Int64,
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
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        sbc_h: cutlass.Int64,
        sbc_q: cutlass.Int64,
        sbs_h: cutlass.Int64,
        sbs_q: cutlass.Int64,
        si4c_h: cutlass.Int64,
        si4c_q: cutlass.Int64,
        si4s_h: cutlass.Int64,
        si4s_q: cutlass.Int64,
        slc_h: cutlass.Int64,
        slc_t: cutlass.Int64,
        slc_d: cutlass.Int64,
        sls_h: cutlass.Int64,
        sls_t: cutlass.Int64,
        sls_d: cutlass.Int64,
        srs_s: cutlass.Int64,
        srs_h: cutlass.Int64,
        srsc_s: cutlass.Int64,
        srsc_h: cutlass.Int64,
        B: cutlass.Int32,
        H: cutlass.Int32,
        N: cutlass.Int32,
        D: cutlass.Int32,
        NT: cutlass.Int32,
        NQ_BLKS: cutlass.Int32,
        NK_BLKS: cutlass.Int32,
        RBLKS: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        res_mode_i32: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.storage = make_aligned_smem_struct(self.words)
        self.kernel(
            q_ptr, k_ptr, v_ptr, mask_ptr, out_ptr,
            bc_ptr, bp0_ptr, bp1_ptr, i4c_ptr, i4s_ptr, ht_ptr, hs_ptr,
            lc_ptr, ls_ptr,
            rc_ptr, rs_ptr, sm_ptr, bh_ptr, hrs_ptr,
            sq0, sq1, sq2, sq3, sk0, sk1, sk2, sk3, sv0, sv1, sv2, sv3, sm0, sm1, so0, so1, so2, so3,
            sbc_h, sbc_q, sbs_h, sbs_q, si4c_h, si4c_q, si4s_h, si4s_q,
            slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
            srs_s, srs_h, srsc_s, srsc_h,
            B, N, D, NT, NQ_BLKS, NK_BLKS, RBLKS, scale, mask_value, res_mode_i32,
        ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        mask_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        bc_ptr: cutlass.Int64,
        bp0_ptr: cutlass.Int64,
        bp1_ptr: cutlass.Int64,
        i4c_ptr: cutlass.Int64,
        i4s_ptr: cutlass.Int64,
        ht_ptr: cutlass.Int64,
        hs_ptr: cutlass.Int64,
        lc_ptr: cutlass.Int64,
        ls_ptr: cutlass.Int64,
        rc_ptr: cutlass.Int64,
        rs_ptr: cutlass.Int64,
        sm_ptr: cutlass.Int64,
        bh_ptr: cutlass.Int64,
        hrs_ptr: cutlass.Int64,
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
        sm0: cutlass.Int64,
        sm1: cutlass.Int64,
        so0: cutlass.Int64,
        so1: cutlass.Int64,
        so2: cutlass.Int64,
        so3: cutlass.Int64,
        sbc_h: cutlass.Int64,
        sbc_q: cutlass.Int64,
        sbs_h: cutlass.Int64,
        sbs_q: cutlass.Int64,
        si4c_h: cutlass.Int64,
        si4c_q: cutlass.Int64,
        si4s_h: cutlass.Int64,
        si4s_q: cutlass.Int64,
        slc_h: cutlass.Int64,
        slc_t: cutlass.Int64,
        slc_d: cutlass.Int64,
        sls_h: cutlass.Int64,
        sls_t: cutlass.Int64,
        sls_d: cutlass.Int64,
        srs_s: cutlass.Int64,
        srs_h: cutlass.Int64,
        srsc_s: cutlass.Int64,
        srsc_h: cutlass.Int64,
        B: cutlass.Int32,
        N: cutlass.Int32,
        D: cutlass.Int32,
        NT: cutlass.Int32,
        NQ_BLKS: cutlass.Int32,
        NK_BLKS: cutlass.Int32,
        RBLKS: cutlass.Int32,
        scale: cutlass.Float32,
        mask_value: cutlass.Float32,
        res_mode_i32: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()

        per_head = NQ_BLKS * RBLKS
        h_i32 = pid // per_head
        rem = pid - h_i32 * per_head
        pid_q = rem // RBLKS
        rb = rem - pid_q * RBLKS
        h64 = cutlass.Int64(h_i32)

        q0 = pid_q * _BQ
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx & 31
        gid = lane >> 2
        tid = lane & 3

        if cutlass.const_expr(self.base_mode == 2):
            tier_h = ld_global_b32(ht_ptr + h64 * cutlass.Int64(4))
            slot_h = cutlass.Int64(ld_global_b32(hs_ptr + h64 * cutlass.Int64(4)))
            use_int4 = cutlass.Int32(1) if tier_h == 2 else cutlass.Int32(0)
        else:
            slot_h = h64
            use_int4 = cutlass.Int32(1) if self.base_mode == 1 else cutlass.Int32(0)
        loc_h = slot_h
        if cutlass.const_expr(self.local_all_heads):
            loc_h = h64

        res_h = h64
        head_has_res = cutlass.Int32(0)
        if res_mode_i32 == 2:
            res_h = cutlass.Int64(ld_global_b32(hrs_ptr + h64 * cutlass.Int64(4)))
            head_has_res = cutlass.Int32(1) if res_h >= 0 else cutlass.Int32(0)
        elif res_mode_i32 == 1:
            head_has_res = cutlass.Int32(1)

        b_base = rb * self.rows
        rem_b = B - b_base
        count = cutlass.Int32(cutlass.select_(rem_b < self.rows, rem_b, cutlass.Int32(self.rows)))

        neg_inf = i32_as_f32(cutlass.Int32(_NEGINF_BITS))
        log2_e = cutlass.Float32(constants.LOG2_E)
        qk_scale = scale * log2_e
        add_mask = mask_value * log2_e

        storage = utils.SmemAllocator().allocate(self.storage)
        smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
        sq_stride_words = _BQ * self.d_stride
        sq_base_u32 = smem_u32
        skv_u32 = smem_u32 + (self.sq_slots * sq_stride_words) * 4
        sk_words = _BK_32 * self.d_stride
        sv_words = (self.d_pad * self.v_stride_tf32) if self.allow_tf32 else (_BK_32 * self.v_stride_ieee)
        skv_words = sk_words if sk_words >= sv_words else sv_words
        sp_u32 = skv_u32 + skv_words * 4
        sp_words = (_BQ * (_BK_32 + 4)) if self.allow_tf32 else 0
        sbias_u32 = sp_u32 + sp_words * 4
        sbias_words = (_BQ * self.bias_stride) if self.rows > 1 else 0
        smask_u32 = sbias_u32 + sbias_words * 4

        q_elems = _BQ * self.d_pad
        q_iters = (q_elems + _THREADS - 1) // _THREADS
        if cutlass.const_expr(self.q_shared_all_rows):
            for p_r in cutlass.range_constexpr(self.rows):
                p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
                p_qb = q_ptr + (cutlass.Int64(p_br) * sq0 + h64 * sq1) * cutlass.Int64(4)
                sq_r = sq_base_u32 + (p_r * sq_stride_words) * 4
                for p_it in cutlass.range(q_iters, unroll=1):
                    p_flat = tidx + p_it * _THREADS
                    if p_flat < q_elems:
                        p_qr = p_flat // self.d_pad
                        p_qd = p_flat % self.d_pad
                        p_qg = q0 + p_qr
                        p_vq = cutlass.Float32(0.0)
                        if p_qg < N and p_qd < D:
                            p_vq = ld_elem_f32(
                                p_qb + (cutlass.Int64(p_qg) * sq2 + cutlass.Int64(p_qd) * sq3) * cutlass.Int64(4),
                                DTYPE_FP32,
                            )
                        st_shared_f32(sq_r + (p_qr * self.d_stride + p_qd) * 4, p_vq)

            cute.arch.sync_threads()

        d_n8 = self.d_tiles * 2
        acc_stride = d_n8 * 4
        acc_o = cute.make_rmem_tensor((self.rows * acc_stride,), cutlass.Float32)
        m_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
        l_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
        acc_o.fill(0.0)
        for ri in cutlass.range_constexpr(self.rows * 2):
            m_reg[ri] = neg_inf
        l_reg.fill(0.0)

        kv_elems = _BK_32 * self.d_pad
        kv_iters = (kv_elems + _THREADS - 1) // _THREADS

        for k_blk_idx in cutlass.range(NK_BLKS, unroll=1):
            blk_has_local = cutlass.Int32(0)
            if cutlass.const_expr(self.local_band > 0):
                head_has_local = cutlass.Int32(1)
                if cutlass.const_expr(not self.local_all_heads):
                    if use_int4 != 0:
                        head_has_local = cutlass.Int32(0)
                if head_has_local != 0:
                    max_blk_dist = (self.local_band + 3) // 4
                    blk_dist = pid_q - k_blk_idx
                    if blk_dist >= -max_blk_dist and blk_dist <= max_blk_dist:
                        blk_has_local = cutlass.Int32(1)
            blk_has_res_flag = cutlass.Int32(0)
            if head_has_res != 0:
                blk_has_res_flag = ld_global_u8(bh_ptr + cutlass.Int64(pid_q) * cutlass.Int64(NK_BLKS) + cutlass.Int64(k_blk_idx))

            for sub in cutlass.range(2, unroll=1):
                start = k_blk_idx * _BK + sub * _BK_32
                if start < N:
                    if cutlass.const_expr(self.rows > 1):
                        for pair_it in cutlass.range_constexpr(8):  # 64 * 16 = 1024 pairs / 128 threads = 8
                            flat_p = tidx + pair_it * _THREADS
                            qr_loc = flat_p // 16
                            kp_loc = (flat_p % 16) * 2
                            qg = q0 + qr_loc
                            kg = start + kp_loc
                            bv0 = cutlass.Float32(0.0)
                            bv1 = cutlass.Float32(0.0)
                            if qg < N and kg < N:
                                bv0, bv1 = _decode_base_pair_l2(
                                    bc_ptr, bp0_ptr, bp1_ptr, i4c_ptr, i4s_ptr, slot_h, use_int4, qg, kg,
                                    sbc_h, sbc_q, sbs_h, sbs_q, si4c_h, si4c_q, si4s_h, si4s_q,
                                    self.base_mode, self.bp0_dt, self.bp1_dt, self.i4s_dt,
                                )
                                added_local = cutlass.Int32(0)
                                if cutlass.const_expr(self.local_band > 0):
                                    if blk_has_local != 0:
                                        diff_p = (kg >> 4) - (qg >> 4) + self.local_band
                                        if diff_p >= 0 and diff_p < (2 * self.local_band + 1):
                                            loc_v0, loc_v1 = _decode_local_res_pair_l2(
                                                lc_ptr, ls_ptr, loc_h, qg, kg, self.local_band,
                                                slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
                                            )
                                            bv0 = bv0 + loc_v0
                                            bv1 = bv1 + loc_v1
                                            added_local = cutlass.Int32(1)
                                if blk_has_res_flag != 0 and added_local == 0:
                                    rv0, rv1 = _decode_sparse_res_pair_l2(
                                        rc_ptr, rs_ptr, sm_ptr, res_h, qg, kg, NT,
                                        srs_s, srs_h, srsc_s, srsc_h, self.rsc_dt,
                                    )
                                    bv0 = bv0 + rv0
                                    bv1 = bv1 + rv1
                            st_shared_f32(sbias_u32 + (qr_loc * self.bias_stride + kp_loc) * 4, bv0)
                            st_shared_f32(sbias_u32 + (qr_loc * self.bias_stride + kp_loc + 1) * 4, bv1)

                    for r_idx in cutlass.range_constexpr(self.rows):
                        br = b_base + cutlass.Int32(cutlass.select_(r_idx < count, cutlass.Int32(r_idx), count - 1))
                        br64 = cutlass.Int64(br)
                        if cutlass.const_expr(not self.q_shared_all_rows):
                            qb = q_ptr + (br64 * sq0 + h64 * sq1) * cutlass.Int64(4)
                            for it_q in cutlass.range(q_iters, unroll=1):
                                flat_q = tidx + it_q * _THREADS
                                if flat_q < q_elems:
                                    qr_q = flat_q // self.d_pad
                                    qd_q = flat_q % self.d_pad
                                    qg_q = q0 + qr_q
                                    vq_q = cutlass.Float32(0.0)
                                    if qg_q < N and qd_q < D:
                                        vq_q = ld_elem_f32(
                                            qb + (cutlass.Int64(qg_q) * sq2 + cutlass.Int64(qd_q) * sq3) * cutlass.Int64(4),
                                            DTYPE_FP32,
                                        )
                                    st_shared_f32(sq_base_u32 + (qr_q * self.d_stride + qd_q) * 4, vq_q)
                        kb = k_ptr + (br64 * sk0 + h64 * sk1) * cutlass.Int64(4)
                        vb = v_ptr + (br64 * sv0 + h64 * sv1) * cutlass.Int64(4)
                        mb = mask_ptr + br64 * sm0

                        for it_k in cutlass.range(kv_iters, unroll=1):
                            flat_k = tidx + it_k * _THREADS
                            if flat_k < kv_elems:
                                kr_k = flat_k // self.d_pad
                                kd_k = flat_k % self.d_pad
                                kg_k = start + kr_k
                                vk = cutlass.Float32(0.0)
                                if kg_k < N and kd_k < D:
                                    vk = ld_elem_f32(
                                        kb + (cutlass.Int64(kg_k) * sk2 + cutlass.Int64(kd_k) * sk3) * cutlass.Int64(4),
                                        DTYPE_FP32,
                                    )
                                st_shared_f32(skv_u32 + (kr_k * self.d_stride + kd_k) * 4, vk)

                        if cutlass.const_expr(self.has_mask):
                            if tidx < _BK_32:
                                kg_m = start + tidx
                                keep_i = cutlass.Int32(0)
                                if kg_m < N:
                                    if ld_global_u8(mb + cutlass.Int64(kg_m) * sm1) != 0:
                                        keep_i = cutlass.Int32(1)
                                st_shared_f32(smask_u32 + tidx * 4, i32_as_f32(keep_i))

                        cute.arch.sync_threads()

                        scores = cute.make_rmem_tensor((16,), cutlass.Float32)
                        scores.fill(0.0)
                        q_slot = r_idx if self.q_shared_all_rows else 0
                        sq_w = sq_base_u32 + (q_slot * sq_stride_words + warp * 16 * self.d_stride) * 4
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

                        for it_v in cutlass.range(kv_iters, unroll=1):
                            flat_v = tidx + it_v * _THREADS
                            if flat_v < kv_elems:
                                kr_v = flat_v // self.d_pad
                                kd_v = flat_v % self.d_pad
                                kg_v = start + kr_v
                                vv = cutlass.Float32(0.0)
                                if kg_v < N and kd_v < D:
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
                            kg0 = start + k_loc0
                            kg1 = start + k_loc1
                            sv00 = scores[base + 0] * qk_scale
                            sv01 = scores[base + 1] * qk_scale
                            sv10 = scores[base + 2] * qk_scale
                            sv11 = scores[base + 3] * qk_scale

                            if cutlass.const_expr(self.rows > 1):
                                sv00 = sv00 + ld_shared_f32(sbias_u32 + (row_lo_loc * self.bias_stride + k_loc0) * 4)
                                sv01 = sv01 + ld_shared_f32(sbias_u32 + (row_lo_loc * self.bias_stride + k_loc1) * 4)
                                sv10 = sv10 + ld_shared_f32(sbias_u32 + (row_hi_loc * self.bias_stride + k_loc0) * 4)
                                sv11 = sv11 + ld_shared_f32(sbias_u32 + (row_hi_loc * self.bias_stride + k_loc1) * 4)
                            else:
                                if kg0 < N:
                                    if qg_lo < N:
                                        bv00, bv01 = _decode_base_pair_l2(
                                            bc_ptr, bp0_ptr, bp1_ptr, i4c_ptr, i4s_ptr, slot_h, use_int4, qg_lo, kg0,
                                            sbc_h, sbc_q, sbs_h, sbs_q, si4c_h, si4c_q, si4s_h, si4s_q,
                                            self.base_mode, self.bp0_dt, self.bp1_dt, self.i4s_dt,
                                        )
                                        sv00 = sv00 + bv00
                                        sv01 = sv01 + bv01
                                        added_lo = cutlass.Int32(0)
                                        if cutlass.const_expr(self.local_band > 0):
                                            if blk_has_local != 0:
                                                diff_lo = (kg0 >> 4) - (qg_lo >> 4) + self.local_band
                                                if diff_lo >= 0 and diff_lo < (2 * self.local_band + 1):
                                                    lv00, lv01 = _decode_local_res_pair_l2(
                                                        lc_ptr, ls_ptr, loc_h, qg_lo, kg0, self.local_band,
                                                        slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
                                                    )
                                                    sv00 = sv00 + lv00
                                                    sv01 = sv01 + lv01
                                                    added_lo = cutlass.Int32(1)
                                        if blk_has_res_flag != 0 and added_lo == 0:
                                            rv00, rv01 = _decode_sparse_res_pair_l2(
                                                rc_ptr, rs_ptr, sm_ptr, res_h, qg_lo, kg0, NT,
                                                srs_s, srs_h, srsc_s, srsc_h, self.rsc_dt,
                                            )
                                            sv00 = sv00 + rv00
                                            sv01 = sv01 + rv01
                                    if qg_hi < N:
                                        bv10, bv11 = _decode_base_pair_l2(
                                            bc_ptr, bp0_ptr, bp1_ptr, i4c_ptr, i4s_ptr, slot_h, use_int4, qg_hi, kg0,
                                            sbc_h, sbc_q, sbs_h, sbs_q, si4c_h, si4c_q, si4s_h, si4s_q,
                                            self.base_mode, self.bp0_dt, self.bp1_dt, self.i4s_dt,
                                        )
                                        sv10 = sv10 + bv10
                                        sv11 = sv11 + bv11
                                        added_hi = cutlass.Int32(0)
                                        if cutlass.const_expr(self.local_band > 0):
                                            if blk_has_local != 0:
                                                diff_hi = (kg0 >> 4) - (qg_hi >> 4) + self.local_band
                                                if diff_hi >= 0 and diff_hi < (2 * self.local_band + 1):
                                                    lv10, lv11 = _decode_local_res_pair_l2(
                                                        lc_ptr, ls_ptr, loc_h, qg_hi, kg0, self.local_band,
                                                        slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
                                                    )
                                                    sv10 = sv10 + lv10
                                                    sv11 = sv11 + lv11
                                                    added_hi = cutlass.Int32(1)
                                        if blk_has_res_flag != 0 and added_hi == 0:
                                            rv10, rv11 = _decode_sparse_res_pair_l2(
                                                rc_ptr, rs_ptr, sm_ptr, res_h, qg_hi, kg0, NT,
                                                srs_s, srs_h, srsc_s, srsc_h, self.rsc_dt,
                                            )
                                            sv10 = sv10 + rv10
                                            sv11 = sv11 + rv11

                            if cutlass.const_expr(self.has_mask):
                                kp0 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc0 * 4))
                                kp1 = f32_as_i32(ld_shared_f32(smask_u32 + k_loc1 * 4))
                                if kp0 == 0:
                                    sv00 = sv00 - add_mask
                                    sv10 = sv10 - add_mask
                                if kp1 == 0:
                                    sv01 = sv01 - add_mask
                                    sv11 = sv11 - add_mask

                            if kg0 >= N:
                                sv00 = neg_inf
                                sv10 = neg_inf
                            if kg1 >= N:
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
                                    db = acc_base + dj * 4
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
                                        acc_o[acc_base + dj_v * 4 + 0] = acc_o[acc_base + dj_v * 4 + 0] + w_lo0 * v00 + w_lo1 * v10
                                        acc_o[acc_base + dj_v * 4 + 1] = acc_o[acc_base + dj_v * 4 + 1] + w_lo0 * v01 + w_lo1 * v11
                                        acc_o[acc_base + dj_v * 4 + 2] = acc_o[acc_base + dj_v * 4 + 2] + w_hi0 * v00 + w_hi1 * v10
                                        acc_o[acc_base + dj_v * 4 + 3] = acc_o[acc_base + dj_v * 4 + 3] + w_hi0 * v01 + w_hi1 * v11

                        cute.arch.sync_threads()

        q_row_lo = q0 + warp * 16 + gid
        q_row_hi = q_row_lo + 8
        for ep_r in cutlass.range_constexpr(self.rows):
            if ep_r < count:
                ep_br64 = cutlass.Int64(b_base + ep_r)
                ob = out_ptr + (ep_br64 * so0 + h64 * so1) * cutlass.Int64(4)
                lv0 = l_reg[ep_r * 2 + 0]
                lv1 = l_reg[ep_r * 2 + 1]
                inv_l0 = cutlass.Float32(cutlass.select_(lv0 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv0), 0.0))
                inv_l1 = cutlass.Float32(cutlass.select_(lv1 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv1), 0.0))
                ep_acc_base = ep_r * acc_stride
                for ep_dj in cutlass.range_constexpr(d_n8):
                    ep_d0 = ep_dj * 8 + 2 * tid
                    ep_d1 = ep_d0 + 1
                    ep_db = ep_acc_base + ep_dj * 4
                    if q_row_lo < N:
                        rptr_lo = ob + cutlass.Int64(q_row_lo) * so2 * cutlass.Int64(4)
                        if ep_d0 < D:
                            st_elem_f32(rptr_lo + cutlass.Int64(ep_d0) * so3 * cutlass.Int64(4), acc_o[ep_db + 0] * inv_l0, DTYPE_FP32)
                        if ep_d1 < D:
                            st_elem_f32(rptr_lo + cutlass.Int64(ep_d1) * so3 * cutlass.Int64(4), acc_o[ep_db + 1] * inv_l0, DTYPE_FP32)
                    if q_row_hi < N:
                        rptr_hi = ob + cutlass.Int64(q_row_hi) * so2 * cutlass.Int64(4)
                        if ep_d0 < D:
                            st_elem_f32(rptr_hi + cutlass.Int64(ep_d0) * so3 * cutlass.Int64(4), acc_o[ep_db + 2] * inv_l1, DTYPE_FP32)
                        if ep_d1 < D:
                            st_elem_f32(rptr_hi + cutlass.Int64(ep_d1) * so3 * cutlass.Int64(4), acc_o[ep_db + 3] * inv_l1, DTYPE_FP32)


# ------------------------------------------------------------------ Public launchers


def _as_i32_contig(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous() if t.dtype == torch.int32 and t.is_contiguous() else t.to(torch.int32).contiguous()


def _as_u8_contig(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous() if t.dtype == torch.uint8 and t.is_contiguous() else t.to(torch.uint8).contiguous()


def launch_pack_int4_rows(
    bias_rows: torch.Tensor,
    out_codes: torch.Tensor,
    out_scale: torch.Tensor,
    row_start: int,
    valid_k: torch.Tensor | None,
) -> None:
    """Launch fused row-band INT4 (1x32) packer via pure CuTe DSL."""
    h, r, n = (int(v) for v in bias_rows.shape)
    n_pad = int(out_codes.shape[2]) * 2
    ng = n_pad // constants.PACKED_BIAS_GROUP
    if h == 0 or r == 0 or ng == 0:
        return
    has_vk = valid_k is not None
    vk_arg = (
        valid_k.to(device=bias_rows.device, dtype=torch.bool).to(torch.uint8).contiguous()
        if has_vk
        else bias_rows
    )
    in_dt = dtype_code(bias_rows.dtype)
    nr_blks = ceil_div(r, constants.PACKED_BIAS_TILE)
    grid_x = h * nr_blks
    stream = raw_cuda_stream(bias_rows.device)

    key = ("pack_int4", in_dt, has_vk)
    launch_compiled(
        _COMPILED_PB,
        key,
        lambda: _PackInt4RowsKernel(in_dt, has_vk),
        "qqqqqqqqqqqqqiiiiiiiQ",
        bias_rows.data_ptr(),
        vk_arg.data_ptr(),
        out_codes.data_ptr(),
        out_scale.data_ptr(),
        bias_rows.stride(0),
        bias_rows.stride(1),
        bias_rows.stride(2),
        out_codes.stride(0),
        out_codes.stride(1),
        out_codes.stride(2),
        out_scale.stride(0),
        out_scale.stride(1),
        out_scale.stride(2),
        h,
        r,
        n,
        int(row_start),
        nr_blks,
        grid_x,
        ng,
        stream,
        device=bias_rows.device,
    )


def launch_pack_u2max_and_residual_rows(
    bias_rows: torch.Tensor,
    out_codes: torch.Tensor,
    out_hi: torch.Tensor,
    out_step: torch.Tensor,
    out_res_codes: torch.Tensor,
    out_res_scales: torch.Tensor,
    row_start: int,
    valid_k: torch.Tensor | None,
) -> None:
    """Launch fused single-pass ``u2_max`` + ``16x16`` INT4 residual packer via pure CuTe DSL."""
    h, r, n = (int(v) for v in bias_rows.shape)
    n_pad = int(out_codes.shape[2]) * 4
    ng = n_pad // constants.PACKED_BIAS_GROUP
    nt = math.ceil(n / constants.PACKED_BIAS_TILE)
    n_row_tiles = math.ceil(r / constants.PACKED_BIAS_TILE)
    if h == 0 or n_row_tiles == 0 or ng == 0:
        return
    has_vk = valid_k is not None
    vk_arg = (
        valid_k.to(device=bias_rows.device, dtype=torch.bool).to(torch.uint8).contiguous()
        if has_vk
        else bias_rows
    )
    in_dt = dtype_code(bias_rows.dtype)
    grid_x = h * n_row_tiles
    stream = raw_cuda_stream(bias_rows.device)

    key = ("pack_u2res", in_dt, has_vk)
    launch_compiled(
        _COMPILED_PB,
        key,
        lambda: _PackU2MaxAndResidualRowsKernel(in_dt, has_vk),
        "qqqqqqqqqqqqqqqqqqqqqqqqqqiiiiiiiiQ",
        bias_rows.data_ptr(),
        vk_arg.data_ptr(),
        out_codes.data_ptr(),
        out_hi.data_ptr(),
        out_step.data_ptr(),
        out_res_codes.data_ptr(),
        out_res_scales.data_ptr(),
        bias_rows.stride(0),
        bias_rows.stride(1),
        bias_rows.stride(2),
        out_codes.stride(0),
        out_codes.stride(1),
        out_codes.stride(2),
        out_hi.stride(0),
        out_hi.stride(1),
        out_hi.stride(2),
        out_step.stride(0),
        out_step.stride(1),
        out_step.stride(2),
        out_res_codes.stride(0),
        out_res_codes.stride(1),
        out_res_codes.stride(2),
        out_res_codes.stride(3),
        out_res_scales.stride(0),
        out_res_scales.stride(1),
        out_res_scales.stride(2),
        h,
        r,
        n,
        nt,
        n_row_tiles,
        int(row_start),
        grid_x,
        ng,
        stream,
        device=bias_rows.device,
    )


def launch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    base,
    sparse_res,
    key_mask: torch.Tensor | None,
    scale: float,
    mask_value: float,
    *,
    is_u2max: bool,
    is_tiered: bool = False,
    allow_tf32: bool = False,
    rows: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch quantized/tiered/sparse-residual FlashAttention via pure CuTe DSL."""
    b, h, n, d = (int(x) for x in q.shape)
    if out is None:
        out = torch.empty((b, h, n, d), device=q.device, dtype=q.dtype)
    if b == 0 or h == 0 or n == 0 or d == 0:
        return out

    block_q = constants.PACKED_BIAS_BLOCK_Q
    block_k = constants.PACKED_BIAS_BLOCK_K
    nq_blks = ceil_div(n, block_q)
    nk_blks = ceil_div(n, block_k)
    rblks = ceil_div(b, int(rows))
    has_res = sparse_res is not None and sparse_res.k_active > 0

    if is_tiered:
        u2_b, i4_b = base.u2_base, base.int4_base
        if i4_b is None and getattr(base, "_u2_identity", False):
            assert u2_b is not None
            base_mode = 0
            base_codes = u2_b.codes.contiguous()
            bp0 = u2_b.hi.contiguous()
            bp1 = u2_b.step.contiguous()
            i4_codes = base_codes
            i4_scale = bp0
            head_tier = torch.empty(0, dtype=torch.int32, device=q.device)
            head_slot = head_tier
            si4c_h = si4c_q = si4s_h = si4s_q = 0
        elif u2_b is None and getattr(base, "_i4_identity", False):
            assert i4_b is not None
            base_mode = 1
            base_codes = i4_b.codes.contiguous()
            bp0 = i4_b.scale.contiguous()
            bp1 = bp0
            i4_codes = base_codes
            i4_scale = bp0
            head_tier = torch.empty(0, dtype=torch.int32, device=q.device)
            head_slot = head_tier
            si4c_h = si4c_q = si4s_h = si4s_q = 0
        else:
            base_mode = 2
            head_tier = _as_i32_contig(base.head_tier)
            head_slot = _as_i32_contig(base.head_slot)
            if u2_b is not None:
                base_codes = u2_b.codes.contiguous()
                bp0 = u2_b.hi.contiguous()
                bp1 = u2_b.step.contiguous()
            else:
                assert i4_b is not None
                base_codes = i4_b.codes.contiguous()
                bp0 = i4_b.scale.contiguous()
                bp1 = bp0
            if i4_b is not None:
                i4_codes = i4_b.codes.contiguous()
                i4_scale = i4_b.scale.contiguous()
                si4c_h, si4c_q = int(i4_codes.stride(0)), int(i4_codes.stride(1))
                si4s_h, si4s_q = int(i4_scale.stride(0)), int(i4_scale.stride(1))
            else:
                i4_codes = base_codes
                i4_scale = bp0
                si4c_h = si4c_q = si4s_h = si4s_q = 0
    else:
        base_codes = base.codes.contiguous()
        if is_u2max:
            base_mode = 0
            bp0 = base.hi.contiguous()
            bp1 = base.step.contiguous()
        else:
            base_mode = 1
            bp0 = base.scale.contiguous()
            bp1 = bp0
        i4_codes = base_codes
        i4_scale = bp0
        head_tier = torch.empty(0, dtype=torch.int32, device=q.device)
        head_slot = head_tier
        si4c_h = si4c_q = si4s_h = si4s_q = 0

    sbc_h, sbc_q = int(base_codes.stride(0)), int(base_codes.stride(1))
    sbs_h, sbs_q = int(bp0.stride(0)), int(bp0.stride(1))

    if is_tiered:
        if base.local_res is not None:
            local_res = base.local_res
            local_all_heads = True
        elif base.u2_base is not None and base.u2_base.local_res is not None:
            local_res = base.u2_base.local_res
            local_all_heads = False
        else:
            local_res = None
            local_all_heads = False
    else:
        local_res = base.local_res
        local_all_heads = local_res is not None
    has_local_res = local_res is not None
    local_band = int(local_res.band_tiles) if has_local_res else 0
    if has_local_res:
        loc_codes = local_res.codes.contiguous()
        loc_scales = local_res.scales.contiguous()
        slc_h, slc_t, slc_d = int(loc_codes.stride(0)), int(loc_codes.stride(1)), int(loc_codes.stride(2))
        sls_h, sls_t, sls_d = int(loc_scales.stride(0)), int(loc_scales.stride(1)), int(loc_scales.stride(2))
    else:
        loc_codes = base_codes
        loc_scales = bp0
        slc_h = slc_t = slc_d = sls_h = sls_t = sls_d = 0

    nt = ceil_div(n, constants.PACKED_BIAS_TILE)
    if has_res:
        r_codes = sparse_res.codes.contiguous()
        r_scales = sparse_res.scales.contiguous()
        slot_map = _as_i32_contig(sparse_res.slot_map)
        blk_has = _as_u8_contig(sparse_res.blk_has_res)
        nt = int(sparse_res.nt)
        srs_s, srs_h = int(r_codes.stride(0)), int(r_codes.stride(1))
        srsc_s, srsc_h = int(r_scales.stride(0)), int(r_scales.stride(1))
        if sparse_res.head_to_res_slot is not None:
            has_head_res_map = True
            head_res_slot = _as_i32_contig(sparse_res.head_to_res_slot)
        else:
            has_head_res_map = False
            head_res_slot = slot_map
    else:
        r_codes = base_codes
        r_scales = bp0
        slot_map = head_tier
        blk_has = base_codes
        srs_s = srs_h = srsc_s = srsc_h = 0
        has_head_res_map = False
        head_res_slot = slot_map

    has_mask = key_mask is not None
    if has_mask:
        if key_mask.dtype == torch.uint8:
            mask_arg = key_mask
        elif key_mask.dtype == torch.bool:
            mask_arg = key_mask.to(torch.uint8)
        else:
            mask_arg = (key_mask != 0).to(torch.uint8)
        smb, smk = int(mask_arg.stride(0)), int(mask_arg.stride(1))
    else:
        mask_arg = base_codes
        smb, smk = 0, 0

    in_dt = dtype_code(q.dtype)
    out_dt = dtype_code(out.dtype)
    bp0_dt = dtype_code(bp0.dtype)
    bp1_dt = dtype_code(bp1.dtype)
    i4s_dt = dtype_code(i4_scale.dtype)
    rsc_dt = dtype_code(r_scales.dtype)
    d_tiles = ceil_div(d, 16)
    grid_x = h * nq_blks * rblks
    stream = raw_cuda_stream(q.device)

    common_args = (
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        mask_arg.data_ptr(),
        out.data_ptr(),
        base_codes.data_ptr(),
        bp0.data_ptr(),
        bp1.data_ptr(),
        i4_codes.data_ptr(),
        i4_scale.data_ptr(),
        head_tier.data_ptr(),
        head_slot.data_ptr(),
        loc_codes.data_ptr(),
        loc_scales.data_ptr(),
        r_codes.data_ptr(),
        r_scales.data_ptr(),
        slot_map.data_ptr(),
        blk_has.data_ptr(),
        head_res_slot.data_ptr(),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        smb,
        smk,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        sbc_h,
        sbc_q,
        sbs_h,
        sbs_q,
        si4c_h,
        si4c_q,
        si4s_h,
        si4s_q,
        slc_h,
        slc_t,
        slc_d,
        sls_h,
        sls_t,
        sls_d,
        srs_s,
        srs_h,
        srsc_s,
        srsc_h,
        b,
        h,
        n,
        d,
        nt,
        nq_blks,
        nk_blks,
        rblks,
        float(scale),
        float(mask_value),
        grid_x,
        stream,
    )

    if in_dt == DTYPE_FP32:
        pb32_rsc_dt = rsc_dt if has_res else DTYPE_FP16
        res_mode_i32 = 0 if not has_res else (2 if has_head_res_map else 1)
        pb32_args = (*common_args[:-2], res_mode_i32, common_args[-2], common_args[-1])
        key = (
            "pb32", bp0_dt, bp1_dt, i4s_dt, pb32_rsc_dt, d_tiles, int(rows), base_mode, local_band,
            bool(allow_tf32), has_mask, local_all_heads,
        )
        launch_compiled(
            _COMPILED_PB,
            key,
            lambda: _PackedBiasFwd32Kernel(
                bp0_dt, bp1_dt, i4s_dt, pb32_rsc_dt, d_tiles, int(rows), base_mode, local_band,
                bool(allow_tf32), has_mask, local_all_heads,
            ),
            "qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqiiiiiiiiffiiQ",
            *pb32_args,
            device=out.device,
        )
        return out

    vec_q = (
        (in_dt != DTYPE_FP32)
        and (q.stride(3) == 1)
        and ((q.data_ptr() % 16) == 0)
        and ((q.stride(0) * 2) % 16 == 0)
        and ((q.stride(1) * 2) % 16 == 0)
        and ((q.stride(2) * 2) % 16 == 0)
        and ((d % 8) == 0)
    )
    vec_kv = (
        (in_dt != DTYPE_FP32)
        and (k.stride(3) == 1)
        and ((k.data_ptr() % 16) == 0)
        and ((k.stride(0) * 2) % 16 == 0)
        and ((k.stride(1) * 2) % 16 == 0)
        and ((k.stride(2) * 2) % 16 == 0)
        and (v.stride(3) == 1)
        and ((v.data_ptr() % 16) == 0)
        and ((v.stride(0) * 2) % 16 == 0)
        and ((v.stride(1) * 2) % 16 == 0)
        and ((v.stride(2) * 2) % 16 == 0)
        and ((d % 8) == 0)
    )
    vec_out = (
        (in_dt != DTYPE_FP32)
        and (out_dt != DTYPE_FP32)
        and (out.stride(3) == 1)
        and ((out.data_ptr() % 4) == 0)
        and ((out.stride(0) * 2) % 4 == 0)
        and ((out.stride(1) * 2) % 4 == 0)
        and ((out.stride(2) * 2) % 4 == 0)
        and ((d % 2) == 0)
    )

    key = (
        "pb16", in_dt, out_dt, bp0_dt, bp1_dt, i4s_dt, rsc_dt, d_tiles, int(rows), base_mode, local_band,
        has_res, has_head_res_map, has_mask, vec_q, vec_kv, vec_out, local_all_heads,
    )
    launch_compiled(
        _COMPILED_PB,
        key,
        lambda: _PackedBiasFwd16Kernel(
            in_dt, out_dt, bp0_dt, bp1_dt, i4s_dt, rsc_dt, d_tiles, int(rows), base_mode, local_band,
            has_res, has_head_res_map, has_mask, vec_q, vec_kv, vec_out, local_all_heads,
        ),
        "qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqiiiiiiiiffiQ",
        *common_args,
        device=out.device,
    )
    return out
