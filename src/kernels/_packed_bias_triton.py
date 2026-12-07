"""Triton kernels behind ``packed_bias_attention`` and its fused row-band packers.

Import only through ``triton_launcher`` from ``src/kernels/packed_bias_attention.py``.
Ports Gate 54b's vectorized ``LDG.128`` + ``tl.interleave`` + multi-sample shared-bias (``R in (1, 2, 3)``)
diffusion FlashAttention kernel and pairs it with fused row-band GPU packers for ``INT4 (1x32)`` and
``u2_max (1x32) + 16x16 INT4 sparse residuals`` (computed in registers in one pass).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from src.kernels import constants
from src.kernels._triton_common import launch_kernel

# Named constants read inside Triton kernels, wrapped as tl.constexpr (constants.py).
LOG2_E = tl.constexpr(constants.LOG2_E)
SCALE_FLOOR = tl.constexpr(constants.PACKED_BIAS_SCALE_FLOOR)
FP16_MAX = tl.constexpr(constants.PACKED_BIAS_FP16_MAX)
INT4_BIAS = tl.constexpr(float(constants.PACKED_BIAS_INT4_BIAS))


@triton.jit
def _round_even(x):
    """IEEE round-to-nearest-even on values in ``[-8, 8]``, matching ``torch.round``."""
    xc = tl.minimum(tl.maximum(x, -8.0), 8.0)
    f = tl.floor(xc)
    frac = xc - f
    is_odd = (f.to(tl.int32) & 1) != 0
    return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)


@triton.jit
def _pack_res_half(x_f32, hi, step, q_u2, r_valid, vk):
    """Quantize one ``[16, 16]`` residual half in registers to signed INT4 (1x16) biased by +7."""
    rem = tl.where(r_valid[:, None] & vk[None, :], x_f32 - (hi[:, None] - q_u2 * step[:, None]), 0.0)
    amax = tl.max(tl.abs(rem), axis=1)
    nz = amax > 0.0
    raw_sc = tl.where(nz, tl.minimum(tl.div_rn(amax, tl.full((), INT4_BIAS, tl.float32)), FP16_MAX), 1.0)
    sc_f16 = raw_sc.to(tl.float16).to(tl.float32)
    scale = tl.where(nz, tl.where(sc_f16 > 0.0, sc_f16, tl.maximum(raw_sc, SCALE_FLOOR)), 1.0)
    q_s = tl.where(
        nz[:, None],
        tl.minimum(tl.maximum(_round_even(tl.div_rn(rem, scale[:, None])), -INT4_BIAS), INT4_BIAS),
        0.0,
    )
    q_u4 = (q_s + INT4_BIAS).to(tl.int32)
    qe, qo = tl.split(tl.reshape(q_u4, (16, 8, 2)))
    codes = (qe | (qo << 4)).to(tl.uint8)
    sc_out = tl.where(nz, scale, 0.0).to(tl.float16)
    return codes, sc_out


@triton.jit(do_not_specialize=["R", "ROW_START"])
def _pack_int4_rows_kernel(
    BIAS, VALID_K, OUT_CODES, OUT_SCALE,
    sbh, sbr, sbk,
    soch, socr, sock,
    sosh, sosr, sosg,
    H, R, N, ROW_START,
    HAS_VALID_K: tl.constexpr,
):
    """Fused GPU row-band packer: one CTA packs ``16 x 32`` logits into ``16 x 16`` INT4 uint8 + FP16 scales."""
    pid_hr = tl.program_id(0)
    grp = tl.program_id(1)
    nr_blks = tl.cdiv(R, 16)
    h = (pid_hr // nr_blks).to(tl.int64)
    rb = pid_hr % nr_blks

    offs_r = rb * 16 + tl.arange(0, 16)
    r_valid = offs_r < R
    r_local64 = offs_r.to(tl.int64)
    r_global64 = (ROW_START + offs_r).to(tl.int64)

    offs_k = grp * 32 + tl.arange(0, 32)
    k_in = offs_k < N
    if HAS_VALID_K:
        vk = (tl.load(VALID_K + offs_k.to(tl.int64), mask=k_in, other=0) != 0) & k_in
    else:
        vk = k_in

    x = tl.load(
        BIAS + h * sbh + r_local64[:, None] * sbr + offs_k.to(tl.int64)[None, :] * sbk,
        mask=r_valid[:, None] & vk[None, :],
        other=0.0,
    ).to(tl.float32).to(tl.bfloat16).to(tl.float32)
    clean = tl.where(vk[None, :], x, 0.0)

    amax = tl.max(tl.abs(clean), axis=1)
    nz = amax > 0.0
    raw_scale = tl.where(nz, tl.minimum(tl.div_rn(amax, tl.full((), INT4_BIAS, tl.float32)), FP16_MAX), 1.0)
    sc_f16 = raw_scale.to(tl.float16).to(tl.float32)
    scale = tl.where(nz, tl.where(sc_f16 > 0.0, sc_f16, tl.maximum(raw_scale, SCALE_FLOOR)), 1.0)
    q_s = tl.where(
        nz[:, None],
        tl.minimum(tl.maximum(_round_even(tl.div_rn(clean, scale[:, None])), -INT4_BIAS), INT4_BIAS),
        0.0,
    )
    q_u4 = (q_s + INT4_BIAS).to(tl.int32)
    qe, qo = tl.split(tl.reshape(q_u4, (16, 16, 2)))
    packed = (qe | (qo << 4)).to(tl.uint8)
    sc_out = tl.where(nz, scale, 0.0).to(tl.float16)

    grp64 = grp.to(tl.int64)
    offs_p = tl.arange(0, 16).to(tl.int64)
    tl.store(
        OUT_CODES + h * soch + r_global64[:, None] * socr + (grp64 * 16 + offs_p)[None, :] * sock,
        packed,
        mask=r_valid[:, None],
    )
    tl.store(OUT_SCALE + h * sosh + r_global64 * sosr + grp64 * sosg, sc_out, mask=r_valid)


@triton.jit(do_not_specialize=["R", "N_ROW_TILES", "ROW_START"])
def _pack_u2max_and_residual_rows_kernel(
    BIAS, VALID_K, OUT_CODES, OUT_HI, OUT_STEP, OUT_RES_CODES, OUT_RES_SCALES,
    sbh, sbr, sbk,
    soch, socr, sock,
    sohh, sohr, sohg,
    sosh, sosr, sosg,
    srct, srch, srcr, srck,
    srst, srsh, srsr,
    H, R, N, NT, N_ROW_TILES, ROW_START,
    HAS_VALID_K: tl.constexpr,
):
    """Fused one-pass GPU row-band packer for ``u2_max (1x32)`` base + ``16x16`` INT4 residuals.

    Each CTA owns one ``(head, 16-row tile, 32-key group)``, packs the 2-bit peak-anchored base,
    forms ``rem = bias - dequant(u2)`` in registers without materializing a dense FP32 residual
    tensor, and writes both ``16x16`` INT4 residual halves in row-major ``(ti, tj)`` tile order.
    """
    pid_ht = tl.program_id(0)
    grp = tl.program_id(1)
    h = (pid_ht // N_ROW_TILES).to(tl.int64)
    ti_local = pid_ht % N_ROW_TILES

    rq = tl.arange(0, 16)
    r_local = ti_local * 16 + rq
    r_valid = r_local < R
    r_local64 = r_local.to(tl.int64)
    r_global64 = (ROW_START + r_local).to(tl.int64)

    offs_16 = tl.arange(0, 16)
    k_l = grp * 32 + offs_16
    k_r = grp * 32 + 16 + offs_16
    kl_in = k_l < N
    kr_in = k_r < N
    if HAS_VALID_K:
        vk_l = (tl.load(VALID_K + k_l.to(tl.int64), mask=kl_in, other=0) != 0) & kl_in
        vk_r = (tl.load(VALID_K + k_r.to(tl.int64), mask=kr_in, other=0) != 0) & kr_in
    else:
        vk_l = kl_in
        vk_r = kr_in
    has_v = (tl.sum(vk_l.to(tl.int32), axis=0) + tl.sum(vk_r.to(tl.int32), axis=0)) > 0

    b_base = BIAS + h * sbh
    xl_raw = tl.load(
        b_base + r_local64[:, None] * sbr + k_l.to(tl.int64)[None, :] * sbk,
        mask=r_valid[:, None] & vk_l[None, :],
        other=0.0,
    )
    xr_raw = tl.load(
        b_base + r_local64[:, None] * sbr + k_r.to(tl.int64)[None, :] * sbk,
        mask=r_valid[:, None] & vk_r[None, :],
        other=0.0,
    )
    xl_f32 = xl_raw.to(tl.float32)
    xr_f32 = xr_raw.to(tl.float32)
    bl = xl_f32.to(tl.bfloat16).to(tl.float32)
    br = xr_f32.to(tl.bfloat16).to(tl.float32)

    hi_l = tl.max(tl.where(vk_l[None, :], bl, float("-inf")), axis=1)
    hi_r = tl.max(tl.where(vk_r[None, :], br, float("-inf")), axis=1)
    lo_l = tl.min(tl.where(vk_l[None, :], bl, float("inf")), axis=1)
    lo_r = tl.min(tl.where(vk_r[None, :], br, float("inf")), axis=1)
    hi = tl.where(has_v & r_valid, tl.maximum(hi_l, hi_r), 0.0)
    lo = tl.where(has_v & r_valid, tl.minimum(lo_l, lo_r), 0.0)

    raw_step = tl.maximum(tl.div_rn(hi - lo, tl.full((), 3.0, tl.float32)), SCALE_FLOOR)
    # Exact IEEE BF16 ceiling for positive FP32: carry into bit 16 iff low 16 bits != 0.
    raw_bits = raw_step.to(tl.uint32, bitcast=True)
    step_bits = (raw_bits + 0x0000FFFF) & 0xFFFF0000
    step = step_bits.to(tl.float32, bitcast=True)
    # Match _bf16_ceil safety loop: step up by 1 BF16 ULP if hi - 3*step > lo.
    for _ in range(4):
        short = (hi - 3.0 * step) > lo
        next_step = (step.to(tl.uint32, bitcast=True) + 0x00010000).to(tl.float32, bitcast=True)
        step = tl.where(short, next_step, step)

    ql = tl.where(
        vk_l[None, :],
        tl.minimum(tl.maximum(_round_even(tl.div_rn(hi[:, None] - bl, step[:, None])), 0.0), 3.0),
        0.0,
    )
    qr = tl.where(
        vk_r[None, :],
        tl.minimum(tl.maximum(_round_even(tl.div_rn(hi[:, None] - br, step[:, None])), 0.0), 3.0),
        0.0,
    )

    ql_e, ql_o = tl.split(tl.reshape(ql.to(tl.int32), (16, 8, 2)))
    ql0, ql2 = tl.split(tl.reshape(ql_e, (16, 4, 2)))
    ql1, ql3 = tl.split(tl.reshape(ql_o, (16, 4, 2)))
    u2_l = (ql0 | (ql1 << 2) | (ql2 << 4) | (ql3 << 6)).to(tl.uint8)

    qr_e, qr_o = tl.split(tl.reshape(qr.to(tl.int32), (16, 8, 2)))
    qr0, qr2 = tl.split(tl.reshape(qr_e, (16, 4, 2)))
    qr1, qr3 = tl.split(tl.reshape(qr_o, (16, 4, 2)))
    u2_r = (qr0 | (qr1 << 2) | (qr2 << 4) | (qr3 << 6)).to(tl.uint8)

    grp64 = grp.to(tl.int64)
    offs_4 = tl.arange(0, 4).to(tl.int64)
    tl.store(
        OUT_CODES + h * soch + r_global64[:, None] * socr + (grp64 * 8 + offs_4)[None, :] * sock,
        u2_l,
        mask=r_valid[:, None],
    )
    tl.store(
        OUT_CODES + h * soch + r_global64[:, None] * socr + (grp64 * 8 + 4 + offs_4)[None, :] * sock,
        u2_r,
        mask=r_valid[:, None],
    )
    tl.store(OUT_HI + h * sohh + r_global64 * sohr + grp64 * sohg, hi.to(tl.bfloat16), mask=r_valid)
    tl.store(OUT_STEP + h * sosh + r_global64 * sosr + grp64 * sosg, step.to(tl.bfloat16), mask=r_valid)

    rq64 = rq.to(tl.int64)
    offs_8 = tl.arange(0, 8).to(tl.int64)
    tj0 = grp * 2
    if tj0 < NT:
        res_l, sc_l = _pack_res_half(xl_f32, hi, step, ql, r_valid, vk_l)
        slot0 = (ti_local * NT + tj0).to(tl.int64)
        tl.store(
            OUT_RES_CODES + slot0 * srct + h * srch + rq64[:, None] * srcr + offs_8[None, :] * srck,
            res_l,
        )
        tl.store(OUT_RES_SCALES + slot0 * srst + h * srsh + rq64 * srsr, sc_l)
    tj1 = grp * 2 + 1
    if tj1 < NT:
        res_r, sc_r = _pack_res_half(xr_f32, hi, step, qr, r_valid, vk_r)
        slot1 = (ti_local * NT + tj1).to(tl.int64)
        tl.store(
            OUT_RES_CODES + slot1 * srct + h * srch + rq64[:, None] * srcr + offs_8[None, :] * srck,
            res_r,
        )
        tl.store(OUT_RES_SCALES + slot1 * srst + h * srsh + rq64 * srsr, sc_r)


@triton.jit
def _unpack_u2_tile(
    BASE_CODES, BASE_P0, BASE_P1,
    slot_h, start,
    offs_q64, q_valid,
    sbc_h, sbc_q, sbs_h, sbs_q,
    N,
    EVEN_K: tl.constexpr,
):
    """Load contiguous ``u2_max (1x32)`` base and unpack to ``[64, 64]`` log2 logits."""
    bc_base = BASE_CODES + slot_h * sbc_h
    bp0_base = BASE_P0 + slot_h * sbs_h
    bp1_base = BASE_P1 + slot_h * sbs_h
    grp0 = start >> 5
    has_g1 = ((start + 32) < N) | EVEN_K
    offs_b = (start >> 2) + tl.arange(0, 16)
    b_valid = ((offs_b << 2) < N) | EVEN_K
    packed = tl.load(
        bc_base + offs_q64[:, None] * sbc_q + offs_b.to(tl.int64)[None, :],
        mask=q_valid[:, None] & b_valid[None, :],
        other=0,
    )
    hi0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * LOG2_E
    hi1 = tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * LOG2_E
    st0 = tl.load(bp1_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * LOG2_E
    st1 = tl.load(bp1_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * LOG2_E
    in_g0 = (tl.arange(0, 16) < 8)[None, :]
    hi = tl.where(in_g0, hi0[:, None], hi1[:, None])
    st = tl.where(in_g0, st0[:, None], st1[:, None])
    pi = packed.to(tl.int32)
    b0 = hi - (pi & 3).to(tl.float32) * st
    b1 = hi - ((pi >> 2) & 3).to(tl.float32) * st
    b2 = hi - ((pi >> 4) & 3).to(tl.float32) * st
    b3 = hi - ((pi >> 6) & 3).to(tl.float32) * st
    return tl.interleave(tl.interleave(b0, b2), tl.interleave(b1, b3))


@triton.jit
def _unpack_int4_tile(
    I4_CODES, I4_SCALE,
    slot_h, start,
    offs_q64, q_valid,
    sbc_h, sbc_q, sbs_h, sbs_q,
    N,
    EVEN_K: tl.constexpr,
):
    """Load contiguous ``INT4 (1x32)`` base and unpack to ``[64, 64]`` log2 logits."""
    bc_base = I4_CODES + slot_h * sbc_h
    bp0_base = I4_SCALE + slot_h * sbs_h
    grp0 = start >> 5
    has_g1 = ((start + 32) < N) | EVEN_K
    offs_b = (start >> 1) + tl.arange(0, 32)
    b_valid = ((offs_b << 1) < N) | EVEN_K
    packed = tl.load(
        bc_base + offs_q64[:, None] * sbc_q + offs_b.to(tl.int64)[None, :],
        mask=q_valid[:, None] & b_valid[None, :],
        other=0,
    )
    sc0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * LOG2_E
    sc1 = tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * LOG2_E
    in_g0 = (tl.arange(0, 32) < 16)[None, :]
    sc = tl.where(in_g0, sc0[:, None], sc1[:, None])
    pi = packed.to(tl.int32)
    b0 = ((pi & 15).to(tl.float32) - INT4_BIAS) * sc
    b1 = (((pi >> 4) & 15).to(tl.float32) - INT4_BIAS) * sc
    return tl.interleave(b0, b1)


@triton.jit
def _unpack_base_l2(
    BASE_CODES, BASE_P0, BASE_P1,
    I4_CODES, I4_SCALE,
    slot_h, use_int4, start,
    offs_q64, q_valid,
    sbc_h, sbc_q, sbs_h, sbs_q,
    si4c_h, si4c_q, si4s_h, si4s_q,
    N,
    BASE_MODE: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Dispatch contiguous ``u2_max``, ``INT4``, or scalar-tiered mixed-base unpack."""
    if BASE_MODE == 0:
        out = _unpack_u2_tile(
            BASE_CODES, BASE_P0, BASE_P1,
            slot_h, start, offs_q64, q_valid,
            sbc_h, sbc_q, sbs_h, sbs_q,
            N, EVEN_K,
        )
    elif BASE_MODE == 1:
        out = _unpack_int4_tile(
            BASE_CODES, BASE_P0,
            slot_h, start, offs_q64, q_valid,
            sbc_h, sbc_q, sbs_h, sbs_q,
            N, EVEN_K,
        )
    else:
        if use_int4:
            out = _unpack_int4_tile(
                I4_CODES, I4_SCALE,
                slot_h, start, offs_q64, q_valid,
                si4c_h, si4c_q, si4s_h, si4s_q,
                N, EVEN_K,
            )
        else:
            out = _unpack_u2_tile(
                BASE_CODES, BASE_P0, BASE_P1,
                slot_h, start, offs_q64, q_valid,
                sbc_h, sbc_q, sbs_h, sbs_q,
                N, EVEN_K,
            )
    return out


@triton.jit
def _add_local_band_res_l2(
    acc,
    LOC_CODES, LOC_SCALES,
    slot_h, pid_q, k_blk_idx, start,
    offs_q, q_valid,
    slc_h, slc_t, slc_d,
    sls_h, sls_t, sls_d,
    N,
    EVEN_K: tl.constexpr,
    LOCAL_BAND: tl.constexpr,
):
    """Add GPU-resident ``O(N)`` ``16x16`` INT4 sequence-band residuals inside ``|tk - tq| <= LOCAL_BAND``."""
    MAX_BLK_DIST: tl.constexpr = (LOCAL_BAND + 3) // 4
    blk_dist = pid_q - k_blk_idx
    if (blk_dist >= -MAX_BLK_DIST) & (blk_dist <= MAX_BLK_DIST):
        offs_r = tl.arange(0, 32)
        rk_valid = ((start + (offs_r << 1)) < N) | EVEN_K
        tq = offs_q >> 4
        tk = (start >> 4) + (offs_r >> 3)
        diff = tk[None, :] - tq[:, None] + LOCAL_BAND
        in_band = (diff >= 0) & (diff < (2 * LOCAL_BAND + 1)) & q_valid[:, None] & rk_valid[None, :]
        safe_tq = tl.where(q_valid, tq, 0).to(tl.int64)
        safe_diff = tl.where(in_band, diff, 0).to(tl.int64)
        rq64 = (offs_q & 15).to(tl.int64)
        rk_byte = (offs_r & 7).to(tl.int64)
        rp = tl.load(
            LOC_CODES + slot_h * slc_h + safe_tq[:, None] * slc_t + safe_diff * slc_d + rq64[:, None] * 8 + rk_byte[None, :],
            mask=in_band,
            other=0,
        ).to(tl.int32)
        rsc = tl.load(
            LOC_SCALES + slot_h * sls_h + safe_tq[:, None] * sls_t + safe_diff * sls_d + rq64[:, None],
            mask=in_band,
            other=0.0,
        ).to(tl.float32) * LOG2_E
        rsc = tl.where(in_band, rsc, 0.0)
        r0 = ((rp & 15).to(tl.float32) - INT4_BIAS) * rsc
        r1 = (((rp >> 4) & 15).to(tl.float32) - INT4_BIAS) * rsc
        acc = acc + tl.interleave(r0, r1)
    return acc


@triton.jit
def _add_sparse_res_l2(
    acc,
    RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
    h, pid_q, k_blk_idx, start,
    offs_q, q_valid,
    srs_s, srs_h, srsc_s, srsc_h,
    N, NT, NK_BLKS,
    use_int4,
    EVEN_K: tl.constexpr,
    HAS_LOCAL_RES: tl.constexpr,
    LOCAL_BAND: tl.constexpr,
    LOCAL_ALL_HEADS: tl.constexpr,
):
    """Add sparse ``16x16`` INT4 residual log2 logits directly into ``acc [64, 64]`` when the block is active."""
    blk_flag = tl.load(BLK_HAS_RES + pid_q.to(tl.int64) * NK_BLKS + k_blk_idx)
    if blk_flag != 0:
        offs_r = tl.arange(0, 32)
        rk_valid = ((start + (offs_r << 1)) < N) | EVEN_K
        tq = (offs_q >> 4).to(tl.int64)
        tk = ((start >> 4) + (offs_r >> 3)).to(tl.int64)
        slot = tl.load(
            SLOT_MAP + tq[:, None] * NT + tk[None, :],
            mask=q_valid[:, None] & rk_valid[None, :],
            other=-1,
        )
        has_slot = (slot >= 0) & q_valid[:, None] & rk_valid[None, :]
        if HAS_LOCAL_RES:
            if LOCAL_ALL_HEADS:
                diff = tk[None, :] - tq[:, None]
                has_slot = has_slot & ((diff < -LOCAL_BAND) | (diff > LOCAL_BAND))
            elif not use_int4:
                diff = tk[None, :] - tq[:, None]
                has_slot = has_slot & ((diff < -LOCAL_BAND) | (diff > LOCAL_BAND))
        safe_slot = tl.where(has_slot, slot, 0).to(tl.int64)
        rq = (offs_q & 15).to(tl.int64)
        rk_byte = (offs_r & 7).to(tl.int64)
        rp = tl.load(
            RES_CODES + safe_slot * srs_s + h * srs_h + rq[:, None] * 8 + rk_byte[None, :],
            mask=has_slot,
            other=0,
        ).to(tl.int32)
        rsc = tl.load(
            RES_SCALES + safe_slot * srsc_s + h * srsc_h + rq[:, None],
            mask=has_slot,
            other=0.0,
        ).to(tl.float32) * LOG2_E
        rsc = tl.where(has_slot, rsc, 0.0)
        r0 = ((rp & 15).to(tl.float32) - INT4_BIAS) * rsc
        r1 = (((rp >> 4) & 15).to(tl.float32) - INT4_BIAS) * rsc
        acc = acc + tl.interleave(r0, r1)
    return acc


@triton.jit
def _sample_step(
    q, m_i, l_i, acc, bias_l2,
    K, V, MASK, b, h, offs_k64, offs_d, k_valid, d_valid,
    skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
    qk_scale, add_mask,
    HAS_MASK: tl.constexpr,
    IEEE: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    k = tl.load(
        K + b * skb + h * skh + offs_k64[:, None] * skt + offs_d[None, :] * skd,
        mask=k_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    if IEEE:
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale + bias_l2
    else:
        s = tl.dot(q, tl.trans(k)) * qk_scale + bias_l2
    if HAS_MASK:
        keep = tl.load(MASK + b * smb + offs_k64 * smk, mask=k_valid, other=0) != 0
        s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
    if not EVEN_K:
        s = tl.where(k_valid[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.exp2(s - m_new[:, None])
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    v = tl.load(
        V + b * svb + h * svh + offs_k64[:, None] * svt + offs_d[None, :] * svd,
        mask=k_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    if IEEE:
        pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
    else:
        pv = tl.dot(p.to(v.dtype), v)
    acc = acc * alpha[:, None] + pv
    return m_new, l_i, acc


@triton.jit(do_not_specialize=["B", "RBLKS"])
def _packed_bias_fwd(
    Q, K, V, MASK, OUT,
    BASE_CODES, BASE_P0, BASE_P1,
    I4_CODES, I4_SCALE, HEAD_TIER, HEAD_SLOT,
    LOC_CODES, LOC_SCALES,
    RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES, HEAD_RES_SLOT,
    sqb, sqh, sqt, sqd,
    skb, skh, skt, skd,
    svb, svh, svt, svd,
    smb, smk,
    sob, soh, sot, sod,
    sbc_h, sbc_q,
    sbs_h, sbs_q,
    si4c_h, si4c_q,
    si4s_h, si4s_q,
    slc_h, slc_t, slc_d,
    sls_h, sls_t, sls_d,
    srs_s, srs_h,
    srsc_s, srsc_h,
    B, H, N, NT, NQ_BLKS, NK_BLKS, RBLKS, scale, mask_value,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    R: tl.constexpr,
    BASE_MODE: tl.constexpr,
    HAS_LOCAL_RES: tl.constexpr,
    LOCAL_BAND: tl.constexpr,
    LOCAL_ALL_HEADS: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_HEAD_RES_MAP: tl.constexpr,
    HAS_MASK: tl.constexpr,
    IEEE: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Vectorized low-bit + tiered + sparse-residual FlashAttention serving ``R`` samples sharing one bias tile."""
    # L2-grouped launch order: head slowest, then pid_q, then row-block fastest.
    pid = tl.program_id(0)
    per_head = NQ_BLKS * RBLKS
    h_i32 = pid // per_head
    rem = pid - h_i32 * per_head
    pid_q = rem // RBLKS
    rb = rem - pid_q * RBLKS
    h = h_i32.to(tl.int64)

    if BASE_MODE == 2:
        tier_h = tl.load(HEAD_TIER + h).to(tl.int32)
        slot_h = tl.load(HEAD_SLOT + h).to(tl.int64)
        use_int4 = tier_h == 2
    else:
        slot_h = h
        use_int4 = False
    loc_h = h if LOCAL_ALL_HEADS else slot_h

    if HAS_RES:
        if HAS_HEAD_RES_MAP:
            res_h = tl.load(HEAD_RES_SLOT + h).to(tl.int64)
            head_has_res = res_h >= 0
        else:
            res_h = h
            head_has_res = True
    else:
        res_h = h
        head_has_res = False

    b0_i32 = rb * R
    count = tl.minimum(B - b0_i32, R)
    b0 = b0_i32.to(tl.int64)
    b1 = (b0_i32 + tl.minimum(count - 1, 1)).to(tl.int64)
    b2 = (b0_i32 + tl.minimum(count - 1, 2)).to(tl.int64)

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_q64 = offs_q.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    q_valid = offs_q < N
    d_valid = (offs_d < D) | (D == BLOCK_D)
    qd_mask = q_valid[:, None] & d_valid[None, :]

    q0 = tl.load(Q + b0 * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd, mask=qd_mask, other=0.0)
    m0 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
    l0 = tl.zeros([BLOCK_Q], tl.float32)
    acc0 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

    if R >= 2:
        q1 = tl.load(Q + b1 * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd, mask=qd_mask, other=0.0)
        m1 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l1 = tl.zeros([BLOCK_Q], tl.float32)
        acc1 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
    if R >= 3:
        q2 = tl.load(Q + b2 * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd, mask=qd_mask, other=0.0)
        m2 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l2 = tl.zeros([BLOCK_Q], tl.float32)
        acc2 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

    qk_scale = scale * LOG2_E
    add_mask = mask_value * LOG2_E

    for k_blk_idx in range(0, NK_BLKS):
        start = k_blk_idx * BLOCK_K
        offs_k = start + tl.arange(0, BLOCK_K)
        offs_k64 = offs_k.to(tl.int64)
        k_valid = (offs_k < N) | EVEN_K

        if R == 1:
            # Compute QK^T before unpacking the packed bias so the 64x64 bias tile is not live
            # across tl.dot (avoids register spilling under IEEE FP32, matching _flash_fwd order).
            k = tl.load(
                K + b0 * skb + h * skh + offs_k64[:, None] * skt + offs_d[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if IEEE:
                s = tl.dot(q0, tl.trans(k), input_precision="ieee") * qk_scale
            else:
                s = tl.dot(q0, tl.trans(k)) * qk_scale
            s = s + _unpack_base_l2(
                BASE_CODES, BASE_P0, BASE_P1,
                I4_CODES, I4_SCALE,
                slot_h, use_int4, start,
                offs_q64, q_valid,
                sbc_h, sbc_q, sbs_h, sbs_q,
                si4c_h, si4c_q, si4s_h, si4s_q,
                N,
                BASE_MODE, EVEN_K,
            )
            if HAS_LOCAL_RES:
                if LOCAL_ALL_HEADS:
                    s = _add_local_band_res_l2(
                        s,
                        LOC_CODES, LOC_SCALES,
                        loc_h, pid_q, k_blk_idx, start,
                        offs_q, q_valid,
                        slc_h, slc_t, slc_d,
                        sls_h, sls_t, sls_d,
                        N,
                        EVEN_K, LOCAL_BAND,
                    )
                elif not use_int4:
                    s = _add_local_band_res_l2(
                        s,
                        LOC_CODES, LOC_SCALES,
                        loc_h, pid_q, k_blk_idx, start,
                        offs_q, q_valid,
                        slc_h, slc_t, slc_d,
                        sls_h, sls_t, sls_d,
                        N,
                        EVEN_K, LOCAL_BAND,
                    )
            if HAS_RES:
                if head_has_res:
                    s = _add_sparse_res_l2(
                        s,
                        RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
                        res_h, pid_q, k_blk_idx, start,
                        offs_q, q_valid,
                        srs_s, srs_h, srsc_s, srsc_h,
                        N, NT, NK_BLKS,
                        use_int4,
                        EVEN_K, HAS_LOCAL_RES, LOCAL_BAND, LOCAL_ALL_HEADS,
                    )
            if HAS_MASK:
                keep = tl.load(MASK + b0 * smb + offs_k64 * smk, mask=k_valid, other=0) != 0
                s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
            if not EVEN_K:
                s = tl.where(k_valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m0, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m0 - m_new)
            l0 = l0 * alpha + tl.sum(p, 1)
            v = tl.load(
                V + b0 * svb + h * svh + offs_k64[:, None] * svt + offs_d[None, :] * svd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if IEEE:
                pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                pv = tl.dot(p.to(v.dtype), v)
            acc0 = acc0 * alpha[:, None] + pv
            m0 = m_new
        else:
            bias_l2 = _unpack_base_l2(
                BASE_CODES, BASE_P0, BASE_P1,
                I4_CODES, I4_SCALE,
                slot_h, use_int4, start,
                offs_q64, q_valid,
                sbc_h, sbc_q, sbs_h, sbs_q,
                si4c_h, si4c_q, si4s_h, si4s_q,
                N,
                BASE_MODE, EVEN_K,
            )
            if HAS_LOCAL_RES:
                if LOCAL_ALL_HEADS:
                    bias_l2 = _add_local_band_res_l2(
                        bias_l2,
                        LOC_CODES, LOC_SCALES,
                        loc_h, pid_q, k_blk_idx, start,
                        offs_q, q_valid,
                        slc_h, slc_t, slc_d,
                        sls_h, sls_t, sls_d,
                        N,
                        EVEN_K, LOCAL_BAND,
                    )
                elif not use_int4:
                    bias_l2 = _add_local_band_res_l2(
                        bias_l2,
                        LOC_CODES, LOC_SCALES,
                        loc_h, pid_q, k_blk_idx, start,
                        offs_q, q_valid,
                        slc_h, slc_t, slc_d,
                        sls_h, sls_t, sls_d,
                        N,
                        EVEN_K, LOCAL_BAND,
                    )
            if HAS_RES:
                if head_has_res:
                    bias_l2 = _add_sparse_res_l2(
                        bias_l2,
                        RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
                        res_h, pid_q, k_blk_idx, start,
                        offs_q, q_valid,
                        srs_s, srs_h, srsc_s, srsc_h,
                        N, NT, NK_BLKS,
                        use_int4,
                        EVEN_K, HAS_LOCAL_RES, LOCAL_BAND, LOCAL_ALL_HEADS,
                    )

            m0, l0, acc0 = _sample_step(
                q0, m0, l0, acc0, bias_l2,
                K, V, MASK, b0, h, offs_k64, offs_d, k_valid, d_valid,
                skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                qk_scale, add_mask, HAS_MASK, IEEE, EVEN_K,
            )
            if R >= 2:
                m1, l1, acc1 = _sample_step(
                    q1, m1, l1, acc1, bias_l2,
                    K, V, MASK, b1, h, offs_k64, offs_d, k_valid, d_valid,
                    skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                    qk_scale, add_mask, HAS_MASK, IEEE, EVEN_K,
                )
            if R >= 3:
                m2, l2, acc2 = _sample_step(
                    q2, m2, l2, acc2, bias_l2,
                    K, V, MASK, b2, h, offs_k64, offs_d, k_valid, d_valid,
                    skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                    qk_scale, add_mask, HAS_MASK, IEEE, EVEN_K,
                )

    out0 = acc0 / l0[:, None]
    tl.store(
        OUT + b0 * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod,
        out0.to(OUT.dtype.element_ty),
        mask=qd_mask,
    )
    if R >= 2:
        out1 = acc1 / l1[:, None]
        tl.store(
            OUT + b1 * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod,
            out1.to(OUT.dtype.element_ty),
            mask=qd_mask & (count > 1),
        )
    if R >= 3:
        out2 = acc2 / l2[:, None]
        tl.store(
            OUT + b2 * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod,
            out2.to(OUT.dtype.element_ty),
            mask=qd_mask & (count > 2),
        )


def launch_pack_int4_rows(
    bias_rows: torch.Tensor,
    out_codes: torch.Tensor,
    out_scale: torch.Tensor,
    row_start: int,
    valid_k: torch.Tensor | None,
) -> None:
    h, r, n = bias_rows.shape
    n_pad = out_codes.shape[2] * 2
    ng = n_pad // constants.PACKED_BIAS_GROUP
    has_vk = valid_k is not None
    vk_arg = (
        valid_k.to(device=bias_rows.device, dtype=torch.bool).to(torch.uint8).contiguous()
        if has_vk
        else bias_rows
    )
    grid = (h * triton.cdiv(r, constants.PACKED_BIAS_TILE), ng)
    launch_kernel(
        _pack_int4_rows_kernel,
        grid,
        bias_rows.device,
        bias_rows, vk_arg, out_codes, out_scale,
        *bias_rows.stride(),
        *out_codes.stride(),
        *out_scale.stride(),
        h, r, n, row_start,
        HAS_VALID_K=has_vk,
        num_warps=constants.PACKED_BIAS_PACK_WARPS,
        num_stages=constants.PACKED_BIAS_PACK_STAGES,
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
    h, r, n = bias_rows.shape
    n_pad = out_codes.shape[2] * 4
    ng = n_pad // constants.PACKED_BIAS_GROUP
    nt = math.ceil(n / constants.PACKED_BIAS_TILE)
    n_row_tiles = math.ceil(r / constants.PACKED_BIAS_TILE)
    has_vk = valid_k is not None
    vk_arg = (
        valid_k.to(device=bias_rows.device, dtype=torch.bool).to(torch.uint8).contiguous()
        if has_vk
        else bias_rows
    )
    grid = (h * n_row_tiles, ng)
    launch_kernel(
        _pack_u2max_and_residual_rows_kernel,
        grid,
        bias_rows.device,
        bias_rows, vk_arg, out_codes, out_hi, out_step, out_res_codes, out_res_scales,
        *bias_rows.stride(),
        *out_codes.stride(),
        *out_hi.stride(),
        *out_step.stride(),
        *out_res_codes.stride(),
        *out_res_scales.stride(),
        h, r, n, nt, n_row_tiles, row_start,
        HAS_VALID_K=has_vk,
        num_warps=constants.PACKED_BIAS_PACK_WARPS,
        num_stages=constants.PACKED_BIAS_PACK_STAGES,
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
    b, h, n, d = q.shape
    if out is None:
        out = torch.empty((b, h, n, d), device=q.device, dtype=q.dtype)
    block_q = constants.PACKED_BIAS_BLOCK_Q
    block_k = constants.PACKED_BIAS_BLOCK_K
    block_d = max(constants.DOT_MIN_SIZE, triton.next_power_of_2(d))
    nq_blks = triton.cdiv(n, block_q)
    nk_blks = triton.cdiv(n, block_k)
    rblks = triton.cdiv(b, rows)
    warps = constants.PACKED_BIAS_ROWS3_WARPS if rows == 3 else constants.PACKED_BIAS_WARPS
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
            head_tier = base_codes
            head_slot = base_codes
            si4c_h = si4c_q = si4s_h = si4s_q = 0
        elif u2_b is None and getattr(base, "_i4_identity", False):
            assert i4_b is not None
            base_mode = 1
            base_codes = i4_b.codes.contiguous()
            bp0 = i4_b.scale.contiguous()
            bp1 = bp0
            i4_codes = base_codes
            i4_scale = bp0
            head_tier = base_codes
            head_slot = base_codes
            si4c_h = si4c_q = si4s_h = si4s_q = 0
        else:
            base_mode = 2
            head_tier = base.head_tier.contiguous()
            head_slot = base.head_slot.contiguous()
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
                si4c_h, si4c_q = i4_codes.stride(0), i4_codes.stride(1)
                si4s_h, si4s_q = i4_scale.stride(0), i4_scale.stride(1)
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
        head_tier = base_codes
        head_slot = base_codes
        si4c_h = si4c_q = si4s_h = si4s_q = 0

    sbc_h, sbc_q = base_codes.stride(0), base_codes.stride(1)
    sbs_h, sbs_q = bp0.stride(0), bp0.stride(1)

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
        slc_h, slc_t, slc_d = loc_codes.stride(0), loc_codes.stride(1), loc_codes.stride(2)
        sls_h, sls_t, sls_d = loc_scales.stride(0), loc_scales.stride(1), loc_scales.stride(2)
    else:
        loc_codes = base_codes
        loc_scales = bp0
        slc_h = slc_t = slc_d = sls_h = sls_t = sls_d = 0

    # R==1 base-only (int4 and high-noise u2_max) matches _flash_fwd's 2 pipeline stages;
    # FP32 with sparse/local residuals, mixed tiering (BASE_MODE == 2), or R >= 2 keeps
    # 1 stage to avoid register spilling and stay well under RTX_4090_SHARED_MEMORY.
    stages = (
        constants.FLASH_NUM_STAGES
        if (
            q.dtype != torch.float32
            or (rows == 1 and not has_res and not has_local_res and base_mode != 2 and block_d <= 64)
        )
        else constants.FP32_NUM_STAGES
    )
    est_smem = (rows * block_q * block_d + stages * (2 * block_k * block_d)) * q.element_size()
    if est_smem > constants.RTX_4090_SHARED_MEMORY:
        stages = min(stages, constants.FP32_NUM_STAGES)
        est_smem = (rows * block_q * block_d + stages * (2 * block_k * block_d)) * q.element_size()
        if est_smem > constants.RTX_4090_SHARED_MEMORY:
            raise ValueError(
                f"Triton packed-bias attention shared memory {est_smem} B exceeds "
                f"RTX 4090 limit {constants.RTX_4090_SHARED_MEMORY} B"
            )

    if has_res:
        r_codes = sparse_res.codes.contiguous()
        r_scales = sparse_res.scales.contiguous()
        slot_map = sparse_res.slot_map.contiguous()
        blk_has = sparse_res.blk_has_res.contiguous()
        nt = sparse_res.nt
        srs_s, srs_h = r_codes.stride(0), r_codes.stride(1)
        srsc_s, srsc_h = r_scales.stride(0), r_scales.stride(1)
        if sparse_res.head_to_res_slot is not None:
            has_head_res_map = True
            head_res_slot = sparse_res.head_to_res_slot.contiguous()
        else:
            has_head_res_map = False
            head_res_slot = slot_map
    else:
        r_codes = base_codes
        r_scales = bp0
        slot_map = base_codes
        blk_has = base_codes
        nt = 1
        srs_s = srs_h = srsc_s = srsc_h = 0
        has_head_res_map = False
        head_res_slot = base_codes

    has_mask = key_mask is not None
    if has_mask:
        mask_arg = key_mask.to(torch.uint8) if key_mask.dtype == torch.bool else key_mask
        smb, smk = mask_arg.stride(0), mask_arg.stride(1)
    else:
        mask_arg = base_codes
        smb, smk = 0, 0

    grid = (h * nq_blks * rblks,)
    launch_kernel(
        _packed_bias_fwd,
        grid,
        q.device,
        q, k, v, mask_arg, out,
        base_codes, bp0, bp1,
        i4_codes, i4_scale, head_tier, head_slot,
        loc_codes, loc_scales,
        r_codes, r_scales, slot_map, blk_has, head_res_slot,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        smb, smk,
        *out.stride(),
        sbc_h, sbc_q, sbs_h, sbs_q,
        si4c_h, si4c_q, si4s_h, si4s_q,
        slc_h, slc_t, slc_d,
        sls_h, sls_t, sls_d,
        srs_s, srs_h, srsc_s, srsc_h,
        b, h, n, nt, nq_blks, nk_blks, rblks, float(scale), float(mask_value),
        D=d, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_K=block_k, R=rows,
        BASE_MODE=base_mode,
        HAS_LOCAL_RES=has_local_res, LOCAL_BAND=local_band, LOCAL_ALL_HEADS=local_all_heads,
        HAS_RES=has_res, HAS_HEAD_RES_MAP=has_head_res_map, HAS_MASK=has_mask,
        IEEE=(q.dtype == torch.float32 and not allow_tf32),
        EVEN_K=(n % block_k == 0),
        num_warps=warps,
        num_stages=stages,
    )
    return out
