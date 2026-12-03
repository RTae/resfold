"""Tests for ``src/kernels/packed_bias_attention.py`` and ``src/kernels/_packed_bias_triton.py``."""

from __future__ import annotations

import importlib.util
import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from src.kernels.flash_attention import reference_attention
from src.kernels.packed_bias_attention import (
    PackedBlockBias,
    PackedInt4Bias,
    PackedU2MaxBias,
    SparseResidualTiles,
    pack_int4_bias,
    pack_int4_bias_rows,
    pack_u2max_and_residual_rows,
    pack_u2max_and_residuals,
    packed_bias_attention,
    padded_size,
    unpack_int4_bias,
    unpack_sparse_residual,
    unpack_u2max_bias,
)

_TRITON = importlib.util.find_spec("triton") is not None
needs_cuda_triton = pytest.mark.skipif(
    not (_TRITON and torch.cuda.is_available()),
    reason="needs CUDA and Triton",
)


# ------------------------------------------------------------------ Independent Gate 54 Reference Helpers


def _ref_bf16_ceil(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32)
    b = xf.to(torch.bfloat16)
    bf = b.to(torch.float32)
    up = torch.nextafter(b, torch.full_like(b, math.inf)).to(torch.float32)
    return torch.where(bf < xf, up, bf)


def _ref_gate54_int4(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Gate 54 ``int4_1x32`` reference over valid keys ``k < N``."""
    h, n, _ = bias.shape
    n_pad = padded_size(n, 32)
    pad = n_pad - n
    xf = bias.to(torch.bfloat16).to(torch.float32)
    if pad:
        xf = F.pad(xf, (0, pad), value=0.0)
    ng = n_pad // 32
    g = xf.reshape(h, n, ng, 32)
    if valid_k is not None:
        vk = F.pad(valid_k.to(torch.bool), (0, pad), value=False) if pad else valid_k.to(torch.bool)
    else:
        vk = torch.arange(n_pad, device=bias.device) < n
    clean = torch.where(vk.reshape(1, 1, ng, 32), g, torch.zeros_like(g))
    amax = clean.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_sc = torch.where(nz, amax / 7.0, torch.ones_like(amax))
    sc_f16 = raw_sc.to(torch.float16).float()
    scale = torch.where(nz, torch.where(sc_f16 > 0.0, sc_f16, raw_sc.clamp_min(1e-30)), torch.ones_like(amax))
    q_s = torch.where(nz, torch.clamp(torch.round(clean / scale), -7.0, 7.0), torch.zeros_like(clean))
    q_u4 = (q_s + 7.0).to(torch.uint8).reshape(h, n, n_pad // 2, 2)
    codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
    sc_out = torch.where(nz, scale, torch.zeros_like(scale)).squeeze(-1).to(torch.float16)
    return codes, sc_out


def _ref_gate54_u2max_and_res(
    bias: torch.Tensor,
    valid_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent Gate 54 ``u2_max (1x32)`` + ``16x16`` INT4 residual reference."""
    h, n, _ = bias.shape
    n_pad = padded_size(n, 32)
    pad = n_pad - n
    ng = n_pad // 32
    nt = math.ceil(n / 16)

    xf = bias.to(torch.float32)
    bf = xf.to(torch.bfloat16).to(torch.float32)
    if pad:
        xf_p = F.pad(xf, (0, pad), value=0.0)
        bf_p = F.pad(bf, (0, pad), value=0.0)
    else:
        xf_p, bf_p = xf, bf
    g = bf_p.reshape(h, n, ng, 32)
    if valid_k is not None:
        vk = F.pad(valid_k.to(torch.bool), (0, pad), value=False) if pad else valid_k.to(torch.bool)
    else:
        vk = torch.arange(n_pad, device=bias.device) < n
    vk_g = vk.reshape(1, 1, ng, 32)
    has_valid = vk_g.any(dim=-1, keepdim=True)
    hi = torch.where(has_valid, g.masked_fill(~vk_g, -math.inf).amax(dim=-1, keepdim=True), torch.zeros((h, n, ng, 1), device=bias.device))
    lo = torch.where(has_valid, g.masked_fill(~vk_g, math.inf).amin(dim=-1, keepdim=True), torch.zeros((h, n, ng, 1), device=bias.device))

    step = _ref_bf16_ceil(((hi - lo) / 3.0).clamp_min(1e-30))
    for _ in range(4):
        short = (hi - 3.0 * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _ref_bf16_ceil(step * (1.0 + 2.0**-8)), step)

    q_f = torch.where(vk_g, torch.clamp(torch.round((hi - g) / step), 0.0, 3.0), torch.zeros_like(g))
    q4 = q_f.to(torch.uint8).reshape(h, n, n_pad // 4, 4)
    u2_codes = q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)
    hi_bf16 = hi.squeeze(-1).to(torch.bfloat16)
    step_bf16 = step.squeeze(-1).to(torch.bfloat16)

    u2_rec = (hi - q_f * step).reshape(h, n, n_pad)
    rem = torch.where(vk.reshape(1, 1, n_pad), xf_p - u2_rec, torch.zeros_like(xf_p))[:, :, : nt * 16]
    pad_r = nt * 16 - n
    if pad_r:
        rem = F.pad(rem, (0, 0, 0, pad_r), value=0.0)
    tiles = rem.reshape(h, nt, 16, nt, 16).permute(1, 3, 0, 2, 4).reshape(nt * nt, h, 16, 16)
    amax = tiles.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_sc = torch.where(nz, amax / 7.0, torch.ones_like(amax))
    sc_f16 = raw_sc.to(torch.float16).float()
    scale = torch.where(nz, torch.where(sc_f16 > 0.0, sc_f16, raw_sc.clamp_min(1e-30)), torch.ones_like(amax))
    q_s = torch.where(nz, torch.clamp(torch.round(tiles / scale), -7.0, 7.0), torch.zeros_like(tiles))
    q_u4 = (q_s + 7.0).to(torch.uint8).reshape(nt * nt, h, 16, 8, 2)
    res_codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
    res_scales = torch.where(nz, scale, torch.zeros_like(scale)).squeeze(-1).to(torch.float16)
    return u2_codes, hi_bf16, step_bf16, res_codes, res_scales


def _build_sparse_tiles(
    res_codes: torch.Tensor,
    res_scales: torch.Tensor,
    active_idx: torch.Tensor,
    *,
    nt: int,
) -> SparseResidualTiles:
    """Gather ``active_idx`` tiles into a :class:`SparseResidualTiles` container with matching lookup tables."""
    device = res_codes.device
    h = res_codes.shape[1]
    k = int(active_idx.numel())
    k_alloc = max(k, 1)
    active_dev = active_idx.to(device=device, dtype=torch.long)

    slot_flat = torch.full((nt * nt,), -1, dtype=torch.int32, device=device)
    if k > 0:
        slot_flat[active_dev] = torch.arange(k, dtype=torch.int32, device=device)
        codes_slab = res_codes.index_select(0, active_dev).contiguous()
        scales_slab = res_scales.index_select(0, active_dev).contiguous()
    else:
        codes_slab = torch.zeros((k_alloc, h, 16, 8), dtype=torch.uint8, device=device)
        scales_slab = torch.zeros((k_alloc, h, 16), dtype=torch.float16, device=device)

    slot_map = slot_flat.reshape(nt, nt).contiguous()
    n_blk = math.ceil(nt / 4)
    nt_pad = n_blk * 4
    active_2d = slot_map >= 0
    if nt_pad > nt:
        active_2d = F.pad(active_2d, (0, nt_pad - nt, 0, nt_pad - nt), value=False)
    blk_has_res = active_2d.reshape(n_blk, 4, n_blk, 4).any(dim=(1, 3)).to(torch.uint8).contiguous()
    return SparseResidualTiles(
        codes=codes_slab,
        scales=scales_slab,
        slot_map=slot_map,
        blk_has_res=blk_has_res,
        k_active=k,
        nt=nt,
    )


# ------------------------------------------------------------------ CPU Packer / Unpacker Tests


@pytest.mark.parametrize(("n", "expected_pad"), [(1, 32), (16, 32), (32, 32), (45, 64), (70, 96), (128, 128)])
def test_padded_size(n, expected_pad):
    assert padded_size(n) == expected_pad
    assert math.ceil(n / 64) == math.ceil(expected_pad / 64)


@pytest.mark.parametrize("n", [16, 45, 70, 128])
@pytest.mark.parametrize("use_valid_k", [False, True])
def test_pack_int4_matches_gate54_reference_and_banded_bit_identity(n, use_valid_k):
    g = torch.Generator().manual_seed(100 + n + int(use_valid_k))
    h = 4
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16)
    valid_k = (torch.arange(n) < max(1, n - 7)) if use_valid_k else None

    packed = pack_int4_bias(bias, valid_k=valid_k, backend="torch")
    ref_codes, ref_scale = _ref_gate54_int4(bias, valid_k=valid_k)
    assert torch.equal(packed.codes[:, :n, :], ref_codes)
    assert torch.equal(packed.scale[:, :n, :], ref_scale)

    # Nibbles stay within 0..14 (biased +7 symmetric [-7, 7]).
    assert int((packed.codes & 15).max().item()) <= 14
    assert int(((packed.codes >> 4) & 15).max().item()) <= 14
    assert packed.nbytes == packed.codes.nbytes + packed.scale.nbytes

    # Multi-band row packing matches whole-block packing bit-for-bit.
    n_pad = padded_size(n)
    band_codes = torch.zeros((h, n_pad, n_pad // 2), dtype=torch.uint8)
    band_scale = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.float16)
    for r0 in range(0, n, 17):
        r1 = min(n, r0 + 17)
        pack_int4_bias_rows(bias[:, r0:r1, :], band_codes, band_scale, r0, valid_k=valid_k, backend="torch")
    assert torch.equal(band_codes, packed.codes)
    assert torch.equal(band_scale, packed.scale)

    rec = unpack_int4_bias(packed)
    assert rec.shape == (h, n, n) and rec.dtype == torch.float32
    assert torch.isfinite(rec).all()


def test_pack_int4_constant_zero_underflow_and_masked_outliers():
    h, n = 2, 45
    bias = torch.zeros((h, n, n), dtype=torch.float32)
    # Row 0: exact zero; Row 1: tiny underflowing FP16 scale; Row 2: constant nonzero.
    bias[:, 1, :32] = 1e-12
    bias[:, 2, :32] = -3.25
    # Put extreme outliers in masked columns that must not corrupt valid scales.
    valid_k = torch.arange(n) < 38
    bias[:, :, 38:] = 1e6
    bias[:, 2, 32:38] = 0.5

    packed = pack_int4_bias(bias, valid_k=valid_k, backend="torch")
    rec = unpack_int4_bias(packed)
    assert torch.isfinite(rec).all()
    assert torch.equal(rec[:, 0, :], torch.zeros((h, n)))
    assert torch.equal(rec[:, 1, :], torch.zeros((h, n)))
    torch.testing.assert_close(rec[:, 2, :32], torch.full((h, 32), -3.25), atol=1e-2, rtol=1e-2)
    # Valid tail tokens 32..37 are 0.5, unaffected by the 1e6 masked outliers at 38..44.
    torch.testing.assert_close(rec[:, 2, 32:38], torch.full((h, 6), 0.5), atol=1e-2, rtol=1e-2)
    assert torch.equal(rec[:, :, 38:], torch.zeros((h, n, n - 38)))


@pytest.mark.parametrize("n", [16, 45, 70, 128])
@pytest.mark.parametrize("use_valid_k", [False, True])
def test_pack_u2max_and_residuals_matches_gate54_and_banded_bit_identity(n, use_valid_k):
    g = torch.Generator().manual_seed(200 + n + int(use_valid_k))
    h = 4
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16)
    valid_k = (torch.arange(n) < max(1, n - 5)) if use_valid_k else None

    packed, res_codes, res_scales = pack_u2max_and_residuals(bias, valid_k=valid_k, backend="torch")
    ref_u2, ref_hi, ref_step, ref_rc, ref_rs = _ref_gate54_u2max_and_res(bias, valid_k=valid_k)
    assert torch.equal(packed.codes[:, :n, :], ref_u2)
    assert torch.equal(packed.hi[:, :n, :], ref_hi)
    assert torch.equal(packed.step[:, :n, :], ref_step)
    assert torch.equal(res_codes, ref_rc)
    assert torch.equal(res_scales, ref_rs)

    # Multi-band row packing (16-aligned bands) matches whole-block packing bit-for-bit.
    n_pad = padded_size(n)
    nt = math.ceil(n / 16)
    band_codes = torch.zeros((h, n_pad, n_pad // 4), dtype=torch.uint8)
    band_hi = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.bfloat16)
    band_step = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.bfloat16)
    band_rc = torch.empty((nt * nt, h, 16, 8), dtype=torch.uint8)
    band_rs = torch.empty((nt * nt, h, 16), dtype=torch.float16)
    band_step_rows = 32
    for r0 in range(0, n, band_step_rows):
        r1 = min(n, r0 + band_step_rows)
        ti0 = r0 // 16
        n_rt = math.ceil((r1 - r0) / 16)
        pack_u2max_and_residual_rows(
            bias[:, r0:r1, :],
            band_codes,
            band_hi,
            band_step,
            band_rc[ti0 * nt : (ti0 + n_rt) * nt],
            band_rs[ti0 * nt : (ti0 + n_rt) * nt],
            r0,
            valid_k=valid_k,
            backend="torch",
        )
    assert torch.equal(band_codes, packed.codes)
    assert torch.equal(band_hi, packed.hi)
    assert torch.equal(band_step, packed.step)
    assert torch.equal(band_rc, res_codes)
    assert torch.equal(band_rs, res_scales)

    # Adding partial then full sparse residual tiles monotonically reduces reconstruction error.
    vk = valid_k if valid_k is not None else torch.ones(n, dtype=torch.bool)
    base_err = (bias.float() - unpack_u2max_bias(packed))[:, :, vk].abs().pow(2).mean().item()
    half_idx = torch.arange(0, nt * nt, 2, dtype=torch.long)
    full_idx = torch.arange(0, nt * nt, dtype=torch.long)
    sp_half = _build_sparse_tiles(res_codes, res_scales, half_idx, nt=nt)
    sp_full = _build_sparse_tiles(res_codes, res_scales, full_idx, nt=nt)
    half_err = (bias.float() - unpack_u2max_bias(packed, sp_half))[:, :, vk].abs().pow(2).mean().item()
    full_err = (bias.float() - unpack_u2max_bias(packed, sp_full))[:, :, vk].abs().pow(2).mean().item()
    if nt * nt > 1:
        assert full_err < half_err < base_err
    else:
        assert full_err == half_err < base_err


def test_pack_u2max_padded_columns_never_corrupt_real_scales():
    """All-negative or all-positive tail groups at unaligned N must ignore padded columns k >= N."""
    h, n = 2, 45
    bias = torch.empty((h, n, n), dtype=torch.bfloat16)
    # Tail group k=32..44 is strictly in [-8.0, -5.0] for head 0 and [+5.0, +8.0] for head 1.
    bias[0] = torch.linspace(-8.0, -5.0, n, dtype=torch.bfloat16)[None, :].expand(n, n)
    bias[1] = torch.linspace(5.0, 8.0, n, dtype=torch.bfloat16)[None, :].expand(n, n)

    packed, _, _ = pack_u2max_and_residuals(bias, valid_k=None, backend="torch")
    # Tail group index is 1 (keys 32..63, of which 45..63 are padding).
    assert float(packed.hi[0, 0, 1].item()) == pytest.approx(-5.0, abs=0.05)
    assert float(packed.hi[1, 0, 1].item()) == pytest.approx(8.0, abs=0.05)
    # Without masking k>=n, zero padding would inflate head 1's range from 3.0 to 8.0 (step ~2.67 vs ~1.0).
    assert float(packed.step[0, 0, 1].item()) < 1.2
    assert float(packed.step[1, 0, 1].item()) < 1.2

    # Comparing valid_k=None against explicit all-True valid_k must be bit-identical.
    packed_vk, rc_vk, rs_vk = pack_u2max_and_residuals(bias, valid_k=torch.ones(n, dtype=torch.bool))
    assert torch.equal(packed.codes, packed_vk.codes)
    assert torch.equal(packed.hi, packed_vk.hi)
    assert torch.equal(packed.step, packed_vk.step)

    # Constant and all-masked groups stay finite with zero residual scales.
    const_bias = torch.full((h, n, n), -2.5, dtype=torch.bfloat16)
    vk_half = torch.arange(n) < 32
    p_c, rc_c, rs_c = pack_u2max_and_residuals(const_bias, valid_k=vk_half)
    assert torch.isfinite(unpack_u2max_bias(p_c)).all()
    assert float(p_c.hi[:, :n, 1].abs().max().item()) == 0.0
    assert float(rs_c.abs().max().item()) == 0.0


def test_pack_non_bool_and_fractional_valid_k():
    """Fractional float (0.5) and int (256) valid_k must follow boolean truthiness, not uint8 truncation."""
    g = torch.Generator().manual_seed(271)
    h, n = 2, 45
    bias = (torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16)
    vk_bool = torch.arange(n) < 35
    vk_bool[3] = False
    vk_float = torch.where(vk_bool, torch.full((n,), 0.5, dtype=torch.float32), torch.zeros((n,), dtype=torch.float32))
    vk_int = torch.where(vk_bool, torch.full((n,), 256, dtype=torch.int32), torch.zeros((n,), dtype=torch.int32))

    i4_ref = pack_int4_bias(bias, valid_k=vk_bool)
    u2_ref, rc_ref, rs_ref = pack_u2max_and_residuals(bias, valid_k=vk_bool)
    for vk in (vk_float, vk_int):
        i4_got = pack_int4_bias(bias, valid_k=vk)
        assert torch.equal(i4_got.codes, i4_ref.codes)
        assert torch.equal(i4_got.scale, i4_ref.scale)
        u2_got, rc_got, rs_got = pack_u2max_and_residuals(bias, valid_k=vk)
        assert torch.equal(u2_got.codes, u2_ref.codes)
        assert torch.equal(u2_got.hi, u2_ref.hi)
        assert torch.equal(u2_got.step, u2_ref.step)
        assert torch.equal(rc_got, rc_ref)
        assert torch.equal(rs_got, rs_ref)


def test_pack_fp16_scale_overflow_saturates_cleanly():
    """Extreme finite inputs (> 7 * 65504) saturate FP16 scales cleanly with zero inf/NaN on unpack."""
    h, n = 2, 32
    nt = math.ceil(n / 16)
    full_idx = torch.arange(nt * nt, dtype=torch.long)

    # INT4 base overflow: 5e5 / 7 > 65504 alongside 0.0 (which would become 0 * inf = NaN without clamp).
    bias_i4 = torch.zeros((h, n, n), dtype=torch.float32)
    bias_i4[:, :, 0] = 5e5
    bias_i4[:, :, 1] = -5e5
    pb_i4 = pack_int4_bias(bias_i4)
    assert torch.isfinite(pb_i4.scale).all()
    assert float(pb_i4.scale[:, :n, 0].max().item()) == 65504.0
    rec_i4 = unpack_int4_bias(pb_i4)
    assert torch.isfinite(rec_i4).all()
    assert torch.equal(rec_i4[:, :, 0], torch.full((h, n), 7.0 * 65504.0))
    assert torch.equal(rec_i4[:, :, 1], torch.full((h, n), -7.0 * 65504.0))
    assert torch.equal(rec_i4[:, :, 2:], torch.zeros((h, n, n - 2)))

    # u2_max residual overflow: [0, 3e6, 2.5e6] yields |rem| ~ 5e5 > 7 * 65504 alongside 0.0 entries.
    bias_u2 = torch.zeros((h, n, n), dtype=torch.float32)
    bias_u2[:, :, 1] = 3e6
    bias_u2[:, :, 2] = 2.5e6
    pb_u2, rc, rs = pack_u2max_and_residuals(bias_u2)
    assert torch.isfinite(pb_u2.hi).all()
    assert torch.isfinite(pb_u2.step).all()
    assert torch.isfinite(rs).all()
    sp = _build_sparse_tiles(rc, rs, full_idx, nt=nt)
    rec_u2 = unpack_u2max_bias(pb_u2, sp)
    assert torch.isfinite(rec_u2).all()


def test_packed_bias_attention_torch_d48_and_all_zero_u2max():
    """AF3 diffusion head width d=48 and all-zero u2_max bias match reference_attention exactly."""
    g = torch.Generator().manual_seed(348)
    b, h, n, d = 3, 4, 45, 48
    q = torch.randn((b, h, n, d), generator=g) * 0.4
    k = torch.randn((b, h, n, d), generator=g) * 0.4
    v = torch.randn((b, h, n, d), generator=g) * 0.4
    bias = (torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16)

    pb_i4 = pack_int4_bias(bias)
    pb_u2, rc, rs = pack_u2max_and_residuals(bias)
    nt = math.ceil(n / 16)
    sp = _build_sparse_tiles(rc, rs, torch.arange(0, nt * nt, 2, dtype=torch.long), nt=nt)
    for obj, dense in (
        (pb_i4, unpack_int4_bias(pb_i4)),
        (PackedBlockBias(pb_u2, sp), unpack_u2max_bias(pb_u2, sp)),
    ):
        want = reference_attention(q, k, v, bias=dense[None].expand(b, h, n, n), mask_mode="additive")
        got = packed_bias_attention(q, k, v, obj, mask_mode="additive", backend="torch")
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)

    zero_u2, _, _ = pack_u2max_and_residuals(torch.zeros((h, n, n), dtype=torch.bfloat16))
    want_zero = reference_attention(q, k, v, bias=torch.zeros((b, h, n, n)), mask_mode="additive")
    got_zero = packed_bias_attention(q, k, v, zero_u2, mask_mode="additive", backend="torch")
    assert torch.isfinite(got_zero).all()
    torch.testing.assert_close(got_zero, want_zero, atol=0.0, rtol=0.0)


# ------------------------------------------------------------------ CPU Attention Parity & Contract Tests


@pytest.mark.parametrize("n", [16, 45, 70])
def test_packed_bias_attention_torch_matches_reference(n):
    g = torch.Generator().manual_seed(300 + n)
    b, h, d = 3, 4, 32
    q = torch.randn((b, h, n, d), generator=g) * 0.4
    k = torch.randn((b, h, n, d), generator=g) * 0.4
    v = torch.randn((b, h, n, d), generator=g) * 0.4
    bias = (torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16)

    # Partial key mask, plus one batch entry with every key masked (additive -1e9 stays finite).
    key_mask = torch.arange(n)[None, :].expand(b, n) < (n - 3)
    key_mask = key_mask.clone()
    key_mask[2] = False

    pb_i4 = pack_int4_bias(bias)
    pb_u2, res_codes, res_scales = pack_u2max_and_residuals(bias)
    nt = math.ceil(n / 16)
    active_idx = torch.arange(0, nt * nt, 2, dtype=torch.long)
    sp_partial = _build_sparse_tiles(res_codes, res_scales, active_idx, nt=nt)
    sp_empty = _build_sparse_tiles(res_codes, res_scales, torch.empty((0,), dtype=torch.long), nt=nt)

    cases = [
        (pb_i4, unpack_int4_bias(pb_i4)),
        (pb_u2, unpack_u2max_bias(pb_u2)),
        (PackedBlockBias(pb_u2, sp_partial), unpack_u2max_bias(pb_u2, sp_partial)),
        (PackedBlockBias(pb_u2, sp_empty), unpack_u2max_bias(pb_u2)),
        (PackedBlockBias(pb_i4, sp_partial), unpack_int4_bias(pb_i4) + unpack_sparse_residual(sp_partial, n)),
    ]
    for packed_obj, dense_bias in cases:
        want = reference_attention(
            q, k, v, bias=dense_bias[None].expand(b, h, n, n), key_mask=key_mask, mask_mode="additive"
        )
        got = packed_bias_attention(q, k, v, packed_obj, key_mask=key_mask, mask_mode="additive", backend="torch")
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)

    # Strided out= destination and custom scale= work cleanly.
    out_buf = torch.empty((b, n, h, d), dtype=q.dtype).permute(0, 2, 1, 3)
    want_scaled = reference_attention(
        q, k, v, bias=unpack_int4_bias(pb_i4)[None].expand(b, h, n, n), scale=1.0, mask_mode="additive"
    )
    ret = packed_bias_attention(
        q, k, v, pb_i4, mask_mode="additive", scale=1.0, backend="torch", out=out_buf
    )
    assert ret.data_ptr() == out_buf.data_ptr()
    torch.testing.assert_close(out_buf, want_scaled, atol=0.0, rtol=0.0)


def test_packed_bias_attention_contracts_and_refusals():
    # mask_mode is required keyword-only (no default).
    param = inspect.signature(packed_bias_attention).parameters["mask_mode"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty

    b, h, n, d = 2, 2, 32, 16
    q = torch.randn((b, h, n, d), dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    bias = torch.randn((h, n, n), dtype=torch.bfloat16)
    pb_i4 = pack_int4_bias(bias)
    pb_u2, rc, rs = pack_u2max_and_residuals(bias)

    # Missing mask_mode raises TypeError.
    with pytest.raises(TypeError):
        packed_bias_attention(q, k, v, pb_i4)

    # Unsupported mask_mode raises NotImplementedError.
    for bad_mode in ("where", "invalid"):
        with pytest.raises(NotImplementedError):
            packed_bias_attention(q, k, v, pb_i4, mask_mode=bad_mode, backend="torch")

    # float32 forbids rows > 1 (ValueError).
    for bad_rows in (2, 3):
        with pytest.raises(ValueError, match="float32"):
            packed_bias_attention(q, k, v, pb_i4, mask_mode="additive", rows=bad_rows, backend="torch")

    # Unsupported rows values raise ValueError.
    for bad_rows in (0, 4, -1, True):
        with pytest.raises(ValueError):
            packed_bias_attention(
                q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
                pb_i4, mask_mode="additive", rows=bad_rows, backend="torch",
            )

    # Unsupported backend raises ValueError; unimplemented CuTe dispatch raises NotImplementedError cleanly.
    with pytest.raises(ValueError, match="backend"):
        packed_bias_attention(q, k, v, pb_i4, mask_mode="additive", backend="cuda")
    with pytest.raises(ValueError, match="backend"):
        pack_int4_bias(bias, backend="cuda")
    with pytest.raises(ValueError, match="backend"):
        pack_u2max_and_residuals(bias, backend="cuda")
    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        packed_bias_attention(q, k, v, pb_i4, mask_mode="additive", backend="cute")
    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        pack_int4_bias(bias, backend="cute")
    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        pack_u2max_and_residuals(bias, backend="cute")

    # backend="triton" on CPU fails clearly with RuntimeError (never silent fallback).
    with pytest.raises(RuntimeError):
        packed_bias_attention(q, k, v, pb_i4, mask_mode="additive", backend="triton")
    with pytest.raises(RuntimeError):
        pack_int4_bias(bias, backend="triton")
    with pytest.raises(RuntimeError):
        pack_u2max_and_residuals(bias, backend="triton")

    # Invalid row_start % 16 != 0 and non-tail row_stop % 16 != 0 fail clearly.
    n_pad = padded_size(n)
    nt = math.ceil(n / 16)
    oc = torch.zeros((h, n_pad, n_pad // 4), dtype=torch.uint8)
    ohi = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.bfloat16)
    ost = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="row_start"):
        pack_u2max_and_residual_rows(
            bias[:, 4:20, :], oc, ohi, ost,
            torch.empty((1 * nt, h, 16, 8), dtype=torch.uint8),
            torch.empty((1 * nt, h, 16), dtype=torch.float16),
            row_start=4,
        )
    with pytest.raises(ValueError, match="row_stop"):
        pack_u2max_and_residual_rows(
            bias[:, 0:20, :], oc, ohi, ost,
            torch.empty((2 * nt, h, 16, 8), dtype=torch.uint8),
            torch.empty((2 * nt, h, 16), dtype=torch.float16),
            row_start=0,
        )

    # Container shape / nt mismatch checks.
    bad_sp = _build_sparse_tiles(rc, rs, torch.tensor([0]), nt=nt)
    with pytest.raises(ValueError):
        PackedBlockBias(pack_u2max_and_residuals(torch.randn((h, 48, 48)))[0], bad_sp)
    with pytest.raises(ValueError):
        PackedInt4Bias(pb_i4.codes, pb_i4.scale[:, :, :0], n=n)
    with pytest.raises(ValueError):
        PackedU2MaxBias(pb_u2.codes, pb_u2.hi, pb_u2.step, n=n_pad + 1)


# ------------------------------------------------------------------ GPU / Triton Parity Tests


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize("n", [45, 128, 200])
@pytest.mark.parametrize("use_valid_k", [False, True])
def test_triton_packers_match_torch_reference(n, use_valid_k):
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(540 + n + int(use_valid_k))
    h = 16
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
    valid_k = (torch.arange(n, device=device) < (n - 7)) if use_valid_k else None

    # Whole-block and row-band INT4 packing parity.
    i4_ref = pack_int4_bias(bias, valid_k=valid_k, backend="torch")
    i4_tri = pack_int4_bias(bias, valid_k=valid_k, backend="triton")
    assert torch.equal(i4_tri.codes, i4_ref.codes)
    assert torch.equal(i4_tri.scale, i4_ref.scale)

    n_pad = padded_size(n)
    b_codes = torch.zeros((h, n_pad, n_pad // 2), dtype=torch.uint8, device=device)
    b_scale = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.float16, device=device)
    for r0 in range(0, n, 32):
        r1 = min(n, r0 + 32)
        pack_int4_bias_rows(bias[:, r0:r1, :], b_codes, b_scale, r0, valid_k=valid_k, backend="triton")
    assert torch.equal(b_codes, i4_ref.codes)
    assert torch.equal(b_scale, i4_ref.scale)

    # Whole-block and fused row-band u2_max + 16x16 INT4 residual packing parity.
    u2_ref, rc_ref, rs_ref = pack_u2max_and_residuals(bias, valid_k=valid_k, backend="torch")
    u2_tri, rc_tri, rs_tri = pack_u2max_and_residuals(bias, valid_k=valid_k, backend="triton")
    assert torch.equal(u2_tri.codes, u2_ref.codes)
    assert torch.equal(u2_tri.hi, u2_ref.hi)
    assert torch.equal(u2_tri.step, u2_ref.step)
    assert torch.equal(rc_tri, rc_ref)
    assert torch.equal(rs_tri, rs_ref)

    nt = math.ceil(n / 16)
    bu_codes = torch.zeros((h, n_pad, n_pad // 4), dtype=torch.uint8, device=device)
    bu_hi = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.bfloat16, device=device)
    bu_step = torch.zeros((h, n_pad, n_pad // 32), dtype=torch.bfloat16, device=device)
    bu_rc = torch.empty((nt * nt, h, 16, 8), dtype=torch.uint8, device=device)
    bu_rs = torch.empty((nt * nt, h, 16), dtype=torch.float16, device=device)
    for r0 in range(0, n, 64):
        r1 = min(n, r0 + 64)
        ti0 = r0 // 16
        n_rt = math.ceil((r1 - r0) / 16)
        pack_u2max_and_residual_rows(
            bias[:, r0:r1, :],
            bu_codes,
            bu_hi,
            bu_step,
            bu_rc[ti0 * nt : (ti0 + n_rt) * nt],
            bu_rs[ti0 * nt : (ti0 + n_rt) * nt],
            r0,
            valid_k=valid_k,
            backend="triton",
        )
    assert torch.equal(bu_codes, u2_ref.codes)
    assert torch.equal(bu_hi, u2_ref.hi)
    assert torch.equal(bu_step, u2_ref.step)
    assert torch.equal(bu_rc, rc_ref)
    assert torch.equal(bu_rs, rs_ref)


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize("n", [128, 200, 1024])
@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        pytest.param(torch.float32, 1, id="fp32-ieee-r1"),
        pytest.param(torch.bfloat16, 1, id="bf16-r1"),
        pytest.param(torch.bfloat16, 2, id="bf16-r2"),
        pytest.param(torch.bfloat16, 3, id="bf16-r3"),
    ],
)
def test_triton_packed_bias_attention_matches_torch_reference(n, dtype, rows):
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(640 + n + rows)
    b, h, d = 5, 16, 48
    n_valid = n - 15
    q = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    k = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    v = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
    seq_mask = torch.arange(n, device=device) < n_valid
    key_mask = seq_mask[None].expand(b, n).contiguous()

    pb_i4 = pack_int4_bias(bias, valid_k=seq_mask, backend="triton")
    pb_u2, res_codes, res_scales = pack_u2max_and_residuals(bias, valid_k=seq_mask, backend="triton")
    nt = math.ceil(n / 16)
    # Activate diagonal + near-diagonal 16x16 tiles so both active and skipped 64x64 blocks execute.
    coords = torch.arange(nt, device=device)
    near = (coords[:, None] - coords[None, :]).abs() <= 1
    active_idx = torch.nonzero(near.reshape(-1), as_tuple=False).squeeze(-1)
    sp = _build_sparse_tiles(res_codes, res_scales, active_idx, nt=nt)

    for variant in (pb_i4, pb_u2, PackedBlockBias(pb_u2, sp)):
        want = packed_bias_attention(
            q, k, v, variant, key_mask=key_mask, mask_mode="additive", rows=1, backend="torch"
        )
        got = packed_bias_attention(
            q, k, v, variant, key_mask=key_mask, mask_mode="additive", allow_tf32=False, rows=rows, backend="triton"
        )
        assert torch.isfinite(got).all()
        if dtype == torch.float32:
            torch.testing.assert_close(got[:, :, :n_valid], want[:, :, :n_valid], atol=5e-5, rtol=5e-5)
        else:
            diff = (got.float()[:, :, :n_valid] - want.float()[:, :, :n_valid]).abs()
            rel = float(diff.norm().item() / want.float()[:, :, :n_valid].norm().clamp_min(1e-12).item())
            mx = float(diff.max().item())
            assert rel < 0.015 and mx < 0.05


@pytest.mark.cuda
@needs_cuda_triton
def test_triton_packers_edge_cases_match_torch_reference():
    """Triton packers match PyTorch bit-for-bit on fractional/int valid_k, FP16 overflow, FP32, and corner rows."""
    device = torch.device("cuda")
    h, n = 4, 45
    g = torch.Generator(device="cpu").manual_seed(701)

    # 1. Non-bool / fractional valid_k (0.5 and 256 must both behave as True, 0 as False).
    bias_bf = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
    vk_bool = torch.arange(n, device=device) < 37
    vk_bool[5] = False
    vk_float = torch.where(vk_bool, torch.full((n,), 0.5, device=device), torch.zeros((n,), device=device))
    vk_int = torch.where(
        vk_bool, torch.full((n,), 256, dtype=torch.int32, device=device), torch.zeros((n,), dtype=torch.int32, device=device)
    )
    i4_bool = pack_int4_bias(bias_bf, valid_k=vk_bool, backend="torch")
    u2_bool, rc_bool, rs_bool = pack_u2max_and_residuals(bias_bf, valid_k=vk_bool, backend="torch")
    for vk in (vk_float, vk_int):
        i4_tri = pack_int4_bias(bias_bf, valid_k=vk, backend="triton")
        assert torch.equal(i4_tri.codes, i4_bool.codes)
        assert torch.equal(i4_tri.scale, i4_bool.scale)
        u2_tri, rc_tri, rs_tri = pack_u2max_and_residuals(bias_bf, valid_k=vk, backend="triton")
        assert torch.equal(u2_tri.codes, u2_bool.codes)
        assert torch.equal(u2_tri.hi, u2_bool.hi)
        assert torch.equal(u2_tri.step, u2_bool.step)
        assert torch.equal(rc_tri, rc_bool)
        assert torch.equal(rs_tri, rs_bool)

    # 2. FP16 scale overflow on INT4 base (5e5) and u2_max residual ([0, 3e6, 2.5e6]).
    ov_i4 = torch.zeros((h, 32, 32), dtype=torch.float32, device=device)
    ov_i4[:, :, 0] = 5e5
    ov_i4[:, :, 1] = -5e5
    i4_ov_ref = pack_int4_bias(ov_i4, backend="torch")
    i4_ov_tri = pack_int4_bias(ov_i4, backend="triton")
    assert torch.equal(i4_ov_tri.codes, i4_ov_ref.codes)
    assert torch.equal(i4_ov_tri.scale, i4_ov_ref.scale)
    assert torch.isfinite(unpack_int4_bias(i4_ov_tri)).all()

    ov_u2 = torch.zeros((h, 32, 32), dtype=torch.float32, device=device)
    ov_u2[:, :, 1] = 3e6
    ov_u2[:, :, 2] = 2.5e6
    u2_ov_ref, rc_ov_ref, rs_ov_ref = pack_u2max_and_residuals(ov_u2, backend="torch")
    u2_ov_tri, rc_ov_tri, rs_ov_tri = pack_u2max_and_residuals(ov_u2, backend="triton")
    assert torch.equal(u2_ov_tri.codes, u2_ov_ref.codes)
    assert torch.equal(u2_ov_tri.hi, u2_ov_ref.hi)
    assert torch.equal(u2_ov_tri.step, u2_ov_ref.step)
    assert torch.equal(rc_ov_tri, rc_ov_ref)
    assert torch.equal(rs_ov_tri, rs_ov_ref)
    assert torch.isfinite(rs_ov_tri).all()

    # 3. Float32 bias with zero row, constant row, underflow row, and all-negative tail group at N=45.
    corner = (torch.randn((h, n, n), generator=g) * 1.5).to(device=device, dtype=torch.float32)
    corner[:, 0, :] = 0.0
    corner[:, 1, :] = -2.25
    corner[:, 2, :] = 1e-12
    corner[:, 3:, 32:] = torch.linspace(-9.0, -5.0, n - 32, device=device)
    # Place an exact FP16 midpoint for /7 (1.66156005859375 / 7 = 0.23736572265625) to guard against
    # ATen CUDA scalar reciprocal drift between CPU torch, CUDA torch, and Triton.
    corner[0, 3, 0] = 1.66156005859375
    i4_c_cpu = pack_int4_bias(corner.cpu(), backend="torch")
    i4_c_ref = pack_int4_bias(corner, backend="torch")
    i4_c_tri = pack_int4_bias(corner, backend="triton")
    assert torch.equal(i4_c_ref.codes.cpu(), i4_c_cpu.codes)
    assert torch.equal(i4_c_ref.scale.cpu(), i4_c_cpu.scale)
    assert torch.equal(i4_c_tri.codes, i4_c_ref.codes)
    assert torch.equal(i4_c_tri.scale, i4_c_ref.scale)
    u2_c_cpu, rc_c_cpu, rs_c_cpu = pack_u2max_and_residuals(corner.cpu(), backend="torch")
    u2_c_ref, rc_c_ref, rs_c_ref = pack_u2max_and_residuals(corner, backend="torch")
    u2_c_tri, rc_c_tri, rs_c_tri = pack_u2max_and_residuals(corner, backend="triton")
    assert torch.equal(u2_c_ref.codes.cpu(), u2_c_cpu.codes)
    assert torch.equal(u2_c_ref.hi.cpu(), u2_c_cpu.hi)
    assert torch.equal(u2_c_ref.step.cpu(), u2_c_cpu.step)
    assert torch.equal(rc_c_ref.cpu(), rc_c_cpu)
    assert torch.equal(rs_c_ref.cpu(), rs_c_cpu)
    assert torch.equal(u2_c_tri.codes, u2_c_ref.codes)
    assert torch.equal(u2_c_tri.hi, u2_c_ref.hi)
    assert torch.equal(u2_c_tri.step, u2_c_ref.step)
    assert torch.equal(rc_c_tri, rc_c_ref)
    assert torch.equal(rs_c_tri, rs_c_ref)


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        pytest.param(torch.float32, 1, id="fp32-ieee-r1"),
        pytest.param(torch.bfloat16, 3, id="bf16-r3"),
    ],
)
def test_triton_packed_bias_attention_edge_cases(dtype, rows):
    """Triton attention on n < 64 with no mask, float mask, all-masked row, scale=1, strided out, and k_active=0."""
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(740 + rows)
    b, h, n, d = 4, 8, 45, 48
    q = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    k = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    v = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    bias = (torch.randn((h, n, n), generator=g) * 2.0).to(device=device, dtype=torch.bfloat16)

    pb_i4 = pack_int4_bias(bias, backend="triton")
    pb_u2, rc, rs = pack_u2max_and_residuals(bias, backend="triton")
    zero_u2, _, _ = pack_u2max_and_residuals(torch.zeros((h, n, n), dtype=torch.bfloat16, device=device), backend="triton")
    nt = math.ceil(n / 16)
    sp_partial = _build_sparse_tiles(rc, rs, torch.arange(0, nt * nt, 2, dtype=torch.long), nt=nt)
    sp_empty = _build_sparse_tiles(rc, rs, torch.empty((0,), dtype=torch.long), nt=nt)

    # Float key_mask with fractional truthy entries (0.5) and one completely masked batch entry (row 2).
    float_mask = torch.where(
        torch.arange(n, device=device)[None, :].expand(b, n) < (n - 5),
        torch.full((b, n), 0.5, dtype=torch.float32, device=device),
        torch.zeros((b, n), dtype=torch.float32, device=device),
    )
    float_mask[2] = 0.0

    def _assert_close(got: torch.Tensor, want: torch.Tensor) -> None:
        assert torch.isfinite(got).all()
        if dtype == torch.float32:
            torch.testing.assert_close(got, want, atol=5e-5, rtol=5e-5)
        else:
            diff = (got.float() - want.float()).abs()
            rel = float(diff.norm().item() / want.float().norm().clamp_min(1e-12).item())
            mx = float(diff.max().item())
            assert rel < 0.015 and mx < 0.05

    cases = [
        (pb_i4, None, None),
        (PackedBlockBias(pb_i4, sp_partial), float_mask, 1.0),
        (PackedBlockBias(pb_u2, sp_empty), float_mask, None),
        (zero_u2, None, 1.0),
    ]
    for obj, km, sc in cases:
        want = packed_bias_attention(q, k, v, obj, key_mask=km, mask_mode="additive", scale=sc, backend="torch")
        out_buf = torch.empty((b, n, h, d), dtype=dtype, device=device).permute(0, 2, 1, 3)
        ret = packed_bias_attention(
            q, k, v, obj, key_mask=km, mask_mode="additive", scale=sc, allow_tf32=False, rows=rows, backend="triton",
            out=out_buf,
        )
        assert ret.data_ptr() == out_buf.data_ptr()
        _assert_close(out_buf, want)
