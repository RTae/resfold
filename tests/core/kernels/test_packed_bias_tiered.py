"""Tests for tiered packed low-bit bias attention and head-masked sparse residuals."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch

from src.kernels.flash_attention import reference_attention
from src.kernels.packed_bias_attention import (
    BIAS_TIER_INT4,
    BIAS_TIER_U2_3D,
    BIAS_TIER_U2_ONLY,
    LocalBandResidual,
    PackedBlockBias,
    PackedInt4Bias,
    PackedTieredBias,
    PackedU2MaxBias,
    SparseResidualTiles,
    pack_int4_bias,
    pack_int4_local_band_rows,
    pack_u2max_and_residuals,
    packed_bias_attention,
    unpack_int4_bias,
    unpack_local_band_residual,
    unpack_sparse_residual,
    unpack_tiered_bias,
    unpack_u2max_bias,
)

_TRITON = importlib.util.find_spec("triton") is not None
needs_cuda_triton = pytest.mark.skipif(
    not (_TRITON and torch.cuda.is_available()),
    reason="needs CUDA and Triton",
)


def _has_cute_gpu() -> bool:
    return (
        torch.cuda.is_available()
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability()[0] >= 9
    )


needs_cuda_cute = pytest.mark.skipif(not _has_cute_gpu(), reason="requires SM90+ CUDA GPU with cutlass CuTe DSL")


def _extract_local_band(
    res_codes: torch.Tensor,
    res_scales: torch.Tensor,
    head_idx: list[int],
    *,
    nt: int,
    band_tiles: int,
    device: torch.device,
) -> LocalBandResidual:
    bw = 2 * band_tiles + 1
    idx = torch.tensor(head_idx, dtype=torch.long, device=res_codes.device)
    codes = torch.full((len(head_idx), nt, bw, 16, 8), 0x77, dtype=torch.uint8, device=device)
    scales = torch.zeros((len(head_idx), nt, bw, 16), dtype=torch.float16, device=device)
    tq_all = torch.arange(nt, dtype=torch.long, device=res_codes.device)
    for d_idx in range(bw):
        tk_all = tq_all + (d_idx - band_tiles)
        valid = (tk_all >= 0) & (tk_all < nt)
        if bool(valid.any()):
            tq_v = tq_all[valid]
            tids = tq_v * nt + tk_all[valid]
            codes[:, tq_v, d_idx] = res_codes.index_select(0, tids).index_select(1, idx).permute(1, 0, 2, 3).to(device)
            scales[:, tq_v, d_idx] = res_scales.index_select(0, tids).index_select(1, idx).permute(1, 0, 2).to(device)
    return LocalBandResidual(codes=codes, scales=scales, nt=nt, band_tiles=band_tiles)


def _sparse_tiles_subset(
    res_codes: torch.Tensor,
    res_scales: torch.Tensor,
    res_heads: list[int],
    active_ids: torch.Tensor,
    *,
    num_heads: int,
    nt: int,
    device: torch.device,
) -> SparseResidualTiles:
    slot_map = torch.full((nt, nt), -1, dtype=torch.int32)
    k_act = int(active_ids.numel())
    if k_act > 0:
        slot_map.view(-1)[active_ids] = torch.arange(k_act, dtype=torch.int32)
    n_blk = math.ceil(nt / 4)
    nt_pad = n_blk * 4
    active_2d = slot_map >= 0
    if nt_pad > nt:
        active_2d = torch.nn.functional.pad(active_2d, (0, nt_pad - nt, 0, nt_pad - nt), value=False)
    blk_has = active_2d.reshape(n_blk, 4, n_blk, 4).any(dim=(1, 3)).to(torch.uint8).contiguous()

    idx = torch.tensor(res_heads, dtype=torch.long, device=res_codes.device)
    codes_sub = res_codes.index_select(0, active_ids.to(res_codes.device)).index_select(1, idx).contiguous()
    scales_sub = res_scales.index_select(0, active_ids.to(res_scales.device)).index_select(1, idx).contiguous()
    slot_of = {h: i for i, h in enumerate(res_heads)}
    hmap = torch.tensor([slot_of.get(h, -1) for h in range(num_heads)], dtype=torch.int32, device=device)
    return SparseResidualTiles(
        codes=codes_sub.to(device),
        scales=scales_sub.to(device),
        slot_map=slot_map.to(device),
        blk_has_res=blk_has.to(device),
        k_active=k_act,
        nt=nt,
        head_to_res_slot=hmap,
    )


def _expected_tiered_matrix(
    i4_full,
    u2_full,
    res_codes: torch.Tensor,
    res_scales: torch.Tensor,
    active_ids: torch.Tensor,
    tiers: list[int],
    n: int,
) -> torch.Tensor:
    dense_i4 = unpack_int4_bias(i4_full)
    dense_u2 = unpack_u2max_bias(u2_full)
    sp_full = _sparse_tiles_subset(
        res_codes, res_scales, list(range(len(tiers))), active_ids,
        num_heads=len(tiers), nt=math.ceil(n / 16), device=dense_u2.device,
    )
    dense_res = unpack_sparse_residual(sp_full, n) if sp_full.k_active > 0 else torch.zeros_like(dense_u2)
    rows = []
    for h, tier in enumerate(tiers):
        if tier == BIAS_TIER_INT4:
            rows.append(dense_i4[h])
        elif tier == BIAS_TIER_U2_3D:
            rows.append(dense_u2[h] + dense_res[h])
        else:
            rows.append(dense_u2[h])
    return torch.stack(rows, dim=0)


def test_packed_tiered_bias_unpack_and_attention_reference():
    g = torch.Generator().manual_seed(2026)
    b, h, n, d = 2, 6, 45, 32
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16)
    i4_all = pack_int4_bias(bias)
    u2_all, rc, rs = pack_u2max_and_residuals(bias)

    # Shuffled tiers across heads (with INT4, u2+3D, and u2_only).
    tiers = [BIAS_TIER_U2_ONLY, BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY]
    i4_heads = [h_i for h_i, t in enumerate(tiers) if t == BIAS_TIER_INT4]
    u2_heads = [h_i for h_i, t in enumerate(tiers) if t != BIAS_TIER_INT4]
    res_heads = [h_i for h_i, t in enumerate(tiers) if t == BIAS_TIER_U2_3D]

    i4_sub = pack_int4_bias(bias[i4_heads])
    u2_sub, _, _ = pack_u2max_and_residuals(bias[u2_heads])
    i4_slot = {h_i: i for i, h_i in enumerate(i4_heads)}
    u2_slot = {h_i: i for i, h_i in enumerate(u2_heads)}
    head_tier = torch.tensor(tiers, dtype=torch.uint8)
    head_slot = torch.tensor(
        [i4_slot[h_i] if tiers[h_i] == BIAS_TIER_INT4 else u2_slot[h_i] for h_i in range(h)],
        dtype=torch.int32,
    )
    tiered = PackedTieredBias(u2_base=u2_sub, int4_base=i4_sub, head_tier=head_tier, head_slot=head_slot, n=n)

    nt = math.ceil(n / 16)
    active_ids = torch.tensor([0, 4, nt * nt - 1], dtype=torch.long)
    sp_res = _sparse_tiles_subset(rc, rs, res_heads, active_ids, num_heads=h, nt=nt, device=torch.device("cpu"))

    want_bias = _expected_tiered_matrix(i4_all, u2_all, rc, rs, active_ids, tiers, n)
    got_bias = unpack_tiered_bias(tiered, sp_res)
    assert torch.equal(got_bias, want_bias)

    # Also check pure-u2 and pure-int4 identity fast paths.
    pure_u2 = PackedTieredBias(
        u2_base=u2_all,
        int4_base=None,
        head_tier=torch.zeros(h, dtype=torch.uint8),
        head_slot=torch.arange(h, dtype=torch.int32),
        n=n,
    )
    assert pure_u2._u2_identity is True and pure_u2._i4_identity is False
    assert torch.equal(unpack_tiered_bias(pure_u2), unpack_u2max_bias(u2_all))

    pure_i4 = PackedTieredBias(
        u2_base=None,
        int4_base=i4_all,
        head_tier=torch.full((h,), BIAS_TIER_INT4, dtype=torch.uint8),
        head_slot=torch.arange(h, dtype=torch.int32),
        n=n,
    )
    assert pure_i4._i4_identity is True and pure_i4._u2_identity is False
    assert torch.equal(unpack_tiered_bias(pure_i4), unpack_int4_bias(i4_all))

    # PackedBlockBias + torch attention matches reference_attention.
    q = torch.randn((b, h, n, d), generator=g)
    k = torch.randn((b, h, n, d), generator=g)
    v = torch.randn((b, h, n, d), generator=g)
    mask = torch.arange(n)[None, :].expand(b, n) < (n - 3)
    got_attn = packed_bias_attention(
        q, k, v, PackedBlockBias(tiered, sp_res), key_mask=mask, mask_mode="additive", backend="torch",
    )
    want_attn = reference_attention(
        q, k, v, bias=want_bias[None].expand(b, h, n, n), key_mask=mask, mask_mode="additive",
    )
    assert torch.equal(got_attn, want_attn)


def test_packed_tiered_bias_validation_errors():
    b = torch.zeros((4, 16, 16), dtype=torch.bfloat16)
    i4 = pack_int4_bias(b[:2])
    u2, rc, rs = pack_u2max_and_residuals(b[2:])

    with pytest.raises(ValueError, match="head_tier counts"):
        PackedTieredBias(u2, i4, torch.tensor([0, 1, 2], dtype=torch.uint8), torch.tensor([0, 1, 0], dtype=torch.int32), 16)
    with pytest.raises(ValueError, match="must be in"):
        PackedTieredBias(u2, i4, torch.tensor([0, 1, 2, 3], dtype=torch.uint8), torch.zeros(4, dtype=torch.int32), 16)
    with pytest.raises(ValueError, match="must lie in"):
        PackedTieredBias(u2, i4, torch.tensor([0, 0, 2, 2], dtype=torch.uint8), torch.tensor([0, 5, 0, 1], dtype=torch.int32), 16)
    with pytest.raises(ValueError, match="head_to_res_slot"):
        SparseResidualTiles(
            codes=rc[:1, :1],
            scales=rs[:1, :1],
            slot_map=torch.zeros((1, 1), dtype=torch.int32),
            blk_has_res=torch.ones((1, 1), dtype=torch.uint8),
            k_active=1,
            nt=1,
            head_to_res_slot=torch.tensor([-2, 0, -1, -1], dtype=torch.int32),
        )


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        pytest.param(torch.float32, 1, id="fp32-ieee-r1"),
        pytest.param(torch.bfloat16, 2, id="bf16-r2"),
    ],
)
def test_triton_tiered_packed_bias_attention_parity(dtype, rows):
    device = torch.device("cuda")
    g = torch.Generator().manual_seed(404 + rows)
    b, h, n, d = 3, 8, 45, 48
    bias = (torch.randn((h, n, n), generator=g) * 2.0).to(device=device, dtype=torch.bfloat16)
    q = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    k = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    v = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    key_mask = (torch.arange(n, device=device)[None, :].expand(b, n) < (n - 4)).contiguous()

    # Mix all 3 tiers in non-sorted head order.
    tiers = [
        BIAS_TIER_U2_ONLY, BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY,
        BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY,
    ]
    i4_heads = [i for i, t in enumerate(tiers) if t == BIAS_TIER_INT4]
    u2_heads = [i for i, t in enumerate(tiers) if t != BIAS_TIER_INT4]
    res_heads = [i for i, t in enumerate(tiers) if t == BIAS_TIER_U2_3D]

    i4_sub = pack_int4_bias(bias[i4_heads], backend="triton")
    u2_sub, _, _ = pack_u2max_and_residuals(bias[u2_heads], backend="triton")
    _, rc_all, rs_all = pack_u2max_and_residuals(bias, backend="triton")
    nt = math.ceil(n / 16)
    active_ids = torch.tensor([0, 2, 4, nt * nt - 1], dtype=torch.long)
    sp_res = _sparse_tiles_subset(rc_all, rs_all, res_heads, active_ids, num_heads=h, nt=nt, device=device)

    i4_slot = {i: idx for idx, i in enumerate(i4_heads)}
    u2_slot = {i: idx for idx, i in enumerate(u2_heads)}
    head_tier = torch.tensor(tiers, dtype=torch.uint8, device=device)
    head_slot = torch.tensor(
        [i4_slot[i] if tiers[i] == BIAS_TIER_INT4 else u2_slot[i] for i in range(h)],
        dtype=torch.int32,
        device=device,
    )
    mixed = PackedTieredBias(u2_base=u2_sub, int4_base=i4_sub, head_tier=head_tier, head_slot=head_slot, n=n)

    u2_all, _, _ = pack_u2max_and_residuals(bias, backend="triton")
    i4_all = pack_int4_bias(bias, backend="triton")
    pure_u2 = PackedTieredBias(
        u2_all, None, torch.zeros(h, dtype=torch.uint8, device=device), torch.arange(h, dtype=torch.int32, device=device), n,
    )
    pure_i4 = PackedTieredBias(
        None, i4_all, torch.full((h,), BIAS_TIER_INT4, dtype=torch.uint8, device=device),
        torch.arange(h, dtype=torch.int32, device=device), n,
    )

    for obj in (
        PackedBlockBias(mixed, sp_res),
        PackedBlockBias(mixed, None),
        PackedBlockBias(pure_u2, sp_res),
        PackedBlockBias(pure_u2, None),
        PackedBlockBias(pure_i4, None),
    ):
        want = packed_bias_attention(q, k, v, obj, key_mask=key_mask, mask_mode="additive", backend="torch")
        got = packed_bias_attention(
            q, k, v, obj, key_mask=key_mask, mask_mode="additive", allow_tf32=False, rows=rows, backend="triton",
        )
        assert torch.isfinite(got).all()
        if dtype == torch.float32:
            torch.testing.assert_close(got, want, atol=5e-5, rtol=5e-5)
        else:
            diff = (got.float() - want.float()).abs()
            rel = float(diff.norm().item() / want.float().norm().clamp_min(1e-12).item())
            mx = float(diff.max().item())
            assert rel < 0.015 and mx < 0.05


def _pack_int4_with_local_band(
    bias: torch.Tensor,
    *,
    band_tiles: int = 1,
    backend: str = "torch",
) -> PackedInt4Bias:
    h, n, _ = bias.shape
    nt = math.ceil(n / 16)
    bw = 2 * band_tiles + 1
    raw = pack_int4_bias(bias, backend=backend)
    loc_c = torch.full((h, nt, bw, 16, 8), 0x77, dtype=torch.uint8, device=bias.device)
    loc_s = torch.zeros((h, nt, bw, 16), dtype=torch.float16, device=bias.device)
    pack_int4_local_band_rows(bias, raw.codes, raw.scale, 0, n, band_tiles, loc_c, loc_s)
    return PackedInt4Bias(
        raw.codes,
        raw.scale,
        n=n,
        local_res=LocalBandResidual(loc_c, loc_s, nt=nt, band_tiles=band_tiles),
    )


@pytest.mark.parametrize(("n", "band_tiles"), [(16, 1), (45, 1), (137, 2)])
def test_local_band_residual_unpack_and_anti_double_counting_cpu(n, band_tiles):
    g = torch.Generator().manual_seed(3000 + n + band_tiles)
    b, h, d = 2, 6, 32
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(torch.bfloat16)
    tiers = [
        BIAS_TIER_U2_ONLY, BIAS_TIER_INT4, BIAS_TIER_U2_3D,
        BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY,
    ]
    i4_heads = [i for i, t in enumerate(tiers) if t == BIAS_TIER_INT4]
    u2_heads = [i for i, t in enumerate(tiers) if t != BIAS_TIER_INT4]
    res_heads = [i for i, t in enumerate(tiers) if t == BIAS_TIER_U2_3D]
    nt = math.ceil(n / 16)

    i4_all = pack_int4_bias(bias)
    u2_all, rc_all, rs_all = pack_u2max_and_residuals(bias)
    loc_all = _extract_local_band(rc_all, rs_all, list(range(h)), nt=nt, band_tiles=band_tiles, device=torch.device("cpu"))
    dense_loc_all = unpack_local_band_residual(loc_all, n)

    # Validation checks on LocalBandResidual & PackedU2MaxBias.
    with pytest.raises(ValueError, match="codes shape"):
        LocalBandResidual(loc_all.codes, loc_all.scales, nt=nt + 1, band_tiles=band_tiles)
    with pytest.raises(ValueError, match="nt"):
        unpack_local_band_residual(loc_all, n + 16)
    with pytest.raises(ValueError, match="band_tiles"):
        LocalBandResidual(loc_all.codes, loc_all.scales, nt=nt, band_tiles=0)
    with pytest.raises(ValueError, match="local_res heads"):
        PackedU2MaxBias(
            u2_all.codes[:2], u2_all.hi[:2], u2_all.step[:2], n=n, local_res=loc_all,
        )

    i4_sub = pack_int4_bias(bias[i4_heads])
    u2_sub_raw, rc_u2, rs_u2 = pack_u2max_and_residuals(bias[u2_heads])
    loc_u2 = _extract_local_band(rc_u2, rs_u2, list(range(len(u2_heads))), nt=nt, band_tiles=band_tiles, device=torch.device("cpu"))
    u2_sub = PackedU2MaxBias(u2_sub_raw.codes, u2_sub_raw.hi, u2_sub_raw.step, n=n, local_res=loc_u2)
    assert u2_sub.nbytes == u2_sub_raw.nbytes + loc_u2.nbytes

    i4_slot = {hi: idx for idx, hi in enumerate(i4_heads)}
    u2_slot = {hi: idx for idx, hi in enumerate(u2_heads)}
    head_tier = torch.tensor(tiers, dtype=torch.uint8)
    head_slot = torch.tensor(
        [i4_slot[hi] if tiers[hi] == BIAS_TIER_INT4 else u2_slot[hi] for hi in range(h)],
        dtype=torch.int32,
    )
    tiered = PackedTieredBias(u2_base=u2_sub, int4_base=i4_sub, head_tier=head_tier, head_slot=head_slot, n=n)

    # Intentionally include BOTH diagonal overlapping tiles and off-band tiles inside sp_overlap.
    overlap_ids = torch.arange(0, nt * nt, 2, dtype=torch.long)
    sp_overlap = _sparse_tiles_subset(rc_all, rs_all, res_heads, overlap_ids, num_heads=h, nt=nt, device=torch.device("cpu"))

    t_idx = torch.arange(n) // 16
    local_mask = (t_idx[:, None] - t_idx[None, :]).abs() <= band_tiles
    dense_i4 = unpack_int4_bias(i4_all)
    dense_u2 = unpack_u2max_bias(u2_all)
    want_no_sp = torch.stack(
        [
            dense_i4[hi] if tiers[hi] == BIAS_TIER_INT4 else (dense_u2[hi] + dense_loc_all[hi])
            for hi in range(h)
        ],
        dim=0,
    )
    assert torch.equal(unpack_tiered_bias(tiered, None), want_no_sp)

    # Anti-double-counting: overlapping tiles must NOT add twice on U2+3D heads!
    off_only_ids = overlap_ids[((overlap_ids // nt) - (overlap_ids % nt)).abs() > band_tiles]
    if off_only_ids.numel() > 0:
        want_with_sp = _expected_tiered_matrix(i4_all, u2_all, rc_all, rs_all, off_only_ids, tiers, n)
        for hi, tier in enumerate(tiers):
            if tier != BIAS_TIER_INT4:
                want_with_sp[hi] = want_with_sp[hi] + dense_loc_all[hi]
    else:
        want_with_sp = want_no_sp
    got_with_sp = unpack_tiered_bias(tiered, sp_overlap)
    assert torch.equal(got_with_sp, want_with_sp)
    assert torch.equal(got_with_sp[:, local_mask], want_no_sp[:, local_mask])

    # Standalone PackedU2MaxBias + local_res + overlapping sparse_res also avoids double counting.
    u2_loc_only = PackedU2MaxBias(u2_all.codes, u2_all.hi, u2_all.step, n=n, local_res=loc_all)
    sp_all_h = _sparse_tiles_subset(rc_all, rs_all, list(range(h)), overlap_ids, num_heads=h, nt=nt, device=torch.device("cpu"))
    if off_only_ids.numel() > 0:
        sp_off_h = _sparse_tiles_subset(
            rc_all, rs_all, list(range(h)), off_only_ids, num_heads=h, nt=nt, device=torch.device("cpu"),
        )
    else:
        sp_off_h = SparseResidualTiles(
            codes=torch.zeros((1, h, 16, 8), dtype=torch.uint8),
            scales=torch.zeros((1, h, 16), dtype=torch.float16),
            slot_map=torch.full((nt, nt), -1, dtype=torch.int32),
            blk_has_res=torch.zeros((math.ceil(nt / 4), math.ceil(nt / 4)), dtype=torch.uint8),
            k_active=0,
            nt=nt,
        )
    assert torch.equal(unpack_u2max_bias(u2_loc_only, sp_all_h), unpack_u2max_bias(u2_loc_only, sp_off_h))

    q = torch.randn((b, h, n, d), generator=g)
    k = torch.randn((b, h, n, d), generator=g)
    v = torch.randn((b, h, n, d), generator=g)
    got_attn = packed_bias_attention(q, k, v, PackedBlockBias(tiered, sp_overlap), mask_mode="additive", backend="torch")
    want_attn = reference_attention(q, k, v, bias=want_with_sp[None].expand(b, h, n, n), mask_mode="additive")
    assert torch.equal(got_attn, want_attn)

    # PackedInt4Bias with LocalBandResidual + anti-double-counting + unified PackedTieredBias validation.
    i4_all_loc = _pack_int4_with_local_band(bias, band_tiles=band_tiles)
    assert i4_all_loc.local_res is not None
    assert i4_all_loc.nbytes == i4_all.nbytes + i4_all_loc.local_res.nbytes
    with pytest.raises(ValueError, match="local_res heads"):
        PackedInt4Bias(i4_all.codes[:2], i4_all.scale[:2], n=n, local_res=i4_all_loc.local_res)
    assert torch.equal(
        unpack_int4_bias(i4_all_loc),
        dense_i4 + unpack_local_band_residual(i4_all_loc.local_res, n),
    )
    if off_only_ids.numel() > 0:
        got_i4_sp = packed_bias_attention(q, k, v, PackedBlockBias(i4_all_loc, sp_all_h), mask_mode="additive", backend="torch")
        want_i4_sp = packed_bias_attention(q, k, v, PackedBlockBias(i4_all_loc, sp_off_h), mask_mode="additive", backend="torch")
        assert torch.equal(got_i4_sp, want_i4_sp)

    i4_sub_loc = _pack_int4_with_local_band(bias[i4_heads], band_tiles=band_tiles)
    assert i4_sub_loc.local_res is not None
    with pytest.raises(ValueError, match="unified PackedTieredBias.local_res"):
        PackedTieredBias(u2_base=u2_sub_raw, int4_base=i4_sub_loc, head_tier=head_tier, head_slot=head_slot, n=n)

    all_loc_c = torch.empty((h, nt, 2 * band_tiles + 1, 16, 8), dtype=torch.uint8)
    all_loc_s = torch.empty((h, nt, 2 * band_tiles + 1, 16), dtype=torch.float16)
    all_loc_c[i4_heads] = i4_sub_loc.local_res.codes
    all_loc_s[i4_heads] = i4_sub_loc.local_res.scales
    all_loc_c[u2_heads] = loc_u2.codes
    all_loc_s[u2_heads] = loc_u2.scales
    unified_loc = LocalBandResidual(all_loc_c, all_loc_s, nt=nt, band_tiles=band_tiles)
    with pytest.raises(ValueError, match="cannot combine unified local_res"):
        PackedTieredBias(u2_base=u2_sub, int4_base=i4_sub, head_tier=head_tier, head_slot=head_slot, n=n, local_res=unified_loc)

    tiered_unified = PackedTieredBias(
        u2_base=u2_sub_raw, int4_base=i4_sub, head_tier=head_tier, head_slot=head_slot, n=n, local_res=unified_loc,
    )
    assert tiered_unified.nbytes == u2_sub_raw.nbytes + i4_sub.nbytes + head_tier.nbytes + head_slot.nbytes + unified_loc.nbytes
    if off_only_ids.numel() > 0:
        want_unified = _expected_tiered_matrix(i4_all, u2_all, rc_all, rs_all, off_only_ids, tiers, n)
    else:
        want_unified = torch.stack(
            [dense_i4[hi] if tiers[hi] == BIAS_TIER_INT4 else dense_u2[hi] for hi in range(h)],
            dim=0,
        )
    want_unified = want_unified + unpack_local_band_residual(unified_loc, n)
    assert torch.equal(unpack_tiered_bias(tiered_unified, sp_overlap), want_unified)
    got_uni_attn = packed_bias_attention(
        q, k, v, PackedBlockBias(tiered_unified, sp_overlap), mask_mode="additive", backend="torch",
    )
    want_uni_attn = reference_attention(q, k, v, bias=want_unified[None].expand(b, h, n, n), mask_mode="additive")
    assert torch.equal(got_uni_attn, want_uni_attn)


def _local_band_parity_blocks(
    bias: torch.Tensor,
    tiers: list[int],
    n: int,
    *,
    backend: str,
) -> tuple[PackedBlockBias, ...]:
    h = len(tiers)
    nt = math.ceil(n / 16)
    device = bias.device
    i4_heads = [i for i, t in enumerate(tiers) if t == BIAS_TIER_INT4]
    u2_heads = [i for i, t in enumerate(tiers) if t != BIAS_TIER_INT4]
    res_heads = [i for i, t in enumerate(tiers) if t == BIAS_TIER_U2_3D]

    i4_sub = pack_int4_bias(bias[i4_heads], backend=backend)
    i4_all_loc = _pack_int4_with_local_band(bias, band_tiles=1, backend=backend)
    i4_sub_loc = _pack_int4_with_local_band(bias[i4_heads], band_tiles=1, backend=backend)
    assert i4_sub_loc.local_res is not None

    u2_raw, rc_all, rs_all = pack_u2max_and_residuals(bias, backend=backend)
    loc_all = _extract_local_band(rc_all, rs_all, list(range(h)), nt=nt, band_tiles=1, device=device)
    loc_u2 = _extract_local_band(rc_all, rs_all, u2_heads, nt=nt, band_tiles=1, device=device)
    u2_sub_raw, _, _ = pack_u2max_and_residuals(bias[u2_heads], backend=backend)
    u2_sub = PackedU2MaxBias(u2_sub_raw.codes, u2_sub_raw.hi, u2_sub_raw.step, n=n, local_res=loc_u2)
    u2_all = PackedU2MaxBias(u2_raw.codes, u2_raw.hi, u2_raw.step, n=n, local_res=loc_all)

    all_loc_c = torch.empty((h, nt, 3, 16, 8), dtype=torch.uint8, device=device)
    all_loc_s = torch.empty((h, nt, 3, 16), dtype=torch.float16, device=device)
    all_loc_c[i4_heads] = i4_sub_loc.local_res.codes
    all_loc_s[i4_heads] = i4_sub_loc.local_res.scales
    all_loc_c[u2_heads] = loc_u2.codes
    all_loc_s[u2_heads] = loc_u2.scales
    unified_loc = LocalBandResidual(all_loc_c, all_loc_s, nt=nt, band_tiles=1)

    i4_slot = {i: idx for idx, i in enumerate(i4_heads)}
    u2_slot = {i: idx for idx, i in enumerate(u2_heads)}
    head_tier = torch.tensor(tiers, dtype=torch.uint8, device=device)
    head_slot = torch.tensor(
        [i4_slot[i] if tiers[i] == BIAS_TIER_INT4 else u2_slot[i] for i in range(h)],
        dtype=torch.int32,
        device=device,
    )
    mixed_legacy = PackedTieredBias(u2_base=u2_sub, int4_base=i4_sub, head_tier=head_tier, head_slot=head_slot, n=n)
    mixed_unified = PackedTieredBias(
        u2_base=u2_sub_raw, int4_base=i4_sub, head_tier=head_tier, head_slot=head_slot, n=n, local_res=unified_loc,
    )
    # Intentionally include diagonal + seam + off-band tiles to prove zero double counting on GPU kernels.
    overlap_ids = torch.tensor([0, 1, nt + 1, nt * nt - 1], dtype=torch.long)
    sp_res = _sparse_tiles_subset(rc_all, rs_all, res_heads, overlap_ids, num_heads=h, nt=nt, device=device)
    sp_u2 = _sparse_tiles_subset(rc_all, rs_all, list(range(h)), overlap_ids, num_heads=h, nt=nt, device=device)
    return (
        PackedBlockBias(mixed_legacy, None),
        PackedBlockBias(mixed_legacy, sp_res),
        PackedBlockBias(mixed_unified, None),
        PackedBlockBias(mixed_unified, sp_res),
        PackedBlockBias(i4_all_loc, None),
        PackedBlockBias(i4_all_loc, sp_u2),
        PackedBlockBias(u2_all, None),
        PackedBlockBias(u2_all, sp_u2),
    )


@pytest.mark.cuda
@needs_cuda_triton
@pytest.mark.parametrize("n", [45, 137])
@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        pytest.param(torch.float32, 1, id="fp32-ieee-r1"),
        pytest.param(torch.bfloat16, 2, id="bf16-r2"),
    ],
)
def test_triton_local_band_residual_parity(n, dtype, rows):
    device = torch.device("cuda")
    g = torch.Generator().manual_seed(4100 + n + rows)
    b, h, d = 2, 8, 48
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
    q = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    k = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    v = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    key_mask = (torch.arange(n, device=device)[None, :].expand(b, n) < (n - 3)).contiguous()

    tiers = [
        BIAS_TIER_U2_ONLY, BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY,
        BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY,
    ]
    for obj in _local_band_parity_blocks(bias, tiers, n, backend="triton"):
        want = packed_bias_attention(q, k, v, obj, key_mask=key_mask, mask_mode="additive", backend="torch")
        got = packed_bias_attention(
            q, k, v, obj, key_mask=key_mask, mask_mode="additive", allow_tf32=False, rows=rows, backend="triton",
        )
        assert torch.isfinite(got).all()
        if dtype == torch.float32:
            torch.testing.assert_close(got, want, atol=5e-5, rtol=5e-5)
        else:
            diff = (got.float() - want.float()).abs()
            rel = float(diff.norm().item() / want.float().norm().clamp_min(1e-12).item())
            mx = float(diff.max().item())
            assert rel < 0.015 and mx < 0.05


@pytest.mark.cuda
@needs_cuda_cute
@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        pytest.param(torch.float32, 1, id="fp32-ieee-r1"),
        pytest.param(torch.bfloat16, 2, id="bf16-r2"),
    ],
)
def test_cute_local_band_residual_parity(dtype, rows):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(4200 + rows)
    b, h, n, d = 2, 8, 137, 48
    bias = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
    q = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    k = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    v = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=dtype)
    key_mask = (torch.arange(n, device=device)[None, :].expand(b, n) < (n - 5)).contiguous()

    tiers = [
        BIAS_TIER_U2_ONLY, BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY,
        BIAS_TIER_INT4, BIAS_TIER_U2_3D, BIAS_TIER_U2_3D, BIAS_TIER_U2_ONLY,
    ]
    for obj in _local_band_parity_blocks(bias, tiers, n, backend="cute"):
        want = packed_bias_attention(q, k, v, obj, key_mask=key_mask, mask_mode="additive", backend="torch")
        got = packed_bias_attention(
            q, k, v, obj, key_mask=key_mask, mask_mode="additive", allow_tf32=False, rows=rows, backend="cute",
        )
        assert torch.isfinite(got).all()
        if dtype == torch.float32:
            torch.testing.assert_close(got, want, atol=5e-5, rtol=5e-5)
        else:
            diff = (got.float() - want.float()).abs()
            rel = float(diff.norm().item() / want.float().norm().clamp_min(1e-12).item())
            mx = float(diff.max().item())
            assert rel < 0.015 and mx < 0.05
