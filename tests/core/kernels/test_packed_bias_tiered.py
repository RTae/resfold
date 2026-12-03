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
    PackedBlockBias,
    PackedTieredBias,
    SparseResidualTiles,
    pack_int4_bias,
    pack_u2max_and_residuals,
    packed_bias_attention,
    unpack_int4_bias,
    unpack_sparse_residual,
    unpack_tiered_bias,
    unpack_u2max_bias,
)

_TRITON = importlib.util.find_spec("triton") is not None
needs_cuda_triton = pytest.mark.skipif(
    not (_TRITON and torch.cuda.is_available()),
    reason="needs CUDA and Triton",
)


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
