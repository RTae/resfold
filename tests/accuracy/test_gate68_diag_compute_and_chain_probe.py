"""CPU unit tests for Gate 68 (Diagonal-Excised O(N^3) Compute & Closed-Loop Chain-Block Control)."""

from __future__ import annotations

import pytest
import torch

from benchmarks.accuracy import gate68_diag_compute_and_chain_probe as g68
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _fp32_attn
from benchmarks.accuracy.gate67_geodec_discovery_probe import quantize_any_pair_arm_chunked
from tests.accuracy.test_gate66_channel_rotation_z_probe import _make_synthetic_block


@pytest.mark.parametrize("w", [0, 1, 4])
def test_diag_excised_trimul_exact_identity_and_spike_suppression(w: int) -> None:
    gen = torch.Generator().manual_seed(17 + w)
    c, r, n_v = 8, 6, 20
    row_pos = torch.linspace(0, n_v - 1, steps=r).long()
    l_t = torch.randn((c, r, n_v), generator=gen, dtype=torch.float32) * 0.4
    r_t = torch.randn((c, n_v, n_v), generator=gen, dtype=torch.float32) * 0.4
    # Inject a 40x Dirac spike on the self-diagonal k == i and k == j.
    idx = torch.arange(n_v)
    r_t[:, idx, idx] = 25.0
    for ri, rp in enumerate(row_pos.tolist()):
        l_t[:, ri, rp] = 25.0

    ref = torch.bmm(l_t, r_t.transpose(1, 2))
    # Exact algebraic decomposition must reproduce ref to float32 precision.
    exact_dec = g68.diag_excised_trimul_contraction(l_t, r_t, row_pos, width=w, fmt="exact")
    assert float((exact_dec - ref).abs().max().item()) < 1e-3

    # Diagonal excision must dramatically beat unexcised perrow_int8 when diagonal spikes dominate.
    raw_i8 = g68.diag_excised_trimul_contraction(l_t, r_t, row_pos, width=None, fmt="perrow_int8")
    exc_i8 = g68.diag_excised_trimul_contraction(l_t, r_t, row_pos, width=w, fmt="perrow_int8")
    err_raw = g68._rel_rmse(raw_i8, ref)
    err_exc = g68._rel_rmse(exc_i8, ref)
    assert err_exc < 0.25 * err_raw

    anat = g68.trimul_operand_diag_anatomy(r_t, widths=(0, 1, 4))
    assert anat["spike_d0_over_far"] > 20.0
    assert anat["kurtosis"]["excised_w0"] * 5.0 < anat["kurtosis"]["raw"]


@pytest.mark.parametrize("outgoing", [True, False])
def test_evaluate_trimul_diag_excised_end_to_end(outgoing: bool) -> None:
    blk = _make_synthetic_block(c=128, s_dim=32, seed=5)
    n = 20
    gen = torch.Generator().manual_seed(31 + int(outgoing))
    act = (torch.randn((n, n, 128), generator=gen) * 0.5).to(torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.float32)
    act_de = quantize_any_pair_arm_chunked(act, "de0_t16_i4_i4lo", valid_mask=(pair_mask > 0.5), out_dtype=act.dtype)
    chain_cats = torch.zeros((n, n), dtype=torch.int8)
    chain_cats[:10, 10:] = 1
    chain_cats[10:, :10] = 2

    tw = blk.pair.triangle_multiplication_outgoing if outgoing else blk.pair.triangle_multiplication_incoming
    res = g68.evaluate_trimul_diag_excised(
        act, pair_mask, tw, outgoing=outgoing, fast_variance=False,
        act_de4b4b=act_de, chain_cats_2d=chain_cats, widths=(0, 4), sample_rows=6, c_chunk=16, seed=1,
    )
    assert res["outgoing"] is outgoing
    assert "perrow_int8_w0" in res["arms"]
    assert "r64_perrow_int8" in res["arms"]
    assert "de4b4b_z__perrow_int8_w4" in res["arms"]
    assert abs(sum(res["chain_operand_energy"].values()) - 1.0) < 1e-2


@pytest.mark.parametrize("w", [0, 1, 4])
def test_diag_excised_triattn_lse_exact_identity(w: int) -> None:
    gen = torch.Generator().manual_seed(71 + w)
    r_cnt, h, n_v, d = 4, 4, 19, 32
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt).long()
    q = torch.randn((r_cnt, h, n_v, d), generator=gen)
    k = torch.randn((r_cnt, h, n_v, d), generator=gen)
    v = torch.randn((r_cnt, h, n_v, d), generator=gen)
    b = torch.randn((h, n_v, n_v), generator=gen)
    km = torch.ones((r_cnt, n_v), dtype=torch.bool)
    km[0, -2:] = False

    ref = _fp32_attn(q, k, v, b, km, mask_mode="where")
    out = g68.diag_excised_triattn_lse(q, k, v, b, q, k, v, b, row_pos, width=w, key_mask_sub=km)
    assert float((out - ref).abs().max().item()) < 1e-5


@pytest.mark.parametrize("transpose", [False, True])
def test_evaluate_triattn_diag_excised_and_fullz_lse_end_to_end(transpose: bool) -> None:
    blk = _make_synthetic_block(c=128, s_dim=32, seed=9)
    n = 18
    gen = torch.Generator().manual_seed(43 + int(transpose))
    act = (torch.randn((n, n, 128), generator=gen) * 0.5).to(torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.float32)
    act_de = quantize_any_pair_arm_chunked(act, "de0_t16_i4_i4lo", valid_mask=(pair_mask > 0.5), out_dtype=act.dtype)
    chain_cats = torch.zeros((n, n), dtype=torch.int8)
    chain_cats[:9, 9:] = 1
    chain_cats[9:, :9] = 2

    ta_w = blk.pair.triangle_attention_ending if transpose else blk.pair.triangle_attention_starting
    res = g68.evaluate_triattn_diag_excised_and_fullz_lse(
        act, pair_mask, ta_w, transpose=transpose, fast_variance=False,
        bias_from_untransposed=False, key_mask_swapped=False, mask_mode="where",
        act_de4b4b=act_de, chain_cats_2d=chain_cats, widths=(0, 4), sample_rows=6, seed=1,
    )
    assert res["transpose"] is transpose
    assert "qkv_fp8_w4" in res["arms"]
    assert "fullz_lse_qkv_fp8__bias_top__k15" in res["arms"]
    assert "de4b4b_z__lse_fp8__bias_top__k15" in res["arms"]
    assert abs(sum(res["chain_softmax_mass"].values()) - 1.0) < 1e-2


def test_chain_flop_breakdown_closed_loop_tiers_and_frozen_mask() -> None:
    # 4 equal chains of length 10: pairs (0,1) and (2,3) touch, all other cross-chain pairs are distant.
    asym = torch.cat([torch.full((10,), c, dtype=torch.long) for c in range(4)])
    c_idx, c_len = g68.build_chain_info(asym)
    assert c_len == [10, 10, 10, 10]

    contact = torch.eye(40)
    contact[0, 10] = contact[10, 0] = 0.8  # chain 0 <-> 1 active
    contact[20, 30] = contact[30, 20] = 0.6  # chain 2 <-> 3 active
    c_max = g68.chain_contact_matrix(contact, c_idx)
    blk_cat, tok_cat = g68.classify_chain_blocks(c_max, c_idx, 40, p_thr=0.10)
    fb = g68.chain_flop_breakdown(c_len, blk_cat)

    # 4 intra blocks (25%), 4 active inter blocks (25%), 8 distant inter blocks (50%)
    assert fb["block_counts"] == {"intra": 4, "active_inter": 4, "distant_inter": 8}
    assert fb["n2_area_frac"] == {"intra": 0.25, "active_inter": 0.25, "distant_inter": 0.5}
    assert fb["n3_flop_frac"]["pure_intra_ccc"] == 0.0625  # 4/64
    assert fb["n3_flop_frac"]["output_distant_inter"] == 0.5
    # Only (0,1)^3 and (2,3)^3 triangles have zero distant edges: 2 * 8 = 16 of 64 -> 48/64 = 0.75 have >=1 distant edge!
    assert fb["n3_flop_frac"]["any_distant_edge_triangle"] == 0.75
    assert tok_cat.shape == (40, 40)

    # Closed-loop tier selection (zero hardcoded pass indices)
    deltas = torch.tensor([[0.04, 0.20], [0.07, 0.06]], dtype=torch.float32)
    prev_d = torch.tensor([[0.08, 0.35], [0.12, 0.065]], dtype=torch.float32)
    tiers = g68._choose_closed_loop_tiers(deltas, prev_d)
    assert int(tiers[0, 0]) == 2  # <= 0.05 -> 4b+4b polish
    assert int(tiers[0, 1]) == 0  # > 0.10 -> 4b_0lo coarse
    assert int(tiers[1, 0]) == 1  # (0.05, 0.10] and shrinking (0.07/0.12=0.58) -> fp8_0lo
    assert int(tiers[1, 1]) == 2  # plateau (0.06/0.065=0.92 > 0.85, <0.08) -> 4b+4b polish

    # Frozen token mask expansion
    v_idx = torch.arange(40)
    f_blk = torch.zeros((4, 4), dtype=torch.bool)
    f_blk[0, 0] = True
    f_blk[0, 2] = True
    f_tok = g68._build_frozen_token_mask(44, v_idx, c_idx, f_blk, torch.device("cpu"))
    assert int(f_tok.sum().item()) == 200
    assert bool(f_tok[0, 0]) and bool(f_tok[5, 25]) and not bool(f_tok[0, 15]) and not bool(f_tok[42, 42])

    # Closed-loop grid quantization preserves shape and finite values
    z_grid = torch.randn((44, 44, 128), dtype=torch.bfloat16)
    z_out = g68._apply_closed_loop_precision_to_grid(z_grid, v_idx, c_idx, torch.tensor([[2, 0, 1, 2], [0, 2, 1, 1], [1, 1, 2, 0], [2, 1, 0, 2]], dtype=torch.int8))
    assert z_out.shape == z_grid.shape
    assert torch.isfinite(z_out).all()
