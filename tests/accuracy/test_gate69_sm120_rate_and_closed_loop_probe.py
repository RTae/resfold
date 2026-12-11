"""CPU unit tests for Gate 69 (SM120 rate math, TriAttn FP8 quantizers, fixed delta-skip, role-aware tiers)."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate69_sm120_rate_and_closed_loop_probe as g69
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import quant_mxfp8
from benchmarks.accuracy.gate66_channel_rotation_z_probe import apply_channel_rotation, randomized_hadamard
from benchmarks.accuracy.gate68_diag_compute_and_chain_probe import _apply_closed_loop_precision_to_grid
from src.ops.weights import TriangleAttentionWeights
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu


def test_compute_ops_per_sm_per_clock_matches_h100_reference():
    # Exact check: 2 * 8192^3 = 1.0995116e12 ops; if 132 SMs @ 1000 MHz finish in 2.3627 ms -> ~3525 ops/SM/clk.
    m = n = k = 8192
    sm_count = 132
    clk_mhz = 1000.0
    target_ops_per_sm_clk = 3525.0
    ms = (2.0 * m * n * k) / (target_ops_per_sm_clk * sm_count * clk_mhz * 1e6) * 1e3
    res = g69.compute_ops_per_sm_per_clock(m, n, k, ms, sm_count, clk_mhz)
    assert abs(res["ops_per_sm_per_clock_proxy"] - target_ops_per_sm_clk) < 1.0
    assert res["tops"] > 400.0
    assert g69.compute_ops_per_sm_per_clock(m, n, k, ms, sm_count, None)["ops_per_sm_per_clock_proxy"] is None


def test_fp8_fp32scale_preserves_exact_peak_and_subnormal_tail_vs_mxfp8():
    torch.manual_seed(0)
    # Peak at 1.05 * 448 maps cleanly to E4M3 448 under exact FP32 scale, while UE8M0 rounds scale up to 2.0
    # and loses exact peak representation (and shifts dynamic range down by 1 bit).
    x = torch.randn(8, 32)
    x = x / x.abs().amax(dim=-1, keepdim=True) * (1.05 * 448.0)
    y_fp32s = g69.quant_fp8_fp32scale_last(x)
    y_mx = quant_mxfp8(x, 32)
    peak_err_fp32s = (y_fp32s.abs().amax(dim=-1) - x.abs().amax(dim=-1)).abs().max().item()
    peak_err_mx = (y_mx.abs().amax(dim=-1) - x.abs().amax(dim=-1)).abs().max().item()
    assert peak_err_fp32s < 1e-4
    assert peak_err_mx > 1.0
    assert (y_fp32s - x).norm() / x.norm() < 0.04
    assert torch.all(g69.quant_fp8_fp32scale_last(torch.zeros(2, 32)) == 0.0)


def test_quant_fp8_tile_token_handles_unaligned_tail_and_zeros():
    torch.manual_seed(1)
    x = torch.randn(2, 4, 70, 32)  # 70 is not a multiple of 64
    y = g69.quant_fp8_tile_token(x, tile_k=64, exact_scale=True)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    rel = (y - x).norm() / x.norm()
    assert rel < 0.08
    z = g69.quant_fp8_tile_token(torch.zeros(1, 2, 17, 32), tile_k=64)
    assert torch.all(z == 0.0)


def test_evaluate_triattn_fp8_rescue_on_synthetic_spiked_grid():
    torch.manual_seed(7)
    n, c, h, d = 40, 32, 4, 16
    act = torch.randn(n, n, c) * 0.2
    idx = torch.arange(n)
    act[idx, idx] += 6.0  # strong diagonal Dirac spike
    pair_mask = torch.ones(n, n)
    pair_mask[36:, :] = 0.0
    pair_mask[:, 36:] = 0.0
    w = TriangleAttentionWeights(
        norm_scale=torch.ones(c),
        norm_offset=torch.zeros(c),
        q=torch.randn(c, h * d) * 0.1,
        k=torch.randn(c, h * d) * 0.1,
        v=torch.randn(c, h * d) * 0.1,
        pair_bias=torch.randn(c, h) * 0.1,
        gate=torch.randn(c, h * d) * 0.1,
        output=torch.randn(h * d, c) * 0.1,
        num_heads=h,
    )
    res = g69.evaluate_triattn_fp8_rescue(
        act,
        pair_mask,
        w,
        transpose=False,
        fast_variance=False,
        bias_from_untransposed=False,
        key_mask_swapped=False,
        mask_mode="af3",
        widths=(0, 4),
        sample_rows=8,
        seed=1,
    )
    assert res["n_valid"] == 36
    for expected in (
        "qkv_int8_w4_ctrl",
        "qk_fp8s_r32_w4",
        "qkv_fp8s_r32qk_w4",
        "qkv_fp8s_r32qkv_w4",
        "qkv_fp8_tile64_w4",
        "qkv_fp8_r32qk_tile64_w4",
        "qkv_fp8_r32qkv_tile64_w4",
    ):
        assert expected in res["arms"]
        assert res["arms"][expected]["worst_ratio"] >= 0.0

    # Verify R_32 value-rotation round-trip is exact without quantization.
    r32 = randomized_hadamard(d, seed=0, device=act.device)
    v_test = torch.randn(2, h, 16, d)
    v_rt = apply_channel_rotation(apply_channel_rotation(v_test, r32, inverse=False), r32, inverse=True)
    assert (v_rt - v_test).abs().max().item() < 1e-5


def test_choose_role_aware_tiers_protects_active_inter_and_keeps_distant_zero_host():
    # 3 chains: (0,0),(1,1),(2,2) intra (0); (0,1),(1,0) active_inter (1); rest distant_inter (2).
    blk_cat = torch.tensor(
        [
            [0, 1, 2],
            [1, 0, 2],
            [2, 2, 0],
        ],
        dtype=torch.int8,
    )
    deltas = torch.tensor(
        [
            [0.04, 0.12, 0.15],
            [0.07, 0.06, 0.03],
            [0.15, 0.03, 0.12],
        ]
    )
    tiers = g69.choose_role_aware_tiers(deltas, prev_deltas=None, blk_cat=blk_cat)
    # Intra: 0.04 -> polish (2), 0.06 -> fp8 (1), 0.12 -> 4b (0)
    assert int(tiers[0, 0]) == 2
    assert int(tiers[1, 1]) == 1
    assert int(tiers[2, 2]) == 0
    # Active inter: 0.12 -> fp8 (1, never 4b_0lo!), 0.07 -> polish (2)
    assert int(tiers[0, 1]) == 1
    assert int(tiers[1, 0]) == 2
    # Distant inter: 0.15 -> 4b (0), 0.03 -> fp8 (1, still 0-host, never polish 2)
    assert int(tiers[0, 2]) == 0
    assert int(tiers[1, 2]) == 1


def test_apply_fixed_delta_skip_stack_preserves_basis_during_blocks_and_restores_only_at_end(monkeypatch):
    # Verify frozen entries NEVER receive end-of-stack prev_pair_v inside blocks 0..3,
    # stay anchored at skip_start_block's basis, and restore prev_pair_v ONLY after the last block.
    seen_frozen_inside_blocks: list[float] = []

    def fake_iter(blk, act, pm, s_act, sm, pol, conv, ex_bias=None):
        seen_frozen_inside_blocks.append(float(act[0, 0, 0].item()))
        return act + float(blk), s_act

    monkeypatch.setattr(trunk_gpu, "_pairformer_iteration", fake_iter)

    pair_in = torch.zeros(4, 4, 2)  # block-0 basis = 0.0
    prev_pair_v = torch.full((4, 4, 2), 99.0)  # end-of-stack basis = 99.0
    v_idx = torch.arange(4)
    chain_indices = [torch.tensor([0, 1]), torch.tensor([2, 3])]
    frozen_blocks = torch.tensor([[True, False], [False, False]])
    fmask = torch.zeros(4, 4, dtype=torch.bool)
    fmask[:2, :2] = True

    # Case 1: skip_start_block=0, restore_prev_at_end=True
    out_p, _ = g69.apply_fixed_delta_skip_stack(
        blocks=[1.0, 2.0, 3.0, 4.0],
        pair_in=pair_in,
        single=None,
        pair_mask=torch.ones(4, 4),
        seq_mask=torch.ones(4),
        policy=FastPolicy(dtype=torch.float32, backend="torch"),
        conventions=None,
        inplace=False,
        extra_logit_bias=None,
        fmask=fmask,
        frozen_blocks=frozen_blocks,
        chain_indices=chain_indices,
        prev_pair_v=prev_pair_v,
        v_idx_ref=v_idx,
        skip_start_block=0,
        restore_prev_at_end=True,
    )
    # Inside EVERY block, frozen block saw 0.0 (block-0 basis), NEVER 99.0!
    assert seen_frozen_inside_blocks == [0.0, 0.0, 0.0, 0.0]
    # Active entries accumulated 1 + 2 + 3 + 4 = 10.0; frozen entries restored to 99.0 at recycle boundary.
    assert torch.allclose(out_p[2:, 2:], torch.full((2, 2, 2), 10.0))
    assert torch.allclose(out_p[:2, :2], torch.full((2, 2, 2), 99.0))

    # Case 2: late_half skip (skip_start_block=2, restore_prev_at_end=False)
    seen_frozen_inside_blocks.clear()
    out_late, _ = g69.apply_fixed_delta_skip_stack(
        blocks=[1.0, 2.0, 3.0, 4.0],
        pair_in=pair_in,
        single=None,
        pair_mask=torch.ones(4, 4),
        seq_mask=torch.ones(4),
        policy=FastPolicy(dtype=torch.float32, backend="torch"),
        conventions=None,
        inplace=False,
        extra_logit_bias=None,
        fmask=fmask,
        frozen_blocks=frozen_blocks,
        chain_indices=chain_indices,
        prev_pair_v=prev_pair_v,
        v_idx_ref=v_idx,
        skip_start_block=2,
        restore_prev_at_end=False,
    )
    # Blocks 0,1 ran densely (0 -> 1 -> 3), then blocks 2,3 stayed anchored at 3.0!
    assert seen_frozen_inside_blocks == [0.0, 1.0, 3.0, 3.0]
    assert torch.allclose(out_late[:2, :2], torch.full((2, 2, 2), 3.0))
    assert torch.allclose(out_late[2:, 2:], torch.full((2, 2, 2), 10.0))


def test_evaluate_gate69_verdict_excludes_vacuous_zero_saved_arm():
    models = {
        "af3": {
            "triattn_fp8_summary": {
                "qk_fp8s_r32_w4": {"rule7_pass": 10, "total": 10},
                "qkv_fp8_tile64_w4": {"rule7_pass": 6, "total": 10},
            },
            "closed_loop_counterfactuals": {
                "vacuous_freeze": {
                    "frozen_n2_area_frac": 0.0,
                    "pair_rel_rmse": {"all": 0.01},
                    "contact_scores": {"j50_all": 0.999, "j50_inter": 0.995},
                },
                "real_adaptive": {
                    "frozen_n2_area_frac": 0.0,
                    "tier_area_frac": {"4b_0lo": 0.50, "fp8_0lo": 0.25, "4b_4b_polish": 0.25},
                    "pair_rel_rmse": {"all": 0.06},
                    "contact_scores": {"j50_all": 0.992, "j50_inter": 0.955},
                },
            },
        }
    }
    v = g69.evaluate_gate69_verdict(models)
    assert v["af3"]["triattn_fp8_winners_ge80pct"] == ["qk_fp8s_r32_w4"]
    assert v["af3"]["closed_loop_safe_nonvacuous_arms"] == ["real_adaptive"]


def test_apply_closed_loop_precision_chunked_bit_identical_to_gate68():
    torch.manual_seed(13)
    # Use non-multiple-of-16 valid count (37 inside padded 42) and all 3 tiers active simultaneously.
    n_full, n_v, c_dim = 42, 37, 32
    pair = torch.randn(n_full, n_full, c_dim, dtype=torch.bfloat16)
    idx = torch.arange(n_full)
    pair[idx, idx] += 10.0
    v_idx = torch.arange(n_v)
    chain_indices = [torch.arange(0, 12), torch.arange(12, 25), torch.arange(25, 37)]
    tier_mat = torch.tensor(
        [
            [2, 1, 0],
            [1, 2, 0],
            [0, 0, 1],
        ],
        dtype=torch.int8,
    )
    ref = _apply_closed_loop_precision_to_grid(pair, v_idx, chain_indices, tier_mat)
    got_oop = g69.apply_closed_loop_precision_chunked(pair, v_idx, chain_indices, tier_mat, chunk_rows=16, inplace=False)
    assert torch.equal(got_oop, ref)
    pair_copy = pair.clone()
    got_ip = g69.apply_closed_loop_precision_chunked(pair_copy, v_idx, chain_indices, tier_mat, chunk_rows=16, inplace=True)
    assert got_ip is pair_copy
    assert torch.equal(got_ip, ref)
    # Padding rows/cols untouched
    assert torch.equal(got_oop[n_v:, :], pair[n_v:, :])
    assert torch.equal(got_oop[:, n_v:], pair[:, n_v:])

