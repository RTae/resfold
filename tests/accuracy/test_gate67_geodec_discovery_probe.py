"""CPU unit tests for Gate 67 (GeoDEC: Geometric Residual Compensation discovery probe)."""

from __future__ import annotations

import pytest
import torch

from benchmarks.accuracy import gate67_geodec_discovery_probe as g67
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _fp32_attn
from src.runtime.policy import FastPolicy
from src.stacks.conventions import TrunkConventions
from tests.accuracy.test_gate66_channel_rotation_z_probe import _make_synthetic_block


@pytest.mark.parametrize("arm", ["de0_t16_i4_0lo", "de0_t16_i4_i3lo", "de0_t16_i4_i4lo", "de0_t32_i4_i4lo", "de0_1x64_i4_i4lo", "de1_t16_i4_i4lo", "de0_t16_fp8_0lo"])
@pytest.mark.parametrize("n", [7, 19, 35])
def test_diag_excised_exact_diag_tail_shapes_and_zero_padding_bleed(arm: str, n: int) -> None:
    gen = torch.Generator().manual_seed(11 + n)
    x = torch.randn((n, n, 128), generator=gen, dtype=torch.float32) * 1.5
    diag_w = g67.DIAG_EXCISED_SPECS[arm][0]
    idx = torch.arange(n)
    is_diag = (idx[:, None] - idx[None, :]).abs() <= diag_w

    # Zero-safety
    zeros = g67.quantize_diag_excised_2d(torch.zeros((n, n, 128)), arm)
    assert torch.isfinite(zeros).all()
    assert float(zeros.abs().max().item()) == 0.0

    # Exact BF16 diagonal preservation
    rec = g67.quantize_diag_excised_2d(x, arm, diag_bf16=True)
    assert rec.shape == x.shape
    expected_diag = x.to(torch.bfloat16).float()[is_diag]
    assert float((rec[is_diag] - expected_diag).abs().max().item()) == 0.0

    # Chunked matches whole bit-for-bit
    chunked = g67.quantize_any_pair_arm_chunked(x, arm, chunk_rows=16, out_dtype=torch.float32)
    assert float((chunked - rec).abs().max().item()) == 0.0

    # Masked padding isolation: huge garbage in masked cells must change valid cells by 0.0
    valid_n = max(3, n - 3)
    vm = torch.zeros((n, n), dtype=torch.bool)
    vm[:valid_n, :valid_n] = True
    x_clean = x.clone()
    x_dirty = x.clone()
    x_dirty[~vm] = 1e5
    out_clean = g67.quantize_diag_excised_2d(x_clean, arm, valid_mask=vm)
    out_dirty = g67.quantize_diag_excised_2d(x_dirty, arm, valid_mask=vm)
    assert float((out_clean[vm] - out_dirty[vm]).abs().max().item()) == 0.0
    assert float(out_dirty[~vm].abs().max().item()) == 0.0


def test_dirac_spike_anatomy_and_diag_excised_beats_rotated_per_cell() -> None:
    gen = torch.Generator().manual_seed(41)
    n = 32
    # Construct a realistic 2D pair grid: 16x inter-channel RMS spread + 50x Dirac spike on i == j.
    ch_scales = torch.logspace(-0.6, 0.6, 128)  # ~15.8x inter-channel spread
    z = torch.randn((n, n, 128), generator=gen, dtype=torch.float32) * ch_scales.view(1, 1, 128)
    idx = torch.arange(n)
    z[idx, idx] = torch.randn((n, 128), generator=gen, dtype=torch.float32) * 60.0

    anat = g67.diag_dirac_anatomy(z)
    assert anat["dirac_spike_d0_over_d1"] > 20.0
    assert anat["excised_w0"]["ch_rms_ratio"] > 10.0

    e_r32_4b4b = g67._rel_rmse(g67.quantize_any_pair_arm(z, "r32_int4_i4lo"), z)
    e_de0_4b4b = g67._rel_rmse(g67.quantize_any_pair_arm(z, "de0_t16_i4_i4lo"), z)
    e_de0_4b0b = g67._rel_rmse(g67.quantize_any_pair_arm(z, "de0_t16_i4_0lo"), z)
    e_de0_4b3b = g67._rel_rmse(g67.quantize_any_pair_arm(z, "de0_t16_i4_i3lo"), z)

    assert e_de0_4b4b < e_de0_4b3b < e_de0_4b0b
    assert e_de0_4b4b < 0.5 * e_r32_4b4b


@pytest.mark.parametrize("outgoing", [True, False])
def test_trimul_bilinear_dec_identity_and_end_to_end(outgoing: bool) -> None:
    blk = _make_synthetic_block(c=128, s_dim=32, seed=7)
    n = 24
    gen = torch.Generator().manual_seed(13 + int(outgoing))
    # Construct a synthetic localized open-gate patch on [:6, :6] (gate ~ 1.0) vs closed background (gate ~ 0.0).
    tw = blk.pair.triangle_multiplication_outgoing if outgoing else blk.pair.triangle_multiplication_incoming
    tw.w_gate.zero_()
    tw.w_gate[0, :] = 4.0
    tw.w_projection[0, :] = 2.0
    act = (torch.randn((n, n, 128), generator=gen) * 0.25).to(torch.bfloat16)
    act[..., 0] = -6.0
    act[:6, :6, 0] = 6.0
    pair_mask = torch.ones((n, n), dtype=torch.float32)
    pair_mask[-2:, :] = 0.0
    pair_mask[:, -2:] = 0.0

    # Exact 4-term bilinear identity at k=1.0
    l_ex = torch.randn((8, 6, 16), generator=gen)
    r_ex = torch.randn((8, 16, 16), generator=gen)
    l_q = l_ex.round()
    r_q = r_ex.round()
    raw_dec = g67.bilinear_dec_contraction(l_q, r_q, l_ex - l_q, r_ex - r_q)
    raw_exact = torch.bmm(l_ex, r_ex.transpose(1, 2))
    assert float((raw_dec - raw_exact).abs().max().item()) < 1e-4

    # Full evaluate_trimul_bilinear_dec path for both orientations
    dgram = torch.zeros((n - 2, n - 2), dtype=torch.float32)
    dgram[:6, :6] = 0.9
    res = g67.evaluate_trimul_bilinear_dec(
        act, pair_mask, tw, outgoing=outgoing, fast_variance=False,
        dgram_contact=dgram, salient_fracs=(0.10, 0.20), sample_rows=8, c_chunk=16, seed=1,
    )
    assert res["n_valid"] == n - 2
    assert res["outgoing"] is outgoing
    # Localized hot-gate patch must make gate_norm and dgram_contact capture more NVFP4 error than random.
    cap = res["error_energy_capture"]["zbase_nvfp4"]
    assert cap["gate_norm"]["k10"] > cap["random"]["k10"]
    assert cap["dgram_contact"]["k10"] > cap["random"]["k10"]
    assert res["arms"]["zbase_nvfp4__gate_norm__k20"]["block_vs_null"]["worst_ratio"] < res["arms"]["zbase_nvfp4__k00"]["block_vs_null"]["worst_ratio"]


@pytest.mark.parametrize("n_v", [16, 19])
def test_lse_dual_precision_exact_identity_and_monopole_conservation(n_v: int) -> None:
    gen = torch.Generator().manual_seed(53 + n_v)
    r_cnt, h, d = 4, 4, 32
    q = torch.randn((r_cnt, h, n_v, d), generator=gen)
    k = torch.randn((r_cnt, h, n_v, d), generator=gen)
    v = torch.randn((r_cnt, h, n_v, d), generator=gen)
    bias = torch.randn((h, n_v, n_v), generator=gen)
    km = torch.ones((r_cnt, n_v), dtype=torch.bool)
    km[0, -2:] = False  # partial key mask

    ref = _fp32_attn(q, k, v, bias, km, mask_mode="where")

    # Arbitrary partition including empty-salient row and empty-bg row must match exact attention.
    sal = torch.rand((h, n_v, n_v), generator=gen) < 0.25
    sal[:, 0, :] = False  # 0 salient keys
    sal[:, 1, :] = True   # 100% salient keys
    merged = g67.lse_dual_precision_attn(q, k, v, bias, q, k, v, bias, sal, key_mask_sub=km, bg_mode="exact")
    assert float((merged - ref).abs().max().item()) < 1e-5

    # Monopole pool_fp8 mass conservation: when K, V, bias are constant over K_bg, +log(count) preserves exact merge!
    k_const = torch.ones((r_cnt, h, n_v, d)) * 0.25
    v_const = torch.ones((r_cnt, h, n_v, d)) * 0.5
    b_const = torch.full((h, n_v, n_v), -1.0)
    sal_diag = torch.eye(n_v, dtype=torch.bool).unsqueeze(0).expand(h, -1, -1)
    b_const = torch.where(sal_diag, torch.full_like(b_const, 2.0), b_const)
    ref_c = _fp32_attn(q, k_const, v_const, b_const, None, mask_mode="where")
    pool_c = g67.lse_dual_precision_attn(
        q, k_const, v_const, b_const, q, k_const, v_const, b_const, sal_diag, bg_mode="pool_fp8", pool_stride=4,
    )
    assert float((pool_c - ref_c).abs().max().item()) < 5e-3


@pytest.mark.parametrize("transpose", [False, True])
def test_evaluate_triattn_lse_dec_end_to_end(transpose: bool) -> None:
    blk = _make_synthetic_block(c=128, s_dim=32, seed=19)
    n = 20
    gen = torch.Generator().manual_seed(23 + int(transpose))
    act = (torch.randn((n, n, 128), generator=gen) * 0.5).to(torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.float32)
    ta_w = blk.pair.triangle_attention_ending if transpose else blk.pair.triangle_attention_starting

    res = g67.evaluate_triattn_lse_dec(
        act, pair_mask, ta_w,
        transpose=transpose, fast_variance=False, bias_from_untransposed=False,
        key_mask_swapped=False, mask_mode="where",
        salient_fracs=(0.10, 0.20), sample_rows=6, seed=1,
    )
    assert res["transpose"] is transpose
    assert "bg_fp8_zbase__bias_top__k10" in res["arms"]
    assert "bg_pool4_fp8_zbase__bias_tile16__k20" in res["arms"]
    assert "bg_zerodrop__bias_top__k10" in res["arms"]


def test_q3_replay_q4_recycle_metrics_and_verdict() -> None:
    blocks = [_make_synthetic_block(c=128, s_dim=32, seed=i) for i in range(2)]
    n = 20
    gen = torch.Generator().manual_seed(99)
    pair_in = (torch.randn((n, n, 128), generator=gen) * 0.4).to(torch.bfloat16)
    idx = torch.arange(n)
    pair_in[idx, idx] *= 20.0
    single_in = (torch.randn((n, 32), generator=gen) * 0.4).to(torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.float32)
    seq_mask = torch.ones((n,), dtype=torch.float32)

    policy = FastPolicy(backend="torch", band_rows=16, trimul_band_rows=16, dtype=torch.bfloat16)
    conv = TrunkConventions(
        triangle_attention_fast_variance=False,
        triangle_multiplication_fast_variance=False,
        transition_fast_variance=False,
        single_logits_fast_variance=False,
        single_attention_fast_variance=False,
        msa_attention_fast_variance=False,
        outer_product_mean_fast_variance=False,
        outer_product_mean_normalization="bias_then_divide",
        triangle_mask_mode="where",
        msa_mask_mode="where",
        single_attention_mask_mode="additive",
        bias_from_untransposed=True,
        key_mask_swapped=True,
        skip_last_msa_update=False,
        msa_block_order="opm_first",
        msa_transition_masked=False,
    )
    q3 = g67.replay_geodec_stack(
        blocks, pair_in, single_in, pair_mask, seq_mask,
        policy=policy, conventions=conv, sampled_blocks=frozenset({0, 1}), chunk_rows=16,
    )
    assert set(q3.keys()) == set(g67.Q3_GEODEC_SCHEDULES.keys())
    assert q3["de0_t16_i4_i4lo"]["pair_rel_rmse"] < q3["de0_t16_i4_0lo"]["pair_rel_rmse"]

    # Q4 intra-chain vs inter-chain separation
    asym = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(10, dtype=torch.long)])
    p_prev = torch.ones((20, 20, 16), dtype=torch.float32)
    p_cur = p_prev.clone()
    p_cur[:10, 10:] += 0.5
    p_cur[10:, :10] += 0.5
    p_cur[:10, :10] += 0.01
    c_prev = torch.eye(20)
    c_cur = torch.eye(20)
    rec = g67.compute_recycle_step_metrics(p_cur, p_prev, None, None, asym_id=asym, contact_cur=c_cur, contact_prev=c_prev)
    assert rec["num_chains"] == 2
    assert rec["inter_over_intra_ratio"] > 10.0
    assert rec["contact_jaccard_p50"] == 1.0

    # Verdict schema check
    v = g67.evaluate_gate67_verdict({"af3": {"q2_storage_summary": {}, "q3_replay": q3, "trimul_summary": {}, "triattn_summary": {"arms": {}}}})
    assert "af3" in v
    assert "diag_excised_q3_matches_r32" in v["af3"]
