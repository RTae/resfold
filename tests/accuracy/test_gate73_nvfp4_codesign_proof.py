"""CPU unit tests for Gate 73 (DiagExcised Blackwell NVFP4 Co-Design Scientific Proof Harness)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.accuracy import gate73_nvfp4_codesign_proof as g73
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _fp32_attn
from benchmarks.accuracy.gate66_channel_rotation_z_probe import apply_channel_rotation, randomized_hadamard
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from tests.accuracy.test_gate70_diag_excised_l3_e2e_gate import _conventions, _make_d32_block


def test_exact_byte_count_registry() -> None:
    """Verify exact GPU, host, 1D-diagonal, and off-diagonal byte formulas for all Gate 73 formats."""
    n = 2048
    expected_offdiag = {
        "nvfp4_t16": 144.03125,
        "de0_nvfp4_t16": 144.03125,
        "raw_nvfp4_t16": 144.03125,
        "de0_nvfp4_4over6_t16": 144.03125,
        "de0_i4_1x16_ue4m3": 144.03125,
        "de0_nvfp4_shared_zenmargin_t16": 136.015625,
        "de0_mxfp4": 136.0,
        "raw_mxfp4": 136.0,
        "de0_i4_t16_c16": 128.125,
        "de0_i4_t16_c1": 130.0,
        "ctrl_int4_i8lo_full": 208.0,
        "pos_ctrl_de0_nvfp4_4b0b": 72.015625,
    }
    for fmt, exp_bp in expected_offdiag.items():
        rec = g73.compute_gate73_bytes_per_pair(fmt, n)
        assert rec["offdiag_bytes_per_pair"] == pytest.approx(exp_bp, abs=1e-6), f"{fmt}: {rec}"
        if rec["has_diag_1d"]:
            assert rec["diag_bytes"] == n * 128 * 2
            assert rec["total_bytes"] == rec["gpu_bytes"] + rec["host_bytes"]
        else:
            assert rec["diag_bytes"] == 0

    c128 = g73.compute_gate73_bytes_per_pair("de0_nvfp4_c128", n)
    assert c128["offdiag_bytes_per_pair"] == pytest.approx(144.0 + 2 * 16 * 4 / (n * n), abs=1e-6)
    assert g73.compute_gate73_bytes_per_pair("pos_ctrl_de0_nvfp4_4b0b", n)["host_bytes"] == 0

    with pytest.raises(ValueError):
        g73.compute_gate73_bytes_per_pair("unknown_fmt", n)
    with pytest.raises(ValueError):
        g73.compute_gate73_bytes_per_pair("nvfp4_t16", 0)


def test_four_over_six_strict_block_mse_monotonicity() -> None:
    """Four Over Six must guarantee block MSE <= standard s_6 MSE on every 1x16 micro-block."""
    torch.manual_seed(731)
    # Include tail spatial dimensions (non-multiples of 16) and varied channel magnitudes.
    x = torch.randn(37, 41, 128, dtype=torch.float32)
    x[:, :, :32] *= 3.5
    x[:, :, 64:96] *= 0.25

    q_std, st_std = g73.quant_nvfp4_t16(x, four_over_six=False, return_stats=True)
    q_46, st_46 = g73.quant_nvfp4_t16(x, four_over_six=True, return_stats=True)

    mse_std = (x - q_std).view(37, 41, 8, 16).square().sum(dim=-1)
    mse_46 = (x - q_46).view(37, 41, 8, 16).square().sum(dim=-1)
    assert bool((mse_46 <= mse_std + 1e-7).all().item())
    assert float(mse_46.mean().item()) < float(mse_std.mean().item())
    assert st_std["four_over_six_frac"] == 0.0
    assert 0.0 < st_46["four_over_six_frac"] < 1.0


@pytest.mark.parametrize("spike_mag", [190.0, 500.0])
def test_ue4m3_subnormal_and_zero_flush_counters_under_diagonal_spike(spike_mag: float) -> None:
    """Verify TRUE UE4M3 subnormal & zero-flush counters (pre-clamp) under 190x and 500x spikes."""
    torch.manual_seed(732)
    n, c = 32, 128
    # Construct tile with small channel groups that fall into UE4M3 subnormal (<2^-6) and zero-flush (==0)
    # when a diagonal spike of 190x / 500x inflates tile global scale g = spike_mag / 2688.
    x = torch.randn(n, n, c, dtype=torch.float32) * 0.015
    x[:, :, :16] = torch.randn(n, n, 16, dtype=torch.float32) * 0.002  # subnormal band under 190x/500x
    x[:, :, 16:32] = torch.randn(n, n, 16, dtype=torch.float32) * 1.0e-4  # zero-flush band under 190x/500x
    idx = torch.arange(n)
    x[idx, idx] = spike_mag
    off_mask = idx[:, None] != idx[None, :]

    _, st_raw = g73.quant_nvfp4_t16(x, valid=None, return_stats=True)
    _, st_de0 = g73.quant_nvfp4_t16(x, valid=off_mask, return_stats=True)

    assert st_raw["ue4m3_subnormal_frac"] > 0.0
    assert st_raw["ue4m3_zero_frac"] > 0.0
    # Excising i == j contracts g on diagonal tiles by >100x and eliminates zero-flushes.
    diag_g_raw = st_raw["g_scale"][[0, 1], [0, 1]]
    diag_g_de0 = st_de0["g_scale"][[0, 1], [0, 1]]
    contraction = float(torch.median(diag_g_raw / diag_g_de0).item())
    assert contraction > 100.0
    assert st_de0["ue4m3_zero_frac"] == 0.0
    assert st_de0["ue4m3_subnormal_frac"] < st_raw["ue4m3_subnormal_frac"]


def test_all_storage_quantizers_mask_isolation_tail_and_2limb_gain() -> None:
    """All storage quantizers handle tail shapes, zero tensors, mask isolation, and 2-limb accuracy gain."""
    torch.manual_seed(733)
    x = torch.randn(21, 25, 128, dtype=torch.float32)
    valid = torch.ones(21, 25, dtype=torch.bool)
    valid[18:, :] = False
    valid[:, 22:] = False

    x_poll = x.clone()
    x_poll[~valid] = 1.0e4

    quant_fns = [
        lambda t, v: g73.quant_nvfp4_t16(t, valid=v),
        lambda t, v: g73.quant_nvfp4_2limb_t16(t, valid=v, four_over_six=False, shared_scale=False),
        lambda t, v: g73.quant_nvfp4_2limb_t16(t, valid=v, four_over_six=True, shared_scale=False),
        lambda t, v: g73.quant_nvfp4_2limb_t16(t, valid=v, four_over_six=False, shared_scale=True),
        lambda t, v: g73.quant_nvfp4_c128_2limb(t, valid=v),
        lambda t, v: g73.quant_mxfp4_2limb(t, valid=v),
        lambda t, v: g73.quant_i4_t16_c16_2limb(t, valid=v),
        lambda t, v: g73.quant_i4_t16_c1_2limb(t, valid=v),
        lambda t, v: g73.quant_i4_1x16_ue4m3_2limb(t, valid=v),
    ]
    z_zero = torch.zeros(16, 16, 128, dtype=torch.float32)
    for fn in quant_fns:
        q_clean = fn(x, valid)
        q_poll = fn(x_poll, valid)
        assert torch.equal(q_clean[valid], q_poll[valid])
        assert torch.equal(q_poll[~valid], x_poll[~valid])
        assert torch.equal(fn(z_zero, None), z_zero)

    # Independent 2-limb must beat shared-scale ZenMargin, which must beat 1-limb.
    q_1l = g73.quant_nvfp4_t16(x)
    q_zen, st_zen = g73.quant_nvfp4_2limb_t16(x, shared_scale=True, return_stats=True)
    q_2l, st_2l = g73.quant_nvfp4_2limb_t16(x, shared_scale=False, return_stats=True)
    r_1l = float((x - q_1l).square().mean().sqrt().item())
    r_zen = float((x - q_zen).square().mean().sqrt().item())
    r_2l = float((x - q_2l).square().mean().sqrt().item())
    assert r_2l < r_zen < r_1l * 0.4
    assert st_zen["linf_g_ratio"] == pytest.approx(1.0 / 6.0, abs=1e-6)
    assert st_2l["l2_residual_ratio"] > 0.0


def test_storage_inplace_diagonal_preservation_and_p1a_snapshot_18_arms() -> None:
    """Verify inplace storage preserves exact i==j for de0_* and P1-A evaluates all 18 arms + verdict."""
    torch.manual_seed(734)
    n = 36
    z = torch.randn(n, n, 128, dtype=torch.bfloat16)
    idx = torch.arange(n)
    z[idx, idx] *= 60.0
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[32:, :] = False
    pm[:, 32:] = False
    z_orig = z.clone()

    for arm_name in ("de0_nvfp4_t16", "de0_nvfp4_4over6_t16", "de0_mxfp4", "de0_i4_1x16_ue4m3", "pos_ctrl_de0_nvfp4_4b0b"):
        zc = z_orig.clone()
        g73.quantize_storage_arm_inplace(zc, pm, arm_name=arm_name, chunk_rows=16, use_triton=False)
        assert torch.equal(zc[idx[:32], idx[:32]], z_orig[idx[:32], idx[:32]])
        assert float(zc[32:, :].abs().max().item()) == 0.0
        assert float(zc[:, 32:].abs().max().item()) == 0.0

    blk = _make_d32_block(seed=735)
    snap = g73.evaluate_p1a_snapshot(
        z_orig[:32, :32],
        ta_w=blk.pair.triangle_attention_starting,
        tr_w=blk.pair.pair_transition,
        ta_fast_variance=True,
        tr_fast_variance=True,
        sample_rows=16,
        band_rows=32,
        seed=1,
    )
    assert len(snap["arms"]) == 18
    assert snap["anatomy"]["diag_rms_over_off_rms"] > 20.0
    assert snap["arms"]["de0_nvfp4_t16"]["g_hi_contraction_ratio"] > 10.0
    assert snap["arms"]["de0_nvfp4_t16"]["z_rel_rmse_offdiag"] < snap["arms"]["raw_nvfp4_t16"]["z_rel_rmse_offdiag"]
    assert snap["arms"]["de0_nvfp4_t16"]["triattn_bias_worst_ratio"] is not None
    assert snap["arms"]["de0_nvfp4_t16"]["pair_transition_worst_ratio"] is not None

    # Verdict logic: Outcome A vs Outcome B.
    mock_a = {
        "2k_30gd/af3": {
            "p1b_q3": {
                "raw_nvfp4_t16": {"pair_rel_rmse": 0.050},
                "de0_nvfp4_t16": {"pair_rel_rmse": 0.008},
                "de0_nvfp4_4over6_t16": {"pair_rel_rmse": 0.007},
                "raw_mxfp4": {"pair_rel_rmse": 0.025},
                "de0_mxfp4": {"pair_rel_rmse": 0.015},
                "de0_i4_t16_c16": {"pair_rel_rmse": 0.018},
                "de0_i4_t16_c1": {"pair_rel_rmse": 0.012},
                "de0_i4_1x16_ue4m3": {"pair_rel_rmse": 0.011},
                "pos_ctrl_de0_nvfp4_4b0b": {"pair_rel_rmse": 0.120},
            }
        }
    }
    va = g73.evaluate_p1_verdict(mock_a)
    assert va["pass_p1_inversion"] is True
    assert va["p1_storage_outcome"] == "A_nvfp4_storage_beats_int4"
    assert va["stop_p1_pos_ctrl_ok"] is True

    mock_b = {
        "2k_30gd/af3": {
            "p1b_q3": {
                **mock_a["2k_30gd/af3"]["p1b_q3"],
                "de0_i4_t16_c1": {"pair_rel_rmse": 0.005},
            }
        }
    }
    vb = g73.evaluate_p1_verdict(mock_b)
    assert vb["p1_storage_outcome"] == "B_int4_storage_decoupled"


def test_p2_exact_algebraic_identities_smoothk_smoothv_qself_and_k64() -> None:
    """Verify SmoothK + c_j, SmoothV + mu_V, Q self-row excision, and K64 packed QK^T algebraic identities."""
    torch.manual_seed(736)
    r_c, h, n, d = 3, 4, 32, 32
    q = torch.randn(r_c, h, n, d, dtype=torch.float32)
    k = torch.randn(r_c, h, n, d, dtype=torch.float32) + 3.0  # strong non-zero K mean
    v = torch.randn(r_c, h, n, d, dtype=torch.float32) - 2.0  # strong non-zero V mean
    b = torch.randn(h, n, n, dtype=torch.float32)
    km = torch.ones(r_c, n, dtype=torch.bool)
    km[:, -4:] = False
    km[-1, :] = False  # all-masked row must produce exact finite zeros (mu_V must NOT leak!)
    row_pos = torch.tensor([0, 15, 31], dtype=torch.long)  # includes both boundary rows 0 and N-1!

    exact = _fp32_attn(q, k, v, b, km, mask_mode="where")
    exact[-1].zero_()  # _fp32_attn convention on all-masked row

    col = torch.arange(n)
    valid_kv = (((row_pos[:, None] - col[None, :]).abs() > 4) & km)[:, None, :, None]
    mu_k, mu_v = g73.compute_smooth_kv_stats(k, v, valid_kv)
    c_j = g73.compute_smoothk_logit_shift(q, mu_k)

    # 1. Exact SmoothK + c_j alone (unquantized).
    out_sk = g73.diag_excised_triattn_p2_lse(
        q, k, v, b, q_hi=q, k_hi=(k - mu_k), v_hi=v, row_pos=row_pos, width=4,
        key_mask_sub=km, excise_q_self=False, smoothk_c_j=c_j, smoothv_mu_v=None,
    )
    assert float((out_sk[:-1] - exact[:-1]).abs().max().item()) < 1e-5
    assert torch.all(out_sk[-1] == 0.0)

    # 2. Exact SmoothV + mu_V alone (unquantized), verifying all-masked row stays exact 0.0.
    out_sv = g73.diag_excised_triattn_p2_lse(
        q, k, v, b, q_hi=q, k_hi=k, v_hi=(v - mu_v), row_pos=row_pos, width=4,
        key_mask_sub=km, excise_q_self=False, smoothk_c_j=None, smoothv_mu_v=mu_v,
    )
    assert float((out_sv[:-1] - exact[:-1]).abs().max().item()) < 1e-5
    assert torch.all(out_sv[-1] == 0.0)

    # 3. Combined SmoothK + SmoothV + R_32 + Q self-row excision (unquantized).
    r32 = randomized_hadamard(d, seed=0)
    q_r = apply_channel_rotation(q, r32, inverse=False)
    k_sm_r = apply_channel_rotation(k - mu_k, r32, inverse=False)
    out_all = g73.diag_excised_triattn_p2_lse(
        q, k, v, b, q_hi=q_r, k_hi=k_sm_r, v_hi=(v - mu_v), row_pos=row_pos, width=4,
        key_mask_sub=km, excise_q_self=True, smoothk_c_j=c_j, smoothv_mu_v=mu_v,
    )
    assert float((out_all[:-1] - exact[:-1]).abs().max().item()) < 1e-5
    assert torch.all(out_all[-1] == 0.0)

    # 4. Q self-row excision strictly protects against huge Q self-row spike (|i - j| <= 4).
    q_sp = q[:-1].clone()
    for ri, rp in enumerate(row_pos[:-1].tolist()):
        q_sp[ri, :, rp, :] *= 150.0
    ex_sp = _fp32_attn(q_sp, k[:-1], v[:-1], b, km[:-1], mask_mode="where")
    ik_off = (row_pos[:-1, None] - col[None, :]).abs() > 4
    q_ph_ex = g73.quant_nvfp4_per_rh(q_sp, valid=ik_off[:, None, :, None])
    q_ph_raw = g73.quant_nvfp4_per_rh(q_sp, valid=None)
    k_ph = g73.quant_nvfp4_per_rh(k[:-1], valid=valid_kv[:-1])
    v_ph = g73.quant_nvfp4_per_rh(v[:-1], valid=valid_kv[:-1])
    o_qex = g73.diag_excised_triattn_p2_lse(
        q_sp, k[:-1], v[:-1], b, q_hi=q_ph_ex, k_hi=k_ph, v_hi=v_ph,
        row_pos=row_pos[:-1], width=4, key_mask_sub=km[:-1], excise_q_self=True,
    )
    o_qraw = g73.diag_excised_triattn_p2_lse(
        q_sp, k[:-1], v[:-1], b, q_hi=q_ph_raw, k_hi=k_ph, v_hi=v_ph,
        row_pos=row_pos[:-1], width=4, key_mask_sub=km[:-1], excise_q_self=False,
    )
    assert float((o_qex - ex_sp).norm().item()) < float((o_qraw - ex_sp).norm().item()) * 0.5

    # 5. K64 packed-limb QK^T algebraic identity vs explicit D=64 concatenated MMA.
    q_hi, q_lo = g73.quant_nvfp4_per_rh_2limb_split(q[:-1], valid=ik_off[:, None, :, None])
    k_hi, k_lo = g73.quant_nvfp4_per_rh_2limb_split(k[:-1], valid=valid_kv[:-1])
    q64_k = torch.cat((q_hi, q_hi), dim=-1)  # [R, H, N, 64]
    k64_k = torch.cat((k_hi, k_lo), dim=-1)  # [R, H, N, 64]
    s_k64_ref = torch.einsum("bhqd,bhkd->bhqk", q64_k, k64_k) * (d**-0.5)
    s_k64_sum = (torch.einsum("bhqd,bhkd->bhqk", q_hi, k_hi) + torch.einsum("bhqd,bhkd->bhqk", q_hi, k_lo)) * (d**-0.5)
    assert float((s_k64_ref - s_k64_sum).abs().max().item()) < 1e-5

    q64_q = torch.cat((q_hi, q_lo), dim=-1)
    k64_q = torch.cat((k_hi, k_hi), dim=-1)
    s_q64_ref = torch.einsum("bhqd,bhkd->bhqk", q64_q, k64_q) * (d**-0.5)
    s_q64_sum = (torch.einsum("bhqd,bhkd->bhqk", q_hi, k_hi) + torch.einsum("bhqd,bhkd->bhqk", q_lo, k_hi)) * (d**-0.5)
    assert float((s_q64_ref - s_q64_sum).abs().max().item()) < 1e-5

    # Also verify diag_excised_triattn_p2_lse(qk_mode="k64_k2limb") matches feeding exact packed logits.
    o_k64 = g73.diag_excised_triattn_p2_lse(
        q[:-1], k[:-1], v[:-1], b, q_hi=q_hi, k_hi=k_hi, v_hi=v[:-1], k_lo=k_lo,
        row_pos=row_pos[:-1], width=4, key_mask_sub=km[:-1], qk_mode="k64_k2limb",
    )
    o_k64_equiv = g73.diag_excised_triattn_p2_lse(
        q[:-1], k[:-1], v[:-1], b, q_hi=q_hi, k_hi=(k_hi + k_lo), v_hi=v[:-1],
        row_pos=row_pos[:-1], width=4, key_mask_sub=km[:-1], qk_mode="1limb",
    )
    assert float((o_k64 - o_k64_equiv).abs().max().item()) < 1e-5


def test_sage3_p_quantizer_and_all_18_p2_arms() -> None:
    """Verify Sage3 P quantizer (tail K, chunk invariance, 2-limb gain) and all 18 P2 arms on [2, 4, 32, 32]."""
    torch.manual_seed(737)
    logits = torch.randn(2, 4, 29, 37, dtype=torch.float32)  # tail Q and tail K not divisible by 16
    p = torch.softmax(logits, dim=-1)
    p_1l = g73.quant_p_sage3_nvfp4(p, two_limb=False)
    p_2l = g73.quant_p_sage3_nvfp4(p, two_limb=True)
    p_1l_chk = g73.quant_p_sage3_nvfp4(p, two_limb=False, q_chunk=7)
    assert torch.equal(p_1l, p_1l_chk)
    assert float((p - p_2l).square().mean().sqrt().item()) < float((p - p_1l).square().mean().sqrt().item()) * 0.35

    # All 18 P2 arms on synthetic [2, 4, 32, 32] attention.
    q = torch.randn(2, 4, 32, 32, dtype=torch.float32)
    k = torch.randn(2, 4, 32, 32, dtype=torch.float32) + 1.2
    v = torch.randn(2, 4, 32, 32, dtype=torch.float32) - 0.8
    b = torch.randn(4, 32, 32, dtype=torch.float32)
    idx = torch.arange(32)
    b[:, idx, idx] += 8.0
    km = torch.ones(2, 32, dtype=torch.bool)
    km[:, -2:] = False
    rp = torch.tensor([5, 22], dtype=torch.long)

    res = g73.evaluate_p2_arms_on_tensors(q, k, v, b, km, rp, seed=1)
    assert len(res["arms"]) == 18
    for arm_name in g73.P2_ARMS:
        assert arm_name in res["arms"]
        assert math.isfinite(res["arms"][arm_name]["worst_ratio"])
    # Full 2-limb ceiling must beat un-excised Gate 68 bug anchor.
    assert res["arms"]["de_qkvp_2limb_full_w4"]["worst_ratio"] < res["arms"]["pos_ctrl_g68_bug_nvfp4_w4"]["worst_ratio"]

    # Verdict aggregator check.
    cell = {"case": "2k_30gd", "model": "af3", "block": 0, **res}
    v2 = g73.evaluate_p2_verdict([cell])
    assert v2["total_cells"] == 1
    assert v2["best_p2_1mma_arm"] in g73.P2_ONE_MMA_CANDIDATES


def test_l2_vs_linf_oracle_separation_and_p3_selection() -> None:
    """Verify L2 residual oracle separates dense residual from single-tile outlier, plus P3-A winner selection."""
    torch.manual_seed(738)
    pm = torch.ones(32, 32, dtype=torch.bool)
    # Block A: exact E2M1 everywhere except ONE outlier entry in one tile -> tiny L2, high max g_lo/g_hi!
    z_sparse = torch.full((32, 32, 128), 2.0, dtype=torch.float32)
    z_sparse[3, 7, 0] = 5.0  # E2M1 midpoint residual on 1 element only
    # Block B: dense Gaussian residual across all tiles -> high L2 residual energy!
    z_dense = torch.randn(32, 32, 128, dtype=torch.float32)

    st_sp = g73.compute_pair_residual_oracle_stats(z_sparse, pm, chunk_rows=32)
    st_dn = g73.compute_pair_residual_oracle_stats(z_dense, pm, chunk_rows=32)
    assert st_dn["rho_l2_z"] > st_sp["rho_l2_z"] * 10.0
    assert st_sp["rho_linf_z_max"] > 0.0

    # Block index selector checks across all 5 policies.
    scores = [0.05, 0.40, 0.10, 0.90, 0.20, 0.80, 0.15, 0.60, 0.02, 0.70]
    assert g73.select_block_indices("l2_residual_block", 10, 0.20, scores=scores) == [3, 5]
    assert g73.select_block_indices("late_blocks", 10, 0.20) == [8, 9]
    assert g73.select_block_indices("early_blocks", 10, 0.20) == [0, 1]
    assert len(g73.select_block_indices("random_blocks", 10, 0.20, seed=1)) == 2
    assert g73.select_block_indices("l2_residual_block", 10, 0.0) == []
    assert g73.select_block_indices("l2_residual_block", 10, 1.0) == list(range(10))

    # P3-A winner selection rule: chooses lowest normalized p=0.20 policy and p*=0.10 iff <= 1.15 * p100.
    mock_p3a = {
        "af3": {
            "q3_sweep": {
                "l2_residual_block": {"p010": {"pair_rel_rmse": 0.011}, "p020": {"pair_rel_rmse": 0.010}, "p100": {"pair_rel_rmse": 0.010}},
                "linf_g_ratio_block": {"p010": {"pair_rel_rmse": 0.020}, "p020": {"pair_rel_rmse": 0.016}, "p100": {"pair_rel_rmse": 0.010}},
                "late_blocks": {"p010": {"pair_rel_rmse": 0.018}, "p020": {"pair_rel_rmse": 0.014}, "p100": {"pair_rel_rmse": 0.010}},
                "early_blocks": {"p010": {"pair_rel_rmse": 0.025}, "p020": {"pair_rel_rmse": 0.021}, "p100": {"pair_rel_rmse": 0.010}},
            }
        }
    }
    sel10 = g73.select_p3_winner_from_p3a(mock_p3a)
    assert sel10["best_block_policy"] == "l2_residual_block"
    assert sel10["p_star"] == 0.10

    mock_p3a["af3"]["q3_sweep"]["l2_residual_block"]["p010"]["pair_rel_rmse"] = 0.014
    sel20 = g73.select_p3_winner_from_p3a(mock_p3a)
    assert sel20["p_star"] == 0.20

    sel_ov = g73.select_p3_winner_from_p3a(mock_p3a, policy_override="late_blocks", p_star_override=0.15)
    assert sel_ov["best_block_policy"] == "late_blocks" and sel_ov["p_star"] == 0.15


@pytest.mark.parametrize("outgoing", [True, False])
def test_p3_trimul_l2_channel_top_p_and_triattn_unified(outgoing: bool) -> None:
    """Verify TriMul L2 per-channel top-p routing (p=1 matches 2-limb) and all unified TriAttn modes."""
    blk = _make_d32_block(seed=739)
    torch.manual_seed(740)
    n = 16
    act = torch.randn(n, n, 128, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    w_tm = blk.pair.triangle_multiplication_outgoing if outgoing else blk.pair.triangle_multiplication_incoming

    out_full2l = g73.diag_excised_trimul_gate73(
        act.clone(), pm, w_tm, outgoing=outgoing, fmt="nvfp4_2limb_3gemm", width=1,
        c_chunk=128, band_rows=8, contraction="triton", backend="torch", fast_variance=True, residual=True,
    )
    out_ch100 = g73.diag_excised_trimul_gate73(
        act.clone(), pm, w_tm, outgoing=outgoing, fmt="nvfp4_l2_channel_top_p", width=1,
        channel_top_frac=1.0, c_chunk=128, band_rows=8, contraction="triton", backend="torch", fast_variance=True, residual=True,
    )
    out_ch20 = g73.diag_excised_trimul_gate73(
        act.clone(), pm, w_tm, outgoing=outgoing, fmt="nvfp4_l2_channel_top_p", width=1,
        channel_top_frac=0.20, c_chunk=128, band_rows=8, contraction="triton", backend="torch", fast_variance=True, residual=True,
    )
    assert out_ch20.isfinite().all()
    assert float((out_full2l.float() - out_ch100.float()).abs().max().item()) < 1e-4

    conv = _conventions(af3=True)
    w_ta = blk.pair.triangle_attention_ending if outgoing else blk.pair.triangle_attention_starting
    for mode in ("nvfp4", "nvfp4_2limb", *g73.P2_ONE_MMA_CANDIDATES):
        out_ta = g73.diag_excised_triattn_p3_unified(
            act.clone(), pm, w_ta, transpose=outgoing, mode=mode, width=4,
            band_rows=8, backend="torch", **conv.triangle_attention(),
        )
        assert out_ta.shape == act.shape and out_ta.dtype == act.dtype and out_ta.isfinite().all()


@pytest.mark.parametrize("arm_name", g73.P3B_ARMS)
def test_p3_trunk_patch_execution_and_clean_restoration(arm_name: str) -> None:
    """Verify patch_gate73_trunk executes all 4 P3-B arms across 2 passes and restores hooks cleanly."""
    blk1 = _make_d32_block(seed=741)
    blk2 = _make_d32_block(seed=742)
    torch.manual_seed(743)
    n = 16
    pair = torch.randn(n, n, 128, dtype=torch.bfloat16)
    single = torch.randn(n, 32, dtype=torch.bfloat16)
    pm = torch.ones(n, n, dtype=torch.bool)
    sm = torch.ones(n, dtype=torch.bool)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)
    conv = _conventions(af3=True)

    orig_pf, orig_pu, orig_tm, orig_ta = (
        trunk_gpu.pairformer_stack,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    )

    arm = g73.build_p3b_arm(arm_name, p3_policy="l2_residual_block", p_star=0.50, seed=1)
    counts: dict[str, int] = {}
    tel: dict[str, Any] = {}
    with g73.patch_gate73_trunk(arm, counts, p3_telemetry=tel, min_blocks=1, chunk_rows=16, c_chunk=128):
        p1, s1 = trunk_gpu.pairformer_stack(
            [blk1, blk2], pair, single, pm, sm, policy=policy, conventions=conv, inplace=False
        )
        p2, _ = trunk_gpu.pairformer_stack(
            [blk1, blk2], p1, s1, pm, sm, policy=policy, conventions=conv, inplace=False
        )

    assert p2.isfinite().all()
    assert trunk_gpu.pairformer_stack is orig_pf
    assert trunk_gpu.pair_updates is orig_pu
    assert trunk_gpu.triangle_multiplication is orig_tm
    assert trunk_gpu.triangle_attention is orig_ta

    if arm_name == "control_bf16":
        assert counts == {}
    elif arm_name in ("adaptive_winner_p_star", "matched_random_p_star"):
        assert counts["pf_calls"] == 2
        assert counts["trimul_diag_calls"] == 8
        assert counts["triattn_diag_calls"] == 8
        assert counts.get("sublayer_z_quant_calls", 0) == 0
        assert tel["actual_two_limb_block_frac"] == pytest.approx(0.50, abs=1e-6)
        assert len(tel["selected_by_pass"]) == 2
    else:  # l2_channel_p20_unified
        assert counts["pf_calls"] == 2
        assert counts["trimul_l2_channel_calls"] == 8
        assert counts["triattn_unified_calls"] == 8
        # 2 passes x (1 entry + 2 blocks x 5 sublayers) = 22 sublayer Z calls
        assert counts["sublayer_z_quant_calls"] == 22

    # Clean restoration even when an exception occurs inside the context.
    with pytest.raises(RuntimeError, match="boom"):
        with g73.patch_gate73_trunk(g73.build_p3b_arm("l2_channel_p20_unified"), {}, min_blocks=1):
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig_pf
    assert trunk_gpu.pair_updates is orig_pu
    assert trunk_gpu.triangle_multiplication is orig_tm
    assert trunk_gpu.triangle_attention is orig_ta


def test_cli_stage_check_and_dry_and_markdown(tmp_path: Path) -> None:
    """End-to-end CLI verification of --stage check, --dry, and markdown rendering."""
    script = Path(g73.__file__).resolve()

    chk_dir = tmp_path / "check_out"
    proc_chk = subprocess.run(
        [sys.executable, str(script), "--stage", "check", "--device", "cpu", "--out", str(chk_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_chk.returncode == 0, f"stdout={proc_chk.stdout}\nstderr={proc_chk.stderr}"
    chk_doc = json.loads((chk_dir / "gate73_check.json").read_text(encoding="utf-8"))
    assert chk_doc["passed"] is True
    assert all(c["passed"] for c in chk_doc["checks"].values())

    dry_dir = tmp_path / "dry_out"
    proc_dry = subprocess.run(
        [sys.executable, str(script), "--dry", "--out", str(dry_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dry.returncode == 0, f"stdout={proc_dry.stdout}\nstderr={proc_dry.stderr}"
    dry_doc = json.loads((dry_dir / "dry_summary.json").read_text(encoding="utf-8"))
    assert dry_doc["passed"] is True
    assert dry_doc["counts"] == {
        "p1a_arms": 18,
        "p1b_arms_2k": 15,
        "p1b_arms_4k": 9,
        "p2_arms": 18,
        "p3b_arms": 4,
    }
    assert dry_doc["targets"] == [["2k_30gd", "af3"], ["2k_30gd", "boltz2"], ["4k_10fd", "af3"]]

    md = g73.render_gate73_markdown({"commit": "abc1234", "hostname": "cpu", "device": "cpu"})
    assert "# Gate 73: DiagExcised Blackwell NVFP4 Co-Design Scientific Proof" in md


def test_scatter_qself_inplace_vectorized_empty_boundary_and_dtype() -> None:
    """Verify vectorized _scatter_qself_inplace handles empty masks, boundary clamping, and dtype casts."""
    torch.manual_seed(744)
    r_c, h, n, d = 3, 2, 12, 8
    width = 2
    offsets = torch.arange(-width, width + 1, dtype=torch.long)  # [-2, -1, 0, 1, 2]
    row_pos = torch.tensor([0, 5, n - 1], dtype=torch.long)  # includes both boundaries 0 and N-1
    q_self_raw = row_pos[:, None] + offsets[None, :]
    q_self_inb = (q_self_raw >= 0) & (q_self_raw < n)
    q_self_idx = q_self_raw.clamp(0, n - 1)

    out_base = torch.randn(r_c, h, n, d, dtype=torch.bfloat16)
    o_self = torch.randn(r_c, h, offsets.numel(), d, dtype=torch.float32)

    # 1. All-False empty mask must leave out completely untouched.
    out_empty = out_base.clone()
    g73._scatter_qself_inplace(out_empty, o_self, q_self_idx, torch.zeros_like(q_self_inb))
    assert torch.equal(out_empty, out_base)

    # 2. Boundary rows (0 and N-1): only in-bounds positions updated, out-of-bounds clamped indices NOT written.
    out_vec = out_base.clone()
    g73._scatter_qself_inplace(out_vec, o_self, q_self_idx, q_self_inb)

    out_ref = out_base.clone()
    for ri in range(r_c):
        for mi in range(offsets.numel()):
            if bool(q_self_inb[ri, mi].item()):
                j_pos = int(q_self_idx[ri, mi].item())
                out_ref[ri, :, j_pos, :] = o_self[ri, :, mi, :].to(out_ref.dtype)
    assert out_vec.dtype == torch.bfloat16
    assert torch.equal(out_vec, out_ref)


def test_compute_pair_residual_oracle_stats_matches_2limb_and_chunk_invariance() -> None:
    """Verify zero-sync compute_pair_residual_oracle_stats matches quant_nvfp4_2limb_t16 and is chunk-invariant."""
    torch.manual_seed(745)
    n = 48  # 3 tiles of 16 -> tests multi-chunk invariance (chunk_rows=16 vs 48)
    z = torch.randn(n, n, 128, dtype=torch.float32)
    idx = torch.arange(n)
    z[idx, idx] *= 80.0  # diagonal spike must be excluded by off-diagonal mask
    pm = torch.ones(n, n, dtype=torch.bool)
    pm[44:, :] = False
    pm[:, 44:] = False

    st_c16 = g73.compute_pair_residual_oracle_stats(z, pm, chunk_rows=16)
    st_c48 = g73.compute_pair_residual_oracle_stats(z, pm, chunk_rows=48)
    assert st_c16 == st_c48

    off_v = pm & (idx[:, None] != idx[None, :])
    _, ref_st = g73.quant_nvfp4_2limb_t16(z, valid=off_v, return_stats=True)
    assert st_c48["rho_l2_z"] == pytest.approx(ref_st["l2_residual_ratio"], abs=1e-5)
    assert st_c48["rho_linf_z_med"] == pytest.approx(ref_st["linf_g_ratio"], abs=1e-5)


def test_p3_cell_subprocess_timeout_writes_status_and_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TimeoutExpired in _run_p3_cell_subprocess records status='timeout' + logs cleanly without crashing."""
    cell_dir = tmp_path / "cell"
    args = g73.build_parser().parse_args([
        "--stage", "p3", "--cell-timeout-s", "1.5", "--device", "cpu", "--out", str(tmp_path),
    ])
    arm = g73.build_p3b_arm("adaptive_winner_p_star")
    case = type("CaseStub", (), {
        "name": "2k_30gd",
        "pdb_id": "30gd",
        "tokens": 2048,
        "af3_batch": tmp_path / "batch.pkl.zst",
        "boltz2_batch": None,
        "fold_input": None,
        "reference_cif": tmp_path / "ref.cif",
        "batch_for": lambda self, model: self.af3_batch if model == "af3" else self.boltz2_batch,
    })()
    wl = {"recycles": 10, "steps": 200, "samples": 5}

    def _raise_timeout(cmd: list[str], **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.5, output=b"partial stdout", stderr=b"partial stderr")

    monkeypatch.setattr(g73.subprocess, "run", _raise_timeout)
    doc = g73._run_p3_cell_subprocess(args, "af3", arm, case, wl, cell_dir)
    assert doc["status"] == "timeout"
    assert doc["failure_class"] == "timeout"
    assert "TimeoutExpired" in doc["first_error_line"]
    assert (cell_dir / "stdout.log").read_text(encoding="utf-8") == "partial stdout"
    assert (cell_dir / "stderr.log").read_text(encoding="utf-8") == "partial stderr"
    saved = json.loads((cell_dir / "status.json").read_text(encoding="utf-8"))
    assert saved["status"] == "timeout"


def test_stage_score_cli_monlib_guard_and_p3b_oracle_verdict_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --stage score CLI, --score-python parsing, MonLib completed guard, and P3-B oracle verdict flags."""
    parsed = g73.build_parser().parse_args([
        "--stage", "score",
        "--score-python", "/tmp/bioir_py",
        "--monlib", "/tmp/monlib",
        "--out", str(tmp_path),
    ])
    assert parsed.stage == "score"
    assert parsed.score_python == Path("/tmp/bioir_py")
    assert parsed.monlib == Path("/tmp/monlib")

    def _row(
        model: str,
        arm: str,
        *,
        tm: float,
        lddt: float,
        dq: float,
        rmsd: float | None,
        geom_status: str = "ok",
        clashes: int = 2,
        bonds: int = 0,
        angles: int = 1,
    ) -> dict[str, Any]:
        return {
            "model": model,
            "case": "2k_30gd",
            "seed": 1,
            "arm": arm,
            "status": "fit",
            "coords_finite": True,
            "geometry_status": geom_status,
            "tm_score": tm,
            "tm_delta_vs_control": None if arm == "control_bf16" else round(tm - 0.90, 4),
            "lddt": lddt,
            "lddt_delta_vs_control": None if arm == "control_bf16" else round(lddt - 0.88, 4),
            "dockq_status": "ok",
            "dockq_global": dq,
            "dockq_delta_vs_control": None if arm == "control_bf16" else round(dq - 0.80, 4),
            "coord_rmsd_vs_control": rmsd,
            "clashes_top": clashes,
            "bond_outliers_top": bonds,
            "angle_outliers_top": angles,
        }

    # Scenario 1: adaptive_winner & l2_channel PASS while matched_random FAILS (proves oracle selectivity!).
    rows_selective = [
        _row("af3", "control_bf16", tm=0.90, lddt=0.88, dq=0.80, rmsd=None),
        _row("af3", "adaptive_winner_p_star", tm=0.896, lddt=0.876, dq=0.795, rmsd=0.42),
        _row("af3", "l2_channel_p20_unified", tm=0.895, lddt=0.875, dq=0.792, rmsd=0.51),
        _row("af3", "matched_random_p_star", tm=0.810, lddt=0.800, dq=0.650, rmsd=3.80),
    ]
    v_sel = g73.evaluate_gate73_p3b_verdict(
        rows_selective,
        selection={"best_block_policy": "l2_residual_block", "p_star": 0.20},
        p2_triattn_mode="de_hybrid_fp8qk_nvfp4pv_w4",
    )
    assert v_sel["adaptive_winner_pass"] is True
    assert v_sel["l2_channel_unified_pass"] is True
    assert v_sel["matched_random_pass"] is False
    assert v_sel["p3_candidates_pass"] is True
    assert v_sel["oracle_beats_random"] is True
    assert v_sel["oracle_beats_random_by_cell"] == {"af3/2k_30gd": True}
    assert v_sel["control_geometry_ok"] is True

    md_p3 = g73.render_gate73_markdown({
        "commit": "abc1234",
        "hostname": "cpu",
        "device": "cpu",
        "p3": {
            "selection": {"best_block_policy": "l2_residual_block", "p_star": 0.20},
            "p2_triattn_mode": "de_hybrid_fp8qk_nvfp4pv_w4",
            "p3b_verdict": v_sel,
            "p3b_rows": rows_selective,
        },
    })
    assert "adaptive_winner_pass=True" in md_p3
    assert "matched_random_pass=False" in md_p3
    assert "oracle_beats_random=True" in md_p3

    # Scenario 2: One cell has failed control geometry -> candidate pass flags must be False.
    rows_broken_ctrl = rows_selective + [
        _row("boltz2", "control_bf16", tm=0.90, lddt=0.88, dq=0.80, rmsd=None, geom_status="missing_gemmi"),
        _row("boltz2", "adaptive_winner_p_star", tm=0.899, lddt=0.879, dq=0.799, rmsd=0.30),
    ]
    v_broken = g73.evaluate_gate73_p3b_verdict(rows_broken_ctrl)
    assert v_broken["adaptive_winner_pass"] is False
    assert v_broken["l2_channel_unified_pass"] is False
    assert v_broken["control_geometry_ok"] is False

    # _control_monlib_geometry_ok guard.
    assert g73._control_monlib_geometry_ok(rows_selective, Path("/tmp/monlib")) is True
    assert g73._control_monlib_geometry_ok(rows_broken_ctrl, Path("/tmp/monlib")) is False
    assert g73._control_monlib_geometry_ok(rows_broken_ctrl, None) is True

    # run_stage_score must NOT set completed=True if --monlib was passed and control geometry_status != "ok".
    out_dir = tmp_path / "score_run"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate73_p3.json").write_text(
        json.dumps({
            "gate": "gate73",
            "stage": "p3",
            "completed": False,
            "case": "2k_30gd",
            "models": ["af3"],
            "selection": {"best_block_policy": "l2_residual_block", "p_star": 0.20},
            "p2_triattn_mode": "de_hybrid_fp8qk_nvfp4pv_w4",
            "p3b_statuses": {"af3/control_bf16/2k_30gd": "fit"},
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(g73.bench_driver, "discover_cases", lambda **kw: [type("C", (), {"name": "2k_30gd"})()])
    monkeypatch.setattr(g73.gate70, "augment_rows_with_records_and_dockq", lambda rows, **kw: list(rows))

    rows_bad_geom = [
        _row("af3", "control_bf16", tm=0.90, lddt=0.88, dq=0.80, rmsd=None, geom_status="skipped_no_gemmi"),
        _row("af3", "adaptive_winner_p_star", tm=0.896, lddt=0.876, dq=0.795, rmsd=0.42, geom_status="skipped_no_gemmi"),
    ]
    monkeypatch.setattr(g73.bench_driver, "_score_and_aggregate", lambda **kw: {"rows": rows_bad_geom})
    s_args = g73.build_parser().parse_args([
        "--stage", "score", "--models", "af3", "--cases", "2k_30gd",
        "--monlib", "/tmp/monlib", "--device", "cpu", "--out", str(out_dir),
    ])
    res_bad = g73.run_stage_score(s_args)
    assert res_bad["completed"] is False
    assert (out_dir / "gate73_p3_verdict.json").is_file()

    # Once re-scored with gemmi (geometry_status == "ok"), completed flips to True.
    monkeypatch.setattr(g73.bench_driver, "_score_and_aggregate", lambda **kw: {"rows": rows_selective})
    res_ok = g73.run_stage_score(s_args)
    assert res_ok["completed"] is True
    assert res_ok["p3b_verdict"]["adaptive_winner_pass"] is True
    assert res_ok["p3b_verdict"]["oracle_beats_random"] is True
