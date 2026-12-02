"""Unit tests for Gate 45 (Fork Gate: Level-3 AF3 hooks, Symmetry-Split 2D, Diffusion attn_mask fix, Boltz-2 probe)."""

from __future__ import annotations

import torch

from benchmarks.accuracy.gate45_boltz2_and_diff_probe import (
    _tensor_outlier_stats,
    evaluate_boltz2_triattn_layer,
    evaluate_boltz2_trimul_layer,
)
from benchmarks.accuracy.gate45_level3_folds import (
    GATE45_ARMS,
    quant_last_dim_f32,
    quant_symmetry_split_2d,
    quantized_triangle_attention,
    quantized_triangle_multiplication,
    round_custom_fp_f32,
    should_quantize_pass,
)
from benchmarks.accuracy.triop_xray_probe import quant_mx_custom, round_custom_fp
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.ops import triangle as triangle_ops
from src.ops.weights import TriangleAttentionWeights, TriangleMultiplicationWeights
from src.runtime.policy import FastPolicy


def test_round_custom_fp_f32_matches_fp64_reference_on_e2m5():
    g = torch.Generator().manual_seed(45)
    x = torch.randn(4, 32, generator=g) * 1.5
    q64 = round_custom_fp(x, 2, 5, unsigned=False, finite_all=True)
    q32 = round_custom_fp_f32(x, 2, 5, finite_all=True)
    assert torch.allclose(q32, q64, atol=1e-6, rtol=1e-6)

    m64 = quant_mx_custom(x, "mxfp8_e2m5_1x32", 32)
    m32 = quant_last_dim_f32(x, "mxfp8_e2m5_1x32")
    assert torch.allclose(m32, m64, atol=1e-6, rtol=1e-6)
    for fmt in ("mxfp8_e4m3_1x32", "nvfp4_1x16", "int8_1x32", "int4_1x32"):
        qf = quant_last_dim_f32(x, fmt)
        assert qf.shape == x.shape and torch.isfinite(qf).all()


def test_quant_symmetry_split_2d_exact_invariants_and_monotonic_error():
    g = torch.Generator().manual_seed(7)
    n, c, h = 16, 64, 4
    base_s = torch.randn(n, n, c, generator=g)
    base_s = 0.5 * (base_s + base_s.transpose(0, 1))
    base_a = torch.randn(n, n, c, generator=g) * 0.08
    base_a = 0.5 * (base_a - base_a.transpose(0, 1))
    z = base_s + base_a
    valid = torch.ones(n, n, dtype=torch.bool)
    valid[-2:, :] = False
    valid[:, -2:] = False

    zq = quant_symmetry_split_2d(z, valid, sym_fmt="int8_1x32", anti_fmt="int4_1x32", channels_last=True)
    # Valid interior reconstructs closer than dropping A completely
    err_split = (zq[:14, :14] - z[:14, :14]).pow(2).mean().sqrt().item()
    err_sym_only = (base_s[:14, :14] - z[:14, :14]).pow(2).mean().sqrt().item()
    assert err_split < 0.25 * err_sym_only
    # Padding positions untouched
    assert torch.equal(zq[-2:, :], z[-2:, :])

    # [H, N, N] bias path
    b_s = torch.randn(h, n, n, generator=g)
    b_s = 0.5 * (b_s + b_s.transpose(-1, -2))
    b_a = torch.randn(h, n, n, generator=g) * 0.05
    b_a = 0.5 * (b_a - b_a.transpose(-1, -2))
    b = b_s + b_a
    bq = quant_symmetry_split_2d(b, valid, sym_fmt="int8_1x32", anti_fmt="int4_1x32", channels_last=False)
    err_b_split = (bq[:, :14, :14] - b[:, :14, :14]).pow(2).mean().sqrt().item()
    err_b_sym = (b_s[:, :14, :14] - b[:, :14, :14]).pow(2).mean().sqrt().item()
    assert err_b_split < 0.35 * err_b_sym


def test_quantized_triop_mirrors_are_bit_exact_when_disabled():
    g = torch.Generator().manual_seed(11)
    n, c, h, d = 16, 32, 4, 8
    act = torch.randn(n, n, c, generator=g)
    mask = torch.ones(n, n)
    pol = FastPolicy(backend="torch", dtype=torch.float32)

    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c), ln_offset=torch.zeros(c),
        w_projection=torch.randn(c, 2 * c, generator=g) * 0.1,
        w_gate=torch.randn(c, 2 * c, generator=g) * 0.1,
        center_scale=torch.ones(c), center_offset=torch.zeros(c),
        w_output=torch.randn(c, c, generator=g) * 0.1,
        w_gating=torch.randn(c, c, generator=g) * 0.1,
    )
    for outgoing in (True, False):
        ref = triangle_ops.triangle_multiplication(
            act.clone(), mask, w_tm, outgoing=outgoing, band_rows=None, contraction="triton",
            backend="torch", fast_variance=True,
        )
        got = quantized_triangle_multiplication(
            act.clone(), mask, w_tm, outgoing=outgoing, policy=pol, conventions=AF3_TRUNK_CONVENTIONS, fmt=None
        )
        assert torch.equal(got, ref)
        got_q = quantized_triangle_multiplication(
            act.clone(), mask, w_tm, outgoing=outgoing, policy=pol, conventions=AF3_TRUNK_CONVENTIONS,
            fmt="mxfp8_e2m5_1x32",
        )
        assert torch.isfinite(got_q).all()

    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c), norm_offset=torch.zeros(c),
        pair_bias=torch.randn(c, h, generator=g) * 0.1,
        q=torch.randn(c, h * d, generator=g) * 0.1,
        k=torch.randn(c, h * d, generator=g) * 0.1,
        v=torch.randn(c, h * d, generator=g) * 0.1,
        gate=torch.randn(c, h * d, generator=g) * 0.1,
        output=torch.randn(h * d, c, generator=g) * 0.1,
        num_heads=h,
    )
    for transpose in (False, True):
        ref = triangle_ops.triangle_attention(
            act.clone(), mask, w_ta, transpose=transpose, band_rows=8, backend="torch",
            **AF3_TRUNK_CONVENTIONS.triangle_attention(),
        )
        got = quantized_triangle_attention(
            act.clone(), mask, w_ta, transpose=transpose, policy=pol, conventions=AF3_TRUNK_CONVENTIONS,
            qkv_fmt=None, bias_mode="none",
        )
        assert torch.equal(got, ref)
        got_q = quantized_triangle_attention(
            act.clone(), mask, w_ta, transpose=transpose, policy=pol, conventions=AF3_TRUNK_CONVENTIONS,
            qkv_fmt="mxfp8_e2m5_1x32", bias_mode="fmt", bias_fmt="mxfp8_e2m5_1x32",
        )
        assert torch.isfinite(got_q).all()


def test_h5_arm_schedules_protect_pass0_and_polish_passes_9_10():
    for aname in ("h5_mxfp8_p0_pol2", "h5_nvfp4_p0_pol2", "h5_int8_p0_pol2"):
        arm = GATE45_ARMS[aname]
        assert not should_quantize_pass(arm, 0)
        for p in range(1, 9):
            assert should_quantize_pass(arm, p)
        assert not should_quantize_pass(arm, 9)
        assert not should_quantize_pass(arm, 10)
    assert not should_quantize_pass(GATE45_ARMS["control_bf16"], 5)
    assert should_quantize_pass(GATE45_ARMS["e2m5_full"], 0)
    assert should_quantize_pass(GATE45_ARMS["e2m5_full"], 10)


def test_diffusion_attn_mask_sign_fix_routes_softmax_to_valid_tokens_only():
    seq_mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    attn_mask = (1e9 * (seq_mask.to(torch.float32) - 1.0))[None, None, :]
    assert torch.all(attn_mask[0, 0, :4] == 0.0)
    assert torch.all(attn_mask[0, 0, 4:] == -1e9)
    probs = torch.softmax(torch.zeros(1, 4, 6) + attn_mask, dim=-1)
    assert float(probs[:, :, 4:].abs().max().item()) == 0.0
    assert torch.allclose(probs[:, :, :4], torch.full((1, 4, 4), 0.25))


def test_boltz2_evaluators_smoke_on_synthetic_cpu():
    g = torch.Generator().manual_seed(23)
    n, c, h, d = 16, 32, 4, 8
    z = torch.randn(n, n, c, generator=g)
    z = 0.9 * (0.5 * (z + z.transpose(0, 1))) + 0.1 * z
    mask = torch.ones(n, n)
    mask[-2:, :] = 0.0
    mask[:, -2:] = 0.0

    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c), norm_offset=torch.zeros(c),
        pair_bias=torch.randn(c, h, generator=g) * 0.2,
        q=torch.randn(c, h * d, generator=g) * 0.2,
        k=torch.randn(c, h * d, generator=g) * 0.2,
        v=torch.randn(c, h * d, generator=g) * 0.2,
        gate=torch.randn(c, h * d, generator=g) * 0.2,
        output=torch.randn(h * d, c, generator=g) * 0.2,
        num_heads=h,
    )
    idx = torch.arange(14)
    stats = _tensor_outlier_stats(z, idx[::2], idx)
    assert stats["ch_max_med"] > 0.0 and stats["row_max_med"] > 0.0 and stats["kurtosis"] > 0.0

    ta_res = evaluate_boltz2_triattn_layer(z, mask, w_ta, transpose=False, sample_rows=8)
    assert ta_res["b_symmetry"]["sym_energy_share"] > 0.9
    assert "mxfp8_e2m5_1x32" in ta_res["h1_qk_arms"]
    assert "sym_int8_max__anti_int4_1x32" in ta_res["h4_bias_split_arms"]

    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c), ln_offset=torch.zeros(c),
        w_projection=torch.randn(c, 2 * c, generator=g) * 0.2,
        w_gate=torch.randn(c, 2 * c, generator=g) * 0.2,
        center_scale=torch.ones(c), center_offset=torch.zeros(c),
        w_output=torch.randn(c, c, generator=g) * 0.2,
        w_gating=torch.randn(c, c, generator=g) * 0.2,
    )
    tm_res = evaluate_boltz2_trimul_layer(z, mask, w_tm, outgoing=True, sample_rows=8)
    assert "mxfp8_e2m5_1x32" in tm_res["h1_trimul_arms"]
    assert "fp8_e2m5_1x32" in tm_res["h1_trimul_arms"]
