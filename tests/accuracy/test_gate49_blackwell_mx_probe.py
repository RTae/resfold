"""Unit tests for Gate 49 Blackwell MX Trunk + Diffusion Level-3 accuracy harness."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import attention_input_error as aie
from benchmarks.accuracy import gate49_blackwell_mx_probe as g49
from src.kernels.primitives import gated_linear_unit, linear
from src.models.af3.diffusion import noise_levels


def test_u8_max_anchored_matches_canonical_attention_input_error():
    g = torch.Generator().manual_seed(4901)
    # Test non-multiple-of-32 tail length with valid_k mask and extreme outlier inside masked keys!
    bias = torch.randn((4, 37, 70), generator=g, dtype=torch.bfloat16) * 3.0
    valid_k = torch.arange(70) < 58
    bias[:, :, 58:] = 500.0  # masked key garbage must never distort valid-key group scales

    ref = aie.int8_max_anchored(bias.float(), 1, 32, valid_k=valid_k).to(torch.bfloat16)
    got = g49.quant_u8_max_anchored_1x32(bias, valid_k=valid_k)

    assert got.dtype == torch.bfloat16
    assert torch.equal(got[:, :, :58], ref[:, :, :58])
    # Masked tail preserves original input untouched
    assert torch.equal(got[:, :, 58:], bias[:, :, 58:])


def test_mx_attention_core_exact_identity_and_four_operand_quantization():
    g = torch.Generator().manual_seed(4902)
    band, h, n, d = 6, 4, 64, 32
    q = torch.randn((band, h, n, d), generator=g, dtype=torch.bfloat16) * 0.5
    k = torch.randn((band, h, n, d), generator=g, dtype=torch.bfloat16) * 0.5
    v = torch.randn((band, h, n, d), generator=g, dtype=torch.bfloat16) * 0.5
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 1.5
    key_mask = torch.arange(n)[None].expand(band, n) < 50
    # Put huge garbage in masked V tokens to prove V masking prevents scale corruption!
    v_dirty = v.clone()
    v_dirty[:, :, 50:, :] = 1e4

    o_clean = g49.mx_attention_core(q, k, v, bias, key_mask, qk_fmt=None, pv_fmt=None, sub_band=2)
    o_dirty = g49.mx_attention_core(q, k, v_dirty, bias, key_mask, qk_fmt=None, pv_fmt=None, sub_band=4)
    assert torch.equal(o_clean, o_dirty)

    # Verify MXFP8, MXFP6 E2M3, and hybrid MXFP8 QK + NVFP4 PV all run finitely and stay bounded
    o_mx8 = g49.mx_attention_core(q, k, v_dirty, bias, key_mask, qk_fmt="mxfp8_e4m3_1x32", pv_fmt="mxfp8_e4m3_1x32", sub_band=2)
    o_mx6 = g49.mx_attention_core(q, k, v_dirty, bias, key_mask, qk_fmt="mxfp6_e2m3_1x32", pv_fmt="mxfp6_e2m3_1x32", sub_band=2)
    o_hyb = g49.mx_attention_core(q, k, v_dirty, bias, key_mask, qk_fmt="mxfp8_e4m3_1x32", pv_fmt="nvfp4_1x16", sub_band=2)

    for out_t, hi_bound in ((o_mx8, 0.08), (o_mx6, 0.12), (o_hyb, 0.25)):
        assert out_t.shape == o_clean.shape and torch.isfinite(out_t).all()
        rel = float((out_t.float() - o_clean.float()).norm().item() / o_clean.float().norm().item())
        assert 0.001 < rel < hi_bound

    # All-masked padded row must remain finite and exact zero under every MX format (incl. NVFP4)
    km_pad = key_mask.clone()
    km_pad[-1, :] = False
    for qk_f, pv_f in (("mxfp8_e4m3_1x32", "mxfp8_e4m3_1x32"), ("mxfp6_e2m3_1x32", "mxfp6_e2m3_1x32"), ("mxfp8_e4m3_1x32", "nvfp4_1x16")):
        o_pad = g49.mx_attention_core(q, k, v_dirty, bias, km_pad, qk_fmt=qk_f, pv_fmt=pv_f, sub_band=3)
        assert torch.isfinite(o_pad).all()
        assert torch.all(o_pad[-1] == 0.0)


def test_mx_triangle_attention_matches_gpu_reference_both_orientations():
    from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
    from src.ops.weights import TriangleAttentionWeights
    from src.runtime.policy import FastPolicy
    from src.stacks import gpu

    g = torch.Generator().manual_seed(4904)
    n, c, h, d = 40, 16, 4, 32
    hd = h * d
    w = TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, dtype=torch.bfloat16),
        pair_bias=torch.randn((c, h), generator=g, dtype=torch.bfloat16) * 0.1,
        q=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        k=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        v=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        gate=torch.randn((c, hd), generator=g, dtype=torch.bfloat16) * 0.1,
        output=torch.randn((hd, c), generator=g, dtype=torch.bfloat16) * 0.1,
        num_heads=h,
    )
    seq_mask = torch.arange(n) < 34
    pair_mask = (seq_mask[:, None] & seq_mask[None, :]).to(torch.float32)
    pol = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=16)

    for transpose in (False, True):
        act0 = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16) * 0.3
        ref = gpu.triangle_attention(w, act0.clone(), pair_mask, transpose=transpose, policy=pol, conventions=AF3_TRUNK_CONVENTIONS)
        # With u8_max bias only (no QK/PV quant), verify exact orientation wiring stays close to BF16 reference
        got = g49.mx_triangle_attention(
            act0.clone(),
            pair_mask,
            w,
            transpose=transpose,
            policy=pol,
            conventions=AF3_TRUNK_CONVENTIONS,
            qk_fmt=None,
            pv_fmt=None,
            bias_mode="u8_max",
            seq_mask=seq_mask,
        )
        assert got.shape == ref.shape and torch.isfinite(got).all()
        rel_valid = float(
            (got[:34, :34].float() - ref[:34, :34].float()).norm().item()
            / ref[:34, :34].float().norm().item()
        )
        assert rel_valid < 0.005, f"orientation transpose={transpose} drifted on valid tokens: rel={rel_valid}"


def test_diffusion_mx_skips_adaln_384_and_quantizes_768_1536():
    g = torch.Generator().manual_seed(4903)
    stats: dict = {}
    cache: dict = {}

    # AdaLN K=384 must pass through bit-identically untouched
    x_adaln = torch.randn((8, 384), generator=g, dtype=torch.bfloat16)
    w_adaln = torch.randn((384, 768), generator=g, dtype=torch.bfloat16) * 0.1
    ref_adaln = linear(x_adaln, w_adaln)
    got_adaln = g49._mx_linear(linear, x_adaln, w_adaln, fmt="nvfp4_1x16", w_cache=cache, stats=stats)
    assert torch.equal(got_adaln, ref_adaln)
    assert stats["skipped_adaln_calls"] == 1
    assert stats.get("quantized_linear_calls", 0) == 0

    # TokenTransformer K=768 linear and GLU must quantize and cache per format
    x_tok = torch.randn((8, 768), generator=g, dtype=torch.bfloat16) * 0.5
    w_tok = torch.randn((768, 768), generator=g, dtype=torch.bfloat16) * 0.1
    w_glu = torch.randn((768, 2, 1536), generator=g, dtype=torch.bfloat16) * 0.1
    ref_tok = linear(x_tok, w_tok)
    got_nv4 = g49._mx_linear(linear, x_tok, w_tok, fmt="nvfp4_1x16", w_cache=cache, stats=stats)
    got_mx8 = g49._mx_linear(linear, x_tok, w_tok, fmt="mxfp8_e4m3_1x32", w_cache=cache, stats=stats)
    assert not torch.equal(got_nv4, ref_tok)
    assert not torch.equal(got_nv4, got_mx8)
    assert stats["quantized_linear_calls"] == 2
    assert len(cache) == 2

    ref_glu = gated_linear_unit(x_tok, w_glu, "swish")
    got_glu = g49._mx_glu(gated_linear_unit, x_tok, w_glu, "swish", fmt="mxfp8_e4m3_1x32", w_cache=cache, stats=stats)
    assert got_glu.shape == ref_glu.shape and torch.isfinite(got_glu).all()
    assert not torch.equal(got_glu, ref_glu)
    assert stats["quantized_glu_calls"] == 1


def test_diffusion_three_stage_schedule_exact_step_counts():
    arm = g49.GATE49_ARMS["diff_nvfp4_s16_mxfp8_s1"]
    lv = noise_levels(200)
    counts = {"nvfp4_1x16": 0, "mxfp8_e4m3_1x32": 0, None: 0}
    for s in range(200):
        nxt, prev = float(lv[s + 1]), float(lv[s])
        t_hat = prev * (1.8 if nxt > 1.0 else 1.0)
        counts[arm.diff_fmt_for_sigma(t_hat)] += 1
    assert counts["nvfp4_1x16"] == 132
    assert counts["mxfp8_e4m3_1x32"] == 29
    assert counts[None] == 39


def test_gate49_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g49_dry.json"
    rc = g49.main(["--part", "dry-run", "--out-dir", str(tmp_path / "work"), "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate49_blackwell_mx"
    assert len(blob["dry"]["part_a_arms"]) == 5
    assert len(blob["dry"]["part_b_arms"]) == 5
    assert 0.0 < blob["dry"]["u8_bias_rel_err"] < 0.01
    assert 0.0 < blob["dry"]["mx8_triattn_rel_err"] < 0.08
