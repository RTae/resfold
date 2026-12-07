"""CPU unit tests for Gate 60c (Randomized Hadamard TriMul & Weight-Folded R32 TriAttn)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as g60
from benchmarks.accuracy import gate60b_hadamard_trimul_and_exact_triattn_probe as g60b
from benchmarks.accuracy import gate60c_rhadamard_outlier_trimul_and_2stage_triattn as g60c
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.ops.weights import TriangleAttentionWeights


def test_rand_block_hadamard_orthogonality_and_dc_elimination() -> None:
    gen = torch.Generator(device="cpu").manual_seed(5)
    a = torch.randn((4, 10, 70), generator=gen, dtype=torch.float32) * 0.25 + 1.5
    b = torch.randn((4, 14, 70), generator=gen, dtype=torch.float32) * 0.25 + 1.5
    raw_mm = torch.bmm(a, b.transpose(1, 2))
    ar = g60c.rand_block_hadamard(a, 64, seed=42)
    br = g60c.rand_block_hadamard(b, 64, seed=42)
    rot_mm = torch.bmm(ar, br.transpose(1, 2))
    rel_err = (raw_mm - rot_mm).abs().max().item() / raw_mm.abs().max().item()
    assert rel_err < 1e-5

    # Bare H_64 concentrates a constant DC vector into index 0 (high kurtosis); R_64 eliminates DC spike
    dc = torch.ones((2, 8, 128), dtype=torch.float32)
    assert g60._kurtosis(g60b.block_hadamard(dc, 64)) > 30.0
    assert g60._kurtosis(g60c.rand_block_hadamard(dc, 64, seed=42)) < 5.0


def test_trimul_r64_outlier_split_bf16_and_int8_beat_r64_alone() -> None:
    gen = torch.Generator(device="cpu").manual_seed(17)
    n, c = 128, 16
    act = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16) * 0.2
    idx = torch.arange(n)
    # Channel-0 diagonal + off-diagonal spikes survive LayerNorm and create heavy kurtosis
    act[idx, idx, 0] += 30.0
    act[3, 50, 0] -= 30.0
    act[45, 11, 0] += 30.0
    mask = torch.ones((n, n), dtype=torch.bfloat16)
    mask[120:, :] = 0
    mask[:, 120:] = 0

    w_proj = (torch.randn((c, 2 * c), generator=gen) * 0.05).to(torch.bfloat16)
    w_proj[0, :] = 2.0
    w_gate = (torch.randn((c, 2 * c), generator=gen) * 0.05).to(torch.bfloat16)
    w_gate[0, :] = 2.0

    w = TriangleMultiplicationWeights(
        ln_scale=torch.tensor([8.0] + [1.0] * (c - 1), dtype=torch.bfloat16),
        ln_offset=torch.zeros(c, dtype=torch.bfloat16),
        w_projection=w_proj,
        w_gate=w_gate,
        center_scale=torch.ones(c, dtype=torch.bfloat16),
        center_offset=torch.zeros(c, dtype=torch.bfloat16),
        w_output=(torch.randn((c, c), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        w_gating=(torch.randn((c, c), generator=gen) * (c**-0.5)).to(torch.bfloat16),
    )
    res = g60c.evaluate_trimul_iter2(act, mask, w, outgoing=True, fast_variance=True, sample_rows=16, c_chunk=16, seed=1)
    assert res["anatomy"]["kurtosis_r64"] * 3.0 < res["anatomy"]["kurtosis_raw"]
    base_raw = res["arms"]["r64_nvfp4"]["raw_vs_null"]["worst_ratio"]
    assert res["arms"]["r64_nvfp4_dense_2t"]["raw_vs_null"]["worst_ratio"] * 4.0 < base_raw
    assert res["arms"]["r64_top2_bf16_int8row"]["raw_vs_null"]["worst_ratio"] * 5.0 < base_raw
    assert res["arms"]["r64_top2_int8_nvfp4"]["raw_vs_null"]["worst_ratio"] < base_raw * 2.0
    assert res["arms"]["r64_top2_int8_nvfp4"]["block_vs_null"]["pass_rule7"]


def test_r32_triattn_invariance_mask_modes_and_2stage_skip() -> None:
    gen = torch.Generator(device="cpu").manual_seed(31)
    n, c, h, d = 72, 16, 2, 32
    act = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16) * 0.4
    mask = torch.ones((n, n), dtype=torch.bfloat16)
    mask[64:, :] = 0
    mask[:, 64:] = 0

    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, h), generator=gen) * 5.0).to(torch.bfloat16),
        q=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        k=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        v=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        gate=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        output=(torch.randn((h * d, c), generator=gen) * ((h * d) ** -0.5)).to(torch.bfloat16),
        num_heads=h,
    )
    # Exact R_32 orthogonality on Q @ K^T
    q_t = torch.randn((2, 4, 32, 32), generator=gen)
    k_t = torch.randn((2, 4, 32, 32), generator=gen)
    ref_qk = torch.matmul(q_t, k_t.transpose(-1, -2))
    rot_qk = torch.matmul(g60c.rand_block_hadamard(q_t, 32, seed=101), g60c.rand_block_hadamard(k_t, 32, seed=101).transpose(-1, -2))
    assert (ref_qk - rot_qk).abs().max().item() / ref_qk.abs().max().item() < 1e-5

    for mmode in ("where", "additive"):
        res = g60c.evaluate_triattn_iter2(
            act, mask, w_ta, transpose=(mmode == "additive"), fast_variance=True,
            bias_from_untransposed=True, key_mask_swapped=True, mask_mode=mmode,
            sample_rows=8, seed=1, row_chunk=4,
        )
        assert res["qkv_arms"]["qk_int8_r32"]["pass_ruleB"]
        assert 0.0 <= res["fine_oracle_skip_d12"]["oracle_1x16_d12"] <= 1.0

    # Clustered strong negative bias -> stage2 NVFP4 R_32 skips >= 40% cleanly
    act_c = torch.zeros((n, n, c), dtype=torch.bfloat16)
    act_c[:, :16, 0] = 6.0
    act_c[:, 16:, 0] = -6.0
    w_ta_c = TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, dtype=torch.bfloat16),
        pair_bias=torch.cat([torch.full((1, h), 6.0), torch.zeros((c - 1, h))], dim=0).to(torch.bfloat16),
        q=w_ta.q * 0.25,
        k=w_ta.k * 0.25,
        v=w_ta.v,
        gate=w_ta.gate,
        output=w_ta.output,
        num_heads=h,
    )
    res_c = g60c.evaluate_triattn_iter2(
        act_c, mask, w_ta_c, transpose=False, fast_variance=True,
        bias_from_untransposed=True, key_mask_swapped=True, mask_mode="where",
        sample_rows=8, seed=1, row_chunk=4,
    )
    assert res_c["stage2_arms"]["stage2_nvfp4_r32_d12"]["skip_frac"] >= 0.40
    assert res_c["stage2_arms"]["stage2_nvfp4_r32_d12"]["vs_all_null"]["pass_ruleB"]


def test_gate60c_cli_dry_run_writes_valid_json(tmp_path: Path) -> None:
    out_path = tmp_path / "gate60c_dry.json"
    rc = g60c.main(["--dry", "--device", "cpu", "--out", str(out_path)])
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["gate"] == "gate60c"
    assert data["passed"] is True
    dry = data["models"]["synthetic_dry"]
    assert "r64_top2_int8_nvfp4" in dry["trimul_summary"]
    assert "r64_top2_bf16_int8row" in dry["trimul_summary"]
    assert "qk_mxfp8_r32" in dry["triattn_summary"]["qkv"]
    assert "stage2_nvfp4_r32_d12" in dry["triattn_summary"]["stage2"]
    assert "oracle_1x16_d12" in dry["triattn_summary"]["fine_oracle_skip_d12"]
