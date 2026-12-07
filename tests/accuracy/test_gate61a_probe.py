"""CPU unit tests for Gate 61a (INT8 / 4b+4b TriMul Closure & Full INT8 TriAttn)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as g60
from benchmarks.accuracy import gate61a_int8_trunk_l2_and_l4_probe as g61a
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.ops.weights import TriangleAttentionWeights


def test_i4split_pack_unpack_exact_bit_identity() -> None:
    # Exhaustively test all 256 signed int8 values [-128..127] plus random multi-D tensor shapes
    all_vals = torch.arange(-128, 128, dtype=torch.int8).reshape(4, 64)
    hi_p, lo_p = g61a.pack_int8_to_i4split(all_vals)
    assert hi_p.dtype == torch.uint8 and lo_p.dtype == torch.uint8
    assert hi_p.shape == (4, 32) and lo_p.shape == (4, 32)
    restored = g61a.unpack_i4split_to_int8(hi_p, lo_p)
    assert restored.dtype == torch.int8
    assert torch.equal(restored, all_vals)

    gen = torch.Generator(device="cpu").manual_seed(11)
    rand_i8 = torch.randint(-128, 128, (3, 17, 128), generator=gen, dtype=torch.int8)
    assert torch.equal(g61a.unpack_i4split_to_int8(*g61a.pack_int8_to_i4split(rand_i8)), rand_i8)


def test_trimul_iter3_arms_and_i4split_zero_diff() -> None:
    gen = torch.Generator(device="cpu").manual_seed(17)
    n, c = 128, 16
    act = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16) * 0.2
    idx = torch.arange(n)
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
    res = g61a.evaluate_trimul_iter3(act, mask, w, outgoing=True, fast_variance=True, sample_rows=16, c_chunk=16, seed=1)
    assert res["i4split_max_abs_vs_int8_1x64"] == 0.0
    assert res["arms"]["i4split_1x64"]["raw_vs_null"]["worst_ratio"] == res["arms"]["int8_1x64"]["raw_vs_null"]["worst_ratio"]
    assert res["arms"]["int8_1x64"]["block_vs_null"]["pass_rule7"]
    assert res["arms"]["r64_kcol2_bf16_int8row"]["block_vs_null"]["pass_rule7"]
    assert res["arms"]["r64_int4_int4_2t_1x32"]["block_vs_null"]["pass_rule7"]
    # kcol5 includes more BF16 columns so raw error must stay strictly <= unquantized N/A; compare vs raw NVFP4
    assert res["arms"]["r64_kcol5_bf16_int8row"]["raw_vs_null"]["worst_ratio"] <= res["arms"]["r64_top2_bf16_nvfp4_rowscale"]["raw_vs_null"]["worst_ratio"] * 2.0


def test_triattn_iter3_r32_and_p7_vcol() -> None:
    gen = torch.Generator(device="cpu").manual_seed(29)
    n, c, h, d = 72, 16, 2, 32
    act = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16) * 0.4
    mask = torch.ones((n, n), dtype=torch.bfloat16)
    mask[64:, :] = 0
    mask[:, 64:] = 0

    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, h), generator=gen) * 4.0).to(torch.bfloat16),
        q=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        k=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        v=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        gate=(torch.randn((c, h * d), generator=gen) * (c**-0.5)).to(torch.bfloat16),
        output=(torch.randn((h * d, c), generator=gen) * ((h * d) ** -0.5)).to(torch.bfloat16),
        num_heads=h,
    )
    for mmode in ("where", "additive"):
        res = g61a.evaluate_triattn_iter3(
            act, mask, w_ta, transpose=(mmode == "additive"), fast_variance=True,
            bias_from_untransposed=True, key_mask_swapped=True, mask_mode=mmode,
            sample_rows=8, seed=1,
        )
        for arm in ("qk_int8_r32", "qk_int8_r32_p7_vcol", "qk_fp8_r32"):
            assert res["arms"][arm]["pass_rule7"]
        assert res["arms"]["qk_int8_r32_p7_vcol"]["worst_ratio"] < g60.RULE_7_BAR


def test_gate61a_cli_dry_run_writes_valid_json(tmp_path: Path) -> None:
    out_path = tmp_path / "gate61a_dry.json"
    rc = g61a.main(["--dry", "--device", "cpu", "--out", str(out_path)])
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["gate"] == "gate61a"
    assert data["passed"] is True
    assert data["level4"] is None
    dry = data["models"]["synthetic_dry"]
    assert dry["i4split_max_abs_vs_int8_1x64"] == 0.0
    assert set(dry["trimul_summary"]) == {
        "int8_1x64",
        "int8_1x128",
        "r64_int8_1x64",
        "i4split_1x64",
        "r64_kcol2_bf16_int8row",
        "r64_kcol5_bf16_int8row",
        "r64_thresh25_bf16_int8row",
        "r64_int4_int4_2t_1x32",
        "r64_top2_bf16_nvfp4_rowscale",
    }
    assert set(dry["triattn_summary"]) == {
        "qk_int8_r32",
        "qk_int8_r32_p7_vcol",
        "qk_int8_r32_p7_vtile64",
        "qk_int8_r32_p7_vrow",
        "qk_int8_raw_p7_vcol",
        "qk_fp8_r32",
    }
