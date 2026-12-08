"""CPU unit tests for Gate 64 (1D row/col peeling, softmax clipping, and 2D 16x16 tile transforms)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate64_peeling_and_2d_transform_probe as g64
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _fp32_attn
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import hadamard_matrix
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload
from src.kernels.fused_linear import layer_norm_linear
from src.kernels.primitives import linear
from src.models.af3 import blocks as af3_blocks
from src.models.af3 import diffusion as af3_diffusion
from src.models.boltz2 import atom_attention as boltz2_atom_attn
from src.models.boltz2 import diffusion as boltz2_dm
from src.stacks import gpu as trunk_gpu


@pytest.mark.parametrize("builder", [g64.dct_matrix, g64.haar_matrix, hadamard_matrix])
@pytest.mark.parametrize("n", [32, 20])
def test_orthonormal_2d_tile_roundtrip(builder, n: int) -> None:
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((4, n, n), generator=gen, dtype=torch.float32)
    mat = builder(16, torch.device("cpu")) if builder is hadamard_matrix else builder(16, device="cpu")
    eye = torch.eye(16, dtype=torch.float32)
    assert float((mat @ mat.t() - eye).abs().max().item()) < 1e-5

    y_pad = g64.transform_2d_tiles(x, mat, inverse=False)
    nt = math.ceil(n / 16)
    assert y_pad.shape == (4, nt * 16, nt * 16)
    x_rec = g64.transform_2d_tiles(y_pad, mat, inverse=True, n=n)
    assert x_rec.shape == (4, n, n)
    assert float((x_rec - x).abs().max().item()) < 1e-5


@pytest.mark.parametrize("mode", g64.PEEL_MODES)
@pytest.mark.parametrize("mask_mode", ["where", "additive"])
def test_peeling_and_tile_mean_attention_identity(mode: str, mask_mode: str) -> None:
    gen = torch.Generator().manual_seed(11)
    n, r_cnt, h, d = 20, 6, 4, 16
    q = torch.randn((r_cnt, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    k = torch.randn((r_cnt, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    v = torch.randn((r_cnt, h, n, d), generator=gen, dtype=torch.float32) * 0.4
    bias = torch.randn((h, n, n), generator=gen, dtype=torch.float32) * 2.5
    km = torch.ones((r_cnt, n), dtype=torch.bool)
    km[:, 17:] = False

    ref = _fp32_attn(q, k, v, bias, km, mask_mode=mask_mode)

    c_j, b_pure = g64.peel_1d_row_col(bias, mode)
    out_rc = _fp32_attn(q, k, v, c_j + b_pure, km, mask_mode=mask_mode)
    assert float((out_rc - ref).abs().max().item()) < 1e-5

    t_means, res_tile = g64.peel_tile_mean(b_pure, tile_size=16)
    assert t_means.shape == (h, 2, 2)
    b_re = c_j + g64.expand_tile_means(t_means, n, tile_size=16) + res_tile
    out_tile = _fp32_attn(q, k, v, b_re, km, mask_mode=mask_mode)
    assert float((out_tile - ref).abs().max().item()) < 1e-5


def test_column_dominated_bias_anatomy_and_2bit_win() -> None:
    gen = torch.Generator().manual_seed(19)
    n, h, d = 64, 4, 16
    q = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.35
    k = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.35
    v = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.35
    row_eff = torch.randn((h, n, 1), generator=gen, dtype=torch.float32) * 4.0
    col_eff = torch.randn((h, 1, n), generator=gen, dtype=torch.float32) * 8.0
    res_2d = torch.randn((h, n, n), generator=gen, dtype=torch.float32) * 0.15
    bias = row_eff + col_eff + res_2d

    res = g64.evaluate_peeling_and_2d_transforms(q, k, v, bias, None, mask_mode="additive", seed=5)
    assert res["anatomy"]["col_mean_of_rc_energy_frac"] > 0.90

    raw_u2 = res["arms"]["u2_max_g32"]["vs_bias_null"]["worst_ratio"]
    peel_u2 = res["arms"]["rc_row_col_mean_u2_g32"]["vs_bias_null"]["worst_ratio"]
    assert peel_u2 < raw_u2


def test_smooth_2d_dct_lowfreq_and_peak_anchored_quant() -> None:
    gen = torch.Generator().manual_seed(23)
    n, h = 32, 4
    idx = torch.arange(n, dtype=torch.float32)
    ang_i = (2.0 * math.pi * idx[:, None]) / 16.0
    ang_j = (2.0 * math.pi * idx[None, :]) / 16.0
    smooth = (torch.cos(ang_i) + torch.sin(ang_j))[None].expand(h, n, n).contiguous()

    m_dct = g64.dct_matrix(16, device="cpu")
    rec_4x4, keep_frac = g64.eval_2d_transform_arm(smooth, torch.zeros((h, 1, n)), m_dct, "lowfreq_4x4")
    assert keep_frac == pytest.approx(16.0 / 256.0)
    assert float((rec_4x4 - smooth).norm().item() / smooth.norm().item()) < 0.15

    x = torch.randn((h, n, n), generator=gen, dtype=torch.float32) * 5.0
    row_max = x.amax(dim=-1, keepdim=True)
    for bits in (2, 3, 4):
        q_x = g64.quant_uint_max_anchored(x, bits=bits, group_size=32)
        assert float((q_x.amax(dim=-1, keepdim=True) - row_max).abs().max().item()) < 1e-6


def test_softmax_clipping_recovers_negative_outlier_bias() -> None:
    gen = torch.Generator().manual_seed(31)
    n, h, d = 32, 4, 16
    q = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.3
    k = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.3
    v = torch.randn((1, h, n, d), generator=gen, dtype=torch.float32) * 0.3
    bias = torch.randn((h, n, n), generator=gen, dtype=torch.float32) * 1.2
    bias[:, :, -1] = -80.0

    ref = _fp32_attn(q, k, v, bias, None, mask_mode="additive")
    b_clip16 = (bias - bias.amax(dim=-1, keepdim=True)).clamp(min=-16.0)
    out_clip16 = _fp32_attn(q, k, v, b_clip16, None, mask_mode="additive")
    assert float((out_clip16 - ref).abs().max().item()) < 1e-6

    res = g64.evaluate_peeling_and_2d_transforms(q, k, v, bias, None, mask_mode="additive", seed=9)
    assert res["anatomy"]["neg_tail_frac_d16"] == pytest.approx(1.0 / n, abs=1e-3)

    arms = res["arms"]
    assert (
        arms["clip_d12_u3_g32"]["vs_bias_null"]["worst_ratio"]
        < arms["clip_d16_u3_g32"]["vs_bias_null"]["worst_ratio"]
        < arms["u3_max_g32"]["vs_bias_null"]["worst_ratio"]
    )
    assert (
        arms["clip_d12_u4_g32"]["vs_bias_null"]["worst_ratio"]
        < arms["clip_d16_u4_g32"]["vs_bias_null"]["worst_ratio"]
        < arms["u4_max_g32"]["vs_bias_null"]["worst_ratio"]
    )
    assert arms["clip_d12_u4_g32"]["vs_bias_null"]["worst_ratio"] < (
        arms["u4_max_g32"]["vs_bias_null"]["worst_ratio"] * 0.25
    )


def test_dry_cli_and_hook_symbols(tmp_path: Path) -> None:
    out_dir = tmp_path / "g64_dry"
    rc = g64.main(["--dry", "--out-dir", str(out_dir), "--seed", "3"])
    assert rc == 0
    out_file = out_dir / "gate64_results.json"
    assert out_file.is_file()
    data = json.loads(out_file.read_text())
    assert data["gate"] == "gate64"
    assert data["mode"] == "dry"
    assert data["passed"] is True
    dry_m = data["models"]["synthetic_dry"]
    assert set(dry_m["triattn_summary"]["arms"]) == set(dry_m["diffusion_summary"]["arms"])
    assert "rc_row_col_mean_noq" in dry_m["triattn_summary"]["arms"]
    assert dry_m["triattn_summary"]["arms"]["rc_row_col_mean_noq"]["bias_worst_ratio_max"] < 0.05

    off = _boltz2_probe_offload()
    assert off is not None
    ta_caps, wrapped_stack, wrapped_ta = g64._make_triattn_wrappers(frozenset({0}), 8)
    assert isinstance(ta_caps, list) and callable(wrapped_stack) and callable(wrapped_ta)
    for fn in (
        af3_blocks.adaptive_layernorm,
        linear,
        layer_norm_linear,
        af3_diffusion.self_attention,
        boltz2_dm.diffusion_transformer_layer,
        boltz2_atom_attn.adaln,
        boltz2_atom_attn._linear,
        trunk_gpu.pairformer_stack,
        trunk_gpu.triangle_attention,
    ):
        assert callable(fn)
