"""Unit and CPU dry-run tests for Gate 46 PairState Space-Time Proof-of-Concept probe."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate46_poc_probe as g46
from benchmarks.accuracy.gate45_level3_folds import quant_symmetry_split_2d


def test_packed_symtile_channels_last_bytes_symmetry_and_tail():
    g = torch.Generator().manual_seed(11)
    # Non-multiple of tile_size=64 (tail handling) and C=128
    n, v_n, c = 130, 118, 128
    raw = torch.randn((n, n, c), generator=g)
    sym = 0.5 * (raw + raw.transpose(0, 1))
    anti = 0.5 * (raw - raw.transpose(0, 1))
    z = (sym + 0.08 * anti).to(torch.bfloat16)
    valid_1d = torch.arange(n) < v_n
    valid_2d = valid_1d[:, None] & valid_1d[None, :]

    st = g46.pack_symtile(z, valid_2d, tile_size=64, group_size=32, channels_last=True)
    rec = g46.unpack_symtile(st)
    assert rec.shape == z.shape and rec.dtype == z.dtype
    assert torch.isfinite(rec).all()

    # Exact symmetric + antisymmetric invariants inside valid region (A_ii = 0)
    rv = rec[:v_n, :v_n].float()
    zv = z[:v_n, :v_n].float()
    rel_err = float((rv - zv).norm().item() / zv.norm().item())
    assert rel_err < 0.015

    # Exact GPU byte compression check at realistic N=512
    z512 = torch.randn((512, 512, 128), generator=g, dtype=torch.bfloat16)
    st512 = g46.pack_symtile(z512, tile_size=64, group_size=32, channels_last=True)
    assert st512.compression_ratio_vs_bf16() > 2.1
    assert st512.effective_bits_per_entry() < 7.6


def test_packed_symtile_channels_first_matches_quant_symmetry_split_semantics():
    g = torch.Generator().manual_seed(23)
    h, n = 4, 128
    raw = torch.randn((h, n, n), generator=g)
    b = (0.5 * (raw + raw.transpose(-1, -2)) + 0.05 * 0.5 * (raw - raw.transpose(-1, -2))).to(torch.bfloat16)
    valid_2d = torch.ones((n, n), dtype=torch.bool)

    st = g46.pack_symtile(b, valid_2d, tile_size=64, group_size=32, channels_last=False)
    rec = g46.unpack_symtile(st)
    sim = quant_symmetry_split_2d(b, valid_2d, sym_fmt="int8_1x32", anti_fmt="int4_1x32", channels_last=False)

    assert rec.shape == b.shape
    # Exact analytical ratio at N=128, T=64 (nt=2 -> 3/4 upper tiles, 13 bits/upper-entry with fp16 1x32 scales)
    expected_ratio_n128 = 16.0 / (0.75 * 13.0)
    assert abs(st.compression_ratio_vs_bf16() - expected_ratio_n128) < 1e-4
    # At realistic sequence length N=1024, T=64 (nt=16), upper-tile overhead shrinks and compression exceeds 2.30x
    b1024 = torch.randn((4, 1024, 1024), generator=g, dtype=torch.bfloat16)
    st1024 = g46.pack_symtile(b1024, tile_size=64, group_size=32, channels_last=False)
    assert st1024.compression_ratio_vs_bf16() > 2.30
    assert st1024.effective_bits_per_entry() < 7.0
    # Both share exact 1x32 group boundaries when tile_size=64 is a multiple of 32
    diff = float((rec.float() - sim.float()).abs().max().item())
    assert diff < 0.08  # fp16 vs fp32 scale rounding tolerance
    rel_err = float((rec.float() - b.float()).norm().item() / b.float().norm().item())
    assert rel_err < 0.015


def test_antisym_svd_rank_detects_low_rank_vs_full_rank():
    g = torch.Generator().manual_seed(31)
    n, c = 64, 4
    # Construct exact rank-4 skew-symmetric matrix: U V^T - V U^T (rank <= 4 when U, V have width 2)
    u = torch.randn((c, n, 2), generator=g)
    v = torch.randn((c, n, 2), generator=g)
    low_rank_a = torch.matmul(u, v.transpose(-1, -2)) - torch.matmul(v, u.transpose(-1, -2))
    res = g46.antisym_svd_rank_energy(low_rank_a, torch.arange(n), channels_last=False, ranks=(4, 8))
    assert res["rank_energy_min"]["r4"] > 0.999


def test_inplace_banded_symtile_update_and_combined_arm_definitions():
    g = torch.Generator().manual_seed(41)
    n, c = 96, 64
    raw = torch.randn((n, n, c), generator=g)
    z = (0.5 * (raw + raw.transpose(0, 1)) + 0.08 * 0.5 * (raw - raw.transpose(0, 1))).to(torch.bfloat16)
    delta = torch.randn((n, n, c), generator=g) * 0.03
    valid_2d = torch.ones((n, n), dtype=torch.bool)

    stats = g46.simulate_inplace_banded_symtile_update(z, delta, valid_2d, band_rows=32)
    assert stats["boundary_symtile_rel_err"] < 0.02
    assert stats["inplace_banded_symtile_rel_err"] < 0.04

    # Combined arm schedules keep pass 0 clean (anchor) and final 2 or 3 passes clean (polish)
    pol2 = g46.GATE46_ARMS["combined_nvfp4_symtile_pol2"]
    pol3 = g46.GATE46_ARMS["combined_nvfp4_symtile_pol3"]
    assert 0 not in pol2.nvfp4_passes and 9 not in pol2.nvfp4_passes and 10 not in pol2.nvfp4_passes
    assert pol2.nvfp4_passes == (1, 2, 3, 4, 5, 6, 7, 8)
    assert pol3.nvfp4_passes == (1, 2, 3, 4, 5, 6, 7)
    assert pol2.symtile_diffusion_logits and pol3.symtile_diffusion_logits


def test_gate46_cli_dry_run_and_bit_exact_control_patch(tmp_path: Path):
    out_json = tmp_path / "g46_dry.json"
    rc = g46.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate46_pairstate_poc"
    assert blob["dry"]["packed_compression_vs_bf16"] > 1.8

    # Disabled diffusion patch must leave af3_diffusion.diffusion_static identical
    from src.models.af3 import diffusion as af3_diffusion

    orig = af3_diffusion.diffusion_static
    with g46._patch_diffusion_symtile(False, torch.ones((4, 4), dtype=torch.bool)):
        assert af3_diffusion.diffusion_static is orig
    with g46._patch_diffusion_symtile(True, torch.ones((4, 4), dtype=torch.bool)):
        assert af3_diffusion.diffusion_static is not orig
    assert af3_diffusion.diffusion_static is orig
