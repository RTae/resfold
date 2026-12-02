"""Unit tests for Gate 48 GeoRefine unified whole-pipeline PoC (SymTile pruning + W4A4 Diffusion wrapper)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate48_unified_georefine_probe as g48
from src.kernels.primitives import gated_linear_unit, linear


def test_symtile_tile_mask_never_cheats_with_padding_and_keeps_diagonal():
    # N=512 (8 tiles of 64), n_valid=384 (6 valid tiles; tiles 6 and 7 are padding!)
    b = torch.zeros((4, 512, 512), dtype=torch.bfloat16)
    # Put huge values inside PADDING columns (tiles 6 & 7) — must NEVER be selected!
    b[:, :, 384:] = 100.0
    # Put clear signal at real tile 5 for query tile 0
    b[:, :64, 5 * 64 : 6 * 64] = 10.0

    ak, km = g48.build_symtile_tile_mask(b, n_valid=384, keep_frac=0.50, tile_size=64, local_radius_tiles=1)
    # 6 valid tiles * 0.50 = 3 kept tiles per (h, q_tile)
    assert ak.shape == (4, 8, 3)
    assert int(ak.max().item()) < 6, "padding tiles (>= 6) must never be selected!"
    # For q_tile=0: local band {0, 1} + top-bias tile 5 must be kept!
    kept_q0 = set(ak[0, 0].tolist())
    assert {0, 1, 5} == kept_q0
    # For interior q_tile=3: local band {2, 3, 4} must be kept!
    assert {2, 3, 4}.issubset(set(ak[0, 3].tolist()))
    # Every row keeps exact k_keep == 3 tiles
    assert torch.all(km.sum(dim=-1) == 3)

    masked = g48.apply_tile_mask_to_bias(b, km, tile_size=64)
    # Dropped tile (0, 2) gets PRUNE_MASK_LOGIT; kept tile (0, 5) preserves 10.0
    assert float(masked[0, 0, 2 * 64].item()) == g48.PRUNE_MASK_LOGIT
    assert float(masked[0, 0, 5 * 64].item()) == 10.0


def test_w4a4_nvfp4_diffusion_wrappers_match_shape_and_finite():
    g = torch.Generator().manual_seed(11)
    x = torch.randn((16, 256), generator=g, dtype=torch.bfloat16) * 0.5
    w = torch.randn((256, 512), generator=g, dtype=torch.bfloat16) * 0.1
    w_glu = torch.randn((256, 2, 512), generator=g, dtype=torch.bfloat16) * 0.1

    ref_lin = linear(x, w)
    cache: dict = {}
    q_lin = g48._nvfp4_w4a4_linear(linear, x, w, w_cache=cache)
    assert q_lin.shape == ref_lin.shape and torch.isfinite(q_lin).all()
    assert len(cache) == 1
    rel_lin = float((q_lin.float() - ref_lin.float()).norm().item() / ref_lin.float().norm().item())
    assert 0.01 < rel_lin < 0.25

    # Distinct temporary tensor slice with different shape must not collide in w_cache
    x2 = torch.randn((16, 384), generator=g, dtype=torch.bfloat16) * 0.5
    q_lin2 = g48._nvfp4_w4a4_linear(linear, x2, torch.randn((384, 768), dtype=torch.bfloat16) * 0.1, w_cache=cache)
    assert q_lin2.shape == (16, 768)
    assert len(cache) == 2

    ref_glu = gated_linear_unit(x, w_glu, "swish")
    q_glu = g48._nvfp4_w4a4_glu(gated_linear_unit, x, w_glu, "swish", w_cache=cache)
    assert q_glu.shape == ref_glu.shape and torch.isfinite(q_glu).all()
    rel_glu = float((q_glu.float() - ref_glu.float()).norm().item() / ref_glu.float().norm().item())
    assert 0.01 < rel_glu < 0.30


def test_gate48_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g48_dry.json"
    rc = g48.main(["--mode", "dry-run", "--out-dir", str(tmp_path / "work"), "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate48_georefine_unified"
    assert blob["dry"]["active_k_shape"] == [4, 4, 3]
    assert "georefine_full_pipeline" in blob["dry"]["arms"]
