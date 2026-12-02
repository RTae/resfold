"""Unit tests for Gate 57-A Unified GPU+CPU Split-Mantissa Trunk Probe."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate57_trunk_split_mantissa_probe as g57


def test_split_mantissa_sub_restore_error_hierarchy_and_valid_mask():
    g = torch.Generator().manual_seed(5701)
    z = torch.randn((48, 48, 128), generator=g, dtype=torch.bfloat16) * 2.5
    v2 = (torch.arange(48) < 40)[:, None] & (torch.arange(48) < 40)[None, :]

    z_i4_i4, hi_i4, comb_i4_i4 = g57.split_mantissa_sub_restore_z(
        z, hi_fmt="int4_1x32", lo_fmt="int4_1x32", valid_2d=v2, row_chunk=16,
    )
    z_i4_i8, _, comb_i4_i8 = g57.split_mantissa_sub_restore_z(
        z, hi_fmt="int4_1x32", lo_fmt="int8_1x32", valid_2d=v2, row_chunk=16,
    )
    z_mx_i4, hi_mx, comb_mx_i4 = g57.split_mantissa_sub_restore_z(
        z, hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32", valid_2d=v2, row_chunk=16,
    )

    # Strict Level-2 accuracy ladder: i4+i8 < mxfp8+i4 < i4+i4 < mxfp8_only < i4_only
    assert comb_i4_i8 < comb_mx_i4 < comb_i4_i4 < hi_mx < hi_i4
    assert comb_i4_i8 < 0.002
    assert comb_mx_i4 < 0.005
    assert comb_i4_i4 < 0.015

    # Invalid padding region stays untouched
    for out in (z_i4_i4, z_i4_i8, z_mx_i4):
        assert torch.equal(out[~v2], z[~v2])


def test_split_mantissa_sub_ef_dense_and_sparse_tile_budget():
    g = torch.Generator().manual_seed(5702)
    z = torch.randn((64, 64, 128), generator=g, dtype=torch.bfloat16) * 2.0
    v2 = (torch.arange(64) < 56)[:, None] & (torch.arange(64) < 56)[None, :]

    # Initial dense split
    z_hi0, z_lo0, h_rel0, l_rel0, frac0 = g57.split_mantissa_sub_ef_z(
        z, None, hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32", valid_2d=v2, sparse_frac=1.0,
    )
    assert frac0 == 1.0
    assert l_rel0 < h_rel0 / 4.0

    # Adding z_hi0 + z_lo0 closely recovers z on valid pairs
    rec = z_hi0.float() + z_lo0.float()
    rel = float(((rec - z.float())[v2]).norm() / z.float()[v2].norm())
    assert rel < 0.005

    # Sparse 25% sync touches ~25% of valid 16x16 tiles (4x4 = 16 valid tiles -> 4 active)
    delta = torch.randn_like(z_hi0) * 0.1
    z_hi1, z_lo1, _, _, frac1 = g57.split_mantissa_sub_ef_z(
        z_hi0 + delta, z_lo0, hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32", valid_2d=v2, sparse_frac=0.25,
    )
    assert abs(frac1 - 0.25) < 0.08
    # Inactive tiles must keep their exact prior CPU residual z_lo0 (zero PCIe traffic)
    unchanged_pairs = (z_lo1 == z_lo0).all(dim=-1) & v2
    assert float(unchanged_pairs.sum()) / float(v2.sum()) > 0.50


def test_analytic_budget_and_cli_dry_run(tmp_path: Path):
    b_i4_i4 = g57.estimate_pcie_bits_per_block(g57.GATE57_ARMS["z_i4hi_i4lo_sub_restore"])
    b_sp25 = g57.estimate_pcie_bits_per_block(g57.GATE57_ARMS["z_mxfp8_i4lo_sub_ef_sparse25"])
    assert b_i4_i4["gpu_vram_compression_x"] == 3.56
    assert b_i4_i4["pcie_reduction_vs_pairstream_x"] == 3.56
    assert b_sp25["pcie_reduction_vs_pairstream_x"] == 16.0

    out_json = tmp_path / "g57_dry.json"
    rc = g57.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate57_trunk_split_mantissa"
    assert len(blob["dry"]) == len(g57.GATE57_ARMS)
    assert blob["dry"]["z_i4hi_i8lo_sub_restore"]["comb_rel_l2"] < blob["dry"]["z_i4hi_i4lo_sub_restore"]["comb_rel_l2"]
