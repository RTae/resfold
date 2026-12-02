"""Unit tests for Gate 54b v2 vectorized + R=3 shared-bias + pipelined DecDEC Diffusion attention."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import gate54_decdec_diff_attn as g54
from benchmarks.kernels import gate54b_decdec_v2_kernel as g54b
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (
    cpu_3d_contact_tile_indices,
    make_realistic_chain_centroids,
)


def test_v2_torch_reference_matches_v1_and_validates_rows():
    g = torch.Generator().manual_seed(5421)
    b, h, n, d = 5, 4, 70, 48  # tail non-multiple of 64/32/16
    q = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    k = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    v = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.0
    pb_u2 = g54.pack_u2_max_1x32(bias)
    host_res = g54.pack_sparse_residual_16x16_host(bias.float() - g54.unpack_u2_max_1x32(pb_u2))
    pos = make_realistic_chain_centroids(n, seed=5422)
    active_idx = cpu_3d_contact_tile_indices(pos, r_cut=12.0, tile_size=16)
    sp, _, _ = g54.gather_and_stage_sparse_residual(host_res, active_idx, device=torch.device("cpu"))

    o_v1 = g54.decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp, backend="torch")
    for rows in (1, 2, 3):
        o_v2 = g54b.decdec_diffusion_attention_v2(q, k, v, pb_u2, sparse_res=sp, rows=rows, backend="torch")
        assert torch.equal(o_v1, o_v2)

    with pytest.raises(ValueError, match="rows must be"):
        g54b.decdec_diffusion_attention_v2(q, k, v, pb_u2, rows=4, backend="torch")


def test_v2_interleave_index_algebra_matches_packed_order():
    """Verify the exact u2_max (4-way) and INT4 (2-way) register interleave algebra used in _unpack_bias_l2_v2."""
    # u2_max: 16 bytes -> 64 consecutive keys [0..63]
    vals_u2 = torch.arange(64)
    b0, b1, b2, b3 = vals_u2[0::4], vals_u2[1::4], vals_u2[2::4], vals_u2[3::4]
    b02 = torch.stack([b0, b2], dim=-1).reshape(-1)
    b13 = torch.stack([b1, b3], dim=-1).reshape(-1)
    rec_u2 = torch.stack([b02, b13], dim=-1).reshape(-1)
    assert torch.equal(rec_u2, vals_u2)

    # INT4: 32 bytes -> 64 consecutive keys [0..63]
    i0, i1 = vals_u2[0::2], vals_u2[1::2]
    rec_i4 = torch.stack([i0, i1], dim=-1).reshape(-1)
    assert torch.equal(rec_i4, vals_u2)


def test_v2_triton_backend_refuses_cpu_without_silent_fallback():
    q = torch.randn((5, 4, 32, 48), dtype=torch.bfloat16)
    pb = g54.pack_int4_1x32(torch.randn((4, 32, 32), dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="no silent fallback"):
        g54b.decdec_diffusion_attention_v2(q, q, q, pb, rows=3, backend="triton")


def test_gate54b_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g54b_dry.json"
    rc = g54b.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate54b_decdec_v2_kernel"
    assert blob["finite"] is True
