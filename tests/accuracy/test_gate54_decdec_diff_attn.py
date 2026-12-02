"""Unit tests for Gate 54 fused Triton u2_max / INT4 + sparse 3D-contact residual Diffusion attention."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate52_split_mantissa_probe as g52
from benchmarks.kernels import gate54_decdec_diff_attn as g54
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (
    cpu_3d_contact_tile_indices,
    make_realistic_chain_centroids,
)


def test_pack_unpack_u2max_matches_gate52_exact_values_and_compression():
    g = torch.Generator().manual_seed(5401)
    h, n, n_valid = 4, 70, 58  # non-multiple-of-32 tail
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.5
    valid_k = torch.arange(n) < n_valid
    bias[:, :, n_valid:] = 5000.0  # padding garbage must not corrupt valid-key groups

    pb = g54.pack_u2_max_1x32(bias, valid_k=valid_k)
    rec = g54.unpack_u2_max_1x32(pb)
    ref = g52.quant_u_max_anchored_1x32(bias, bits=2, valid_k=valid_k).float()

    assert rec.shape == bias.shape and torch.isfinite(rec).all()
    assert torch.allclose(rec[:, :, :n_valid], ref[:, :, :n_valid], atol=1e-2, rtol=1e-2)
    # 3.0 b/entry at aligned N=256 is 5.33x smaller than BF16 (2.0 B/entry)
    pb_aligned = g54.pack_u2_max_1x32(torch.randn((4, 256, 256), dtype=torch.bfloat16))
    assert abs((4 * 256 * 256 * 2) / pb_aligned.nbytes - (16.0 / 3.0)) < 1e-3


def test_pack_unpack_int4_matches_gate52_exact_values_and_compression():
    g = torch.Generator().manual_seed(5402)
    h, n, n_valid = 4, 70, 58
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.5
    valid_k = torch.arange(n) < n_valid
    bias[:, :, n_valid:] = 5000.0

    pb = g54.pack_int4_1x32(bias, valid_k=valid_k)
    rec = g54.unpack_int4_1x32(pb)
    ref = g52.quant_int_sym_any(bias.float(), 4, group_size=32, valid=valid_k[None, None, :])

    assert rec.shape == bias.shape and torch.isfinite(rec).all()
    assert torch.allclose(rec[:, :, :n_valid], ref[:, :, :n_valid], atol=1e-4, rtol=1e-4)
    pb_aligned = g54.pack_int4_1x32(torch.randn((4, 256, 256), dtype=torch.bfloat16))
    assert abs((4 * 256 * 256 * 2) / pb_aligned.nbytes - (16.0 / 4.5)) < 1e-3


def test_sparse_16x16_residual_pack_gather_and_skip_bitmap():
    g = torch.Generator().manual_seed(5403)
    h, n, n_valid = 4, 128, 120
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.5
    valid_k = torch.arange(n) < n_valid
    pb = g54.pack_u2_max_1x32(bias, valid_k=valid_k)
    residual = bias.float() - g54.unpack_u2_max_1x32(pb)

    host_res = g54.pack_sparse_residual_16x16_host(residual, valid_k=valid_k)
    pos = make_realistic_chain_centroids(n, seed=5404)
    # Shift second half (64..127) far away so off-diagonal 64x64 blocks have blk_has_res == 0!
    pos[64:] += torch.tensor([200.0, 0.0, 0.0])
    active_idx = cpu_3d_contact_tile_indices(pos, r_cut=12.0, tile_size=16)

    sp, _, _ = g54.gather_and_stage_sparse_residual(host_res, active_idx, device=torch.device("cpu"))
    assert sp.k_active == active_idx.numel()
    assert sp.blk_has_res.shape == (2, 2)
    assert sp.blk_has_res[0, 1].item() == 0 and sp.blk_has_res[1, 0].item() == 0
    assert sp.blk_has_res[0, 0].item() == 1 and sp.blk_has_res[1, 1].item() == 1

    rec_res = g54.unpack_sparse_residual_reference(sp, n)
    # On active tiles (e.g. diagonal tile (0,0)), base + unpacked residual cuts L2 error drastically
    err_base = float((g54.unpack_u2_max_1x32(pb)[:, :16, :16] - bias.float()[:, :16, :16]).norm().item())
    err_rest = float((g54.unpack_u2_max_1x32(pb)[:, :16, :16] + rec_res[:, :16, :16] - bias.float()[:, :16, :16]).norm().item())
    assert err_rest < err_base * 0.25
    # On inactive tile (0, 4) -> rows 0..15, cols 64..79: residual must be exact zero
    assert sp.slot_map[0, 4].item() == -1
    assert torch.all(rec_res[:, :16, 64:80] == 0.0)


def test_decdec_attention_torch_path_and_zero_active_tiles():
    g = torch.Generator().manual_seed(5405)
    b, h, n, d = 2, 4, 64, 48
    q = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    k = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    v = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
    bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.0
    pb_u2 = g54.pack_u2_max_1x32(bias)
    host_res = g54.pack_sparse_residual_16x16_host(bias.float() - g54.unpack_u2_max_1x32(pb_u2))

    # Zero active tiles must match no-residual base bit-for-bit
    empty_idx = torch.empty((0,), dtype=torch.long)
    sp_empty, _, _ = g54.gather_and_stage_sparse_residual(host_res, empty_idx, device=torch.device("cpu"))
    o_base = g54.decdec_diffusion_attention(q, k, v, pb_u2, backend="torch")
    o_empty = g54.decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp_empty, backend="torch")
    assert torch.equal(o_base, o_empty)

    # All active tiles must beat base accuracy against exact BF16 attention
    all_idx = torch.arange(host_res.nt * host_res.nt, dtype=torch.long)
    sp_all, _, _ = g54.gather_and_stage_sparse_residual(host_res, all_idx, device=torch.device("cpu"))
    o_all = g54.decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp_all, backend="torch")
    o_exact = g54.reference_attention(q, k, v, bias=bias[None].expand(b, h, n, n), mask_mode="additive")
    e_base = float((o_base.float() - o_exact.float()).norm().item())
    e_all = float((o_all.float() - o_exact.float()).norm().item())
    assert e_all < e_base * 0.35


def test_triton_backend_refuses_cpu_without_silent_fallback():
    q = torch.randn((1, 4, 32, 48), dtype=torch.bfloat16)
    pb = g54.pack_int4_1x32(torch.randn((4, 32, 32), dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="no silent fallback"):
        g54.decdec_diffusion_attention(q, q, q, pb, backend="triton")


def test_gate54_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g54_dry.json"
    rc = g54.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate54_decdec_diff_attn"
    assert blob["finite"] is True
    assert blob["u2max_bytes"] < blob["int4_bytes"] < blob["bf16_bytes"]
