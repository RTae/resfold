"""Unit tests for Gate 53 real CPU + PCIe + GPU co-execution hardware micro-probe."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import gate53_cpu_gpu_coexec_probe as g53


def test_cpu_error_feedback_mxfp8_band_conserves_master_sum():
    """Exact conservation check: dequantized out_u8/scale + updated z_lo equals z_lo_prev + dz_bf16."""
    g = torch.Generator().manual_seed(5301)
    z_lo = torch.randn((8, 16, 128), generator=g, dtype=torch.float32) * 0.1
    dz = torch.randn((8, 16, 128), generator=g, dtype=torch.bfloat16) * 0.5
    expected_master = z_lo + dz.float()

    out_u8 = torch.empty((8, 16, 128), dtype=torch.uint8)
    out_sc = torch.empty((8, 16, 4), dtype=torch.uint8)
    g53.cpu_error_feedback_mxfp8_band(z_lo, dz, out_u8, out_sc)

    scale = torch.pow(2.0, out_sc.float() - 127.0)[..., None]
    if hasattr(torch, "float8_e4m3fn"):
        q_dec = (out_u8.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32)) * scale).flatten(-2)
    else:
        q_dec = (out_u8.view(torch.int8).float().unflatten(-1, (-1, 32)) * (448.0 / 127.0) * scale).flatten(-2)

    reconstructed = q_dec + z_lo
    assert torch.allclose(reconstructed, expected_master, atol=1e-5, rtol=1e-5)
    # Residual z_lo must be much smaller than master norm
    assert float(z_lo.norm().item()) < 0.08 * float(expected_master.norm().item())


def test_cpu_3d_contact_tile_indices_and_gather_exactness():
    # Two separated domains -> only diagonal tiles active at r_cut=12 A
    pos = torch.zeros((40, 3), dtype=torch.float32)
    pos[:20, 0] = torch.linspace(0.0, 10.0, 20)
    pos[20:, 0] = torch.linspace(80.0, 90.0, 20)

    idx12 = g53.cpu_3d_contact_tile_indices(pos, r_cut=12.0, tile_size=16)
    idx100 = g53.cpu_3d_contact_tile_indices(pos, r_cut=100.0, tile_size=16)
    assert idx12.numel() < idx100.numel()
    # NT = 3 (9 tiles); cross-domain tiles (0,2)=2 and (2,0)=6 must not appear at r_cut=12 A
    idx12_set = set(idx12.tolist())
    assert 2 not in idx12_set and 6 not in idx12_set and 0 in idx12_set

    host_tiles = torch.arange(9 * 32, dtype=torch.uint8).reshape(9, 32)
    slab = torch.empty((9, 32), dtype=torch.uint8)
    k = g53.cpu_gather_packed_residual_tiles(host_tiles, idx12, slab)
    assert k == idx12.numel()
    assert torch.equal(slab[:k], host_tiles[idx12])


def test_cpu_splitk_nearfield_online_softmax_merge_matches_exact_full_attention():
    """Exact algebraic check: splitting K into GPU far-field + CPU near-field merges bit-closely to dense softmax."""
    g = torch.Generator().manual_seed(5302)
    s, h, n, d = 2, 4, 32, 16
    q = torch.randn((s, h, n, d), generator=g) * 0.4
    k = torch.randn((s, h, n, d), generator=g) * 0.4
    v = torch.randn((s, h, n, d), generator=g) * 0.4
    bias = torch.randn((h, n, n), generator=g) * 1.5

    # Exact full attention on first query tile (rows 0..15) across all 32 keys
    scale = d**-0.5
    q0 = q[:, :, :16, :]
    scores_full = torch.matmul(q0, k.transpose(-1, -2)) * scale + bias[None, :, :16, :]
    o_ref = torch.matmul(torch.softmax(scores_full, dim=-1), v)

    # Split keys into two 16-key tiles: tile 0 ("near-field CPU") + tile 1 ("far-field GPU")
    q_t = q0.reshape(1, s * h, 16, d).repeat(2, 1, 1, 1)
    k_t = torch.stack([k[:, :, :16, :].reshape(s * h, 16, d), k[:, :, 16:, :].reshape(s * h, 16, d)], dim=0)
    v_t = torch.stack([v[:, :, :16, :].reshape(s * h, 16, d), v[:, :, 16:, :].reshape(s * h, 16, d)], dim=0)
    b_t = torch.stack([bias[:, :16, :16], bias[:, :16, 16:]], dim=0)

    o_parts, m_parts, l_parts = g53.cpu_splitk_nearfield_attention(q_t, k_t, v_t, b_t)
    # Exact FlashAttention online-softmax merge across the two disjoint key partitions
    m_max = torch.maximum(m_parts[0], m_parts[1])
    w0 = torch.exp(m_parts[0] - m_max)
    w1 = torch.exp(m_parts[1] - m_max)
    o_merged = (w0[..., None] * o_parts[0] + w1[..., None] * o_parts[1]) / (w0 * l_parts[0] + w1 * l_parts[1])[..., None]
    assert torch.allclose(o_merged.view(s, h, 16, d), o_ref, atol=1e-5, rtol=1e-5)


def test_thread_guard_refuses_pinned_one_thread_when_more_requested(monkeypatch):
    monkeypatch.setattr(g53, "read_cpu_affinity", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    with pytest.raises(RuntimeError, match="refusing pinned 1-thread"):
        g53.configure_and_verify_cpu_threads(4)


def test_gate53_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g53_dry.json"
    rc = g53.main(["--mode", "dry-run", "--threads", "2", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate53_cpu_gpu_coexec_probe"
    assert blob["thread_audit"]["configured_threads"] >= 1
    assert len(blob["probe1_trunk_ef"]) == 1
    assert len(blob["probe2_diff_sparse_vs_dense"]) == 3
    assert len(blob["probe3_cpu_splitk"]) == 2
