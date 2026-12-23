"""Unit tests for Gate 100: Concept 2 TriMul Gate L2 Audit and Anchor-Seeded Online Tile-Skip Attention."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate100_sparse_trimul_and_l3 as gate100


def test_gate100_stage_check_passes() -> None:
    res = gate100.run_stage_check()
    assert res["status"] == "PASS"
    assert res["online_skip_exact_max_diff"] < 1e-5
    assert res["online_skip_tau8_frac"] > 0.50


def test_gate100_online_skip_additive_mask_and_sink_dedup() -> None:
    """Verify additive mask mode (Boltz-2) and exact sink/diag deduplication when k_sink == k_diag vs !=."""
    torch.manual_seed(200)
    b_sz, h_cnt, n_val, d = 3, 2, 70, 16  # tail block 70 % 32 == 6
    scale = d**-0.5
    q = torch.randn((b_sz, h_cnt, n_val, d)) * 0.3
    k = torch.randn((b_sz, h_cnt, n_val, d)) * 0.3
    v = torch.randn((b_sz, h_cnt, n_val, d))
    bias = torch.randn((b_sz, h_cnt, n_val, n_val)) * 0.5
    km = torch.ones((b_sz, n_val), dtype=torch.bool)
    km[:, 66:] = False

    s_ref = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale + bias
    s_ref = s_ref - 1e6 * (1.0 - km[:, None, None, :].float())
    p_ref = torch.softmax(s_ref - s_ref.max(dim=-1, keepdim=True).values, dim=-1)
    o_ref = torch.einsum("bhqk,bhkd->bhqd", p_ref, v)

    for roff in (-1, 0, 32):
        o_got, sk, tot = gate100.ref_online_skip_attention(
            q, k, v, bias=bias, key_mask=km, scale=scale, mask_mode="additive",
            mask_value=1e6, tau=1e6, row_offset=roff,
        )
        assert sk == 0 and tot == b_sz * h_cnt * ((n_val + 15) // 16) * ((n_val + 31) // 32)
        assert float((o_got - o_ref).abs().max().item()) < 1e-5
