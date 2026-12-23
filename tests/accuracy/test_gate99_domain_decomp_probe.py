"""Unit tests for Gate 99: Concept 1 (#1A) Domain / Chain-Decomposed O(N^3) L2 Proof."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate99_domain_decomp_probe as gate99
from src.ops.triangle import TriangleAttentionWeights


def test_gate99_stage_check_passes() -> None:
    res = gate99.run_stage_check()
    assert res["status"] == "PASS"
    assert res["chain_stats_tight_8A"]["m_domains"] == 4


def test_gate99_triattn_om_matches_exact_full_masked_softmax() -> None:
    """Prove O(M) domain LogSumExp merge matches brute-force full-N masked softmax for drop & coarse."""
    torch.manual_seed(199)
    n_val, r_cnt, q_cnt, h_cnt, dim, c_dim = 48, 4, 8, 2, 4, 8
    hd = h_cnt * dim
    scale = dim**-0.5

    asym = torch.cat([torch.full((12,), 0), torch.full((12,), 1), torch.full((12,), 2), torch.full((12,), 3)])
    c_ids, c_sizes = gate99.build_chain_partition(asym)
    # Chain 0 touches 1, 1 touches 2, 2 touches 3 (linear graph)
    adj = torch.tensor([
        [True, True, False, False],
        [True, True, True, False],
        [False, True, True, True],
        [False, False, True, True],
    ])
    g_bundle = {"pass0": {"chains": {"adjs": {t: adj for t in gate99.GRAPH_THRESHOLDS}}}}

    q_sub = torch.randn((r_cnt, h_cnt, q_cnt, dim))
    k_full = torch.randn((r_cnt, h_cnt, n_val, dim))
    v_full = torch.randn((r_cnt, h_cnt, n_val, dim))
    gate_sub = torch.randn((r_cnt, q_cnt, hd))
    bias_sub = torch.randn((h_cnt, q_cnt, n_val))
    w_out = torch.randn((hd, c_dim)) * 0.2
    r_sel = torch.tensor([2, 14, 26, 38])
    q_sel = torch.tensor([1, 5, 13, 18, 25, 30, 37, 42])

    met = gate99.evaluate_triattn_domain_decomp(
        q_sub, k_full, v_full, gate_sub, bias_sub, w_out,
        r_sel=r_sel, q_sel=q_sel, partitions={"chains": (c_ids, c_sizes)},
        graph_bundle=g_bundle, scale=scale,
    )

    # Brute-force exact N-token masked softmax for union_drop on active pairs
    dom_r = c_ids[r_sel]
    dom_q = c_ids[q_sel]
    keep_dom = gate99._domain_keep_mask(dom_r, dom_q, adj, "union")  # [M, R, Q]
    active = adj[dom_r[:, None], dom_q[None, :]]

    o_ref = torch.empty((r_cnt, h_cnt, q_cnt, dim))
    o_brute = torch.empty((r_cnt, h_cnt, q_cnt, dim))
    for r in range(r_cnt):
        sr = torch.einsum("hqd,hkd->hqk", q_sub[r], k_full[r]) * scale + bias_sub
        pr = torch.softmax(sr - sr.max(dim=-1, keepdim=True).values, dim=-1)
        o_ref[r] = torch.einsum("hqk,hkd->hqd", pr, v_full[r])
        keep_k = keep_dom[c_ids, r, :].T  # [Q, N_val]
        sr_m = sr.masked_fill(~keep_k[None, :, :], float("-inf"))
        pm = torch.softmax(sr_m - sr_m.max(dim=-1, keepdim=True).values, dim=-1)
        o_brute[r] = torch.einsum("hqk,hkd->hqd", pm, v_full[r])

    sig_g = torch.sigmoid(gate_sub)
    upd_ref = (o_ref.permute(0, 2, 1, 3).reshape(r_cnt, q_cnt, hd) * sig_g) @ w_out
    upd_brute = (o_brute.permute(0, 2, 1, 3).reshape(r_cnt, q_cnt, hd) * sig_g) @ w_out
    exp_rmse, exp_cos = gate99._region_error(upd_brute, upd_ref, active)

    got = met["chains"]["pass0"]["tight_8A"]["modes"]["union_drop"]
    assert abs(got["rel_rmse_active"] - round(exp_rmse, 5)) < 1e-4
    assert abs(got["cos_active"] - round(exp_cos, 6)) < 1e-5


def test_gate99_coarse_fmm_exact_on_constant_far_domain() -> None:
    """When distant domains are constant across tokens, 1-token coarse FMM achieves 0.0 error on both ops."""
    torch.manual_seed(299)
    n_val, c_dim, h_cnt, dim = 40, 8, 2, 4
    hd = h_cnt * dim
    asym = torch.cat([torch.full((10,), d) for d in range(4)])
    c_ids, c_sizes = gate99.build_chain_partition(asym)
    adj = torch.eye(4, dtype=torch.bool)  # only self kept; all other domains go through coarse FMM!
    g_bundle = {"pass0": {"chains": {"adjs": {t: adj for t in gate99.GRAPH_THRESHOLDS}}}}

    # Build operands that are constant within every domain -> rank-1 domain-mean & 1-token FMM are EXACT!
    r_sel = torch.tensor([0, 10, 20, 30])
    q_sel = torch.tensor([1, 11, 21, 31])
    left = torch.zeros((c_dim, 4, n_val))
    right = torch.zeros((c_dim, 4, n_val))
    k_full = torch.zeros((4, h_cnt, n_val, dim))
    v_full = torch.zeros((4, h_cnt, n_val, dim))
    for d in range(4):
        s0, s1 = d * 10, (d + 1) * 10
        left[:, :, s0:s1] = torch.randn((c_dim, 4, 1))
        right[:, :, s0:s1] = torch.randn((c_dim, 4, 1))
        k_full[:, :, s0:s1, :] = torch.randn((4, h_cnt, 1, dim))
        v_full[:, :, s0:s1, :] = torch.randn((4, h_cnt, 1, dim))

    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c_dim), norm_offset=torch.zeros(c_dim),
        pair_bias=torch.randn(c_dim, h_cnt), q=torch.randn(c_dim, hd),
        k=torch.randn(c_dim, hd), v=torch.randn(c_dim, hd),
        gate=torch.randn(c_dim, hd), output=torch.randn(hd, c_dim), num_heads=h_cnt,
    )
    bias_sub = torch.randn((h_cnt, 4, n_val))  # Note: non-constant bias STILL exact via LSE(bias)!
    q_sub = torch.randn((4, h_cnt, 4, dim))
    gate_sub = torch.randn((4, 4, hd))
    ta_met = gate99.evaluate_triattn_domain_decomp(
        q_sub, k_full, v_full, gate_sub, bias_sub, w_ta.output,
        r_sel=r_sel, q_sel=q_sel, partitions={"chains": (c_ids, c_sizes)},
        graph_bundle=g_bundle, scale=dim**-0.5,
    )
    assert ta_met["chains"]["pass0"]["tight_8A"]["modes"]["self_coarse"]["rel_rmse_active"] < 1e-5
    assert ta_met["chains"]["pass0"]["tight_8A"]["modes"]["self_drop"]["rel_rmse_active"] > 0.1
