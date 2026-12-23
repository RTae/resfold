"""Unit tests for Gate 97 (Executable Split-Precision 97A + 97B probe)."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate97_compute_on_split_probe as gate97


def test_gate97_stage_check_passes_on_cpu() -> None:
    res = gate97.run_stage_check()
    assert res["status"] == "PASS"
    assert res["check_97a_pre_qk_min_tau12"] > 0.30
    assert res["check_97a_verified_rel_rmse"] < 1e-4
    assert res["check_97b_trans_cos"] > 0.995


def test_gate97a_bound_soundness_and_3d_voxel_permutation_invariance() -> None:
    torch.manual_seed(123)
    h, n, d = 3, 73, 32  # tail group of size 9
    q = torch.randn((h, n, d))
    k = torch.randn((h, n, d))
    v = torch.randn((h, n, d))
    centroids = torch.randn((n, 3)) * 20.0
    bias = torch.randn((h, n, n)) * 5.0

    met = gate97.evaluate_certified_pruning_fp32(
        q, k, v, bias, scale=d**-0.5, centroids=centroids, q_sample_count=n
    )
    for kname, viol in met["max_bound_violation"].items():
        assert viol is None or viol <= 1e-4, f"{kname} violated upper bound: {viol}"

    perm = gate97.compute_3d_voxel_permutation(centroids)
    assert sorted(perm.tolist()) == list(range(n))


def test_gate97a_trunk_extract_and_q_indices_path() -> None:
    from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
    from src.ops.weights import TriangleAttentionWeights

    torch.manual_seed(7)
    n, c, h, d = 68, 32, 4, 8
    act = torch.randn((n, n, c), dtype=torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.bool)
    pair_mask[64:, :] = False
    pair_mask[:, 64:] = False
    w = TriangleAttentionWeights(
        norm_scale=torch.ones((c,), dtype=torch.bfloat16),
        norm_offset=torch.zeros((c,), dtype=torch.bfloat16),
        pair_bias=torch.randn((c, h), dtype=torch.bfloat16) * 0.1,
        q=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        k=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        v=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        gate=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        output=torch.randn((h * d, c), dtype=torch.bfloat16) * 0.1,
        num_heads=h,
    )
    res = gate97.gate93._extract_valid_triattn_qkvb(
        act,
        pair_mask,
        w,
        transpose=False,
        conventions=AF3_TRUNK_CONVENTIONS,
        sample_rows=1,
        sample_queries=32,
    )
    assert res is not None
    q_sub, k_full, v_full, bias_sub, _km_r, _r_pos, q_pos, n_valid = res
    assert n_valid == 64
    met = gate97.evaluate_certified_pruning_fp32(
        q_sub[0],
        k_full[0],
        v_full[0],
        bias_sub,
        scale=float(q_sub.shape[-1]) ** -0.5,
        centroids=None,
        q_indices=q_pos,
    )
    assert met["n_valid"] == 64
    assert met["q_sampled"] == int(q_pos.numel())
    assert met["max_bound_violation"]["min"] <= 1e-4
