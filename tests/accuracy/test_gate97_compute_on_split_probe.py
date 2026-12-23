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
