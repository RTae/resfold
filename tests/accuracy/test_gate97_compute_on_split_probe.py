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


def test_gate97b_casespec_fp8_trimul_and_legacy_seed_staging(tmp_path) -> None:
    from benchmarks.run import resfold_benchmark as bench_driver
    from src.ops.weights import TriangleMultiplicationWeights

    # 1. Exact CaseSpec construction matches run_worker_97b
    case = bench_driver.CaseSpec(
        name="4k_10fd",
        pdb_id="10FD",
        tokens=3802,
        case_dir=None,
        fold_input=None,
        reference_cif=None,
        af3_batch=tmp_path / "batch.pkl.zst",
        boltz2_batch=None,
        openfold3_batch=None,
    )
    assert case.name == "4k_10fd" and case.openfold3_batch is None

    # 2. FP8 E4M3 TriMul outgoing + incoming on non-multiple-of-8 length (N=18)
    torch.manual_seed(9)
    n, c = 18, 32
    act = torch.randn((n, n, c), dtype=torch.bfloat16) * 0.2
    pm = torch.ones((n, n), dtype=torch.bool)
    w = TriangleMultiplicationWeights(
        ln_scale=torch.ones((c,), dtype=torch.bfloat16),
        ln_offset=torch.zeros((c,), dtype=torch.bfloat16),
        w_projection=torch.randn((c, 2 * c), dtype=torch.bfloat16) * 0.1,
        w_gate=torch.randn((c, 2 * c), dtype=torch.bfloat16) * 0.1,
        center_scale=torch.ones((c,), dtype=torch.bfloat16),
        center_offset=torch.zeros((c,), dtype=torch.bfloat16),
        w_output=torch.randn((c, c), dtype=torch.bfloat16) * 0.1,
        w_gating=torch.randn((c, c), dtype=torch.bfloat16) * 0.1,
    )
    for out_flag in (True, False):
        d_fp8 = gate97.fp8_triangle_multiplication_delta(
            act, pm, w, outgoing=out_flag, band_rows=8, contraction="cublas", backend="torch", fast_variance=False
        )
        assert d_fp8.shape == act.shape and torch.isfinite(d_fp8).all()

    # 3. Staging helper resolves both seed-1 and legacy seed1 directories
    folds = tmp_path / "l3_folds"
    legacy_ctrl = folds / "af3" / "control_bf16" / "4k_10fd" / "seed1"
    new_cand = folds / "af3" / "r8_mxfp8_read_fp8_all" / "4k_10fd" / "seed-1"
    legacy_ctrl.mkdir(parents=True)
    new_cand.mkdir(parents=True)
    stage = tmp_path / "stage"
    m = gate97._stage_97b_folds_readonly(
        folds_dir=folds,
        ctrl_folds_dir=None,
        stage_root=stage,
        models=["af3"],
        dir_arms=["control_bf16", "r8_mxfp8_read_fp8_all"],
        cases=[case],
        seeds=[1],
    )
    assert ("af3", "control_bf16", "4k_10fd", 1) in m
    assert ("af3", "r8_mxfp8_read_fp8_all", "4k_10fd", 1) in m
    assert (stage / "af3" / "control_bf16" / "4k_10fd" / "seed-1").is_symlink()
