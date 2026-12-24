"""Unit tests for Gate 101: Band + Low-Rank TriMul/Z (101A) and Homomer Symmetry (101B)."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate101_lowrank_and_symmetry_probe as gate101


def test_gate101_stage_check_passes() -> None:
    res = gate101.run_stage_check()
    assert res["status"] == "PASS"
    assert res["z_w1_diag_r99"] < 12.0
    assert res["sym_intra_rmse"] < 1e-6
    assert res["sym_inter_disto_rmse"] < 1e-6
    assert res["sym_inter_cluster_k4_rmse"] < 1e-6


def test_gate101a_streaming_subspace_recovers_exact_low_rank_and_detects_full_rank() -> None:
    """Verify streaming right-subspace finds exact top-r for low-rank and flags high-rank noise."""
    torch.manual_seed(1011)
    c_dim, n_val, r_true = 4, 48, 6
    u = torch.randn((c_dim, n_val, r_true))
    v = torch.randn((c_dim, n_val, r_true))
    a_lr = torch.bmm(u, v.transpose(1, 2))  # exact rank-6 per channel

    q_per = gate101._streaming_right_subspace(
        lambda r0, r1: a_lr[:, r0:r1, :],
        c_dim=c_dim, n_val=n_val, rank=8, oversample=4, n_iter=2,
        shared_across_channels=False, band_rows=16, device=torch.device("cpu"), seed=1,
    )
    assert tuple(q_per.shape) == (c_dim, n_val, 8)
    recon = torch.bmm(torch.bmm(a_lr, q_per), q_per.transpose(1, 2))
    rmse_lr, _ = gate101._rel_rmse_and_cos(recon, a_lr)
    assert rmse_lr < 1e-4

    # Shared spatial basis across channels (all channels share one right subspace V_shared)
    v_sh = torch.randn((n_val, r_true))
    a_sh = torch.matmul(u, v_sh.T)  # [C, N, N] sharing one N x 6 right subspace
    q_sh = gate101._streaming_right_subspace(
        lambda r0, r1: a_sh[:, r0:r1, :],
        c_dim=c_dim, n_val=n_val, rank=8, oversample=4, n_iter=2,
        shared_across_channels=True, band_rows=16, device=torch.device("cpu"), seed=2,
    )
    assert tuple(q_sh.shape) == (n_val, 8)
    recon_sh = torch.matmul(torch.matmul(a_sh, q_sh), q_sh.T)
    rmse_sh, _ = gate101._rel_rmse_and_cos(recon_sh, a_sh)
    assert rmse_sh < 1e-4

    # Full-rank random matrix should NOT falsely appear low-rank at r=6
    a_full = torch.randn((c_dim, n_val, n_val))
    q_bad = gate101._streaming_right_subspace(
        lambda r0, r1: a_full[:, r0:r1, :],
        c_dim=c_dim, n_val=n_val, rank=6, oversample=4, n_iter=2,
        shared_across_channels=False, band_rows=16, device=torch.device("cpu"), seed=3,
    )
    recon_bad = torch.bmm(torch.bmm(a_full, q_bad), q_bad.transpose(1, 2))
    rmse_bad, _ = gate101._rel_rmse_and_cos(recon_bad, a_full)
    assert rmse_bad > 0.60


def test_gate101b_detects_symmetry_breaking_and_hetero_homomer_pairs() -> None:
    """Verify Gate 101B reports high RMSE when copies diverge and handles 2-entity homomers cleanly."""
    torch.manual_seed(1012)
    # 2 copies of entity 0 (len 8) + 2 copies of entity 1 (len 6) = 28 tokens, random independent blocks!
    n_tot = 28
    z_rand = torch.randn((n_tot, n_tot, 4))
    asym = torch.tensor([0] * 8 + [1] * 8 + [2] * 6 + [3] * 6)
    ent = torch.tensor([0] * 16 + [1] * 12)
    sym_id = torch.tensor([0] * 8 + [1] * 8 + [0] * 6 + [1] * 6)
    chains = gate101.extract_entity_chains(asym, ent, sym_id)
    res = gate101.evaluate_homomer_symmetry(z_rand, torch.arange(n_tot), chains, edist=None)
    assert res["has_homomers"] is True
    assert set(res["intra_chain"].keys()) == {"0", "1"}
    assert set(res["inter_chain"].keys()) == {"e0_e0", "e0_e1", "e1_e0", "e1_e1"}
    assert res["intra_chain"]["0"]["rel_rmse"] > 0.50
    assert set(res["intra_chain"]["0"]["per_copy_rmse"].keys()) == {"0", "1"}
    assert res["inter_chain"]["e0_e1"]["cyclic_sym"]["rel_rmse"] > 0.50
    # Verify --skip-101a CLI flag and SKIPPED verdict classification
    ns = gate101.parse_args(["--stage", "audit", "--out", "/tmp/g101", "--skip-101a"])
    assert ns.skip_101a is True
    ver = gate101._decide_verdicts({"trimul_lowrank_summary": {}, "symmetry_final_z": res})
    assert ver["part_101a"] == "SKIPPED"


def test_gate101_render_report_handles_ok_and_oom() -> None:
    doc = {
        "commit": "abc1234",
        "hostname": "test",
        "gpu_name": "cpu",
        "seed": 1,
        "runs": {
            "8k_8vb4/boltz2": {"status": "oom", "error": "CUDA OOM"},
        },
    }
    md = gate101._render_report(doc)
    assert "Gate 101" in md and "CUDA OOM" in md


def test_gate101_trunk_hook_signatures_match_gpu_stack() -> None:
    """Guard against keyword mismatches in monkeypatched trunk_gpu hooks."""
    import inspect

    from src.stacks import gpu as trunk_gpu

    tm_params = set(inspect.signature(trunk_gpu.triangle_multiplication).parameters)
    ta_params = set(inspect.signature(trunk_gpu.triangle_attention).parameters)
    pf_params = set(inspect.signature(trunk_gpu.pairformer_stack).parameters)
    assert {"w", "act", "pair_mask", "outgoing", "policy", "conventions"}.issubset(tm_params)
    assert {"w", "act", "pair_mask", "transpose", "policy", "conventions"}.issubset(ta_params)
    assert {"blocks", "pair", "single", "pair_mask", "seq_mask", "policy", "conventions", "inplace", "extra_logit_bias"}.issubset(pf_params)

