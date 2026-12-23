"""Unit tests for Gate 98 (Recycle-Folded Head-Adaptive Sparse + Low-Bit + Host Co-Design Audit)."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93
from benchmarks.accuracy import gate98_sparse_codesign_audit as gate98
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.ops.weights import TriangleAttentionWeights


def test_gate98_stage_check_passes_on_cpu() -> None:
    res = gate98.run_stage_check()
    assert res["status"] == "PASS"
    assert res["trunk_b16_cdf995_rmse"] < 0.02
    assert res["trunk_per_head_skip"][0] > 0.75
    assert res["trunk_per_head_skip"][2] < 0.15


def test_gate98_trunk_extract_integration_and_report_rendering() -> None:
    torch.manual_seed(11)
    n, c, h, d = 70, 32, 4, 8
    act = torch.randn((n, n, c), dtype=torch.bfloat16)
    pm = torch.ones((n, n), dtype=torch.bool)
    pm[66:, :] = False
    pm[:, 66:] = False
    w = TriangleAttentionWeights(
        norm_scale=torch.ones((c,), dtype=torch.bfloat16),
        norm_offset=torch.zeros((c,), dtype=torch.bfloat16),
        pair_bias=torch.randn((c, h), dtype=torch.bfloat16) * 0.2,
        q=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        k=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        v=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        gate=torch.randn((c, h * d), dtype=torch.bfloat16) * 0.1,
        output=torch.randn((h * d, c), dtype=torch.bfloat16) * 0.1,
        num_heads=h,
    )
    res = gate93._extract_valid_triattn_qkvb(
        act, pm, w, transpose=False, conventions=AF3_TRUNK_CONVENTIONS, sample_rows=2, sample_queries=32
    )
    assert res is not None
    q_sub, k_full, v_full, bias_sub, _km, _rp, _qp, n_valid = res
    assert n_valid == 66 and q_sub.shape[0] == 2

    met = gate98.evaluate_trunk_triattn_audit(q_sub, k_full, v_full, bias_sub, scale=float(d) ** -0.5)
    met.update({"model": "af3", "pass_idx": 10, "block_idx": 0, "direction": "start", "observer_s": 0.01})
    tr_sum = gate98._summarize_trunk_observations([met])
    assert tr_sum["final_pass"] == 10
    assert "10" in tr_sum["by_pass"]

    df_met = gate98.evaluate_diffusion_3tier_audit(
        q_sub[0, :, :32, :], k_full[0, :, :32, :], v_full[0, :, :32, :], bias_sub[:, :32, :32], scale=float(d) ** -0.5
    )
    df_met.update({"model": "af3", "step_idx": 185, "t_hat": 0.5, "block_idx": 0, "observer_s": 0.01})
    df_sum = gate98._summarize_diff_observations([df_met])
    report = gate98._render_report({
        "commit": "test",
        "hostname": "local",
        "gpu_name": "cpu",
        "case": "test",
        "seed": 1,
        "samples": 1,
        "models": {
            "af3": {
                "wall_s": 1.0,
                "verdict_98": "TEST",
                "trunk_summary": tr_sum,
                "diff_summary": df_sum,
                "outer_2x2_smoothness": [{"bilinear_rel_rmse": 0.1, "nearest_rel_rmse": 0.2}],
            }
        },
    })
    assert "Gate 98:" in report and "Shared-`B`" in report and "3-Tier Co-Design" in report
