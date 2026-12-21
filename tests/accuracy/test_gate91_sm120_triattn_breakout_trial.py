"""CPU-only unit tests for Gate 91: Standalone SM120 Blackwell TriAttn Breakout Micro-Trial."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.kernels import _gate91_sm120_triattn_cuda as g91_cuda
from benchmarks.kernels import gate91_sm120_triattn_breakout_trial as g91_trial
from src.kernels.flash_attention import reference_attention

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate91_sm120_triattn_breakout_job.sh"


# ------------------------------------------------------------------ 1. FMA Poly exp2, UE4M3 & E2M1 Math


def test_fma_poly_exp2_accuracy_and_boundaries() -> None:
    xs_unit = torch.linspace(0.0, 1.0, 8193, dtype=torch.float32)
    poly_unit = g91_cuda.fma_poly_exp2_torch(xs_unit)
    true_unit = torch.exp2(xs_unit)
    rel_unit = float(((poly_unit - true_unit).abs() / true_unit).max().item())
    assert rel_unit < 1.5e-4
    # Monotonic non-decreasing on [0, 1] and exact C0 endpoints p(0)=1, p(1)=2.
    assert bool((poly_unit[1:] >= poly_unit[:-1]).all().item())
    assert float(poly_unit[0].item()) == 1.0
    assert float(poly_unit[-1].item()) == 2.0

    xs_wide = torch.linspace(-20.0, 10.0, 12001, dtype=torch.float32)
    poly_wide = g91_cuda.fma_poly_exp2_torch(xs_wide)
    true_wide = torch.exp2(xs_wide)
    rel_wide = float(((poly_wide - true_wide).abs() / true_wide).max().item())
    assert rel_wide < 1.5e-4

    edges = torch.tensor([-1e30, -200.0, -126.0, -1e-20, 0.0, 1.0, 7.0, 127.0, 200.0], dtype=torch.float32)
    vals = g91_cuda.fma_poly_exp2_torch(edges)
    assert bool(torch.isfinite(vals).all().item())
    assert float(vals[0].item()) == 0.0
    assert float(vals[1].item()) == 0.0
    assert float(vals[2].item()) == 0.0
    assert abs(float(vals[3].item()) - 1.0) < 1e-6
    assert float(vals[4].item()) == 1.0
    assert float(vals[5].item()) == 2.0
    assert float(vals[6].item()) == 128.0
    assert float(vals[7].item()) == float(2.0**127)
    assert float(vals[8].item()) == float(2.0**127)


def test_encode_ue4m3_pow2_exact_bits_and_clamping() -> None:
    sh = torch.arange(-7, 7, dtype=torch.int32)
    ue_byte, scale_f32 = g91_cuda.encode_ue4m3_pow2(sh)
    expected_e = 7 - sh
    assert torch.equal(ue_byte, (expected_e << 3).to(torch.uint8))
    assert torch.equal(ue_byte.view(torch.float8_e4m3fn).float(), scale_f32)
    assert torch.allclose(scale_f32, torch.exp2(-sh.float()), atol=0.0, rtol=0.0)
    # Out-of-range shifts clamp cleanly to [-7, 6] -> UE4M3 bytes [0x70, 0x08].
    oob = torch.tensor([-25, -8, 7, 42], dtype=torch.int32)
    ue_oob, sc_oob = g91_cuda.encode_ue4m3_pow2(oob)
    assert ue_oob.tolist() == [0x70, 0x70, 0x08, 0x08]
    assert sc_oob.tolist() == [128.0, 128.0, 0.015625, 0.015625]


def test_quantize_e2m1_ties_to_even_and_saturation() -> None:
    # Exact tie midpoints must round to even E2M1 indices {0, 2, 4, 6} -> values {0, 1, 2, 4}.
    x = torch.tensor([0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 12.0, -0.75, -10.0], dtype=torch.float32)
    expected = torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, -1.0, -6.0], dtype=torch.float32)
    got = g91_cuda.quantize_e2m1_torch(x)
    assert torch.equal(got, expected)


def test_direct_nvfp4_p_tail_beats_unshifted_by_at_least_5x() -> None:
    gen = torch.Generator(device="cpu").manual_seed(91001)
    # Tail sub-blocks 5..7 log2 units below m_running = 0.0.
    logits = 0.6 * torch.randn((4, 4, 64, 64), generator=gen) - 6.0
    m_run = torch.zeros((4, 4, 64, 1), dtype=torch.float32)
    res = g91_cuda.direct_nvfp4_p_block_ref(logits, m_run, skip_thresh=0.0)
    err_naive = float((res["p_naive"] - res["p_true"]).norm().item())
    err_direct = float((res["p_direct"] - res["p_true"]).norm().item())
    assert err_naive / max(err_direct, 1e-12) >= 5.0

    # Unrescaled peak at +7.0 above m_running must not clip (sh = -7, UE4M3 = 128.0).
    hi_logits = torch.full((1, 1, 1, 64), 7.0, dtype=torch.float32)
    hi_res = g91_cuda.direct_nvfp4_p_block_ref(hi_logits, torch.zeros((1, 1, 1, 1)), skip_thresh=0.0)
    assert torch.allclose(hi_res["p_direct"], torch.full_like(hi_logits, 128.0), atol=1e-4)
    assert hi_res["ue_byte"].tolist() == [[[[0x70, 0x70, 0x70, 0x70]]]]

    # Fully masked sub-group produces ue_byte == 0 and exact 0.0 weights.
    masked_logits = torch.full((1, 1, 1, 64), g91_cuda.MASKED_LOGIT_FILL, dtype=torch.float32)
    masked_logits[..., :16] = 0.0
    m_res = g91_cuda.direct_nvfp4_p_block_ref(masked_logits, torch.zeros((1, 1, 1, 1)), skip_thresh=0.0)
    assert m_res["ue_byte"][0, 0, 0, 1:].tolist() == [0, 0, 0]
    assert bool((m_res["p_direct"][..., 16:] == 0.0).all().item())


# ------------------------------------------------------------------ 2. Algorithmic Properties & Parity


def test_conditional_rescaling_tau7_equivalence_and_skip_rate() -> None:
    gen = torch.Generator(device="cpu").manual_seed(91002)
    q = (0.4 * torch.randn((2, 4, 192, 32), generator=gen)).to(torch.bfloat16)
    k = (0.4 * torch.randn((2, 4, 192, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.3 * torch.randn((2, 4, 192, 32), generator=gen)).to(torch.bfloat16)
    bias = 0.2 * torch.randn((4, 192, 192), generator=gen)
    bias[:, :, 64:128] += 2.0
    bias[:, :, 128:192] += 4.0
    bias = bias.to(torch.bfloat16)
    km = torch.ones((2, 192), dtype=torch.uint8)

    o0, s0 = g91_cuda.triattn_breakout_cpu_ref(
        q, k, v, bias, km,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_MUFU, tau=0.0, skip_thresh=0.0,
    )
    o7, s7 = g91_cuda.triattn_breakout_cpu_ref(
        q, k, v, bias, km,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_MUFU, tau=7.0, skip_thresh=0.0,
    )
    m = g91_trial.accuracy_metrics_f64(o7, o0.float())
    assert m["cos_f64"] >= 0.9999
    assert m["rel_rmse"] < 0.01
    assert s7["rescale_frac"] < s0["rescale_frac"]
    assert s7["rescale_frac"] == 0.0
    assert s0["rescale_frac"] > 0.9


def test_dead_tile_skip_bound_and_nonzero_skip_rate() -> None:
    gen = torch.Generator(device="cpu").manual_seed(91003)
    q = (0.3 * torch.randn((2, 4, 192, 32), generator=gen)).to(torch.bfloat16)
    k = (0.3 * torch.randn((2, 4, 192, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.3 * torch.randn((2, 4, 192, 32), generator=gen)).to(torch.bfloat16)
    bias = 0.2 * torch.randn((4, 192, 192), generator=gen)
    bias[:, :, :64] += 16.0
    bias = bias.to(torch.bfloat16)
    km = torch.ones((2, 192), dtype=torch.uint8)

    o_no, st_no = g91_cuda.triattn_breakout_cpu_ref(
        q, k, v, bias, km,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=0.0,
    )
    o_sk, st_sk = g91_cuda.triattn_breakout_cpu_ref(
        q, k, v, bias, km,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
    )
    assert st_no["tile_skip_frac"] == 0.0
    assert st_sk["tile_skip_frac"] > 0.5
    m = g91_trial.accuracy_metrics_f64(o_sk, o_no.float())
    assert m["rel_rmse"] < 1e-3
    assert m["cos_f64"] >= 0.99999


def test_diagtile_exact_protection_improves_over_bulk_nvfp4() -> None:
    gen = torch.Generator(device="cpu").manual_seed(91004)
    n = 128
    q = (0.4 * torch.randn((2, 4, n, 32), generator=gen)).to(torch.bfloat16)
    k = (0.4 * torch.randn((2, 4, n, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.35 * torch.randn((2, 4, n, 32), generator=gen)).to(torch.bfloat16)
    v[:, :, ::16, 0] = 24.0
    bias = 0.25 * torch.randn((4, n, n), generator=gen)
    idx = torch.arange(n)
    bias[:, idx, idx] += 6.0
    bias = bias.to(torch.bfloat16)
    km = torch.ones((2, n), dtype=torch.uint8)

    ref_f32 = reference_attention(
        q.float(), k.float(), v.float(),
        bias=bias.float()[None].expand(2, 4, n, n), key_mask=km.bool(), mask_mode="where",
    )
    bf16_ref = reference_attention(
        q, k, v, bias=bias[None].expand(2, 4, n, n), key_mask=km.bool(), mask_mode="where",
    )
    o_bulk, _ = g91_cuda.triattn_breakout_cpu_ref(
        q, k, v, bias, km,
        mode=g91_cuda.MODE_FP8QK_NVFP4PV, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
    )
    o_diag, _ = g91_cuda.triattn_breakout_cpu_ref(
        q, k, v, bias, km,
        mode=g91_cuda.MODE_FP8QK_NVFP4PV, hp_mode=g91_cuda.HP_MODE_DIAGTILE,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
    )
    m_bulk = g91_trial.accuracy_metrics_f64(o_bulk, ref_f32, bf16_ref=bf16_ref)
    m_diag = g91_trial.accuracy_metrics_f64(o_diag, ref_f32, bf16_ref=bf16_ref)
    assert m_diag["rel_rmse"] < m_bulk["rel_rmse"] * 0.25
    assert m_diag["ratio_to_bf16_err"] < m_bulk["ratio_to_bf16_err"]
    assert m_diag["cos_f64"] >= g91_trial.MIN_COS_F64_NVFP4


def test_exp_modes_mufu_hybrid_poly_parity() -> None:
    gen = torch.Generator(device="cpu").manual_seed(91005)
    q = (0.4 * torch.randn((2, 4, 96, 32), generator=gen)).to(torch.bfloat16)
    k = (0.4 * torch.randn((2, 4, 96, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.3 * torch.randn((2, 4, 96, 32), generator=gen)).to(torch.bfloat16)
    bias = (0.3 * torch.randn((4, 96, 96), generator=gen)).to(torch.bfloat16)
    km = torch.ones((2, 96), dtype=torch.uint8)

    for mode in (g91_cuda.MODE_FP8_QKVP, g91_cuda.MODE_FP8QK_NVFP4PV):
        o_mufu, _ = g91_cuda.triattn_breakout_cpu_ref(q, k, v, bias, km, mode=mode, exp_mode=g91_cuda.EXP_MODE_MUFU)
        o_hyb, _ = g91_cuda.triattn_breakout_cpu_ref(q, k, v, bias, km, mode=mode, exp_mode=g91_cuda.EXP_MODE_HYBRID)
        o_poly, _ = g91_cuda.triattn_breakout_cpu_ref(q, k, v, bias, km, mode=mode, exp_mode=g91_cuda.EXP_MODE_FMA_POLY)
        assert g91_trial.accuracy_metrics_f64(o_hyb, o_mufu.float())["cos_f64"] >= 0.9999
        assert g91_trial.accuracy_metrics_f64(o_poly, o_mufu.float())["cos_f64"] >= 0.9999


def test_bias_prescaled_log2_equivalence() -> None:
    gen = torch.Generator(device="cpu").manual_seed(91006)
    q = (0.4 * torch.randn((2, 4, 73, 32), generator=gen)).to(torch.bfloat16)
    k = (0.4 * torch.randn((2, 4, 73, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.3 * torch.randn((2, 4, 73, 32), generator=gen)).to(torch.bfloat16)
    bias_raw = (0.4 * torch.randn((4, 73, 73), generator=gen)).to(torch.bfloat16)
    bias_l2 = (bias_raw.float() * g91_cuda.LOG2_E).to(torch.bfloat16)
    km = torch.ones((2, 73), dtype=torch.uint8)

    o_raw, _ = g91_cuda.triattn_breakout_cpu_ref(q, k, v, bias_raw, km, bias_prescaled_log2=False)
    o_l2, _ = g91_cuda.triattn_breakout_cpu_ref(q, k, v, bias_l2, km, bias_prescaled_log2=True)
    m = g91_trial.accuracy_metrics_f64(o_l2, o_raw.float())
    assert m["cos_f64"] >= 0.99995
    assert m["rel_rmse"] < 5e-3


@pytest.mark.parametrize("n_tok", [0, 16, 67, 95])
def test_all_masked_rows_and_partial_tail_sizes(n_tok: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(91010 + n_tok)
    rows = 3
    q = (0.4 * torch.randn((rows, 4, n_tok, 32), generator=gen)).to(torch.bfloat16)
    k = (0.4 * torch.randn((rows, 4, n_tok, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.3 * torch.randn((rows, 4, n_tok, 32), generator=gen)).to(torch.bfloat16)
    bias = (0.2 * torch.randn((4, n_tok, n_tok), generator=gen)).to(torch.bfloat16)
    km = torch.ones((rows, n_tok), dtype=torch.uint8)
    km[0, :] = 0  # All-masked row 0
    if n_tok > 3:
        km[1, -3:] = 0

    for mode in (g91_cuda.MODE_FP8_QKVP, g91_cuda.MODE_FP8QK_NVFP4PV):
        out, _ = g91_cuda.triattn_breakout_cpu_ref(q, k, v, bias, km, mode=mode, hp_mode=g91_cuda.HP_MODE_DIAGTILE)
        assert tuple(out.shape) == (rows, 4, n_tok, 32)
        assert bool(torch.isfinite(out).all().item())
        assert bool((out[0] == 0.0).all().item())


# ------------------------------------------------------------------ 3. Guards: Stand-In, Layout, Precheck Mutant


def test_swapped_head_standin_guard_rejects_broken_output() -> None:
    case = g91_trial.build_precheck_cases()[1]
    q, k, v, bias, km = g91_trial._make_precheck_tensors(case, torch.device("cpu"))
    ref_f32 = reference_attention(
        q.float(), k.float(), v.float(),
        bias=bias.float()[None].expand(case["rows"], 4, case["n_tok"], case["n_tok"]),
        key_mask=km.bool(), mask_mode="where",
    )
    cand, _ = g91_cuda.triattn_breakout_cpu_ref(q, k, v, bias, km, mode=g91_cuda.MODE_FP8_QKVP)
    res_ok = g91_trial.check_attention_parity_with_standin_guard(cand[1:], ref_f32[1:], min_cos_f64=0.995, max_rel_rmse=0.10)
    assert res_ok["passed"] is True
    assert res_ok["candidate_ok"] is True
    assert res_ok["standin_rejected"] is True

    broken = g91_trial.make_swapped_head_standin(cand[1:])
    res_bad = g91_trial.check_attention_parity_with_standin_guard(broken, ref_f32[1:], min_cos_f64=0.995, max_rel_rmse=0.10)
    assert res_bad["candidate_ok"] is False
    assert res_bad["passed"] is False


def test_packed_5d_layout_zero_copy_and_fake_launcher_rejects_unpacked() -> None:
    def _fake_third_party_launcher(q_5d: torch.Tensor) -> torch.Tensor:
        # Mirrors a third-party launcher forwarding only outer dims & requiring packed [1, rows, N, H, D].
        g91_trial.assert_packed_5d_layout(q_5d, expected_head_dim=32)
        return q_5d.sum(dim=-1)

    packed = torch.randn((1, 7, 37, 4, 32), dtype=torch.bfloat16)
    p_view, copied_p = g91_trial.ensure_packed_5d_layout(packed)
    assert copied_p is False
    assert p_view.data_ptr() == packed.data_ptr()
    assert tuple(_fake_third_party_launcher(p_view).shape) == (1, 7, 37, 4)

    unpacked = torch.randn((1, 7, 4, 37, 32), dtype=torch.bfloat16).permute(0, 1, 3, 2, 4)
    with pytest.raises(ValueError, match="Unpacked"):
        _fake_third_party_launcher(unpacked)

    fixed, copied_u = g91_trial.ensure_packed_5d_layout(unpacked)
    assert copied_u is True
    assert tuple(_fake_third_party_launcher(fixed).shape) == (1, 7, 37, 4)


def test_precheck_mutant_fails_when_tail_band_or_all_masked_dropped() -> None:
    cases = g91_trial.build_precheck_cases()
    ok = g91_trial.validate_precheck_cases(cases, min_calls_per_kernel=2)
    assert ok["passed"] is True

    # Mutant 1: drop partial tail-band cases (keep only 64-aligned N=64).
    no_tail = [c for c in cases if (int(c["n_tok"]) % 64) == 0]
    m_no_tail = g91_trial.validate_precheck_cases(no_tail, min_calls_per_kernel=2)
    assert m_no_tail["passed"] is False
    assert any("tail" in r for r in m_no_tail["reasons"])

    # Mutant 2: strip all-masked row flag from every case.
    no_masked = [{**c, "has_all_masked_row": False} for c in cases]
    m_no_masked = g91_trial.validate_precheck_cases(no_masked, min_calls_per_kernel=2)
    assert m_no_masked["passed"] is False
    assert any("all-masked" in r for r in m_no_masked["reasons"])

    # Mutant 3: only 1 call per kernel (fails cached direct-path check).
    m_one_call = g91_trial.validate_precheck_cases(cases, min_calls_per_kernel=1)
    assert m_one_call["passed"] is False


# ------------------------------------------------------------------ 4. SMEM, CUDA PTX Syntax & Symbol Resolution


def test_smem_budget_and_cuda_ptx_syntax_zero_warnings() -> None:
    smem = g91_cuda.compute_gate91_smem_bytes()
    assert smem["triattn_breakout_bulk_smem_bytes"] == 32384
    assert smem["triattn_breakout_diagtile_smem_bytes"] == 48768
    assert smem["max_kernel_smem_bytes"] <= 49_152
    assert smem["max_kernel_smem_bytes"] <= 101_376
    assert smem["bulk_ctas_per_sm120"] >= 3
    assert smem["diagtile_ctas_per_sm120"] >= 2

    syn = g91_cuda.check_gate91_cuda_syntax()
    assert syn["passed"] is True
    assert syn["zero_warnings"] is True
    assert syn["cu"]["missing_tokens"] == []
    assert syn["cpp"]["missing_tokens"] == []


def test_arm_specs_symbol_resolution_without_cuda() -> None:
    expected_arms = {
        "ref_bf16_cute",
        "ctrl_fp8_mufu",
        "fp8_fma_exp2_noskip",
        "fp8_fma_exp2_skip",
        "fp8qk_nvfp4pv_direct",
        "fp8qk_nvfp4pv_diagtile",
    }
    assert set(g91_trial.ARM_SPECS.keys()) == expected_arms
    res = g91_trial.resolve_arm_symbols()
    assert res["passed"] is True
    assert res["missing"] == []

    # Bogus symbol ref MUST fail resolution.
    bad = g91_trial.resolve_arm_symbols(
        {"broken_arm": {"symbol_refs": (("benchmarks.kernels._gate91_sm120_triattn_cuda", "nonexistent_fn"),)}}
    )
    assert bad["passed"] is False
    assert len(bad["missing"]) == 1


# ------------------------------------------------------------------ 5. Amdahl Desk Estimate & Verdict Rules


def test_desk_amdahl_e2e_estimate_exact_formula() -> None:
    id_est = g91_trial.compute_desk_amdahl_e2e_estimate(1.0)
    assert id_est["label"] == "desk_estimate_not_measured_e2e"
    assert id_est["est_trunk_speedup"] == 1.0
    assert id_est["est_e2e_speedup"] == 1.0

    est = g91_trial.compute_desk_amdahl_e2e_estimate(1.60)
    exp_trunk = 1.0 / ((1.0 - 0.6664) + 0.6664 / 1.60)
    exp_e2e = 1.0 / ((1.0 - 0.846) + 0.846 / exp_trunk)
    assert math.isclose(est["est_trunk_speedup"], round(exp_trunk, 4), rel_tol=0.0, abs_tol=1e-4)
    assert math.isclose(est["est_e2e_speedup"], round(exp_e2e, 4), rel_tol=0.0, abs_tol=1e-4)
    assert "diffusion (1.0x)" in est["unwired_modes_at_1x"]


def _make_passing_report() -> dict[str, Any]:
    rows = []
    for orient in ("starting", "ending"):
        rows.extend([
            {
                "stage": "fullop", "case": "8k_8vb4", "tokens": 8256, "orientation": orient,
                "arm": "ref_bf16_cute", "input_origin": "real_af3_block0",
                "median_ms": 100.0, "det5x": True,
                "speedup_vs_bf16": 1.0, "speedup_vs_ctrl_fp8": 0.78,
                "accuracy_vs_bf16_f64": {"finite": True, "cos_f64": 1.0},
            },
            {
                "stage": "fullop", "case": "8k_8vb4", "tokens": 8256, "orientation": orient,
                "arm": "ctrl_fp8_mufu", "input_origin": "real_af3_block0",
                "median_ms": 78.0, "det5x": True,
                "speedup_vs_bf16": 1.282, "speedup_vs_ctrl_fp8": 1.0,
                "accuracy_vs_bf16_f64": {"finite": True, "cos_f64": 0.9997},
            },
            {
                "stage": "fullop", "case": "8k_8vb4", "tokens": 8256, "orientation": orient,
                "arm": "fp8qk_nvfp4pv_diagtile", "input_origin": "real_af3_block0",
                "median_ms": 58.0, "det5x": True,
                "speedup_vs_bf16": 1.7241, "speedup_vs_ctrl_fp8": 1.3448,
                "accuracy_vs_bf16_f64": {"finite": True, "cos_f64": 0.9985},
            },
        ])
    return {
        "precheck": {"passed": True, "sass_audit": {"duplicate_symbols": []}},
        "kernel_rows": [],
        "fullop_rows": rows,
    }


def test_verdict_go_and_nogo_guards() -> None:
    rep_go = _make_passing_report()
    v_go = g91_trial.evaluate_gate91_verdict(rep_go)
    assert v_go["status"] == "GO"
    assert v_go["passed"] is True
    assert v_go["best_qualifying_arm_8k"] == "fp8qk_nvfp4pv_diagtile"

    # Zero-ms timing guard -> NO_GO.
    rep_zero = _make_passing_report()
    rep_zero["fullop_rows"][2]["median_ms"] = 0.0
    assert g91_trial.evaluate_gate91_verdict(rep_zero)["status"] == "NO_GO"

    # det5x=False -> NO_GO.
    rep_det = _make_passing_report()
    rep_det["fullop_rows"][2]["det5x"] = False
    assert g91_trial.evaluate_gate91_verdict(rep_det)["status"] == "NO_GO"

    # cos_f64 below NVFP4 bar (0.995) -> NO_GO.
    rep_cos = _make_passing_report()
    for r in rep_cos["fullop_rows"]:
        if r["arm"] == "fp8qk_nvfp4pv_diagtile":
            r["accuracy_vs_bf16_f64"]["cos_f64"] = 0.98
    assert g91_trial.evaluate_gate91_verdict(rep_cos)["status"] == "NO_GO"

    # Below 1.60x vs BF16 -> NO_GO.
    rep_bf = _make_passing_report()
    for r in rep_bf["fullop_rows"]:
        if r["arm"] == "fp8qk_nvfp4pv_diagtile":
            r["speedup_vs_bf16"] = 1.55
    assert g91_trial.evaluate_gate91_verdict(rep_bf)["status"] == "NO_GO"

    # Below 1.25x vs ctrl_fp8 -> NO_GO.
    rep_ctrl = _make_passing_report()
    for r in rep_ctrl["fullop_rows"]:
        if r["arm"] == "fp8qk_nvfp4pv_diagtile":
            r["speedup_vs_ctrl_fp8"] = 1.20
    assert g91_trial.evaluate_gate91_verdict(rep_ctrl)["status"] == "NO_GO"

    # generated_input cannot decide GO -> NO_GO.
    rep_gen = _make_passing_report()
    for r in rep_gen["fullop_rows"]:
        r["input_origin"] = "generated_input"
    v_gen = g91_trial.evaluate_gate91_verdict(rep_gen)
    assert v_gen["status"] == "NO_GO"
    assert any("generated_input" in reason for reason in v_gen["reasons"])

    # Duplicate SASS symbol -> NO_GO.
    rep_dup = _make_passing_report()
    rep_dup["precheck"]["sass_audit"]["duplicate_symbols"] = ["triattn_breakout_sm120a_kernel"]
    assert g91_trial.evaluate_gate91_verdict(rep_dup)["status"] == "NO_GO"


# ------------------------------------------------------------------ 6. CLI Self-Check, Dry-Run & Cluster Wrapper


def test_cli_stage_check_and_dry_run_cpu(tmp_path: Path) -> None:
    out_json = tmp_path / "gate91_check.json"
    rc = g91_trial.main(["--stage", "check", "--device", "cpu", "--out", str(out_json)])
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["passed"] is True
    assert doc["gate"] == "gate91_sm120_triattn_breakout"
    assert doc["direct_nvfp4_p"]["tail_improvement_x"] >= 5.0
    assert doc["swapped_head_standin_guard"]["standin_rejected"] is True

    rc_dry = g91_trial.main(
        ["--dry-run", "--stage", "all", "--node", "fuse3", "--card", "pro6000-any", "--precheck-timeout", "120"]
    )
    assert rc_dry == 0


def test_cluster_job_script_syntax_executable_and_guards() -> None:
    assert JOB_SCRIPT.is_file()
    assert os.access(JOB_SCRIPT, os.X_OK), "gate91_sm120_triattn_breakout_job.sh must be executable"
    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    text = JOB_SCRIPT.read_text(encoding="utf-8")
    for required in (
        "SF_NODE=fuse3",
        "SF_CARD=pro6000-any",
        "G91_STAGE=all",
        "4k_10fd+8k_8vb4",
        "-t 00:30:00",
        "--precheck-timeout",
        "gpu_env.sh",
        "$SF_DATA",
        "TORCH_EXTENSIONS_DIR",
        "gate91_sm120_triattn_breakout_trial.py",
    ):
        assert required in text, f"Missing {required!r} in {JOB_SCRIPT.name}"


def test_partial_tail_column_band_buffers_support_view_2d() -> None:
    """Partial tail column bands (transpose=True, band < band_rows) must support fused_linear's .view(-1, hd)."""
    n_tok, band_rows, tail_band, hd = 95, 37, 21, 128
    buf_col = torch.empty((n_tok, band_rows, hd), dtype=torch.bfloat16)
    out_tail = buf_col.view(-1)[: n_tok * tail_band * hd].view(n_tok, tail_band, hd)
    assert out_tail.shape == (n_tok, tail_band, hd)
    assert out_tail.is_contiguous()
    assert out_tail.view(-1, hd).shape == (n_tok * tail_band, hd)
    assert out_tail.data_ptr() == buf_col.data_ptr()

    out_full = buf_col.view(-1)[: n_tok * band_rows * hd].view(n_tok, band_rows, hd)
    assert out_full.shape == (n_tok, band_rows, hd)
    assert out_full.is_contiguous()
    assert out_full.view(-1, hd).shape == (n_tok * band_rows, hd)

    src_g91 = (REPO_ROOT / "benchmarks" / "kernels" / "gate91_sm120_triattn_breakout_trial.py").read_text(encoding="utf-8")
    src_g81b = (REPO_ROOT / "benchmarks" / "kernels" / "gate81b_fp8_triattn_fused_trial.py").read_text(encoding="utf-8")
    assert "self.out_col[:, :band]" not in src_g91
    assert 'bufs["out"][:, :band]' not in src_g81b
    assert 'out_bufs["gate"][:, :b]' not in src_g81b


def test_spawn_child_precheck_preserves_json_on_nonzero_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """When --precheck-child exits 1 after printing a failing JSON summary, preserve its checks & audit."""
    fake_payload = {"passed": False, "nvfp4_sf_layout": 1, "checks": [{"case": "x", "ok": False, "max_abs_vs_cpu_ref": 0.42}]}

    class _Proc:
        returncode = 1
        stdout = "debug line\n" + json.dumps(fake_payload) + "\n"
        stderr = ""

    monkeypatch.setattr(g91_trial.subprocess, "run", lambda *a, **kw: _Proc())
    out = g91_trial._spawn_child_precheck("cuda:0", timeout_s=30)
    assert out["passed"] is False
    assert out["returncode"] == 1
    assert out["nvfp4_sf_layout"] == 1
    assert out["checks"][0]["max_abs_vs_cpu_ref"] == 0.42


def test_precheck_v_prequant_mul_inv_parity_and_where_mask_contract() -> None:
    """CPU ref V prequant must mirror CUDA's reciprocal-multiply; where-masked rows match mean(v), not 0."""
    c_tail = g91_trial.build_precheck_cases()[0]
    q, k, v, bias, km = g91_trial._make_precheck_tensors(c_tail, torch.device("cpu"))

    # Under AF3 mask_mode="where", an all-masked row produces uniform softmax = mean(v[0]) (nonzero here).
    ref_where = reference_attention(
        q, k, v,
        bias=bias[None].expand(c_tail["rows"], 4, c_tail["n_tok"], c_tail["n_tok"]),
        key_mask=km.bool(),
        mask_mode="where",
    )
    assert bool(torch.isfinite(ref_where).all().item())
    assert not bool((ref_where[0] == 0.0).all().item())
    assert torch.allclose(ref_where[0].float(), v[0].float().mean(dim=1, keepdim=True).expand_as(ref_where[0]), atol=0.05)

    # Confirm V FP8 and NVFP4 prequant helpers distinguish mul_inv=True (CUDA) vs direct division on midpoint ties.
    v_pad = v[:, :, :64, :].float().transpose(-1, -2)
    fp8_div = g91_cuda._qdq_fp8_e4m3_vec(v_pad, mul_inv=False)
    fp8_mul = g91_cuda._qdq_fp8_e4m3_vec(v_pad, mul_inv=True)
    nv4_div = g91_cuda._qdq_nvfp4_vec(v_pad, block_size=16, mul_inv=False)
    nv4_mul = g91_cuda._qdq_nvfp4_vec(v_pad, block_size=16, mul_inv=True)
    assert float((fp8_mul - fp8_div).abs().max().item()) > 0.05
    assert float((nv4_mul - nv4_div).abs().max().item()) > 0.25

    # Ensure warp-uniform quad_reduce_sum in Direct-NVFP4 P executes outside conditional branches.
    cu_src = g91_cuda.GATE91_TRIATTN_SM120A_CU
    assert "tile_l6_lo += quad_reduce_sum(p_sum_sg_lo) * pow2_lo;" in cu_src
    assert "tile_l6_hi += quad_reduce_sum(p_sum_sg_hi) * pow2_hi;" in cu_src
    assert "(out_bf1[0] == 0.0)" not in (REPO_ROOT / "benchmarks" / "kernels" / "gate91_sm120_triattn_breakout_trial.py").read_text(encoding="utf-8")
