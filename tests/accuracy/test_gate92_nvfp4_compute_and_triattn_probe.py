"""CPU unit tests for Gate 92 (Whole-Pipeline NVFP4 Compute & TriAttn Sparsity Diagnostic)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate90_bf16_dynamics_and_sr_probe as gate90
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92
from src.kernels.primitives import gated_linear_unit, linear
from src.models.af3 import atom_attention as af3_atom
from src.models.af3 import blocks as af3_blocks
from src.models.af3 import diffusion as af3_diff
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2 import atom_attention as boltz2_atom
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.ops.weights import MSAAttentionWeights, OuterProductMeanWeights, PairLogitsWeights, TransitionWeights
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from src.stacks.weights import MSABlockWeights

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate92_nvfp4_compute_and_triattn_job.sh"


# ------------------------------------------------------------------ 1. NVFP4 Linear Fake-Quant


def test_gate92_nvfp4_linear_fakequant_shapes_passthrough_and_parity() -> None:
    """Verify NVFP4 linear fake-quant parity with 1x16 E2M1, tail K, tiny/highest passthrough, and zeros."""
    gen = torch.Generator(device="cpu").manual_seed(92101)

    # Exact multiple of 16 (K=32, N=24), BF16, both AF3 [K, N] and Boltz-2 [N, K] layouts with bias.
    x = torch.randn((18, 32), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w_kn = (torch.randn((32, 24), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    b = torch.randn((24,), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    got_kn = gate92.nvfp4_linear_fakequant(x, w_kn, b, transpose_weight=False, use_triton=False)
    got_nk = gate92.nvfp4_linear_fakequant(x, w_kn.t().contiguous(), b, transpose_weight=True, use_triton=False)
    assert got_kn.dtype == torch.bfloat16 and got_kn.shape == (18, 24)
    assert torch.equal(got_kn, got_nk)

    # Exact parity with Gate 90's 1x16 E2M1 + UE4M3 quantizer on both activation and weight along K.
    xq = gate90.nvfp4_e2m1_quantize_1x16(x, stochastic=False, use_e4m3_scale=True)
    wq = gate90.nvfp4_e2m1_quantize_1x16(w_kn.t().contiguous(), stochastic=False, use_e4m3_scale=True)
    expected = (xq @ wq.t() + b.float()).to(torch.bfloat16)
    assert torch.equal(got_kn, expected)

    # Chunked path (row_chunk=5) must equal unchunked path bit-for-bit on CPU.
    got_chunked = gate92.nvfp4_linear_fakequant(x, w_kn, b, row_chunk=5, use_triton=False)
    assert torch.equal(got_chunked, got_kn)

    # Multi-dimensional output shape (AF3 QKV weight [C, H, D] with [H, D] bias).
    w_mhd = torch.randn((32, 4, 8), generator=gen) * 0.2
    b_hd = torch.randn((4, 8), generator=gen) * 0.1
    got_mhd = gate92.nvfp4_linear_fakequant(x.float(), w_mhd, b_hd, use_triton=False)
    ref_mhd = linear(x.float(), w_mhd, b_hd)
    assert got_mhd.shape == (18, 4, 8) and bool(got_mhd.isfinite().all().item())
    rel_err = float((got_mhd - ref_mhd).norm().item() / max(float(ref_mhd.norm().item()), 1e-8))
    assert 0.0 < rel_err < 0.25

    # Tail non-multiple of 16 (K=21, N=19).
    x_tail = torch.randn((7, 21), generator=gen)
    w_tail = torch.randn((21, 19), generator=gen) * 0.3
    got_tail = gate92.nvfp4_linear_fakequant(x_tail, w_tail, use_triton=False)
    xq_t = gate90.nvfp4_e2m1_quantize_1x16(x_tail, stochastic=False, use_e4m3_scale=True)
    wq_t = gate90.nvfp4_e2m1_quantize_1x16(w_tail.t().contiguous(), stochastic=False, use_e4m3_scale=True)
    assert torch.allclose(got_tail, xq_t @ wq_t.t(), atol=1e-6)

    # Tiny in_features < 16 (e.g. 3D coordinates) and tiny out_features < 16 must pass through untouched.
    x_c3 = torch.randn((10, 3), generator=gen)
    w_c3 = torch.randn((3, 32), generator=gen)
    assert torch.equal(gate92.nvfp4_linear_fakequant(x_c3, w_c3), linear(x_c3, w_c3))

    x_out3 = torch.randn((10, 32), generator=gen)
    w_out3 = torch.randn((32, 3), generator=gen)
    assert torch.equal(gate92.nvfp4_linear_fakequant(x_out3, w_out3), linear(x_out3, w_out3))

    # highest=True must pass through untouched even when K >= 16 and N >= 16.
    assert torch.equal(gate92.nvfp4_linear_fakequant(x, w_kn, b, highest=True), linear(x, w_kn, b, highest=True))

    # Zero inputs and zero weights must return exact zeros without NaN/Inf.
    z_out1 = gate92.nvfp4_linear_fakequant(torch.zeros_like(x), w_kn)
    z_out2 = gate92.nvfp4_linear_fakequant(x, torch.zeros_like(w_kn))
    assert torch.all(z_out1 == 0.0) and torch.all(z_out2 == 0.0)
    assert bool(z_out1.isfinite().all().item() and z_out2.isfinite().all().item())


# ------------------------------------------------------------------ 2. ExclusiveOpTimer + Pause


def test_gate92_exclusive_op_timer_nesting_and_pause_exclusion() -> None:
    """Nested .measure() and .pause() must subtract observer time from all active frames and conserve wall time."""
    timer = gate92.ExclusiveOpTimer("cpu")
    t_wall0 = time.perf_counter()
    with timer.measure("outer"):
        time.sleep(0.015)
        with timer.measure("mid"):
            time.sleep(0.015)
            with timer.measure("inner"):
                time.sleep(0.015)
                with timer.pause():
                    # Work inside pause (including nested pause & ignored .measure) must go ONLY into paused_s.
                    time.sleep(0.040)
                    with timer.pause():
                        time.sleep(0.010)
                    with timer.measure("should_be_ignored"):
                        time.sleep(0.010)
            with timer.pause():
                time.sleep(0.020)
    wall_total = time.perf_counter() - t_wall0

    snap = timer.snapshot(("outer", "mid", "inner"))
    assert "should_be_ignored" not in timer.exclusive_s
    assert snap["ops"]["outer"]["calls"] == 1
    assert snap["ops"]["mid"]["calls"] == 1
    assert snap["ops"]["inner"]["calls"] == 1
    assert snap["observer_pause_calls"] == 2

    # Paused time (~80ms) must be excluded from all exclusive buckets (~15ms each).
    assert snap["observer_paused_s"] >= 0.070
    assert snap["ops"]["inner"]["exclusive_s"] < 0.040
    assert snap["ops"]["mid"]["exclusive_s"] < 0.040
    assert snap["ops"]["outer"]["exclusive_s"] < 0.040

    # Exact conservation: sum(exclusive_s) + paused_s == outer wall time.
    reconstructed = snap["total_e2e_s"] + snap["observer_paused_s"]
    assert abs(reconstructed - wall_total) < 0.010


# ------------------------------------------------------------------ 3. TriAttn Sparsity & Diagnosis


@pytest.mark.parametrize("n_valid", [256, 290])
def test_gate92_triattn_sparsity_three_regimes_and_diagnosis(n_valid: int) -> None:
    """Verify exact metrics & verdicts on (1) dense uniform, (2) sharp bias-aligned, (3) sharp QK with inverted bias, (4) fine routing."""
    r_rows, heads, dim, blk = 2, 2, 16, 64
    n_blk = (n_valid + blk - 1) // blk

    # Regime 1: Uniform dense logits -> k_frac_95 ~ 0.95 -> STOP_SPARSE_TRIATTN_DENSE.
    q0 = torch.zeros((r_rows, heads, n_valid, dim))
    k0 = torch.zeros((r_rows, heads, n_valid, dim))
    b0 = torch.zeros((heads, n_valid, n_valid))
    m_dense = gate92.compute_triattn_sparsity_metrics(q0, k0, b0, block_size=blk)
    v_dense = gate92.diagnose_stagea_triattn(m_dense)
    assert abs(m_dense["k_frac_95"]["median"] - 0.95) < 0.02
    assert m_dense["norm_entropy"] > 0.999
    assert 0.18 <= m_dense["bias_only_recall"]["0.20"] <= 0.25
    assert v_dense["verdict"] == "STOP_SPARSE_TRIATTN_DENSE" and v_dense["go"] is False

    # Regime 2: Sharp bias-aligned logits (mass concentrated in <=16 keys per query inside target block).
    b_sharp = torch.zeros((heads, n_valid, n_valid))
    for jb in range(n_blk):
        q_sl = slice(jb * blk, min((jb + 1) * blk, n_valid))
        k_sl = slice(jb * blk, min(jb * blk + 8, n_valid))
        b_sharp[:, q_sl, k_sl] = 20.0
    m_bias = gate92.compute_triattn_sparsity_metrics(q0, k0, b_sharp, block_size=blk, return_top20_masks=True)
    v_bias = gate92.diagnose_stagea_triattn(m_bias)
    assert m_bias["k_frac_99"]["median"] <= 0.10
    assert m_bias["bias_only_recall"]["0.20"] >= 0.98
    assert m_bias["block_bias_max_recall"]["0.20"] >= 0.98
    assert m_bias["block_oracle_recall"]["0.20"] >= 0.98
    assert v_bias["verdict"] == "GO_SPARSE_TRIATTN" and v_bias["go"] is True

    # Cross-recycle stability: identical pass-0 -> pass-last must give Jaccard == 1.0 and recall >= 0.98.
    m_same = gate92.compute_triattn_sparsity_metrics(
        q0, k0, b_sharp, block_size=blk, ref_pass0_masks=m_bias["_top20_masks"]
    )
    xrec = m_same["cross_recycle_pass0_to_last"]
    assert xrec["bmax_top20_jaccard"] == 1.0
    assert xrec["bmax_top20_recall_on_last"] >= 0.98
    assert xrec["oracle_top20_jaccard"] == 1.0
    assert xrec["oracle_top20_recall_on_last"] >= 0.98

    # Regime 3: Sharp QK-only logits with inverted/unhelpful bias.
    # For each query block jb, Q and K align strongly on block jb (score ~ +24), while bias puts +2 on WRONG blocks.
    q_qk = torch.zeros((r_rows, heads, n_valid, dim))
    k_qk = torch.zeros((r_rows, heads, n_valid, dim))
    b_inv = torch.full((heads, n_valid, n_valid), 2.0)
    for jb in range(n_blk):
        sl = slice(jb * blk, min((jb + 1) * blk, n_valid))
        ch = jb % dim
        q_qk[:, :, sl, ch] = 10.0
        k_qk[:, :, sl, ch] = 10.0
        b_inv[:, sl, sl] = -2.0
    m_qk = gate92.compute_triattn_sparsity_metrics(q_qk, k_qk, b_inv, block_size=blk)
    assert m_qk["bias_only_recall"]["0.20"] < 0.15
    assert m_qk["block_bias_max_recall"]["0.20"] < 0.15
    assert m_qk["block_oracle_recall"]["0.20"] >= 0.98
    assert m_qk["block_coarse_qkb_recall"]["0.20"] >= 0.98
    assert m_qk["block_coarse_qkb_bound_recall"]["0.20"] >= 0.98
    assert gate92.diagnose_stagea_triattn(m_qk)["verdict"] == "GO_SPARSE_TRIATTN"

    # Regime 4: SELECTIVE_NEEDS_FINE_ROUTING — sharp individual keys (k_frac_95 <= 0.10), zero-mean Q/K per block,
    # and misleading bias on block 0 so bias-only and coarse mean-pooled routing both fall below 0.97.
    q_fine = torch.zeros((r_rows, heads, n_valid, dim))
    k_fine = torch.zeros((r_rows, heads, n_valid, dim))
    for j in range(n_valid):
        # Concentrate each query onto 4 alternating-sign keys inside a non-zero target block.
        target_blk = (j // blk + 1) % n_blk
        if target_blk == 0:
            target_blk = 1
        sign = 1.0 if (j % 2 == 0) else -1.0
        q_fine[:, :, j, 0] = sign * 10.0
    for tb in range(1, n_blk):
        base = tb * blk
        # Two +10 keys and two -10 keys inside each block -> exact zero block mean, yet sharp +/-100 dot products!
        for offset, sgn in ((0, 1.0), (1, -1.0), (2, 1.0), (3, -1.0)):
            if base + offset < n_valid:
                k_fine[:, :, base + offset, 0] = sgn * 10.0
    b_mislead = torch.zeros((heads, n_valid, n_valid))
    b_mislead[:, :, :blk] = 1.5
    m_fine = gate92.compute_triattn_sparsity_metrics(q_fine, k_fine, b_mislead, block_size=blk)
    assert m_fine["k_frac_95"]["median"] <= 0.15
    assert m_fine["bias_only_recall"]["0.20"] < 0.50
    assert m_fine["block_bias_max_recall"]["0.20"] < 0.50
    assert m_fine["block_coarse_qkb_recall"]["0.20"] < 0.50
    v_fine = gate92.diagnose_stagea_triattn(m_fine)
    assert v_fine["verdict"] == "SELECTIVE_NEEDS_FINE_ROUTING" and v_fine["go"] is False


def test_gate92_amdahl_projections_and_l3_diagnosis_and_cli_check(tmp_path: Path) -> None:
    """Verify Amdahl E2E speedups, Stage A Markdown rendering, Stage B L3 diagnosis, and CLI --stage check."""
    excl = {
        "trunk_triattn_start": 25.0,
        "trunk_triattn_end": 25.0,
        "trunk_trimul_out": 15.0,
        "trunk_trimul_in": 15.0,
        "trunk_pair_transition": 10.0,
        "trunk_other": 5.0,
        "diff_token_mlp_linear": 30.0,
        "diff_atom_enc_dec": 10.0,
        "diff_token_attn": 10.0,
        "heads_total": 5.0,
    }
    amdahl = gate92.compute_amdahl_projections(excl)
    assert amdahl["total_e2e_s"] == 150.0
    sc = amdahl["scenarios"]
    assert sc["nvfp4_all_gemms_2p0x_sparse_triattn_3p0x"] > sc["nvfp4_all_gemms_2p0x_fp8_triattn_1p25x"]
    assert sc["nvfp4_all_gemms_2p0x_fp8_triattn_1p25x"] > sc["nvfp4_trunk_gemms_2p0x"] > 1.0

    report = gate92.render_stagea_report(
        {
            "commit": "test",
            "hostname": "local",
            "gpu_name": "cpu",
            "sf_card_bus": "",
            "backend": "torch",
            "seed": 1,
            "sample_rows": 8,
            "cells": {
                "af3/synth": {
                    "tokens": 128,
                    "recycles": 0,
                    "samples": 1,
                    "steps": 2,
                    "peak_allocated_gib": None,
                    "peak_reserved_gib": None,
                    "timing": {
                        "total_e2e_s": 150.0,
                        "observer_paused_s": 1.2,
                        "ops": {k: {"calls": 1, "exclusive_s": v, "pct_e2e": round(100.0 * v / 150.0, 2)} for k, v in excl.items()},
                    },
                    "amdahl_projections": amdahl,
                    "triattn_sparsity_summary": {
                        "k_frac_90_median": 0.05,
                        "k_frac_95_median": 0.08,
                        "k_frac_99_median": 0.12,
                        "norm_entropy_median": 0.30,
                        "bias_only_recall_median": {"0.20": 0.98},
                        "block_oracle_recall_median": {"0.20": 0.99},
                        "block_bias_max_recall_median": {"0.20": 0.98},
                        "block_coarse_qkb_recall_median": {"0.20": 0.985},
                        "block_coarse_qkb_bound_recall_median": {"0.20": 0.98},
                        "diagnosis": {"verdict": "GO_SPARSE_TRIATTN", "go": True, "reason": "ok"},
                    },
                }
            },
        }
    )
    assert "GO_SPARSE_TRIATTN" in report and "Projected Amdahl E2E Speedups" in report

    def _agg(pmap: dict[str, bool]) -> dict:
        return {
            "paired_median_verdict": {
                "arm_summaries": {k: {"cells_present": 2, "cells_total": 2, "passes_all_cells": v} for k, v in pmap.items()}
            }
        }

    assert gate92.diagnose_gate92_l3(_agg({"e2e_traj_nvfp4": True}))["diagnosis"] == "GO_E2E_TRAJ_NVFP4"
    d_both = gate92.diagnose_gate92_l3(_agg({"trunk_depth80_nvfp4": True, "diff_noise16_nvfp4": True}))
    assert d_both["diagnosis"] == "GO_WHOLE_PIPELINE_NVFP4" and d_both["winner"] == "trunk_depth80_nvfp4+diff_noise16_nvfp4"
    assert gate92.diagnose_gate92_l3(_agg({"trunk_all_gemms_nvfp4": False, "diff_all_gemms_nvfp4": False}))["diagnosis"] == "KILL_OR_REFINE_NVFP4"

    rc = gate92.main(["--stage", "check", "--device", "cpu", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "gate92_check_summary.json").is_file()


# ------------------------------------------------------------------ 4. Depth Boundary & Noise Gate Helpers


def test_gate92_depth_boundary_and_diffusion_noise_gate() -> None:
    """Verify trunk_depth80_nvfp4 cutoffs (48->38, 64->51) and t_hat > 16.0 diffusion gate."""
    assert gate92.trunk_nvfp4_depth_cutoff(48, 0.8) == 38
    assert gate92.trunk_nvfp4_depth_cutoff(64, 0.8) == 51
    assert gate92.trunk_nvfp4_depth_cutoff(48, 1.0) == 48

    assert gate92.is_trunk_block_nvfp4(37, 48, depth_frac=0.8) is True
    assert gate92.is_trunk_block_nvfp4(38, 48, depth_frac=0.8) is False
    assert gate92.is_trunk_block_nvfp4(50, 64, depth_frac=0.8) is True
    assert gate92.is_trunk_block_nvfp4(51, 64, depth_frac=0.8) is False

    # Sample block lists for AF3 (48) and Boltz-2 (64).
    assert gate92.select_triattn_sample_blocks(48) == [0, 7, 15, 23, 31, 39, 45, 47]
    assert gate92.select_triattn_sample_blocks(64) == [0, 10, 21, 31, 42, 53, 60, 63]

    # Diffusion noise gate: float, int, 0D tensor, 1D tensor, and cutoff=None.
    assert gate92.is_diffusion_step_nvfp4(16.001, cutoff=16.0) is True
    assert gate92.is_diffusion_step_nvfp4(16.0, cutoff=16.0) is False
    assert gate92.is_diffusion_step_nvfp4(15.999, cutoff=16.0) is False
    assert gate92.is_diffusion_step_nvfp4(20, cutoff=16.0) is True
    assert gate92.is_diffusion_step_nvfp4(torch.tensor(32.5), cutoff=16.0) is True
    assert gate92.is_diffusion_step_nvfp4(torch.tensor(8.0), cutoff=16.0) is False
    assert gate92.is_diffusion_step_nvfp4(torch.tensor([16.5]), cutoff=16.0) is True
    assert gate92.is_diffusion_step_nvfp4(0.01, cutoff=None) is True

    # Real AF3 & Boltz-2 200-step schedules split ~66% NVFP4 (>16.0) / ~34% BF16 (<=16.0).
    af3_lvls = af3_diff.noise_levels(200)
    af3_t_hats = [
        float((af3_lvls[i] * (1.0 + (0.8 if af3_lvls[i + 1] > 1.0 else 0.0))).item()) for i in range(200)
    ]
    n_nv4_af3 = sum(gate92.is_diffusion_step_nvfp4(t, cutoff=16.0) for t in af3_t_hats)
    assert 120 <= n_nv4_af3 <= 145

    b2_sigmas = boltz2_dm.sample_schedule(200)
    b2_t_hats = [
        float((b2_sigmas[i] * (1.0 + (0.8 if b2_sigmas[i + 1] > 1.0 else 0.0))).item()) for i in range(200)
    ]
    n_nv4_b2 = sum(gate92.is_diffusion_step_nvfp4(t, cutoff=16.0) for t in b2_t_hats)
    assert 120 <= n_nv4_b2 <= 145


# ------------------------------------------------------------------ 5. Synthetic Trunk + Diffusion Hooks & Telemetry


def _make_synthetic_msa_block(c_msa: int = 32, c_pair: int = 32, heads: int = 4, seed: int = 9250) -> MSABlockWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16
    pf = gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_pair, heads=heads, seed=seed + 1)

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * (shape[0] ** -0.5) * 0.2).to(dtype)

    return MSABlockWeights(
        outer_product_mean=OuterProductMeanWeights(
            norm_scale=torch.ones(c_msa, dtype=dtype),
            norm_offset=torch.zeros(c_msa, dtype=dtype),
            left=_w(c_msa, 16),
            right=_w(c_msa, 16),
            output=_w(16, 16, c_pair),
            output_bias=torch.zeros(c_pair, dtype=dtype),
        ),
        msa_attention=MSAAttentionWeights(
            norm_scale=torch.ones(c_msa, dtype=dtype),
            norm_offset=torch.zeros(c_msa, dtype=dtype),
            pair_logits=PairLogitsWeights(
                norm_scale=torch.ones(c_pair, dtype=dtype),
                norm_offset=torch.zeros(c_pair, dtype=dtype),
                projection=_w(c_pair, heads),
            ),
            v=_w(c_msa, heads, 8),
            gate=_w(c_msa, heads * 8),
            output=_w(heads * 8, c_msa),
        ),
        msa_transition=TransitionWeights(
            norm_scale=torch.ones(c_msa, dtype=dtype),
            norm_offset=torch.zeros(c_msa, dtype=dtype),
            glu=_w(c_msa, 2, 2 * c_msa),
            output=_w(2 * c_msa, c_msa),
        ),
        pair=pf.pair,
    )


@pytest.mark.parametrize("model_name,conv", [("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)])
@pytest.mark.parametrize("arm_name", ["ctrl_bf16", "trunk_all_gemms_nvfp4", "trunk_depth80_nvfp4"])
def test_gate92_synthetic_trunk_msa_and_pairformer_hooks(model_name: str, conv, arm_name: str) -> None:
    """Trunk NVFP4 hooks (MSA + Pairformer, clean BF16 state Z) must run cleanly and record exact telemetry."""
    n, s_rows, c_pair, c_msa = 24, 16, 32, 32
    gen = torch.Generator(device="cpu").manual_seed(9260)
    pair = (torch.randn((n, n, c_pair), generator=gen) * 0.3).to(torch.bfloat16)
    single = (torch.randn((n, c_pair), generator=gen) * 0.3).to(torch.bfloat16)
    msa = (torch.randn((s_rows, n, c_msa), generator=gen) * 0.3).to(torch.bfloat16)
    m1d = torch.zeros(n, dtype=torch.float32)
    m1d[:20] = 1.0
    pm = m1d[:, None] * m1d[None, :]
    msa_mask = torch.ones((s_rows, n), dtype=torch.float32) * m1d[None, :]

    msa_blocks = [_make_synthetic_msa_block(c_msa=c_msa, c_pair=c_pair, heads=4, seed=9270)]
    pf_blocks = [gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_pair, heads=4, seed=9280 + i) for i in range(5)]
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=16, trimul_band_rows=16)

    tel = gate92.new_nvfp4_telemetry()
    orig_pf = trunk_gpu.pairformer_stack
    orig_msa = trunk_gpu.msa_stack
    with gate92.patch_gate92_nvfp4(arm_name, telemetry=tel, min_blocks=5):
        msa_out, pair_after_msa = trunk_gpu.msa_stack(
            msa_blocks, msa.clone(), pair.clone(), msa_mask, pm, policy=policy, conventions=conv, inplace=False
        )
        pair_out, single_out = trunk_gpu.pairformer_stack(
            pf_blocks, pair_after_msa, single.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
        )
    assert trunk_gpu.pairformer_stack is orig_pf and trunk_gpu.msa_stack is orig_msa
    assert msa_out.isfinite().all() and pair_out.isfinite().all() and single_out.isfinite().all()
    assert pair_out.dtype == torch.bfloat16

    arm_obj = gate92.GATE92_ARM_MAP[arm_name]
    gate92.verify_arm_telemetry(arm_obj, tel)
    if arm_name == "ctrl_bf16":
        assert tel["trunk_nvfp4_gemm_calls"] == 0 and tel["trunk_bf16_gemm_calls"] > 0
    elif arm_name == "trunk_all_gemms_nvfp4":
        assert tel["trunk_pf_blocks_nvfp4"] == 5 and tel["trunk_pf_blocks_bf16"] == 0
        assert tel["trunk_msa_blocks_nvfp4"] == 1
        assert tel["trunk_triattn_fp8_calls"] == 12  # 2 in MSA + 10 in 5 PF blocks
    else:
        assert tel["trunk_pf_blocks_nvfp4"] == 4 and tel["trunk_pf_blocks_bf16"] == 1
        assert tel["trunk_bf16_gemm_calls"] > 0


def test_gate92_diffusion_noise_gate_hooks_af3_and_boltz2() -> None:
    """Verify diff_noise16_nvfp4 gates AF3 (linear + GLU) and Boltz-2 (_linear) strictly on t_hat > 16.0."""
    gen = torch.Generator(device="cpu").manual_seed(9290)
    x = torch.randn((8, 32), generator=gen)
    w = torch.randn((32, 32), generator=gen) * 0.2
    w_glu = torch.randn((32, 2, 64), generator=gen) * 0.2
    x_coord = torch.randn((8, 3), generator=gen)
    w_coord = torch.randn((3, 32), generator=gen) * 0.2

    class _FakeScope:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._t = tensors

        def get(self, key: str) -> torch.Tensor:
            return self._t[key]

    b2_scope = _FakeScope({"proj.weight": w.t().contiguous(), "coord.weight": w_coord.t().contiguous()})

    # Stub diffusion_head & denoise bodies that call the real patched module symbols.
    def _stub_af3_dh(p, pos, noise_level):
        y_lin = af3_blocks.linear(x, w)
        y_glu = af3_blocks.gated_linear_unit(x, w_glu, "swish")
        y_hi = af3_atom.linear(x, w, highest=True)
        y_c3 = af3_diff.linear(x_coord, w_coord)
        return y_lin, y_glu, y_hi, y_c3

    def _stub_b2_denoise(params, noised, sigma):
        y_atom = boltz2_atom._linear(b2_scope, "proj", x)
        y_dm = boltz2_dm._linear(b2_scope, "proj", x)
        y_c3 = boltz2_atom._linear(b2_scope, "coord", x_coord)
        return y_atom, y_dm, y_c3

    with gate92._patched_attrs([(af3_diff, "diffusion_head", _stub_af3_dh), (boltz2_dm, "denoise", _stub_b2_denoise)]):
        tel = gate92.new_nvfp4_telemetry()
        with gate92.patch_gate92_nvfp4("diff_noise16_nvfp4", telemetry=tel):
            # High noise (t_hat = 24.0 > 16.0): NVFP4 fires on >=16 layers, skips highest=True & K=3.
            a_hi = af3_diff.diffusion_head(None, x, torch.tensor(24.0))
            b_hi = boltz2_dm.denoise(None, x, 24.0)
            # Low noise (t_hat = 12.0 <= 16.0): exact BF16/FP32 passthrough.
            a_lo = af3_diff.diffusion_head(None, x, torch.tensor(12.0))
            b_lo = boltz2_dm.denoise(None, x, 12.0)

        gate92.verify_arm_telemetry(gate92.GATE92_ARM_MAP["diff_noise16_nvfp4"], tel)
        assert tel["diff_steps_nvfp4"] == 2 and tel["diff_steps_bf16"] == 2
        assert tel["diff_nvfp4_gemm_calls"] == 5  # AF3: 1 lin + 2 GLU; Boltz2: 2 lin
        assert tel["diff_bf16_gemm_calls"] > 0

        # High-noise AF3 linear & GLU differ from exact FP32, while highest=True and coord K=3 stay exact.
        assert not torch.equal(a_hi[0], linear(x, w))
        assert not torch.equal(a_hi[1], gated_linear_unit(x, w_glu, "swish"))
        assert torch.equal(a_hi[2], linear(x, w, highest=True))
        assert torch.equal(a_hi[3], linear(x_coord, w_coord))
        # Low-noise AF3 & Boltz-2 match exact FP32 bit-for-bit.
        assert torch.equal(a_lo[0], linear(x, w))
        assert torch.equal(a_lo[1], gated_linear_unit(x, w_glu, "swish"))
        assert torch.equal(b_lo[0], torch.nn.functional.linear(x, w.t().contiguous()))
        assert torch.equal(b_lo[1], torch.nn.functional.linear(x, w.t().contiguous()))
        # High-noise Boltz-2 quantizes both atom._linear and dm._linear, skips K=3 coord layer.
        assert not torch.equal(b_hi[0], torch.nn.functional.linear(x, w.t().contiguous()))
        assert torch.equal(b_hi[0], b_hi[1])
        assert torch.equal(b_hi[2], torch.nn.functional.linear(x_coord, w_coord.t().contiguous()))

    # verify_arm_telemetry must raise on silent zero-firing hooks.
    with pytest.raises(RuntimeError, match="0 diff_steps_bf16"):
        gate92.verify_arm_telemetry(
            gate92.GATE92_ARM_MAP["diff_noise16_nvfp4"],
            {"trunk_nvfp4_gemm_calls": 0, "diff_nvfp4_gemm_calls": 10, "diff_steps_nvfp4": 5, "diff_steps_bf16": 0},
        )
    with pytest.raises(RuntimeError, match="0 trunk_nvfp4_gemm_calls"):
        gate92.verify_arm_telemetry(
            gate92.GATE92_ARM_MAP["trunk_all_gemms_nvfp4"],
            {"trunk_nvfp4_gemm_calls": 0, "diff_nvfp4_gemm_calls": 0},
        )


# ------------------------------------------------------------------ 6. End-to-End Check Stage & Wrapper Checks


def test_gate92_stage_check_passes_on_cpu(tmp_path: Path) -> None:
    res = gate92.run_stage_check("cpu", out_dir=tmp_path)
    assert res["passed"] is True
    assert res["nvfp4_linear"]["passed"] is True
    assert res["exclusive_timer"]["passed"] is True
    assert res["triattn_sparsity"]["passed"] is True
    assert res["depth_and_noise_gates"]["passed"] is True
    assert all(res["stagea_bf16_bit_identity"].values())
    assert all(res["stageb_trunk_depth80_hooks"].values())
    out_json = tmp_path / "gate92_check_summary.json"
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["passed"] is True


def test_gate92_job_script_syntax_stage_validation_and_cluster_invariants() -> None:
    """Cluster Slurm wrapper must pass bash -n, be executable, reject invalid stages, and follow fuse rules."""
    assert JOB_SCRIPT.is_file(), f"missing {JOB_SCRIPT}"
    mode = JOB_SCRIPT.stat().st_mode
    assert bool(mode & stat.S_IXUSR), f"{JOB_SCRIPT} must be executable"

    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    # Invalid G92_STAGE must exit cleanly with status 2 before sourcing cluster env.
    env = dict(os.environ)
    env["G92_STAGE"] = "invalid_stage"
    bad = subprocess.run(["bash", str(JOB_SCRIPT)], capture_output=True, text=True, check=False, env=env)
    assert bad.returncode == 2 and "invalid G92_STAGE" in bad.stderr

    txt = JOB_SCRIPT.read_text(encoding="utf-8")
    assert 'source "$REPO/benchmarks/cluster/gpu_env.sh"' in txt
    assert "SF_CARD_BUS" in txt
    assert "SF_NODE=fuse3,SF_CARD=pro6000-any" in txt
    assert "gate92_nvfp4_compute_and_triattn_probe.py" in txt
    assert "profile_triattn" in txt and "nvfp4_fold" in txt and "score" in txt
    for cache_var in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "TORCH_EXTENSIONS_DIR"):
        assert f'{cache_var}="${{{cache_var}:-$SF_DATA/' in txt, f"{cache_var} must live under $SF_DATA"
