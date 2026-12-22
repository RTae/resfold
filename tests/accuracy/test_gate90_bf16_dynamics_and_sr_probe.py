"""CPU unit tests for Gate 90 (Unmodified-BF16 4-Plot Characterization + GPU SR & Bin-Crossing Probe)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate90_bf16_dynamics_and_sr_probe as gate90
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate90_bf16_dynamics_and_sr_job.sh"


@pytest.mark.parametrize("model_name,conv", [("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)])
@pytest.mark.parametrize("n,n_valid", [(16, 16), (32, 32), (37, 31)])
def test_gate90_bf16_characterize_hook_is_bit_identical(model_name: str, conv, n: int, n_valid: int) -> None:
    """Unmodified BF16 characterization hook must be bit-identical to orig_pf_stack and collect Plots 1-3."""
    c_pair, c_single = 32, 32
    gen = torch.Generator(device="cpu").manual_seed(9100 + n)
    pair0 = (torch.randn((n, n, c_pair), generator=gen) * 0.4).to(torch.bfloat16)
    single0 = (torch.randn((n, c_single), generator=gen) * 0.4).to(torch.bfloat16)
    m1d = torch.zeros(n, dtype=torch.float32)
    m1d[:n_valid] = 1.0
    pm = m1d[:, None] * m1d[None, :]
    pair0 = pair0 * pm.unsqueeze(-1).to(torch.bfloat16)

    blocks = [gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=9120 + i) for i in range(2)]
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=16, trimul_band_rows=16)

    orig_fn = trunk_gpu.pairformer_stack
    ref_p, ref_s = orig_fn(blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False)

    pass_out: list[dict] = []
    counts: dict[str, int] = {}
    with gate90.patch_gate90_characterize(
        pass_outputs=pass_out, total_passes_expected=1, counts=counts, c_chunk=16, row_chunk=16, min_blocks=2
    ):
        got_p, got_s = trunk_gpu.pairformer_stack(
            blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
        )

    assert trunk_gpu.pairformer_stack is orig_fn
    assert torch.equal(got_p, ref_p), f"Pair output not bit-identical for {model_name} n={n} v={n_valid}"
    assert torch.equal(got_s, ref_s), f"Single output not bit-identical for {model_name} n={n} v={n_valid}"
    assert counts["pf_calls"] == 1
    assert len(pass_out) == 1
    assert pass_out[0]["num_sublayers"] == 10
    assert len(pass_out[0]["block_jaccards"]) == 1
    assert len(pass_out[0]["landmark_svds"]) == 10

    summary = gate90.summarize_characterization_cell(pass_out)
    assert summary["total_sublayers"] == 10
    assert 0.0 <= summary["plot1"]["global"]["deadband_frac_med"] <= 1.0
    assert 0.0 <= summary["plot2"]["tile_pareto_med"]["top_20pct"] <= 1.0
    assert 0.0 <= summary["plot3"]["top20_sublayer_jaccard_med"] <= 1.0
    report = gate90.render_characterization_report(
        {
            "commit": "test",
            "hostname": "local",
            "gpu_name": "cpu",
            "recycles_map": {model_name: 0},
            "cells": {f"{model_name}/synth": {"passes": 1, "summary": summary}},
        }
    )
    assert "Plot 1:" in report and "Plot 2:" in report and "Plot 3:" in report


@pytest.mark.parametrize("use_e4m3_scale", [True, False])
def test_gate90_nvfp4_sr_unbiased_across_all_intervals_and_deterministic(use_e4m3_scale: bool) -> None:
    """NVFP4 1x16 E2M1 stochastic rounding must be statistically unbiased across all 7 intervals & deterministic."""
    # 16 values spanning all 7 E2M1 intervals [0,0.5], [0.5,1], [1,1.5], [1.5,2], [2,3], [3,4], [4,6] + both signs.
    vals = torch.tensor(
        [0.0, 0.14, -0.36, 0.63, -0.88, 1.17, -1.43, 1.66, -1.92, 2.30, -2.75, 3.25, -3.80, 4.50, -5.20, 6.00],
        dtype=torch.float32,
    )
    n_trials = 8192
    x = vals.unsqueeze(0).expand(n_trials, -1).contiguous()

    q1 = gate90.nvfp4_e2m1_quantize_1x16(
        x, stochastic=True, generator=torch.Generator(device="cpu").manual_seed(9001), use_e4m3_scale=use_e4m3_scale
    )
    q2 = gate90.nvfp4_e2m1_quantize_1x16(
        x, stochastic=True, generator=torch.Generator(device="cpu").manual_seed(9001), use_e4m3_scale=use_e4m3_scale
    )
    q3 = gate90.nvfp4_e2m1_quantize_1x16(
        x, stochastic=True, generator=torch.Generator(device="cpu").manual_seed(9002), use_e4m3_scale=use_e4m3_scale
    )

    assert torch.equal(q1, q2), "SR must be deterministic for a fixed generator seed"
    assert not torch.equal(q1, q3), "Different seeds must produce different stochastic draws"

    mean = q1.mean(dim=0)
    stderr = q1.std(dim=0, unbiased=True) / math.sqrt(float(n_trials))
    err = (mean - vals).abs()
    # Exact grid endpoints (0.0, 6.0) have zero variance and must match to FP32 tolerance.
    for i in range(16):
        se = float(stderr[i].item())
        ei = float(err[i].item())
        if se == 0.0:
            assert ei < 1e-5, f"Grid point {vals[i].item()} biased: err={ei}"
        else:
            assert ei < 3.0 * se, f"Interval value {vals[i].item()} biased: |mean-x|={ei} >= 3*stderr={3.0 * se}"

    # Verify exact local step sizes: 0.5*s on [0,2), 1.0*s on [2,4), 2.0*s on [4,6] when scale == 1.0.
    step = gate90.nvfp4_local_step_1x16(vals.unsqueeze(0), use_e4m3_scale=False).squeeze(0)
    expected_step = torch.tensor(
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0], dtype=torch.float32
    )
    assert torch.allclose(step, expected_step, atol=1e-6)


def test_gate90_deadband_detector_extremes_and_mask() -> None:
    """Deadband fraction must be 1.0 on tiny sub-half-bin updates and 0.0 on large updates, ignoring masked padding."""
    gen = torch.Generator(device="cpu").manual_seed(9200)
    n, n_valid, c = 24, 19, 32
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32)

    z = torch.randn((n, n, c), generator=gen) * 1.5 + 0.3
    # Put huge garbage in masked invalid region to prove mask isolation.
    z = torch.where((m1d[:, None] & m1d[None, :]).unsqueeze(-1), z, torch.full_like(z, 1e4))

    tiny = torch.full_like(z, 1e-5)
    large = torch.full_like(z, 100.0)
    assert gate90.compute_deadband_fraction(z, tiny, pm) == 1.0
    assert gate90.compute_deadband_fraction(z, large, pm) == 0.0

    # Mixed update (half tiny, half large) must yield ~0.5.
    mixed = torch.where(torch.arange(c).view(1, 1, c) < (c // 2), tiny, large)
    frac_mix = gate90.compute_deadband_fraction(z, mixed, pm)
    assert 0.45 <= frac_mix <= 0.55


def test_gate90_rank_spectrum_planted_rank1_and_banded_full_rank() -> None:
    """Rank spectrum must report >99% rank-1 on u v^T and <40% rank-4 on banded full-rank N=32."""
    gen = torch.Generator(device="cpu").manual_seed(9300)
    u = torch.randn((32,), generator=gen)
    v = torch.randn((32,), generator=gen)
    outer = torch.outer(u, v)
    spec_r1 = gate90.compute_matrix_rank_spectrum(outer)
    assert spec_r1["svd_method"] == "exact"
    assert spec_r1["energy_by_rank"]["1"] > 0.99
    assert spec_r1["effective_rank"] < 1.05

    idx = torch.arange(32)
    dist = (idx[:, None] - idx[None, :]).abs()
    banded = torch.eye(32) * 3.0 + torch.where(dist == 1, 0.3, 0.0) + torch.where(dist == 2, 0.1, 0.0)
    spec_band = gate90.compute_matrix_rank_spectrum(banded)
    assert spec_band["svd_method"] == "exact"
    assert spec_band["energy_by_rank"]["4"] < 0.40
    assert spec_band["effective_rank"] > 20.0

    # Zero matrix must return safe zeros without NaN.
    spec_zero = gate90.compute_matrix_rank_spectrum(torch.zeros((16, 16)))
    assert spec_zero["effective_rank"] == 0.0
    assert spec_zero["energy_by_rank"]["8"] == 0.0


@pytest.mark.parametrize("n,n_valid", [(32, 32), (37, 31)])
@pytest.mark.parametrize("band_w", [-1, 16])
def test_gate90_binx_exact_mass_conservation_and_adaptive_crossing(n: int, n_valid: int, band_w: int) -> None:
    """Physical bin-crossing carry must satisfy exact FP32 mass conservation and record 0 < crossing_frac < 1."""
    gen = torch.Generator(device="cpu").manual_seed(9400 + n + band_w)
    c = 32
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    valid2d = m1d[:, None] & m1d[None, :]
    pm = valid2d.to(torch.float32)

    z0 = ((torch.randn((n, n, c), generator=gen) * 1.5 + 0.5) * pm.unsqueeze(-1)).to(torch.bfloat16)
    idx = torch.arange(n)
    dist = (idx[:, None] - idx[None, :]).abs()
    hot = (dist > max(band_w, 0)) & (dist <= max(band_w + 12, 16))
    step_d = torch.where(hot.unsqueeze(-1), torch.full((n, n, c), 0.09), torch.full((n, n, c), 0.004))
    deltas = [(step_d * pm.unsqueeze(-1)).to(torch.bfloat16) for _ in range(10)]

    z_ref = z0.float().clone()
    for d in deltas:
        z_ref = z_ref + d.float()
    z_ref_norm = max(float(z_ref[valid2d].norm().item()), 1e-6)

    mgr = gate90._Gate90PairStateManager(
        z0, pm, mode="async_binx", stochastic=False, band_w=band_w, lag=1, binx_tau=0.50, host_bits=32, c_chunk=16
    )
    for d in deltas:
        mgr.integrate_delta(d)
    out = torch.empty((n, n, c), dtype=torch.float32)
    mgr.reconstruct_total_conserved_into(out)
    tel = mgr.telemetry_summary()
    mgr.close()

    rel_err = float((out[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    assert round(rel_err, 6) == 0.0, f"Mass conservation broken for n={n}, band_w={band_w}: rel_err={rel_err}"
    if n_valid < n:
        assert float(out[~valid2d].abs().max().item()) == 0.0
    assert 0.0 < tel["mean_h2d_tile_frac"] < 1.0, f"Expected adaptive crossing frac in (0, 1), got {tel}"

    # Verify INT8 physical bin-crossing carry suppresses directional drift vs GPU-only RTN.
    mgr_rtn = gate90._Gate90PairStateManager(
        z0, pm, mode="gpu_only", stochastic=False, band_w=-1, lag=0, binx_tau=0.0, host_bits=0, c_chunk=16
    )
    mgr_i8 = gate90._Gate90PairStateManager(
        z0, pm, mode="async_binx", stochastic=False, band_w=band_w, lag=1, binx_tau=0.50, host_bits=8, c_chunk=16
    )
    for d in deltas:
        mgr_rtn.integrate_delta(d)
        mgr_i8.integrate_delta(d)
    out_rtn = torch.empty((n, n, c), dtype=torch.float32)
    out_i8 = torch.empty((n, n, c), dtype=torch.float32)
    mgr_rtn.reconstruct_total_conserved_into(out_rtn)
    mgr_i8.reconstruct_total_conserved_into(out_i8)
    mgr_rtn.close()
    mgr_i8.close()
    err_rtn = float((out_rtn[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    err_i8 = float((out_i8[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    assert err_i8 < 0.25 * err_rtn, f"Expected INT8 binx carry to suppress drift vs GPU RTN: i8={err_i8} vs rtn={err_rtn}"


@pytest.mark.parametrize(
    "arm_name",
    [
        "ctrl_bf16",
        "gpu_4b_rtn_raw_tm",
        "gpu_4b_sr_raw_tm",
        "gpu_4b_sr_z16_raw_tm",
        "fb_d1_binx050_znone_raw_tm",
        "fb_d1_binx050_z16_raw_tm",
        "fb_d1_rr20_z16_raw_tm",
    ],
)
def test_gate90_patched_synthetic_trunk_forward(arm_name: str) -> None:
    """All Gate 90 L3 arms must run end-to-end on synthetic 2-block Pairformer with finite outputs & telemetry."""
    n, c_pair, c_single = 24, 32, 32
    gen = torch.Generator(device="cpu").manual_seed(9500)
    pair = (torch.randn((n, n, c_pair), generator=gen) * 0.5).to(torch.bfloat16)
    single = (torch.randn((n, c_single), generator=gen) * 0.5).to(torch.bfloat16)
    m1d = torch.zeros(n, dtype=torch.float32)
    m1d[:20] = 1.0
    pm = m1d[:, None] * m1d[None, :]
    blocks = [gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=9510 + i) for i in range(2)]
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=16, trimul_band_rows=16)

    counts: dict[str, int] = {}
    telemetry: list[dict] = []
    with gate90.patch_gate90_trunk(arm_name, counts=counts, telemetry_list=telemetry, c_chunk=16, min_blocks=2, sr_seed=9555):
        p_out, s_out = trunk_gpu.pairformer_stack(
            blocks, pair, single, pm, m1d, policy=policy, conventions=AF3_TRUNK_CONVENTIONS, inplace=False
        )

    assert p_out.shape == pair.shape and bool(p_out.isfinite().all().item())
    assert s_out is not None and s_out.shape == single.shape and bool(s_out.isfinite().all().item())
    assert counts["pf_calls"] == 1
    if arm_name == "ctrl_bf16":
        assert counts["ctrl_blocks"] == 2
        assert telemetry == []
    else:
        assert counts["fwd_4b_reads"] == 10
        assert counts["trimul_raw_nvfp4_calls"] == 4
        assert counts["triattn_fp8_calls"] == 4
        assert len(telemetry) == 1
        agg = gate90._aggregate_gate90_telemetry(telemetry)
        assert agg["total_sublayer_steps"] == 10
        assert 0.0 <= agg["mean_h2d_tile_frac"] <= 1.0

    # SR arms must be bit-identical across repeated runs with identical sr_seed.
    if arm_name in ("gpu_4b_sr_raw_tm", "gpu_4b_sr_z16_raw_tm"):
        c2: dict[str, int] = {}
        t2: list[dict] = []
        with gate90.patch_gate90_trunk(arm_name, counts=c2, telemetry_list=t2, c_chunk=16, min_blocks=2, sr_seed=9555):
            p_out2, s_out2 = trunk_gpu.pairformer_stack(
                blocks, pair, single, pm, m1d, policy=policy, conventions=AF3_TRUNK_CONVENTIONS, inplace=False
            )
        assert torch.equal(p_out, p_out2) and torch.equal(s_out, s_out2)


@pytest.mark.parametrize("n,n_valid", [(32, 32), (37, 31)])
def test_gate90_rr20_exact_conservation_symmetry_and_5step_coverage(n: int, n_valid: int) -> None:
    """Zero-heuristic cyclic 20% round-robin carry must conserve FP32 mass, stay transpose-symmetric, and cover every tile once per 5 steps."""
    gen = torch.Generator(device="cpu").manual_seed(9450 + n)
    c = 32
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    valid2d = m1d[:, None] & m1d[None, :]
    pm = valid2d.to(torch.float32)

    z0 = ((torch.randn((n, n, c), generator=gen) * 1.2 + 0.4) * pm.unsqueeze(-1)).to(torch.bfloat16)
    deltas = [((torch.randn((n, n, c), generator=gen) * 0.04) * pm.unsqueeze(-1)).to(torch.bfloat16) for _ in range(10)]
    z_ref = z0.float().clone()
    for d in deltas:
        z_ref = z_ref + d.float()
    z_ref_norm = max(float(z_ref[valid2d].norm().item()), 1e-6)

    mgr = gate90._Gate90PairStateManager(
        z0, pm, mode="async_rr", stochastic=False, band_w=16, lag=1, binx_tau=0.0, rr_period=5, host_bits=32, c_chunk=16
    )
    hits = torch.zeros((mgr.nt, mgr.nt), dtype=torch.int64)
    dummy = torch.zeros((mgr.nt, mgr.nt), dtype=torch.float32)
    for step_idx, d in enumerate(deltas):
        mgr.integrate_delta(d)
        if step_idx < 5:
            sel = mgr._select_h2d_mask(dummy, dummy)
            assert torch.equal(sel, sel.T), "2D cyclic RR mask must be transpose-symmetric"
            hits.add_(sel.to(torch.int64))
    out = torch.empty((n, n, c), dtype=torch.float32)
    mgr.reconstruct_total_conserved_into(out)
    tel = mgr.telemetry_summary()
    mgr.close()

    rel_err = float((out[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    assert round(rel_err, 6) == 0.0, f"RR20 mass conservation broken: rel_err={rel_err}"
    assert torch.all(hits[mgr.valid_tile_mask] == 1), "Every valid tile must refresh exactly once per 5 steps"
    if bool((~mgr.valid_tile_mask).any()):
        assert torch.all(hits[~mgr.valid_tile_mask] == 0)
    assert abs(tel["mean_h2d_tile_frac"] - 0.20) < 1e-5, f"Expected exact 20% cyclic H2D over 10 steps, got {tel}"
    assert tel["rr_period"] == 5

    # Verify gpu_4b_sr_z16_raw_tm preserves the |i-j| <= 16 covalent band in BF16.
    mgr_sr = gate90._Gate90PairStateManager(
        z0, pm, mode="gpu_only", stochastic=True, band_w=16, lag=0, binx_tau=0.0, host_bits=0, c_chunk=16
    )
    fwd = torch.empty((n, n, c), dtype=torch.bfloat16)
    mgr_sr.reconstruct_fwd_into(fwd)
    assert torch.equal(fwd[mgr_sr.band_mask], z0[mgr_sr.band_mask])
    mgr_sr.close()


def test_gate90_diagnosis_validation_and_recycles() -> None:
    """Validate arm configs, recycles resolver, and Plot-4 diagnosis priority."""
    with pytest.raises(ValueError, match="unsupported arm"):
        gate90.validate_arms(["bogus_arm"])
    with pytest.raises(ValueError, match="invalid mode"):
        gate90.Gate90Arm("bad", mode="bogus")
    with pytest.raises(ValueError, match="binx_tau must be > 0"):
        gate90.Gate90Arm("bad", mode="async_binx", binx_tau=0.0)
    with pytest.raises(ValueError, match="rr_period must be >= 2"):
        gate90.Gate90Arm("bad", mode="async_rr", binx_tau=0.0, rr_period=1)
    with pytest.raises(ValueError, match="rr_period must be 0"):
        gate90.Gate90Arm("bad", mode="gpu_only", binx_tau=0.0, rr_period=5)

    assert gate90.resolve_recycles_map(None, "", ["af3", "boltz2"]) == {"af3": 10, "boltz2": 3}
    assert gate90.resolve_recycles_map(1, "af3:4+boltz2:2", ["af3", "boltz2"]) == {"af3": 4, "boltz2": 2}

    def _agg(pmap: dict[str, bool]) -> dict:
        return {
            "paired_median_verdict": {
                "arm_summaries": {k: {"cells_present": 2, "cells_total": 2, "passes_all_cells": v} for k, v in pmap.items()}
            }
        }

    d_sr = gate90.diagnose_gate90_l3(_agg({"gpu_4b_rtn_raw_tm": False, "gpu_4b_sr_raw_tm": True}))
    assert d_sr["diagnosis"] == "GO_GPU_ONLY_4B_SR" and d_sr["winner"] == "gpu_4b_sr_raw_tm"

    d_binx = gate90.diagnose_gate90_l3(
        _agg({"gpu_4b_rtn_raw_tm": False, "gpu_4b_sr_raw_tm": False, "fb_d1_binx050_znone_raw_tm": True})
    )
    assert d_binx["diagnosis"] == "GO_PURE_4B_BINX_CARRY" and d_binx["winner"] == "fb_d1_binx050_znone_raw_tm"

    d_z16 = gate90.diagnose_gate90_l3(
        _agg({"gpu_4b_sr_raw_tm": False, "fb_d1_binx050_znone_raw_tm": False, "fb_d1_binx050_z16_raw_tm": True})
    )
    assert d_z16["diagnosis"] == "GO_Z16_BINX_CARRY" and d_z16["winner"] == "fb_d1_binx050_z16_raw_tm"

    d_sr16 = gate90.diagnose_gate90_l3(_agg({"gpu_4b_sr_raw_tm": False, "gpu_4b_sr_z16_raw_tm": True}))
    assert d_sr16["diagnosis"] == "GO_GPU_ONLY_4B_SR_Z16" and d_sr16["winner"] == "gpu_4b_sr_z16_raw_tm"

    d_rr = gate90.diagnose_gate90_l3(_agg({"gpu_4b_sr_z16_raw_tm": False, "fb_d1_rr20_z16_raw_tm": True}))
    assert d_rr["diagnosis"] == "GO_Z16_RR20_CARRY" and d_rr["winner"] == "fb_d1_rr20_z16_raw_tm"

    d_kill = gate90.diagnose_gate90_l3(_agg({"gpu_4b_sr_raw_tm": False, "fb_d1_binx050_znone_raw_tm": False}))
    assert d_kill["diagnosis"] == "KILL_OR_REFINE_GATE90" and d_kill["go"] is False


def test_gate90_job_script_syntax_and_cluster_invariants() -> None:
    """Cluster Slurm wrapper must pass bash -n and honor gpu_env.sh, card guard, and SF_DATA caches."""
    assert JOB_SCRIPT.is_file(), f"missing {JOB_SCRIPT}"
    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    txt = JOB_SCRIPT.read_text(encoding="utf-8")
    assert 'source "$REPO/benchmarks/cluster/gpu_env.sh"' in txt
    assert "SF_CARD_BUS" in txt
    assert "SF_NODE=fuse3,SF_CARD=pro6000-any" in txt
    for cache_var in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "TORCH_EXTENSIONS_DIR"):
        assert f'{cache_var}="${{{cache_var}:-$SF_DATA/' in txt, f"{cache_var} must live under $SF_DATA"
    assert "gate90_bf16_dynamics_and_sr_probe.py" in txt


def test_gate90_stage_check_passes_on_cpu(tmp_path: Path) -> None:
    res = gate90.run_stage_check("cpu", out_dir=tmp_path)
    assert res["passed"] is True, f"run_stage_check failed: {res}"
    out_json = tmp_path / "gate90_check_summary.json"
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["passed"] is True
