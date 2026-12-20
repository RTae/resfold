"""CPU unit tests for Gate 88 (Closed-Loop Async & Sparse CPU-Feedback Folding)."""

from __future__ import annotations

import pytest
import torch

from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate85_polymer_4bit_l3_gate as gate85
from benchmarks.accuracy import gate88_async_cpu_feedback_l3_gate as gate88
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu


@pytest.mark.parametrize("n,n_valid", [(32, 32), (37, 31)])
@pytest.mark.parametrize(
    "lag,select_mode,select_param,band_w",
    [
        (0, "dense", 1.0, 4),
        (1, "dense", 1.0, 4),
        (1, "top_p", 0.20, 4),
        (1, "top_p", 0.20, -1),
        (1, "top_p", 0.20, 0),
        (2, "top_p", 0.10, 4),
        (5, "event_ratio", 1.25, 4),
        (1, "drift_ratio", 1.50, -1),
    ],
)
def test_gate88_exact_conservation_law_across_lags_and_selectors(
    n: int, n_valid: int, lag: int, select_mode: str, select_param: float, band_w: int
) -> None:
    """For any lag d >= 0, band_w >= -1, and selector S, Z_hat + E_cpu + sum(inflight) == Z_0 + sum(delta)."""
    gen = torch.Generator(device="cpu").manual_seed(8810 + n + lag + band_w)
    c = 32
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32)

    z0 = ((torch.randn((n, n, c), generator=gen) * 1.5 + 3.0) * pm.unsqueeze(-1)).to(torch.bfloat16)
    deltas = [((torch.randn((n, n, c), generator=gen) * 0.05) * pm.unsqueeze(-1)).to(torch.bfloat16) for _ in range(9)]

    z_ref = z0.to(torch.float32).clone()
    for d in deltas:
        z_ref = z_ref + d.to(torch.float32)

    mgr = gate88._AsyncCPUFeedbackStateManager(
        z0, pm, band_w=band_w, lag=lag, select_mode=select_mode, select_param=select_param,
        host_bits=32, tile_size=16, use_triton=False, c_chunk=16,
    )
    for d in deltas:
        mgr.integrate_delta(d)
    out = torch.empty((n, n, c), dtype=torch.float32)
    mgr.reconstruct_total_conserved_into(out)
    mgr.close()

    valid2d = m1d[:, None] & m1d[None, :]
    rel_all = float((out[valid2d] - z_ref[valid2d]).norm().item() / max(float(z_ref[valid2d].norm().item()), 1e-6))
    assert rel_all < 1e-5, f"Conservation violated for lag={lag}, mode={select_mode}, band_w={band_w}: rel_all={rel_all}"
    # Invalid padding region must stay strictly zero.
    if n_valid < n:
        assert float(out[~(m1d[:, None] & m1d[None, :])].abs().max().item()) == 0.0


def test_gate88_sync_dense_matches_gate85_int8_epilogue() -> None:
    """lag=0, dense, host_bits=8 must match Gate 85 _PolymerPairStateManager(epilogue_bits=8)."""
    gen = torch.Generator(device="cpu").manual_seed(8821)
    n, n_valid, c = 24, 19, 32
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32)
    valid2d = m1d[:, None] & m1d[None, :]
    z0 = ((torch.randn((n, n, c), generator=gen) * 2.0) * pm.unsqueeze(-1)).to(torch.bfloat16)
    deltas = [((torch.full((n, n, c), 0.02)) * pm.unsqueeze(-1)).to(torch.bfloat16) for _ in range(6)]

    z_ref = z0.to(torch.float32).clone()
    for d in deltas:
        z_ref = z_ref + d.to(torch.float32)

    m85 = gate85._PolymerPairStateManager(z0, pm, band_w=4, epilogue_bits=8, use_triton=False, c_chunk=16)
    m88 = gate88._AsyncCPUFeedbackStateManager(
        z0, pm, band_w=4, lag=0, select_mode="dense", select_param=1.0,
        host_bits=8, tile_size=16, use_triton=False, c_chunk=16,
    )
    for d in deltas:
        m85.integrate_delta(d)
        m88.integrate_delta(d)
    c85 = torch.empty((n, n, c), dtype=torch.float32)
    c88 = torch.empty((n, n, c), dtype=torch.float32)
    f85 = torch.empty((n, n, c), dtype=torch.float32)
    f88 = torch.empty((n, n, c), dtype=torch.float32)
    m85.reconstruct_comp_into(c85)
    m88.reconstruct_total_conserved_into(c88)
    m85.reconstruct_fwd_into(f85)
    m88.reconstruct_fwd_into(f88)
    m85.close()
    m88.close()

    z_ref_norm = max(float(z_ref[valid2d].norm().item()), 1e-6)
    comp_rel = float((c85[valid2d] - c88[valid2d]).norm().item() / max(float(c85[valid2d].norm().item()), 1e-6))
    c88_vs_ref = float((c88[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    f85_err = float((f85[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    f88_err = float((f88[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    assert comp_rel < 2e-3, f"Gate 88 compensated state diverged from Gate 85 INT8: comp_rel={comp_rel}"
    assert c88_vs_ref < 2e-3, f"Gate 88 compensated state drifted from exact FP32 ref: c88_vs_ref={c88_vs_ref}"
    assert abs(f88_err - f85_err) < 1e-3, f"Forward 4-bit quality mismatch: f88={f88_err} vs f85={f85_err}"


@pytest.mark.parametrize("band_w", [-1, 0, 2])
def test_gate88_drift_controller_auto_prioritizes_hotspot_tiles(band_w: int) -> None:
    """Blind residual-drift feedback refreshes coherent-drift covalent tiles more often than quiet tiles."""
    gen = torch.Generator(device="cpu").manual_seed(8833 + band_w)
    n, c = 64, 32  # 4x4 grid of 16x16 tiles
    pm = torch.ones((n, n), dtype=torch.float32)
    z0 = (torch.randn((n, n, c), generator=gen) * 1.0).to(torch.bfloat16)

    # Inject steady directional sub-bin drift ONLY along near-diagonal tiles (|ti-tj| <= 1, outside band_w).
    idx = torch.arange(n)
    near_diag = ((idx[:, None] - idx[None, :]).abs() >= max(band_w + 1, 1)) & ((idx[:, None] - idx[None, :]).abs() <= 15)
    delta = torch.where(near_diag.unsqueeze(-1), torch.full((n, n, c), 0.03), torch.zeros((n, n, c))).to(torch.bfloat16)

    mgr = gate88._AsyncCPUFeedbackStateManager(
        z0, pm, band_w=band_w, lag=1, select_mode="top_p", select_param=0.25,
        host_bits=8, tile_size=16, use_triton=False, c_chunk=16,
    )
    for _ in range(10):
        mgr.integrate_delta(delta)
    tel = mgr.telemetry_summary()
    mgr.close()

    assert 0.20 <= tel["mean_h2d_tile_frac"] <= 0.30
    assert tel["h2d_reduction_vs_dense"] >= 3.3
    assert tel["cov_to_far_refresh_ratio"] > 1.5, f"Expected hotspot selectivity for band_w={band_w}, got {tel}"


def test_gate88b_bidirectional_sparsity_and_drift_ratio_telemetry() -> None:
    """Verify INT4 D2H, top-25% sparse D2H, and unit-consistent drift_ratio traffic reductions and zero padding."""
    gen = torch.Generator(device="cpu").manual_seed(8866)
    n, n_valid, c = 64, 58, 32  # 4x4 tile grid with partial tail tiles
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32)
    valid2d = m1d[:, None] & m1d[None, :]
    z0 = ((torch.randn((n, n, c), generator=gen) * 1.0) * pm.unsqueeze(-1)).to(torch.bfloat16)

    idx = torch.arange(n)
    hotspot = ((idx[:, None] - idx[None, :]).abs() <= 8) & valid2d
    delta = torch.where(
        hotspot.unsqueeze(-1),
        torch.full((n, n, c), 0.04),
        torch.full((n, n, c), 0.002),
    )
    delta = (delta * pm.unsqueeze(-1)).to(torch.bfloat16)

    # 1. INT4 D2H + top-20% H2D -> ~2.86x bidirectional cut, low drift
    m_i4 = gate88._AsyncCPUFeedbackStateManager(
        z0, pm, band_w=16, lag=1, select_mode="top_p", select_param=0.20,
        host_bits=8, tile_size=16, use_triton=False, c_chunk=16, d2h_bits=4,
    )
    # 2. Sparse top-25% D2H + top-20% H2D -> ~4.0x D2H cut, ~4.4x bidirectional cut
    m_sp = gate88._AsyncCPUFeedbackStateManager(
        z0, pm, band_w=16, lag=1, select_mode="top_p", select_param=0.20,
        host_bits=8, tile_size=16, use_triton=False, c_chunk=16, d2h_mode="top_p", d2h_param=0.25,
    )
    # 3. Unit-consistent drift_ratio vs legacy event_ratio on heterogeneous drift
    m_dr = gate88._AsyncCPUFeedbackStateManager(
        z0, pm, band_w=-1, lag=1, select_mode="drift_ratio", select_param=1.50,
        host_bits=8, tile_size=16, use_triton=False, c_chunk=16,
    )
    m_ev = gate88._AsyncCPUFeedbackStateManager(
        z0, pm, band_w=-1, lag=1, select_mode="event_ratio", select_param=1.25,
        host_bits=8, tile_size=16, use_triton=False, c_chunk=16,
    )
    for _ in range(10):
        m_i4.integrate_delta(delta)
        m_sp.integrate_delta(delta)
        m_dr.integrate_delta(delta)
        m_ev.integrate_delta(delta)

    out_sp = torch.empty((n, n, c), dtype=torch.float32)
    m_sp.reconstruct_total_conserved_into(out_sp)
    t_i4 = m_i4.telemetry_summary()
    t_sp = m_sp.telemetry_summary()
    t_dr = m_dr.telemetry_summary()
    t_ev = m_ev.telemetry_summary()
    for m in (m_i4, m_sp, m_dr, m_ev):
        m.close()

    assert t_i4["d2h_bits"] == 4
    assert t_i4["d2h_bytes_reduction_vs_i8_dense"] >= 1.9
    assert t_i4["bidir_pcie_reduction_vs_i8_dense"] >= 2.5
    assert 0.20 <= t_sp["mean_d2h_tile_frac"] <= 0.30
    assert t_sp["d2h_bytes_reduction_vs_i8_dense"] >= 3.3
    assert t_sp["bidir_pcie_reduction_vs_i8_dense"] >= 3.8
    assert float(out_sp[~valid2d].abs().max().item()) == 0.0
    assert t_dr["mean_h2d_tile_frac"] < t_ev["mean_h2d_tile_frac"], (
        f"Expected drift_ratio to fire more selectively than legacy event_ratio: dr={t_dr} vs ev={t_ev}"
    )


@pytest.mark.parametrize(
    "arm_name",
    [
        "fb_d1_p20_raw_tm",
        "fb_d1_ev125_raw_tm",
        "fb_d1_p20_rc46_tm",
        "fb_d1_p20_znone_raw_tm",
        "fb_d1_p20_zdiag_raw_tm",
        "fb_d1_p20_d2hi4_raw_tm",
        "fb_d1_p20_d2hp25_raw_tm",
        "fb_d1_dr150_raw_tm",
    ],
)
def test_gate88_patched_synthetic_trunk_forward(arm_name: str) -> None:
    """End-to-end synthetic 2-block Pairformer pass through patch_gate88_trunk returns finite outputs + telemetry."""
    n, c_pair, c_single = 24, 32, 32
    gen = torch.Generator(device="cpu").manual_seed(8844)
    pair = (torch.randn((n, n, c_pair), generator=gen) * 0.5).to(torch.bfloat16)
    single = (torch.randn((n, c_single), generator=gen) * 0.5).to(torch.bfloat16)
    m1d = torch.zeros(n, dtype=torch.float32)
    m1d[:20] = 1.0
    pm = m1d[:, None] * m1d[None, :]
    blocks = [gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=8850 + i) for i in range(2)]
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=16, trimul_band_rows=16)

    counts: dict[str, int] = {}
    telemetry: list[dict] = []
    with gate88.patch_gate88_trunk(arm_name, counts=counts, telemetry_list=telemetry, c_chunk=16, min_blocks=2):
        p_out, s_out = trunk_gpu.pairformer_stack(
            blocks, pair, single, pm, m1d, policy=policy, conventions=AF3_TRUNK_CONVENTIONS, inplace=False
        )

    assert p_out.shape == pair.shape and bool(p_out.isfinite().all().item())
    assert s_out is not None and s_out.shape == single.shape and bool(s_out.isfinite().all().item())
    assert counts["pf_calls"] == 1
    assert counts["fwd_4b_reads"] == 2 * 5
    assert counts["triattn_fp8_calls"] == 4
    assert len(telemetry) == 1
    assert telemetry[0]["sublayer_steps"] == 2 * 5
    agg_tel = gate88._aggregate_telemetry(telemetry)
    assert agg_tel["total_sublayer_steps"] == 10
    assert 0.0 <= agg_tel["mean_h2d_tile_frac"] <= 1.0


def test_gate88_diagnosis_and_validation() -> None:
    """Diagnosis picks sparsest passing arm in priority order and rejects invalid configs."""
    with pytest.raises(ValueError, match="unsupported arm"):
        gate88.validate_arms(["nonexistent_arm"])
    with pytest.raises(ValueError, match="lag must be"):
        gate88.Gate88Arm("bad", lag=-1)
    with pytest.raises(ValueError, match="top_p select_param"):
        gate88.Gate88Arm("bad", select_mode="top_p", select_param=1.5)
    with pytest.raises(ValueError, match="band_w must be"):
        gate88.Gate88Arm("bad", band_w=-2)
    with pytest.raises(ValueError, match="invalid d2h_mode"):
        gate88.Gate88Arm("bad", d2h_mode="bogus")
    with pytest.raises(ValueError, match="top_p d2h_param"):
        gate88.Gate88Arm("bad", d2h_mode="top_p", d2h_param=0.0)
    with pytest.raises(ValueError, match="d2h_bits must be"):
        gate88.Gate88Arm("bad", d2h_bits=6)

    def _agg(pmap: dict[str, bool]) -> dict:
        return {
            "paired_median_verdict": {
                "arm_summaries": {k: {"cells_present": 2, "cells_total": 2, "passes_all_cells": v} for k, v in pmap.items()}
            }
        }

    d_pure = gate88.diagnose_gate88_feedback_l3(_agg({"fb_d1_p20_znone_raw_tm": True, "fb_d1_p20_raw_tm": True}))
    assert d_pure["diagnosis"] == "GO_PURE_UNIFORM_4B_ASYNC_RAW_NVFP4" and d_pure["winner"] == "fb_d1_p20_znone_raw_tm"

    d_ev = gate88.diagnose_gate88_feedback_l3(_agg({"fb_d1_p100_raw_tm": True, "fb_d1_ev125_raw_tm": True}))
    assert d_ev["diagnosis"] == "GO_EVENT_DRIVEN_ASYNC_RAW_NVFP4" and d_ev["go"] is True

    d_p20 = gate88.diagnose_gate88_feedback_l3(_agg({"fb_d1_p10_raw_tm": False, "fb_d1_p20_raw_tm": True}))
    assert d_p20["diagnosis"] == "GO_SPARSE_P20_ASYNC_RAW_NVFP4" and d_p20["winner"] == "fb_d1_p20_raw_tm"

    d_kill = gate88.diagnose_gate88_feedback_l3(_agg({"fb_d1_p100_raw_tm": False, "fb_d1_p20_raw_tm": False}))
    assert d_kill["diagnosis"] == "KILL_OR_REFINE_ASYNC_FEEDBACK" and d_kill["go"] is False


def test_gate88_stage_check_passes_on_cpu() -> None:
    res = gate88.run_stage_check("cpu")
    assert res["passed"] is True, f"run_stage_check failed: {res}"
    assert res["drift_12step_gpu_only_vs_async_sparse_i8"][1] < res["drift_12step_gpu_only_vs_async_sparse_i8"][0]
