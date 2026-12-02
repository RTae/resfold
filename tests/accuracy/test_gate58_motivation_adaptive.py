"""CPU unit tests for Gate 58 Empirical Motivation & Trajectory-Adaptive Split-Mantissa probes."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51
from benchmarks.accuracy import gate58_boltz2_probe as g58c
from benchmarks.accuracy import gate58_common as g58
from benchmarks.accuracy import gate58_diffusion_probe as g58d
from benchmarks.accuracy import gate58_trunk_probe as g58t
from src.models.af3.heads import contact_bin_mask, distogram_bin_edges, distogram_head
from src.models.af3.weights import OfficialParams, ParamScope
from src.models.boltz2.config import Boltz2Config


def test_distogram_bin_mask_8a_and_12a_exact() -> None:
    breaks = distogram_bin_edges(num_bins=64)
    m8 = g58.distogram_threshold_bin_mask(breaks, threshold=8.0)
    assert torch.equal(m8, contact_bin_mask(breaks))
    assert int(m8.sum().item()) == 19

    m12 = g58.distogram_threshold_bin_mask(breaks, threshold=12.0)
    assert int(m12.sum().item()) == 32
    assert bool((m12[:32] == 1.0).all())
    assert bool((m12[32:] == 0.0).all())


def test_compute_distogram_contact_probs_matches_af3_head() -> None:
    g = torch.Generator().manual_seed(5810)
    n, c, bins = 40, 128, 64
    w = torch.randn((c, bins), generator=g) * 0.1
    params = OfficialParams({"diffuser/distogram_head/half_logits": {"weights": w}})
    scope = ParamScope(params, "diffuser/distogram_head")
    pair = torch.randn((n, n, c), generator=g, dtype=torch.bfloat16)
    seq_mask = torch.arange(n) < 33

    ref_8a = distogram_head(scope, pair, seq_mask, return_distogram=False, band_rows=16)["contact_probs"]
    got_8a = g58.compute_distogram_contact_probs(scope, pair, seq_mask, threshold=8.0, band_rows=16)
    assert torch.allclose(got_8a, ref_8a, atol=1e-6, rtol=1e-6)

    got_12a = g58.compute_distogram_contact_probs(scope, pair, seq_mask, threshold=12.0, band_rows=16)
    # P(d <= 12 A) >= P(d <= 8 A) everywhere and zero on masked entries
    assert bool((got_12a + 1e-6 >= got_8a).all())
    valid_2d = seq_mask[:, None] & seq_mask[None, :]
    assert bool((got_12a[~valid_2d] == 0.0).all())
    assert torch.allclose(got_12a, got_12a.T, atol=1e-6)


def test_t_hat_window_counts_match_af3_and_boltz2() -> None:
    reps = g58d.pick_representative_window_steps(200)
    assert set(reps.keys()) == {"gt32", "16_32", "8_16", "2_8", "le2"}
    assert reps["gt32"]["n_steps_in_window"] == 121
    assert reps["16_32"]["n_steps_in_window"] == 11
    assert reps["8_16"]["n_steps_in_window"] == 10
    assert reps["2_8"]["n_steps_in_window"] == 18
    assert reps["le2"]["n_steps_in_window"] == 40
    assert sum(int(v["n_steps_in_window"]) for v in reps.values()) == 200

    b2_step, b2_t = g58c.pick_boltz2_le2_step(200, Boltz2Config())
    assert 150 <= b2_step < 200
    assert 0.0 < b2_t <= 2.0


def test_adaptive_trunk_trigger_on_measured_gate43_trajectories() -> None:
    # Real clean-BF16 ||dZ||/||Z|| curves from gate43_probe2_recycle_26501.json
    traj_7nu0 = {1: 0.116, 2: 0.075, 3: 0.045, 4: 0.043}
    traj_l1 = {1: 0.157, 2: 0.095, 3: 0.060, 4: 0.055}
    traj_9rvy = {1: 0.264, 2: 0.214, 3: 0.165, 4: 0.145, 5: 0.130, 6: 0.125}

    # 7NU0 and L1 cross rho < 0.45 at pass 3 -> enable sub_ef starting at pass 4
    for traj in (traj_7nu0, traj_l1):
        en3, _, _ = g58.adaptive_trunk_should_enable_ef({1: traj[1], 2: traj[2]}, 3)
        assert not en3
        en4, rho4, reason4 = g58.adaptive_trunk_should_enable_ef({1: traj[1], 2: traj[2], 3: traj[3]}, 4)
        assert en4 and reason4 == "rho_knee" and rho4 is not None and rho4 < 0.45

    # 9rvy stays above 0.45 through pass 6 -> hits safety floor at pass 7 (never stalls!)
    for p in (3, 4, 5, 6):
        en, _, _ = g58.adaptive_trunk_should_enable_ef({k: v for k, v in traj_9rvy.items() if k < p}, p)
        assert not en
    en7, _, reason7 = g58.adaptive_trunk_should_enable_ef(traj_9rvy, 7)
    assert en7 and reason7 == "safety_floor"


def test_trunk_spatial_selectors_matched_budget_and_invariants() -> None:
    g = torch.Generator().manual_seed(5811)
    v2 = (torch.arange(64) < 52)[:, None] & (torch.arange(64) < 52)[None, :]
    vt = g51.valid_tile_grid(v2, 16)
    dgram_t = torch.rand(vt.shape, generator=g) * 0.12  # ~58% > 0.05? Wait: scale smaller -> ~20% > 0.05
    dgram_t = torch.where(dgram_t > 0.095, torch.full_like(dgram_t, 0.2), torch.full_like(dgram_t, 0.01))
    res_e = torch.rand(vt.shape, generator=g)
    mag_e = torch.rand(vt.shape, generator=g)

    m_union, f_union, meta = g58.select_trunk_spatial_tiles(
        "dgram12_union_res", valid_tiles=vt, dgram_tile_max=dgram_t, res_tile_energy=res_e
    )
    m_dgram, f_dgram, _ = g58.select_trunk_spatial_tiles(
        "dgram12_only", valid_tiles=vt, dgram_tile_max=dgram_t
    )
    # Union must be a superset of dgram12_only and subset of valid_tiles
    assert bool((m_union | ~m_dgram).all())
    assert bool((m_union <= vt).all())
    assert f_union >= f_dgram
    assert meta["dgram_frac"] == pytest.approx(f_dgram, abs=1e-5)

    # Matched selectors hit the exact tile count of m_union
    n_union = int(m_union.sum().item())
    for sel in ("res_only", "rand", "mag"):
        m_sel, _, _ = g58.select_trunk_spatial_tiles(
            sel, valid_tiles=vt, res_tile_energy=res_e, mag_tile_energy=mag_e, matched_frac=f_union, seed=5811
        )
        assert int(m_sel.sum().item()) == n_union
        assert bool((m_sel <= vt).all())


def test_split_mantissa_fixed_mask_keeps_inactive_tiles_zero_lo() -> None:
    g = torch.Generator().manual_seed(5812)
    z = torch.randn((32, 32, 128), generator=g, dtype=torch.bfloat16) * 2.0
    v2 = (torch.arange(32) < 28)[:, None] & (torch.arange(32) < 28)[None, :]
    active_2d = torch.zeros_like(v2)
    active_2d[:16, :16] = True

    zh, zl, _, _ = g58t.split_mantissa_sub_ef_fixed_mask_z(
        z, None, hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32", valid_2d=v2, active_2d=active_2d
    )
    # Inactive valid entries must have exact zero CPU residual (zero PCIe)
    inactive = (~active_2d) & v2
    assert bool((zl[inactive] == 0).all())
    assert bool((zl[active_2d & v2].abs().sum() > 0).item())
    # Dense mode (active_2d=None) reconstructs with far lower error than hi-only
    zh_d, zl_d, hi_err, lo_err = g58t.split_mantissa_sub_ef_fixed_mask_z(
        z, None, hi_fmt="mxfp8_e4m3_1x32", lo_fmt="int4_1x32", valid_2d=v2, active_2d=None
    )
    assert lo_err < hi_err * 0.25
    assert zh.shape == zh_d.shape == z.shape
    # Active-only gathered lo quantization must match dense masked lo quantization bit-for-bit on active pairs
    assert torch.equal(zl[active_2d & v2], zl_d[active_2d & v2])


def test_trunk_budget_json_strict_and_matched_arm_guard() -> None:
    # Zero-PCIe arm (neg_mxfp8_all11_no_ef) must serialize cleanly with allow_nan=False (None, never Infinity)
    neg_arm = g58t.B1_ARMS["neg_mxfp8_all11_no_ef"]
    budget = g58t.summarize_trunk_pcie_budget(
        neg_arm, {"passes": [{"ef_active": False, "active_tile_frac": 0.0} for _ in range(11)]}
    )
    assert budget["pcie_reduction_vs_pairstream_x"] is None
    assert budget["pcie_reduction_vs_dense_sub_ef_x"] is None
    assert json.dumps(budget, allow_nan=False)

    # Matched spatial arm must raise ValueError if reference arm has not run and --matched-frac is omitted
    rand_arm = g58t.B2_ARMS["spatial_rand_matched"]
    with pytest.raises(ValueError, match="requires matched fractions"):
        g58t.resolve_matched_fracs(rand_arm, {}, num_recycles=10, cli_matched_frac=None)
    fracs, src = g58t.resolve_matched_fracs(rand_arm, {}, num_recycles=2, cli_matched_frac=0.33)
    assert fracs == {0: 0.33, 1: 0.33, 2: 0.33}
    assert src == "cli:--matched-frac=0.33"


def test_diffusion_selectors_and_perblock_budget_conservation() -> None:
    g = torch.Generator().manual_seed(5813)
    n = 64
    v2 = (torch.arange(n) < 56)[:, None] & (torch.arange(n) < 56)[None, :]
    vt = g51.valid_tile_grid(v2, 16)
    n_vt = int(vt.sum().item())
    centroids = torch.randn((n, 3), generator=g) * 20.0
    tok_valid = torch.arange(n) < 56
    d_min = g58.tile_min_3d_dist_grid(centroids, tok_valid, tile_size=16)
    res_s = torch.rand(vt.shape, generator=g)
    mag_s = torch.rand(vt.shape, generator=g)

    # All 5 selectors select exact matched count at 25%
    expected_k = int(round(0.25 * n_vt))
    for sel in g58d.CURVE_SELECTORS:
        m = g58.select_diffusion_tiles_for_curve(
            sel, valid_tiles=vt, dist_tile_min=d_min, res_tile_score=res_s, mag_tile_score=mag_s, target_frac=0.25
        )
        assert int(m.sum().item()) == expected_k
        assert bool((m <= vt).all())

    # Water-filling per-block budget matches exact mean across 24 blocks even with skewed weights
    weights = [0.01] * 8 + [1.0] * 8 + [50.0] * 8
    fracs = g58.compute_perblock_keep_fracs(weights, 0.35, min_frac=0.05, max_frac=1.0)
    assert len(fracs) == 24
    assert all(0.05 - 1e-9 <= f <= 1.0 + 1e-9 for f in fracs)
    assert statistics.mean(fracs) == pytest.approx(0.35, abs=1e-5)
    assert fracs[-1] > fracs[0]


def test_int2_midriser_masked_padding_and_block_split() -> None:
    g = torch.Generator().manual_seed(5814)
    blk = torch.randn((4, 40, 40), generator=g, dtype=torch.bfloat16) * 2.0
    v2 = (torch.arange(40) < 34)[:, None] & (torch.arange(40) < 34)[None, :]
    # Extreme masked padding values must not stretch valid group scales
    blk_pad = blk.clone()
    blk_pad[:, ~v2] = 1e4
    q_clean, _, _, _ = g58.quant_block_split_with_res_scales(blk, v2, base_fmt="int2_1x32", res_fmt="none")
    q_noisy, _, _, _ = g58.quant_block_split_with_res_scales(blk_pad, v2, base_fmt="int2_1x32", res_fmt="none")
    assert torch.equal(q_clean[:, v2], q_noisy[:, v2])
    # At most 4 distinct quantized values per 1x32 group
    grp0 = q_clean[0, 0, :32].unique()
    assert grp0.numel() <= 4


def test_power_law_fit_exact_and_boltz2_centroids() -> None:
    ns = [500, 1000, 2000, 4000]
    fracs = [200.0 / n for n in ns]  # exact alpha = 1.0, coeff = 200.0
    fit = g58.fit_power_law(ns, fracs)
    assert fit["alpha"] == pytest.approx(1.0, abs=1e-4)
    assert fit["coeff"] == pytest.approx(200.0, abs=1e-2)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-5)

    # Boltz-2 masked centroid check (masked padding atom at 9999 A must be ignored!)
    a2t = torch.zeros((1, 4, 2))
    a2t[0, 0, 0] = 1.0
    a2t[0, 1, 0] = 1.0
    a2t[0, 2, 1] = 1.0
    a2t[0, 3, 1] = 1.0
    feats = {
        "atom_to_token": a2t,
        "atom_pad_mask": torch.tensor([[1.0, 0.0, 1.0, 1.0]]),
        "token_pad_mask": torch.tensor([[1.0, 1.0]]),
    }
    coords = torch.tensor([[[1.0, 2.0, 3.0], [9999.0, 9999.0, 9999.0], [0.0, 0.0, 0.0], [4.0, 6.0, 8.0]]])
    c, tv = g58c.boltz2_token_centroids_3d(coords, feats)
    assert bool(tv.all())
    assert torch.allclose(c[0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.allclose(c[1], torch.tensor([2.0, 3.0, 4.0]))


def test_conditional_unified_gate_decision(tmp_path: Path) -> None:
    ok_p = tmp_path / "b1_pass.json"
    ok_p.write_text(
        json.dumps(
            {
                "targets": {
                    "L1": {
                        "arms": {
                            "temp_adaptive_delta": {
                                "top_ranking_score": 0.7290,
                                "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0},
                                "trunk_stats": {"r_on_effective": 4},
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    ok, reason = g58t._should_append_unified_from_b1(ok_p)
    assert ok and "temp_adaptive_delta" in reason

    bad_p = tmp_path / "b1_fail.json"
    bad_p.write_text(
        json.dumps(
            {
                "targets": {
                    "L1": {
                        "arms": {
                            "temp_ron4": {
                                "top_ranking_score": 0.7100,
                                "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0},
                                "trunk_stats": {"r_on_effective": 4},
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    ok2, _ = g58t._should_append_unified_from_b1(bad_p)
    assert not ok2


@pytest.mark.parametrize("part", ("a1", "b1", "b2"))
def test_gate58_trunk_dry_run_cli(tmp_path: Path, part: str) -> None:
    out_json = tmp_path / f"trunk_{part}.json"
    rc = g58t.main(["--part", part, "--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "dry-run"
    assert data["dry"]["adaptive_trigger_l1_pass4"]["enable"] is True
    assert math.isclose(data["dry"]["power_law_fit"]["alpha"], 1.0, abs_tol=0.1)


def test_gate58_diffusion_and_boltz2_dry_run_cli(tmp_path: Path) -> None:
    diff_json = tmp_path / "diff_dry.json"
    assert g58d.main(["--part", "all", "--mode", "dry-run", "--out-json", str(diff_json)]) == 0
    d_data = json.loads(diff_json.read_text(encoding="utf-8"))
    assert d_data["mode"] == "dry-run"
    assert d_data["dry"]["perblock_keep35_mean"] == pytest.approx(0.35, abs=1e-4)

    b2_json = tmp_path / "b2_dry.json"
    assert g58c.main(["--mode", "dry-run", "--out-json", str(b2_json)]) == 0
    b_data = json.loads(b2_json.read_text(encoding="utf-8"))
    assert b_data["mode"] == "dry-run"
    assert b_data["dry"]["valid_tokens"] == 32
