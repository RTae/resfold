"""CPU unit tests for Gate 80: 2D Outlier Anatomy & Multi-Seed L3 Aggregator."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.kernels import gate75_de0_pair_offload_trial as gate75
from benchmarks.run import resfold_benchmark as bench_driver
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_PATH = REPO_ROOT / "benchmarks" / "accuracy" / "gate80_2d_outlier_anatomy.py"
JOB_SCRIPT_PATH = REPO_ROOT / "benchmarks" / "cluster" / "gate80_outlier_anatomy_job.sh"
TEST_PATH = Path(__file__).resolve()


# ------------------------------------------------------------------ 1. Validators & Parsers


def test_model_guard_and_recycles_map_validation() -> None:
    assert gate80.validate_models(("af3", "boltz2")) == ["af3", "boltz2"]
    assert gate80.validate_models(("boltz2",)) == ["boltz2"]
    with pytest.raises(ValueError, match="unsupported model"):
        gate80.validate_models(("openfold3",))
    with pytest.raises(ValueError, match="unsupported model"):
        gate80.validate_models(("af3", "openfold3"))
    with pytest.raises(ValueError, match="at least one"):
        gate80.validate_models(())

    assert gate80.parse_recycles_map(0, None, ("af3", "boltz2")) == {"af3": 0, "boltz2": 0}
    assert gate80.parse_recycles_map(0, "af3:0,boltz2:3", ("af3", "boltz2")) == {"af3": 0, "boltz2": 3}
    assert gate80.parse_recycles_map(1, "boltz2:3", ("af3", "boltz2")) == {"af3": 1, "boltz2": 3}
    assert gate80.parse_recycles_map(0, "af3:2+boltz2:3", ("af3", "boltz2")) == {"af3": 2, "boltz2": 3}
    with pytest.raises(ValueError, match="unsupported model"):
        gate80.parse_recycles_map(0, "openfold3:3", ("af3", "boltz2"))
    with pytest.raises(ValueError, match="must be >= 0"):
        gate80.parse_recycles_map(-1, None, ("af3",))
    with pytest.raises(ValueError, match="expected 'model:int'"):
        gate80.parse_recycles_map(0, "boltz2_3", ("boltz2",))

    assert gate80.validate_multiseed_arms(("ctrl_bf16", "c1a_kahan_sublayer")) == [
        "ctrl_bf16",
        "c1a_kahan_sublayer",
    ]
    assert gate80.validate_multiseed_arms(("control_bf16", "c1b_kahan_block_cpu")) == [
        "control_bf16",
        "c1b_kahan_block_cpu",
    ]
    with pytest.raises(ValueError, match="unsupported arm"):
        gate80.validate_multiseed_arms(("ctrl_bf16", "unknown_arm"))


# ------------------------------------------------------------------ 2. Tile-16 Quantizer & Padding Invariance


def test_tile16_quantizer_non16_chunk_parity_mask_isolation_and_gate75_match() -> None:
    gen = torch.Generator(device="cpu").manual_seed(8021)
    n, c = 37, 128  # Non-16-multiple N
    pm = torch.ones((n, n), dtype=torch.bool)
    pm[33:, :] = False
    pm[:, 33:] = False

    z_clean = torch.where(pm.unsqueeze(-1), torch.randn((n, n, c), generator=gen), torch.zeros((n, n, c)))
    idx = torch.arange(n)
    z_clean[idx, idx] *= 20.0
    z_clean = torch.where(pm.unsqueeze(-1), z_clean, torch.zeros_like(z_clean))
    # Inject massive garbage into masked-out padding tokens; must NEVER leak into scales or stats.
    z_junk = torch.where(pm.unsqueeze(-1), z_clean, torch.full_like(z_clean, 1.0e4))

    for excise in (None, 0, 1):
        q_full = gate80.quant_tile16_i4(z_clean, pm, excise_width=excise, chunk_rows=64)
        q_chunk = gate80.quant_tile16_i4(z_clean, pm, excise_width=excise, chunk_rows=16)
        q_junk = gate80.quant_tile16_i4(z_junk, pm, excise_width=excise, chunk_rows=16)
        assert torch.equal(q_full, q_chunk), f"chunk parity failed for excise_width={excise}"
        assert torch.equal(q_full, q_junk), f"masked junk leaked into tile scales for excise_width={excise}"
        assert float(q_full[~pm].abs().max().item()) == 0.0

    # Verify measure_block_axes12 is bit-identical with masked junk and matches direct full-tensor schemes.
    rec_clean = gate80.measure_block_axes12(z_clean, pm, block_idx=0, chunk_rows=16)
    rec_junk = gate80.measure_block_axes12(z_junk, pm, block_idx=0, chunk_rows=16)
    assert rec_clean == rec_junk

    # Verify per-channel composition for llm_top8_ch_fp16 / llm_top16_ch_fp16 / mean_peel_top8_var_fp16.
    mu = z_clean[pm].mean(dim=0)
    rms = z_clean[pm].square().mean(dim=0).sqrt()
    sigma = (z_clean[pm] - mu).square().mean(dim=0).sqrt()
    z_norm = float(z_clean[pm].norm().item())

    q_raw = gate80.quant_tile16_i4(z_clean, pm, excise_width=None, chunk_rows=16)
    z_fp16 = torch.where(pm.unsqueeze(-1), z_clean.clamp(-gate80.FP16_MAX, gate80.FP16_MAX).to(torch.float16).float(), torch.zeros_like(z_clean))
    top8_rms = sorted(range(c), key=lambda i: (-float(rms[i].item()), i))[:8]
    rec_llm8 = q_raw.clone()
    rec_llm8[:, :, top8_rms] = z_fp16[:, :, top8_rms]
    direct_llm8_rmse = float((rec_llm8[pm] - z_clean[pm]).norm().item() / z_norm)
    assert math.isclose(rec_clean["axis1"]["scheme_rel_l2_rmse"]["llm_top8_ch_fp16"], direct_llm8_rmse, abs_tol=2e-6)

    d_clean = torch.where(pm.unsqueeze(-1), z_clean - mu, torch.zeros_like(z_clean))
    q_mp = gate80.quant_tile16_i4(d_clean, pm, excise_width=None, chunk_rows=16) + mu
    d_fp16 = torch.where(pm.unsqueeze(-1), d_clean.clamp(-gate80.FP16_MAX, gate80.FP16_MAX).to(torch.float16).float(), torch.zeros_like(d_clean)) + mu
    top8_sig = sorted(range(c), key=lambda i: (-float(sigma[i].item()), i))[:8]
    rec_mp8v = q_mp.clone()
    rec_mp8v[:, :, top8_sig] = d_fp16[:, :, top8_sig]
    direct_mp8v_rmse = float((rec_mp8v[pm] - z_clean[pm]).norm().item() / z_norm)
    assert math.isclose(
        rec_clean["axis1"]["scheme_rel_l2_rmse"]["mean_peel_top8_var_fp16"], direct_mp8v_rmse, abs_tol=2e-6
    )

    # Verify quant_tile16_i4(excise_width=0) matches gate75.pack_de0_i4_t16_c1_torch on off-diagonal BF16 pairs.
    z_bf16 = z_clean.to(torch.bfloat16)
    pk = gate75.pack_de0_i4_t16_c1_torch(z_bf16, r0=0, c0=0)
    g75_hi = gate75.unpack_de0_i4_t16_c1_torch(pk, r0=0, c0=0, include_lo=False)
    q_ours = gate80.quant_tile16_i4(z_bf16.float(), pm, excise_width=0, chunk_rows=16).to(torch.bfloat16)
    off_valid = pm & (~torch.eye(n, dtype=torch.bool))
    assert torch.equal(q_ours[off_valid], g75_hi[off_valid])


# ------------------------------------------------------------------ 3. Axis 1 & Axis 2 Planted Outliers + Persistence


def test_axis1_axis2_planted_outliers_and_edge_cases() -> None:
    res = gate80.run_check_planted_outliers()
    assert res["passed"], res
    assert res["raw_to_mean_peel_ratio"] > 3.0
    assert res["diag_tile_leakage_ratio"] > 3.0
    assert 18.0 <= res["d0_to_long_centered_rms_ratio"] <= 32.0
    assert 2.8 <= res["d1_to_long_centered_rms_ratio"] <= 5.5
    assert res["sigma_max_to_med"] > 5.0
    assert res["band1_beats_diag1d"] is True

    # Edge case: constant zero-variance channels + tiny N=4 (d_gt8_long empty) must stay finite.
    z_small = torch.ones((4, 4, 16), dtype=torch.float32) * 3.0
    z_small[:, :, 0] += torch.arange(16, dtype=torch.float32).view(4, 4) * 0.1
    rec_small = gate80.measure_block_axes12(z_small, None, block_idx=0, chunk_rows=16)
    assert math.isfinite(rec_small["axis1"]["kurtosis_med"])
    assert math.isfinite(rec_small["axis1"]["kurtosis_max"])
    assert rec_small["axis2"]["strata"]["d_gt8_long"]["pair_count"] == 0
    assert rec_small["axis2"]["strata"]["d_gt8_long"]["rel_rmse_mean_peel_i4"] is None


def test_channel_persistence_jaccard_summary() -> None:
    # 8 blocks: first 4 have [0..7], last 4 have [4..11] -> early vs late overlap = 4/12 = 0.3333.
    blocks = [
        {"block": b, "axis1": {"top8_mu_channels": list(range(8)) if b < 4 else list(range(4, 12))}}
        for b in range(8)
    ]
    pers = gate80.summarize_channel_persistence(blocks, "top8_mu_channels")
    assert math.isclose(pers["early_vs_late_jaccard"], 4.0 / 12.0, abs_tol=1e-4)
    assert math.isclose(pers["first_vs_last_jaccard"], 4.0 / 12.0, abs_tol=1e-4)
    # 7 adjacent transitions: 6 identical (1.0) + 1 jump (1/3) -> mean = (6 + 1/3)/7.
    expected_adj = (6.0 + 1.0 / 3.0) / 7.0
    assert math.isclose(pers["adjacent_mean_jaccard"], expected_adj, abs_tol=1e-4)


# ------------------------------------------------------------------ 4. Axis 3 Carry Growth & 5-Sublayer Parity


def test_carry_growth_constructive_vs_orthogonal() -> None:
    res = gate80.run_check_carry_growth()
    assert res["passed"], res
    assert res["constructive_min_cos_offdiag"] > 0.8
    assert res["constructive_min_cos_cov12"] > 0.8
    assert res["constructive_k3_ratio"] > math.sqrt(3.0) * 1.4
    assert res["constructive_k5_ratio"] > math.sqrt(5.0) * 1.8
    assert res["orthogonal_max_abs_cos_offdiag"] < 0.05
    assert abs(res["orthogonal_k3_ratio"] - math.sqrt(3.0)) < 0.12
    assert abs(res["orthogonal_k5_ratio"] - math.sqrt(5.0)) < 0.15


@pytest.mark.parametrize("conventions", [AF3_TRUNK_CONVENTIONS, BOLTZ2_TRUNK_CONVENTIONS])
@pytest.mark.parametrize("stream_pair_logits", [False, True])
def test_explicit_5sublayer_block_exact_parity_with_trunk_gpu(conventions, stream_pair_logits: bool) -> None:
    n, c_pair, c_single = 19, 128, 64
    gen = torch.Generator(device="cpu").manual_seed(8031)
    pair0 = (0.35 * torch.randn((n, n, c_pair), generator=gen)).to(torch.bfloat16)
    single0 = (0.35 * torch.randn((n, c_single), generator=gen)).to(torch.bfloat16)
    seq_mask = torch.ones((n,), dtype=torch.bfloat16)
    seq_mask[16:] = 0.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    pair0 = pair0 * pair_mask.unsqueeze(-1)
    extra_bias = (0.1 * torch.randn((n, n), generator=gen)).to(torch.bfloat16)

    blk = gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=8032)
    policy = FastPolicy(
        backend="torch",
        dtype=torch.bfloat16,
        band_rows=8,
        trimul_band_rows=8,
        stream_pair_logits=stream_pair_logits,
    )

    ref_p, ref_s = trunk_gpu._pairformer_iteration(
        blk, pair0.clone(), pair_mask, single0.clone(), seq_mask, policy, conventions, extra_bias
    )
    tracker = gate80._SublayerCarryTracker((n, n, c_pair), torch.device("cpu"))
    got_p, got_s, a3 = gate80.step_pairformer_block_explicit(
        blk,
        pair0.clone(),
        pair_mask,
        single0.clone(),
        seq_mask,
        policy,
        conventions,
        extra_bias,
        carry_tracker=tracker,
        use_triton=False,
        chunk_rows=16,
    )
    tracker.close()
    assert got_s is not None and a3 is not None
    assert torch.equal(got_p, ref_p)
    assert torch.equal(got_s, ref_s)
    assert [s["sublayer"] for s in a3["sublayers"]] == list(gate80.SUBLAYER_NAMES)
    assert a3["sublayers"][0]["all_offdiag"]["cos_with_prev_r"] is None
    assert a3["sublayers"][1]["all_offdiag"]["cos_with_prev_r"] is not None
    assert a3["c1b_preflush_k3_all_offdiag_ratio"] > 0.0
    assert a3["full_block_k5_all_offdiag_ratio"] > 0.0

    # Also test single_act=None path matches trunk_gpu._pairformer_iteration.
    ref_p_only = trunk_gpu._pairformer_iteration(
        blk, pair0.clone(), pair_mask, None, None, policy, conventions, None
    )
    got_p_only, got_s_none, _ = gate80.step_pairformer_block_explicit(
        blk, pair0.clone(), pair_mask, None, None, policy, conventions, None
    )
    assert got_s_none is None
    assert torch.equal(got_p_only, ref_p_only)

    # Verify cell summary & Markdown rendering work cleanly on real block output.
    rec12 = gate80.measure_block_axes12(got_p, pair_mask, block_idx=0, chunk_rows=16)
    rec12["axis3"] = a3
    cell_sum = gate80.summarize_cell_anatomy([rec12])
    md = gate80.render_anatomy_report(
        {
            "commit": "test",
            "hostname": "local",
            "gpu_name": "cpu",
            "recycles_map": {"af3": 0},
            "cells": {"af3/2k_30gd": {"recycles": 0, "summary": cell_sum}},
        }
    )
    assert "Axis 1" in md and "Axis 2" in md and "Axis 3" in md and "af3/2k_30gd" in md


# ------------------------------------------------------------------ 5. Multi-Seed Aggregator & Read-Only Staging


def test_multiseed_aggregator_exact_stats_and_markdown() -> None:
    res = gate80.run_check_multiseed_aggregator()
    assert res["passed"], res
    assert res["c1a_cell_seeds_passed"] == 6
    assert res["c1b_cell_seeds_passed"] == 5

    # Verify report rendering includes resolution floor, paired deltas, and per-seed breakdown.
    rows = [
        {
            "model": "af3",
            "case": "2k_30gd",
            "arm": "control_bf16",
            "gate79_arm": "ctrl_bf16",
            "seed": s,
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.980 + 0.004 * s,
            "lddt": 0.920 + 0.002 * s,
            "dockq_status": "ok",
            "dockq_global": 0.840 + 0.005 * s,
            "clashes_top": 10 + s,
            "bond_outliers_top": 0,
            "angle_outliers_top": 0,
        }
        for s in (1, 2, 3)
    ] + [
        {
            "model": "af3",
            "case": "2k_30gd",
            "arm": "c1a_kahan_sublayer",
            "gate79_arm": "c1a_kahan_sublayer",
            "seed": s,
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.979 + 0.004 * s,
            "lddt": 0.919 + 0.002 * s,
            "dockq_status": "ok",
            "dockq_global": 0.838 + 0.005 * s,
            "clashes_top": 11 + s,
            "bond_outliers_top": 0,
            "angle_outliers_top": 1,
        }
        for s in (1, 2, 3)
    ]
    agg = gate80.aggregate_multiseed_l3(rows, seeds=(1, 2, 3))
    c_cell = agg["cells"]["af3/2k_30gd"]
    assert math.isclose(c_cell["control"]["resolution_floor"]["tm_score"]["median"], 0.988, abs_tol=1e-6)
    assert math.isclose(c_cell["control"]["resolution_floor"]["tm_score"]["spread"], 0.008, abs_tol=1e-6)
    assert c_cell["arms"]["c1a_kahan_sublayer"]["within_ctrl_spread"]["tm_score"] is True
    assert c_cell["arms"]["c1a_kahan_sublayer"]["paired_median_pass"] is True
    md = gate80.render_multiseed_report(agg)
    assert "af3/2k_30gd" in md and "c1a_kahan_sublayer" in md and "Per-Seed Breakdown" in md


def test_multiseed_score_never_writes_inside_folds_dir_and_preserves_seed1_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folds_dir = tmp_path / "gate79_root" / "l3_folds"
    out_dir = tmp_path / "gate80_out"

    # Sentinel file inside folds_dir/summary that MUST remain untouched.
    sentinel_dir = folds_dir / "summary"
    sentinel_dir.mkdir(parents=True)
    sentinel_file = sentinel_dir / "benchmark_summary.json"
    sentinel_content = '{"gate79_sentinel": true}\n'
    sentinel_file.write_text(sentinel_content, encoding="utf-8")

    # Populate synthetic records for seeds 1, 2, 3 across ctrl_bf16 (control_bf16) and c1a_kahan_sublayer.
    for arm_dir, g79_arm in (("control_bf16", "ctrl_bf16"), ("c1a_kahan_sublayer", "c1a_kahan_sublayer")):
        for seed in (1, 2, 3):
            cdir = folds_dir / "af3" / arm_dir / "2k_30gd" / f"seed-{seed}"
            cdir.mkdir(parents=True)
            rec = {
                "model": "af3",
                "arm": arm_dir,
                "gate79_arm": g79_arm,
                "gate79_family": "control" if arm_dir == "control_bf16" else "kahan_sublayer",
                "case": "2k_30gd",
                "pdb_id": "30GD",
                "tokens": 2248,
                "seed": seed,
                "status": "fit",
                "coords_finite": True,
                "structures": {"structure_root": str(cdir / "structures" / "2k_30gd"), "top_sample": 0},
            }
            (cdir / "record.json").write_text(json.dumps(rec), encoding="utf-8")
            (cdir / "status.json").write_text(json.dumps({"status": "fit"}), encoding="utf-8")
            if seed == 1:
                (cdir / "score_cache.json").write_text(
                    json.dumps({"schema_version": 1, "cached_seed1_marker": True}), encoding="utf-8"
                )

    def _snapshot(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

    before_snap = _snapshot(folds_dir)

    # Stub score_cells.score_cells_batch to verify staging workspace received copied seed-1 cache and scores cleanly.
    seen_stage_dirs: list[Path] = []

    def _fake_score_batch(tasks, *, score_workers=1, on_complete=None):
        out = {}
        for t in tasks:
            cell_key = tuple(t["cell_key"])
            cdir = Path(t["cell_dir"])
            seen_stage_dirs.append(cdir)
            assert out_dir.resolve() in cdir.resolve().parents
            assert folds_dir.resolve() not in cdir.resolve().parents
            seed = int(cell_key[3])
            if seed == 1:
                assert (cdir / "score_cache.json").is_file()
            is_ctrl = cell_key[1] == "control_bf16"
            acc = {
                "tm_score": (0.985 if is_ctrl else 0.984) + 0.001 * seed,
                "rmsd": 1.1,
                "lddt": (0.930 if is_ctrl else 0.929) + 0.001 * seed,
                "lddt_matched_residues": 2000,
                "lddt_reference_residues": 2000,
                "geometry_status": "ok",
                "clashes_top": 10 + seed,
                "bond_outliers_top": 0,
                "angle_outliers_top": 0,
            }
            out[cell_key] = {"cell_key": cell_key, "acc_info": acc, "cached": (seed == 1), "elapsed_s": 0.0, "warnings": []}
        return out

    monkeypatch.setattr(bench_driver.score_cells, "score_cells_batch", _fake_score_batch)

    args = gate80.build_parser().parse_args(
        [
            "--stage",
            "multiseed-score",
            "--folds-dir",
            str(folds_dir),
            "--prepared-dir",
            str(tmp_path / "nonexistent_prep"),
            "--extra-prepared-dirs",
            "",
            "--models",
            "af3",
            "--cases",
            "2k_30gd",
            "--arms",
            "ctrl_bf16,c1a_kahan_sublayer",
            "--seeds",
            "1,2,3",
            "--out",
            str(out_dir),
        ]
    )
    cases = gate80._discover_cases_for_scoring(
        prepared_dir=args.prepared_dir,
        extra_prepared_dirs=[],
        folds_dir=folds_dir,
        case_names=["2k_30gd"],
        models=["af3"],
        dir_arms=["control_bf16", "c1a_kahan_sublayer"],
        seeds=[1, 2, 3],
    )
    doc = gate80.run_stage_multiseed_score(
        args, ["af3"], cases, ["ctrl_bf16", "c1a_kahan_sublayer"], [1, 2, 3]
    )

    after_snap = _snapshot(folds_dir)
    assert after_snap == before_snap, "folds_dir was modified during multiseed-score!"
    assert sentinel_file.read_text(encoding="utf-8") == sentinel_content
    assert len(seen_stage_dirs) == 6
    assert (out_dir / "gate80_multiseed_summary.json").is_file()
    assert (out_dir / "gate80_multiseed_report.md").is_file()
    assert doc["arm_summaries"]["c1a_kahan_sublayer"]["total_cell_seeds_passed"] == 3
    assert doc["arm_summaries"]["c1a_kahan_sublayer"]["all_cell_seeds_passed"] is True
    # Record paths in output point back to the original folds_dir, not temporary staging.
    assert all(str(folds_dir) in r["record_path"] for r in doc["rows"])

    # Guard: refusing --out pointing to --folds-dir.
    bad_args = gate80.build_parser().parse_args(
        ["--stage", "multiseed-score", "--folds-dir", str(folds_dir), "--out", str(folds_dir)]
    )
    with pytest.raises(ValueError, match="must be separate"):
        gate80.run_stage_multiseed_score(bad_args, ["af3"], cases, ["ctrl_bf16", "c1a_kahan_sublayer"], [1, 2, 3])


# ------------------------------------------------------------------ 6. CLI, Shell Syntax & Boundary Guards


def test_cli_check_and_dry_exit_zero(tmp_path: Path) -> None:
    for stage in ("check", "dry"):
        proc = subprocess.run(
            [sys.executable, str(PROBE_PATH), "--stage", stage, "--device", "cpu", "--out", str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stage={stage} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        doc = json.loads(proc.stdout)
        assert doc["passed"] is True, doc


def test_job_script_syntax_and_clean_boundaries() -> None:
    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT_PATH)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    forbidden_mod = "gate" + "77"
    forbidden_tokens = (
        forbidden_mod,
        "streamfold-" + "note",
        "update-" + "slide",
        "1-experiments/",
    )
    for py_file in (PROBE_PATH, TEST_PATH):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert forbidden_mod not in alias.name, f"forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert forbidden_mod not in mod, f"forbidden import from {mod} in {py_file}"
                for alias in node.names:
                    assert forbidden_mod not in alias.name, f"forbidden import {alias.name} in {py_file}"

    for path in (PROBE_PATH, JOB_SCRIPT_PATH):
        text = path.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"forbidden token {tok!r} found in {path}"
