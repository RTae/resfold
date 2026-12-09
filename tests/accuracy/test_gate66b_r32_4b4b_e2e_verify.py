"""CPU unit tests for Gate 66b (warp-local R_32 4b+4b Q3 and Level-3 E2E verification)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate66b_r32_4b4b_e2e_verify as g66b
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from src.stacks.conventions import TrunkConventions
from tests.accuracy.test_gate66_channel_rotation_z_probe import _make_synthetic_block


def test_gate66b_schedules_and_byte_budgets() -> None:
    assert "r32_int4_i4lo" in g66b.Q3_66B_SCHEDULES
    assert "mxfp8_i4lo_full" in g66b.Q3_66B_SCHEDULES
    assert "mxfp8_i4lo_ro_bypass" in g66b.Q3_66B_SCHEDULES
    assert g66b.L3_66B_ARMS["r32_int4_i4lo"] == (72, 72, 144)
    assert g66b.L3_66B_ARMS["raw_int4_i4lo"] == (72, 72, 144)
    assert g66b.L3_66B_ARMS["int4_i8lo_full"] == (72, 136, 208)
    assert g66b.L3_66B_ARMS["control_bf16"] == (256, 0, 256)


def test_patch_control_bf16_leaves_stack_unmodified() -> None:
    orig = trunk_gpu.pairformer_stack
    counts: dict[str, int] = {}
    with g66b.patch_pairformer_z_quantization("control_bf16", counts):
        assert trunk_gpu.pairformer_stack is orig
    assert trunk_gpu.pairformer_stack is orig


def _synthetic_conventions() -> TrunkConventions:
    return TrunkConventions(
        triangle_attention_fast_variance=False,
        triangle_multiplication_fast_variance=False,
        transition_fast_variance=False,
        single_logits_fast_variance=False,
        single_attention_fast_variance=False,
        msa_attention_fast_variance=False,
        outer_product_mean_fast_variance=False,
        outer_product_mean_normalization="bias_then_divide",
        triangle_mask_mode="where",
        msa_mask_mode="where",
        single_attention_mask_mode="additive",
        bias_from_untransposed=True,
        key_mask_swapped=True,
        skip_last_msa_update=False,
        msa_block_order="opm_first",
        msa_transition_masked=False,
    )


def test_patch_restores_on_exception_and_skips_small_stacks() -> None:
    orig = trunk_gpu.pairformer_stack
    blocks = [_make_synthetic_block(seed=10)]
    pair = torch.randn(8, 8, 128, dtype=torch.bfloat16)
    single = torch.randn(8, 32, dtype=torch.bfloat16)
    pm = torch.ones(8, 8, dtype=torch.bool)
    sm = torch.ones(8, dtype=torch.bool)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=4, trimul_band_rows=8)
    conventions = _synthetic_conventions()
    counts: dict[str, int] = {}
    with pytest.raises(RuntimeError, match="boom"):
        with g66b.patch_pairformer_z_quantization("r32_int4_i4lo", counts, min_blocks=2):
            assert trunk_gpu.pairformer_stack is not orig
            # len(blocks) == 1 < min_blocks == 2 -> bypassed
            out_p, out_s = trunk_gpu.pairformer_stack(
                blocks, pair, single, pm, sm, policy=policy, conventions=conventions
            )
            assert out_p.shape == pair.shape and out_s is not None
            assert counts.get("pf_bypassed_small") == 1
            assert counts.get("pf_blocks", 0) == 0
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig


def test_patch_quantizes_main_trunk_stack_and_preserves_inplace() -> None:
    blocks = [_make_synthetic_block(seed=20 + i) for i in range(2)]
    torch.manual_seed(7)
    pair_ref = torch.randn(8, 8, 128, dtype=torch.bfloat16)
    pair_ref[:, :, 0] *= 15.0
    single_ref = torch.randn(8, 32, dtype=torch.bfloat16)
    pm = torch.ones(8, 8, dtype=torch.bool)
    sm = torch.ones(8, dtype=torch.bool)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=4, trimul_band_rows=8)
    conventions = _synthetic_conventions()

    pair_in = pair_ref.clone()
    counts: dict[str, int] = {}
    with g66b.patch_pairformer_z_quantization("r32_int4_i4lo", counts, min_blocks=2, chunk_rows=4):
        out_p, out_s = trunk_gpu.pairformer_stack(
            blocks, pair_in, single_ref.clone(), pm, sm, policy=policy, conventions=conventions, inplace=True
        )
    assert out_p is pair_in
    assert out_p.isfinite().all() and out_s is not None and out_s.isfinite().all()
    assert counts["pf_calls"] == 1
    assert counts["pf_blocks"] == 2

    # Unpatched BF16 output must stay close to r32_int4_i4lo yet differ slightly from quantization.
    bf16_p, _ = trunk_gpu.pairformer_stack(
        blocks, pair_ref.clone(), single_ref.clone(), pm, sm, policy=policy, conventions=conventions, inplace=False
    )
    rel_err = float((out_p.float() - bf16_p.float()).norm() / bf16_p.float().norm().clamp_min(1e-8))
    assert 0.0 < rel_err < 0.1


def test_gate66b_dry_cli(tmp_path: Path) -> None:
    rc = g66b.main(["--dry", "--out", str(tmp_path), "--device", "cpu", "--backend", "torch"])
    assert rc == 0
    doc = json.loads((tmp_path / "dry_summary.json").read_text(encoding="utf-8"))
    assert doc["gate"] == "gate66b"
    assert doc["passed"] is True
    assert "r32_int4_i4lo" in doc["q3_schedules"]


def test_evaluate_gate66b_verdict_go_and_nogo() -> None:
    def _q3_ok():
        return {
            "models": {
                "af3": {
                    "q3_replay": {
                        "r32_int4_i4lo": {"pair_rel_rmse": 0.072, "single_rel_rmse": 0.016},
                        "raw_int4_i4lo": {"pair_rel_rmse": 0.269, "single_rel_rmse": 0.036},
                        "mxfp8_i4lo_ro_bypass": {"pair_rel_rmse": 0.089, "single_rel_rmse": 0.018},
                    }
                },
                "boltz2": {
                    "q3_replay": {
                        "r32_int4_i4lo": {"pair_rel_rmse": 0.044, "single_rel_rmse": 0.012},
                        "raw_int4_i4lo": {"pair_rel_rmse": 0.141, "single_rel_rmse": 0.039},
                        "mxfp8_i4lo_ro_bypass": {"pair_rel_rmse": 0.051, "single_rel_rmse": 0.041},
                    }
                },
            }
        }

    def _row(m: str, arm: str, tm: float, lddt: float, clashes: int, bonds: int):
        return {
            "model": m,
            "arm": arm,
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": tm,
            "lddt": lddt,
            "clashes_top": clashes,
            "bond_outliers_top": bonds,
        }

    summary_go = {
        "rows": [
            _row("af3", "control_bf16", 0.990, 0.935, 8, 0),
            _row("af3", "int4_i8lo_full", 0.989, 0.935, 9, 0),
            _row("af3", "r32_int4_i4lo", 0.988, 0.934, 10, 0),
            _row("af3", "raw_int4_i4lo", 0.960, 0.910, 20, 4),
            _row("boltz2", "control_bf16", 0.691, 0.884, 69, 3),
            _row("boltz2", "int4_i8lo_full", 0.692, 0.890, 61, 3),
            _row("boltz2", "r32_int4_i4lo", 0.691, 0.888, 65, 4),
            _row("boltz2", "raw_int4_i4lo", 0.680, 0.870, 90, 12),
        ]
    }
    v_go = g66b.evaluate_gate66b_verdict(summary_go, _q3_ok())
    assert v_go["go"] is True and v_go["verdict"] == "GO"

    # Bond outlier regression must trigger NO-GO.
    summary_bad_geom = {
        "rows": [
            (r if not (r["model"] == "boltz2" and r["arm"] == "r32_int4_i4lo") else {**r, "bond_outliers_top": 25})
            for r in summary_go["rows"]
        ]
    }
    v_bad_geom = g66b.evaluate_gate66b_verdict(summary_bad_geom, _q3_ok())
    assert v_bad_geom["go"] is False and v_bad_geom["verdict"] == "NO-GO"
    assert v_bad_geom["models"]["boltz2"]["l3"]["geom_ok"] is False

    # TM-score regression must trigger NO-GO.
    summary_bad_tm = {
        "rows": [
            (r if not (r["model"] == "af3" and r["arm"] == "r32_int4_i4lo") else {**r, "tm_score": 0.920})
            for r in summary_go["rows"]
        ]
    }
    v_bad_tm = g66b.evaluate_gate66b_verdict(summary_bad_tm, _q3_ok())
    assert v_bad_tm["go"] is False and v_bad_tm["verdict"] == "NO-GO"
    assert v_bad_tm["models"]["af3"]["l3"]["tm_ok"] is False

    # Q3 regression vs mxfp8_i4lo_ro_bypass must trigger NO-GO.
    q3_bad = _q3_ok()
    q3_bad["models"]["af3"]["q3_replay"]["r32_int4_i4lo"]["pair_rel_rmse"] = 0.200
    v_bad_q3 = g66b.evaluate_gate66b_verdict(summary_go, q3_bad)
    assert v_bad_q3["go"] is False and v_bad_q3["verdict"] == "NO-GO"
    assert v_bad_q3["models"]["af3"]["q3"]["pass"] is False
