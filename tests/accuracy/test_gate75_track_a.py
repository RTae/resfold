"""CPU unit tests for Gate 75 Phase 1 Track A (multi-seed 2k_30gd sharding & 4k_10fd floor-backed scoring)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from benchmarks.accuracy import gate74_precision_grouped_nvfp4_gate as g74

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate75_track_a_job.sh"


def _make_row(
    *,
    model: str,
    case: str,
    arm: str,
    seed: int,
    tm: float,
    lddt: float,
    dockq: float | None = 0.72,
    clashes: int = 12,
    bonds: int = 0,
    angles: int = 2,
    status: str = "fit",
    coords_finite: bool = True,
    geometry_status: str = "ok",
    top_sample_index: int | None = 0,
    gpu_name: str = "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    use_top_keys: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": model,
        "case": case,
        "arm": arm,
        "seed": seed,
        "status": status,
        "coords_finite": coords_finite,
        "geometry_status": geometry_status,
        "clashes_top": clashes,
        "bond_outliers_top": bonds,
        "angle_outliers_top": angles,
        "gpu_name": gpu_name,
    }
    if use_top_keys:
        row["tm_score_top"] = tm
        row["lddt_top"] = lddt
        row["dockq_top"] = dockq
    else:
        row["tm_score"] = tm
        row["lddt"] = lddt
        row["dockq_global"] = dockq
        row["dockq_status"] = "ok" if dockq is not None else "not_requested"
    if top_sample_index is not None:
        row["top_sample_index"] = top_sample_index
    return row


def _build_realistic_a1_rows(*, include_dockq: bool = True) -> list[dict[str, Any]]:
    """Build realistic 32-fold Stage A1 dataset (AF3 hinge spread + Boltz-2 clash spread)."""
    rows: list[dict[str, Any]] = []
    # AF3 control: 1 hinge seed (seed 1 = 0.8542) + 4 native seeds (0.9905..0.9918)
    af3_ctrl_tm = {1: 0.8542, 2: 0.9905, 3: 0.9912, 4: 0.9914, 5: 0.9918}
    af3_ctrl_lddt = {1: 0.910, 2: 0.945, 3: 0.948, 4: 0.950, 5: 0.952}
    af3_ctrl_dq = {1: 0.620, 2: 0.840, 3: 0.845, 4: 0.850, 5: 0.855}
    af3_ctrl_cl = {1: 18, 2: 20, 3: 19, 4: 22, 5: 21}

    b2_ctrl_tm = {1: 0.985, 2: 0.988, 3: 0.986, 4: 0.990, 5: 0.982}
    b2_ctrl_lddt = {1: 0.930, 2: 0.935, 3: 0.932, 4: 0.940, 5: 0.928}
    b2_ctrl_dq = {1: 0.810, 2: 0.820, 3: 0.815, 4: 0.825, 5: 0.805}
    b2_ctrl_cl = {1: 67, 2: 61, 3: 70, 4: 74, 5: 65}

    for s in (1, 2, 3, 4, 5):
        rows.append(
            _make_row(
                model="af3", case="2k_30gd", arm="control_bf16", seed=s,
                tm=af3_ctrl_tm[s], lddt=af3_ctrl_lddt[s], dockq=af3_ctrl_dq[s] if include_dockq else None,
                clashes=af3_ctrl_cl[s], bonds=0, angles=2, top_sample_index=(s % 5),
            )
        )
        rows.append(
            _make_row(
                model="af3", case="2k_30gd", arm="recycle_prog_nvfp4_de0_i4c1", seed=s,
                tm=0.9910 + 0.0001 * s, lddt=0.949, dockq=0.846 if include_dockq else None,
                clashes=af3_ctrl_cl[s] + 2, bonds=0, angles=3, top_sample_index=(s + 1) % 5,
            )
        )
        rows.append(
            _make_row(
                model="af3", case="2k_30gd", arm="pg_nvfp4_unified_de0_i4c1", seed=s,
                tm=0.9906 + 0.0002 * s, lddt=0.947, dockq=0.842 if include_dockq else None,
                clashes=af3_ctrl_cl[s] + 4, bonds=1, angles=4, top_sample_index=(s + 2) % 5,
            )
        )

        rows.append(
            _make_row(
                model="boltz2", case="2k_30gd", arm="control_bf16", seed=s,
                tm=b2_ctrl_tm[s], lddt=b2_ctrl_lddt[s], dockq=b2_ctrl_dq[s] if include_dockq else None,
                clashes=b2_ctrl_cl[s], bonds=1, angles=3, top_sample_index=(s % 5),
            )
        )
        rows.append(
            _make_row(
                model="boltz2", case="2k_30gd", arm="recycle_prog_nvfp4_de0_i4c1", seed=s,
                tm=b2_ctrl_tm[s] - 0.001, lddt=b2_ctrl_lddt[s] - 0.002,
                dockq=(b2_ctrl_dq[s] - 0.003) if include_dockq else None,
                clashes=b2_ctrl_cl[s] + 3, bonds=1, angles=4, top_sample_index=0,
            )
        )
        # Allow exactly 1/5 clash miss on Boltz-2 for pg_nvfp4 (seed 2: cap = 61*1.25+10 = 86.25 -> 90 misses once)
        pg_b2_cl = 90 if s == 2 else (b2_ctrl_cl[s] + 5)
        rows.append(
            _make_row(
                model="boltz2", case="2k_30gd", arm="pg_nvfp4_unified_de0_i4c1", seed=s,
                tm=b2_ctrl_tm[s] - 0.002, lddt=b2_ctrl_lddt[s] - 0.003,
                dockq=(b2_ctrl_dq[s] - 0.004) if include_dockq else None,
                clashes=pg_b2_cl, bonds=2, angles=5, top_sample_index=1,
            )
        )

    # Mandatory positive controls on seed = 1 (both collapse)
    rows.append(
        _make_row(
            model="af3", case="2k_30gd", arm="pos_ctrl_z_4b0b_sublayer", seed=1,
            tm=0.14, lddt=0.21, dockq=0.04 if include_dockq else None,
            clashes=520, bonds=140, angles=210, top_sample_index=0,
        )
    )
    rows.append(
        _make_row(
            model="boltz2", case="2k_30gd", arm="pos_ctrl_z_4b0b_sublayer", seed=1,
            tm=0.16, lddt=0.22, dockq=0.05 if include_dockq else None,
            clashes=480, bonds=125, angles=195, top_sample_index=0,
        )
    )
    return rows


# ------------------------------------------------------------------ 1. Shard Partition Tests


def test_stage_a1_shard_partition_32_disjoint_folds() -> None:
    assert "pg_nvfp4_unified_tiered_z" not in g74.GATE75_ACTIVE_T2_ARMS
    assert len(g74.GATE75_ACTIVE_T2_ARMS) == 4

    s12 = g74.build_t2_fold_schedule(
        ("af3", "boltz2"), g74.GATE75_ACTIVE_T2_ARMS, "2k_30gd", (1, 2), pos_ctrl_seeds=(1,)
    )
    s34 = g74.build_t2_fold_schedule(
        ("af3", "boltz2"), g74.GATE75_ACTIVE_T2_ARMS, "2k_30gd", (3, 4), pos_ctrl_seeds=(1,)
    )
    s34_explicit = g74.build_t2_fold_schedule(
        ("af3", "boltz2"),
        ("control_bf16", "recycle_prog_nvfp4_de0_i4c1", "pg_nvfp4_unified_de0_i4c1"),
        "2k_30gd",
        (3, 4),
    )
    s5 = g74.build_t2_fold_schedule(
        ("af3", "boltz2"), g74.GATE75_ACTIVE_T2_ARMS, "2k_30gd", (5,), pos_ctrl_seeds=(1,)
    )

    assert len(s12) == 14
    assert len(s34) == 12
    assert s34 == s34_explicit
    assert len(s5) == 6

    combined = s12 + s34 + s5
    assert len(combined) == 32
    assert len(set(combined)) == 32  # zero duplicates, strictly disjoint shards
    assert all(arm != "pg_nvfp4_unified_tiered_z" for _, arm, _, _ in combined)

    pos_folds = [f for f in combined if f[1] == "pos_ctrl_z_4b0b_sublayer"]
    assert sorted(pos_folds) == [
        ("af3", "pos_ctrl_z_4b0b_sublayer", "2k_30gd", 1),
        ("boltz2", "pos_ctrl_z_4b0b_sublayer", "2k_30gd", 1),
    ]


# ------------------------------------------------------------------ 2. CLI, Backwards Compat & Sharded Execution


def test_cli_defaults_and_seed_arm_validation(tmp_path: Path) -> None:
    parser = g74.build_parser()
    args = parser.parse_args(["--out", str(tmp_path)])
    assert args.seed == 1
    assert args.seeds is None
    assert args.arms is None
    assert args.pos_ctrl_seeds is None
    assert args.no_score is False
    assert args.floor_json is None
    assert args.gate75_stage == "auto"

    assert g74.parse_seed_list(args.seeds, args.seed) == (1,)
    assert g74.parse_t2_arms(args.arms) == g74.T2_ARMS
    assert g74.parse_seed_list("3, 1, 2", 1) == (3, 1, 2)
    assert g74.parse_t2_arms("control_bf16,recycle_prog_nvfp4_de0_i4c1") == (
        "control_bf16",
        "recycle_prog_nvfp4_de0_i4c1",
    )

    for bad_arm in ("", "unknown_arm", "control_bf16,", "control_bf16,control_bf16"):
        with pytest.raises(ValueError):
            g74.parse_t2_arms(bad_arm)

    for bad_seeds in ("", "0", "-2", "1,,2", "1,2,1", "abc"):
        with pytest.raises(ValueError):
            g74.parse_seed_list(bad_seeds, 1)


def test_run_stage_t2_no_score_and_shard_merge_no_clobber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_case = SimpleNamespace(
        name="2k_30gd", pdb_id="30gd", tokens=2248, fold_input=None, reference_cif=None, batch_for=lambda _: None
    )
    monkeypatch.setattr(g74.bench_driver, "discover_cases", lambda **_: [fake_case])

    seen_calls: list[tuple[str, str, str, int, Path]] = []

    def _fake_cell(
        args: Any, model_name: str, arm: g74.Gate74T2Arm, case: Any, wl: dict[str, int], cell_dir: Path, seed: int | None = None
    ) -> dict[str, Any]:
        eff_seed = int(args.seed if seed is None else seed)
        assert arm.seed == eff_seed
        seen_calls.append((model_name, arm.name, case.name, eff_seed, cell_dir))
        return {"status": "fit", "seed": eff_seed}

    score_called = {"count": 0}

    def _forbid_score(_args: Any) -> dict[str, Any]:
        score_called["count"] += 1
        raise AssertionError("scoring must not run when --no-score or --stage t2 is set")

    monkeypatch.setattr(g74, "_run_t2_cell_subprocess", _fake_cell)
    monkeypatch.setattr(g74, "run_stage_score", _forbid_score)

    active_csv = ",".join(g74.GATE75_ACTIVE_T2_ARMS)
    parser = g74.build_parser()

    # Shard 1: --stage l3 --no-score (must skip scoring and run 14 folds)
    a12 = parser.parse_args([
        "--stage", "l3", "--no-score", "--resume", "--device", "cpu", "--backend", "torch",
        "--cases", "2k_30gd", "--models", "af3,boltz2", "--seeds", "1,2",
        "--arms", active_csv, "--pos-ctrl-seeds", "1", "--out", str(tmp_path),
    ])
    res12 = g74.run_stage_t2(a12, run_score=True)
    assert score_called["count"] == 0
    assert len(seen_calls) == 14
    assert len(res12["t2_statuses"]) == 14

    # Shard 2: --stage t2 seeds 3,4 (12 folds, merges without clobbering shard 1)
    a34 = parser.parse_args([
        "--stage", "t2", "--resume", "--device", "cpu", "--backend", "torch",
        "--cases", "2k_30gd", "--models", "af3,boltz2", "--seeds", "3,4",
        "--arms", active_csv, "--pos-ctrl-seeds", "1", "--out", str(tmp_path),
    ])
    res34 = g74.run_stage_t2(a34, run_score=False)
    assert len(seen_calls) == 26
    assert len(res34["t2_statuses"]) == 26

    # Shard 3: --stage t2 seed 5 (6 folds, total 32 disjoint keys in gate74_t2.json)
    a5 = parser.parse_args([
        "--stage", "t2", "--resume", "--device", "cpu", "--backend", "torch",
        "--cases", "2k_30gd", "--models", "af3,boltz2", "--seeds", "5",
        "--arms", active_csv, "--pos-ctrl-seeds", "1", "--out", str(tmp_path),
    ])
    res5 = g74.run_stage_t2(a5, run_score=False)
    assert score_called["count"] == 0
    assert len(seen_calls) == 32
    assert len(res5["t2_statuses"]) == 32
    assert len(list(tmp_path.glob("gate74_t2_shard_*.json"))) == 3
    merged_disk = json.loads((tmp_path / "gate74_t2.json").read_text(encoding="utf-8"))
    assert len(merged_disk["t2_statuses"]) == 32
    assert merged_disk["seeds"] == [1, 2, 3, 4, 5]


def test_batch_valid_and_padded_tokens_af3_and_boltz2() -> None:
    af3_mask = torch.zeros(2560, dtype=torch.float32)
    af3_mask[:2248] = 1.0
    assert g74._batch_valid_and_padded_tokens("af3", {"seq_mask": af3_mask}) == (2248, 2560)

    b2_mask = torch.zeros((1, 4096), dtype=torch.float32)
    b2_mask[:, :3802] = 1.0
    assert g74._batch_valid_and_padded_tokens("boltz2", {"token_pad_mask": b2_mask}) == (3802, 4096)


# ------------------------------------------------------------------ 3. Stage A1 Multi-Seed Floor & Verdict Tests


def test_stage_a1_multiseed_go_af3_hinge_and_boltz2_clashes() -> None:
    rows = _build_realistic_a1_rows(include_dockq=True)
    v = g74.evaluate_gate75_a1_multiseed_verdict(rows)

    assert v["gate"] == "gate75_a1"
    assert v["margin_origin"] == "measured_multiseed_floor"
    assert v["verdict"] == "GO"
    assert v["go"] is True
    assert v["control_geometry_ok"] is True
    assert v["positive_control_present"] is True
    assert v["positive_control_guard_ok"] is True
    assert v["any_candidate_all_pass"] is True
    assert v["stage_a2_eligible_arms"] == ["recycle_prog_nvfp4_de0_i4c1", "pg_nvfp4_unified_de0_i4c1"]

    # Check exact AF3 hinge control floor stats (median=0.9912, q25=0.9905, q75=0.9914, iqr=0.0009, spread=0.1376)
    af3_tm = v["control_floors"]["af3"]["tm_score_top"]
    assert af3_tm["n_seeds"] == 5
    assert af3_tm["median"] == pytest.approx(0.9912, abs=1e-6)
    assert af3_tm["iqr"] == pytest.approx(0.0009, abs=1e-6)
    assert af3_tm["spread"] == pytest.approx(0.9918 - 0.8542, abs=1e-6)
    assert af3_tm["half_spread"] == pytest.approx((0.9918 - 0.8542) / 2.0, abs=1e-6)
    assert v["control_floors"]["af3"]["top_sample_index_by_seed"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 0}

    # Check unresolved flag, paired per-seed delta on seed 1 (hinge jump), and top_sample_index_by_seed
    af3_rp = v["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]
    assert af3_rp["model_pass"] is True
    assert af3_rp["all_models_pass"] is True
    assert af3_rp["stage_a2_eligible"] is True
    assert af3_rp["accuracy_checks"]["tm_score_top"]["unresolved_within_control_spread"] is True
    assert af3_rp["paired_deltas"]["tm_score_top"]["values_by_seed"]["1"] == pytest.approx(0.9911 - 0.8542, abs=1e-5)
    assert af3_rp["paired_deltas"]["tm_score_top"]["max_abs_delta_seed"] == 1
    assert af3_rp["top_sample_index_by_seed"] == {"1": 2, "2": 3, "3": 4, "4": 0, "5": 1}

    # Boltz-2 pg_nvfp4 had exactly 1/5 clash miss -> still clears <= 1/5 bar
    b2_pg = v["per_model"]["boltz2"]["candidates"]["pg_nvfp4_unified_de0_i4c1"]
    assert b2_pg["geometry_checks"]["clash_misses"] == 1
    assert b2_pg["geometry_checks"]["clash_miss_seeds"] == [2]
    assert b2_pg["geometry_checks"]["clash_cap_pass"] is True
    assert b2_pg["model_pass"] is True

    # Monomer target (dockq=None across all rows) skips DockQ gracefully without crashing
    rows_monomer = _build_realistic_a1_rows(include_dockq=False)
    v_mono = g74.evaluate_gate75_a1_multiseed_verdict(rows_monomer)
    assert v_mono["verdict"] == "GO"
    assert v_mono["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]["accuracy_checks"]["dockq_top"][
        "applicable"
    ] is False


def test_stage_a1_decision_69a_partial_pass_drops_failed_arm() -> None:
    rows = _build_realistic_a1_rows()
    # Cause 2/5 clash misses on Boltz-2 for pg_nvfp4_unified_de0_i4c1 (seeds 2 and 3)
    for r in rows:
        if r["model"] == "boltz2" and r["arm"] == "pg_nvfp4_unified_de0_i4c1" and r["seed"] in (2, 3):
            r["clashes_top"] = 120
    v = g74.evaluate_gate75_a1_multiseed_verdict(rows)
    assert v["verdict"] == "GO"
    assert v["go"] is True
    assert v["candidate_all_pass"] == {
        "recycle_prog_nvfp4_de0_i4c1": True,
        "pg_nvfp4_unified_de0_i4c1": False,
    }
    assert v["stage_a2_eligible_arms"] == ["recycle_prog_nvfp4_de0_i4c1"]
    b2_pg = v["per_model"]["boltz2"]["candidates"]["pg_nvfp4_unified_de0_i4c1"]
    assert b2_pg["geometry_checks"]["clash_misses"] == 2
    assert b2_pg["geometry_checks"]["clash_cap_pass"] is False
    assert b2_pg["stage_a2_eligible"] is False


def test_stage_a1_bond_cap_failure_fails_arm_immediately() -> None:
    rows = _build_realistic_a1_rows()
    # Single bond-cap violation on AF3 seed 4 (ctrl=0, cap=5, cand=6) must fail arm immediately
    for r in rows:
        if r["model"] == "af3" and r["arm"] == "recycle_prog_nvfp4_de0_i4c1" and r["seed"] == 4:
            r["bond_outliers_top"] = 6
    v = g74.evaluate_gate75_a1_multiseed_verdict(rows)
    assert v["candidate_all_pass"]["recycle_prog_nvfp4_de0_i4c1"] is False
    assert v["candidate_all_pass"]["pg_nvfp4_unified_de0_i4c1"] is True
    assert v["stage_a2_eligible_arms"] == ["pg_nvfp4_unified_de0_i4c1"]
    af3_rp = v["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]
    assert af3_rp["geometry_checks"]["bond_misses"] == 1
    assert af3_rp["geometry_checks"]["bond_cap_pass"] is False


def test_stage_a1_control_geometry_failure_forces_nogo() -> None:
    rows = _build_realistic_a1_rows()
    for r in rows:
        if r["model"] == "boltz2" and r["arm"] == "control_bf16" and r["seed"] == 5:
            r["geometry_status"] = "error"
    v = g74.evaluate_gate75_a1_multiseed_verdict(rows)
    assert v["control_geometry_ok"] is False
    assert v["verdict"] == "NO-GO"
    assert v["go"] is False


@pytest.mark.parametrize("surviving_model", ["af3", "boltz2"])
def test_stage_a1_positive_control_survival_forces_nogo(surviving_model: str) -> None:
    rows = _build_realistic_a1_rows()
    ctrl_s1 = next(r for r in rows if r["model"] == surviving_model and r["arm"] == "control_bf16" and r["seed"] == 1)
    for r in rows:
        if r["model"] == surviving_model and r["arm"] == "pos_ctrl_z_4b0b_sublayer" and r["seed"] == 1:
            r["tm_score"] = ctrl_s1["tm_score"]
            r["lddt"] = ctrl_s1["lddt"]
            r["dockq_global"] = ctrl_s1["dockq_global"]
            r["clashes_top"] = ctrl_s1["clashes_top"]
            r["bond_outliers_top"] = ctrl_s1["bond_outliers_top"]
            r["angle_outliers_top"] = ctrl_s1["angle_outliers_top"]
    v = g74.evaluate_gate75_a1_multiseed_verdict(rows)
    assert v["positive_control_present"] is True
    assert v["positive_control_guard_ok"] is False
    assert v["verdict"] == "NO-GO"
    assert v["go"] is False


def test_stage_a1_median_tm_drop_outside_control_spread_fails_arm() -> None:
    rows = _build_realistic_a1_rows()
    # Boltz-2 control TM values are [0.982..0.990] -> median 0.986, spread 0.008.
    # Dropping recycle_prog median to 0.970 (drop = 0.016 > 0.008) must fail.
    for r in rows:
        if r["model"] == "boltz2" and r["arm"] == "recycle_prog_nvfp4_de0_i4c1":
            r["tm_score"] = 0.970
    v = g74.evaluate_gate75_a1_multiseed_verdict(rows)
    assert v["candidate_all_pass"]["recycle_prog_nvfp4_de0_i4c1"] is False
    b2_rp = v["per_model"]["boltz2"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]
    assert b2_rp["accuracy_checks"]["tm_score_top"]["pass"] is False
    assert b2_rp["accuracy_checks"]["tm_score_top"]["unresolved_within_control_spread"] is False


def test_stage_a1_rejects_mixed_gpus_and_missing_seed() -> None:
    rows_mixed = _build_realistic_a1_rows()
    rows_mixed[0]["gpu_name"] = "NVIDIA H100 PCIe"
    v_mixed = g74.evaluate_gate75_a1_multiseed_verdict(rows_mixed)
    assert v_mixed["gpu_homogeneous"] is False
    assert v_mixed["verdict"] == "NO-GO"

    rows_partial = [
        r for r in _build_realistic_a1_rows()
        if not (r["model"] == "af3" and r["arm"] == "control_bf16" and r["seed"] == 5)
    ]
    v_partial = g74.evaluate_gate75_a1_multiseed_verdict(rows_partial)
    assert v_partial["control_geometry_ok"] is False
    assert v_partial["verdict"] == "NO-GO"


# ------------------------------------------------------------------ 4. Stage A2 Floor-Backed Verdict & Score Flow


def _build_a2_rows_4k() -> list[dict[str, Any]]:
    return [
        _make_row(model="af3", case="4k_10fd", arm="control_bf16", seed=1, tm=0.920, lddt=0.910, dockq=0.780, clashes=83, bonds=2, angles=12, use_top_keys=True),
        _make_row(model="af3", case="4k_10fd", arm="recycle_prog_nvfp4_de0_i4c1", seed=1, tm=0.925, lddt=0.905, dockq=0.770, clashes=76, bonds=2, angles=14, use_top_keys=True),
        _make_row(model="af3", case="4k_10fd", arm="pg_nvfp4_unified_de0_i4c1", seed=1, tm=0.910, lddt=0.900, dockq=0.765, clashes=80, bonds=3, angles=15, use_top_keys=True),
        _make_row(model="af3", case="4k_10fd", arm="pos_ctrl_z_4b0b_sublayer", seed=1, tm=0.120, lddt=0.180, dockq=0.020, clashes=900, bonds=250, angles=400, use_top_keys=True),
        _make_row(model="boltz2", case="4k_10fd", arm="control_bf16", seed=1, tm=0.900, lddt=0.895, dockq=0.750, clashes=90, bonds=3, angles=11, use_top_keys=True),
        _make_row(model="boltz2", case="4k_10fd", arm="recycle_prog_nvfp4_de0_i4c1", seed=1, tm=0.896, lddt=0.890, dockq=0.742, clashes=95, bonds=4, angles=15, use_top_keys=True),
        _make_row(model="boltz2", case="4k_10fd", arm="pg_nvfp4_unified_de0_i4c1", seed=1, tm=0.895, lddt=0.888, dockq=0.740, clashes=100, bonds=5, angles=16, use_top_keys=True),
        _make_row(model="boltz2", case="4k_10fd", arm="pos_ctrl_z_4b0b_sublayer", seed=1, tm=0.150, lddt=0.200, dockq=0.030, clashes=850, bonds=210, angles=380, use_top_keys=True),
    ]


def test_stage_a2_verdict_against_stage_a1_measured_floor() -> None:
    a1_floor = g74.evaluate_gate75_a1_multiseed_verdict(_build_realistic_a1_rows())
    assert a1_floor["verdict"] == "GO"

    # Both candidates pass against Stage A1's measured spreads (Boltz-2 TM spread = 0.008)
    a2_ok = g74.evaluate_gate75_a2_verdict(_build_a2_rows_4k(), a1_floor, floor_source="a1_summary.json")
    assert a2_ok["gate"] == "gate75_a2"
    assert a2_ok["margin_origin"] == "measured_multiseed_floor"
    assert a2_ok["floor_source"] == "a1_summary.json"
    assert a2_ok["floor_valid"] is True
    assert a2_ok["verdict"] == "GO"
    assert a2_ok["go"] is True
    assert a2_ok["candidate_all_pass"] == {
        "recycle_prog_nvfp4_de0_i4c1": True,
        "pg_nvfp4_unified_de0_i4c1": True,
    }

    # Drop pg_nvfp4 Boltz-2 TM by 0.020 (> Stage A1 Boltz-2 spread 0.008) -> fails pg_nvfp4 only
    rows_drop = _build_a2_rows_4k()
    for r in rows_drop:
        if r["model"] == "boltz2" and r["arm"] == "pg_nvfp4_unified_de0_i4c1":
            r["tm_score_top"] = 0.880
    a2_drop = g74.evaluate_gate75_a2_verdict(rows_drop, a1_floor)
    assert a2_drop["verdict"] == "GO"
    assert a2_drop["candidate_all_pass"]["recycle_prog_nvfp4_de0_i4c1"] is True
    assert a2_drop["candidate_all_pass"]["pg_nvfp4_unified_de0_i4c1"] is False

    # Surviving pos_ctrl forces NO-GO
    rows_bad_pos = _build_a2_rows_4k()
    for r in rows_bad_pos:
        if r["model"] == "af3" and r["arm"] == "pos_ctrl_z_4b0b_sublayer":
            r["tm_score_top"] = 0.920
            r["lddt_top"] = 0.910
            r["dockq_top"] = 0.780
            r["clashes_top"] = 83
            r["bond_outliers_top"] = 2
            r["angle_outliers_top"] = 12
    a2_bad_pos = g74.evaluate_gate75_a2_verdict(rows_bad_pos, a1_floor)
    assert a2_bad_pos["positive_control_guard_ok"] is False
    assert a2_bad_pos["verdict"] == "NO-GO"
    assert a2_bad_pos["go"] is False

    # Control DockQ error in Stage A2 must NOT silently pass as non-applicable monomer
    rows_dq_err = _build_a2_rows_4k()
    for r in rows_dq_err:
        if r["model"] == "af3" and r["arm"] == "control_bf16":
            r["dockq_top"] = None
            r["dockq_status"] = "error"
    a2_dq_err = g74.evaluate_gate75_a2_verdict(rows_dq_err, a1_floor)
    assert a2_dq_err["verdict"] == "NO-GO"
    assert a2_dq_err["go"] is False
    assert a2_dq_err["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]["accuracy_checks"]["dockq_top"]["applicable"] is True
    assert a2_dq_err["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]["accuracy_checks"]["dockq_top"]["pass"] is False


def test_stage_a1_dockq_error_fails_while_monomer_no_interface_passes() -> None:
    # Control dockq_status == "error" across all 5 seeds must fail (never silently pass as monomer)
    rows_err = _build_realistic_a1_rows()
    for r in rows_err:
        if r["model"] == "af3" and r["arm"] == "control_bf16":
            r["dockq_global"] = None
            r["dockq_status"] = "error"
    v_err = g74.evaluate_gate75_a1_multiseed_verdict(rows_err)
    assert v_err["verdict"] == "NO-GO"
    assert v_err["go"] is False
    af3_rp = v_err["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]
    assert af3_rp["accuracy_checks"]["dockq_top"]["applicable"] is True
    assert af3_rp["accuracy_checks"]["dockq_top"]["pass"] is False

    # Genuine monomer (dockq_status == "no_interface", dockq_global == None) stays non-applicable and passes
    rows_mono = _build_realistic_a1_rows()
    for r in rows_mono:
        if r["model"] == "af3":
            r["dockq_global"] = None
            r["dockq_status"] = "no_interface"
    v_mono = g74.evaluate_gate75_a1_multiseed_verdict(rows_mono)
    assert v_mono["verdict"] == "GO"
    assert v_mono["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]["accuracy_checks"]["dockq_top"]["applicable"] is False
    assert v_mono["per_model"]["af3"]["candidates"]["recycle_prog_nvfp4_de0_i4c1"]["accuracy_checks"]["dockq_top"]["pass"] is True


def test_run_stage_score_a1_a2_and_legacy_gate74(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a1_dir = tmp_path / "a1"
    a2_dir = tmp_path / "a2"
    g74_dir = tmp_path / "g74"
    for d in (a1_dir, a2_dir, g74_dir):
        d.mkdir(parents=True, exist_ok=True)

    a1_rows = _build_realistic_a1_rows()
    # Add a stray unscheduled pos_ctrl seed 2 row to confirm schedule filtering drops it cleanly
    a1_rows_with_stray = list(a1_rows) + [
        _make_row(model="af3", case="2k_30gd", arm="pos_ctrl_z_4b0b_sublayer", seed=2, tm=0.99, lddt=0.95, clashes=10)
    ]
    a2_rows = _build_a2_rows_4k()
    g74_rows = [
        _make_row(model="af3", case="2k_30gd", arm="control_bf16", seed=1, tm=0.90, lddt=0.90, dockq=0.70, clashes=10, bonds=0, angles=1),
        _make_row(model="af3", case="2k_30gd", arm="pg_nvfp4_unified_de0_i4c1", seed=1, tm=0.896, lddt=0.895, dockq=0.695, clashes=12, bonds=0, angles=1),
        _make_row(model="af3", case="2k_30gd", arm="pg_nvfp4_unified_tiered_z", seed=1, tm=0.898, lddt=0.898, dockq=0.698, clashes=11, bonds=0, angles=1),
        _make_row(model="af3", case="2k_30gd", arm="recycle_prog_nvfp4_de0_i4c1", seed=1, tm=0.897, lddt=0.896, dockq=0.696, clashes=11, bonds=0, angles=1),
        _make_row(model="af3", case="2k_30gd", arm="pos_ctrl_z_4b0b_sublayer", seed=1, tm=0.14, lddt=0.20, dockq=0.05, clashes=500, bonds=120, angles=200),
    ]

    monkeypatch.setattr(
        g74.bench_driver,
        "discover_cases",
        lambda **kw: [SimpleNamespace(name=kw["cases_filter"][0], pdb_id=None, tokens=2248)],
    )
    monkeypatch.setattr(g74.gate70, "augment_rows_with_records_and_dockq", lambda rows, **_: list(rows))

    active_rows = {"rows": a1_rows_with_stray}
    monkeypatch.setattr(g74.bench_driver, "_score_and_aggregate", lambda **_: {"rows": active_rows["rows"]})

    parser = g74.build_parser()
    active_csv = ",".join(g74.GATE75_ACTIVE_T2_ARMS)

    # 1) Stage A1 scoring
    args_a1 = parser.parse_args([
        "--stage", "score", "--cases", "2k_30gd", "--models", "af3,boltz2",
        "--seeds", "1,2,3,4,5", "--arms", active_csv, "--pos-ctrl-seeds", "1",
        "--device", "cpu", "--out", str(a1_dir),
    ])
    doc_a1 = g74.run_stage_score(args_a1)
    assert doc_a1["verdict"] == "GO"
    assert doc_a1["scored_folds"] == 32  # stray unscheduled seed-2 pos_ctrl was filtered out
    assert doc_a1["missing_scheduled_folds"] == []
    a1_summary_path = a1_dir / "gate75_a1_multiseed_summary.json"
    assert a1_summary_path.is_file()
    assert (a1_dir / "gate75_a1_verdict.json").is_file()

    # 2) Stage A2 scoring backed by Stage A1 summary JSON
    active_rows["rows"] = a2_rows
    args_a2 = parser.parse_args([
        "--stage", "score", "--cases", "4k_10fd", "--models", "af3,boltz2",
        "--seeds", "1", "--arms", active_csv, "--pos-ctrl-seeds", "1",
        "--floor-json", str(a1_summary_path), "--device", "cpu", "--out", str(a2_dir),
    ])
    doc_a2 = g74.run_stage_score(args_a2)
    assert doc_a2["verdict"] == "GO"
    assert doc_a2["margin_origin"] == "measured_multiseed_floor"
    assert (a2_dir / "gate75_a2_summary.json").is_file()
    assert (a2_dir / "gate75_a2_verdict.json").is_file()

    # 3) Legacy Gate 74 single-seed scoring remains untouched
    active_rows["rows"] = g74_rows
    args_g74 = parser.parse_args([
        "--stage", "score", "--cases", "2k_30gd", "--models", "af3",
        "--seed", "1", "--device", "cpu", "--out", str(g74_dir),
    ])
    doc_g74 = g74.run_stage_score(args_g74)
    assert doc_g74["t2_verdict"]["verdict"] == "GO"
    assert doc_g74["t2_verdict"]["margin_origin"] == "gate_chosen_not_measured_floor"
    assert (g74_dir / "gate74_t2_verdict.json").is_file()
    assert (g74_dir / "gate74_t2.json").is_file()


# ------------------------------------------------------------------ 5. Job Wrapper Syntax & Separator Parsing


def test_gate75_track_a_job_sh_syntax_and_separator_parsing(tmp_path: Path) -> None:
    syntax = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    parser = g74.build_parser()

    # a1_shard: converts '+' and ':' to ',' and passes valid CLI flags to gate74 parser
    env_a1 = {
        **os.environ,
        "G75_DRY_RUN": "1",
        "G75_STAGE": "a1_shard",
        "G75_CASES": "2k_30gd",
        "G75_MODELS": "af3:boltz2",
        "G75_SEEDS": "1+2",
        "G75_ARMS": "control_bf16+recycle_prog_nvfp4_de0_i4c1:pg_nvfp4_unified_de0_i4c1+pos_ctrl_z_4b0b_sublayer",
        "G75_POS_CTRL_SEEDS": "1",
        "G75_OUT": str(tmp_path / "a1_out"),
    }
    p_a1 = subprocess.run(["bash", str(JOB_SCRIPT)], env=env_a1, capture_output=True, text=True, check=False)
    assert p_a1.returncode == 0, p_a1.stderr
    a1_argv = p_a1.stdout.strip().splitlines()[3:]  # strip "$PY", "-u", script_path
    parsed_a1 = parser.parse_args(a1_argv)
    assert parsed_a1.stage == "t2"
    assert parsed_a1.no_score is True
    assert parsed_a1.resume is True
    assert parsed_a1.models == "af3,boltz2"
    assert g74.parse_seed_list(parsed_a1.seeds, parsed_a1.seed) == (1, 2)
    assert g74.parse_t2_arms(parsed_a1.arms) == g74.GATE75_ACTIVE_T2_ARMS
    assert g74.parse_seed_list(parsed_a1.pos_ctrl_seeds, 1) == (1,)
    assert parsed_a1.t2_triattn_arm == "pg_nvfp4_bf16_coarse_k20"

    # a2_shard: defaults to 4k_10fd seed 1 with --no-score --resume
    env_a2 = {
        **os.environ,
        "G75_DRY_RUN": "1",
        "G75_STAGE": "a2_shard",
        "G75_MODELS": "af3",
        "G75_OUT": str(tmp_path / "a2_shard_out"),
    }
    p_a2 = subprocess.run(["bash", str(JOB_SCRIPT)], env=env_a2, capture_output=True, text=True, check=False)
    assert p_a2.returncode == 0, p_a2.stderr
    parsed_a2 = parser.parse_args(p_a2.stdout.strip().splitlines()[3:])
    assert parsed_a2.stage == "t2"
    assert parsed_a2.no_score is True
    assert parsed_a2.resume is True
    assert parsed_a2.cases == "4k_10fd"
    assert parsed_a2.models == "af3"
    assert g74.parse_seed_list(parsed_a2.seeds, parsed_a2.seed) == (1,)

    # score (Stage A2 with --floor-json)
    floor_fake = tmp_path / "gate75_a1_multiseed_summary.json"
    env_score = {
        **os.environ,
        "G75_DRY_RUN": "1",
        "G75_STAGE": "score",
        "G75_SCORE_STAGE": "a2",
        "G75_CASES": "4k_10fd",
        "G75_MODELS": "af3+boltz2",
        "G75_SEEDS": "1",
        "G75_FLOOR_JSON": str(floor_fake),
        "G75_OUT": str(tmp_path / "a2_out"),
    }
    p_sc = subprocess.run(["bash", str(JOB_SCRIPT)], env=env_score, capture_output=True, text=True, check=False)
    assert p_sc.returncode == 0, p_sc.stderr
    sc_lines = p_sc.stdout.strip().splitlines()
    assert "bioir-0.2.2" in sc_lines[0]
    parsed_sc = parser.parse_args(sc_lines[3:])
    assert parsed_sc.stage == "score"
    assert parsed_sc.gate75_stage == "a2"
    assert parsed_sc.device == "cpu"
    assert parsed_sc.floor_json == floor_fake
    assert parsed_sc.cases == "4k_10fd"
    assert parsed_sc.models == "af3,boltz2"

    # Missing G75_SEEDS on a1_shard and invalid G75_STAGE must fail non-zero
    env_missing = {k: v for k, v in env_a1.items() if k != "G75_SEEDS"}
    p_miss = subprocess.run(["bash", str(JOB_SCRIPT)], env=env_missing, capture_output=True, text=True, check=False)
    assert p_miss.returncode == 2

    env_bad = {**env_a1, "G75_STAGE": "invalid_stage"}
    p_bad = subprocess.run(["bash", str(JOB_SCRIPT)], env=env_bad, capture_output=True, text=True, check=False)
    assert p_bad.returncode == 2
