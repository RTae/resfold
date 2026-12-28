"""Integration tests for VirtualFold production benchmark arms and Slurm wrapper."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.run import resfold_benchmark as bench
from benchmarks.run import resfold_e2e as e2e_driver
from src.models.af3 import OfficialAF3Config
from tests.helpers.boltz2_batch import SMALL_CONFIG as BOLTZ2_SMALL_CONFIG
from tests.helpers.boltz2_batch import small_params as boltz2_small_params
from tests.ports.models.test_virtualfold_models import _af3_symmetric_batch, _boltz2_symmetric_batch

REPO = Path(__file__).resolve().parents[2]
SLURM_WRAPPER = REPO / "benchmarks" / "cluster" / "virtualfold_benchmark_job.sh"


def test_schema_columns_and_default_arms_backward_compatible():
    assert bench.SCHEMA_VERSION == 1
    assert len(bench.CSV_COLUMNS) == 65
    assert bench.CSV_COLUMNS[0] == "model"
    assert bench.CSV_COLUMNS[-1] == "record_path"
    expected_defaults = ("control_bf16", "resfold_mxfp8_u2_pruned", "resfold_mxfp8_head_mixed")
    assert bench.DEFAULT_ARMS == expected_defaults
    assert e2e_driver.DEFAULT_ARMS == expected_defaults

    assert "virtualfold_bf16" in e2e_driver.ARM_SPECS
    assert "virtualfold_bf16_force_ooc" in e2e_driver.ARM_SPECS

    vf_auto = e2e_driver.ARM_SPECS["virtualfold_bf16"]
    assert vf_auto.virtualfold is True
    assert vf_auto.force_ooc is False
    assert vf_auto.residual_pair_format is None
    assert vf_auto.packed_cache is None

    vf_ooc = e2e_driver.ARM_SPECS["virtualfold_bf16_force_ooc"]
    assert vf_ooc.virtualfold is True
    assert vf_ooc.force_ooc is True
    assert vf_ooc.residual_pair_format is None
    assert vf_ooc.packed_cache is None

    # All pre-existing arms stay untouched and non-VirtualFold.
    for existing in (
        "control_bf16",
        "resfold_mxfp8_int4",
        "resfold_mxfp8_u2_3d",
        "resfold_mxfp8_u2_pruned",
        "resfold_mxfp8_head_mixed",
        "resfold_int4_int4",
        "resfold_int4_head_mixed",
        "resfold_int4_u2_only",
    ):
        assert existing in e2e_driver.ARM_SPECS
        assert e2e_driver.ARM_SPECS[existing].virtualfold is False


def test_openfold3_virtualfold_raises_explicit_value_error(tmp_path):
    for arm_name in ("virtualfold_bf16", "virtualfold_bf16_force_ooc"):
        arm = e2e_driver.ARM_SPECS[arm_name]
        with pytest.raises(ValueError, match="openfold3"):
            e2e_driver._validate_model_arm("openfold3", arm)

        with pytest.raises(ValueError, match="openfold3"):
            e2e_driver.main([
                "--model", "openfold3",
                "--synthetic",
                "--tokens", "8",
                "--arms", arm_name,
                "--device", "cpu",
                "--backend", "torch",
                "--out", str(tmp_path / f"of3_{arm_name}.json"),
            ])

        with pytest.raises(ValueError, match="openfold3"):
            bench.main([
                "--synthetic",
                "--tokens", "8",
                "--models", "openfold3",
                "--arms", arm_name,
                "--device", "cpu",
                "--backend", "torch",
                "--out", str(tmp_path / f"bench_of3_{arm_name}"),
                "--dry-run",
            ])


def test_cases_file_parsing_and_dry_run(tmp_path, capsys):
    prep = tmp_path / "prepared"
    prep.mkdir()
    for name, tok in (("2k_30gd", 2248), ("4k_10fd", 3802), ("8k_8vb4", 7992)):
        cdir = prep / name
        cdir.mkdir()
        (cdir / "source_meta.json").write_text(json.dumps({"pdb_id": name.split("_")[1].upper(), "total_tokens": tok}))

    cases_file = tmp_path / "casp_cases.txt"
    cases_file.write_text("# CASP Batch A sample\n4k_10fd\n\n8k_8vb4, 4k_10fd # dup ignored\n", encoding="utf-8")
    assert bench.parse_cases_file(cases_file) == ["4k_10fd", "8k_8vb4"]

    rc = bench.main([
        "--prepared-dir", str(prep),
        "--cases-file", str(cases_file),
        "--models", "af3,boltz2",
        "--arms", "control_bf16,virtualfold_bf16",
        "--device", "cpu",
        "--backend", "torch",
        "--out", str(tmp_path / "dry_out"),
        "--dry-run",
    ])
    assert rc == 0
    preview = json.loads(capsys.readouterr().out)
    assert [c["name"] for c in preview["cases"]] == ["4k_10fd", "8k_8vb4"]
    assert preview["arms"] == ["control_bf16", "virtualfold_bf16"]


@pytest.mark.parametrize("model", ["af3", "boltz2"])
def test_resfold_e2e_virtualfold_arms_cpu(tmp_path, model):
    out_path = tmp_path / f"{model}_vf_e2e.json"
    rc = e2e_driver.main([
        "--model", model,
        "--synthetic",
        "--tokens", "8",
        "--arms", "virtualfold_bf16,virtualfold_bf16_force_ooc",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--out", str(out_path),
    ])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    arms_out = payload["lengths"]["8"]["arms"]
    for arm_name in ("virtualfold_bf16", "virtualfold_bf16_force_ooc"):
        entry = arms_out[arm_name]
        assert entry["passed"] is True
        assert entry["coords_finite"] is True
        assert entry["diffusion_telemetry"] is None
        vtel = entry["virtualfold_telemetry"]
        assert isinstance(vtel, dict)
        assert vtel["pure_cs"] is True
        # Synthetic batches are M == 1 asymmetric, so Entry Guard bypasses cleanly with honest telemetry.
        assert vtel["bypassed_m1"] is True
        assert vtel["trimul_engine"] == "dense_bypass"
        assert vtel["msa_engine"] == "dense_bypass"
        assert vtel["opm_mode"] == "dense_bypass"
        assert vtel["active_pinned_bytes_after"] == 0


@pytest.mark.parametrize("model", ["af3", "boltz2"])
def test_resfold_benchmark_virtualfold_record_and_csv_cpu(tmp_path, model):
    out_dir = tmp_path / f"bench_{model}"
    rc = bench.main([
        "--synthetic",
        "--tokens", "8",
        "--models", model,
        "--arms", "control_bf16,virtualfold_bf16,virtualfold_bf16_force_ooc",
        "--seeds", "1",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--no-write-structures",
        "--out", str(out_dir),
    ])
    assert rc == 0

    for arm_name in ("virtualfold_bf16", "virtualfold_bf16_force_ooc"):
        rec_path = out_dir / model / arm_name / "n8" / "seed-1" / "record.json"
        assert rec_path.is_file()
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        assert rec["schema_version"] == 1
        assert rec["status"] == "fit"
        assert rec["program"] == f"virtualfold-{arm_name}"
        assert rec["diffusion_telemetry"] is None
        vtel = rec["virtualfold_telemetry"]
        assert isinstance(vtel, dict)
        assert vtel["pure_cs"] is True
        assert vtel["bypassed_m1"] is True
        assert vtel["trimul_engine"] == "dense_bypass"
        assert vtel["msa_engine"] == "dense_bypass"
        assert vtel["opm_mode"] == "dense_bypass"
        assert vtel["active_pinned_bytes_after"] == 0
        assert isinstance(rec["timing"], dict) and rec["timing"]["cold_s"] is not None
        assert isinstance(rec["phase_seconds"], dict)
        assert {"trunk", "diffusion", "heads"}.issubset(set(rec["phase_seconds"]))
        assert isinstance(rec["memory"], dict)
        assert isinstance(rec["phase_memory"], dict)
        assert isinstance(rec["communication"], dict)

    csv_path = out_dir / "summary" / "benchmark_summary.csv"
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == bench.CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 3
    by_arm = {r["arm"]: r for r in rows}
    assert by_arm["virtualfold_bf16"]["status"] == "fit"
    assert by_arm["virtualfold_bf16_force_ooc"]["status"] == "fit"
    assert by_arm["virtualfold_bf16"]["speedup_vs_control"] not in ("", None)
    assert by_arm["virtualfold_bf16"]["trunk_s"] not in ("", None)
    assert by_arm["virtualfold_bf16"]["diffusion_s"] not in ("", None)
    assert by_arm["virtualfold_bf16"]["heads_s"] not in ("", None)


def test_virtualfold_slurm_wrapper_syntax_and_dry_run_check(tmp_path):
    assert SLURM_WRAPPER.is_file()
    proc_syntax = subprocess.run(["bash", "-n", str(SLURM_WRAPPER)], capture_output=True, text=True, check=False)
    assert proc_syntax.returncode == 0, proc_syntax.stderr

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "SF_", "STAGE", "MODELS", "ARMS", "OUT_DIR", "CASES"))
    }
    env.update({
        "SF_REPO": str(REPO),
        "SF_DATA": str(tmp_path / "sf_data"),
        "PY": sys.executable,
        "STAGE": "check",
        "MODELS": "af3+boltz2",
        "ARMS": "control_bf16+virtualfold_bf16",
        "OUT_DIR": str(tmp_path / "sf_data" / "runs" / "check"),
    })
    proc_check = subprocess.run(["bash", str(SLURM_WRAPPER)], env=env, capture_output=True, text=True, check=False)
    assert proc_check.returncode == 0, f"stdout:\n{proc_check.stdout}\nstderr:\n{proc_check.stderr}"
    assert "== done virtualfold_benchmark: dry-run check exit 0" in proc_check.stdout

    # Wrapper refuses invalid openfold3 + virtualfold_bf16 combination up front.
    env_bad = dict(env, MODELS="openfold3", ARMS="virtualfold_bf16")
    proc_bad = subprocess.run(["bash", str(SLURM_WRAPPER)], env=env_bad, capture_output=True, text=True, check=False)
    assert proc_bad.returncode != 0
    assert "openfold3" in proc_bad.stderr


def test_driver_backend_resolution_and_telemetry_verification_guards():
    """Blocker 1 (CUDA auto->cute, triton refusal) + Blocker 5 (bypassed_m1 telemetry verification)."""
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")
    vf_arm = e2e_driver.ARM_SPECS["virtualfold_bf16"]
    ctrl_arm = e2e_driver.ARM_SPECS["control_bf16"]

    assert e2e_driver._resolve_arm_backend("auto", vf_arm, cuda_dev) == "cute"
    assert e2e_driver._resolve_arm_backend("auto", ctrl_arm, cuda_dev) == "triton"
    assert e2e_driver._resolve_arm_backend("auto", vf_arm, cpu_dev) == "torch"
    assert e2e_driver._resolve_arm_backend("cute", vf_arm, cuda_dev) == "cute"
    with pytest.raises(RuntimeError, match="no silent fallback"):
        e2e_driver._resolve_arm_backend("triton", vf_arm, cuda_dev)

    coords = torch.zeros((1, 4, 3))
    bad_bypass_claims_ring = {
        "pure_cs": True,
        "bypassed_m1": True,
        "trimul_engine": "ring_window",
        "msa_engine": "spatial",
        "opm_mode": "exact_per_copy",
        "active_pinned_bytes_after": 0,
    }
    bad_virtual_claims_bypass = {
        "pure_cs": True,
        "bypassed_m1": False,
        "trimul_engine": "dense_bypass",
        "msa_engine": "dense_bypass",
        "opm_mode": "dense_bypass",
        "active_pinned_bytes_after": 0,
    }
    for fn in (e2e_driver._verify_arm, bench._verify_cell_arm):
        checks_a, ok_a = fn(vf_arm, 2, coords, bad_bypass_claims_ring)
        assert not ok_a and not checks_a["trimul_engine_ok"]
        checks_b, ok_b = fn(vf_arm, 2, coords, bad_virtual_claims_bypass)
        assert not ok_b and not checks_b["trimul_engine_ok"]


@pytest.mark.parametrize("model", ["af3", "boltz2"])
def test_resfold_e2e_and_benchmark_m2_symmetric_with_structures(tmp_path, monkeypatch, random_af3_params, model):
    """Blocker 5: real M = 2 symmetric E2E through both resfold_e2e.py and resfold_benchmark.py (+ mmCIF export)."""
    import zstandard

    unit_len, m_copies = 4, 2
    case_name = "m2_sym_a2"
    prep_dir = tmp_path / "prepared"
    case_dir = prep_dir / case_name
    case_dir.mkdir(parents=True)
    (case_dir / "source_meta.json").write_text(
        json.dumps({"pdb_id": "M2SY", "total_tokens": unit_len * m_copies}),
        encoding="utf-8",
    )

    if model == "af3":
        raw_batch = _af3_symmetric_batch(unit_len, m_copies=m_copies, heteromer=False, distinct_sym_ids=True, seed=55)
        batch_path = case_dir / "af3_batch.pkl.zst"
        arrays = {k: v.detach().cpu().numpy() for k, v in raw_batch.items()}
        with zstandard.open(batch_path, "wb") as fh:
            pickle.dump({"batch": arrays}, fh)
        monkeypatch.setattr(
            e2e_driver,
            "_load_model_params",
            lambda _args, device, _wp: (random_af3_params.to(device=device), OfficialAF3Config(num_msa=4)),
        )
    else:
        raw_feats = _boltz2_symmetric_batch(unit_len, m_copies=m_copies, heteromer=False, distinct_sym_ids=True, seed=55)
        b2_dir = case_dir / "boltz2"
        b2_dir.mkdir()
        batch_path = b2_dir / "batch.npz"
        np.savez(batch_path, **{f"feat/{k}": v.detach().cpu().numpy() for k, v in raw_feats.items()})
        b2_params = boltz2_small_params(seed=55)
        monkeypatch.setattr(
            e2e_driver,
            "_load_model_params",
            lambda _args, device, _wp: (b2_params.to(device=device), BOLTZ2_SMALL_CONFIG),
        )

    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda _m, _e, synthetic=False: tmp_path / "dummy.ckpt")

    # 1. resfold_e2e.py on real M = 2 input
    e2e_out = tmp_path / f"{model}_m2_e2e.json"
    rc_e2e = e2e_driver.main([
        "--model", model,
        "--input", str(batch_path),
        "--arms", "virtualfold_bf16,virtualfold_bf16_force_ooc",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--band-rows", "4",
        "--trimul-band", "4",
        "--device", "cpu",
        "--backend", "torch",
        "--out", str(e2e_out),
    ])
    assert rc_e2e == 0
    e2e_payload = json.loads(e2e_out.read_text(encoding="utf-8"))
    assert e2e_payload["all_passed"] is True
    for arm_name in ("virtualfold_bf16", "virtualfold_bf16_force_ooc"):
        arm_entry = e2e_payload["lengths"]["8"]["arms"][arm_name]
        assert arm_entry["passed"] is True
        vtel = arm_entry["virtualfold_telemetry"]
        assert vtel["bypassed_m1"] is False
        assert vtel["m_copies"] == 2
        assert vtel["unit_len"] == 4
        assert vtel["trimul_engine"] == "ring_window"
        assert vtel["msa_engine"] == "spatial"
        assert vtel["opm_mode"] == "exact_per_copy"
        assert vtel["active_pinned_bytes_after"] == 0

    # 2. resfold_benchmark.py worker + structure export (mmCIF + ranking_scores.csv) + summary aggregation
    bench_out = tmp_path / f"{model}_m2_bench"
    cases = bench.discover_cases(prepared_dir=prep_dir)
    assert len(cases) == 1 and cases[0].name == case_name
    for arm_name in ("virtualfold_bf16", "virtualfold_bf16_force_ooc"):
        cell_dir = bench_out / model / arm_name / case_name / "seed-1"
        w_args = argparse.Namespace(
            worker=True,
            worker_model=model,
            worker_seed=1,
            worker_arm=arm_name,
            worker_case=case_name,
            worker_pdb_id="M2SY",
            worker_tokens=unit_len * m_copies,
            worker_batch=str(batch_path),
            worker_fold_input="",
            worker_ref_cif="",
            worker_cell_dir=str(cell_dir),
            prepared_dir=prep_dir,
            synthetic=False,
            tokens=str(unit_len * m_copies),
            weights=None,
            release=bench.OF3_DEFAULT_RELEASE.name,
            recycles=0,
            steps=2,
            samples=1,
            warmup=0,
            repeats=1,
            band_rows=4,
            trimul_band=4,
            device="cpu",
            backend="torch",
            r_cut=bench.DEFAULT_CONTACT_RADIUS,
            sigma_cut=bench.DEFAULT_SIGMA_CUT,
            res_keep_frac=None,
            tier_int4_frac=bench.DEFAULT_TIER_INT4_FRAC,
            tier_u2_3d_frac=bench.DEFAULT_TIER_U2_3D_FRAC,
            no_write_structures=False,
            no_comm_events=False,
            trace_timeline=False,
            trace_interval_s=0.1,
            resume=False,
        )
        assert bench._run_worker(w_args) == 0
        rec = json.loads((cell_dir / "record.json").read_text(encoding="utf-8"))
        assert rec["status"] == "fit"
        vtel = rec["virtualfold_telemetry"]
        assert vtel["bypassed_m1"] is False
        assert vtel["m_copies"] == 2
        assert vtel["trimul_engine"] == "ring_window"
        assert vtel["msa_engine"] == "spatial"
        assert vtel["opm_mode"] == "exact_per_copy"
        assert vtel["active_pinned_bytes_after"] == 0
        structs = rec["structures"]
        assert structs is not None
        assert Path(structs["ranking_csv"]).is_file()
        assert len(structs["sample_cifs"]) == 1 and Path(structs["sample_cifs"][0]).is_file()

    summary = bench._score_and_aggregate(
        out_dir=bench_out,
        models=[model],
        arms=["virtualfold_bf16", "virtualfold_bf16_force_ooc"],
        cases=cases,
        seeds=[1],
        usalign_bin="",
        monlib_dir=None,
    )
    assert len(summary["rows"]) == 2
    with (bench_out / "summary" / "benchmark_summary.csv").open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == bench.CSV_COLUMNS
        csv_rows = list(reader)
    assert [r["status"] for r in csv_rows] == ["fit", "fit"]
