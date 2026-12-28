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
    assert "virtualfold_bf16_tf32" in e2e_driver.ARM_SPECS

    vf_auto = e2e_driver.ARM_SPECS["virtualfold_bf16"]
    assert vf_auto.virtualfold is True
    assert vf_auto.force_ooc is False
    assert vf_auto.diffusion_allow_tf32 is None
    assert vf_auto.residual_pair_format is None
    assert vf_auto.packed_cache is None

    vf_ooc = e2e_driver.ARM_SPECS["virtualfold_bf16_force_ooc"]
    assert vf_ooc.virtualfold is True
    assert vf_ooc.force_ooc is True
    assert vf_ooc.diffusion_allow_tf32 is None
    assert vf_ooc.residual_pair_format is None
    assert vf_ooc.packed_cache is None

    vf_tf32 = e2e_driver.ARM_SPECS["virtualfold_bf16_tf32"]
    assert vf_tf32.virtualfold is True
    assert vf_tf32.force_ooc is False
    assert vf_tf32.diffusion_allow_tf32 is True
    assert vf_tf32.residual_pair_format is None
    assert vf_tf32.packed_cache is None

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


def test_virtualfold_bf16_tf32_af3_allowed_and_boltz2_of3_refused(tmp_path):
    """Step 2B Patch 2: opt-in virtualfold_bf16_tf32 runs on AF3 and refuses boltz2 + openfold3."""
    arm = e2e_driver.ARM_SPECS["virtualfold_bf16_tf32"]
    e2e_driver._validate_model_arm("af3", arm)

    for bad_model in ("boltz2", "openfold3"):
        with pytest.raises(ValueError, match=bad_model):
            e2e_driver._validate_model_arm(bad_model, arm)
        with pytest.raises(ValueError, match=bad_model):
            e2e_driver.main([
                "--model", bad_model,
                "--synthetic",
                "--tokens", "8",
                "--arms", "virtualfold_bf16_tf32",
                "--device", "cpu",
                "--backend", "torch",
                "--out", str(tmp_path / f"e2e_{bad_model}_tf32.json"),
            ])
        with pytest.raises(ValueError, match=bad_model):
            bench.main([
                "--synthetic",
                "--tokens", "8",
                "--models", bad_model,
                "--arms", "virtualfold_bf16_tf32",
                "--device", "cpu",
                "--backend", "torch",
                "--out", str(tmp_path / f"bench_{bad_model}_tf32"),
                "--dry-run",
            ])

    # AF3 succeeds end-to-end on CPU in both resfold_e2e.py and resfold_benchmark.py.
    e2e_out = tmp_path / "af3_tf32_e2e.json"
    assert e2e_driver.main([
        "--model", "af3",
        "--synthetic",
        "--tokens", "8",
        "--arms", "virtualfold_bf16_tf32",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--out", str(e2e_out),
    ]) == 0
    e2e_payload = json.loads(e2e_out.read_text(encoding="utf-8"))
    assert e2e_payload["all_passed"] is True
    assert e2e_payload["lengths"]["8"]["arms"]["virtualfold_bf16_tf32"]["virtualfold_telemetry"][
        "diffusion_allow_tf32"
    ] is True

    bench_out = tmp_path / "af3_tf32_bench"
    assert bench.main([
        "--synthetic",
        "--tokens", "8",
        "--models", "af3",
        "--arms", "virtualfold_bf16_tf32",
        "--seeds", "1",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--no-write-structures",
        "--out", str(bench_out),
    ]) == 0
    rec = json.loads((bench_out / "af3" / "virtualfold_bf16_tf32" / "n8" / "seed-1" / "record.json").read_text())
    assert rec["status"] == "fit"
    assert rec["config_signature"]["diffusion_allow_tf32"] is True
    assert rec["virtualfold_telemetry"]["diffusion_allow_tf32"] is True

    # Slurm wrapper refuses boltz2 + virtualfold_bf16_tf32 upfront and accepts af3 + virtualfold_bf16_tf32.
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
        "OUT_DIR": str(tmp_path / "sf_data" / "runs" / "check_tf32"),
    })
    for bad_models in ("boltz2", "af3+boltz2", "openfold3"):
        proc_bad = subprocess.run(
            ["bash", str(SLURM_WRAPPER)],
            env={**env, "MODELS": bad_models, "ARMS": "virtualfold_bf16_tf32"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode != 0
        assert "virtualfold_bf16_tf32" in proc_bad.stderr or "openfold3" in proc_bad.stderr

    proc_ok = subprocess.run(
        ["bash", str(SLURM_WRAPPER)],
        env={**env, "MODELS": "af3", "ARMS": "virtualfold_bf16_tf32"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"stdout:\n{proc_ok.stdout}\nstderr:\n{proc_ok.stderr}"


def test_render_markdown_cold_vs_warm_header(tmp_path):
    """Step 2B: Markdown summary renders 'Cold (s)' when no row has warm_median_s, else 'Warm (s)'."""
    base_row = {
        "case": "2k_30gd",
        "tokens": 2248,
        "model": "af3",
        "arm": "virtualfold_bf16",
        "status": "fit",
        "gpu_name": "NVIDIA H100 PCIe",
        "resfold_commit": "abc1234",
        "peak_allocated_gib": 12.34,
        "trunk_s": 10.0,
        "diffusion_s": 20.0,
        "cold_s": 35.0,
        "warm_median_s": None,
        "speedup_vs_control": 2.0,
        "tm_score": 0.91,
        "lddt": 0.88,
        "geometry_status": "skipped",
    }
    csv_p = tmp_path / "benchmark_summary.csv"
    json_p = tmp_path / "benchmark_summary.json"

    md_cold = "\n".join(bench._render_markdown({"rows": [dict(base_row)], "ceilings": {}}, csv_p, json_p))
    assert "| Cold (s) |" in md_cold
    assert "| Warm (s) |" not in md_cold

    row_warm = dict(base_row, warm_median_s=31.2)
    md_warm = "\n".join(bench._render_markdown({"rows": [dict(base_row), row_warm], "ceilings": {}}, csv_p, json_p))
    assert "| Warm (s) |" in md_warm
    assert "| Cold (s) |" not in md_warm


def test_official_baseline_job_plus_to_comma_conversion(tmp_path):
    """Step 2B: official_baseline_job.sh converts '+' to ',' for MODELS/CASES/CROPS/SEEDS while keeping commas."""
    official_wrapper = REPO / "benchmarks" / "cluster" / "official_baseline_job.sh"
    assert official_wrapper.is_file()
    proc_syn = subprocess.run(["bash", "-n", str(official_wrapper)], capture_output=True, text=True, check=False)
    assert proc_syn.returncode == 0, proc_syn.stderr

    # Stub repo with an echo-only run_official_baseline.sh to inspect the exact CLI arguments forwarded.
    stub_repo = tmp_path / "repo"
    stub_script = stub_repo / "benchmarks" / "accuracy" / "run_official_baseline.sh"
    stub_script.parent.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(stub_repo)], check=True)
    stub_script.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    stub_script.chmod(0o755)

    base_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "SF_", "BASELINE_"))
    }
    base_env.update({
        "SF_REPO": str(stub_repo),
        "SF_DATA": str(tmp_path / "sf_data"),
        "BASELINE_STAGE": "score",
        "BASELINE_OUT": str(tmp_path / "out"),
    })

    for models_in, cases_in, crops_in, seeds_in in (
        ("af3+boltz2", "2k_30gd+4k_10fd", "1024+2048", "1+2+3"),
        ("af3,boltz2", "2k_30gd,4k_10fd", "1024,2048", "1,2,3"),
    ):
        proc = subprocess.run(
            ["bash", str(official_wrapper)],
            env={
                **base_env,
                "BASELINE_MODELS": models_in,
                "BASELINE_CASES": cases_in,
                "BASELINE_CROPS": crops_in,
                "BASELINE_SEEDS": seeds_in,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        lines = proc.stdout.splitlines()
        pairs = {lines[i]: lines[i + 1] for i in range(len(lines) - 1) if lines[i].startswith("--")}
        assert pairs["--models"] == "af3,boltz2"
        assert pairs["--cases"] == "2k_30gd,4k_10fd"
        assert pairs["--crops"] == "1024,2048"
        assert pairs["--seeds"] == "1,2,3"


def test_score_cells_usalign_fast_cache_isolation_and_benchmark_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Decision 78a: score_cells separates fast=False vs fast=True caches, spawns with -fast, and keeps 65 CSV cols."""
    from benchmarks.run import score_cells

    # 1) CLI parser defaults to False, opt-in sets True, and --dry-run exposes usalign_fast.
    p = bench.build_parser()
    assert p.parse_args(["--synthetic", "--out", str(tmp_path / "d")]).usalign_fast is False
    assert p.parse_args(["--synthetic", "--out", str(tmp_path / "d"), "--usalign-fast"]).usalign_fast is True

    rc_dry = bench.main([
        "--synthetic",
        "--tokens", "8",
        "--models", "af3",
        "--arms", "virtualfold_bf16",
        "--device", "cpu",
        "--backend", "torch",
        "--usalign-fast",
        "--out", str(tmp_path / "dry_fast"),
        "--dry-run",
    ])
    assert rc_dry == 0
    assert json.loads(capsys.readouterr().out)["usalign_fast"] is True

    # 2) Real 2-chain fitted cell fixture + stub USalign logging every call & argv across spawn workers.
    cif_text = "\n".join([
        "data_dimer",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_PDB_model_num",
        "ATOM CA ALA A 1 0.0 0.0 0.0 1",
        "ATOM CA GLY A 2 3.8 0.0 0.0 1",
        "ATOM CA ALA B 1 0.0 5.0 0.0 1",
        "ATOM CA GLY B 2 3.8 5.0 0.0 1",
        "#",
    ]) + "\n"
    out_dir = tmp_path / "bench_score"
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text(cif_text, encoding="utf-8")

    case_spec = bench.CaseSpec(
        name="16k_stub", pdb_id="8WHT", tokens=4,
        case_dir=None, fold_input=None, reference_cif=ref_cif,
        af3_batch=None, boltz2_batch=None, openfold3_batch=None,
    )
    sroots: dict[int, Path] = {}
    for seed in (1, 2):
        cell_dir = out_dir / "af3" / "virtualfold_bf16" / case_spec.name / f"seed-{seed}"
        sroot = cell_dir / "structures" / case_spec.name
        sample_dir = sroot / f"seed-{seed}_sample-0"
        sample_dir.mkdir(parents=True)
        (sroot / f"{case_spec.name}_ranking_scores.csv").write_text(
            f"seed,sample,ranking_score\n{seed},0,0.92\n", encoding="utf-8",
        )
        (sample_dir / f"{case_spec.name}_seed-{seed}_sample-0_model.cif").write_text(cif_text, encoding="utf-8")
        (cell_dir / "record.json").write_text(
            json.dumps({
                "status": "fit",
                "tokens": 4,
                "reference_cif": str(ref_cif),
                "structures": {"structure_root": str(sroot), "top_sample": 0},
            }),
            encoding="utf-8",
        )
        (cell_dir / "status.json").write_text(json.dumps({"status": "fit"}), encoding="utf-8")
        sroots[seed] = sroot

    call_log = tmp_path / "usalign_calls.jsonl"
    fake_usalign = tmp_path / "fake_usalign"
    fake_usalign.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"with Path({str(call_log)!r}).open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "pred, ref = sys.argv[1], sys.argv[2]\n"
        "tm = '0.93000' if '-fast' in sys.argv else '0.96000'\n"
        "print('#PDBchain1\\tPDBchain2\\tTM1\\tTM2\\tRMSD\\tID1\\tID2\\tIDali\\tL1\\tL2\\tLali')\n"
        "print(f'{pred}:1,A:1,B\\t{ref}:1,A:1,B\\t{tm}\\t{tm}\\t0.40\\t1.0\\t1.0\\t1.0\\t4\\t4\\t4')\n",
        encoding="utf-8",
    )
    fake_usalign.chmod(0o755)

    # Cache identity must differ strictly on usalign_fast.
    id_default = score_cells.build_score_cache_identity(
        sroot=sroots[1], seed=1, top_sample_hint=0, ref_path=ref_cif,
        usalign_bin=str(fake_usalign), usalign_available=True, monlib_dir=None, usalign_fast=False,
    )
    id_fast = score_cells.build_score_cache_identity(
        sroot=sroots[1], seed=1, top_sample_hint=0, ref_path=ref_cif,
        usalign_bin=str(fake_usalign), usalign_available=True, monlib_dir=None, usalign_fast=True,
    )
    assert id_default is not None and id_fast is not None and id_default != id_fast
    assert id_default["usalign_fast"] is False and id_fast["usalign_fast"] is True

    # Run 1 (default, 2 cells + spawn workers=2): exercises ProcessPoolExecutor(spawn), misses cache, no -fast.
    p_def_1 = bench._score_and_aggregate(
        out_dir=out_dir, models=["af3"], arms=["virtualfold_bf16"], cases=[case_spec], seeds=[1, 2],
        usalign_bin=str(fake_usalign), monlib_dir=None, score_workers=2, use_score_cache=True, usalign_fast=False,
    )
    calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2 and all("-fast" not in c for c in calls)
    assert p_def_1["usalign_fast"] is False
    assert all(r["tm_score"] == pytest.approx(0.96) and r["usalign_options"] == "-mm 1 -ter 0" for r in p_def_1["rows"])
    assert bench.SCHEMA_VERSION == 1 and len(bench.CSV_COLUMNS) == 65
    with (out_dir / "summary" / "benchmark_summary.csv").open(encoding="utf-8") as fh:
        assert tuple(csv.DictReader(fh).fieldnames or ()) == bench.CSV_COLUMNS

    # Run 2 (default again): hits cache (0 new calls) and preserves usalign_options.
    p_def_2 = bench._score_and_aggregate(
        out_dir=out_dir, models=["af3"], arms=["virtualfold_bf16"], cases=[case_spec], seeds=[1, 2],
        usalign_bin=str(fake_usalign), monlib_dir=None, score_workers=2, use_score_cache=True, usalign_fast=False,
    )
    assert len(call_log.read_text(encoding="utf-8").splitlines()) == 2
    assert all(r["usalign_options"] == "-mm 1 -ter 0" for r in p_def_2["rows"])

    # Run 3 (usalign_fast=True, spawn workers=2): MUST miss default cache, run WITH -fast, record -mm 1 -ter 0 -fast.
    p_fast_1 = bench._score_and_aggregate(
        out_dir=out_dir, models=["af3"], arms=["virtualfold_bf16"], cases=[case_spec], seeds=[1, 2],
        usalign_bin=str(fake_usalign), monlib_dir=None, score_workers=2, use_score_cache=True, usalign_fast=True,
    )
    calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 4 and all(c[-5:] == ["-mm", "1", "-ter", "0", "-fast"] for c in calls[2:])
    assert p_fast_1["usalign_fast"] is True
    assert all(
        r["tm_score"] == pytest.approx(0.93) and r["usalign_options"] == "-mm 1 -ter 0 -fast"
        for r in p_fast_1["rows"]
    )

    # Run 4 (usalign_fast=True again): hits -fast cache (0 new calls).
    p_fast_2 = bench._score_and_aggregate(
        out_dir=out_dir, models=["af3"], arms=["virtualfold_bf16"], cases=[case_spec], seeds=[1, 2],
        usalign_bin=str(fake_usalign), monlib_dir=None, score_workers=2, use_score_cache=True, usalign_fast=True,
    )
    assert len(call_log.read_text(encoding="utf-8").splitlines()) == 4
    assert all(r["usalign_options"] == "-mm 1 -ter 0 -fast" for r in p_fast_2["rows"])

    # Run 5 (back to usalign_fast=False): MUST miss -fast cache (never reuse -fast score for default!).
    p_def_3 = bench._score_and_aggregate(
        out_dir=out_dir, models=["af3"], arms=["virtualfold_bf16"], cases=[case_spec], seeds=[1, 2],
        usalign_bin=str(fake_usalign), monlib_dir=None, score_workers=2, use_score_cache=True, usalign_fast=False,
    )
    calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 6 and all("-fast" not in c for c in calls[4:])
    assert all(r["tm_score"] == pytest.approx(0.96) and r["usalign_options"] == "-mm 1 -ter 0" for r in p_def_3["rows"])

    # 3) virtualfold_benchmark_job.sh forwards --usalign-fast iff USALIGN_FAST=1 on STAGE=check and STAGE=score.
    echo_py = tmp_path / "echo_py.sh"
    echo_py.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    echo_py.chmod(0o755)
    base_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SLURM_", "SF_", "STAGE", "MODELS", "ARMS", "OUT_DIR", "CASES", "USALIGN"))
    }
    base_env.update({
        "SF_REPO": str(REPO),
        "SF_DATA": str(tmp_path / "sf_data"),
        "MODELS": "af3",
        "ARMS": "virtualfold_bf16",
        "OUT_DIR": str(tmp_path / "sf_data" / "runs" / "vf_fast_check"),
    })
    for fast_val, expect_flag in (("0", False), ("1", True)):
        proc_chk = subprocess.run(
            ["bash", str(SLURM_WRAPPER)],
            env={**base_env, "PY": sys.executable, "STAGE": "check", "USALIGN_FAST": fast_val},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_chk.returncode == 0, f"stdout={proc_chk.stdout}\nstderr={proc_chk.stderr}"
        assert f'"usalign_fast": {"true" if expect_flag else "false"}' in proc_chk.stdout

        proc_sc = subprocess.run(
            ["bash", str(SLURM_WRAPPER)],
            env={**base_env, "SCORE_PY": str(echo_py), "STAGE": "score", "USALIGN_FAST": fast_val},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_sc.returncode == 0, f"stdout={proc_sc.stdout}\nstderr={proc_sc.stderr}"
        assert ("--usalign-fast" in proc_sc.stdout.splitlines()) is expect_flag
