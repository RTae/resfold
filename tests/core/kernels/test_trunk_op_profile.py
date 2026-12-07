"""CPU-safe unit tests for ``benchmarks/kernels/trunk_op_profile.py``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.kernels import trunk_op_profile as mod


def test_trunk_op_profile_check_stage(capsys):
    rc = mod.main(["--stage", "check"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["stage"] == "check"
    assert rep["passed"] is True
    assert all(rep["symbols_ok"].values())


def test_trunk_op_profile_synthetic_cpu_smoke(tmp_path: Path):
    out_json = tmp_path / "profile.json"
    rc = mod.main(
        [
            "--stage",
            "profile",
            "--synthetic",
            "--tokens",
            "16",
            "--models",
            "af3,boltz2",
            "--arms",
            "resfold_mxfp8_int4",
            "--backend",
            "torch",
            "--device",
            "cpu",
            "--band-rows",
            "8",
            "--trimul-band",
            "8",
            "--seed",
            "1",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["passed"] is True
    assert len(rep["entries"]) == 2
    by_model = {entry["model"]: entry for entry in rep["entries"]}
    assert set(by_model) == {"af3", "boltz2"}

    for model_name in ("af3", "boltz2"):
        entry = by_model[model_name]
        p1 = entry["pass1_full_single_pass"]
        assert p1["wall_s"] > 0.0
        stages = p1["stages"]
        for key in ("embed_and_other_s", "msa_stack_s", "pairformer_stack_s"):
            assert stages[key] >= 0.0
        assert p1["stack_meta"]["pairformer_blocks"] >= 1
        assert p1["stack_meta"]["msa_blocks"] >= 1

        p2 = entry["pass2_op_decomposition"]
        pf_ops = p2["pairformer_block"]["ops"]
        assert p2["pairformer_block"]["block_wall_ms"] > 0.0
        for op_key in (
            "tri_mul_out",
            "tri_mul_in",
            "tri_attn_start",
            "tri_attn_end",
            "pair_transition",
        ):
            assert op_key in pf_ops
            assert pf_ops[op_key]["total_ms"] >= 0.0
        msa_ops = p2["msa_block"]["ops"]
        assert "msa_opm" in msa_ops

        proj = entry["projected_full_pass"]
        assert proj["projected_ops_total_s"] > 0.0
        assert sum(v["share_pct"] for v in proj["ops"].values()) > 99.0


def test_trunk_op_profile_case_dir_uses_keyword_discover(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(mod.e2e_driver, "_resolve_weights_path", lambda *_a, **_kw: tmp_path / "dummy.bin")
    monkeypatch.setattr(mod.e2e_driver, "_load_model_params", lambda *_a, **_kw: ({}, object()))
    with pytest.raises(FileNotFoundError):
        mod.run_profile_stage(
            models=["af3"],
            arms=["resfold_mxfp8_int4"],
            case_dir=tmp_path / "missing_case",
            synthetic=False,
            tokens=16,
            backend="torch",
            device_str="cpu",
            band_rows=8,
            trimul_band=8,
            seed=1,
            weights=None,
        )
