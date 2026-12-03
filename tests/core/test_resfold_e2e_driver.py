"""Tests for ``benchmarks/run/resfold_e2e.py`` and the ``resfold e2e`` CLI entrypoint."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src import cli

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "benchmarks" / "run" / "resfold_e2e.py"


def _load_driver():
    spec = importlib.util.spec_from_file_location("resfold_e2e_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resfold_e2e_cli_help_and_arm_validation():
    mod = _load_driver()
    assert mod.parse_arms("control_bf16,resfold_mxfp8_tiered")[1].packed_cache == "u2max-3d-tiered"
    with pytest.raises(ValueError, match="unknown arm"):
        mod.parse_arms("control_bf16,nonexistent_arm")

    with pytest.raises(SystemExit) as exc:
        cli.main(["e2e", "--help"])
    assert exc.value.code == 0


def test_resfold_e2e_driver_synthetic_boltz2_and_openfold3(tmp_path):
    for model in ("boltz2", "openfold3"):
        out_path = tmp_path / f"{model}_e2e.json"
        rc = cli.main([
            "e2e",
            "--model", model,
            "--synthetic",
            "--tokens", "16",
            "--arms", "control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered",
            "--recycles", "0",
            "--steps", "3",
            "--samples", "1",
            "--band-rows", "16",
            "--trimul-band", "16",
            "--device", "cpu",
            "--backend", "torch",
            "--out", str(out_path),
        ])
        assert rc == 0
        payload = json.loads(out_path.read_text())
        assert payload["provenance"]["model"] == model
        assert payload["provenance"]["tokens"] == 16
        assert payload["provenance"]["backend"] == "torch"
        for arm in ("control_bf16", "resfold_mxfp8_res", "resfold_mxfp8_tiered"):
            entry = payload["arms"][arm]
            assert entry["coords_finite"] is True
            assert entry["wall_s_median"] >= 0.0
        assert payload["arms"]["resfold_mxfp8_tiered"]["drift_vs_control_bf16"] is not None
        assert payload["arms"]["resfold_mxfp8_tiered"]["diffusion_telemetry"]["fmt"] == "u2max-3d-tiered"
        assert payload["arms"]["resfold_mxfp8_res"]["diffusion_telemetry"]["fmt"] == "u2max-3d-res"
