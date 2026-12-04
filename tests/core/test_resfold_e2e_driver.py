"""Tests for ``benchmarks/run/resfold_e2e.py`` and the ``resfold e2e`` CLI entrypoint."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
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


def test_resfold_e2e_cli_help_and_validation():
    mod = _load_driver()
    assert mod.parse_arms("control_bf16,resfold_mxfp8_head_mixed")[1].packed_cache == "u2max-3d-tiered"
    with pytest.raises(ValueError, match="unknown arm"):
        mod.parse_arms("control_bf16,nonexistent_arm")

    assert mod.parse_tokens("2048,4096,8192") == [2048, 4096, 8192]
    for bad in ("", "0", "-4", "abc", "2048,0"):
        with pytest.raises(ValueError):
            mod.parse_tokens(bad)

    assert mod.parse_inputs("/tmp/a.npz, /tmp/b.npz") == [Path("/tmp/a.npz"), Path("/tmp/b.npz")]
    for bad in ("", " , "):
        with pytest.raises(ValueError):
            mod.parse_inputs(bad)

    with pytest.raises(SystemExit) as exc:
        cli.main(["e2e", "--help"])
    assert exc.value.code == 0

    with pytest.raises(SystemExit) as exc:
        cli.main(["run"])
    assert exc.value.code == 2


def test_resfold_e2e_driver_multi_length_boltz2_and_openfold3(tmp_path):
    for model in ("boltz2", "openfold3"):
        out_path = tmp_path / f"{model}_e2e.json"
        rc = cli.main([
            "e2e",
            "--model", model,
            "--synthetic",
            "--tokens", "16,24",
            "--arms", "control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed",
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
        assert payload["provenance"]["mode"] == "e2e_test"
        assert payload["provenance"]["tokens_requested"] == [16, 24]
        assert payload["provenance"]["backend"] == "torch"
        assert payload["all_passed"] is True
        assert set(payload["lengths"]) == {"16", "24"}
        for key in ("16", "24"):
            length_entry = payload["lengths"][key]
            assert length_entry["tokens"] == int(key)
            assert length_entry["all_passed"] is True
            for arm in ("control_bf16", "resfold_mxfp8_u2_pruned", "resfold_mxfp8_head_mixed"):
                entry = length_entry["arms"][arm]
                assert entry["coords_finite"] is True
                assert entry["passed"] is True
                assert entry["wall_s"] >= 0.0
            assert length_entry["arms"]["resfold_mxfp8_head_mixed"]["drift_vs_control_bf16"] is not None
            assert length_entry["arms"]["resfold_mxfp8_head_mixed"]["diffusion_telemetry"]["fmt"] == "u2max-3d-tiered"
            assert length_entry["arms"]["resfold_mxfp8_u2_pruned"]["diffusion_telemetry"]["fmt"] == "u2max-3d-res"


def test_resfold_e2e_driver_explicit_inputs_openfold3(tmp_path, monkeypatch):
    mod = _load_driver()
    rel = mod.OF3_RELEASES[mod.OF3_DEFAULT_RELEASE.name]
    paths = []
    for tokens in (16, 24):
        batch = mod._synthetic_of3_batch(tokens, seed=7)
        arrays = {k: (v.numpy()[None] if v.ndim >= 1 else v.numpy()) for k, v in batch.items()}
        path = tmp_path / f"case_{tokens}" / "batch.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        paths.append(path)

    monkeypatch.setattr(mod, "_resolve_weights_path", lambda model, explicit, synthetic=False: tmp_path / "dummy.pt")
    monkeypatch.setattr(
        mod,
        "_load_model_params",
        lambda args, device, weights_path: (
            mod._of3_reduced_params(rel, seed=args.seed, blocks=2).to(device=device),
            mod.OpenFold3Config(release=rel),
        ),
    )

    out_path = tmp_path / "openfold3_inputs_e2e.json"
    rc = mod.main([
        "--model", "openfold3",
        "--inputs", ",".join(str(p) for p in paths),
        "--arms", "control_bf16,resfold_mxfp8_head_mixed",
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
    assert payload["all_passed"] is True
    assert payload["provenance"]["inputs"] == [str(p) for p in paths]
    assert set(payload["lengths"]) == {"16", "24"}
    assert payload["lengths"]["16"]["input"] == str(paths[0])
    assert payload["lengths"]["24"]["input"] == str(paths[1])
    assert payload["lengths"]["16"]["arms"]["resfold_mxfp8_head_mixed"]["passed"] is True
    assert payload["lengths"]["24"]["arms"]["resfold_mxfp8_head_mixed"]["passed"] is True
