"""CPU unit and CLI smoke tests for ``benchmarks/kernels/resfold_comm_bench.py``."""

from __future__ import annotations

import csv
import json

import pytest

from benchmarks.kernels import resfold_comm_bench as cb


def test_resfold_comm_bench_cli_cpu_smoke(tmp_path):
    out_json = tmp_path / "comm.json"
    out_csv = tmp_path / "comm.csv"

    rc = cb.main([
        "--tokens", "32",
        "--parts", "trunk,diffusion",
        "--trunk-arms", ",".join(cb.DEFAULT_TRUNK_ARMS),
        "--diff-arms", ",".join(cb.DEFAULT_DIFF_ARMS),
        "--backend", "torch",
        "--device", "cpu",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--samples", "1",
        "--blocks", "2",
        "--heads", "4",
        "--head-dim", "8",
        "--warmup", "0",
        "--repeats", "1",
        "--out-json", str(out_json),
        "--out-csv", str(out_csv),
    ])
    assert rc == 0
    assert out_json.is_file() and out_csv.is_file()

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["benchmark"] == "resfold_host_comm_bench"
    assert doc["config"]["tokens"] == [32]
    assert set(doc["trunk_z"]["32"].keys()) == set(cb.DEFAULT_TRUNK_ARMS)
    assert set(doc["diffusion_l"]["32"].keys()) == set(cb.DEFAULT_DIFF_ARMS)

    for arm in cb.DEFAULT_TRUNK_ARMS:
        rec = doc["trunk_z"]["32"][arm]
        assert rec["status"] == "fit"
        assert rec["wall_median_s"] > 0.0
        assert rec["overlap"] is (not arm.endswith("_no_overlap"))

    assert doc["trunk_z"]["32"]["bf16_resident"]["host_state_gib"] == 0.0
    assert doc["trunk_z"]["32"]["mxfp8_i4lo"]["gpu_state_gib"] > 0.0
    assert doc["trunk_z"]["32"]["mxfp8_i4lo"]["host_state_gib"] > 0.0

    for arm in cb.DEFAULT_DIFF_ARMS:
        rec = doc["diffusion_l"]["32"][arm]
        assert rec["status"] == "fit"
        assert rec["wall_median_s"] > 0.0
        assert rec["overlap"] is (not arm.endswith("_no_overlap"))
        assert "low_noise" in rec and "high_noise" in rec

    assert doc["diffusion_l"]["32"]["u2max_3d"]["active_tile_frac"] is not None
    assert len(doc["e2e_summary"]) == 5

    with out_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(cb.DEFAULT_TRUNK_ARMS) + len(cb.DEFAULT_DIFF_ARMS)
    assert {r["part"] for r in rows} == {"trunk", "diffusion"}


def test_build_e2e_summary_projects_blocks_and_waits():
    trunk_rows = {
        "2048": {
            "bf16_offload": {
                "status": "fit",
                "wall_median_s": 0.1,
                "exposed_wait_s": 0.04,
                "quant_s": 0.0,
                "total_gib": 0.5,
            },
            "mxfp8_i4lo": {
                "status": "fit",
                "wall_median_s": 0.08,
                "exposed_wait_s": 0.004,
                "quant_s": 0.005,
                "total_gib": 0.0625,
            },
        }
    }
    diff_rows = {
        "2048": {
            "bf16_offload": {
                "status": "fit",
                "wall_median_s": 12.0,
                "exposed_wait_s": 5.0,
                "cpu_pack_s": 0.1,
                "total_gib": 60.0,
            },
            "head_mixed": {
                "status": "fit",
                "wall_median_s": 7.0,
                "exposed_wait_s": 0.5,
                "cpu_pack_s": 0.4,
                "total_gib": 1.2,
            },
        }
    }
    rows = cb.build_e2e_summary([2048], trunk_rows, diff_rows)
    by_cfg = {r["config"]: r for r in rows}
    assert set(by_cfg.keys()) == {"bf16_offload", "resfold_mxfp8_head_mixed"}

    hm = by_cfg["resfold_mxfp8_head_mixed"]
    scale = cb.AF3_BLOCKS * cb.AF3_PASSES
    assert hm["trunk_wall_s_R"] == pytest.approx(scale * 0.08, abs=1e-3)
    assert hm["e2e_exposed_wait_s_R"] == pytest.approx(scale * 0.004 + 0.5, abs=1e-3)
    assert hm["trunk_quant_s_R"] == pytest.approx(scale * 0.005, abs=1e-3)
    assert hm["diff_cpu_pack_s_R"] == pytest.approx(0.4, abs=1e-3)
    assert hm["e2e_pcie_gib_R"] == pytest.approx(scale * 0.0625 + 1.2, abs=1e-3)


def test_nvidia_smi_target_maps_sf_card_bus_and_cuda_visible_devices(monkeypatch):
    monkeypatch.setenv("SF_CARD_BUS", "00000000:38:00.0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    assert cb._nvidia_smi_target(0) == "00000000:38:00.0"
    assert cb._nvidia_smi_target(1) == "3"

    monkeypatch.delenv("SF_CARD_BUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    assert cb._nvidia_smi_target(0) == "1"
    assert cb._nvidia_smi_target(1) == "3"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
    assert cb._nvidia_smi_target(0) == "GPU-abc"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert cb._nvidia_smi_target(0) == "0"
    assert cb._nvidia_smi_target(2) == "2"
