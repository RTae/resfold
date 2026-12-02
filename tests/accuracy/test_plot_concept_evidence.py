"""Real-matplotlib tests for benchmarks/figures/plot_concept_evidence.py.

Run with:
    uv run pytest -v tests/accuracy/test_plot_concept_evidence.py
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def pce(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_concept_evidence")
    yield module
    module.plt.close("all")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_synthetic_data_root(root: Path, pce) -> Path:
    """Create a complete synthetic 5-file Gate 42 + Gate 58 dataset matching the audited JSON schemas."""
    gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    cell_tokens = {
        "L1/starting": 1872,
        "L1/ending": 1872,
        "9RVY/starting": 3708,
        "9RVY/ending": 3708,
        "9GK2/starting": 7776,
        "9GK2/ending": 7776,
    }

    def _bias_arms_l1s() -> dict:
        out: dict[str, dict] = {}
        series = {
            "nvfp4_1x16": [50.0, 49.5, 48.8, 47.0, 43.0, 38.5],
            "mxfp8_1x32": [16.0, 15.6, 15.2, 14.5, 12.8, 10.4],
            "fp8_e4m3_1x32": [12.5, 12.1, 11.8, 11.4, 10.1, 8.5],
        }
        fracs = [0.0, 0.0051, 0.0102, 0.0205, 0.0502, 0.1008]
        for fmt, vals in series.items():
            out[fmt] = {"residual_frac": fracs[0], "p999_ratio": vals[0]}
            for suf, frac, val in zip(pce.ORACLE_SUFFIXES, fracs[1:], vals[1:]):
                out[f"{fmt}__oracle_err_{suf}"] = {"residual_frac": frac, "p999_ratio": val}
        return out

    cells_42a = []
    cells_42b = []
    for idx, (cell_name, _) in enumerate(pce.CELL_SPEC):
        ntok = cell_tokens[cell_name]
        c42a = {
            "cell": cell_name,
            "shape": {"sample_rows": 32, "heads": 4, "bucket_n": ntok, "valid_tokens": ntok, "dim": 32},
            "anatomy": {
                "bias": {
                    "kurtosis": round(2.06 + 0.02 * idx, 2),
                    "max_over_p99": round(1.24 + 0.07 * idx, 2),
                    "group_1x32_range_max": round(84.5 + 3.0 * idx, 2),
                }
            },
            "bias_arms": _bias_arms_l1s() if cell_name == "L1/starting" else {},
            "projection_k128": {
                "bf16_op": {"median": 0.0036},
                "arms": {
                    "nvfp4_1x16": {"vs_bf16_op_med": 31.0},
                    "nvfp4_1x16_both_res02_abs": {"vs_bf16_op_med": 30.2},
                    "nvfp4_1x16_both_res05_abs": {"vs_bf16_op_med": 29.4},
                },
            },
        }
        cells_42a.append(c42a)

        c42b = {
            "cell": cell_name,
            "shape": {"sample_rows": 32, "heads": 4, "bucket_n": ntok, "valid_tokens": ntok, "dim": 32},
            "qk_arms": {
                "qk_mxfp8_kmean_smooth_had": {"p999_ratio": round(6.5 + 1.0 * idx, 3)},
                "qk_nvfp4_kmean_smooth_had": {"p999_ratio": round(28.0 + 3.2 * idx, 3)},
            },
            "pv_arms": {
                "pv_mxfp8_naxis_smoothv": {"p999_ratio": round(6.0 + 0.9 * idx, 3)},
                "pv_bf16p_nvfp4v_naxis_smoothv": {"p999_ratio": round(13.0 + 5.0 * idx, 3)},
            },
        }
        cells_42b.append(c42b)

    g42a = {
        "gate": "gate42-pair-outlier-microscaling",
        "gpu_name": gpu,
        "sf_card_bus": "00000000:38:00.0",
        "cells": cells_42a,
    }
    g42b = {
        "gate": "gate42b-pair-scaling",
        "gpu_name": gpu,
        "sf_card_bus": "",
        "cells": cells_42b,
    }

    def _b3_arm(pcie: float, mean_lddt: float, bond: int | None, angle: int | None, s4: float | None = None) -> dict:
        samples = [{"lddt": mean_lddt} for _ in range(5)]
        if s4 is not None:
            samples[4]["lddt"] = s4
        geom = None if bond is None else {"max_bond_outliers": bond, "max_angle_outliers": angle}
        return {
            "mean_lddt": mean_lddt,
            "top_ranking_score": 0.72,
            "samples": samples,
            "geometry": geom,
            "telemetry": {"eff_pcie_vs_bf16_pct": pcie},
        }

    shared_58 = {
        "gpu_name": gpu,
        "sf_card_bus": "00000000:38:00.0",
        "matmul_precision": "high",
        "seed": 1,
        "num_recycles": 10,
        "num_samples": 5,
        "num_steps": 200,
    }

    g58a2b3 = {
        "gate": "gate58_all_diffusion",
        **shared_58,
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "b3_arms": {
                    "control_bf16": _b3_arm(100.0, 0.8345, 0, 0),
                    "l_u2max_all200_nores": _b3_arm(0.0, 0.8315, 173, 16),
                    "u2max_3d_r12_t16_base": _b3_arm(1.14, 0.8352, 0, 0),
                    "u2max_3d_res_keep50": _b3_arm(0.57, 0.8346, 0, 0),
                    "u2max_3d_res_keep35": _b3_arm(0.40, 0.8345, 0, 0),
                },
            },
            "7NU0": {
                "valid_tokens": 918,
                "b3_arms": {
                    "control_bf16": _b3_arm(100.0, 0.9809, None, None),
                    "l_u2max_all200_nores": _b3_arm(0.0, 0.9649, None, None),
                    "u2max_3d_r12_t16_base": _b3_arm(2.36, 0.9762, None, None),
                    "u2max_3d_res_keep50": _b3_arm(1.18, 0.9724, None, None),
                    "u2max_3d_res_keep35": _b3_arm(0.825, 0.9703, None, None, s4=0.9554),
                    "u2max_3d_res_keep25": _b3_arm(0.589, 0.9696, None, None),
                    "u2max_3d_perblock_keep35": _b3_arm(0.826, 0.9724, None, None, s4=0.9667),
                },
            },
        },
    }

    def _b1_passes(dz_vals: list[float], r_on: int, trig: str, rhos: dict[int, float]) -> dict:
        rows = [{"pass": 0, "ef_active": False, "delta_z": None, "rho_prev": None, "trigger_reason": None}]
        for idx, dz in enumerate(dz_vals, start=1):
            ef_on = idx >= r_on
            rows.append(
                {
                    "pass": idx,
                    "ef_active": ef_on,
                    "delta_z": dz,
                    "rho_prev": rhos.get(idx),
                    "trigger_reason": trig if idx == r_on else ("fixed_r_on" if ef_on else None),
                }
            )
        return {"passes": rows, "r_on_effective": r_on, "trigger_reason": trig}

    g58b1 = {
        "gate": "gate58_b1_trunk",
        **shared_58,
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": {"mean_tm_score": 0.83922, "top_ranking_score": 0.7280, "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0}},
                    "neg_mxfp8_all11_no_ef": {"mean_tm_score": 0.81164, "top_ranking_score": 0.6350, "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0}},
                    "temp_ron4": {
                        "mean_tm_score": 0.8358,
                        "top_ranking_score": 0.7264,
                        "trunk_stats": _b1_passes([0.37, 0.27, 0.25, 0.38, 0.13, 0.11, 0.12, 0.11, 0.11, 0.11], 4, "fixed_r_on", {}),
                    },
                    "temp_adaptive_delta": {
                        "mean_tm_score": 0.8265,
                        "top_ranking_score": 0.7148,
                        "trunk_stats": _b1_passes(
                            [0.37, 0.27, 0.25, 0.22, 0.21, 0.22, 0.37, 0.13, 0.11, 0.11],
                            7,
                            "safety_floor",
                            {2: 1.0, 3: 0.72, 4: 0.67, 5: 0.59, 6: 0.573, 7: 0.587},
                        ),
                    },
                },
            },
            "7NU0": {
                "valid_tokens": 918,
                "arms": {
                    "temp_ron4": {
                        "mean_tm_score": 0.8698,
                        "top_ranking_score": 0.9495,
                        "trunk_stats": _b1_passes([0.23, 0.19, 0.19, 0.33, 0.10, 0.10, 0.09, 0.09, 0.09, 0.09], 4, "fixed_r_on", {}),
                    },
                    "temp_adaptive_delta": {
                        "mean_tm_score": 0.8731,
                        "top_ranking_score": 0.9474,
                        "trunk_stats": _b1_passes(
                            [0.23, 0.19, 0.19, 0.19, 0.19, 0.20, 0.33, 0.10, 0.09, 0.09],
                            7,
                            "safety_floor",
                            {2: 1.0, 3: 0.85, 4: 0.83, 5: 0.815, 6: 0.814, 7: 0.866},
                        ),
                    },
                },
            },
        },
    }

    def _b2_arm(tm: float, conf: float, r_on: int | None = None) -> dict:
        row = {
            "mean_tm_score": tm,
            "top_ranking_score": conf,
            "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0},
        }
        if r_on is not None:
            row["trunk_stats"] = {"r_on_effective": r_on, "trigger_reason": "safety_floor"}
        return row

    g58b2 = {
        "gate": "gate58_b2_trunk",
        **shared_58,
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": _b2_arm(0.83922, 0.7280),
                    "spatial_res_only_matched": _b2_arm(0.83286, 0.7122),
                    "spatial_rand_matched": _b2_arm(0.83386, 0.7097),
                    "spatial_dgram12_only": _b2_arm(0.84280, 0.7049),
                    "spatial_dgram12_union_res": _b2_arm(0.84250, 0.7036),
                    "spatial_mag_matched": _b2_arm(0.81748, 0.6960),
                    "unified_trunk_temp_spatial": _b2_arm(0.82720, 0.6897, r_on=7),
                },
            }
        },
    }

    _write_json(root / pce.GATE42A_REL, g42a)
    _write_json(root / pce.GATE42B_REL, g42b)
    _write_json(root / pce.GATE58A2B3_REL, g58a2b3)
    _write_json(root / pce.GATE58B1_REL, g58b1)
    _write_json(root / pce.GATE58B2_REL, g58b2)
    return root


def _assert_pdf_omits_header(pdf_path: Path, forbidden_fragments: list[str]) -> None:
    if shutil.which("pdftotext") is None:
        return
    txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
    for frag in forbidden_fragments:
        assert frag not in txt, f"{pdf_path.name} unexpectedly contains header text: {frag!r}"


def test_cli_help_succeeds():
    script = ROOT / "benchmarks" / "figures" / "plot_concept_evidence.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--data-root" in proc.stdout
    assert "--out-dir" in proc.stdout


def test_script_style_and_provenance_guards():
    script_text = (ROOT / "benchmarks" / "figures" / "plot_concept_evidence.py").read_text(encoding="utf-8")
    assert "\u2014" not in script_text
    assert re.search(r"#[0-9A-Fa-f]{6}\b", script_text) is None, "hardcoded hex color found; use fs.PALETTE"
    for req_call in ("fs.apply()", "fs.header(", "fs.settings(", "fs.save("):
        assert req_call in script_text


def test_render_all_synthetic_writes_nonempty_png_and_header_free_pdf(pce, tmp_path, monkeypatch):
    data_root = _make_synthetic_data_root(tmp_path / "data", pce)
    out_dir = tmp_path / "out"

    header_states: dict[str, list[bool]] = {}
    orig_savefig = pce.plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        p = Path(fname)
        head_vis = [t.get_visible() for t in fig.texts if t.get_gid() == pce.fs._HEADER_GID]
        header_states[p.name] = head_vis
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(pce.plt.Figure, "savefig", spy_savefig)

    paths = pce.render_all(data_root, out_dir)
    assert len(paths) == 4
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    expected_headers = {
        pce.STEM_GATE42_FAIL: [
            pce.TITLE_GATE42_FAIL,
            "RTX PRO 6000 Blackwell",
            "NVIDIA_TF32_OVERRIDE=0",
            "42B bus unset",
        ],
        pce.STEM_GATE58_ADAPTIVE: [
            pce.TITLE_GATE58_ADAPTIVE,
            "RTX PRO 6000 Blackwell",
            "matmul_precision=high",
            "analytic PCIe shares",
        ],
    }
    for stem, forbidden in expected_headers.items():
        assert header_states[f"{stem}.png"] == [True, True]
        assert header_states[f"{stem}.pdf"] == [False, False]
        _assert_pdf_omits_header(out_dir / f"{stem}.pdf", forbidden)


def test_extractors_reject_invalid_inputs(pce, tmp_path):
    data_root = _make_synthetic_data_root(tmp_path / "bad_data", pce)
    g42a = pce.load_json(data_root / pce.GATE42A_REL)
    g42b = pce.load_json(data_root / pce.GATE42B_REL)
    g58a2 = pce.load_json(data_root / pce.GATE58A2B3_REL)
    g58b1 = pce.load_json(data_root / pce.GATE58B1_REL)
    g58b2 = pce.load_json(data_root / pce.GATE58B2_REL)

    # GPU mismatch across Gate 42 JSONs and across Gate 58 JSONs.
    g42b_gpu = json.loads(json.dumps(g42b))
    g42b_gpu["gpu_name"] = "NVIDIA GeForce RTX 5090"
    with pytest.raises(ValueError, match="GPU mismatch"):
        pce.extract_gate42_fail(g42a, g42b_gpu)

    g58b2_gpu = json.loads(json.dumps(g58b2))
    g58b2_gpu["gpu_name"] = "NVIDIA H100 PCIe"
    with pytest.raises(ValueError, match="GPU mismatch"):
        pce.extract_gate58_adaptive(g58a2, g58b1, g58b2_gpu)

    # Missing cell in Gate 42A.
    g42a_drop = json.loads(json.dumps(g42a))
    g42a_drop["cells"] = [c for c in g42a_drop["cells"] if c["cell"] != "9GK2/ending"]
    with pytest.raises(ValueError, match="missing required AF3 cells"):
        pce.extract_gate42_fail(g42a_drop, g42b)

    # valid_tokens mismatch between 42A and 42B.
    g42b_tok = json.loads(json.dumps(g42b))
    g42b_tok["cells"][0]["shape"]["valid_tokens"] = 999
    with pytest.raises(ValueError, match="valid_tokens mismatch"):
        pce.extract_gate42_fail(g42a, g42b_tok)

    # Non-positive Gate 42B p999_ratio.
    g42b_zero = json.loads(json.dumps(g42b))
    g42b_zero["cells"][0]["qk_arms"]["qk_mxfp8_kmean_smooth_had"]["p999_ratio"] = 0.0
    with pytest.raises(ValueError, match="non-positive Gate 42B p999_ratio"):
        pce.extract_gate42_fail(g42a, g42b_zero)

    # Missing bias_arms key in L1/starting.
    g42a_nobias = json.loads(json.dumps(g42a))
    del g42a_nobias["cells"][0]["bias_arms"]["nvfp4_1x16__oracle_err_100pm"]
    with pytest.raises(ValueError, match="bias_arms missing keys"):
        pce.extract_gate42_fail(g42a_nobias, g42b)

    # Metadata mismatch across Gate 58 JSONs.
    g58b1_seed = json.loads(json.dumps(g58b1))
    g58b1_seed["seed"] = 99
    with pytest.raises(ValueError, match="metadata mismatch for 'seed'"):
        pce.extract_gate58_adaptive(g58a2, g58b1_seed, g58b2)

    # Missing 58-B3 arm on 7NU0.
    g58a2_noarm = json.loads(json.dumps(g58a2))
    del g58a2_noarm["targets"]["7NU0"]["b3_arms"]["u2max_3d_perblock_keep35"]
    with pytest.raises(ValueError, match="58-B3 7NU0 missing arm"):
        pce.extract_gate58_adaptive(g58a2_noarm, g58b1, g58b2)

    # Truncated 58-B1 pass trace.
    g58b1_short = json.loads(json.dumps(g58b1))
    g58b1_short["targets"]["L1"]["arms"]["temp_adaptive_delta"]["trunk_stats"]["passes"] = (
        g58b1_short["targets"]["L1"]["arms"]["temp_adaptive_delta"]["trunk_stats"]["passes"][:6]
    )
    with pytest.raises(ValueError, match="expected passes 1..10"):
        pce.extract_gate58_adaptive(g58a2, g58b1_short, g58b2)

    # Mismatched control_bf16 between 58-B1 and 58-B2.
    g58b2_ctrl = json.loads(json.dumps(g58b2))
    g58b2_ctrl["targets"]["L1"]["arms"]["control_bf16"]["mean_tm_score"] = 0.7000
    with pytest.raises(ValueError, match="control_bf16 mean_tm_score mismatch"):
        pce.extract_gate58_adaptive(g58a2, g58b1, g58b2_ctrl)

    # Non-zero outlier guard on dgram12_union_res before claiming 0/0 outliers.
    g58b2_bad_out = json.loads(json.dumps(g58b2))
    g58b2_bad_out["targets"]["L1"]["arms"]["spatial_dgram12_union_res"]["geometry"]["max_bond_outliers"] = 2
    bad_d2 = pce.extract_gate58_adaptive(g58a2, g58b1, g58b2_bad_out)
    pce.fs.apply()
    with pytest.raises(ValueError, match="expected 0/0 bond/angle outliers for dgram12 arms"):
        pce.draw_gate58_adaptive(bad_d2, tmp_path / "bad_out")


def test_real_gate42_and_gate58_jsons_exact_values_and_render(pce, tmp_path, capsys):
    required = [
        pce.DEFAULT_DATA_ROOT / rel
        for rel in (
            pce.GATE42A_REL,
            pce.GATE42B_REL,
            pce.GATE58A2B3_REL,
            pce.GATE58B1_REL,
            pce.GATE58B2_REL,
        )
    ]
    if not all(p.exists() for p in required):
        data_root = _make_synthetic_data_root(tmp_path / "synth", pce)
        paths = pce.render_all(data_root, tmp_path / "out_synth")
        assert len(paths) == 4
        return

    g42a = pce.load_json(pce.DEFAULT_DATA_ROOT / pce.GATE42A_REL)
    g42b = pce.load_json(pce.DEFAULT_DATA_ROOT / pce.GATE42B_REL)
    g58a2 = pce.load_json(pce.DEFAULT_DATA_ROOT / pce.GATE58A2B3_REL)
    g58b1 = pce.load_json(pce.DEFAULT_DATA_ROOT / pce.GATE58B1_REL)
    g58b2 = pce.load_json(pce.DEFAULT_DATA_ROOT / pce.GATE58B2_REL)

    # 1. Gate 42A/42B exact extracted numbers.
    d1 = pce.extract_gate42_fail(g42a, g42b)
    assert d1["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert d1["bus_42a"] == "38:00.0"
    assert d1["bus_42b"] == "bus unset"
    assert d1["target_tokens"] == {"L1": 1872, "9RVY": 3708, "9GK2": 7776}

    nv_pts = d1["bias_curves"]["nvfp4_1x16"]
    assert [p["ratio"] for p in nv_pts] == pytest.approx([52.541, 52.263, 51.600, 49.649, 45.200, 40.555], abs=1e-4)
    assert nv_pts[-1]["frac_pct"] == pytest.approx(10.081, abs=1e-3)

    mx_pts = d1["bias_curves"]["mxfp8_1x32"]
    assert [p["ratio"] for p in mx_pts] == pytest.approx([16.415, 15.991, 15.596, 15.094, 13.118, 10.780], abs=1e-4)

    fp_pts = d1["bias_curves"]["fp8_e4m3_1x32"]
    assert [p["ratio"] for p in fp_pts] == pytest.approx([12.602, 12.217, 11.979, 11.773, 10.462, 8.626], abs=1e-4)

    assert [p["ratio"] for p in d1["linear_k128"]] == pytest.approx([30.972, 30.302, 29.538], abs=1e-4)
    assert d1["anatomy"]["kurtosis_min"] == pytest.approx(2.06, abs=1e-3)
    assert d1["anatomy"]["kurtosis_max"] == pytest.approx(2.17, abs=1e-3)
    assert d1["anatomy"]["max_over_p99_min"] == pytest.approx(1.24, abs=1e-3)
    assert d1["anatomy"]["max_over_p99_max"] == pytest.approx(1.61, abs=1e-3)
    assert d1["anatomy"]["range_max_min"] == pytest.approx(84.15, abs=0.05)
    assert d1["anatomy"]["range_max_max"] == pytest.approx(100.41, abs=0.05)

    assert d1["series_ranges"]["qk_mxfp8"] == pytest.approx((6.060, 12.095), abs=1e-3)
    assert d1["series_ranges"]["pv_mxfp8"] == pytest.approx((5.854, 11.203), abs=1e-3)
    assert d1["series_ranges"]["qk_nvfp4"] == pytest.approx((27.731, 46.520), abs=1e-3)
    assert d1["series_ranges"]["pv_nvfp4"] == pytest.approx((12.557, 42.146), abs=1e-3)
    assert d1["global_min_ratio"] == pytest.approx(5.854, abs=1e-3)
    assert d1["global_max_ratio"] == pytest.approx(46.520, abs=1e-3)

    # 2. Gate 58-B3 / 58-B1 / 58-B2 exact extracted numbers.
    d2 = pce.extract_gate58_adaptive(g58a2, g58b1, g58b2)
    assert d2["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert d2["card_bus"] == "38:00.0"
    assert d2["matmul_precision"] == "high"
    assert d2["seed"] == 1
    assert (d2["samples"], d2["passes"], d2["steps"]) == (5, 11, 200)

    b3 = d2["b3"]
    assert b3["l1_keep50_cut_x"] == pytest.approx(1.9949, abs=1e-3)
    assert b3["l1_keep35_cut_x"] == pytest.approx(2.8479, abs=1e-3)
    assert (b3["l1_nores"]["bond_outliers"], b3["l1_nores"]["angle_outliers"]) == (173, 16)
    assert b3["l1_nores"]["d_mean_lddt"] == pytest.approx(-0.0030, abs=1e-5)
    assert b3["n7_perblock"]["pcie_pct"] == pytest.approx(0.8263, abs=1e-4)
    assert b3["n7_perblock_gain_mean"] == pytest.approx(0.00216, abs=1e-5)
    assert b3["n7_perblock_gain_s4"] == pytest.approx(0.0113, abs=1e-4)
    assert b3["n7_geom_skipped"] is True

    tr = d2["b1_traces"]
    assert tr["L1_adaptive"]["r_on_effective"] == 7
    assert tr["L1_adaptive"]["trigger_reason"] == "safety_floor"
    assert tr["L1_adaptive"]["rho_min"] == pytest.approx(0.5725, abs=1e-4)
    assert tr["L1_adaptive"]["floor_min"] == pytest.approx(0.21352, abs=1e-4)
    assert tr["L1_adaptive"]["floor_max"] == pytest.approx(0.26814, abs=1e-4)
    assert tr["7NU0_adaptive"]["r_on_effective"] == 7
    assert tr["7NU0_adaptive"]["rho_min"] == pytest.approx(0.8135, abs=1e-4)
    assert tr["7NU0_adaptive"]["floor_min"] == pytest.approx(0.18512, abs=1e-4)
    assert tr["7NU0_adaptive"]["floor_max"] == pytest.approx(0.19700, abs=1e-4)
    assert tr["L1_ron4"]["r_on_effective"] == 4
    assert tr["7NU0_ron4"]["r_on_effective"] == 4

    b2 = d2["b2_points"]
    assert b2["control_bf16"]["rank_conf"] == pytest.approx(0.7280, abs=1e-4)
    assert b2["spatial_rand_matched"]["rank_conf"] == pytest.approx(0.7097, abs=1e-4)
    assert b2["spatial_dgram12_only"]["mean_tm"] == pytest.approx(0.8428, abs=1e-4)
    assert b2["spatial_dgram12_only"]["rank_conf"] == pytest.approx(0.7049, abs=1e-4)
    assert b2["spatial_dgram12_union_res"]["mean_tm"] == pytest.approx(0.8425, abs=1e-4)
    assert b2["spatial_dgram12_union_res"]["rank_conf"] == pytest.approx(0.7036, abs=1e-4)
    assert b2["unified_trunk_temp_spatial"]["mean_tm"] == pytest.approx(0.8272, abs=1e-4)
    assert b2["unified_trunk_temp_spatial"]["rank_conf"] == pytest.approx(0.6897, abs=1e-4)
    assert b2["unified_trunk_temp_spatial"]["r_on_effective"] == 7
    assert b2["neg_mxfp8_all11_no_ef"]["mean_tm"] == pytest.approx(0.81164, abs=1e-4)
    assert b2["neg_mxfp8_all11_no_ef"]["rank_conf"] == pytest.approx(0.6350, abs=1e-4)

    # 3. End-to-end render of both figures from real audited JSONs.
    out_dir = tmp_path / "real_out"
    paths = pce.render_all(pce.DEFAULT_DATA_ROOT, out_dir)
    out_text = capsys.readouterr().out
    assert "52.541x" in out_text
    assert "46.520x" in out_text
    assert "keep50 cut=1.99x, keep35 cut=2.85x" in out_text
    assert "min_rho=0.5725" in out_text
    assert "min_rho=0.8135" in out_text
    assert "meanTM=0.84280, rank_conf=0.7049" in out_text

    assert len(paths) == 4
    expected_files = {
        f"{stem}.{ext}"
        for stem in (pce.STEM_GATE42_FAIL, pce.STEM_GATE58_ADAPTIVE)
        for ext in ("png", "pdf")
    }
    assert {p.name for p in paths} == expected_files
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    _assert_pdf_omits_header(
        out_dir / f"{pce.STEM_GATE42_FAIL}.pdf",
        [pce.TITLE_GATE42_FAIL, "RTX PRO 6000 Blackwell", "NVIDIA_TF32_OVERRIDE=0", "42B bus unset"],
    )
    _assert_pdf_omits_header(
        out_dir / f"{pce.STEM_GATE58_ADAPTIVE}.pdf",
        [pce.TITLE_GATE58_ADAPTIVE, "RTX PRO 6000 Blackwell", "matmul_precision=high", "analytic PCIe shares"],
    )
