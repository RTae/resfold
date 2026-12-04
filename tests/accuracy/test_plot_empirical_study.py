"""Real-matplotlib tests for benchmarks/figures/plot_empirical_study.py."""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def pes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_empirical_study")
    yield module
    module.plt.close("all")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_synthetic_data_root(root: Path, pes) -> Path:
    shared = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "sf_card_bus": "00000000:38:00.0",
        "matmul_precision": "high",
        "seed": 1,
        "num_recycles": 10,
        "num_samples": 5,
        "num_steps": 200,
    }

    def _b1_arm(mean_tm: float, rc: float, dz_list: list[float] | None, r_on: int | None, reason: str | None) -> dict:
        out: dict = {"mean_tm_score": mean_tm, "top_ranking_score": rc, "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0}}
        if dz_list is not None:
            passes = [{"pass": 0, "delta_z": None, "rho_prev": None, "ef_active": False}]
            for idx, dz in enumerate(dz_list, 1):
                rho = 1.0 if idx == 2 else (0.5725 if idx == 6 else (0.70 if 3 <= idx <= 7 else None))
                passes.append({"pass": idx, "delta_z": dz, "rho_prev": rho, "ef_active": idx >= (r_on or 99)})
            out["trunk_stats"] = {"passes": passes, "r_on_effective": r_on, "trigger_reason": reason}
        return out

    l1_ad_dz = [0.373, 0.268, 0.252, 0.220, 0.214, 0.219, 0.299, 0.145, 0.125, 0.118]
    l1_r4_dz = [0.373, 0.268, 0.252, 0.290, 0.150, 0.130, 0.120, 0.115, 0.112, 0.110]
    n7_ad_dz = [0.228, 0.193, 0.190, 0.186, 0.185, 0.197, 0.255, 0.118, 0.101, 0.095]
    n7_r4_dz = [0.228, 0.193, 0.190, 0.240, 0.132, 0.110, 0.102, 0.098, 0.096, 0.094]

    g58b1 = {
        **shared,
        "targets": {
            "L1": {
                "arms": {
                    "control_bf16": _b1_arm(0.8392, 0.7280, None, None, None),
                    "neg_mxfp8_all11_no_ef": _b1_arm(0.8116, 0.6350, l1_ad_dz, 99, "never"),
                    "temp_ron4": _b1_arm(0.8358, 0.7264, l1_r4_dz, 4, "fixed"),
                    "temp_adaptive_delta": _b1_arm(0.8265, 0.7148, l1_ad_dz, 7, "safety_floor"),
                }
            },
            "7NU0": {
                "arms": {
                    "control_bf16": _b1_arm(0.8842, 0.9544, None, None, None),
                    "temp_ron4": _b1_arm(0.8698, 0.9495, n7_r4_dz, 4, "fixed"),
                    "temp_adaptive_delta": _b1_arm(0.8731, 0.9474, n7_ad_dz, 7, "safety_floor"),
                }
            },
        },
    }
    _write_json(root / pes.GATE58B1_REL, g58b1)

    def _b2_arm(mean_tm: float, rc: float, act: float, r_on: int = 0) -> dict:
        out: dict = {"mean_tm_score": mean_tm, "top_ranking_score": rc, "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0}}
        if act < 1.0:
            out["trunk_stats"] = {
                "passes": [{"pass": p, "active_tile_frac": act} for p in range(11)],
                "r_on_effective": r_on,
                "trigger_reason": "safety_floor" if r_on else "fixed_r_on",
            }
        else:
            out["trunk_stats"] = {"matched_frac_source": None}
        return out

    g58b2 = {
        **shared,
        "targets": {
            "L1": {
                "arms": {
                    "control_bf16": _b2_arm(0.8392, 0.7280, 1.0),
                    "spatial_res_only_matched": _b2_arm(0.8329, 0.7122, 0.4091),
                    "spatial_rand_matched": _b2_arm(0.8339, 0.7097, 0.4091),
                    "spatial_dgram12_only": _b2_arm(0.8428, 0.7049, 0.2462),
                    "spatial_dgram12_union_res": _b2_arm(0.8425, 0.7036, 0.4091),
                    "spatial_mag_matched": _b2_arm(0.8175, 0.6960, 0.4091),
                    "unified_trunk_temp_spatial": _b2_arm(0.8272, 0.6897, 0.1290, r_on=7),
                }
            }
        },
    }
    _write_json(root / pes.GATE58B2_REL, g58b2)

    def _b3(pcie: float, mean_lddt: float, b: int | None, a: int | None, s4: float | None = None) -> dict:
        samples = [{"lddt": mean_lddt} for _ in range(5)]
        if s4 is not None:
            samples[4]["lddt"] = s4
        return {
            "mean_lddt": mean_lddt,
            "telemetry": {"eff_pcie_vs_bf16_pct": pcie},
            "geometry": None if b is None else {"max_bond_outliers": b, "max_angle_outliers": a},
            "samples": samples,
        }

    g58a2b3 = {
        **shared,
        "targets": {
            "L1": {
                "b3_arms": {
                    "control_bf16": _b3(100.0, 0.8345, 0, 0),
                    "l_u2max_all200_nores": _b3(0.0, 0.8315, 173, 16),
                    "u2max_3d_r12_t16_base": _b3(1.138, 0.8352, 0, 0),
                    "u2max_3d_res_keep50": _b3(0.571, 0.8346, 0, 0),
                    "u2max_3d_res_keep35": _b3(0.400, 0.8345, 0, 0),
                }
            },
            "7NU0": {
                "b3_arms": {
                    "control_bf16": _b3(100.0, 0.9809, None, None),
                    "l_u2max_all200_nores": _b3(0.0, 0.9649, None, None),
                    "u2max_3d_r12_t16_base": _b3(2.364, 0.9762, None, None),
                    "u2max_3d_res_keep50": _b3(1.181, 0.9724, None, None),
                    "u2max_3d_res_keep35": _b3(0.825, 0.9703, None, None, s4=0.9554),
                    "u2max_3d_res_keep25": _b3(0.589, 0.9696, None, None),
                    "u2max_3d_perblock_keep35": _b3(0.826, 0.9724, None, None, s4=0.9667),
                }
            },
        },
    }
    _write_json(root / pes.GATE58A2B3_REL, g58a2b3)

    g59a1 = {
        **shared,
        "targets": {
            "L1": {
                "arms": {
                    "control_bf16": _b3(100.0, 0.8345, 0, 0),
                    "u2max_3d_res_keep25": _b3(0.2851, 0.8347, 0, 0),
                    "u2max_3d_perblock_keep35": _b3(0.4000, 0.8339, 1, 0),
                }
            }
        },
    }
    _write_json(root / pes.GATE59A1_REL, g59a1)

    def _59b(tm: float, rc: float, clashes: float, ch_b: float, unf_b: float) -> dict:
        return {
            "mean_tm_score": tm,
            "top_ranking_score": rc,
            "geometry": {"mean_clashes": clashes, "max_bond_outliers": 0, "max_angle_outliers": 0},
            "analytic_budget": {"physical_b_per_blk_chained": ch_b, "physical_b_per_blk_unfused": unf_b},
        }

    g59b = {
        **shared,
        "gate57a_dense_sub_ef_anchor": {
            "targets": {
                "L1": {"mean_tm_score": 0.8401, "top_ranking_score": 0.7363, "mean_clashes": 10.8, "max_bond_outliers": 0, "max_angle_outliers": 0}
            }
        },
        "targets": {
            "L1": {
                "arms": {
                    "control_bf16": _59b(0.8392, 0.7280, 9.8, 144.0, 144.0),
                    "neg_mxfp8_all11_no_ef": _59b(0.8116, 0.6350, 21.6, 0.0, 0.0),
                    "subq_blk_ef_trans": _59b(0.8196, 0.6887, 13.8, 9.0, 9.0),
                    "subq_2x_trimul_trans": _59b(0.8235, 0.6600, 13.8, 18.0, 18.0),
                    "subq_depth_tiered_5_1": _59b(0.8368, 0.7108, 17.2, 18.0, 21.0),
                    "subq_depth_tiered_5_0": _59b(0.8147, 0.6350, 19.8, 12.0, 15.0),
                    "subq_depth_tiered_5_1_ron2": _59b(0.8218, 0.6799, 16.8, 14.7, 17.2),
                }
            },
            "7NU0": {
                "arms": {
                    k: _59b(0.88, 0.95, 0.0, 0.0, 0.0)
                    for k in (
                        "control_bf16",
                        "neg_mxfp8_all11_no_ef",
                        "subq_blk_ef_trans",
                        "subq_2x_trimul_trans",
                        "subq_depth_tiered_5_1",
                        "subq_depth_tiered_5_0",
                        "subq_depth_tiered_5_1_ron2",
                    )
                }
            },
        },
    }
    _write_json(root / pes.GATE59B_REL, g59b)
    return root


def test_render_all_empirical_synthetic_writes_four_pairs(tmp_path: Path, pes) -> None:
    data_root = _make_synthetic_data_root(tmp_path / "data", pes)
    out_dir = tmp_path / "figs"
    paths = pes.main(["--data-root", str(data_root), "--out-dir", str(out_dir)])
    assert len(paths) == 8

    pdftotext = shutil.which("pdftotext")
    for stem in pes.STEMS:
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000
        assert pdf.is_file() and pdf.stat().st_size > 8_000
        if pdftotext:
            txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert pes.TITLES[stem] not in txt, f"header leaked into {pdf}"
            assert "RTX PRO 6000" not in txt, f"subtitle leaked into {pdf}"


def test_extract_diffusion_pruning_checks_l1_control_mismatch(tmp_path: Path, pes) -> None:
    data_root = _make_synthetic_data_root(tmp_path / "data", pes)
    g58a2b3 = pes.load_json(data_root / pes.GATE58A2B3_REL)
    g59a1 = pes.load_json(data_root / pes.GATE59A1_REL)
    d = pes.extract_diffusion_pruning(g58a2b3, g59a1)
    assert d["l1_keep25_cut_x"] == pytest.approx(1.138 / 0.2851, rel=1e-4)
    assert d["l1_perblock"]["bond_outliers"] == 1

    g59a1["targets"]["L1"]["arms"]["control_bf16"]["mean_lddt"] = 0.8000
    with pytest.raises(ValueError, match="mean_lddt mismatch"):
        pes.extract_diffusion_pruning(g58a2b3, g59a1)


def test_render_all_real_autoresearch_smoke_if_present(tmp_path: Path, pes) -> None:
    real_root = ROOT / "autoresearch"
    if not (real_root / pes.GATE59B_REL).is_file():
        pytest.skip("real autoresearch Gate 58/59 JSONs not present")
    paths = pes.render_all(real_root, tmp_path)
    assert len(paths) == 8
    for p in paths:
        assert p.is_file() and p.stat().st_size > 8_000
