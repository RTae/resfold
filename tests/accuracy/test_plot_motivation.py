"""Real-matplotlib tests for benchmarks/figures/plot_motivation.py.

Run with:
    uv run pytest -v tests/accuracy/test_plot_motivation.py
"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def pmot(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_motivation")
    yield module
    module.plt.close("all")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_arm(
    rank: float,
    mean_tm: float,
    mean_lddt: float,
    max_b: int | None = 0,
    max_a: int | None = 0,
) -> dict:
    if max_b is None:
        geom = {}
    else:
        geom = {
            "max_bond_outliers": max_b,
            "max_angle_outliers": max_a,
            "per_sample": {
                str(i): {
                    "bond_distance_outliers": {"affected": max_b if i == 0 else 0},
                    "bond_angle_outliers": {"affected": max_a if i == 0 else 0},
                }
                for i in range(5)
            },
        }
    return {
        "top_ranking_score": rank,
        "mean_tm_score": mean_tm,
        "mean_lddt": mean_lddt,
        "geometry": geom,
    }


def _make_synthetic_data_root(root: Path, pmot) -> Path:
    gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    hw = {
        "cuda": True,
        "gpu_name": gpu,
        "sf_card_bus": "00000000:38:00.0",
    }

    def _pzl_drift_row(drift: float, pearson_r: float, jaccard: float) -> dict:
        return {
            "final_drift_rel_l2": drift,
            "final_dgram12_pearson_r": pearson_r,
            "final_dgram12_pair_jaccard": jaccard,
            "pass_trace": [{"pass": p, "exact_pass_drift_rel_l2": drift} for p in range(11)],
            "block_drift_trace": [
                {"global_block": 0, "pass": 0, "block": 0, "rel_l2_sampled": drift * 0.1},
                {"global_block": 527, "pass": 10, "block": 47, "rel_l2_sampled": drift},
            ],
        }

    outlier_doc = {
        "probe": "pair_zl_outlier_probe",
        "gpu_name": gpu,
        "num_recycles": 10,
        "num_steps": 200,
        "targets": {
            "L1": {
                "target": "L1",
                "valid_tokens": 1872,
                "part_b_trunk_z_drift": {
                    "int4_plain": _pzl_drift_row(1.56, 0.072, 0.022),
                    "int4_per_channel": _pzl_drift_row(6.90, 0.033, 0.024),
                    "int4_hadamard": _pzl_drift_row(1.18, 0.145, 0.022),
                    "int4_sparse_abs_5pct": _pzl_drift_row(0.37, 0.991, 0.784),
                    "mxfp8_plain": _pzl_drift_row(0.39, 0.989, 0.700),
                    "mxfp8_per_channel": _pzl_drift_row(0.375, 0.982, 0.864),
                    "mxfp8_hadamard": _pzl_drift_row(0.43, 0.992, 0.832),
                    "mxfp8_sparse_abs_1pct": _pzl_drift_row(0.398, 0.996, 0.774),
                    "mxfp8_sparse_abs_5pct": _pzl_drift_row(0.123, 0.9996, 0.968),
                    "mxfp8_int4_ef": _pzl_drift_row(0.0945, 0.9998, 0.978),
                },
                "part_b_diffusion_l": {
                    "step": 180,
                    "t_hat": 0.1264,
                    "baselines": {
                        "int4_plain": {"mean_attn_mse": 0.0023, "mean_peak_logit_mae": 0.017, "mean_keep_frac": 0.0},
                        "int4_hadamard_32": {"mean_attn_mse": 0.0165, "mean_peak_logit_mae": 0.314, "mean_keep_frac": 0.0},
                        "mxfp4_plain": {"mean_attn_mse": 0.0193, "mean_peak_logit_mae": 0.418, "mean_keep_frac": 0.0},
                        "mxfp4_hadamard_32": {"mean_attn_mse": 0.0131, "mean_peak_logit_mae": 0.314, "mean_keep_frac": 0.0},
                        "mxfp4_sparse_abs_1pct": {"mean_attn_mse": 0.0041, "mean_peak_logit_mae": 0.140, "mean_keep_frac": 0.01},
                        "mxfp4_sparse_abs_5pct": {"mean_attn_mse": 0.0033, "mean_peak_logit_mae": 0.103, "mean_keep_frac": 0.05},
                        "u2_max_plain": {"mean_attn_mse": 0.0169, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.0},
                        "u2_max_sparse_abs_1pct": {"mean_attn_mse": 0.0065, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.01},
                        "u2_max_sparse_abs_5pct": {"mean_attn_mse": 0.0054, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.05},
                        "u2_max_3d_int4_15pct": {"mean_attn_mse": 0.00109, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.15},
                        "u2_max_3d_int4_25pct": {"mean_attn_mse": 0.00037, "mean_peak_logit_mae": 0.0, "mean_keep_frac": 0.25},
                    },
                },
            }
        },
    }
    _write_json(root / pmot.OUTLIER_REL, outlier_doc)

    g57a = {
        "gate": "gate57_trunk_split_mantissa",
        "gpu_name": gpu,
        "seed": 1,
        "num_recycles": 10,
        "num_samples": 5,
        "num_steps": 200,
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": _make_arm(0.7284, 0.8398, 0.8346, 0, 0),
                    "z_i4hi_i4lo_sub_restore": _make_arm(0.6678, 0.8377, 0.8331, 0, 0),
                    "z_i4hi_i8lo_sub_restore": _make_arm(0.7302, 0.8390, 0.8345, 0, 0),
                    "z_mxfp8_i4lo_sub_restore": _make_arm(0.7356, 0.8395, 0.8346, 0, 0),
                    "z_mxfp8_i4lo_sub_ef": _make_arm(0.7363, 0.8401, 0.8345, 0, 0),
                },
            }
        },
    }
    g52a = {
        "gate": "gate52_a",
        "gpu_name": gpu,
        "part_a_trunk": {
            "L1": {
                "arms": {
                    "z_int4_sub_no_ef": _make_arm(-99.4592, 0.0514, 0.1488, None, None),
                    "z_mxfp8_sub_no_ef": _make_arm(0.6292, 0.8149, 0.8301, 0, 0),
                }
            }
        },
    }
    g51 = {
        "gate": "gate51_mx_decdec",
        "gpu_name": gpu,
        "targets": {
            "L1": {
                "arms": {
                    "l_mxfp4_all200_nores": _make_arm(0.6261, 0.8177, 0.8032, 1868, 390),
                    "l_nvfp4_all200_nores": _make_arm(0.7195, 0.8384, 0.8356, 17, 0),
                }
            }
        },
    }
    g52b = {
        "gate": "gate52_b",
        "gpu_name": gpu,
        "part_b_diffusion": {
            "L1": {
                "arms": {
                    "l_u2max_all200_nores": _make_arm(0.6927, 0.8312, 0.8317, 170, 13),
                    "l_int3_all200_nores": _make_arm(0.7139, 0.8436, 0.8334, 2, 0),
                }
            }
        },
    }
    g56 = {
        "gate": "gate56_e2e",
        "gpu_hw_state": hw,
        "n_valid": 1872,
        "arms": {
            "real_v2_int4_tf32": _make_arm(0.7260, 0.8380, 0.8341, 0, 0),
            "real_v2_u2max_3d_tf32": _make_arm(0.7143, 0.8362, 0.8353, 0, 0),
        },
    }
    e2e = {
        "benchmark": "e2e_split_mantissa_L1",
        "gpu_hw_state": hw,
        "n_valid": 1872,
        "seed": 1,
        "num_recycles": 10,
        "num_samples": 5,
        "num_steps": 200,
        "arms": {
            "control_bf16": _make_arm(0.7279, 0.8392, 0.8347, 0, 0),
            "e2e_mxfp8_i4ef__diff_int4": _make_arm(0.7334, 0.8356, 0.8338, 0, 0),
            "e2e_mxfp8_i4ef__diff_u2max3d": _make_arm(0.7174, 0.8364, 0.8346, 0, 0),
            "e2e_i4_i8res__diff_u2max3d": _make_arm(0.7132, 0.8365, 0.8352, 0, 0),
        },
    }
    _write_json(root / pmot.s12.GATE57A_REL, g57a)
    _write_json(root / pmot.s12.GATE52A_REL, g52a)
    _write_json(root / pmot.s12.GATE51_REL, g51)
    _write_json(root / pmot.s12.GATE52B_REL, g52b)
    _write_json(root / pmot.s12.GATE56_REL, g56)
    _write_json(root / pmot.s12.E2E_29333_REL, e2e)

    def _drift_arm(n_passes: int, bpp: int, final_drift: float, pearson_key: str, pearson_r: float, pt_scale: float) -> dict:
        trace = []
        gidx = 0
        for p in range(n_passes):
            for b in range(bpp):
                val = final_drift * (0.2 + 0.8 * ((b + 1) / bpp))
                trace.append({"global_block": gidx, "pass": p, "block": b, "rel_l2_sampled": round(val, 5)})
                gidx += 1
        pass_trace = []
        for p in range(n_passes):
            row = {"pass": p, "exact_pass_drift_rel_l2": round(final_drift * (0.9 + 0.1 * ((p + 1) / n_passes)), 5)}
            if p == n_passes - 1:
                row[pearson_key] = pearson_r
            pass_trace.append(row)
        base_sub = 0.04 if final_drift > 1.0 else 0.01
        return {
            "block_drift_trace": trace,
            "pass_trace": pass_trace,
            "subop_quant_rel_l2_mean": {
                "trimul_out": base_sub,
                "trimul_in": base_sub * 1.05,
                "triattn_start": base_sub * 1.02,
                "triattn_end": base_sub * 0.93,
                "pair_transition": base_sub * pt_scale,
            },
        }

    def _af3_updates(peak: float) -> list[float]:
        u = [0.05] * 46 + [0.35, peak]
        u[26] = 0.045
        return u

    g58a1 = {
        "gate": "gate58_a1_trunk",
        "gpu_name": gpu,
        "num_recycles": 10,
        "num_samples": 5,
        "num_steps": 200,
        "scaling_o_inv_n": {
            "targets": ["7NU0", "R2", "L1", "7suc", "9rvy"],
            "valid_tokens": [918, 1012, 1872, 2748, 3708],
            "r12_tile_fracs": [0.25, 0.21, 0.12, 0.13, 0.045],
            "r16_tile_fracs": [0.34, 0.30, 0.17, 0.19, 0.062],
            "fit_r12": {"n_points": 5, "alpha": 1.013, "coeff": 254.28, "r2": 0.84},
            "fit_r16": {"n_points": 5, "alpha": 0.981, "coeff": 282.04, "r2": 0.79},
        },
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "clean_bf16": {"block_rel_update_mean": _af3_updates(2.50)},
                "drift_arms": {
                    "int4_sub_no_ef": _drift_arm(11, 48, 1.56, "final_dgram12_pearson_r", 0.072, 2.65),
                    "mxfp8_sub_no_ef": _drift_arm(11, 48, 0.39, "final_dgram12_pearson_r", 0.989, 2.08),
                    "mxfp8_i4lo_sub_ef": _drift_arm(11, 48, 0.094, "final_dgram12_pearson_r", 0.9998, 1.01),
                },
            },
            "9rvy": {
                "valid_tokens": 3708,
                "clean_bf16": {"block_rel_update_mean": _af3_updates(3.30)},
                "drift_arms": {},
            },
        },
    }

    fracs = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50, 1.00]

    def _sel_pts(mses: list[float]) -> list[dict]:
        return [
            {
                "target_frac": f,
                "actual_tile_frac": f,
                "mean_attn_mse": m,
                "mean_attn_rel_mse": m * 0.25,
                "mean_peak_logit_mae": 0.0,
            }
            for f, m in zip(fracs, mses)
        ]

    rng = np.random.default_rng(7)
    base_heads = np.exp(rng.normal(-6.0, 2.1, size=(24, 16)))

    def _head_block_sens(scale: float) -> tuple[dict, dict]:
        h_mat = base_heads * scale
        flat = np.sort(h_mat.ravel())[::-1]
        cum = np.cumsum(flat) / float(np.sum(flat))
        b_vec = np.mean(h_mat, axis=1)
        hs = {
            "num_slices": 384,
            "top20pct_mse_share": round(float(cum[int(round(0.20 * 384)) - 1]), 4),
            "top30pct_mse_share": round(float(cum[int(round(0.30 * 384)) - 1]), 4),
            "max_over_median_mse": round(float(np.max(flat) / np.median(flat)), 2),
            "spearman_r_proxy_vs_head_mse": 0.69,
            "le2_u2max_per_block_head_mse": h_mat.tolist(),
        }
        bs = {
            "le2_u2max_attn_mse": b_vec.tolist(),
            "spearman_r_proxy_vs_attn_mse": 0.14,
        }
        return hs, bs

    def _win_arm(bond: int, angle: int, rank: float, lddt: float, hits: int = 100) -> dict:
        return {
            "mean_lddt": lddt,
            "top_ranking_score": rank,
            "geometry": {"max_bond_outliers": bond, "max_angle_outliers": angle, "max_clashes": 25},
            "telemetry": {"window_hits": hits},
        }

    hs_7nu0, bs_7nu0 = _head_block_sens(1.0)
    hs_r2, bs_r2 = _head_block_sens(1.05)
    hs_l1, bs_l1 = _head_block_sens(0.95)

    g58a2 = {
        "gate": "gate58_all_diffusion",
        "gpu_name": gpu,
        "num_recycles": 10,
        "num_samples": 5,
        "num_steps": 200,
        "targets": {
            "7NU0": {"valid_tokens": 918, "a2_curves": {"head_sensitivity_384": hs_7nu0, "block_sensitivity_24": bs_7nu0}},
            "R2": {"valid_tokens": 1012, "a2_curves": {"head_sensitivity_384": hs_r2, "block_sensitivity_24": bs_r2}},
            "L1": {
                "valid_tokens": 1872,
                "a2_curves": {
                    "selector_curves": {
                        "le2": {
                            "step": 180,
                            "t_hat": 0.1264,
                            "selectors": {
                                "mag_abs_L": _sel_pts([0.017, 0.017, 0.017, 0.017, 0.017, 0.0168, 0.0165, 0.0001]),
                                "random": _sel_pts([0.017, 0.0165, 0.016, 0.0154, 0.0148, 0.0134, 0.0096, 0.0001]),
                                "seq_diag": _sel_pts([0.017, 0.0041, 0.0028, 0.0022, 0.0017, 0.0012, 0.0008, 0.0001]),
                                "geom_3d": _sel_pts([0.017, 0.0045, 0.0027, 0.0017, 0.0011, 0.00037, 0.00013, 0.0001]),
                                "geom_3d_x_res": _sel_pts([0.017, 0.0040, 0.0025, 0.0016, 0.0009, 0.00032, 0.000127, 0.0001]),
                            },
                        }
                    },
                    "representation_pareto_le2": {
                        "int2_alone": [{"target_frac": 0.0, "eff_total_bits_low_sigma": 2.5, "mean_attn_mse": 0.0536, "mean_peak_logit_mae": 0.11}],
                        "int4_alone": [{"target_frac": 0.0, "eff_total_bits_low_sigma": 4.5, "mean_attn_mse": 0.0023, "mean_peak_logit_mae": 0.017}],
                        "u2_max_plus_int4": [
                            {"target_frac": 0.0, "eff_total_bits_low_sigma": 3.0, "mean_attn_mse": 0.0169, "mean_peak_logit_mae": 0.0},
                            {"target_frac": 0.05, "eff_total_bits_low_sigma": 3.225, "mean_attn_mse": 0.0025, "mean_peak_logit_mae": 0.0},
                            {"target_frac": 0.25, "eff_total_bits_low_sigma": 4.125, "mean_attn_mse": 0.00032, "mean_peak_logit_mae": 0.0},
                            {"target_frac": 0.50, "eff_total_bits_low_sigma": 5.25, "mean_attn_mse": 0.00013, "mean_peak_logit_mae": 0.0},
                            {"target_frac": 1.00, "eff_total_bits_low_sigma": 7.50, "mean_attn_mse": 0.000095, "mean_peak_logit_mae": 0.0},
                        ],
                        "u2_max_plus_bf16": [
                            {"target_frac": 0.0, "eff_total_bits_low_sigma": 3.0, "mean_attn_mse": 0.0169, "mean_peak_logit_mae": 0.0},
                            {"target_frac": 0.10, "eff_total_bits_low_sigma": 4.6, "mean_attn_mse": 0.00156, "mean_peak_logit_mae": 0.0},
                            {"target_frac": 0.25, "eff_total_bits_low_sigma": 7.0, "mean_attn_mse": 0.00022, "mean_peak_logit_mae": 0.0},
                            {"target_frac": 1.00, "eff_total_bits_low_sigma": 19.0, "mean_attn_mse": 0.0, "mean_peak_logit_mae": 0.0},
                        ],
                        "mxfp4_plus_int4": [
                            {"target_frac": 0.0, "eff_total_bits_low_sigma": 4.25, "mean_attn_mse": 0.0193, "mean_peak_logit_mae": 0.418},
                            {"target_frac": 0.10, "eff_total_bits_low_sigma": 4.70, "mean_attn_mse": 0.00096, "mean_peak_logit_mae": 0.138},
                            {"target_frac": 0.50, "eff_total_bits_low_sigma": 6.50, "mean_attn_mse": 0.00035, "mean_peak_logit_mae": 0.062},
                        ],
                    },
                    "head_sensitivity_384": hs_l1,
                    "block_sensitivity_24": bs_l1,
                },
                "a2_single_window_folds": {
                    "win_gt32_u2max": _win_arm(0, 0, 0.7282, 0.8348, 605),
                    "win_16_32_u2max": _win_arm(0, 1, 0.7286, 0.8345, 55),
                    "win_8_16_u2max": _win_arm(0, 0, 0.7260, 0.8347, 50),
                    "win_2_8_u2max": _win_arm(0, 0, 0.7125, 0.8348, 90),
                    "win_le2_u2max": _win_arm(175, 13, 0.7218, 0.8335, 200),
                },
                "b3_arms": {
                    "control_bf16": _win_arm(0, 0, 0.7280, 0.8345, 0),
                    "l_u2max_all200_nores": _win_arm(173, 16, 0.6905, 0.8315, 1000),
                },
            },
        },
    }

    def _b2_diff(r12_frac: float, scale: float) -> dict:
        return {
            "capture_step": 177,
            "capture_t_hat": 0.0774,
            "capture_step_r12_tile_frac": r12_frac,
            "diffusion_token_bias_level2": {
                "int2_1x32": {"mean_tile_frac": 0.0, "mean_attn_mse": 0.020, "mean_peak_logit_mae": 0.09},
                "mxfp4_1x32": {"mean_tile_frac": 0.0, "mean_attn_mse": 0.005, "mean_peak_logit_mae": 0.26},
                "u2_max_1x32": {"mean_tile_frac": 0.0, "mean_attn_mse": 0.007, "mean_peak_logit_mae": 0.0},
                "u2_max_int4_mag_matched": {"mean_tile_frac": r12_frac, "mean_attn_mse": 0.0045 * scale, "mean_peak_logit_mae": 0.0},
                "u2_max_int4_rand_matched": {"mean_tile_frac": r12_frac, "mean_attn_mse": 0.0035 * scale, "mean_peak_logit_mae": 0.0},
                "u2_max_int4_seq_matched": {"mean_tile_frac": r12_frac, "mean_attn_mse": 0.00011 * scale, "mean_peak_logit_mae": 0.0},
                "u2_max_int4_3d_r12": {"mean_tile_frac": r12_frac, "mean_attn_mse": 0.0001 * scale, "mean_peak_logit_mae": 0.0},
            },
        }

    b2_updates = [0.07] * 62 + [0.25, 0.73]
    b2_updates[5] = 0.045
    b2_pass_trace = [{"pass": p} for p in range(4)]
    g58c = {
        "gate": "gate58_c_boltz2",
        "gpu_name": gpu,
        "num_steps": 200,
        "scaling_o_inv_n": {
            "targets": ["protein", "complex", "smoke_n1024"],
            "valid_tokens": [40, 253, 1024],
            "r12_tile_fracs": [1.0, 0.619, 0.109],
            "r16_tile_fracs": [1.0, 0.756, 0.143],
        },
        "targets": {
            "complex": {
                "valid_tokens": 253,
                "clean_bf16_trunk": {"pass_trace": b2_pass_trace, "block_rel_update_mean": b2_updates},
                "trunk_drift_arms": {},
                "diffusion": _b2_diff(0.625, 1.0),
            },
            "smoke_n1024": {
                "valid_tokens": 1024,
                "clean_bf16_trunk": {"pass_trace": b2_pass_trace, "block_rel_update_mean": b2_updates},
                "trunk_drift_arms": {
                    "int4_sub_no_ef": _drift_arm(4, 64, 1.58, "final_distogram_contact_pearson_r", 0.29, 2.11),
                    "mxfp8_sub_no_ef": _drift_arm(4, 64, 0.58, "final_distogram_contact_pearson_r", 0.886, 1.56),
                    "mxfp8_i4lo_sub_ef": _drift_arm(4, 64, 0.093, "final_distogram_contact_pearson_r", 0.9997, 1.01),
                },
                "diffusion": _b2_diff(0.109, 1.8),
            },
        },
    }
    _write_json(root / pmot.g58.GATE58A1_REL, g58a1)
    _write_json(root / pmot.g58.GATE58A2B3_REL, g58a2)
    _write_json(root / pmot.g58.GATE58C_REL, g58c)
    return root


def test_stems_and_titles(pmot) -> None:
    assert len(pmot.STEMS) == 14
    assert len(set(pmot.STEMS)) == 14
    assert set(pmot.TITLES) == set(pmot.STEMS)
    for stem, title in pmot.TITLES.items():
        assert title and len(title) <= 68, (stem, title)


def test_extract_and_render_all_14_header_free_pdfs(pmot, tmp_path: Path) -> None:
    data_root = _make_synthetic_data_root(tmp_path / "data", pmot)
    out_dir = tmp_path / "figs"

    data = pmot.extract_all(data_root)
    assert data["pzl"]["trunk"]["by_key"]["mxfp8_int4_ef"]["pearson_r"] == pytest.approx(0.9998)
    assert data["s12"]["diff_rows"][0]["total_bond"] == 1868
    assert data["selectors"]["ratios_25"]["mag_vs_3dres"] == pytest.approx(52.5, rel=0.05)

    out_paths = pmot.main(["--data-root", str(data_root), "--out-dir", str(out_dir)])
    assert len(out_paths) == 28

    pdftotext = shutil.which("pdftotext")
    for stem in pmot.STEMS:
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 15_000, f"missing/small PNG: {png}"
        assert pdf.is_file() and pdf.stat().st_size > 4_000, f"missing/small PDF: {pdf}"
        if pdftotext:
            text = subprocess.check_output([pdftotext, str(pdf), "-"], text=True)
            assert pmot.TITLES[stem] not in text, f"Header title leaked into PDF {stem}"
            assert "RTX PRO 6000" not in text, f"Subtitle leaked into PDF {stem}"
            assert sys.platform is not None
