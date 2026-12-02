"""Real-matplotlib tests for benchmarks/figures/plot_gate58_motivation.py.

Run with:
    uv run pytest -v tests/accuracy/test_plot_gate58_motivation.py
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def pg58(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_gate58_motivation")
    yield module
    module.plt.close("all")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_synthetic_data_root(root: Path, pg58) -> Path:
    """Create a complete synthetic 3-file Gate 58 dataset matching the audited JSON schemas."""
    gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"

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
            "7NU0": {
                "valid_tokens": 918,
                "a2_curves": {"head_sensitivity_384": hs_7nu0, "block_sensitivity_24": bs_7nu0},
            },
            "R2": {
                "valid_tokens": 1012,
                "a2_curves": {"head_sensitivity_384": hs_r2, "block_sensitivity_24": bs_r2},
            },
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
                    "win_gt32_u2max": _win_arm(0, 0, 0.7282, 0.8348),
                    "win_16_32_u2max": _win_arm(0, 1, 0.7286, 0.8345),
                    "win_8_16_u2max": _win_arm(0, 0, 0.7260, 0.8347),
                    "win_2_8_u2max": _win_arm(0, 0, 0.7125, 0.8348),
                    "win_le2_u2max": _win_arm(175, 13, 0.7218, 0.8335),
                },
                "b3_arms": {
                    "control_bf16": _win_arm(0, 0, 0.7280, 0.8345),
                    "l_u2max_all200_nores": _win_arm(173, 16, 0.6905, 0.8315),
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
                "diffusion": _b2_diff(0.109, 1.5),
            },
        },
    }

    _write_json(root / pg58.GATE58A1_REL, g58a1)
    _write_json(root / pg58.GATE58A2B3_REL, g58a2)
    _write_json(root / pg58.GATE58C_REL, g58c)
    return root


def _assert_pdf_omits_header(pdf_path: Path, forbidden_fragments: list[str]) -> None:
    if shutil.which("pdftotext") is None:
        return
    txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
    for frag in forbidden_fragments:
        assert frag not in txt, f"{pdf_path.name} unexpectedly contains header text: {frag!r}"


def test_cli_help_succeeds():
    script = ROOT / "benchmarks" / "figures" / "plot_gate58_motivation.py"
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
    script_text = (ROOT / "benchmarks" / "figures" / "plot_gate58_motivation.py").read_text(encoding="utf-8")
    assert "\u2014" not in script_text
    assert re.search(r"#[0-9A-Fa-f]{6}\b", script_text) is None, "hardcoded hex color found; use fs.PALETTE"
    for absent_l1_arm in ("u2max_3d_res_keep25", "u2max_3d_perblock_keep35"):
        assert absent_l1_arm not in script_text


def test_render_all_synthetic_writes_nonempty_png_and_header_free_pdf(pg58, tmp_path, monkeypatch):
    data_root = _make_synthetic_data_root(tmp_path / "data", pg58)
    out_dir = tmp_path / "out"

    header_states: dict[str, list[bool]] = {}
    orig_savefig = pg58.plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        p = Path(fname)
        head_vis = [t.get_visible() for t in fig.texts if t.get_gid() == pg58.fs._HEADER_GID]
        header_states[p.name] = head_vis
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(pg58.plt.Figure, "savefig", spy_savefig)

    paths = pg58.render_all(data_root, out_dir)
    assert len(paths) == 8
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    expected_headers = {
        pg58.STEM_SELECTORS_PARETO: [pg58.TITLE_SELECTORS_PARETO, "RTX PRO 6000 Blackwell", "step 180"],
        pg58.STEM_SCALING_NOISE: [pg58.TITLE_SCALING_NOISE, "RTX PRO 6000 Blackwell", "Boltz-2: 4 trunk passes"],
        pg58.STEM_TRUNK_BOLTZ2: [pg58.TITLE_TRUNK_BOLTZ2, "RTX PRO 6000 Blackwell", "step 177"],
        pg58.STEM_GRANULARITY_SKEW: [pg58.TITLE_GRANULARITY_SKEW, "RTX PRO 6000 Blackwell", "7NU0, R2, L1, 9rvy"],
    }
    for stem, forbidden in expected_headers.items():
        assert header_states[f"{stem}.png"] == [True, True]
        assert header_states[f"{stem}.pdf"] == [False, False]
        _assert_pdf_omits_header(out_dir / f"{stem}.pdf", forbidden)


def test_extractors_reject_invalid_inputs(pg58, tmp_path):
    data_root = _make_synthetic_data_root(tmp_path / "bad_data", pg58)
    g1 = pg58.load_json(data_root / pg58.GATE58A1_REL)
    g2 = pg58.load_json(data_root / pg58.GATE58A2B3_REL)
    g3 = pg58.load_json(data_root / pg58.GATE58C_REL)

    # GPU mismatch across Gate 58 JSONs.
    g3_gpu = json.loads(json.dumps(g3))
    g3_gpu["gpu_name"] = "NVIDIA GeForce RTX 5090"
    with pytest.raises(ValueError, match="GPU mismatch"):
        pg58.extract_scaling_noise(g1, g2, g3_gpu)
    with pytest.raises(ValueError, match="GPU mismatch"):
        pg58.extract_trunk_boltz2(g1, g3_gpu)
    with pytest.raises(ValueError, match="GPU mismatch"):
        pg58.extract_granularity_skew(g1, g2, g3_gpu)

    # Missing selector and missing 25% point.
    g2_nosel = json.loads(json.dumps(g2))
    del g2_nosel["targets"]["L1"]["a2_curves"]["selector_curves"]["le2"]["selectors"]["mag_abs_L"]
    with pytest.raises(ValueError, match="missing selectors"):
        pg58.extract_selectors_pareto(g2_nosel)

    g2_no25 = json.loads(json.dumps(g2))
    g2_no25["targets"]["L1"]["a2_curves"]["selector_curves"]["le2"]["selectors"]["random"] = [
        p
        for p in g2_no25["targets"]["L1"]["a2_curves"]["selector_curves"]["le2"]["selectors"]["random"]
        if abs(p["target_frac"] - 0.25) > 1e-6
    ]
    with pytest.raises(ValueError, match="missing 25%"):
        pg58.extract_selectors_pareto(g2_no25)

    # Missing Boltz-2 target in scaling.
    g3_nob2 = json.loads(json.dumps(g3))
    g3_nob2["scaling_o_inv_n"]["targets"] = ["protein", "complex"]
    with pytest.raises(ValueError, match="missing required target"):
        pg58.extract_scaling_noise(g1, g2, g3_nob2)

    # Missing single-window fold.
    g2_nowin = json.loads(json.dumps(g2))
    del g2_nowin["targets"]["L1"]["a2_single_window_folds"]["win_le2_u2max"]
    with pytest.raises(ValueError, match="missing window"):
        pg58.extract_scaling_noise(g1, g2_nowin, g3)

    # Non-positive Boltz-2 diffusion MSE.
    g3_zero = json.loads(json.dumps(g3))
    g3_zero["targets"]["complex"]["diffusion"]["diffusion_token_bias_level2"]["int2_1x32"]["mean_attn_mse"] = 0.0
    with pytest.raises(ValueError, match="non-positive MSE"):
        pg58.extract_trunk_boltz2(g1, g3_zero)

    # Wrong block count in trunk updates and Lorenz validation.
    g1_short = json.loads(json.dumps(g1))
    g1_short["targets"]["L1"]["clean_bf16"]["block_rel_update_mean"] = [0.1] * 40
    with pytest.raises(ValueError, match="expected 48 AF3 trunk blocks"):
        pg58.extract_granularity_skew(g1_short, g2, g3)

    with pytest.raises(ValueError, match="Lorenz input"):
        pg58._lorenz_curve(np.array([-1.0, 2.0]))


def test_real_gate58_jsons_exact_values_and_render(pg58, tmp_path, capsys):
    required = [
        pg58.DEFAULT_DATA_ROOT / rel
        for rel in (pg58.GATE58A1_REL, pg58.GATE58A2B3_REL, pg58.GATE58C_REL)
    ]
    if not all(p.exists() for p in required):
        data_root = _make_synthetic_data_root(tmp_path / "synth", pg58)
        paths = pg58.render_all(data_root, tmp_path / "out_synth")
        assert len(paths) == 8
        return

    g1 = pg58.load_json(pg58.DEFAULT_DATA_ROOT / pg58.GATE58A1_REL)
    g2 = pg58.load_json(pg58.DEFAULT_DATA_ROOT / pg58.GATE58A2B3_REL)
    g3 = pg58.load_json(pg58.DEFAULT_DATA_ROOT / pg58.GATE58C_REL)

    # 1. Diffusion selectors and Pareto (AF3 L1, t_hat <= 2 A).
    sp = pg58.extract_selectors_pareto(g2)
    assert sp["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert sp["n_valid"] == 1872
    assert sp["step"] == 180
    assert list(sp["selectors"].keys()) == list(pg58.SELECTOR_ORDER)
    assert sp["ratios_25"]["mag_vs_3dres"] == pytest.approx(53.2588, rel=1e-3)
    assert sp["ratios_25"]["mag_vs_random"] == pytest.approx(1.2613, rel=1e-3)
    assert sp["standalone"]["int2"]["bits"] == pytest.approx(2.5)
    assert sp["standalone"]["mxfp4"]["bits"] == pytest.approx(4.25)
    assert sp["standalone"]["mxfp4"]["peak_mae"] == pytest.approx(0.41808, abs=1e-4)
    assert sp["standalone"]["int4"]["bits"] == pytest.approx(4.5)
    assert sp["u2_max_peak_mae"] == 0.0
    assert sp["int4_vs_u2_25_x"] == pytest.approx(0.0022927 / 0.00031637, rel=1e-3)

    # 2. 3D-contact O(1/N) scaling and single-window u2_max noise sensitivity.
    sn = pg58.extract_scaling_noise(g1, g2, g3)
    assert [p["target"] for p in sn["af3_points"]] == ["7NU0", "R2", "L1", "7suc", "9rvy"]
    assert [p["n"] for p in sn["af3_points"]] == [918, 1012, 1872, 2748, 3708]
    assert sn["fit_r12"]["alpha"] == pytest.approx(1.013, abs=1e-3)
    assert sn["fit_r16"]["alpha"] == pytest.approx(0.9806, abs=1e-3)
    assert [(p["target"], p["n"]) for p in sn["boltz2_points"]] == [("complex", 253), ("smoke_n1024", 1024)]
    assert [r["bond_outliers"] for r in sn["window_rows"]] == [0, 0, 0, 0, 175]
    assert sn["all200_row"]["bond_outliers"] == 173
    assert [round(r["rank_conf"], 4) for r in sn["window_rows"]] == [0.7282, 0.7286, 0.7260, 0.7125, 0.7218]
    assert sn["all200_row"]["rank_conf"] == pytest.approx(0.6905, abs=1e-4)
    assert sn["ctrl_rank_conf"] == pytest.approx(0.7280, abs=1e-4)

    # 3. Trunk quantization drift (AF3 + Boltz-2) and Boltz-2 diffusion token_bias MSE.
    tb = pg58.extract_trunk_boltz2(g1, g3)
    assert tb["af3_passes"] == 11
    assert tb["b2_passes"] == 4
    assert tb["b2_capture_step"] == 177
    assert tb["b2_capture_t_hat"] == pytest.approx(0.0774, abs=1e-4)
    assert tb["af3_drift"]["mxfp8_i4lo_sub_ef"]["n_blocks"] == 528
    assert tb["af3_drift"]["mxfp8_i4lo_sub_ef"]["final_exact_drift"] < 0.10
    assert tb["af3_drift"]["mxfp8_i4lo_sub_ef"]["final_pearson_r"] == pytest.approx(0.9998, abs=1e-4)
    assert tb["b2_drift"]["mxfp8_i4lo_sub_ef"]["n_blocks"] == 256
    assert tb["b2_drift"]["mxfp8_i4lo_sub_ef"]["final_exact_drift"] < 0.10
    assert tb["b2_drift"]["mxfp8_i4lo_sub_ef"]["final_pearson_r"] == pytest.approx(0.9997, abs=1e-4)
    assert len(tb["boltz2_diff"]["complex"]["bars"]) == 7
    assert tb["boltz2_diff"]["complex"]["mag_over_3d_x"] == pytest.approx(64.48, abs=0.1)
    assert tb["boltz2_diff"]["complex"]["seq_over_3d_x"] == pytest.approx(7.28e-05 / 6.648e-05, rel=1e-3)
    assert tb["boltz2_diff"]["smoke_n1024"]["mag_over_3d_x"] == pytest.approx(28.51, abs=0.1)
    assert tb["boltz2_diff"]["smoke_n1024"]["seq_over_3d_x"] == pytest.approx(0.0001984 / 0.00019798, rel=1e-3)

    # 4. Granularity skew: 384-head Lorenz, 48-block update skew, and 5-sublayer INT4 error.
    gs = pg58.extract_granularity_skew(g1, g2, g3)
    assert gs["head_curves"]["L1"]["top20_pct"] == pytest.approx(87.35, abs=0.05)
    assert gs["head_curves"]["L1"]["top30_pct"] == pytest.approx(93.70, abs=0.05)
    assert gs["cross_target_jaccard_20_pct"] == pytest.approx(94.94, abs=0.1)
    assert gs["cross_target_pearson_min"] > 0.985
    assert gs["head_rho_min"] == pytest.approx(0.6561, abs=1e-3)
    assert gs["head_rho_max"] == pytest.approx(0.7168, abs=1e-3)
    assert gs["block_rho_min"] == pytest.approx(0.0826, abs=1e-3)
    assert gs["block_rho_max"] == pytest.approx(0.1791, abs=1e-3)
    assert gs["trunk_updates"]["l1_spike_x"] == pytest.approx(57.20, abs=0.1)
    assert gs["trunk_updates"]["rvy_spike_x"] == pytest.approx(75.10, abs=0.1)
    assert gs["trunk_updates"]["af3_pearson_r"] == pytest.approx(0.9997, abs=1e-4)
    assert gs["af3_pt_spike_x"] == pytest.approx(2.68, abs=0.02)
    assert gs["b2_pt_spike_x"] == pytest.approx(2.11, abs=0.02)

    # 5. End-to-end render of all 4 figures from real Gate 58 JSONs.
    out_dir = tmp_path / "real_out"
    paths = pg58.render_all(pg58.DEFAULT_DATA_ROOT, out_dir)
    out_text = capsys.readouterr().out
    assert "53.26x" in out_text
    assert "alpha=1.013" in out_text
    assert "bond_outliers=175" in out_text
    assert "r=0.9998" in out_text
    assert "r=0.9997" in out_text
    assert "64.48x" in out_text
    assert "28.51x" in out_text
    assert "top20=87.35%" in out_text
    assert "AF3=2.68x, Boltz-2=2.11x" in out_text

    assert len(paths) == 8
    expected_files = {
        f"{stem}.{ext}"
        for stem in (
            pg58.STEM_SELECTORS_PARETO,
            pg58.STEM_SCALING_NOISE,
            pg58.STEM_TRUNK_BOLTZ2,
            pg58.STEM_GRANULARITY_SKEW,
        )
        for ext in ("png", "pdf")
    }
    assert {p.name for p in paths} == expected_files
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    _assert_pdf_omits_header(out_dir / f"{pg58.STEM_SELECTORS_PARETO}.pdf", [pg58.TITLE_SELECTORS_PARETO, "RTX PRO 6000 Blackwell"])
    _assert_pdf_omits_header(out_dir / f"{pg58.STEM_SCALING_NOISE}.pdf", [pg58.TITLE_SCALING_NOISE, "RTX PRO 6000 Blackwell"])
    _assert_pdf_omits_header(out_dir / f"{pg58.STEM_TRUNK_BOLTZ2}.pdf", [pg58.TITLE_TRUNK_BOLTZ2, "RTX PRO 6000 Blackwell"])
    _assert_pdf_omits_header(out_dir / f"{pg58.STEM_GRANULARITY_SKEW}.pdf", [pg58.TITLE_GRANULARITY_SKEW, "RTX PRO 6000 Blackwell"])
