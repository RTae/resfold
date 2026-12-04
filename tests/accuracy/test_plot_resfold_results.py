"""Real-matplotlib tests for benchmarks/figures/plot_resfold_results.py."""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def prr(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_resfold_results")
    yield module
    module.plt.close("all")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_synthetic_data_root(root: Path, prr) -> Path:
    gpu_pro = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    gpu_5090 = "NVIDIA GeForce RTX 5090"

    def _tr_arm(lddt: float, rc: float, *, col: bool = False, gb: float | None = None, pb: float | None = None) -> dict:
        d = {
            "mean_lddt": lddt,
            "top_ranking_score": rc,
            "geometry": {"skipped_reason": "broken"} if col else {"max_bond_outliers": 0, "max_angle_outliers": 0},
        }
        if gb is not None:
            d["analytic_budget"] = {"gpu_bits": gb, "pcie_bits_per_block": pb}
        return d

    _write_json(
        root / prr.GATE52A_REL,
        {
            "gpu_name": gpu_pro,
            "num_samples": 5,
            "num_recycles": 10,
            "num_steps": 200,
            "part_a_trunk": {
                "L1": {
                    "valid_tokens": 1872,
                    "arms": {
                        "control_bf16": _tr_arm(0.8346, 0.7284),
                        "z_mxfp8_blk_no_ef": _tr_arm(0.8356, 0.6432),
                        "z_mxfp8_sub_no_ef": _tr_arm(0.8301, 0.6292),
                        "z_int4_sub_ef": _tr_arm(0.2791, -99.8, col=True),
                        "z_int4_sub_no_ef": _tr_arm(0.1488, -99.5, col=True),
                    },
                }
            },
        },
    )
    _write_json(
        root / prr.GATE57A_REL,
        {
            "gpu_name": gpu_pro,
            "num_samples": 5,
            "num_recycles": 10,
            "num_steps": 200,
            "targets": {
                "L1": {
                    "valid_tokens": 1872,
                    "arms": {
                        "control_bf16": _tr_arm(0.8346, 0.7284, gb=16.0, pb=144.0),
                        "z_i4hi_i4lo_sub_restore": _tr_arm(0.8331, 0.6678, gb=4.5, pb=40.5),
                        "z_i4hi_i8lo_sub_restore": _tr_arm(0.8345, 0.7302, gb=4.5, pb=76.5),
                        "z_mxfp8_i4lo_sub_restore": _tr_arm(0.8346, 0.7356, gb=8.25, pb=40.5),
                        "z_mxfp8_i4lo_sub_ef": _tr_arm(0.8345, 0.7363, gb=8.25, pb=36.0),
                    },
                }
            },
        },
    )

    def _d_arm(tm: float, b: int, a: int, pcie: float) -> dict:
        return {"mean_tm_score": tm, "geometry": {"max_bond_outliers": b, "max_angle_outliers": a}, "decdec_telemetry": {"eff_pcie_vs_bf16_pct": pcie}}

    _write_json(
        root / prr.GATE51_REL,
        {
            "gpu_name": gpu_pro,
            "num_samples": 5,
            "num_recycles": 10,
            "num_steps": 200,
            "targets": {
                "L1": {
                    "valid_tokens": 1872,
                    "arms": {
                        "control_bf16": _d_arm(0.8398, 0, 0, 100.0),
                        "l_int4_all200_nores": _d_arm(0.8383, 0, 0, 0.0),
                        "l_nvfp4_all200_nores": _d_arm(0.8384, 17, 0, 0.0),
                        "l_mxfp4_all200_nores": _d_arm(0.8177, 1868, 390, 0.0),
                        "decdec_nvfp4_s16_3d_r16": _d_arm(0.8399, 0, 0, 2.689),
                    },
                }
            },
        },
    )
    _write_json(
        root / prr.GATE51_TAIL_REL,
        {
            "gpu_name": gpu_pro,
            "num_samples": 5,
            "num_recycles": 10,
            "num_steps": 200,
            "targets": {
                "L1": {
                    "valid_tokens": 1872,
                    "arms": {
                        "control_bf16": _d_arm(0.8398, 0, 0, 100.0),
                        "decdec_mxfp4_s16_3d_r16": _d_arm(0.8361, 0, 0, 2.670),
                        "decdec_nvfp4_s16_mag_matched": _d_arm(0.8385, 19, 0, 2.689),
                    },
                }
            },
        },
    )
    _write_json(
        root / prr.GATE52B_REL,
        {
            "gpu_name": gpu_pro,
            "num_samples": 5,
            "num_recycles": 10,
            "num_steps": 200,
            "part_b_diffusion": {
                "L1": {
                    "valid_tokens": 1872,
                    "arms": {
                        "control_bf16": _d_arm(0.8398, 0, 0, 100.0),
                        "decdec_u2max_s16_3d_r12_t16": _d_arm(0.8366, 0, 0, 1.138),
                        "decdec_int3_s16_3d_r12_t16": _d_arm(0.8405, 0, 0, 1.140),
                        "decdec_u2max_s16_seq_matched": _d_arm(0.8360, 0, 0, 1.138),
                        "decdec_u2max_s16_mag_matched": _d_arm(0.8375, 1, 0, 1.138),
                        "l_int3_all200_nores": _d_arm(0.8436, 2, 0, 0.0),
                        "l_u2max_all200_nores": _d_arm(0.8312, 170, 13, 0.0),
                    },
                }
            },
        },
    )

    def _stat(med: float, rpt: int = 9) -> dict:
        return {"median_ms": med, "min_ms": round(med * 0.96, 3), "max_ms": round(med * 1.04, 3), "repeats": rpt}

    _write_json(
        root / prr.GATE53_REL,
        {
            "gpu_hw_state": {"gpu_name": gpu_pro, "nvidia_smi_rows": [f"00000000:38:00.0, {gpu_pro}, 5, 5"]},
            "repeats": 7,
            "probe2_diff_sparse_vs_dense": [
                {"n": 2048, "case": "real_3d_walk", "active_frac": 0.2422, "sparse_1block_mib": 8.72, "dense_bf16_h2d_1block": _stat(2.391, 7), "sparse_total_1block": _stat(0.434, 7), "low_sigma_1block_speedup_vs_dense": 5.51, "full_200step_transfer_speedup_vs_dense": 16.20},
                {"n": 4096, "case": "real_3d_walk", "active_frac": 0.1410, "sparse_1block_mib": 20.30, "dense_bf16_h2d_1block": _stat(9.544, 7), "sparse_total_1block": _stat(1.614, 7), "low_sigma_1block_speedup_vs_dense": 5.91, "full_200step_transfer_speedup_vs_dense": 17.39},
                {"n": 8192, "case": "real_3d_walk", "active_frac": 0.0770, "sparse_1block_mib": 44.36, "dense_bf16_h2d_1block": _stat(38.165, 7), "sparse_total_1block": _stat(3.589, 7), "low_sigma_1block_speedup_vs_dense": 10.63, "full_200step_transfer_speedup_vs_dense": 31.28},
            ],
        },
    )

    _write_json(
        root / prr.GATE54B_PRO6000_REL,
        {
            "gpu_hw_state": {"gpu_name": gpu_pro, "nvidia_smi_rows": [f"00000000:38:00.0, {gpu_pro}, 5, 5"]},
            "bench_rows": [
                {"n": n, "per_block_ms": {"bf16_hoststack_pipelined": _stat(off), "bf16_resident": _stat(res), "bf16_resident_grouped": _stat(grp), "v2_r1_int4": _stat(i4), "v2_r1_u2max_decdec_pipelined": _stat(u2), "v2_r3_int4": _stat(r3)}, "recomputed_200step_24blk_s": {"bf16_hoststack_pipelined_s": 186.77, "bf16_resident_s": 36.47, "bf16_resident_grouped_s": 31.37, "v2_r1_int4_s": 32.98, "v2_r1_u2max_decdec_pipelined_s": 47.25, "v2_int4_vs_hoststack_pipe_x": 5.66, "v2_decdec_pipe_vs_hoststack_pipe_x": 3.95}}
                for n, off, res, grp, i4, u2, r3 in [(2048, 2.47, 0.55, 0.52, 0.53, 1.33, 1.25), (4096, 9.74, 2.04, 1.75, 1.84, 4.38, 4.10), (8192, 38.91, 7.60, 6.54, 6.87, 14.12, 16.22)]
            ],
        },
    )
    _write_json(
        root / prr.GATE54B_5090_REL,
        {
            "gpu_hw_state": {"gpu_name": gpu_5090, "nvidia_smi_rows": [f"00000000:98:00.0, {gpu_5090}, 5, 5"]},
            "bench_rows": [
                {"n": n, "per_block_ms": {"bf16_hoststack_pipelined": _stat(off), "bf16_resident": _stat(res), "bf16_resident_grouped": _stat(grp), "v2_r1_int4": _stat(i4), "v2_r1_u2max": _stat(u2), "v2_r3_int4": _stat(r3)}, "recomputed_200step_24blk_s": {}}
                for n, off, res, grp, i4, u2, r3 in [(2048, 2.56, 0.66, 0.64, 0.61, 0.72, 1.40), (4096, 10.16, 2.19, 2.10, 2.05, 2.50, 5.10), (8192, 40.53, 8.27, 7.93, 7.76, 8.60, 20.18)]
            ],
        },
    )

    _write_json(
        root / prr.GATE56_REL,
        {
            "gpu_hw_state": {"gpu_name": gpu_pro},
            "n_valid": 1872,
            "bucket": 2048,
            "arms": {
                "control_bf16_resident": {"diff_and_heads_s": 80.03, "pack_s": 0.0, "live_cache_gpu_mib": 3072.0, "diff_peak_allocated_gib": 9.124, "heads_peak_allocated_gib": 9.565, "samples": [0] * 5, "telemetry": {"slab_gpu_mib": 0.0}},
                "real_v2_int4_tf32": {"diff_and_heads_s": 56.42, "pack_s": 0.41, "live_cache_gpu_mib": 864.0, "diff_peak_allocated_gib": 6.968, "heads_peak_allocated_gib": 9.565, "samples": [0] * 5, "telemetry": {"slab_gpu_mib": 0.0}},
                "real_v2_int4_bf16qkv": {"diff_and_heads_s": 54.05, "pack_s": 0.40, "live_cache_gpu_mib": 864.0, "diff_peak_allocated_gib": 6.968, "heads_peak_allocated_gib": 9.565, "samples": [0] * 5, "telemetry": {"slab_gpu_mib": 0.0}},
                "real_v2_u2max_3d_tf32": {"diff_and_heads_s": 58.22, "pack_s": 4.61, "live_cache_gpu_mib": 576.0, "diff_peak_allocated_gib": 6.697, "heads_peak_allocated_gib": 9.565, "samples": [0] * 5, "telemetry": {"slab_gpu_mib": 10.0}},
                "real_v2_u2max_3d_bf16qkv": {"diff_and_heads_s": 56.97, "pack_s": 4.58, "live_cache_gpu_mib": 576.0, "diff_peak_allocated_gib": 6.697, "heads_peak_allocated_gib": 9.565, "samples": [0] * 5, "telemetry": {"slab_gpu_mib": 10.0}},
            },
        },
    )

    def _tr_mode(al: float, rs: float, med: float, sp_off: float) -> dict:
        return {"peak_allocated_gib": al, "peak_reserved_gib": rs, "median_s": med, "min_s": med * 0.98, "max_s": med * 1.02, "speedup_vs_bf16_host_offload_x": sp_off}

    def _df_arm(st: str, al: float, rs: float, tot: float | None, sp_off: float | None = None) -> dict:
        if st == "oom":
            return {"status": "oom", "diff_peak_allocated_gib": al, "diff_peak_reserved_gib": rs}
        return {"status": "ok", "diff_peak_allocated_gib": al, "diff_peak_reserved_gib": rs, "diffusion_total_s": tot, "total_speedup_vs_bf16_host_x": sp_off}

    _write_json(
        root / prr.LONG_SCALING_REL,
        {
            "gpu_hw_state": {"gpu_name": gpu_pro, "sf_card_bus": "00000000:38:00.0"},
            "part_a_trunk": {
                "2048": {"modes": {"bf16_resident": _tr_mode(3.36, 3.41, 0.112, 1.66), "bf16_host_offload": _tr_mode(2.77, 2.90, 0.186, 1.00), "mxfp8_i4lo": _tr_mode(3.14, 3.23, 0.159, 1.17), "int4_i8lo": _tr_mode(3.00, 3.16, 0.170, 1.10)}},
                "4096": {"modes": {"bf16_resident": _tr_mode(9.64, 9.70, 0.690, 1.31), "bf16_host_offload": _tr_mode(6.53, 10.19, 0.901, 1.00), "mxfp8_i4lo": _tr_mode(8.30, 8.45, 0.868, 1.04), "int4_i8lo": _tr_mode(7.55, 7.78, 0.895, 1.01)}},
                "8192": {"modes": {"bf16_resident": _tr_mode(34.24, 34.31, 5.127, 1.13), "bf16_host_offload": _tr_mode(20.30, 35.30, 5.809, 1.00), "mxfp8_i4lo": _tr_mode(27.97, 28.41, 5.849, 0.993), "int4_i8lo": _tr_mode(24.60, 25.24, 6.022, 0.965)}},
                "10240": {"modes": {"bf16_resident": _tr_mode(52.56, 52.63, 10.496, 1.05), "bf16_host_offload": _tr_mode(30.31, 53.88, 11.046, 1.00), "mxfp8_i4lo": _tr_mode(42.48, 43.02, 11.450, 0.965), "int4_i8lo": _tr_mode(37.09, 37.86, 11.493, 0.961)}},
            },
            "part_b_diffusion": {
                "2k": {"arms": {"bf16_resident": _df_arm("ok", 11.40, 12.19, 40.91, 1.03), "bf16_host_offload": _df_arm("ok", 8.68, 9.50, 42.00, 1.00), "packed_int4": _df_arm("ok", 9.30, 10.06, 39.96, 1.05), "packed_u2max_3d": _df_arm("ok", 9.01, 9.56, 40.29, 1.04)}},
                "4k": {"arms": {"bf16_resident": _df_arm("ok", 27.72, 29.10, 97.57, 1.08), "bf16_host_offload": _df_arm("ok", 16.75, 18.13, 105.65, 1.00), "packed_int4": _df_arm("ok", 19.16, 20.51, 93.88, 1.13), "packed_u2max_3d": _df_arm("ok", 18.05, 19.20, 94.92, 1.11)}},
                "8k": {"arms": {"bf16_resident": _df_arm("ok", 78.28, 80.82, 252.44, 1.26), "bf16_host_offload": _df_arm("ok", 34.31, 36.90, 317.84, 1.00), "packed_int4": _df_arm("ok", 43.85, 46.45, 236.57, 1.34), "packed_u2max_3d": _df_arm("ok", 39.45, 41.76, 241.01, 1.32)}},
                "10k": {"arms": {"bf16_resident": _df_arm("oom", 93.53, 93.92, None), "bf16_host_offload": _df_arm("ok", 43.83, 47.13, 468.72, 1.00), "packed_int4": _df_arm("ok", 58.67, 61.93, 323.13, 1.451), "packed_u2max_3d": _df_arm("ok", 51.80, 54.79, 329.43, 1.423)}},
            },
        },
    )

    def _a1(tm: float, lddt: float, rc: float, b: int, a: int, pcie: float) -> dict:
        return {"mean_tm_score": tm, "mean_lddt": lddt, "top_ranking_score": rc, "geometry": {"max_bond_outliers": b, "max_angle_outliers": a}, "telemetry": {"eff_pcie_vs_bf16_pct": pcie}}

    _write_json(
        root / prr.GATE59A1_REL,
        {
            "gpu_name": gpu_pro,
            "sf_card_bus": "00000000:38:00.0",
            "num_samples": 5,
            "num_recycles": 10,
            "num_steps": 200,
            "targets": {
                "L1": {
                    "arms": {
                        "control_bf16": _a1(0.8392, 0.8345, 0.7280, 0, 0, 100.0),
                        "l_u2max_all200_nores": _a1(0.8341, 0.8315, 0.6905, 173, 16, 0.0),
                        "u2max_3d_r12_t16_base": _a1(0.8366, 0.8352, 0.7143, 0, 0, 1.1383),
                        "head_rand30_3d_t16": _a1(0.8337, 0.8329, 0.6946, 105, 10, 0.3371),
                        "head_cal_top30_3d_t16": _a1(0.8347, 0.8340, 0.7106, 5, 0, 0.3395),
                        "head_cal_top20_3d_t16": _a1(0.8355, 0.8338, 0.7059, 29, 18, 0.2268),
                        "head_online_top30_3d_t16": _a1(0.8378, 0.8355, 0.7122, 3, 0, 0.3401),
                        "head_cal_tier_int4_15_3d_15": _a1(0.8401, 0.8340, 0.7231, 5, 0, 0.1708),
                        "u2max_3d_res_keep25": _a1(0.8320, 0.8347, 0.7133, 0, 0, 0.2851),
                    }
                }
            },
        },
    )

    _write_json(
        root / prr.GATE59A2_REL,
        {
            "gpu_hw_start": {"gpu_name": gpu_pro},
            "sf_card_bus": "00000000:38:00.0",
            "real_l1_cell": {
                "timing_ms": {"bf16_resident": _stat(0.550), "v2_u2max_3d_all16": _stat(1.026), "poc_tiered_unified_cta": _stat(0.590), "poc_tiered_sliced_dispatch": _stat(0.724)},
                "speedups_higher_is_faster": {"unified_vs_v2_u2res_x": 1.739},
            },
            "bench_rows": [
                {
                    "n": 2048,
                    "single_block_modal_ms": {"v2_u2max_3d_all16": _stat(1.193), "poc_tiered_sliced_dispatch": _stat(0.787), "poc_tiered_unified_cta": _stat(0.621), "bf16_resident": _stat(0.556)},
                    "full_24blk_step_ms": {"tiered_sliced_high_24blk": _stat(12.327), "tiered_unified_low_pipelined_24blk": _stat(15.380)},
                    "projected_200step_24blk_s": {"bf16_hoststack_pipelined_s": 11.53, "v2_decdec_pipelined_s": 3.65, "tiered_unified_pipelined_s": 2.81, "tiered_sliced_pipelined_s": 2.88, "bf16_resident_s": 2.67},
                    "speedups_higher_is_faster": {"modal_unified_vs_v2_u2res_x": 1.921},
                },
                {
                    "n": 4096,
                    "single_block_modal_ms": {"v2_u2max_3d_all16": _stat(3.771), "poc_tiered_sliced_dispatch": _stat(2.457), "poc_tiered_unified_cta": _stat(2.029), "bf16_resident": _stat(2.020)},
                    "full_24blk_step_ms": {"tiered_sliced_high_24blk": _stat(44.209), "tiered_unified_low_pipelined_24blk": _stat(59.924)},
                    "projected_200step_24blk_s": {"bf16_hoststack_pipelined_s": 46.07, "v2_decdec_pipelined_s": 12.88, "tiered_unified_pipelined_s": 10.58, "tiered_sliced_pipelined_s": 10.28, "bf16_resident_s": 9.70},
                    "speedups_higher_is_faster": {"modal_unified_vs_v2_u2res_x": 1.859},
                },
                {
                    "n": 8192,
                    "single_block_modal_ms": {"v2_u2max_3d_all16": _stat(13.717), "poc_tiered_sliced_dispatch": _stat(8.698), "poc_tiered_unified_cta": _stat(7.511), "bf16_resident": _stat(7.550)},
                    "full_24blk_step_ms": {"tiered_sliced_high_24blk": _stat(172.717), "tiered_unified_low_pipelined_24blk": _stat(226.165)},
                    "projected_200step_24blk_s": {"bf16_hoststack_pipelined_s": 184.27, "v2_decdec_pipelined_s": 48.03, "tiered_unified_pipelined_s": 40.50, "tiered_sliced_pipelined_s": 39.30, "bf16_resident_s": 36.24},
                    "speedups_higher_is_faster": {"modal_unified_vs_v2_u2res_x": 1.826},
                },
            ],
        },
    )
    return root


def test_render_all_resfold_synthetic_writes_17_pairs(tmp_path: Path, prr) -> None:
    data_root = _make_synthetic_data_root(tmp_path / "data", prr)
    out_dir = tmp_path / "figs"
    paths = prr.main(["--data-root", str(data_root), "--out-dir", str(out_dir)])
    assert len(paths) == 34

    pdftotext = shutil.which("pdftotext")
    for stem in prr.STEMS:
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 7_000, f"missing or tiny {pdf}"
        if pdftotext:
            txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert prr.TITLES[stem] not in txt, f"header leaked into {pdf}"


def test_hybrid_projection_formula(tmp_path: Path, prr) -> None:
    data_root = _make_synthetic_data_root(tmp_path / "data", prr)
    g59a2 = prr.load_json(data_root / prr.GATE59A2_REL)
    ext = prr.extract_head_tiering_kernels(g59a2)
    by_n = {r["n"]: r for r in ext["step200_rows"]}
    assert by_n[2048]["hybrid_s"] == pytest.approx(2.673, abs=0.01)
    assert by_n[4096]["hybrid_s"] == pytest.approx(9.910, abs=0.01)
    assert by_n[8192]["hybrid_s"] == pytest.approx(38.178, abs=0.01)


def test_extract_trunk_z_gpu_mismatch_raises(tmp_path: Path, prr) -> None:
    data_root = _make_synthetic_data_root(tmp_path / "data", prr)
    g52a = prr.load_json(data_root / prr.GATE52A_REL)
    g57a = prr.load_json(data_root / prr.GATE57A_REL)
    g57a["gpu_name"] = "NVIDIA H100 PCIe"
    with pytest.raises(ValueError, match="GPU mismatch"):
        prr.extract_trunk_z(g52a, g57a)


def test_render_all_real_autoresearch_smoke_if_present(tmp_path: Path, prr) -> None:
    real_root = ROOT / "autoresearch"
    if not (real_root / prr.GATE59A2_REL).is_file():
        pytest.skip("real autoresearch JSONs not present")
    paths = prr.render_all(real_root, tmp_path)
    assert len(paths) == 34
    for p in paths:
        assert p.is_file() and p.stat().st_size > 7_000
