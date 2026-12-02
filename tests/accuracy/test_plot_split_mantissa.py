"""Real-matplotlib tests for benchmarks/figures/plot_split_mantissa.py.

Run with:
    uv run --no-project --python 3.12 --with matplotlib==3.11.2 --with numpy==2.5.3 --with pytest \\
        python -m pytest -q -p no:cacheprovider tests/accuracy/test_plot_split_mantissa.py
"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def psm(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_split_mantissa")
    yield module
    module.plt.close("all")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_synthetic_data_root(root: Path, psm) -> Path:
    """Create a complete synthetic 8-file dataset matching the PRO 6000 + RTX 5090 gate schemas."""
    def _arm_acc(bond: int, ang: int, pcie_pct: float) -> dict:
        return {
            "geometry": {"max_bond_outliers": bond, "max_angle_outliers": ang},
            "decdec_telemetry": {"eff_pcie_vs_bf16_pct": pcie_pct},
        }

    def _arm_trunk(
        lddt: float,
        rank: float,
        *,
        collapsed: bool = False,
        gpu_bits: float | None = None,
        pcie_bits: float | None = None,
    ) -> dict:
        geom = (
            {"skipped_reason": "missing consecutive polymer bond"}
            if collapsed
            else {"max_bond_outliers": 0, "max_angle_outliers": 0}
        )
        out: dict = {
            "mean_lddt": lddt,
            "top_ranking_score": rank,
            "geometry": geom,
        }
        if gpu_bits is not None and pcie_bits is not None:
            out["analytic_budget"] = {
                "gpu_bits": gpu_bits,
                "pcie_bits_per_block": pcie_bits,
            }
        return out

    g52a = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "num_samples": 5,
        "num_recycles": 10,
        "num_steps": 200,
        "part_a_trunk": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": _arm_trunk(0.83456, 0.7284),
                    "z_mxfp8_blk_no_ef": _arm_trunk(0.83562, 0.6432),
                    "z_mxfp8_sub_no_ef": _arm_trunk(0.83014, 0.6292),
                    "z_int4_sub_ef": _arm_trunk(0.2791, -99.8116, collapsed=True),
                    "z_int4_sub_no_ef": _arm_trunk(0.1488, -99.4592, collapsed=True),
                },
            }
        },
    }
    g57a = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "num_samples": 5,
        "num_recycles": 10,
        "num_steps": 200,
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": _arm_trunk(0.83456, 0.7284, gpu_bits=16.0, pcie_bits=144.0),
                    "z_i4hi_i4lo_sub_restore": _arm_trunk(0.83306, 0.6678, gpu_bits=4.5, pcie_bits=40.5),
                    "z_i4hi_i8lo_sub_restore": _arm_trunk(0.83448, 0.7302, gpu_bits=4.5, pcie_bits=76.5),
                    "z_mxfp8_i4lo_sub_restore": _arm_trunk(0.83464, 0.7356, gpu_bits=8.25, pcie_bits=40.5),
                    "z_mxfp8_i4lo_sub_ef": _arm_trunk(0.83446, 0.7363, gpu_bits=8.25, pcie_bits=36.0),
                },
            }
        },
    }

    g51 = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "num_samples": 5,
        "num_recycles": 10,
        "num_steps": 200,
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": _arm_acc(0, 0, 100.0),
                    "l_int4_all200_nores": _arm_acc(0, 0, 0.0),
                    "l_nvfp4_all200_nores": _arm_acc(17, 0, 0.0),
                    "l_mxfp4_all200_nores": _arm_acc(1868, 390, 0.0),
                    "decdec_nvfp4_s16_3d_r16": _arm_acc(0, 0, 2.689),
                },
            }
        },
    }
    g51_tail = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "num_samples": 5,
        "num_recycles": 10,
        "num_steps": 200,
        "targets": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": _arm_acc(0, 0, 100.0),
                    "decdec_mxfp4_s16_3d_r16": _arm_acc(0, 0, 2.67),
                    "decdec_nvfp4_s16_mag_matched": _arm_acc(19, 0, 2.689),
                },
            }
        },
    }
    g52 = {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "num_samples": 5,
        "num_recycles": 10,
        "num_steps": 200,
        "part_b_diffusion": {
            "L1": {
                "valid_tokens": 1872,
                "arms": {
                    "control_bf16": _arm_acc(0, 0, 100.0),
                    "decdec_u2max_s16_3d_r12_t16": _arm_acc(0, 0, 1.138),
                    "decdec_int3_s16_3d_r12_t16": _arm_acc(0, 0, 1.140),
                    "decdec_u2max_s16_seq_matched": _arm_acc(0, 0, 1.138),
                    "decdec_u2max_s16_mag_matched": _arm_acc(1, 0, 1.138),
                    "l_int3_all200_nores": _arm_acc(2, 0, 0.0),
                    "l_u2max_all200_nores": _arm_acc(170, 13, 0.0),
                },
            }
        },
    }

    def _stat(med: float) -> dict:
        return {"median_ms": med, "min_ms": med * 0.96, "max_ms": med * 1.06, "repeats": 9}

    def _kern_doc(gpu_name: str, pcie_gen: int, scale: float, *, include_r1_pipe: bool) -> dict:
        rows = []
        for idx, n in enumerate((2048, 4096, 8192)):
            s = scale * (4**idx)
            pb = {
                "bf16_hoststack_pipelined": _stat(2.5 * s),
                "bf16_resident": _stat(0.55 * s),
                "bf16_resident_grouped": _stat(0.50 * s),
                "v2_r1_int4": _stat(0.48 * s),
                "v2_r1_u2max": _stat(0.56 * s),
                "v2_r3_int4": _stat(1.20 * s),
            }
            rec = {
                "bf16_hoststack_pipelined_s": round(2.5 * s * 4.8, 2),
                "bf16_resident_s": round(0.55 * s * 4.8, 2),
                "bf16_resident_grouped_s": round(0.50 * s * 4.8, 2),
                "v2_r1_int4_s": round(0.48 * s * 4.8, 2),
            }
            if include_r1_pipe:
                pb["v2_r1_u2max_decdec_pipelined"] = _stat(1.05 * s)
                rec["v2_r1_u2max_decdec_pipelined_s"] = round(
                    ((132 * 0.56 + 68 * 1.05) / 200.0) * s * 4.8, 2
                )
            rows.append({
                "n": n,
                "per_block_ms": pb,
                "recomputed_200step_24blk_s": rec,
            })
        return {
            "gpu_hw_state": {
                "gpu_name": gpu_name,
                "nvidia_smi_rows": [f"00000000:38:00.0, {gpu_name}, 1, {pcie_gen}, 16, 180 MHz, 38.0 W, 600.0 W"],
            },
            "bench_rows": rows,
        }

    def _e2e_arm(
        diff_s: float,
        pack_s: float,
        cache_mib: float,
        diff_peak_gib: float,
        heads_peak_gib: float,
        slab_mib: float,
        hi: int,
        lo: int,
    ) -> dict:
        return {
            "diff_and_heads_s": diff_s,
            "pack_s": pack_s,
            "live_cache_gpu_mib": cache_mib,
            "diff_peak_allocated_gib": diff_peak_gib,
            "heads_peak_allocated_gib": heads_peak_gib,
            "telemetry": {"high_sigma_calls": hi, "low_sigma_calls": lo, "slab_gpu_mib": slab_mib},
            "samples": [{"sample": i} for i in range(5)],
            "geometry": {"max_bond_outliers": 0, "max_angle_outliers": 0},
        }

    g56 = {
        "target": "L1",
        "n_valid": 1872,
        "bucket": 2048,
        "dense_bf16_cache_mib": 3072.0,
        "gpu_hw_state": {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition"},
        "arms": {
            "control_bf16_resident": _e2e_arm(80.03, 0.0, 3072.0, 9.124, 9.565, 0.0, 0, 0),
            "real_v2_int4_tf32": _e2e_arm(56.42, 0.410, 864.0, 6.968, 9.565, 0.0, 1000, 0),
            "real_v2_int4_bf16qkv": _e2e_arm(54.05, 0.398, 864.0, 6.968, 9.565, 0.0, 1000, 0),
            "real_v2_u2max_3d_tf32": _e2e_arm(58.22, 4.614, 576.0, 6.697, 9.565, 10.01, 660, 340),
            "real_v2_u2max_3d_bf16qkv": _e2e_arm(56.97, 4.580, 576.0, 6.697, 9.565, 10.01, 660, 340),
        },
        "trunk_p1_8_no_ef_blk": None,
    }

    _write_json(root / psm.GATE52A_REL, g52a)
    _write_json(root / psm.GATE57A_REL, g57a)
    _write_json(root / psm.GATE51_REL, g51)
    _write_json(root / psm.GATE51_TAIL_REL, g51_tail)
    _write_json(root / psm.GATE52_REL, g52)
    _write_json(
        root / psm.GATE54B_PRO6000_REL,
        _kern_doc("NVIDIA RTX PRO 6000 Blackwell Server Edition", 5, 1.0, include_r1_pipe=True),
    )
    _write_json(
        root / psm.GATE54B_5090_REL,
        _kern_doc("NVIDIA GeForce RTX 5090", 5, 1.1, include_r1_pipe=False),
    )
    _write_json(root / psm.GATE56_REL, g56)
    return root


def _assert_pdf_omits_header(pdf_path: Path, forbidden_fragments: list[str]) -> None:
    if shutil.which("pdftotext") is None:
        return
    txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
    for frag in forbidden_fragments:
        assert frag not in txt, f"{pdf_path.name} unexpectedly contains header text: {frag!r}"


def test_cli_help_succeeds():
    script = ROOT / "benchmarks" / "figures" / "plot_split_mantissa.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--data-root" in proc.stdout
    assert "--out-dir" in proc.stdout


def test_script_has_zero_rtx4090_or_stale_job_references():
    script_text = (ROOT / "benchmarks" / "figures" / "plot_split_mantissa.py").read_text(encoding="utf-8")
    assert "4090" not in script_text
    assert "\u2014" not in script_text
    for stale_job in ("27975", "27990", "28168", "28224", "28327"):
        assert stale_job not in script_text


def test_render_all_synthetic_writes_nonempty_png_and_header_free_pdf(psm, tmp_path, monkeypatch):
    data_root = _make_synthetic_data_root(tmp_path / "data", psm)
    out_dir = tmp_path / "out"

    # Spy on Figure.savefig to verify _HEADER_GID visibility for every PNG vs PDF write.
    header_states: dict[str, list[bool]] = {}
    orig_savefig = psm.plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        p = Path(fname)
        head_vis = [t.get_visible() for t in fig.texts if t.get_gid() == psm.fs._HEADER_GID]
        header_states[p.name] = head_vis
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(psm.plt.Figure, "savefig", spy_savefig)

    paths = psm.render_all(data_root, out_dir)
    assert len(paths) == 10
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    expected_headers = {
        psm.STEM_TRUNK_Z: [psm.TITLE_TRUNK_Z, "zero pass-9 fallback"],
        psm.STEM_ACC_PCIE: [psm.TITLE_ACC_PCIE, "Gates 51 and 52-B"],
        psm.STEM_KERNEL_SPEED: [psm.TITLE_KERNEL_SPEED, "5 samples", "Per-block median", "H=16, D=48"],
        psm.STEM_E2E_L1: [psm.TITLE_E2E_L1, "cached BF16 trunk"],
        psm.STEM_RTX5090_ADDON: [psm.TITLE_RTX5090_ADDON, "5 samples", "Per-block median", "H=16, D=48"],
    }
    for stem, forbidden in expected_headers.items():
        assert header_states[f"{stem}.png"] == [True, True]
        assert header_states[f"{stem}.pdf"] == [False, False]
        _assert_pdf_omits_header(out_dir / f"{stem}.pdf", forbidden)


def test_extractors_reject_invalid_inputs(psm, tmp_path):
    data_root = _make_synthetic_data_root(tmp_path / "bad_data", psm)

    g52a = psm.load_json(data_root / psm.GATE52A_REL)
    g57a_gpu = psm.load_json(data_root / psm.GATE57A_REL)
    g57a_gpu["gpu_name"] = "NVIDIA GeForce RTX 5090"
    with pytest.raises(ValueError, match="GPU mismatch"):
        psm.extract_trunk_z(g52a, g57a_gpu)

    g57a_ctrl = psm.load_json(data_root / psm.GATE57A_REL)
    g57a_ctrl["targets"]["L1"]["arms"]["control_bf16"]["mean_lddt"] = 0.5
    with pytest.raises(ValueError, match="control mean_lddt differs"):
        psm.extract_trunk_z(g52a, g57a_ctrl)

    g51 = psm.load_json(data_root / psm.GATE51_REL)
    g51_tail = psm.load_json(data_root / psm.GATE51_TAIL_REL)
    g52 = psm.load_json(data_root / psm.GATE52_REL)
    g52["part_b_diffusion"]["L1"]["arms"]["control_bf16"]["geometry"]["max_bond_outliers"] = 5
    with pytest.raises(ValueError, match="control bond outliers differ"):
        psm.extract_accuracy_pcie(g51, g51_tail, g52)

    g51_tail_gpu = psm.load_json(data_root / psm.GATE51_TAIL_REL)
    g51_tail_gpu["gpu_name"] = "NVIDIA GeForce RTX 5090"
    g52_ok = psm.load_json(data_root / psm.GATE52_REL)
    with pytest.raises(ValueError, match="GPU mismatch"):
        psm.extract_accuracy_pcie(g51, g51_tail_gpu, g52_ok)

    g54_pro = psm.load_json(data_root / psm.GATE54B_PRO6000_REL)
    g54_pro["bench_rows"] = g54_pro["bench_rows"][:-1]
    with pytest.raises(ValueError, match="missing kernel benchmark lengths"):
        psm.extract_pro6000_kernel_speed(g54_pro)

    g54_5090 = psm.load_json(data_root / psm.GATE54B_5090_REL)
    g54_5090["bench_rows"] = g54_5090["bench_rows"][:-1]
    with pytest.raises(ValueError, match="missing kernel benchmark lengths"):
        psm.extract_rtx5090_addon(g54_5090)

    g56 = psm.load_json(data_root / psm.GATE56_REL)
    g56["arms"]["real_v2_int4_bf16qkv"]["live_cache_gpu_mib"] = 999.0
    with pytest.raises(ValueError, match="INT4 arms disagree on live_cache_gpu_mib"):
        psm.extract_e2e_l1(g56)

    g56_peak = psm.load_json(data_root / psm.GATE56_REL)
    g56_peak["arms"]["real_v2_u2max_3d_bf16qkv"]["diff_peak_allocated_gib"] = 8.0
    with pytest.raises(ValueError, match="u2_max \\+ 3D arms disagree on diff_peak_allocated_gib"):
        psm.extract_e2e_l1(g56_peak)

    g56_heads = psm.load_json(data_root / psm.GATE56_REL)
    g56_heads["arms"]["real_v2_int4_tf32"]["heads_peak_allocated_gib"] = 10.5
    with pytest.raises(ValueError, match="arms disagree on heads_peak_allocated_gib"):
        psm.extract_e2e_l1(g56_heads)


def test_real_gate_jsons_exact_values_and_render(psm, tmp_path, capsys):
    required = [
        psm.DEFAULT_DATA_ROOT / rel
        for rel in (
            psm.GATE52A_REL,
            psm.GATE57A_REL,
            psm.GATE51_REL,
            psm.GATE51_TAIL_REL,
            psm.GATE52_REL,
            psm.GATE54B_PRO6000_REL,
            psm.GATE54B_5090_REL,
            psm.GATE56_REL,
        )
    ]
    if not all(p.exists() for p in required):
        # Fallback to synthetic fixture if gitignored autoresearch JSONs are absent (e.g. clean CI).
        data_root = _make_synthetic_data_root(tmp_path / "synth", psm)
        paths = psm.render_all(data_root, tmp_path / "out_synth")
        assert len(paths) == 10
        return

    g52a = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE52A_REL)
    g57a = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE57A_REL)
    g51 = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE51_REL)
    g51_tail = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE51_TAIL_REL)
    g52 = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE52_REL)
    g54_pro6000 = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE54B_PRO6000_REL)
    g54_5090 = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE54B_5090_REL)
    g56 = psm.load_json(psm.DEFAULT_DATA_ROOT / psm.GATE56_REL)

    # 1. Trunk Z zero-heuristic recovery & bit budgets (RTX PRO 6000: 28329 + 28489)
    trunk = psm.extract_trunk_z(g52a, g57a)
    assert trunk["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert trunk["samples"] == 5
    assert trunk["passes"] == 11
    assert trunk["steps"] == 200
    assert trunk["n_valid"] == 1872
    assert [r["arm"] for r in trunk["accuracy_rows"]] == [
        "control_bf16",
        "z_mxfp8_i4lo_sub_ef",
        "z_mxfp8_i4lo_sub_restore",
        "z_i4hi_i8lo_sub_restore",
        "z_i4hi_i4lo_sub_restore",
        "z_mxfp8_blk_no_ef",
        "z_mxfp8_sub_no_ef",
        "z_int4_sub_ef",
        "z_int4_sub_no_ef",
    ]
    assert [round(r["mean_lddt"], 4) for r in trunk["accuracy_rows"]] == [
        0.8346,
        0.8345,
        0.8346,
        0.8345,
        0.8331,
        0.8356,
        0.8301,
        0.2791,
        0.1488,
    ]
    assert [round(r["rank_conf"], 4) for r in trunk["accuracy_rows"][:7]] == [
        0.7284,
        0.7363,
        0.7356,
        0.7302,
        0.6678,
        0.6432,
        0.6292,
    ]
    assert [r["collapsed"] for r in trunk["accuracy_rows"]] == [False] * 7 + [True, True]
    assert all(
        r["max_bond_outliers"] == 0 and r["max_angle_outliers"] == 0
        for r in trunk["accuracy_rows"][:7]
    )
    assert [r["gpu_bits"] for r in trunk["budget_rows"]] == [16.0, 4.5, 8.25, 8.25]
    assert [round(r["gpu_cut_x"], 2) for r in trunk["budget_rows"]] == [1.00, 3.56, 1.94, 1.94]
    assert [r["pcie_eff_bits"] for r in trunk["budget_rows"]] == [16.0, 8.5, 4.5, 4.0]
    assert [round(r["pcie_cut_x"], 2) for r in trunk["budget_rows"]] == [1.00, 1.88, 3.56, 4.00]

    # 2. Diffusion accuracy & PCIe exact checks (RTX PRO 6000: 28328 + 28482 + 28330)
    acc = psm.extract_accuracy_pcie(g51, g51_tail, g52)
    assert acc["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert [r["max_bond_outliers"] for r in acc["bond_rows"]] == [
        0, 0, 0, 0, 0, 0, 0, 1, 2, 17, 19, 170, 1868
    ]
    assert [r["arm"] for r in acc["bond_rows"]] == [
        "control_bf16",
        "l_int4_all200_nores",
        "decdec_u2max_s16_3d_r12_t16",
        "decdec_int3_s16_3d_r12_t16",
        "decdec_mxfp4_s16_3d_r16",
        "decdec_nvfp4_s16_3d_r16",
        "decdec_u2max_s16_seq_matched",
        "decdec_u2max_s16_mag_matched",
        "l_int3_all200_nores",
        "l_nvfp4_all200_nores",
        "decdec_nvfp4_s16_mag_matched",
        "l_u2max_all200_nores",
        "l_mxfp4_all200_nores",
    ]
    assert [round(r["eff_pcie_pct"], 3) for r in acc["pcie_rows"]] == [100.0, 2.689, 2.67, 1.138, 1.14]
    assert [round(r["drop_x"], 1) for r in acc["pcie_rows"]] == [1.0, 37.2, 37.5, 87.9, 87.7]
    assert acc["int4_callout"]["eff_pcie_pct"] == 0.0
    assert acc["int4_callout"]["max_bond_outliers"] == 0

    # 3. RTX PRO 6000 kernel speed & 200-step recomputed checks (28325)
    pro = psm.extract_pro6000_kernel_speed(g54_pro6000)
    assert pro["gpu_short"] == "RTX PRO 6000 Blackwell"
    assert pro["pcie_gen"] == 5
    assert pro["repeats"] == 9
    assert list(pro["series"].keys()) == [
        "bf16_hoststack_pipelined",
        "bf16_resident",
        "bf16_resident_grouped",
        "v2_r1_int4",
        "v2_r1_u2max_decdec_pipelined",
        "v2_r3_int4",
    ]
    rp = pro["ratios_8192"]
    assert rp["int4_vs_offload_x"] == pytest.approx(38.910 / 6.871, rel=1e-4)
    assert round(rp["int4_vs_offload_x"], 2) == 5.66
    assert round(rp["int4_vs_resident_x"], 2) == 1.11
    assert round(rp["u2_pipe_low_sigma_vs_offload_x"], 2) == 2.76
    assert rp["u2_pipe_200step_vs_offload_x"] == pytest.approx(186.77 / 47.25, rel=1e-4)
    assert round(rp["u2_pipe_200step_vs_offload_x"], 2) == 3.95
    assert rp["r3_spill_vs_r1_int4_x"] == pytest.approx(16.223 / 6.871, rel=1e-4)
    assert round(rp["r3_spill_vs_r1_int4_x"], 2) == 2.36
    assert [r["time_s"] for r in pro["recomputed_8192_rows"]] == [186.77, 36.47, 31.37, 32.98, 47.25]

    # 4. Real E2E AF3 L1 diffusion time and clean-peak memory checks (RTX PRO 6000: 28481)
    e2e = psm.extract_e2e_l1(g56)
    assert e2e["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert e2e["passes"] == 11
    assert e2e["steps"] == 200
    assert e2e["samples"] == 5
    assert e2e["heads_peak_gib"] == pytest.approx(9.565, abs=1e-3)
    assert [round(r["diff_and_heads_s"], 2) for r in e2e["time_rows"]] == [80.03, 56.42, 54.05, 58.22, 56.97]
    assert [round(r["pack_s"], 3) for r in e2e["time_rows"]] == [0.0, 0.41, 0.398, 4.614, 4.58]
    assert [round(r["speedup_diff_x"], 2) for r in e2e["time_rows"]] == [1.00, 1.42, 1.48, 1.37, 1.40]
    assert [round(r["speedup_total_x"], 2) for r in e2e["time_rows"]] == [1.00, 1.41, 1.47, 1.27, 1.30]
    assert [round(r["diff_peak_gib"], 3) for r in e2e["cache_rows"]] == [9.124, 6.968, 6.697]
    assert [round(r["peak_saved_gib"], 3) for r in e2e["cache_rows"]] == [0.0, 2.156, 2.427]
    assert [r["base_mib"] for r in e2e["cache_rows"]] == [3072.0, 864.0, 576.0]
    assert [round(r["total_mib"], 2) for r in e2e["cache_rows"]] == [3072.0, 864.0, 586.01]
    assert [round(r["reduction_x"], 2) for r in e2e["cache_rows"]] == [1.00, 3.56, 5.24]
    assert e2e["cache_rows"][2]["slab_mib"] == pytest.approx(10.01, abs=0.05)
    assert all(r["max_bond_outliers"] == 0 and r["max_angle_outliers"] == 0 for r in e2e["cache_rows"])

    # 5. Dedicated RTX 5090 add-on exact checks (28112)
    r5090 = psm.extract_rtx5090_addon(g54_5090)
    assert r5090["gpu_short"] == "RTX 5090"
    assert r5090["pcie_gen"] == 5
    assert r5090["repeats"] == 9
    assert list(r5090["series"].keys()) == [
        "bf16_hoststack_pipelined",
        "bf16_resident",
        "bf16_resident_grouped",
        "v2_r1_int4",
        "v2_r1_u2max",
        "v2_r3_int4",
    ]
    r5 = r5090["ratios_8192"]
    assert r5["int4_vs_offload_x"] == pytest.approx(40.533 / 7.758, rel=1e-4)
    assert round(r5["int4_vs_offload_x"], 2) == 5.22
    assert round(r5["int4_vs_resident_x"], 2) == 1.07
    assert round(r5["int4_vs_grouped_x"], 2) == 1.02
    assert round(r5["u2_attn_vs_offload_x"], 2) == 4.71
    assert round(r5["r3_spill_vs_r1_int4_x"], 2) == 2.60

    # 6. End-to-end render of all 5 figures from real JSONs into tmp_path
    out_dir = tmp_path / "real_out"
    paths = psm.render_all(psm.DEFAULT_DATA_ROOT, out_dir)
    out_text = capsys.readouterr().out
    assert "4090" not in out_text
    assert "rank_conf=0.7363" in out_text
    assert "37.5x drop" in out_text
    assert "87.9x drop" in out_text
    assert "5.66" in out_text
    assert "3.95" in out_text
    assert "1.48x" in out_text
    assert "1.47x total" in out_text
    assert "diff_peak=6.697 GiB (saved=2.427 GiB)" in out_text
    assert "5.24x" in out_text
    assert "5.22" in out_text
    assert len(paths) == 10
    expected_files = {
        f"{stem}.{ext}"
        for stem in (
            psm.STEM_TRUNK_Z,
            psm.STEM_ACC_PCIE,
            psm.STEM_KERNEL_SPEED,
            psm.STEM_E2E_L1,
            psm.STEM_RTX5090_ADDON,
        )
        for ext in ("png", "pdf")
    }
    assert {p.name for p in paths} == expected_files
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    _assert_pdf_omits_header(out_dir / f"{psm.STEM_TRUNK_Z}.pdf", [psm.TITLE_TRUNK_Z, "zero pass-9 fallback"])
    _assert_pdf_omits_header(out_dir / f"{psm.STEM_ACC_PCIE}.pdf", [psm.TITLE_ACC_PCIE, "Gates 51 and 52-B"])
    _assert_pdf_omits_header(
        out_dir / f"{psm.STEM_KERNEL_SPEED}.pdf",
        [psm.TITLE_KERNEL_SPEED, "5 samples", "Per-block median", "H=16, D=48"],
    )
    _assert_pdf_omits_header(out_dir / f"{psm.STEM_E2E_L1}.pdf", [psm.TITLE_E2E_L1, "cached BF16 trunk"])
    _assert_pdf_omits_header(
        out_dir / f"{psm.STEM_RTX5090_ADDON}.pdf",
        [psm.TITLE_RTX5090_ADDON, "5 samples", "Per-block median", "H=16, D=48"],
    )
