"""Real-matplotlib tests for benchmarks/figures/plot_split_mantissa_section12.py.

Run with:
    uv run pytest -v tests/accuracy/test_plot_split_mantissa_section12.py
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
def s12(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_split_mantissa_section12")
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


def _make_synthetic_data_root(root: Path, s12) -> Path:
    """Create a complete synthetic 7-file Section 1.2 dataset matching audited schemas."""
    gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    hw = {
        "cuda": True,
        "gpu_name": gpu,
        "sf_card_bus": "00000000:38:00.0",
        "nvidia_smi_rows": [
            f"00000000:16:00.0, {gpu}, 1, 5, 16, 180 MHz, 38.0 W, 600.0 W",
            f"00000000:38:00.0, {gpu}, 1, 5, 16, 180 MHz, 35.2 W, 600.0 W",
        ],
    }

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

    def _t_mode(alloc: float, res: float, gpu_z: float, host_z: float, med: float, off_med: float, res_med: float) -> dict:
        return {
            "status": "ok",
            "peak_allocated_gib": alloc,
            "peak_reserved_gib": res,
            "persistent_z_gpu_gib": gpu_z,
            "host_z_gib": host_z,
            "median_s": med,
            "min_s": round(med * 0.99, 4),
            "max_s": round(med * 1.01, 4),
            "speedup_vs_bf16_host_offload_x": round(off_med / med, 3),
            "speedup_vs_bf16_resident_x": round(res_med / med, 3),
        }

    part_a = {
        "2048": {
            "n": 2048,
            "name": "L1",
            "modes": {
                "bf16_resident": _t_mode(3.36, 3.41, 1.0, 0.0, 0.1124, 0.1861, 0.1124),
                "bf16_host_offload": _t_mode(2.77, 2.90, 0.0, 1.0, 0.1861, 0.1861, 0.1124),
                "mxfp8_i4lo": _t_mode(3.14, 3.23, 0.52, 0.28, 0.1589, 0.1861, 0.1124),
                "int4_i8lo": _t_mode(3.00, 3.16, 0.28, 0.53, 0.1695, 0.1861, 0.1124),
            },
        },
        "4096": {
            "n": 4096,
            "name": "9rvy",
            "modes": {
                "bf16_resident": _t_mode(9.64, 9.70, 4.0, 0.0, 0.6898, 0.9009, 0.6898),
                "bf16_host_offload": _t_mode(6.53, 10.19, 0.0, 4.0, 0.9009, 0.9009, 0.6898),
                "mxfp8_i4lo": _t_mode(8.30, 8.45, 2.06, 1.13, 0.8676, 0.9009, 0.6898),
                "int4_i8lo": _t_mode(7.55, 7.78, 1.13, 2.13, 0.8949, 0.9009, 0.6898),
            },
        },
        "8192": {
            "n": 8192,
            "name": "9Z6Z",
            "modes": {
                "bf16_resident": _t_mode(34.24, 34.31, 16.0, 0.0, 5.1271, 5.8091, 5.1271),
                "bf16_host_offload": _t_mode(20.30, 35.30, 0.0, 16.0, 5.8091, 5.8091, 5.1271),
                "mxfp8_i4lo": _t_mode(27.97, 28.41, 8.25, 4.5, 5.8492, 5.8091, 5.1271),
                "int4_i8lo": _t_mode(24.60, 25.24, 4.5, 8.5, 6.0215, 5.8091, 5.1271),
            },
        },
        "10240": {
            "n": 10240,
            "name": "9QX1",
            "modes": {
                "bf16_resident": _t_mode(52.56, 52.63, 25.0, 0.0, 10.4961, 11.0462, 10.4961),
                "bf16_host_offload": _t_mode(30.31, 53.88, 0.0, 25.0, 11.0462, 11.0462, 10.4961),
                "mxfp8_i4lo": _t_mode(42.48, 43.02, 12.89, 7.03, 11.4498, 11.0462, 10.4961),
                "int4_i8lo": _t_mode(37.09, 37.86, 7.03, 13.28, 11.4926, 11.0462, 10.4961),
            },
        },
    }

    def _d_arm(
        alloc: float,
        res: float,
        tot_s: float,
        off_s: float,
        res_s: float | None,
        tile_frac: float | None = None,
        slab_mib: float | None = None,
    ) -> dict:
        out = {
            "status": "ok",
            "diff_peak_allocated_gib": alloc,
            "diff_peak_reserved_gib": res,
            "diffusion_total_s": tot_s,
            "denoise_s": tot_s * 0.96,
            "cache_gpu_gib": alloc * 0.25,
            "cache_host_gib": 0.0,
            "total_speedup_vs_bf16_host_x": round(off_s / tot_s, 3),
            "total_speedup_vs_bf16_resident_x": None if res_s is None else round(res_s / tot_s, 3),
        }
        if tile_frac is not None:
            out["u2max_3d_session"] = {"mean_active_tile_frac": tile_frac, "slab_gpu_mib": slab_mib}
        return out

    part_b = {
        "2k": {
            "name": "L1",
            "n_valid": 1872,
            "target_n": 2048,
            "arms": {
                "bf16_resident": _d_arm(11.4, 12.2, 40.9, 42.2, 40.9),
                "bf16_host_offload": _d_arm(8.7, 9.5, 42.2, 42.2, 40.9),
                "packed_int4": _d_arm(9.3, 10.1, 40.0, 42.2, 40.9),
                "packed_u2max_3d": _d_arm(9.0, 9.6, 40.4, 42.2, 40.9, 0.1039, 10.4),
            },
        },
        "4k": {
            "name": "9rvy",
            "n_valid": 3708,
            "target_n": 4096,
            "arms": {
                "bf16_resident": _d_arm(27.7, 29.1, 97.6, 107.9, 97.6),
                "bf16_host_offload": _d_arm(16.8, 18.1, 107.9, 107.9, 97.6),
                "packed_int4": _d_arm(19.2, 20.5, 93.9, 107.9, 97.6),
                "packed_u2max_3d": _d_arm(18.1, 19.2, 95.5, 107.9, 97.6, 0.0724, 28.5),
            },
        },
        "8k": {
            "name": "9Z6Z",
            "n_valid": 7560,
            "target_n": 8192,
            "arms": {
                "bf16_resident": _d_arm(78.3, 80.8, 252.5, 322.6, 252.5),
                "bf16_host_offload": _d_arm(34.3, 36.9, 322.6, 322.6, 252.5),
                "packed_int4": _d_arm(43.8, 46.4, 236.6, 322.6, 252.5),
                "packed_u2max_3d": _d_arm(39.5, 41.8, 241.1, 322.6, 252.5, 0.0650, 100.3),
            },
        },
        "10k": {
            "name": "9QX1",
            "n_valid": 9694,
            "target_n": 10240,
            "arms": {
                "bf16_resident": {
                    "status": "oom",
                    "diff_peak_allocated_gib": 93.53,
                    "diff_peak_reserved_gib": 93.92,
                    "cuda_graph_oom": True,
                    "eager_oom": True,
                    "error": "CUDA out of memory. GPU 0 has a total capacity of 94.97 GiB.",
                },
                "bf16_host_offload": _d_arm(43.8, 47.1, 470.3, 470.3, None),
                "packed_int4": _d_arm(58.7, 61.9, 323.3, 470.3, None),
                "packed_u2max_3d": _d_arm(51.8, 54.8, 331.0, 470.3, None, 0.0635, 148.8),
            },
        },
    }

    li = {
        "benchmark": "long_input_split_mantissa_scaling",
        "allocator": "expandable_segments",
        "gpu_hw_state": hw,
        "config": {"trunk_repeats": 3, "num_samples": 5, "num_steps": 200},
        "part_a_trunk": part_a,
        "part_b_diffusion": part_b,
    }

    _write_json(root / s12.GATE57A_REL, g57a)
    _write_json(root / s12.GATE52A_REL, g52a)
    _write_json(root / s12.GATE51_REL, g51)
    _write_json(root / s12.GATE52B_REL, g52b)
    _write_json(root / s12.GATE56_REL, g56)
    _write_json(root / s12.E2E_29333_REL, e2e)
    _write_json(root / s12.SCALING_29393_REL, li)
    return root


def _assert_pdf_omits_header(pdf_path: Path, forbidden_fragments: list[str]) -> None:
    if shutil.which("pdftotext") is None:
        return
    txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
    for frag in forbidden_fragments:
        assert frag not in txt, f"{pdf_path.name} unexpectedly contains header text: {frag!r}"


def test_cli_help_succeeds():
    script = ROOT / "benchmarks" / "figures" / "plot_split_mantissa_section12.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--data-root" in proc.stdout
    assert "--out-dir" in proc.stdout


def test_script_style_and_shared_series_guards(s12):
    script_text = (ROOT / "benchmarks" / "figures" / "plot_split_mantissa_section12.py").read_text(encoding="utf-8")
    assert "\u2014" not in script_text
    assert re.search(r"#[0-9A-Fa-f]{6}\b", script_text) is None, "hardcoded hex color found; use fs.PALETTE"
    for req_call in ("fs.apply()", "fs.header(", "fs.settings(", "fs.save("):
        assert req_call in script_text

    # Figure 2 and Figure 3 share exact 3-series colors and hatches in identical order
    # (comparing ONLY against BF16 (GPU)), with zero banned jargon in plain display labels.
    assert len(s12.TRUNK_MODE_SPEC) == 3
    assert len(s12.DIFF_MODE_SPEC) == 3
    assert [c for _, _, c, _ in s12.TRUNK_MODE_SPEC] == [c for _, _, c, _ in s12.DIFF_MODE_SPEC]
    assert [h for _, _, _, h in s12.TRUNK_MODE_SPEC] == [h for _, _, _, h in s12.DIFF_MODE_SPEC]
    for _, label, _, _ in (*s12.TRUNK_MODE_SPEC, *s12.DIFF_MODE_SPEC):
        low = label.lower()
        for banned in (
            "u2_max",
            "resident",
            "host offload",
            "offload",
            "bucket",
            "ours-balanced",
            "ours-compact",
            "dma",
            "reuse",
        ):
            assert banned not in low, f"banned jargon {banned!r} found in display label {label!r}"


def _assert_pdf_has_no_jargon(pdf_path: Path) -> None:
    if shutil.which("pdftotext") is None:
        return
    txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True).lower()
    for banned in (
        "u2_max",
        "resident",
        "host offload",
        "offload",
        "bucket",
        "ours-balanced",
        "ours-compact",
        "dma",
        "reuse",
        "split-mantissa",
    ):
        assert banned not in txt, f"{pdf_path.name} unexpectedly contains jargon: {banned!r}"


def test_render_all_synthetic_writes_nonempty_png_and_header_free_pdf(s12, tmp_path, monkeypatch):
    data_root = _make_synthetic_data_root(tmp_path / "data", s12)
    out_dir = tmp_path / "out"

    header_states: dict[str, list[bool]] = {}
    header_texts: dict[str, list[str]] = {}
    axis_meta: dict[str, list[tuple[str, list[str]]]] = {}
    orig_savefig = s12.plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        p = Path(fname)
        head_nodes = [t for t in fig.texts if t.get_gid() == s12.fs._HEADER_GID]
        header_states[p.name] = [t.get_visible() for t in head_nodes]
        header_texts[p.name] = [t.get_text() for t in head_nodes]
        axis_meta[p.name] = [
            (ax.get_xlabel(), [lbl.get_text() for lbl in ax.get_xticklabels()])
            for ax in fig.axes
        ]
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(s12.plt.Figure, "savefig", spy_savefig)

    paths = s12.render_all(data_root, out_dir)
    assert len(paths) == 6
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    expected_ticks = ["2k\n(L1)", "4k\n(9rvy)", "8k\n(9Z6Z)", "10k\n(9QX1)"]
    for stem in (s12.STEM_MEMORY, s12.STEM_SPEED):
        assert len(axis_meta[f"{stem}.png"]) == 2
        for xlabel, xticks in axis_meta[f"{stem}.png"]:
            assert xlabel == "Target protein (sequence length)"
            assert xticks == expected_ticks
        joined_hdr = " ".join(header_texts[f"{stem}.png"])
        assert "38:00.0" in joined_hdr
        assert "shared-node" not in joined_hdr.lower()
        assert "16:00.0" not in joined_hdr

    expected_headers = {
        s12.STEM_ACCURACY: [s12.TITLE_ACCURACY, "RTX PRO 6000 Blackwell", "CCP4 bond check"],
        s12.STEM_MEMORY: [s12.TITLE_MEMORY, "RTX PRO 6000 Blackwell", "Both panels: L1, 9rvy, 9Z6Z, 9QX1"],
        s12.STEM_SPEED: [s12.TITLE_SPEED, "RTX PRO 6000 Blackwell", "exclusive fuse3 38:00.0"],
    }
    for stem, forbidden in expected_headers.items():
        assert header_states[f"{stem}.png"] == [True, True]
        assert header_states[f"{stem}.pdf"] == [False, False]
        _assert_pdf_omits_header(out_dir / f"{stem}.pdf", forbidden)
        _assert_pdf_has_no_jargon(out_dir / f"{stem}.pdf")

    # Fallback when Part A lacks "name" still formats N=... cleanly.
    li_no_name = s12.load_json(data_root / s12.SCALING_29393_REL)
    for sz in li_no_name["part_a_trunk"].values():
        sz.pop("name", None)
    sc_fb = s12.extract_scaling_29393(li_no_name)
    assert [r["tick_label"] for r in sc_fb["trunk"]] == [
        "2k\n(N=2,048)",
        "4k\n(N=4,096)",
        "8k\n(N=8,192)",
        "10k\n(N=10,240)",
    ]


def test_extractors_reject_invalid_inputs(s12, tmp_path):
    data_root = _make_synthetic_data_root(tmp_path / "bad_data", s12)
    g57a = s12.load_json(data_root / s12.GATE57A_REL)
    g52a = s12.load_json(data_root / s12.GATE52A_REL)
    g51 = s12.load_json(data_root / s12.GATE51_REL)
    g52b = s12.load_json(data_root / s12.GATE52B_REL)
    g56 = s12.load_json(data_root / s12.GATE56_REL)
    e2e = s12.load_json(data_root / s12.E2E_29333_REL)
    li = s12.load_json(data_root / s12.SCALING_29393_REL)

    # GPU mismatch across accuracy JSONs.
    g51_gpu = json.loads(json.dumps(g51))
    g51_gpu["gpu_name"] = "NVIDIA H100 PCIe"
    with pytest.raises(ValueError, match="GPU mismatch"):
        s12.extract_accuracy_all_modes(g57a, g52a, g51_gpu, g52b, g56, e2e)

    # Passing E2E arm with non-zero broken bonds must raise.
    e2e_bad = json.loads(json.dumps(e2e))
    e2e_bad["arms"]["e2e_mxfp8_i4ef__diff_int4"]["geometry"]["max_bond_outliers"] = 1
    with pytest.raises(ValueError, match="expected 0/0 bond/angle outliers"):
        s12.extract_accuracy_all_modes(g57a, g52a, g51, g52b, g56, e2e_bad)

    # Failing Diffusion arm with 0 broken bonds must raise.
    g51_zero = json.loads(json.dumps(g51))
    g51_zero["targets"]["L1"]["arms"]["l_mxfp4_all200_nores"]["geometry"]["max_bond_outliers"] = 0
    with pytest.raises(ValueError, match="expected >0 broken bonds"):
        s12.extract_accuracy_all_modes(g57a, g52a, g51_zero, g52b, g56, e2e)

    # Missing Trunk Z arm.
    g57a_miss = json.loads(json.dumps(g57a))
    del g57a_miss["targets"]["L1"]["arms"]["z_mxfp8_i4lo_sub_ef"]
    with pytest.raises(ValueError, match="missing Trunk Z L1 arm"):
        s12.extract_accuracy_all_modes(g57a_miss, g52a, g51, g52b, g56, e2e)

    # Invalid min/median ordering in 29393 Trunk Z timings.
    li_bad_t = json.loads(json.dumps(li))
    li_bad_t["part_a_trunk"]["2048"]["modes"]["mxfp8_i4lo"]["min_s"] = 99.0
    with pytest.raises(ValueError, match="invalid Trunk Z metrics"):
        s12.extract_scaling_29393(li_bad_t)

    # Unexpected OOM on 8k Diffusion L.
    li_oom8 = json.loads(json.dumps(li))
    li_oom8["part_b_diffusion"]["8k"]["arms"]["packed_int4"]["status"] = "oom"
    with pytest.raises(ValueError, match="unexpected OOM"):
        s12.extract_scaling_29393(li_oom8)

    # Unparseable VRAM capacity string in 10k OOM error.
    li_bad_err = json.loads(json.dumps(li))
    li_bad_err["part_b_diffusion"]["10k"]["arms"]["bf16_resident"]["error"] = "generic oom"
    with pytest.raises(ValueError, match="unable to parse GPU VRAM capacity"):
        s12.extract_scaling_29393(li_bad_err)


def test_real_section12_jsons_exact_values_and_render(s12, tmp_path, capsys, monkeypatch):
    required = [
        s12.DEFAULT_DATA_ROOT / rel
        for rel in (
            s12.GATE57A_REL,
            s12.GATE52A_REL,
            s12.GATE51_REL,
            s12.GATE52B_REL,
            s12.GATE56_REL,
            s12.E2E_29333_REL,
            s12.SCALING_29393_REL,
        )
    ]
    if not all(p.exists() for p in required):
        data_root = _make_synthetic_data_root(tmp_path / "synth", s12)
        paths = s12.render_all(data_root, tmp_path / "out_synth")
        assert len(paths) == 6
        return

    g57a = s12.load_json(s12.DEFAULT_DATA_ROOT / s12.GATE57A_REL)
    g52a = s12.load_json(s12.DEFAULT_DATA_ROOT / s12.GATE52A_REL)
    g51 = s12.load_json(s12.DEFAULT_DATA_ROOT / s12.GATE51_REL)
    g52b = s12.load_json(s12.DEFAULT_DATA_ROOT / s12.GATE52B_REL)
    g56 = s12.load_json(s12.DEFAULT_DATA_ROOT / s12.GATE56_REL)
    e2e = s12.load_json(s12.DEFAULT_DATA_ROOT / s12.E2E_29333_REL)
    li = s12.load_json(s12.DEFAULT_DATA_ROOT / s12.SCALING_29393_REL)

    # 1. Accuracy (Trunk Z + Diffusion L + Combined Whole-Model E2E 29333).
    acc = s12.extract_accuracy_all_modes(g57a, g52a, g51, g52b, g56, e2e)
    assert acc["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert acc["n_valid"] == 1872
    assert [r["rank_conf"] for r in acc["trunk_rows"]] == pytest.approx(
        [-99.4592, 0.6292, 0.6678, 0.7302, 0.7356, 0.7363, 0.7284],
        abs=1e-4,
    )
    assert [r["max_bond"] for r in acc["diff_rows"]] == [1868, 170, 17, 2, 0, 0, 0, 0, 0, 0]
    e2e_rows = [r for r in acc["diff_rows"] if r["role"] == "e2e_pass"]
    assert [round(r["mean_tm"], 4) for r in e2e_rows] == [0.8356, 0.8364, 0.8365]

    # 2. Memory & Speed Scaling (exclusive 38:00.0 29393, 2k-10k real AF3 proteins).
    sc = s12.extract_scaling_29393(li)
    assert sc["gpu_name"] == "RTX PRO 6000 Blackwell"
    assert sc["bus"] == "38:00.0"
    assert sc["exclusive_card_of_record"] is True
    assert sc["vram_limit_gib"] == pytest.approx(94.97, abs=1e-2)
    assert sc["target_names"] == ["L1", "9rvy", "9Z6Z", "9QX1"]
    expected_ticks = ["2k\n(L1)", "4k\n(9rvy)", "8k\n(9Z6Z)", "10k\n(9QX1)"]
    assert [r["tick_label"] for r in sc["trunk"]] == expected_ticks
    assert [r["tick_label"] for r in sc["diff"]] == expected_ticks

    t10 = sc["trunk"][3]["modes"]
    assert t10["bf16_resident"]["alloc_gib"] == pytest.approx(52.559, abs=1e-3)
    assert t10["mxfp8_i4lo"]["alloc_gib"] == pytest.approx(42.481, abs=1e-3)
    assert t10["int4_i8lo"]["alloc_gib"] == pytest.approx(37.091, abs=1e-3)
    assert t10["bf16_resident"]["median_s"] == pytest.approx(10.4961, abs=1e-4)
    assert t10["mxfp8_i4lo"]["median_s"] == pytest.approx(11.4498, abs=1e-4)
    assert t10["int4_i8lo"]["median_s"] == pytest.approx(11.4926, abs=1e-4)

    sm = sc["summary"]
    assert sm["trunk_10k_mxfp8_save_gib"] == pytest.approx(10.078, abs=1e-3)
    assert sm["trunk_10k_int4_save_gib"] == pytest.approx(15.468, abs=1e-3)
    assert sm["trunk_10k_mxfp8_host_gib"] == pytest.approx(7.031, abs=1e-3)
    assert sm["trunk_10k_int4_host_gib"] == pytest.approx(13.281, abs=1e-3)
    assert sm["diff_8k_u2_save_gib"] == pytest.approx(38.833, abs=1e-3)
    assert sm["diff_10k_u2_tile_pct"] == pytest.approx(6.347, abs=1e-3)
    assert sm["diff_10k_u2_slab_mib"] == pytest.approx(148.813, abs=1e-2)
    assert sm["diff_int4_min_x"] == pytest.approx(1.024, abs=1e-3)
    assert sm["diff_int4_max_x"] == pytest.approx(1.067, abs=1e-3)
    assert sm["diff_2b_min_x"] == pytest.approx(1.015, abs=1e-3)
    assert sm["diff_2b_max_x"] == pytest.approx(1.047, abs=1e-3)

    assert [row["modes"]["mxfp8_i4lo"]["speedup_vs_resident_x"] for row in sc["trunk"]] == pytest.approx(
        [0.707, 0.795, 0.877, 0.917],
        abs=1e-3,
    )
    assert [row["modes"]["int4_i8lo"]["speedup_vs_resident_x"] for row in sc["trunk"]] == pytest.approx(
        [0.663, 0.771, 0.851, 0.913],
        abs=1e-3,
    )
    d8 = sc["diff"][2]["arms"]
    d10 = sc["diff"][3]["arms"]
    assert set(d10.keys()) == {"bf16_resident", "packed_int4", "packed_u2max_3d"}
    assert d8["bf16_resident"]["total_s"] == pytest.approx(252.443, abs=1e-2)
    assert d8["packed_int4"]["total_s"] == pytest.approx(236.565, abs=1e-2)
    assert d8["packed_u2max_3d"]["total_s"] == pytest.approx(241.005, abs=1e-2)
    assert d8["packed_int4"]["vs_resident_x"] == pytest.approx(1.067, abs=1e-3)
    assert d8["packed_u2max_3d"]["vs_resident_x"] == pytest.approx(1.047, abs=1e-3)
    assert d10["bf16_resident"]["status"] == "oom"
    assert d10["packed_int4"]["total_s"] == pytest.approx(323.127, abs=1e-2)
    assert d10["packed_u2max_3d"]["total_s"] == pytest.approx(329.433, abs=1e-2)

    # 3. End-to-end render of all 3 figures from real audited JSONs, verifying live axes & headers.
    header_texts: dict[str, str] = {}
    axis_meta: dict[str, list[tuple[str, list[str]]]] = {}
    orig_savefig = s12.plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        p = Path(fname)
        if p.suffix == ".png":
            header_texts[p.name] = " ".join(
                t.get_text() for t in fig.texts if t.get_gid() == s12.fs._HEADER_GID
            )
            axis_meta[p.name] = [
                (ax.get_xlabel(), [lbl.get_text() for lbl in ax.get_xticklabels()])
                for ax in fig.axes
            ]
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(s12.plt.Figure, "savefig", spy_savefig)

    out_dir = tmp_path / "real_out"
    paths = s12.render_all(s12.DEFAULT_DATA_ROOT, out_dir)
    out_text = capsys.readouterr().out
    assert "max_bonds=1868" in out_text
    assert "mxfp8_i4=42.481" in out_text
    assert "2b_i4=51.803" in out_text
    assert "0.917x gpu" in out_text
    assert "1.067x gpu" in out_text
    assert "323.127s" in out_text
    assert "329.433s" in out_text

    for stem in (s12.STEM_MEMORY, s12.STEM_SPEED):
        assert len(axis_meta[f"{stem}.png"]) == 2
        for xlabel, xticks in axis_meta[f"{stem}.png"]:
            assert xlabel == "Target protein (sequence length)"
            assert xticks == expected_ticks
        hdr = header_texts[f"{stem}.png"]
        assert "38:00.0" in hdr
        assert "shared-node" not in hdr.lower()
        assert "16:00.0" not in hdr

    assert len(paths) == 6
    expected_files = {
        f"{stem}.{ext}"
        for stem in (s12.STEM_ACCURACY, s12.STEM_MEMORY, s12.STEM_SPEED)
        for ext in ("png", "pdf")
    }
    assert {p.name for p in paths} == expected_files
    for p in paths:
        assert p.exists() and p.stat().st_size > 1024

    _assert_pdf_omits_header(out_dir / f"{s12.STEM_ACCURACY}.pdf", [s12.TITLE_ACCURACY, "RTX PRO 6000 Blackwell"])
    _assert_pdf_omits_header(out_dir / f"{s12.STEM_MEMORY}.pdf", [s12.TITLE_MEMORY, "RTX PRO 6000 Blackwell", "38:00.0"])
    _assert_pdf_omits_header(out_dir / f"{s12.STEM_SPEED}.pdf", [s12.TITLE_SPEED, "RTX PRO 6000 Blackwell", "38:00.0"])
    for stem in (s12.STEM_ACCURACY, s12.STEM_MEMORY, s12.STEM_SPEED):
        _assert_pdf_has_no_jargon(out_dir / f"{stem}.pdf")
