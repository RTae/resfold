"""Tests for ``benchmarks/figures/plot_gate68_70_diag_excised.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import benchmarks.figures.plot_gate68_70_diag_excised as pg


def _make_l2_summary_entry(worst_med: float, rule7_pass: int, total: int = 10) -> dict[str, Any]:
    return {
        "rule7_pass": rule7_pass,
        "ruleB_pass": 0,
        "total": total,
        "worst_ratio_med": worst_med,
        "worst_ratio_max": worst_med * 1.25,
    }


def _build_synthetic_fixtures(tmp_path: Path, *, scale: float = 1.0, diff_4k_gpu: bool = True) -> dict[str, Path]:
    """Write self-contained Gate 68, 69, and 70 synthetic JSON fixtures into ``tmp_path``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    gpu_main = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    gpu_g69_4k = "NVIDIA H100 PCIe" if diff_4k_gpu else gpu_main

    def _trimul_map(base_offset: float) -> dict[str, Any]:
        return {
            "int8_1x64_w1": _make_l2_summary_entry((4.2 + base_offset) * scale, 10),
            "r64_int8_1x128": _make_l2_summary_entry((3.8 + base_offset) * scale, 9),
            "int8_1x64_raw": _make_l2_summary_entry((6.1 + base_offset) * scale, 8),
            "mxfp8_w4": _make_l2_summary_entry((12.4 + base_offset) * scale, 0),
            "perrow_int8_w4": _make_l2_summary_entry((21.5 + base_offset) * scale, 0),
            "nvfp4_w4": _make_l2_summary_entry((44.0 + base_offset) * scale, 0),
        }

    def _triattn_g68_map(base_offset: float) -> dict[str, Any]:
        return {
            "qkv_int8_w4": _make_l2_summary_entry((1.15 + base_offset * 0.1) * scale, 10),
            "qkv_nvfp4_w4": _make_l2_summary_entry((24.0 + base_offset) * scale, 0),
        }

    def _triattn_g69_map(base_offset: float) -> dict[str, Any]:
        return {
            "qkv_fp8s_r32qk_w4": _make_l2_summary_entry((5.7 + base_offset) * scale, 10),
            "qkv_mxfp8_w4_ctrl": _make_l2_summary_entry((8.2 + base_offset) * scale, 7),
            "qkv_fp8s_raw": _make_l2_summary_entry((7.4 + base_offset) * scale, 4),
        }

    g68_2k = {
        "gate": "gate68_diag_compute_and_chain",
        "rule_7_bar": 10.0,
        "seed": 1,
        "case": "2k_30gd",
        "models": {
            "af3": {
                "gpu_name": gpu_main,
                "probe_recycle": 1,
                "trimul_summary": _trimul_map(0.0),
                "triattn_summary": _triattn_g68_map(0.0),
            },
            "boltz2": {
                "gpu_name": gpu_main,
                "probe_recycle": 1,
                "trimul_summary": _trimul_map(0.6),
                "triattn_summary": _triattn_g68_map(0.5),
            },
        },
    }
    g68_4k = {
        "gate": "gate68_diag_compute_and_chain",
        "rule_7_bar": 10.0,
        "seed": 1,
        "case": "4k_10fd",
        "models": {
            "af3": {
                "gpu_name": gpu_main,
                "probe_recycle": 1,
                "trimul_summary": _trimul_map(1.1),
                "triattn_summary": _triattn_g68_map(1.0),
            },
        },
    }
    g69_2k = {
        "gate": "gate69_sm120_rate_and_closed_loop",
        "rule_7_bar": 10.0,
        "seed": 1,
        "case": "2k_30gd",
        "models": {
            "af3": {
                "gpu_name": gpu_main,
                "probe_recycle": 1,
                "triattn_fp8_summary": _triattn_g69_map(0.0),
            },
            "boltz2": {
                "gpu_name": gpu_main,
                "probe_recycle": 1,
                "triattn_fp8_summary": _triattn_g69_map(0.4),
            },
        },
    }
    g69_4k = {
        "gate": "gate69_sm120_rate_and_closed_loop",
        "rule_7_bar": 10.0,
        "seed": 1,
        "case": "4k_10fd",
        "models": {
            "af3": {
                "gpu_name": gpu_g69_4k,
                "probe_recycle": 1,
                "triattn_fp8_summary": _triattn_g69_map(0.9),
            },
        },
    }

    def _rate_variant(ratio: float, tops: float, clock: float, rounds: int, opcodes: list[str] | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "rounds": rounds,
            "sm_clock_mhz_med": clock,
            "tops": tops,
            "ops_per_sm_clock_ratio_proxy_vs_bf16": ratio,
        }
        if opcodes is not None:
            entry["mma_opcodes"] = opcodes
        return entry

    g69_rate = {
        "gate": "gate69_sm120_rate_probe",
        "result": {
            "gpu_name": gpu_main,
            "compute_capability": "sm_120",
            "sm_count": 188,
            "baseline_telemetry": {"sm_clock_max_mhz": 2430.0},
            "cublas": {
                "8192x8192x8192": {
                    "variants": {
                        "cublas_bf16": _rate_variant(1.0, 390.0, 2280.0, 15),
                        "cublas_fp16": _rate_variant(0.98 * scale, 382.0, 2280.0, 15),
                        "cublas_int8": _rate_variant(1.88 * scale, 730.0, 2270.0, 15),
                        "cublas_fp8_e4m3_tensor_acc": _rate_variant(1.94 * scale, 760.0, 2270.0, 15),
                    }
                },
                "4096x4096x4096": {
                    "variants": {
                        "cublas_bf16": _rate_variant(1.0, 345.0, 2320.0, 15),
                        "cublas_fp16": _rate_variant(0.97 * scale, 336.0, 2320.0, 15),
                        "cublas_int8": _rate_variant(1.70 * scale, 590.0, 2315.0, 15),
                        "cublas_fp8_e4m3_tensor_acc": _rate_variant(1.76 * scale, 608.0, 2315.0, 15),
                    }
                },
            },
            "triton_dot_4096": {
                "variants": {
                    "triton_bf16": _rate_variant(
                        1.0, 285.0, 2325.0, 11, ["mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"]
                    ),
                    "triton_fp16": _rate_variant(
                        0.93 * scale, 265.0, 2325.0, 11, ["mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"]
                    ),
                    "triton_int8": _rate_variant(
                        1.36 * scale, 388.0, 2325.0, 11, ["mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"]
                    ),
                    "triton_fp8_e4m3": _rate_variant(
                        1.52 * scale, 433.0, 2325.0, 11, ["mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"]
                    ),
                }
            },
        },
    }

    def _make_gate70_cell(model: str, case: str, ctrl_tm: float, ctrl_lddt: float, ctrl_dockq: float, ctrl_clashes: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        recycles = 10 if model == "af3" else 3
        control = {
            "tm_score": ctrl_tm,
            "lddt": ctrl_lddt,
            "dockq_global": ctrl_dockq,
            "clashes_top": ctrl_clashes,
            "bond_outliers_top": 0,
            "angle_outliers_top": 0,
        }
        rows: list[dict[str, Any]] = [
            {
                "model": model,
                "case": case,
                "arm": "control_bf16",
                "gpu_name": gpu_main,
                "samples": 5,
                "recycles": recycles,
                "steps": 200,
                "seed": 1,
                "geometry_status": "ok",
                **control,
            }
        ]
        arms_dict: dict[str, Any] = {}
        for idx, (arm_key, _) in enumerate(pg.GATE70_ARMS[1:], start=1):
            if arm_key == "full_resfold_de4b4b_cl_fp8":
                tm, lddt, dockq = 0.15, 0.19, 0.02
                geom_ok = False
                geom_status = "skipped: missing expected consecutive polymer bond"
                clashes = None
            elif arm_key == "z_de4b4b_diag_compute_fp8" and model == "boltz2":
                tm, lddt, dockq = ctrl_tm + 0.002, ctrl_lddt - 0.003, ctrl_dockq + 0.002
                geom_ok = False
                geom_status = "ok"
                clashes = int(ctrl_clashes * 1.25 + 15)
            else:
                delta = 0.004 * idx * (0.5 if scale == 1.0 else 1.2)
                tm = min(0.99, ctrl_tm + delta)
                lddt = min(0.98, ctrl_lddt + delta * 0.25)
                dockq = min(0.88, ctrl_dockq + delta * 0.6)
                geom_ok = True
                geom_status = "ok"
                clashes = ctrl_clashes
            arms_dict[arm_key] = {
                "tm_score": tm,
                "lddt": lddt,
                "dockq_global": dockq,
                "geom_ok": geom_ok,
                "clashes_top": clashes,
                "bond_outliers_top": None if clashes is None else 0,
            }
            rows.append(
                {
                    "model": model,
                    "case": case,
                    "arm": arm_key,
                    "gpu_name": gpu_main,
                    "samples": 5,
                    "recycles": recycles,
                    "steps": 200,
                    "seed": 1,
                    "geometry_status": geom_status,
                    "tm_score": tm,
                    "lddt": lddt,
                    "dockq_global": dockq,
                    "clashes_top": clashes,
                    "bond_outliers_top": None if clashes is None else 0,
                }
            )
        return {"control": control, "arms": arms_dict}, rows

    c_af3_2k, r_af3_2k = _make_gate70_cell("af3", "2k_30gd", 0.85, 0.92, 0.69, 10)
    c_b2_2k, r_b2_2k = _make_gate70_cell("boltz2", "2k_30gd", 0.69, 0.89, 0.50, 60)
    c_af3_4k, r_af3_4k = _make_gate70_cell("af3", "4k_10fd", 0.80, 0.81, 0.39, 80)

    g70_2k = {
        "gate": "gate70_l3",
        "margin_origin": "gate_chosen_not_measured_floor",
        "margins": {"clash_ratio": 1.25, "clash_margin": 10},
        "cells": {"af3/2k_30gd": c_af3_2k, "boltz2/2k_30gd": c_b2_2k},
        "rows": r_af3_2k + r_b2_2k,
    }
    g70_4k = {
        "gate": "gate70_l3",
        "margin_origin": "gate_chosen_not_measured_floor",
        "margins": {"clash_ratio": 1.25, "clash_margin": 10},
        "cells": {"af3/4k_10fd": c_af3_4k},
        "rows": r_af3_4k,
    }

    payloads = {
        "gate68_2k": g68_2k,
        "gate68_4k": g68_4k,
        "gate69_rate": g69_rate,
        "gate69_2k": g69_2k,
        "gate69_4k": g69_4k,
        "gate70_2k": g70_2k,
        "gate70_4k": g70_4k,
    }
    paths: dict[str, Path] = {}
    for name, doc in payloads.items():
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        paths[name] = p
    return paths


def _cli_args(paths: dict[str, Path], out_dir: Path) -> list[str]:
    return [
        "--gate68-2k",
        str(paths["gate68_2k"]),
        "--gate68-4k",
        str(paths["gate68_4k"]),
        "--gate69-rate",
        str(paths["gate69_rate"]),
        "--gate69-2k",
        str(paths["gate69_2k"]),
        "--gate69-4k",
        str(paths["gate69_4k"]),
        "--gate70-2k",
        str(paths["gate70_2k"]),
        "--gate70-4k",
        str(paths["gate70_4k"]),
        "--out-dir",
        str(out_dir),
    ]


def _extract_pdf_text(pdf: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        return subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return pdf.read_bytes().decode("latin-1", errors="ignore")


def test_plot_gate68_70_cli_outputs_printed_numbers_and_header_free_pdfs(tmp_path, capsys):
    paths = _build_synthetic_fixtures(tmp_path / "inputs")
    out_dir = tmp_path / "out"

    rc = pg.main(_cli_args(paths, out_dir))
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        "fig-gate68-69-l2-diag-excised",
        "int8_1x64_w1",
        "pass=30/30",
        "pass=27/30",
        "qkv_fp8s_r32qk_w4",
        "fig-gate69-sm120-tensor-rates",
        "FP8 E4M3=1.940x",
        "FP8 E4M3=1.760x",
        "FP8 E4M3=1.520x",
        "fp8=m16n8k32",
        "bf16=m16n8k16",
        "fig-gate70-l3-e2e-accuracy",
        "margin_origin=gate_chosen_not_measured_floor",
        "geom=GEOM_FAIL",
        "clashes=90",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"

    for stem in pg.STEMS:
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 8_000, f"missing or tiny {pdf}"

        pdf_txt = _extract_pdf_text(pdf)
        assert pg.TITLES[stem] not in pdf_txt, f"header title leaked into {pdf}"
        assert "RTX PRO 6000 Blackwell" not in pdf_txt, f"subtitle leaked into {pdf}"
        assert "margin_origin" not in pdf_txt, f"footnote leaked into {pdf}"
        assert "nvidia-smi" not in pdf_txt, f"rate footnote leaked into {pdf}"

    # Verify core plot text survived inside the header-free PDFs.
    l2_pdf = _extract_pdf_text(out_dir / f"{pg.STEMS[0]}.pdf")
    assert "DiagExcised INT8" in l2_pdf
    assert "30/30" in l2_pdf
    assert "H100 PCIe" in l2_pdf

    rate_pdf = _extract_pdf_text(out_dir / f"{pg.STEMS[1]}.pdf")
    assert "1.94x" in rate_pdf
    assert "1.52x" in rate_pdf

    l3_pdf = _extract_pdf_text(out_dir / f"{pg.STEMS[2]}.pdf")
    assert "Per-sublayer 0-host" in l3_pdf
    assert "Hollow = geometry fail" in l3_pdf
    assert "90 clashes (>85)" in l3_pdf


def test_plot_gate68_70_recomputes_values_and_hollow_geometry_markers(tmp_path, monkeypatch):
    paths = _build_synthetic_fixtures(tmp_path / "inputs_scaled", scale=1.15, diff_4k_gpu=False)
    out_dir = tmp_path / "out_scaled"

    captured_texts: dict[str, list[str]] = {}
    captured_hollow_counts: dict[str, int] = {}
    orig_save = pg.fs.save

    def _spy_save(fig, target_dir, stem):
        texts = [t.get_text() for t in fig.texts]
        for ax in fig.axes:
            texts.extend(t.get_text() for t in ax.texts)
            texts.append(ax.get_title(loc="left"))
        captured_texts[stem] = texts

        if stem == pg.STEMS[2]:
            hollow = 0
            for ax in fig.axes:
                for line in ax.lines:
                    if line.get_marker() not in ("None", "", None) and line.get_markerfacecolor() == "white":
                        hollow += 1
            captured_hollow_counts[stem] = hollow
        return orig_save(fig, target_dir, stem)

    monkeypatch.setattr(pg.fs, "save", _spy_save)
    rc = pg.main(_cli_args(paths, out_dir))
    assert rc == 0

    # When gate69_4k uses the same GPU as gate68_4k, no H100 suffix is emitted.
    l2_joined = "\n".join(captured_texts[pg.STEMS[0]])
    assert "H100" not in l2_joined

    # Scaled SM120 bar labels reflect the perturbed fixture (1.94 * 1.15 = 2.23x, 1.52 * 1.15 = 1.75x).
    rate_joined = "\n".join(captured_texts[pg.STEMS[1]])
    assert "2.23x" in rate_joined
    assert "2.02x" in rate_joined
    assert "1.75x" in rate_joined
    assert "1.94x" not in rate_joined
    assert "1.52x" not in rate_joined

    # Figure C has 4 geometry-failing points across 3 metric panels = 12 hollow markers.
    assert captured_hollow_counts[pg.STEMS[2]] == 12


def test_plot_gate68_70_guards_bond_only_geom_fail_and_l2_footnote(tmp_path, monkeypatch):
    paths = _build_synthetic_fixtures(tmp_path / "inputs_bond_only")
    g70_2k = json.loads(paths["gate70_2k"].read_text(encoding="utf-8"))
    # Turn Boltz-2 z_de4b4b_diag_compute_fp8 into a bond/angle-only failure (clashes <= cap).
    g70_2k["cells"]["boltz2/2k_30gd"]["arms"]["z_de4b4b_diag_compute_fp8"]["clashes_top"] = 50
    for row in g70_2k["rows"]:
        if row["model"] == "boltz2" and row["arm"] == "z_de4b4b_diag_compute_fp8":
            row["clashes_top"] = 50
    paths["gate70_2k"].write_text(json.dumps(g70_2k), encoding="utf-8")

    captured: dict[str, dict[str, Any]] = {}
    orig_save = pg.fs.save

    def _spy_save(fig, target_dir, stem):
        captured[stem] = {
            "fig_texts": [t.get_text() for t in fig.texts],
            "ax_texts": [t.get_text() for ax in fig.axes for t in ax.texts],
            "bboxes": [t.get_bbox_patch() for ax in fig.axes for t in ax.texts],
            "hollow": sum(
                1
                for ax in fig.axes
                for line in ax.lines
                if line.get_marker() not in ("None", "", None) and line.get_markerfacecolor() == "white"
            ),
        }
        return orig_save(fig, target_dir, stem)

    monkeypatch.setattr(pg.fs, "save", _spy_save)
    rc = pg.main(_cli_args(paths, tmp_path / "out_bond_only"))
    assert rc == 0

    # Fix 2: Figure A footnote clarifies both median and worst ratios <= 10x.
    l2_fig_txt = "\n".join(captured[pg.STEMS[0]]["fig_texts"])
    assert "both median and worst ratios <= 10x" in l2_fig_txt

    # Fix 1: Figure B bar labels carry a white bbox mask over the 1.0x reference line.
    rate_bboxes = [b for b in captured[pg.STEMS[1]]["bboxes"] if b is not None]
    assert len(rate_bboxes) == 12

    # Fix 3: Bond/angle-only geom_ok=False row stays hollow but is not mislabeled as a clash cap fail.
    assert captured[pg.STEMS[2]]["hollow"] == 12
    l3_all = "\n".join(captured[pg.STEMS[2]]["fig_texts"] + captured[pg.STEMS[2]]["ax_texts"])
    assert "clashes" not in l3_all
    assert "geometry outlier" in l3_all

