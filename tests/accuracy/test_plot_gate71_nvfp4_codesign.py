"""Tests for ``benchmarks/figures/plot_gate71_nvfp4_codesign.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import benchmarks.figures.plot_gate71_nvfp4_codesign as pg


def _make_rate_variant(
    tops: float,
    median_ms: float,
    speedup_vs_bf16: float,
    *,
    rounds: int = 15,
    max_abs_err: float = 0.0,
) -> dict[str, Any]:
    return {
        "rounds": rounds,
        "median_ms": median_ms,
        "tops": tops,
        "speedup_vs_bf16": speedup_vs_bf16,
        "max_abs_err": max_abs_err,
        "numeric_verified": True,
        "sm_clock_mhz_med": 2325.0,
    }


def _build_synthetic_fixtures(
    tmp_path: Path,
    *,
    scale: float = 1.0,
    mxfp_unsupported: bool = True,
) -> dict[str, Path]:
    """Write self-contained Gate 71 rate and Level-3 synthetic JSON fixtures into ``tmp_path``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    gpu_main = "NVIDIA RTX PRO 6000 Blackwell Server Edition"

    rate_doc = {
        "gate": "gate71_sm120_fp4_rate",
        "hostname": "fuse3",
        "commit": "83038db",
        "result": {
            "gpu_name": gpu_main,
            "compute_capability": "sm_120",
            "sm_count": 188,
            "baseline_telemetry": {
                "pci_bus_id": "00000000:16:00.0",
                "sm_clock_max_mhz": 2430.0,
                "throttle_reasons": "0x0000000000000000",
            },
            "cublaslt_extension": {
                "capabilities": {
                    "cublas_ver_major": 12,
                    "cublas_ver_minor": 9,
                }
            },
            "cublaslt_verification": {
                "mxfp4": {"status": "unsupported" if mxfp_unsupported else "verified"},
                "mxfp6": {"status": "unsupported" if mxfp_unsupported else "verified"},
                "nvfp4": {"status": "verified", "max_abs_err": 0.0},
            },
            "shapes": {
                "256x4096x4096": {
                    "shape": [256, 4096, 4096],
                    "variants": {
                        "cublas_bf16": _make_rate_variant(110.55, 0.0777, 1.0),
                        "cublas_fp8_e4m3_tensor_acc": _make_rate_variant(86.33 * scale, 0.0995 / scale, 0.781 * scale),
                        "cublas_int8": _make_rate_variant(128.40 * scale, 0.0669 / scale, 1.161 * scale),
                        "torch_scaled_mm_nvfp4": _make_rate_variant(80.43 * scale, 0.1068 / scale, 0.728 * scale),
                        "cublaslt_nvfp4": _make_rate_variant(135.92 * scale, 0.0632 / scale, 1.229 * scale),
                    },
                },
                "4096x4096x4096": {
                    "shape": [4096, 4096, 4096],
                    "variants": {
                        "cublas_bf16": _make_rate_variant(345.67, 0.3976, 1.0),
                        "cublas_fp8_e4m3_tensor_acc": _make_rate_variant(500.32 * scale, 0.2747 / scale, 1.447 * scale),
                        "cublas_int8": _make_rate_variant(540.89 * scale, 0.2541 / scale, 1.565 * scale),
                        "torch_scaled_mm_nvfp4": _make_rate_variant(745.33 * scale, 0.1844 / scale, 2.156 * scale),
                        "cublaslt_nvfp4": _make_rate_variant(1018.82 * scale, 0.1349 / scale, 2.947 * scale),
                    },
                },
                "8192x8192x8192": {
                    "shape": [8192, 8192, 8192],
                    "variants": {
                        "cublas_bf16": _make_rate_variant(398.30, 2.7605, 1.0),
                        "cublas_fp8_e4m3_tensor_acc": _make_rate_variant(762.97 * scale, 1.4411 / scale, 1.916 * scale),
                        "cublas_int8": _make_rate_variant(755.83 * scale, 1.4547 / scale, 1.898 * scale),
                        "torch_scaled_mm_nvfp4": _make_rate_variant(1353.41 * scale, 0.8124 / scale, 3.398 * scale),
                        "cublaslt_nvfp4": _make_rate_variant(1362.97 * scale, 0.8067 / scale, 3.422 * scale),
                    },
                },
            },
        },
    }

    def _make_l3_cell(
        model: str,
        case: str,
        ctrl_tm: float,
        ctrl_lddt: float,
        ctrl_dockq: float,
        ctrl_clashes: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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
        for idx, (arm_key, _) in enumerate(pg.GATE71_ARMS[1:], start=1):
            if arm_key == "pos_ctrl_z_4b0b_sublayer":
                tm, lddt, dockq = 0.12, 0.22, 0.08
                geom_ok = False
                geom_status = "skipped: missing expected consecutive polymer bond"
                clashes = None
                role = "positive_failure_control"
                guard_triggered = True
                passed = True
            elif arm_key == "z_nvfp4_4b4b_bf16" and model == "boltz2":
                tm, lddt, dockq = ctrl_tm + 0.0008, ctrl_lddt + 0.001, ctrl_dockq - 0.0003
                geom_ok = False
                geom_status = "ok"
                clashes = 102
                role = "candidate"
                guard_triggered = False
                passed = False
            else:
                delta = 0.003 * idx * (0.5 if scale == 1.0 else 1.2)
                tm = min(0.99, ctrl_tm + delta)
                lddt = min(0.98, ctrl_lddt + delta * 0.25)
                dockq = min(0.88, ctrl_dockq + delta * 0.6)
                geom_ok = True
                geom_status = "ok"
                clashes = ctrl_clashes
                role = "candidate"
                guard_triggered = False
                passed = True

            arms_dict[arm_key] = {
                "tm_score": tm,
                "lddt": lddt,
                "dockq_global": dockq,
                "geom_ok": geom_ok,
                "clashes_top": clashes,
                "bond_outliers_top": None if clashes is None else 0,
                "angle_outliers_top": None if clashes is None else 0,
                "role": role,
                "guard_triggered": guard_triggered,
                "pass": passed,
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
                    "angle_outliers_top": None if clashes is None else 0,
                }
            )
        return {"control": control, "arms": arms_dict}, rows

    c_af3_2k, r_af3_2k = _make_l3_cell("af3", "2k_30gd", 0.8542, 0.9231, 0.6904, 9)
    c_b2_2k, r_b2_2k = _make_l3_cell("boltz2", "2k_30gd", 0.6890, 0.8904, 0.4966, 65)
    c_af3_4k, r_af3_4k = _make_l3_cell("af3", "4k_10fd", 0.7970, 0.8141, 0.3906, 83)

    l3_2k = {
        "gate": "gate71_l3",
        "margin_origin": "gate_chosen_not_measured_floor",
        "margins": {"clash_ratio": 1.25, "clash_margin": 10},
        "cells": {"af3/2k_30gd": c_af3_2k, "boltz2/2k_30gd": c_b2_2k},
        "rows": r_af3_2k + r_b2_2k,
    }
    l3_4k = {
        "gate": "gate71_l3",
        "margin_origin": "gate_chosen_not_measured_floor",
        "margins": {"clash_ratio": 1.25, "clash_margin": 10},
        "cells": {"af3/4k_10fd": c_af3_4k},
        "rows": r_af3_4k,
    }

    payloads = {
        "rate_json": rate_doc,
        "l3_2k_json": l3_2k,
        "l3_4k_json": l3_4k,
    }
    paths: dict[str, Path] = {}
    for name, doc in payloads.items():
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        paths[name] = p
    return paths


def _cli_args(paths: dict[str, Path], out_dir: Path) -> list[str]:
    return [
        "--rate-json",
        str(paths["rate_json"]),
        "--l3-2k-json",
        str(paths["l3_2k_json"]),
        "--l3-4k-json",
        str(paths["l3_4k_json"]),
        "--out-dir",
        str(out_dir),
    ]


def _extract_pdf_text(pdf: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        return subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return pdf.read_bytes().decode("latin-1", errors="ignore")


def _count_text_overlaps(fig) -> list[tuple[str, str]]:
    """Return pairs of overlapping axis-text labels after layout rendering."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps: list[tuple[str, str]] = []
    for ax in fig.axes:
        boxes = []
        for txt in ax.texts:
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            bb = txt.get_window_extent(renderer=renderer)
            boxes.append((txt.get_text().replace("\n", " "), bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps.append((boxes[i][0], boxes[j][0]))
    return overlaps


def test_plot_gate71_cli_outputs_printed_numbers_and_header_free_pdfs(tmp_path, capsys):
    paths = _build_synthetic_fixtures(tmp_path / "inputs")
    out_dir = tmp_path / "out"

    rc = pg.main(_cli_args(paths, out_dir))
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        "fig-gate71-sm120-nvfp4-rates",
        "cuBLASLt NVFP4 (cached plan)=1362.97 TOPS (3.422x",
        "cuBLASLt NVFP4 (cached plan)=1018.82 TOPS (2.947x",
        "cuBLASLt NVFP4 (cached plan)=135.92 TOPS (1.229x",
        "PyTorch _scaled_mm NVFP4=80.43 TOPS (0.728x",
        "fig-gate71-l3-nvfp4-codesign",
        "margin_origin=gate_chosen_not_measured_floor",
        "geom=GEOM_FAIL",
        "clashes=102, cap=91.25",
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
        assert "margin_origin" not in pdf_txt, f"L3 subtitle leaked into {pdf}"
        assert "MXFP4/MXFP6 unsupported" not in pdf_txt, f"rate subtitle leaked into {pdf}"

    rate_pdf = _extract_pdf_text(out_dir / f"{pg.STEMS[0]}.pdf")
    for token in ("1,363", "3.42x", "2.95x", "1.23x", "0.73x", "cuBLASLt NVFP4 (cached plan)"):
        assert token in rate_pdf, f"missing {token!r} in rate PDF"

    l3_pdf = _extract_pdf_text(out_dir / f"{pg.STEMS[1]}.pdf")
    for token in (
        "(a) AF3 2k_30gd",
        "(b) Boltz-2 2k_30gd",
        "(c) AF3 4k_10fd",
        "Hollow = geometry fail",
        "Clash miss: 102 > 91.25",
        "Broken-bond guard (3/3)",
    ):
        assert token in l3_pdf, f"missing {token!r} in L3 PDF"


def test_plot_gate71_recomputes_values_masks_1x_line_and_has_no_text_overlaps(tmp_path, monkeypatch):
    paths = _build_synthetic_fixtures(tmp_path / "inputs_scaled", scale=1.12, mxfp_unsupported=False)
    out_dir = tmp_path / "out_scaled"

    captured: dict[str, dict[str, Any]] = {}
    orig_save = pg.fs.save

    def _spy_save(fig, target_dir, stem):
        overlaps = _count_text_overlaps(fig)
        captured[stem] = {
            "fig_texts": [t.get_text() for t in fig.texts],
            "ax_texts_by_ax": [[t.get_text() for t in ax.texts] for ax in fig.axes],
            "ax_bboxes_by_ax": [[t.get_bbox_patch() for t in ax.texts] for ax in fig.axes],
            "overlaps": overlaps,
            "hollow": sum(
                1
                for ax in fig.axes
                for line in ax.lines
                if line.get_marker() not in ("None", "", None) and line.get_markerfacecolor() == "white"
            ),
        }
        return orig_save(fig, target_dir, stem)

    monkeypatch.setattr(pg.fs, "save", _spy_save)
    rc = pg.main(_cli_args(paths, out_dir))
    assert rc == 0

    for stem in pg.STEMS:
        assert captured[stem]["overlaps"] == [], f"overlapping labels in {stem}: {captured[stem]['overlaps']}"

    rate_fig_txt = "\n".join(captured[pg.STEMS[0]]["fig_texts"])
    assert "unsupported" not in rate_fig_txt

    # Perturbed scale=1.12 updates both throughput (1362.97 * 1.12 = 1527) and speedup (3.422 * 1.12 = 3.83x).
    rate_ax_a = "\n".join(captured[pg.STEMS[0]]["ax_texts_by_ax"][0])
    rate_ax_b = "\n".join(captured[pg.STEMS[0]]["ax_texts_by_ax"][1])
    assert "1,527" in rate_ax_a
    assert "1,363" not in rate_ax_a
    assert "3.83x" in rate_ax_b
    assert "3.42x" not in rate_ax_b

    # Panel B bar labels (15 bars + optional callout) all carry a white masking bbox over the 1.0x line.
    panel_b_bboxes = [b for b in captured[pg.STEMS[0]]["ax_bboxes_by_ax"][1] if b is not None]
    assert len(panel_b_bboxes) >= 15

    # Figure 2 has 4 geometry-failing arm-target cells (1 Boltz-2 clash miss + 3 guard collapses) x 3 metrics = 12 hollow.
    assert captured[pg.STEMS[1]]["hollow"] == 12


def test_plot_gate71_guards_bond_only_geom_fail_and_relative_cli_defaults(tmp_path, monkeypatch):
    # Guard: repository defaults must stay local relative paths, never vault paths.
    args = pg.parse_args([])
    for p in (args.rate_json, args.l3_2k_json, args.l3_4k_json, args.out_dir):
        assert not p.is_absolute(), f"default path must be relative: {p}"
        assert "streamfold-note" not in str(p), f"vault path must not appear in defaults: {p}"

    paths = _build_synthetic_fixtures(tmp_path / "inputs_bond_only")
    l3_2k = json.loads(paths["l3_2k_json"].read_text(encoding="utf-8"))
    # Turn Boltz-2 z_nvfp4_4b4b_bf16 into a non-clash geometry outlier (clashes <= 91.25).
    l3_2k["cells"]["boltz2/2k_30gd"]["arms"]["z_nvfp4_4b4b_bf16"]["clashes_top"] = 50
    for row in l3_2k["rows"]:
        if row["model"] == "boltz2" and row["arm"] == "z_nvfp4_4b4b_bf16":
            row["clashes_top"] = 50
    paths["l3_2k_json"].write_text(json.dumps(l3_2k), encoding="utf-8")

    captured: dict[str, dict[str, Any]] = {}
    orig_save = pg.fs.save

    def _spy_save(fig, target_dir, stem):
        captured[stem] = {
            "ax_texts": [t.get_text() for ax in fig.axes for t in ax.texts],
            "overlaps": _count_text_overlaps(fig),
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

    assert captured[pg.STEMS[1]]["overlaps"] == []
    assert captured[pg.STEMS[1]]["hollow"] == 12
    l3_txt = "\n".join(captured[pg.STEMS[1]]["ax_texts"])
    assert "Clash miss" not in l3_txt
    assert "Geometry outlier" in l3_txt
