"""Real-matplotlib tests for the 77-layer AlphaFold 3 inter-copy symmetry figure."""

from __future__ import annotations

import copy
import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import benchmarks.figures.plot_virtualfold_layer_symmetry as pvs

REPO = Path(__file__).resolve().parents[2]
DATA_JSON = REPO / "benchmarks" / "result-data" / "virtualfold_layer_symmetry_probe_h100.json"
DATA_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_layer_symmetry_probe_h100.csv"
SCRIPT_PATH = REPO / "benchmarks" / "figures" / "plot_virtualfold_layer_symmetry.py"


def test_audited_dataset_provenance_summary_and_csv_parity() -> None:
    doc = pvs.load_json(DATA_JSON)

    assert doc["audit_status"] == "PASS"
    assert doc["timing_claims_permitted"] is False
    assert doc["pci_bus"] == "00000000:38:00.0"
    assert doc["samples"] == 1
    assert doc["steps"] == 200
    assert doc["dtype"] == "bfloat16"
    assert doc["exact_tol"] == pytest.approx(0.001, abs=0.0)
    assert len(doc["runs"]) == 3
    assert len(doc["rows"]) == 231

    expected_provenance = [
        ("4k_10fd", "raw", 48038, "cd772ac", 10, "gpu", 2),
        ("4k_10fd", "canonical_dedup", 48136, "154d42c", 10, "gpu", 2),
        ("8k_8vb4", "canonical_dedup", 48139, "154d42c", 1, "stream", 12),
    ]
    for run, (case, mode, job_id, commit, recycles, execution, m_copies) in zip(
        doc["runs"], expected_provenance, strict=True
    ):
        assert run["case"] == case
        assert run["mode"] == mode
        assert run["status"] == "ok"
        assert run["job_id"] == job_id
        assert run["commit"] == commit
        assert run["pci_bus"] == "00000000:38:00.0"
        assert run["recycles"] == recycles
        assert run["execution"] == execution
        assert run["m_copies"] == m_copies
        assert run["timing_claims_permitted"] is False

        layers = run["layers"]
        assert len(layers) == 77
        assert [row["global_step"] for row in layers] == list(range(77))
        assert all(row["exact_full_grid"] is True for row in layers)

        trunk = [row for row in layers if row["phase"] == "trunk"]
        diff = [row for row in layers if row["phase"] == "diffusion"]
        conf_init = [row for row in layers if row["phase"] == "conf_init"]
        conf = [row for row in layers if row["phase"] == "confidence"]
        assert (len(trunk), len(diff), len(conf_init), len(conf)) == (48, 24, 1, 4)

        summary = run["summary"]
        assert summary["trunk_max_orbit_rel_rmse"] == pytest.approx(
            max(row["orbit_rel_rmse"] for row in trunk), abs=1e-15
        )
        assert summary["diffusion_max_orbit_rel_rmse"] == pytest.approx(
            max(row["orbit_rel_rmse"] for row in diff), abs=1e-15
        )
        assert summary["diffusion_min_exact_match_frac"] == pytest.approx(
            min(row["exact_match_frac"] for row in diff), abs=1e-15
        )
        assert summary["conf_init_orbit_rel_rmse"] == pytest.approx(conf_init[0]["orbit_rel_rmse"], abs=1e-15)
        assert summary["confidence_max_orbit_rel_rmse"] == pytest.approx(
            max(row["orbit_rel_rmse"] for row in conf), abs=1e-15
        )
        assert summary["confidence_min_exact_match_frac"] == pytest.approx(
            min(row["exact_match_frac"] for row in conf), abs=1e-15
        )

    with DATA_CSV.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 231
    for idx, (jrow, crow) in enumerate(zip(doc["rows"], csv_rows, strict=True)):
        assert crow["job_id"] == str(jrow["job_id"]), f"row {idx} job_id mismatch"
        assert crow["commit"] == str(jrow["commit"]), f"row {idx} commit mismatch"
        assert crow["pci_bus"] == "00000000:38:00.0"
        assert crow["timing_claims_permitted"] == "False"
        assert crow["orbit_rel_rmse"] == str(jrow["orbit_rel_rmse"]), f"row {idx} orbit_rel_rmse mismatch"
        assert crow["exact_match_frac"] == str(jrow["exact_match_frac"]), f"row {idx} exact_match_frac mismatch"


def test_render_writes_png_and_header_free_pdf_with_zero_forbidden_text(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    captured_fig_texts: list[tuple[str, str | None]] = []
    captured_all_text: list[str] = []
    orig_save = pvs.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        captured_fig_texts.extend((t.get_text(), t.get_gid()) for t in fig.texts)
        captured_all_text.extend(t.get_text() for t in fig.texts)
        for leg in fig.legends:
            captured_all_text.extend(t.get_text() for t in leg.get_texts())
        for ax in fig.axes:
            captured_all_text.append(ax.get_title(loc="left"))
            captured_all_text.append(ax.get_xlabel())
            captured_all_text.append(ax.get_ylabel())
            captured_all_text.extend(t.get_text() for t in ax.texts)
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvs.fs, "save", _spy_save)

    rc = pvs.main(["--data", str(DATA_JSON), "--out-dir", str(tmp_path)])
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        f"[{pvs.STEM}]",
        "4k 10FD unaligned (M=2, 10 recycles)",
        "4k 10FD copy-aligned (M=2, 10 recycles)",
        "8k 8VB4 copy-aligned (M=12, 1 recycle)",
        "orbit_rmse% trunk=[1.983, 4.355]",
        "orbit_rmse% trunk=[0.734, 2.171]",
        "orbit_rmse% trunk=[1.387, 3.116]",
        "diff=[21.54, 37.48]",
        "diff=[16.02, 27.44]",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"

    png = tmp_path / f"{pvs.STEM}.png"
    pdf = tmp_path / f"{pvs.STEM}.pdf"
    assert png.is_file() and png.stat().st_size > 20_000
    assert pdf.is_file() and pdf.stat().st_size > 8_000

    # Strictly 2 header texts (title + 1 settings line), zero bottom footnotes.
    assert len(captured_fig_texts) == 2
    assert all(gid == pvs.fs._HEADER_GID for _, gid in captured_fig_texts)
    title_txt, subtitle_txt = captured_fig_texts[0][0], captured_fig_texts[1][0]
    assert title_txt == "Pair symmetry across AlphaFold 3 layers"
    assert subtitle_txt == "NVIDIA H100 PCIe 80 GB. 1 sample, 200 steps. Full-grid BF16 probe across 77 layers."

    # Enforce zero forbidden text (hostnames, job IDs, commits, PCI bus, timing, paths, internal tags, old jargon).
    combined_figure_text = "\n".join(captured_all_text)
    for forbidden in (
        "fuse1",
        "48038",
        "48136",
        "48139",
        "cd772ac",
        "154d42c",
        "38:00.0",
        "wall_s",
        "phase_seconds",
        "889.8",
        "2157.1",
        "829.8",
        "1696.8",
        "dense",
        "canonical_dedup",
        "canonical",
        "raw",
        "orbit",
        "bf16 eps",
        "global layer step",
        "diff. (",
        "4k_10fd",
        "8k_8vb4",
        "/Users/",
        "/mnt/",
        "benchmarks/",
    ):
        assert forbidden.lower() not in combined_figure_text.lower(), (
            f"forbidden text {forbidden!r} found in figure:\n{combined_figure_text}"
        )
    for timing_word in ("wall_s", "889.8", "2157.1", "fuse1", "48038", "48136", "48139", "38:00.0"):
        assert timing_word not in stdout, f"forbidden timing/host token {timing_word!r} in stdout"

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        assert pvs.TITLE not in pdf_txt, "header title leaked into PDF"
        assert "NVIDIA H100 PCIe 80 GB" not in pdf_txt, "header subtitle leaked into PDF"
        assert "Full-grid BF16 probe across 77 layers" not in pdf_txt, "header subtitle leaked into PDF"
        for kept in (
            "4k 10FD unaligned (M=2, 10 recycles)",
            "4k 10FD copy-aligned (M=2, 10 recycles)",
            "8k 8VB4 copy-aligned (M=12, 1 recycle)",
            "BF16 precision (0.78%)",
            "Trunk (48)",
            "Diffusion (24)",
            "Conf.",
            "Layer index",
            "Relative difference (%)",
            "Matching entries (|Δ| ≤ 1e-3, %)",
            "(a) Pair difference across copies",
            "(b) Matching entries across copies",
        ):
            assert kept in pdf_txt, f"expected PDF text {kept!r} missing:\n{pdf_txt}"


def test_plotted_curves_and_dividers_match_json_exactly(tmp_path: Path, monkeypatch) -> None:
    doc = pvs.load_json(DATA_JSON)
    series, _ = pvs.extract_series(doc)
    captured: dict[str, object] = {}
    orig_save = pvs.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        axes_info = []
        for ax in fig.axes:
            data_lines = [
                {
                    "x": np.asarray(line.get_xdata(), dtype=float),
                    "y": np.asarray(line.get_ydata(), dtype=float),
                    "color": line.get_color(),
                    "ls": line.get_linestyle(),
                }
                for line in ax.lines
                if len(line.get_xdata()) == 77
            ]
            vlines = [
                float(line.get_xdata()[0])
                for line in ax.lines
                if len(line.get_xdata()) == 2 and float(line.get_xdata()[0]) == float(line.get_xdata()[1])
            ]
            hlines = [
                float(line.get_ydata()[0])
                for line in ax.lines
                if len(line.get_ydata()) == 2 and float(line.get_ydata()[0]) == float(line.get_ydata()[1])
            ]
            axes_info.append({"data_lines": data_lines, "vlines": vlines, "hlines": hlines})
        captured["axes"] = axes_info
        captured["legend_labels"] = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
        captured["legend_count"] = len(fig.legends)
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvs.fs, "save", _spy_save)
    pvs.draw(doc, tmp_path)

    axes_info = captured["axes"]
    assert isinstance(axes_info, list) and len(axes_info) == 2
    ax_rmse, ax_exact = axes_info

    assert captured["legend_count"] == 1
    assert captured["legend_labels"] == [
        "4k 10FD unaligned (M=2, 10 recycles)",
        "4k 10FD copy-aligned (M=2, 10 recycles)",
        "8k 8VB4 copy-aligned (M=12, 1 recycle)",
    ]

    # Exact 77-layer x/y verification against JSON for all 3 curves on both panels.
    assert len(ax_rmse["data_lines"]) == 3
    assert len(ax_exact["data_lines"]) == 3
    assert [line["ls"] for line in ax_rmse["data_lines"]] == ["--", "-", "-."]
    assert [line["ls"] for line in ax_exact["data_lines"]] == ["--", "-", "-."]
    for idx, item in enumerate(series):
        line_a = ax_rmse["data_lines"][idx]
        line_b = ax_exact["data_lines"][idx]
        assert line_a["color"] == item["color"]
        assert line_a["ls"] == item["linestyle"]
        assert line_b["color"] == item["color"]
        assert line_b["ls"] == item["linestyle"]
        np.testing.assert_allclose(line_a["x"], np.arange(77, dtype=float), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(line_b["x"], np.arange(77, dtype=float), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(line_a["y"], item["orbit_pct"], atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(line_b["y"], item["exact_pct"], atol=1e-12, rtol=0.0)

    # Phase dividers and BF16 machine-epsilon reference line.
    assert sorted(ax_rmse["vlines"]) == pytest.approx([47.5, 71.5], abs=1e-12)
    assert sorted(ax_exact["vlines"]) == pytest.approx([47.5, 71.5], abs=1e-12)
    assert ax_rmse["hlines"] == pytest.approx([pvs.BF16_EPS_PCT], abs=1e-12)


def test_recomputes_from_perturbed_json_and_rejects_invalid_provenance(tmp_path: Path, monkeypatch) -> None:
    doc = copy.deepcopy(pvs.load_json(DATA_JSON))
    doc["samples"] = 3
    doc["steps"] = 100
    doc["exact_tol"] = 0.01
    doc["runs"][1]["recycles"] = 7
    doc["runs"][1]["layers"][10]["orbit_rel_rmse"] = 0.049
    doc["runs"][2]["layers"][69]["exact_match_frac"] = 0.391

    perturbed_path = tmp_path / "perturbed.json"
    perturbed_path.write_text(json.dumps(doc), encoding="utf-8")

    captured: dict[str, object] = {}
    orig_save = pvs.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        captured["subtitle"] = fig.texts[1].get_text()
        captured["legend"] = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
        captured["ylabel_b"] = fig.axes[1].get_ylabel()
        captured["curve1_step10_orb"] = float(fig.axes[0].lines[3].get_ydata()[10])
        captured["curve2_step69_ex"] = float(fig.axes[1].lines[4].get_ydata()[69])
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvs.fs, "save", _spy_save)
    assert pvs.main(["--data", str(perturbed_path), "--out-dir", str(tmp_path)]) == 0

    assert "3 samples, 100 steps" in str(captured["subtitle"])
    assert "4k 10FD copy-aligned (M=2, 7 recycles)" in captured["legend"]
    assert "Matching entries (|Δ| ≤ 1e-2, %)" == str(captured["ylabel_b"])
    assert captured["curve1_step10_orb"] == pytest.approx(4.9, abs=1e-12)
    assert captured["curve2_step69_ex"] == pytest.approx(39.1, abs=1e-12)

    # Guardrail: dataset without timing_claims_permitted=False or with non-full-grid rows must fail fast.
    bad_timing = copy.deepcopy(doc)
    bad_timing["timing_claims_permitted"] = True
    with pytest.raises(ValueError, match="timing_claims_permitted"):
        pvs.extract_series(bad_timing)

    bad_grid = copy.deepcopy(doc)
    bad_grid["runs"][0]["layers"][0]["exact_full_grid"] = False
    with pytest.raises(ValueError, match="full-grid"):
        pvs.extract_series(bad_grid)


def test_script_imports_figstyle_and_hardcodes_no_vault_paths() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "import figstyle as fs" in src
    assert "fs.apply(" in src
    assert "fs.header(" in src
    assert "fs.save(" in src
    assert "fs.settings(" in src
    assert "report-note" not in src
    assert "streamfold-note" not in src
    assert "wall_s" not in src.split('"""', 2)[-1]
