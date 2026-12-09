"""Tests for ``benchmarks/figures/plot_resfold_pro6000.py`` and unified PRO 6000 JSON."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import benchmarks.figures.plot_resfold_pro6000 as pr

REPO = Path(__file__).resolve().parents[2]
RESFOLD_JSON = REPO / "benchmarks" / "result-data" / "resfold_pro6000.json"
OFFICIAL_JSON = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000.json"
EXT_REFS_JSON = REPO / "benchmarks" / "result-data" / "external_references_batcha.json"


def test_plot_resfold_pro6000_writes_eleven_png_and_header_free_pdf(tmp_path, capsys):
    rf_doc = pr.load_json(RESFOLD_JSON)
    off_doc = pr.load_json(OFFICIAL_JSON)
    ext_doc = pr.load_json(EXT_REFS_JSON)
    assert len(rf_doc["rows"]) == 292
    assert len(off_doc["rows"]) == 95
    assert len(ext_doc["targets"]) == 6
    assert len(pr.STEMS) == 11

    rc = pr.main(
        [
            "--data",
            str(RESFOLD_JSON),
            "--official-data",
            str(OFFICIAL_JSON),
            "--external-refs",
            str(EXT_REFS_JSON),
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        "af3",
        "boltz2",
        "2k_30gd",
        "4k_10fd",
        "n4592_8fef",
        "resfold_mxfp8_head_mixed",
        "resfold_int4_head_mixed",
        "resfold_int4_u2_only",
        "status=oom (0/5)",
        "EXTREF n1596_8uxt",
        "0.9662",
        "CASP15_top(tm~0.94",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"

    pdftotext = shutil.which("pdftotext")
    for stem in pr.STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 8_000, f"missing or tiny {pdf}"
        if pdftotext:
            txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert pr.TITLES[stem] not in txt, f"header leaked into {pdf}"
            assert "never form a ratio to PyTorch" not in txt, f"footnote leaked into {pdf}"
            assert "Higher is better for" not in txt, f"footnote leaked into {pdf}"
            assert "separate scorer" not in txt, f"external footnote leaked into {pdf}"


def test_plot_resfold_pro6000_recomputes_metrics_from_data(tmp_path, capsys, monkeypatch):
    rf_doc = copy.deepcopy(pr.load_json(RESFOLD_JSON))
    off_doc = copy.deepcopy(pr.load_json(OFFICIAL_JSON))
    ext_doc = copy.deepcopy(pr.load_json(EXT_REFS_JSON))
    ext_doc["targets"]["n1596_8uxt"]["foldbench_paper"]["af3"]["ost_tm"] = 0.9123
    ext_doc["targets"]["n2624_9h1g"]["casp16_multimers"]["alphafold3"]["dockq_ave"]["median"] = 0.77
    ext_doc["targets"]["n4592_8fef"]["casp15_top"]["complex_tm_approx"] = 0.91

    # Perturb representative phase, E2E, PCIe, and accuracy values to verify zero hardcoded text.
    for row in rf_doc["rows"]:
        if row["suite"] == "stagea1_s1" and row["model"] == "boltz2" and row["target"] == "4k_10fd":
            if row["arm"] == "control_bf16":
                row["diffusion_peak_allocated_gib"] = 30.0
                row["diffusion_s"] = 600.0
                row["trunk_comm_h2d_gib"] = 8192.0
                row["comm_d2h_gib"] = 4096.0
            elif row["arm"] == "resfold_int4_u2_only":
                row["diffusion_peak_allocated_gib"] = 10.0
            elif row["arm"] == "resfold_mxfp8_int4":
                row["diffusion_s"] = 150.0
                row["trunk_comm_h2d_gib"] = 2048.0
                row["comm_d2h_gib"] = 1024.0
            elif row["arm"] == "resfold_mxfp8_head_mixed":
                row["diffusion_comm_wait_s"] = 42.5
        elif row["suite"] == "stagea1_s1" and row["model"] == "af3" and row["target"] == "4k_10fd":
            if row["arm"] == "resfold_mxfp8_int4":
                row["cold_s"] = 650.0
        elif row["suite"] == "ext_batcha" and row["model"] == "af3":
            if row["arm"] == "control_bf16":
                row["tm_score"] = 0.80
            elif row["arm"] == "resfold_int4_int4":
                row["tm_score"] = 0.85

    p_rf = tmp_path / "rf.json"
    p_off = tmp_path / "off.json"
    p_ext = tmp_path / "ext.json"
    p_rf.write_text(json.dumps(rf_doc), encoding="utf-8")
    p_off.write_text(json.dumps(off_doc), encoding="utf-8")
    p_ext.write_text(json.dumps(ext_doc), encoding="utf-8")

    captured: dict[str, list[str]] = {}
    orig_save = pr.fs.save

    def _spy(fig, out_dir, stem):
        texts = [t.get_text() for t in fig.texts]
        for ax in fig.axes:
            texts.extend(t.get_text() for t in ax.texts)
        captured[stem] = texts
        return orig_save(fig, out_dir, stem)

    monkeypatch.setattr(pr.fs, "save", _spy)

    rc = pr.main(
        [
            "--data",
            str(p_rf),
            "--official-data",
            str(p_off),
            "--external-refs",
            str(p_ext),
            "--out-dir",
            str(tmp_path / "figs"),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    assert "3.00x (Boltz-2)" in "\n".join(captured["fig-resfold-pro6000-memory-diffusion"])
    assert "4.00x (4k)" in "\n".join(captured["fig-resfold-pro6000-time-diffusion"])
    assert "650.0 s" in "\n".join(captured["fig-resfold-pro6000-e2e-time"])
    assert "4.00x (Boltz-2)" in "\n".join(captured["fig-resfold-pro6000-pcie-trunk"])
    assert "42.5 s (Boltz-2 4k)" in "\n".join(captured["fig-resfold-pro6000-pcie-diffusion"])
    assert "NVIDIA BioNeMo Boltz-2" in "\n".join(captured["fig-resfold-pro6000-e2e-memory"])
    assert "NVIDIA BioNeMo Boltz-2" in "\n".join(captured["fig-resfold-pro6000-e2e-time"])
    assert "NVIDIA BioNeMo Boltz-2" in "\n".join(captured["fig-resfold-pro6000-accuracy-internal-boltz2"])
    ext_txt = "\n".join(captured["fig-resfold-pro6000-accuracy-external"])
    assert "+0.0500 (AF3)" in ext_txt
    assert "0.9123" in ext_txt
    assert "DockQ 0.77" in ext_txt
    assert "~0.91 TM" in ext_txt
