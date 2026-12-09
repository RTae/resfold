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


def test_plot_resfold_pro6000_writes_five_png_and_header_free_pdf(tmp_path, capsys):
    rf_doc = pr.load_json(RESFOLD_JSON)
    off_doc = pr.load_json(OFFICIAL_JSON)
    assert len(rf_doc["rows"]) == 292
    assert len(off_doc["rows"]) == 95

    rc = pr.main(["--data", str(RESFOLD_JSON), "--official-data", str(OFFICIAL_JSON), "--out-dir", str(tmp_path)])
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        "af3",
        "boltz2",
        "8k_8vb4",
        "n4592_8fef",
        "31.04",
        "31.72",
        "2.13x",
        "2.59x",
        "BioIR=802 vs ResFold INT4+INT4=26",
        "95.0%",
        "95.1%",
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
            assert "Never ratio XLA" not in txt, f"footnote leaked into {pdf}"
            assert "dual-GPU multi-seed sweeps are excluded" not in txt, f"footnote leaked into {pdf}"


def test_plot_resfold_pro6000_recomputes_metrics_from_data(tmp_path, capsys, monkeypatch):
    rf_doc = copy.deepcopy(pr.load_json(RESFOLD_JSON))
    off_doc = copy.deepcopy(pr.load_json(OFFICIAL_JSON))

    # Perturb key single-GPU & multi-seed metrics to verify zero hardcoded annotations.
    for row in rf_doc["rows"]:
        if row["suite"] == "stagea2_8k" and row["model"] == "boltz2" and row["arm"] == "control_bf16":
            row["peak_allocated_gib"] = 90.0
            row["cold_s"] = 4000.0
            row["comm_total_gib"] = 61440.0
        elif row["suite"] == "stagea2_8k" and row["model"] == "boltz2" and row["arm"] == "resfold_mxfp8_int4":
            row["cold_s"] = 2000.0
        elif row["suite"] == "stagea2_8k" and row["model"] == "boltz2" and row["arm"] == "resfold_int4_int4":
            row["peak_allocated_gib"] = 30.0
            row["cold_s"] = 2500.0
            row["comm_total_gib"] = 15360.0
        elif row["suite"] == "ext_batcha" and row["model"] == "af3" and row["target"] == "n4592_8fef":
            if row["arm"] == "control_bf16":
                row["peak_allocated_gib"] = 30.0
            elif row["arm"] == "resfold_int4_int4":
                row["peak_allocated_gib"] = 10.0

    p_rf = tmp_path / "rf.json"
    p_off = tmp_path / "off.json"
    p_rf.write_text(json.dumps(rf_doc), encoding="utf-8")
    p_off.write_text(json.dumps(off_doc), encoding="utf-8")

    captured: dict[str, list[str]] = {}
    orig_save = pr.fs.save

    def _spy(fig, out_dir, stem):
        texts = [t.get_text() for t in fig.texts]
        for ax in fig.axes:
            texts.extend(t.get_text() for t in ax.texts)
        captured[stem] = texts
        return orig_save(fig, out_dir, stem)

    monkeypatch.setattr(pr.fs, "save", _spy)

    rc = pr.main(["--data", str(p_rf), "--official-data", str(p_off), "--out-dir", str(tmp_path / "figs")])
    assert rc == 0

    stdout = capsys.readouterr().out
    assert "3.00x" in stdout

    mem_txt = "\n".join(captured["fig-resfold-pro6000-memory"])
    assert "3.00× less alloc" in mem_txt
    assert "2.59× less alloc" not in mem_txt
    assert "30.00 GiB (Boltz-2)" in mem_txt

    time_txt = "\n".join(captured["fig-resfold-pro6000-time"])
    assert "2000s\n(2.00×)" in time_txt
    # Part-2 8k arms must NOT synthesize a cross-job speedup ratio.
    assert "2500s\n(1.60×)" not in time_txt
    assert "2500s" in time_txt

    comm_txt = "\n".join(captured["fig-resfold-pro6000-comm"])
    assert "15.0\n(4.00×)" in comm_txt
    assert "0.99% to 1.14% wait" in comm_txt

    ext_txt = "\n".join(captured["fig-resfold-pro6000-accuracy-external"])
    assert "3.00× cut" in ext_txt
    assert "up to 3.00x" in ext_txt
