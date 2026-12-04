"""Tests for ``benchmarks/figures/plot_official_baselines.py`` and audited 5-model JSON."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import benchmarks.figures.plot_official_baselines as pb

REPO = Path(__file__).resolve().parents[2]
AUDITED_JSON = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000_9real.json"


def test_plot_official_baselines_writes_png_and_header_free_pdf(tmp_path, capsys):
    doc = pb.load_data(AUDITED_JSON)
    assert len(doc["rows"]) == 45
    # Memory counters remain strictly separated between AF3 (XLA) and PyTorch runtimes.
    for row in doc["rows"]:
        if row["model"] == "af3":
            assert row["peak_allocated_gib"] is None
            assert row["peak_reserved_gib"] is None
        else:
            assert row["xla_peak_in_use_gib"] is None

    rc = pb.main(["--data", str(AUDITED_JSON), "--out-dir", str(tmp_path)])
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        "af3",
        "boltz2",
        "bioir_boltz2",
        "openfold3",
        "bioir_openfold3",
        "0.9914",
        "17.98",
        "44.26",
        "53.31",
        "30.78",
        "51.96",
        "28.89",
        "264.7",
        "816.2",
        "350.1",
        "98.1",
        "303.2",
        "65.5",
        "3.57x",
        "4.63x",
    ):
        assert expected in stdout

    png = tmp_path / "fig-official-baselines-pro6000.png"
    pdf = tmp_path / "fig-official-baselines-pro6000.pdf"
    assert png.is_file() and png.stat().st_size > 30_000
    assert pdf.is_file() and pdf.stat().st_size > 10_000

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        assert "Official five-model baselines on RTX PRO 6000" not in txt
        assert "Ceilings [fit, OOM)" not in txt
        assert "Never ratio XLA to PyTorch" not in txt
