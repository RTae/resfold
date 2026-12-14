"""Real-matplotlib tests for benchmarks/figures/plot_gate76_biology_4bit.py."""

from __future__ import annotations

import importlib
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import REPO as ROOT


@pytest.fixture
def pg76(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "figures"))
    module = importlib.import_module("plot_gate76_biology_4bit")
    yield module
    module.plt.close("all")


def test_render_all_from_committed_gate76_data_writes_png_and_header_free_pdf(tmp_path: Path, pg76, capsys) -> None:
    data_path = ROOT / "benchmarks" / "result-data" / "gate76_biology_probe_35945.json"
    assert data_path.is_file(), f"missing Gate 76 data file: {data_path}"

    paths = pg76.render_all(data_path, tmp_path)
    assert len(paths) == len(pg76.STEMS) * 2
    stdout = capsys.readouterr().out

    for stem in pg76.STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000
        assert pdf.is_file() and pdf.stat().st_size > 10_000
        assert f"[{stem}]" in stdout

        pdftotext = shutil.which("pdftotext")
        if pdftotext:
            txt = subprocess.check_output([pdftotext, str(pdf), "-"], text=True)
            assert pg76.TITLES[stem] not in txt, f"header leaked into PDF for {stem}"
            assert "RTX PRO 6000" not in txt, f"subtitle leaked into PDF for {stem}"


def test_cli_main_exits_zero(tmp_path: Path, pg76) -> None:
    data_path = ROOT / "benchmarks" / "result-data" / "gate76_biology_probe_35945.json"
    rc = pg76.main(["--data", str(data_path), "--out-dir", str(tmp_path)])
    assert rc == 0
    for stem in pg76.STEMS:
        assert (tmp_path / f"{stem}.png").is_file()
        assert (tmp_path / f"{stem}.pdf").is_file()
