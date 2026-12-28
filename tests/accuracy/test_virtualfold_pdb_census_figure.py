"""Real-matplotlib and classifier tests for VirtualFold's simplified RCSB PDB census figure."""

from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path

import pytest

import benchmarks.accuracy.virtualfold_pdb_symmetry_census as census
import benchmarks.figures.plot_virtualfold_pdb_census as plot_mod

REPO = Path(__file__).resolve().parents[2]
COMMITTED_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_symmetry_census.csv"


def _read_protein_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = [row for row in csv.DictReader(fh) if row["subset"] == "protein_only"]
    rows.sort(key=lambda r: int(r["min_tokens"]))
    return rows


def test_render_writes_png_and_header_free_pdf(tmp_path: Path, capsys) -> None:
    assert COMMITTED_CSV.is_file(), f"missing committed CSV: {COMMITTED_CSV}"

    rc = plot_mod.main(["--data", str(COMMITTED_CSV), "--out-dir", str(tmp_path)])
    assert rc == 0

    stdout = capsys.readouterr().out
    assert f"[{plot_mod.STEM}]" in stdout
    assert "protein_only N=348,850" in stdout
    assert "exhaustive_ge4k=12,750" in stdout

    png = tmp_path / f"{plot_mod.STEM}.png"
    pdf = tmp_path / f"{plot_mod.STEM}.pdf"
    assert png.is_file() and png.stat().st_size > 20_000
    assert pdf.is_file() and pdf.stat().st_size > 8_000

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        assert plot_mod.TITLE not in pdf_txt, "header title leaked into PDF"
        assert "RCSB PDB protein assemblies" not in pdf_txt, "subtitle leaked into PDF"
        assert "RCSB PDB live API" not in pdf_txt, "footnote leaked into PDF"
        assert "(a) Share with repeated chains" in pdf_txt
        assert "(b) Median copy count (M) when repeated" in pdf_txt


def test_plotted_artists_match_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    prot_rows = _read_protein_rows(COMMITTED_CSV)
    assert len(prot_rows) == 6

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        ax0, ax1 = fig.axes
        captured["ax0_bars"] = [[patch.get_height() for patch in c.patches] for c in ax0.containers]
        captured["ax0_lines"] = len(ax0.lines)
        captured["ax0_texts"] = [t.get_text() for t in ax0.texts]
        captured["ax1_bars"] = [[patch.get_height() for patch in c.patches] for c in ax1.containers]
        captured["ax1_texts"] = [t.get_text() for t in ax1.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_pdb_census(COMMITTED_CSV, tmp_path)

    assert len(captured["ax0_bars"]) == 2
    assert captured["ax0_lines"] == 0
    repeated_bars, unique_bars = captured["ax0_bars"]
    expected_repeated = [float(r["pct_dedup_total"]) for r in prot_rows]
    expected_unique = [float(r["pct_unique_m1"]) for r in prot_rows]
    expected_median_m = [float(r["median_m_given_ge2"]) for r in prot_rows]

    assert repeated_bars == pytest.approx(expected_repeated, abs=1e-9)
    assert unique_bars == pytest.approx(expected_unique, abs=1e-9)
    for rep, uniq, row in zip(repeated_bars, unique_bars, prot_rows):
        assert rep + uniq == pytest.approx(100.0, abs=0.05)
        assert float(row["pct_exact_am"]) + float(row["pct_partial_am_b1"]) == pytest.approx(rep, abs=0.05)

    assert captured["ax0_texts"] == [f"{v:.1f}%" for v in expected_repeated]

    assert len(captured["ax1_bars"]) == 1
    assert captured["ax1_bars"][0] == pytest.approx(expected_median_m, abs=1e-9)
    assert captured["ax1_texts"] == [f"{int(round(m))}×" for m in expected_median_m]


def test_script_reads_all_numbers_from_csv_with_zero_hardcoding(tmp_path: Path, monkeypatch) -> None:
    with COMMITTED_CSV.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())

    # Perturb every plotted series in a standalone CSV (no companion JSON).
    for row in rows:
        if row["subset"] == "protein_only":
            row["total_assemblies"] = "1000"
            row["inspected_assemblies"] = "1000" if row["sampling_mode"] == "exhaustive" else "500"
            row["pct_exact_am"] = "50.0"
            row["pct_partial_am_b1"] = "15.0"
            row["pct_dedup_total"] = "65.0"
            row["pct_unique_m1"] = "35.0"
            row["median_m_given_ge2"] = "7.0"

    perturbed_csv = tmp_path / "perturbed_census.csv"
    with perturbed_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        ax0, ax1 = fig.axes
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["ax0_bars"] = [[p.get_height() for p in c.patches] for c in ax0.containers]
        captured["ax0_texts"] = [t.get_text() for t in ax0.texts]
        captured["ax1_bars"] = [[p.get_height() for p in c.patches] for c in ax1.containers]
        captured["ax1_texts"] = [t.get_text() for t in ax1.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_pdb_census(perturbed_csv, tmp_path / "out")

    fig_txt = "\n".join(captured["fig_texts"])
    assert "N = 6,000" in fig_txt
    assert "348,850" not in fig_txt
    assert "4,000 protein assemblies" in fig_txt
    assert "500 strided sample" in fig_txt
    assert "12,750" not in fig_txt
    assert captured["ax0_bars"][0] == pytest.approx([65.0] * 6)
    assert captured["ax0_bars"][1] == pytest.approx([35.0] * 6)
    assert captured["ax0_texts"] == ["65.0%"] * 6
    assert captured["ax1_bars"][0] == pytest.approx([7.0] * 6)
    assert captured["ax1_texts"] == ["7×"] * 6


@pytest.mark.parametrize(
    ("stoich", "expected_copies", "expected_regime", "expected_gcd", "expected_dom", "expected_frac"),
    [
        (["A20", "B6", "C4", "D2", "Y2"], [20, 6, 4, 2, 2], "exact_am", 2, 20, 1.0),
        (["A5", "B1"], [5, 1], "partial_am_b1", 1, 5, round(5 / 6, 4)),
        (["A1", "B1", "C1"], [1, 1, 1], "unique_m1", 1, 1, 0.0),
        (["A60"], [60], "exact_am", 60, 60, 1.0),
        (["A2", "B1", "C1"], [2, 1, 1], "partial_am_b1", 1, 2, 0.5),
        (["A2", "B1", "C1", "D1"], [2, 1, 1, 1], "unique_m1", 1, 2, 0.4),
    ],
)
def test_stoichiometry_parser_and_classifier(
    stoich: list[str],
    expected_copies: list[int],
    expected_regime: str,
    expected_gcd: int,
    expected_dom: int,
    expected_frac: float,
) -> None:
    copies = census.parse_stoichiometry_copies(stoich)
    assert copies == expected_copies
    res = census.classify_assembly_stoichiometry(copies)
    assert res == {
        "regime": expected_regime,
        "gcd_m": expected_gcd,
        "dominant_m": expected_dom,
        "repeated_chain_frac": expected_frac,
    }


def test_stoichiometry_parser_and_classifier_edge_cases() -> None:
    assert census.parse_stoichiometry_copies(None) == []
    assert census.parse_stoichiometry_copies([]) == []
    assert census.parse_stoichiometry_copies([" A12 ", "bad", "BC4"]) == [12, 4]

    assert census.classify_assembly_stoichiometry([], entity_count=1, instance_count=4) == {
        "regime": "exact_am",
        "gcd_m": 4,
        "dominant_m": 4,
        "repeated_chain_frac": 1.0,
    }
    assert census.classify_assembly_stoichiometry([], entity_count=3, instance_count=3) == {
        "regime": "unique_m1",
        "gcd_m": 1,
        "dominant_m": 1,
        "repeated_chain_frac": 0.0,
    }
    assert census.classify_assembly_stoichiometry([]) == {
        "regime": "unique_m1",
        "gcd_m": 1,
        "dominant_m": 1,
        "repeated_chain_frac": 0.0,
    }
