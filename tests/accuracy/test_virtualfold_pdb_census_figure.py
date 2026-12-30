"""Real-matplotlib and classifier tests for all ten RCSB PDB census, FLOP-waste, memory-cliff, benchmark, and molecule-type figures."""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Annotation

import benchmarks.accuracy.virtualfold_pdb_symmetry_census as census
import benchmarks.figures.plot_virtualfold_pdb_census as plot_mod

REPO = Path(__file__).resolve().parents[2]
COMMITTED_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_symmetry_census.csv"
COMMITTED_MODERN_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_modern_breakdown.csv"
COMMITTED_CLIFF_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_memory_cliff_2k_32k.csv"
COMMITTED_BENCHMARKS_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_public_benchmarks.csv"
COMMITTED_REPEAT_SOURCE_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_repeat_by_source.csv"
COMMITTED_MOLECULE_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_molecule_type_breakdown.csv"

_FORBIDDEN_RE = re.compile(r"(?i:\bvirtualfold\b)|\bVF\b|\bCoW\b")


def _read_rows_by_subset(path: Path) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault(row["subset"], []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: int(r["min_tokens"]))
    return grouped


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _collect_all_rendered_strings(fig) -> list[str]:
    texts = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        texts.append(ax.get_title(loc="left"))
        texts.append(ax.get_title(loc="center"))
        texts.append(ax.get_title(loc="right"))
        texts.append(ax.get_xlabel())
        texts.append(ax.get_ylabel())
        texts.extend(t.get_text() for t in ax.texts)
        leg = ax.get_legend()
        if leg is not None:
            texts.extend(t.get_text() for t in leg.get_texts())
    return [s for s in texts if s]


_TITLE_ONLY_STEMS = (plot_mod.STEM_BENCHMARKS, plot_mod.STEM_REPEAT_SOURCE, plot_mod.STEM_MEMORY_CLIFF)


def _assert_clean_chrome(fig, stem: str) -> None:
    """Assert title (+ optional subtitle, no bottom footnote or sampling note) and zero floating callouts."""
    expected_n = 1 if stem in _TITLE_ONLY_STEMS else 2
    assert len(fig.texts) == expected_n, f"{stem} expected {expected_n} fig.texts, got {len(fig.texts)}"
    if len(fig.texts) == 2:
        subtitle = fig.texts[1].get_text().lower()
        assert "exhaustive" not in subtitle and "sample" not in subtitle, (
            f"{stem} subtitle has sampling note: {subtitle!r}"
        )
    for ax in fig.axes:
        for txt in ax.texts:
            assert txt.get_bbox_patch() is None, f"{stem} has floating bbox callout on {txt.get_text()!r}"
            assert not isinstance(txt, Annotation), f"{stem} has Annotation callout {txt.get_text()!r}"
        for patch in ax.patches:
            assert not isinstance(patch, FancyBboxPatch), f"{stem} has unexpected FancyBboxPatch"


def test_render_writes_png_and_header_free_pdf(tmp_path: Path, capsys) -> None:
    assert COMMITTED_CSV.is_file(), f"missing committed CSV: {COMMITTED_CSV}"
    assert COMMITTED_MODERN_CSV.is_file(), f"missing committed CSV: {COMMITTED_MODERN_CSV}"
    assert COMMITTED_CLIFF_CSV.is_file(), f"missing committed CSV: {COMMITTED_CLIFF_CSV}"
    assert COMMITTED_BENCHMARKS_CSV.is_file(), f"missing committed CSV: {COMMITTED_BENCHMARKS_CSV}"
    assert COMMITTED_REPEAT_SOURCE_CSV.is_file(), f"missing committed CSV: {COMMITTED_REPEAT_SOURCE_CSV}"
    assert COMMITTED_MOLECULE_CSV.is_file(), f"missing committed CSV: {COMMITTED_MOLECULE_CSV}"

    rc = plot_mod.main(
        [
            "--data",
            str(COMMITTED_CSV),
            "--modern-data",
            str(COMMITTED_MODERN_CSV),
            "--cliff-data",
            str(COMMITTED_CLIFF_CSV),
            "--benchmarks-data",
            str(COMMITTED_BENCHMARKS_CSV),
            "--repeat-source-data",
            str(COMMITTED_REPEAT_SOURCE_CSV),
            "--molecule-data",
            str(COMMITTED_MOLECULE_CSV),
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0

    stdout = capsys.readouterr().out
    for stem in plot_mod.STEMS:
        assert f"[{stem}]" in stdout
    assert "protein_only N=348,850" in stdout
    assert "all_macromol N=376,313" in stdout
    assert "exhaustive_ge4k=12,750" in stdout
    assert "exhaustive_ge4k=17,940" in stdout
    assert "full_grid_zl=   6.25 (6.25)" in stdout
    assert "(9E7Z, 32.9k, M=60)" in stdout

    expected_pdf_markers = {
        plot_mod.STEM: ("(a) Share with repeated chains", "(b) Median copy count (M) when repeated"),
        plot_mod.STEM_COPY_DIST: ("(a) Copy-factor mix", "(b) 3D symmetry vs. sequence deduplication"),
        plot_mod.STEM_MACROMOL: (
            "(a) Repeated-chain share: Protein vs. All",
            "(b) Copy-count quantiles when repeated (M ≥ 2)",
            "Assembly length (residues / nt)",
        ),
        plot_mod.STEM_MODERN: (
            "(a) By sequence length",
            "(b) By cellular protein class",
            "≥4k residues · M = median repeats",
            "Assembly length (residues)",
        ),
        plot_mod.STEM_FLOP_WASTE: (
            "(a) PDB share by length",
            "Assemblies",
            "Residues",
            "(b) Conservative O(N³) dense FLOP waste",
            "Assembly length (residues)",
        ),
        plot_mod.STEM_MEMORY_CLIFF: (
            "Full grid (Z + L)",
            "Deduplicated",
            "Confidence (t = 0)",
            "80 GiB (H100)",
            "288 GiB (B300)",
            "9CGQ (M=4)",
            "32.9k",
            "9E7Z (M=60)",
            "Real PDB assembly (length, PDB ID, M)",
        ),
        plot_mod.STEM_BENCHMARKS: (
            "All targets",
            "Larger targets",
            "FoldBench ALL",
            "FoldBench PPI",
            "CASP15 Assemblies",
            "CASP16 Oligomers",
            "RCSB PDB ≥4k",
        ),
        plot_mod.STEM_REPEAT_SOURCE: (
            "M=1",
            "M=2",
            "M=3–4",
            "M=5–12",
            "M>12",
            "FoldBench ALL",
            "RCSB PDB ≥4k",
        ),
        plot_mod.STEM_PROTEIN_DNA: (
            "Assembly length (residues / nt)",
            "Share with repeated chains (%)",
            "(N=9,439)",
            "81.0%",
        ),
        plot_mod.STEM_PROTEIN_RNA: (
            "Assembly length (residues / nt)",
            "Share with repeated chains (%)",
            "Protein + RNA (incl. DNA)",
            "(N=4,085)",
            "3.1%",
            "50.5%",
        ),
    }

    pdftotext = shutil.which("pdftotext")
    for stem in plot_mod.STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 8_000, f"missing or tiny {pdf}"

        if pdftotext:
            pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert plot_mod.TITLES[stem] not in pdf_txt, f"header title leaked into PDF for {stem}"
            if stem not in (plot_mod.STEM_BENCHMARKS, plot_mod.STEM_REPEAT_SOURCE):
                assert "RCSB PDB" not in pdf_txt, f"subtitle leaked into PDF for {stem}"
            else:
                assert "FoldBench (2025)" not in pdf_txt, f"subtitle leaked into PDF for {stem}"
                assert "CASP15 (2023)" not in pdf_txt, f"subtitle leaked into PDF for {stem}"
                assert "CASP16 (2026)" not in pdf_txt, f"subtitle leaked into PDF for {stem}"
            assert "Exact AlphaFold 3 BF16 2D state" not in pdf_txt, f"cliff subtitle leaked into PDF for {stem}"
            assert "Official AF3 OOMs" not in pdf_txt, f"cliff subtitle leaked into PDF for {stem}"
            if stem == plot_mod.STEM_MEMORY_CLIFF:
                assert "dense" not in pdf_txt.lower(), f"banned 'Dense' wording leaked into PDF for {stem}: {pdf_txt}"
            assert _FORBIDDEN_RE.search(pdf_txt) is None, f"forbidden branding text in PDF for {stem}: {pdf_txt}"
            for marker in expected_pdf_markers[stem]:
                assert marker in pdf_txt, f"missing marker {marker!r} in PDF for {stem}"


def test_plotted_artists_match_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    prot_rows = _read_rows_by_subset(COMMITTED_CSV)["protein_only"]
    assert len(prot_rows) == 6

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        ax0, ax1 = fig.axes
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["ax0_bars"] = [[patch.get_height() for patch in c.patches] for c in ax0.containers]
        captured["ax0_lines"] = len(ax0.lines)
        captured["ax0_texts"] = [t.get_text() for t in ax0.texts]
        captured["ax1_bars"] = [[patch.get_height() for patch in c.patches] for c in ax1.containers]
        captured["ax1_texts"] = [t.get_text() for t in ax1.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_pdb_census(COMMITTED_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in Figure 1: {joined}"
    subtitle = captured["fig_texts"][1]
    assert subtitle == "RCSB PDB proteins (N = 348,850)"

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


def test_copy_dist_figure_matches_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    prot_rows = _read_rows_by_subset(COMMITTED_CSV)["protein_only"]
    assert len(prot_rows) == 6

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        ax0, ax1 = fig.axes
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["ax0_legend"] = [t.get_text() for t in ax0.get_legend().get_texts()]
        captured["ax0_bars"] = [[p.get_height() for p in c.patches] for c in ax0.containers]
        captured["ax0_lines"] = len(ax0.lines)
        captured["ax0_texts"] = [t.get_text() for t in ax0.texts]
        captured["ax1_legend"] = [t.get_text() for t in ax1.get_legend().get_texts()]
        captured["ax1_bars"] = [[p.get_height() for p in c.patches] for c in ax1.containers]
        captured["ax1_texts"] = [t.get_text() for t in ax1.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_copy_dist(COMMITTED_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in Figure 2: {joined}"
    assert set(captured["ax0_legend"]) == {"1 (unique)", "Partial", "2", "3–4", "5–12", ">12"}
    assert captured["ax0_lines"] == 0

    subtitle = captured["fig_texts"][1]
    assert subtitle == "RCSB PDB proteins (N = 348,850)"

    # Panel A: 6 slices; non-gray 5 slices match pct_dedup_total and all 6 sum to 100%.
    assert len(captured["ax0_bars"]) == 6
    cols = ("pct_m_ge13", "pct_m5_12", "pct_m3_4", "pct_m2", "pct_partial_am_b1", "pct_unique_m1")
    for container_heights, col in zip(captured["ax0_bars"], cols):
        assert container_heights == pytest.approx([float(r[col]) for r in prot_rows], abs=1e-9)
    for i, row in enumerate(prot_rows):
        non_gray = sum(captured["ax0_bars"][band_idx][i] for band_idx in range(5))
        total_stack = non_gray + captured["ax0_bars"][5][i]
        assert non_gray == pytest.approx(float(row["pct_dedup_total"]), abs=0.05)
        assert total_stack == pytest.approx(100.0, abs=0.05)

    # Panel B: 3 slices (3D symmetric, Exact A_m 3D C1, Partial A_m+B_1 3D C1).
    assert len(captured["ax1_bars"]) == 3
    sym_bars, exact_c1_bars, partial_bars = captured["ax1_bars"]
    expected_sym = [float(r["pct_3d_sym_inspected"]) for r in prot_rows]
    expected_exact_c1 = [max(0.0, float(r["pct_exact_am"]) - float(r["pct_3d_sym_inspected"])) for r in prot_rows]
    expected_partial = [float(r["pct_partial_am_b1"]) for r in prot_rows]
    expected_tot = [float(r["pct_dedup_total"]) for r in prot_rows]
    assert sym_bars == pytest.approx(expected_sym, abs=1e-9)
    assert exact_c1_bars == pytest.approx(expected_exact_c1, abs=1e-9)
    assert partial_bars == pytest.approx(expected_partial, abs=1e-9)
    for s, ex, part, exp_part, tot in zip(sym_bars, exact_c1_bars, partial_bars, expected_partial, expected_tot):
        assert s + ex + part == pytest.approx(tot, abs=0.05)
        assert f"{tot:.1f}%" in captured["ax1_texts"]
        if exp_part >= 10.0:
            assert f"+{exp_part:.1f}%" in captured["ax1_texts"]
        else:
            assert f"+{exp_part:.1f}%" not in captured["ax1_texts"]


def test_macromol_figure_matches_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    grouped = _read_rows_by_subset(COMMITTED_CSV)
    prot_rows = grouped["protein_only"]
    all_rows = grouped["all_macromol"]

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        ax0, ax1 = fig.axes
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["ax0_bars"] = [[p.get_height() for p in c.patches] for c in ax0.containers]
        captured["ax0_texts"] = [t.get_text() for t in ax0.texts]
        captured["ax1_yscale"] = ax1.get_yscale()
        captured["ax1_lines"] = [list(line.get_ydata()) for line in ax1.lines]
        captured["ax1_texts"] = [t.get_text() for t in ax1.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_macromol(COMMITTED_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in Figure 3: {joined}"

    subtitle = captured["fig_texts"][1]
    assert subtitle == "RCSB PDB: 348,850 protein-only vs. 376,313 all"

    assert len(captured["ax0_bars"]) == 2
    expected_prot = [float(r["pct_dedup_total"]) for r in prot_rows]
    expected_all = [float(r["pct_dedup_total"]) for r in all_rows]
    assert captured["ax0_bars"][0] == pytest.approx(expected_prot, abs=1e-9)
    assert captured["ax0_bars"][1] == pytest.approx(expected_all, abs=1e-9)
    for vp, va in zip(expected_prot, expected_all):
        assert f"{vp:.1f}%" in captured["ax0_texts"]
        assert f"{va:.1f}%" in captured["ax0_texts"]

    assert captured["ax1_yscale"] == "log"
    assert len(captured["ax1_lines"]) == 3
    p90_line, p75_line, med_line = captured["ax1_lines"]
    expected_med = [float(r["median_m_given_ge2"]) for r in prot_rows]
    expected_p75 = [float(r["p75_m_given_ge2"]) for r in prot_rows]
    expected_p90 = [float(r["p90_m_given_ge2"]) for r in prot_rows]
    assert p90_line == pytest.approx(expected_p90, abs=1e-9)
    assert p75_line == pytest.approx(expected_p75, abs=1e-9)
    assert med_line == pytest.approx(expected_med, abs=1e-9)

    for mval in expected_med:
        assert f"{plot_mod._fmt_m(mval)}×" in captured["ax1_texts"]
    for p90val in expected_p90:
        assert f"{plot_mod._fmt_m(p90val)}×" in captured["ax1_texts"]
    assert f"{plot_mod._fmt_m(expected_p75[-1])}×" in captured["ax1_texts"]


def test_modern_figure_matches_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    prot_rows = _read_rows_by_subset(COMMITTED_CSV)["protein_only"]
    modern_rows = _read_csv_rows(COMMITTED_MODERN_CSV)

    exp_repeated = [float(r["pct_dedup_total"]) for r in prot_rows]
    kw_top8 = sorted(
        [r for r in modern_rows if r["dataset"] == "non_viral_top_keywords"],
        key=lambda r: int(r["cohort_assemblies"]),
        reverse=True,
    )[:8]

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        ax0, ax1 = fig.axes
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["ax0_legend"] = ax0.get_legend()
        captured["ax0_xlabel"] = ax0.get_xlabel()
        captured["ax0_bars"] = [[p.get_height() for p in c.patches] for c in ax0.containers]
        captured["ax0_texts"] = [t.get_text() for t in ax0.texts]
        captured["ax1_legend"] = ax1.get_legend()
        captured["ax1_bars"] = [[p.get_width() for p in c.patches] for c in ax1.containers]
        captured["ax1_yticklabels"] = [t.get_text() for t in ax1.get_yticklabels()]
        captured["ax1_texts"] = [t.get_text() for t in ax1.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_modern(COMMITTED_MODERN_CSV, tmp_path, census_path=COMMITTED_CSV)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in Figure 4: {joined}"
    for banned in ("2023", "non-viral", "non-redundant", "raw", "exhaustive"):
        assert banned.lower() not in joined.lower(), f"banned wording {banned!r} in Figure 4: {joined}"

    assert captured["fig_texts"][0] == "Repeated Chains in Protein Complexes"
    assert captured["fig_texts"][1] == "RCSB PDB proteins (N = 348,850, through Dec 2026)"

    assert captured["ax0_legend"] is None
    assert captured["ax0_xlabel"] == "Assembly length (residues)"
    assert len(captured["ax0_bars"]) == 1
    assert captured["ax0_bars"][0] == pytest.approx(exp_repeated, abs=1e-9)
    assert captured["ax0_texts"] == [f"{v:.1f}%" for v in exp_repeated]

    assert captured["ax1_legend"] is None
    assert "≥4k residues · M = median repeats" in captured["ax1_texts"]
    assert len(captured["ax1_bars"]) == 1
    assert captured["ax1_bars"][0] == pytest.approx([float(r["pct_dedup_total"]) for r in kw_top8], abs=1e-9)
    assert captured["ax1_yticklabels"] == [
        "Membrane (N=1,118)",
        "Hydrolase (N=1,003)",
        "Oxidoreductase (N=611)",
        "Chaperone (N=426)",
        "Transport (N=398)",
        "Metal binding (N=378)",
        "Structural (N=372)",
        "Motor (N=368)",
    ]
    for r in kw_top8:
        pct = float(r["pct_dedup_total"])
        med_m = plot_mod._fmt_m(float(r["median_m_given_ge2"]))
        assert f"{pct:.1f}% (M={med_m})" in captured["ax1_texts"]


def test_flop_waste_figure_matches_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    modern_rows = _read_csv_rows(COMMITTED_MODERN_CSV)
    red_rows = sorted(
        [r for r in modern_rows if r["dataset"] == "length_bin_redundancy" and r["length_bin"] != ">=4k_all"],
        key=lambda r: int(r["min_tokens"]),
    )

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        ax0, ax1 = fig.axes
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["ax0_legend"] = [t.get_text() for t in ax0.get_legend().get_texts()]
        captured["ax0_xticklabels"] = [t.get_text() for t in ax0.get_xticklabels()]
        captured["ax0_bars"] = [[p.get_height() for p in c.patches] for c in ax0.containers]
        captured["ax0_texts"] = [t.get_text() for t in ax0.texts]
        captured["ax1_bars"] = [[p.get_height() for p in c.patches] for c in ax1.containers]
        captured["ax1_lines"] = [list(line.get_ydata()) for line in ax1.lines]
        captured["ax1_texts"] = [t.get_text() for t in ax1.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_flop_waste(COMMITTED_MODERN_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in FLOP-waste figure: {joined}"
    assert "Z_orb" not in joined and "Z_conf" not in joined, "unexpected forward reference in FLOP-waste figure"

    subtitle = captured["fig_texts"][1]
    assert subtitle == "RCSB PDB proteins (N = 348,850)"

    assert captured["ax0_xticklabels"] == ["Assemblies", "Residues"]
    assert captured["ax0_legend"] == ["<2k", "2k–8k", "≥8k"]
    assert len(captured["ax0_bars"]) == 3
    seg_lt2k, seg_2k8k, seg_ge8k = captured["ax0_bars"]
    assert [seg_lt2k[0], seg_2k8k[0], seg_ge8k[0]] == pytest.approx([91.68, 6.88, 1.44], abs=0.05)
    assert [seg_lt2k[1], seg_2k8k[1], seg_ge8k[1]] == pytest.approx([30.71, 15.98, 53.30], abs=0.05)
    assert sum(seg[0] for seg in captured["ax0_bars"]) == pytest.approx(100.0, abs=0.05)
    assert sum(seg[1] for seg in captured["ax0_bars"]) == pytest.approx(100.0, abs=0.05)
    for expected_lbl in ("91.7%", "6.9%", "1.4%", "30.7%", "16.0%", "53.3%"):
        assert expected_lbl in captured["ax0_texts"]

    assert len(captured["ax1_bars"]) == 1
    assert len(captured["ax1_lines"]) == 1
    exp_fw = [float(r["flop_weighted_redundant_frac_all"]) * 100.0 for r in red_rows]
    exp_mw = [float(r["median_redundant_frac_given_ge2"]) * 100.0 for r in red_rows]
    assert captured["ax1_bars"][0] == pytest.approx(exp_fw, abs=1e-9)
    assert captured["ax1_lines"][0] == pytest.approx(exp_mw, abs=1e-9)
    for v in exp_fw + exp_mw:
        assert f"{v:.1f}%" in captured["ax1_texts"]


def test_memory_cliff_figure_matches_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    cliff_rows = sorted(_read_csv_rows(COMMITTED_CLIFF_CSV), key=lambda r: int(r["tokens"]))
    assert len(cliff_rows) == 6
    assert any(r["pdb_id"] == "9CGQ" for r in cliff_rows)

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["legend"] = [t.get_text() for t in ax.get_legend().get_texts()]
        captured["xlabel"] = ax.get_xlabel()
        captured["yscale"] = ax.get_yscale()
        captured["bars"] = [[p.get_height() for p in c.patches] for c in ax.containers]
        captured["hlines"] = [float(line.get_ydata()[0]) for line in ax.lines]
        captured["xticklabels"] = [t.get_text() for t in ax.get_xticklabels()]
        captured["texts"] = [t.get_text() for t in ax.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_memory_cliff(COMMITTED_CLIFF_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in memory-cliff figure: {joined}"
    assert "dense" not in joined.lower(), f"banned 'Dense' wording in memory-cliff figure: {joined}"
    for jargon in ("Z_orb", "L_orb", "Z_conf", "copy factor"):
        assert jargon not in joined, f"unexpected jargon {jargon!r} in memory-cliff figure: {joined}"

    assert captured["fig_texts"] == ["AlphaFold 3 Persistent BF16 2D State"]
    assert captured["legend"] == ["Full grid (Z + L)", "Deduplicated", "Confidence (t = 0)"]
    assert captured["xlabel"] == "Real PDB assembly (length, PDB ID, M)"

    assert captured["yscale"] == "log"
    assert len(captured["bars"]) == 3
    exp_dense = [float(r["dense_zl_gib"]) for r in cliff_rows]
    exp_unique = [float(r["unique_zl_gib"]) for r in cliff_rows]
    exp_conf = [float(r["z_conf_bf16_gib"]) for r in cliff_rows]
    assert captured["bars"][0] == pytest.approx(exp_dense, abs=1e-9)
    assert captured["bars"][1] == pytest.approx(exp_unique, abs=1e-9)
    assert captured["bars"][2] == pytest.approx(exp_conf, abs=1e-9)
    assert captured["hlines"] == pytest.approx([80.0, 288.0], abs=1e-9)
    assert "80 GiB (H100)" in captured["texts"]
    assert "288 GiB (B300)" in captured["texts"]
    assert captured["xticklabels"] == [
        "2k\n30GD (M=2)",
        "4k\n10FD (M=2)",
        "8k\n8VB4 (M=12)",
        "16k\n8WHT (M=26)",
        "20.6k\n9CGQ (M=4)",
        "32.9k\n9E7Z (M=60)",
    ]
    assert "6.25" in captured["texts"]
    assert "6.2" not in captured["texts"]
    for val in exp_dense + exp_unique + exp_conf:
        assert plot_mod._fmt_gib(val) in captured["texts"]


def test_benchmarks_figure_matches_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    bench_rows = _read_csv_rows(COMMITTED_BENCHMARKS_CSV)
    assert len(bench_rows) == 5

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["legend"] = [t.get_text() for t in ax.get_legend().get_texts()]
        captured["bars"] = [[p.get_height() for p in c.patches] for c in ax.containers]
        captured["xticklabels"] = [t.get_text() for t in ax.get_xticklabels()]
        captured["texts"] = [t.get_text() for t in ax.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_benchmarks(COMMITTED_BENCHMARKS_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in benchmarks figure: {joined}"
    assert "live" not in joined.lower(), f"unexpected 'Live' wording in benchmarks figure: {joined}"

    assert captured["fig_texts"] == ["Repeated-Chain Share Across Benchmarks and PDB"]
    assert captured["legend"] == ["All targets", "Larger targets"]

    assert len(captured["bars"]) == 2
    exp_all = [float(r["overall_repeated_pct"]) for r in bench_rows]
    exp_large = [float(r["large_repeated_pct"]) for r in bench_rows]
    assert captured["bars"][0] == pytest.approx(exp_all, abs=1e-9)
    assert captured["bars"][1] == pytest.approx(exp_large, abs=1e-9)
    assert captured["xticklabels"] == [
        "FoldBench ALL\n(N=1,519)",
        "FoldBench PPI\n(N=237)",
        "CASP15 Assemblies\n(N=41)",
        "CASP16 Oligomers\n(N=40)",
        "RCSB PDB ≥4k\n(N=12,750)",
    ]
    for r in bench_rows:
        va = float(r["overall_repeated_pct"])
        vl = float(r["large_repeated_pct"])
        tag = r["large_subset_label"]
        assert f"{va:.1f}%" in captured["texts"]
        assert f"{vl:.1f}%\n({tag})" in captured["texts"]


def test_repeat_by_source_figure_matches_committed_csv_exactly(tmp_path: Path, monkeypatch) -> None:
    rows = _read_csv_rows(COMMITTED_REPEAT_SOURCE_CSV)
    assert len(rows) == 5

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["legend"] = [t.get_text() for t in ax.get_legend().get_texts()]
        captured["bars"] = [[p.get_height() for p in c.patches] for c in ax.containers]
        captured["xticklabels"] = [t.get_text() for t in ax.get_xticklabels()]
        captured["texts"] = [t.get_text() for t in ax.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_repeat_by_source(COMMITTED_REPEAT_SOURCE_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in repeat-by-source figure: {joined}"
    assert "some repeat" not in joined.lower(), f"unexpected 'Some repeat' in repeat-by-source figure: {joined}"

    assert captured["fig_texts"] == ["Chain Multiplicity Distribution Across Benchmarks and PDB"]
    assert captured["legend"] == ["M=1", "M=2", "M=3–4", "M=5–12", "M>12"]
    assert captured["xticklabels"] == [
        "FoldBench ALL\n(N=1,519)",
        "FoldBench PPI\n(N=237)",
        "CASP15 Assemblies\n(N=41)",
        "CASP16 Oligomers\n(N=40)",
        "RCSB PDB ≥4k\n(N=12,750)",
    ]

    expected_series = [
        [float(r["pct_m1_unique"]) + float(r["pct_partial"]) for r in rows],
        [float(r["pct_m2"]) for r in rows],
        [float(r["pct_m3_4"]) for r in rows],
        [float(r["pct_m5_12"]) for r in rows],
        [float(r["pct_m_ge13"]) for r in rows],
    ]
    assert len(captured["bars"]) == 5
    expected_labels: list[str] = []
    for bar_heights, expected in zip(captured["bars"], expected_series):
        assert bar_heights == pytest.approx(expected, abs=1e-9)
        for v in expected:
            if v >= 3.0:
                expected_labels.append(f"{v:.0f}%")
    for idx in range(len(rows)):
        assert sum(series[idx] for series in captured["bars"]) == pytest.approx(100.0, abs=0.05)
    assert captured["texts"] == expected_labels


@pytest.mark.parametrize(
    ("plot_fn", "mol_type", "expected_title", "expected_subtitle", "expected_legend", "expected_ticks"),
    [
        (
            plot_mod.plot_protein_dna,
            "Protein + DNA",
            "Repeated Chains in Protein + DNA Complexes",
            "RCSB PDB Protein + DNA assemblies (N = 11,336, through Dec 2026)",
            None,
            [
                "<2k\n(N=9,439)",
                "2k-4k\n(N=1,130)",
                "4k-8k\n(N=505)",
                "8k-16k\n(N=199)",
                "16k-32k\n(N=42)",
                "≥32k\n(N=21)",
            ],
        ),
        (
            plot_mod.plot_protein_rna,
            "Protein + RNA (incl. DNA)",
            "Repeated Chains in Protein + RNA Complexes",
            "RCSB PDB Protein + RNA (incl. DNA) assemblies (N = 9,692, through Dec 2026)",
            ["Protein + RNA (incl. DNA)"],
            [
                "<2k\n(N=4,085)",
                "2k-4k\n(N=1,206)",
                "4k-8k\n(N=1,416)",
                "8k-16k\n(N=2,002)",
                "16k-32k\n(N=886)",
                "≥32k\n(N=97)",
            ],
        ),
    ],
)
def test_protein_dna_and_rna_figures_match_committed_csv_exactly(
    tmp_path: Path,
    monkeypatch,
    plot_fn,
    mol_type: str,
    expected_title: str,
    expected_subtitle: str,
    expected_legend: list[str] | None,
    expected_ticks: list[str],
) -> None:
    mol_rows = sorted(
        [r for r in _read_csv_rows(COMMITTED_MOLECULE_CSV) if r["molecule_type"] == mol_type],
        key=lambda r: int(r["min_tokens"]),
    )
    assert len(mol_rows) == 6

    captured: dict[str, object] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        leg = ax.get_legend()
        captured["fig_texts"] = [t.get_text() for t in fig.texts]
        captured["all_strings"] = _collect_all_rendered_strings(fig)
        captured["legend"] = [t.get_text() for t in leg.get_texts()] if leg is not None else None
        captured["xlabel"] = ax.get_xlabel()
        captured["ylabel"] = ax.get_ylabel()
        captured["bars"] = [[p.get_height() for p in c.patches] for c in ax.containers]
        captured["xticklabels"] = [t.get_text() for t in ax.get_xticklabels()]
        captured["texts"] = [t.get_text() for t in ax.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_fn(COMMITTED_MOLECULE_CSV, tmp_path)

    joined = "\n".join(captured["all_strings"])
    assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in {mol_type} figure: {joined}"
    assert captured["fig_texts"][0] == expected_title
    assert captured["fig_texts"][1] == expected_subtitle
    assert captured["legend"] == expected_legend
    assert captured["xlabel"] == "Assembly length (residues / nt)"
    assert captured["ylabel"] == "Share with repeated chains (%)"
    assert captured["xticklabels"] == expected_ticks

    exp_pcts = [float(r["pct_dedup_total"]) for r in mol_rows]
    assert len(captured["bars"]) == 1
    assert captured["bars"][0] == pytest.approx(exp_pcts, abs=1e-9)
    assert captured["texts"] == [f"{v:.1f}%" for v in exp_pcts]
    if mol_type == "Protein + RNA (incl. DNA)":
        assert captured["texts"] == ["21.6%", "42.5%", "13.6%", "3.1%", "7.9%", "50.5%"]


def test_script_reads_all_numbers_from_csv_with_zero_hardcoding(tmp_path: Path, monkeypatch) -> None:
    # 1) Perturb census CSV
    census_rows = _read_csv_rows(COMMITTED_CSV)
    for row in census_rows:
        if row["subset"] == "protein_only":
            row["total_assemblies"] = "1000"
            row["inspected_assemblies"] = "1000" if row["sampling_mode"] == "exhaustive" else "500"
            row["pct_3d_sym_inspected"] = "46.0"
            row["pct_seq_dedup_despite_3d_c1"] = "19.0"
            row["pct_exact_am"] = "50.0"
            row["pct_partial_am_b1"] = "15.0"
            row["pct_dedup_total"] = "65.0"
            row["pct_unique_m1"] = "35.0"
            row["pct_m_ge13"] = "11.0"
            row["pct_m5_12"] = "14.0"
            row["pct_m3_4"] = "12.0"
            row["pct_m2"] = "13.0"
            row["pct_m1"] = "50.0"
            row["median_m_given_ge2"] = "7.0"
            row["p75_m_given_ge2"] = "21.0"
            row["p90_m_given_ge2"] = "49.0"
        else:
            row["total_assemblies"] = "1500"
            row["inspected_assemblies"] = "1500" if row["sampling_mode"] == "exhaustive" else "600"
            row["pct_dedup_total"] = "39.0" if row["length_bin"] == "8k-16k" else "58.0"

    perturbed_csv = tmp_path / "virtualfold_pdb_symmetry_census.csv"
    with perturbed_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(census_rows[0].keys()))
        writer.writeheader()
        writer.writerows(census_rows)

    # 2) Perturb modern breakdown CSV (sibling)
    modern_rows = _read_csv_rows(COMMITTED_MODERN_CSV)
    for row in modern_rows:
        if row["dataset"] == "era_release" and row["cohort"] == "all_time":
            row["cohort_assemblies"] = "4444"
            row["pct_dedup_total"] = "77.0"
        elif row["dataset"] == "era_release" and row["cohort"] == "2023-2026":
            row["cohort_assemblies"] = "2222"
            row["pct_em"] = "84.0"
            row["pct_dedup_total"] = "72.0"
        elif row["dataset"] == "biology_viral" and row["cohort"] == "non_viral":
            row["cohort_assemblies"] = "3333"
            row["pct_of_reference"] = "75.0"
        elif row["dataset"] == "biology_modern_cross" and row["cohort"] == "non_viral_2023_2026":
            row["pct_dedup_total"] = "66.0"
        elif row["dataset"] == "non_viral_top_keywords":
            row["pct_dedup_total"] = "81.5"
            row["median_m_given_ge2"] = "9.0"
        elif row["dataset"] == "length_bin_redundancy":
            row["bin_total_assemblies"] = "1000"
            row["mean_tokens"] = "5000.0"
            row["total_tokens_inspected"] = "5000000"
            row["flop_weighted_redundant_frac_all"] = "0.612"
            row["median_redundant_frac_given_ge2"] = "0.734"

    perturbed_modern = tmp_path / "virtualfold_pdb_modern_breakdown.csv"
    with perturbed_modern.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(modern_rows[0].keys()))
        writer.writeheader()
        writer.writerows(modern_rows)

    # 3) Perturb memory cliff CSV (sibling)
    cliff_rows = _read_csv_rows(COMMITTED_CLIFF_CSV)
    for row in cliff_rows:
        row["dense_zl_gib"] = "123.0"
        row["unique_zl_gib"] = "9.4"
        row["z_conf_bf16_gib"] = "31.0"
    cliff_rows[0]["label"] = "3k"
    cliff_rows[-1]["tokens"] = "34500"

    perturbed_cliff = tmp_path / "virtualfold_memory_cliff_2k_32k.csv"
    with perturbed_cliff.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(cliff_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cliff_rows)

    # 4) Perturb public benchmarks CSV (sibling)
    bench_rows = _read_csv_rows(COMMITTED_BENCHMARKS_CSV)
    for idx, row in enumerate(bench_rows):
        row["n_targets"] = str(100 + idx)
        row["overall_repeated_pct"] = f"{41.0 + idx:.1f}"
        row["large_repeated_pct"] = f"{81.0 + idx:.1f}"
        row["large_subset_label"] = "≥2k"
        if row["cohort"].startswith("CASP15"):
            row["source"] = "Test et al. 2024"

    perturbed_bench = tmp_path / "virtualfold_public_benchmarks.csv"
    with perturbed_bench.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(bench_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bench_rows)

    # 5) Perturb repeat-by-source CSV (sibling)
    repeat_rows = _read_csv_rows(COMMITTED_REPEAT_SOURCE_CSV)
    for idx, row in enumerate(repeat_rows):
        row["n_targets"] = str(200 + idx)
        row["pct_m1_unique"] = "10.0"
        row["pct_partial"] = "15.0"
        row["pct_m2"] = "20.0"
        row["pct_m3_4"] = "25.0"
        row["pct_m5_12"] = "18.0"
        row["pct_m_ge13"] = "12.0"
        if row["cohort"].startswith("CASP16"):
            row["source_provenance"] = "Perturbed et al. 2027"

    perturbed_repeat = tmp_path / "virtualfold_repeat_by_source.csv"
    with perturbed_repeat.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(repeat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(repeat_rows)

    # 6) Perturb molecule-type breakdown CSV (sibling)
    mol_rows = _read_csv_rows(COMMITTED_MOLECULE_CSV)
    for row in mol_rows:
        if row["molecule_type"] == "Protein + DNA":
            row["total_assemblies"] = "100"
            row["pct_dedup_total"] = "55.5"
        elif row["molecule_type"] == "Protein + RNA (incl. DNA)":
            row["total_assemblies"] = "250"
            row["pct_dedup_total"] = "22.2"

    perturbed_mol = tmp_path / "virtualfold_molecule_type_breakdown.csv"
    with perturbed_mol.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(mol_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mol_rows)

    captured: dict[str, dict[str, object]] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        _assert_clean_chrome(fig, stem)
        snap: dict[str, object] = {
            "fig_texts": [t.get_text() for t in fig.texts],
            "all_strings": _collect_all_rendered_strings(fig),
            "axes": [
                {
                    "bars": [[p.get_height() for p in c.patches] for c in ax.containers],
                    "widths": [[p.get_width() for p in c.patches] for c in ax.containers],
                    "lines": [list(line.get_ydata()) for line in ax.lines],
                    "xticklabels": [t.get_text() for t in ax.get_xticklabels()],
                    "texts": [t.get_text() for t in ax.texts],
                }
                for ax in fig.axes
            ],
        }
        captured[stem] = snap
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_all(perturbed_csv, tmp_path / "out")

    assert set(captured.keys()) == set(plot_mod.STEMS)
    for stem, snap in captured.items():
        joined = "\n".join(snap["all_strings"])
        assert _FORBIDDEN_RE.search(joined) is None, f"forbidden text in perturbed {stem}: {joined}"

    # Figure 1 checks
    s1 = captured[plot_mod.STEM]
    assert s1["fig_texts"][1] == "RCSB PDB proteins (N = 6,000)"
    assert s1["axes"][0]["bars"][0] == pytest.approx([65.0] * 6)
    assert s1["axes"][1]["bars"][0] == pytest.approx([7.0] * 6)

    # Figure 2 checks
    s2 = captured[plot_mod.STEM_COPY_DIST]
    assert s2["fig_texts"][1] == "RCSB PDB proteins (N = 6,000)"
    assert s2["axes"][0]["bars"][0] == pytest.approx([11.0] * 6)
    assert s2["axes"][0]["bars"][4] == pytest.approx([15.0] * 6)
    assert s2["axes"][0]["bars"][5] == pytest.approx([35.0] * 6)
    assert s2["axes"][1]["bars"][0] == pytest.approx([46.0] * 6)
    assert s2["axes"][1]["bars"][1] == pytest.approx([4.0] * 6)
    assert s2["axes"][1]["bars"][2] == pytest.approx([15.0] * 6)
    assert s2["axes"][1]["texts"].count("+15.0%") == 6

    # Figure 3 checks
    s3 = captured[plot_mod.STEM_MACROMOL]
    assert s3["fig_texts"][1] == "RCSB PDB: 6,000 protein-only vs. 9,000 all"
    assert s3["axes"][0]["bars"][1] == pytest.approx([58.0, 58.0, 58.0, 39.0, 58.0, 58.0])
    assert s3["axes"][1]["lines"][0] == pytest.approx([49.0] * 6)

    # Figure 4 checks
    s4 = captured[plot_mod.STEM_MODERN]
    assert s4["fig_texts"][1] == "RCSB PDB proteins (N = 6,000, through Dec 2026)"
    assert s4["axes"][0]["bars"][0] == pytest.approx([65.0] * 6)
    assert s4["axes"][1]["widths"][0] == pytest.approx([81.5] * 8)

    # Figure 5 (FLOP waste) checks
    s5 = captured[plot_mod.STEM_FLOP_WASTE]
    assert s5["fig_texts"][1] == "RCSB PDB proteins (N = 6,000)"
    assert [seg[0] for seg in s5["axes"][0]["bars"]] == pytest.approx([100.0 / 6, 200.0 / 6, 300.0 / 6], abs=0.05)
    assert [seg[1] for seg in s5["axes"][0]["bars"]] == pytest.approx([100.0 / 6, 200.0 / 6, 300.0 / 6], abs=0.05)
    assert s5["axes"][1]["bars"][0] == pytest.approx([61.2] * 6)
    assert s5["axes"][1]["lines"][0] == pytest.approx([73.4] * 6)

    # Figure 6 (Memory cliff) checks
    s6 = captured[plot_mod.STEM_MEMORY_CLIFF]
    assert s6["fig_texts"] == ["AlphaFold 3 Persistent BF16 2D State"]
    assert s6["axes"][0]["bars"][0] == pytest.approx([123.0] * 6)
    assert s6["axes"][0]["bars"][1] == pytest.approx([9.4] * 6)
    assert s6["axes"][0]["bars"][2] == pytest.approx([31.0] * 6)
    assert s6["axes"][0]["texts"].count("123") == 6
    assert s6["axes"][0]["texts"].count("9.4") == 6
    assert s6["axes"][0]["texts"].count("31") == 6
    assert "1,031" not in s6["axes"][0]["texts"]
    assert "6.25" not in s6["axes"][0]["texts"]
    assert s6["axes"][0]["xticklabels"][-1] == "34.5k\n9E7Z (M=60)"
    assert all("32.9k" not in lbl for lbl in s6["axes"][0]["xticklabels"])

    # Figure 7 (Public benchmarks) checks
    s7 = captured[plot_mod.STEM_BENCHMARKS]
    assert s7["fig_texts"] == ["Repeated-Chain Share Across Benchmarks and PDB"]
    assert s7["axes"][0]["bars"][0] == pytest.approx([41.0, 42.0, 43.0, 44.0, 45.0])
    assert s7["axes"][0]["bars"][1] == pytest.approx([81.0, 82.0, 83.0, 84.0, 85.0])
    assert "85.0%\n(≥2k)" in s7["axes"][0]["texts"]
    assert "98.5%\n(≥16k)" not in s7["axes"][0]["texts"]

    # Figure 8 (Repeat by source) checks
    s8 = captured[plot_mod.STEM_REPEAT_SOURCE]
    assert s8["fig_texts"] == ["Chain Multiplicity Distribution Across Benchmarks and PDB"]
    assert len(s8["axes"][0]["bars"]) == 5
    assert s8["axes"][0]["bars"][0] == pytest.approx([25.0] * 5)
    assert s8["axes"][0]["bars"][4] == pytest.approx([12.0] * 5)
    assert "69%" not in s8["axes"][0]["texts"]

    # Figure 9 (Protein + DNA) checks
    s9 = captured[plot_mod.STEM_PROTEIN_DNA]
    assert s9["fig_texts"][1] == "RCSB PDB Protein + DNA assemblies (N = 600, through Dec 2026)"
    assert s9["axes"][0]["bars"][0] == pytest.approx([55.5] * 6)
    assert s9["axes"][0]["texts"] == ["55.5%"] * 6

    # Figure 10 (Protein + RNA) checks
    s10 = captured[plot_mod.STEM_PROTEIN_RNA]
    assert s10["fig_texts"][1] == "RCSB PDB Protein + RNA (incl. DNA) assemblies (N = 1,500, through Dec 2026)"
    assert s10["axes"][0]["bars"][0] == pytest.approx([22.2] * 6)
    assert s10["axes"][0]["texts"] == ["22.2%"] * 6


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
