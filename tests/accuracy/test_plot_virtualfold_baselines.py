"""Real-matplotlib tests for VirtualFold's three concise external baseline figures."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import benchmarks.figures.plot_virtualfold_baselines as pvb

REPO = Path(__file__).resolve().parents[2]
H100_JSON = REPO / "benchmarks" / "result-data" / "official_af3_h100_2k_8k.json"
PRO6000_JSON = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000.json"
SCRIPT_PATH = REPO / "benchmarks" / "figures" / "plot_virtualfold_baselines.py"


def test_audited_datasets_preserve_strict_counter_separation_and_geometry() -> None:
    h100 = pvb.load_json(H100_JSON)
    pro = pvb.load_json(PRO6000_JSON)

    assert len(h100["rows"]) == 27
    fit_rows = [r for r in h100["rows"] if r["status"] == "fit"]
    oom_rows = [r for r in h100["rows"] if r["status"] == "oom"]
    skip_rows = [r for r in h100["rows"] if r["status"] == "skipped_after_oom"]
    assert len(fit_rows) == 6
    assert len(oom_rows) == 3
    assert len(skip_rows) == 18
    for row in fit_rows:
        assert row["geometry_status"] == "ok"
        assert row["peak_allocated_gib"] is None
        assert row["peak_reserved_gib"] is None
        assert row["xla_peak_in_use_gib"] is not None

    for row in pro["rows"]:
        if row["model"] == "af3":
            assert row["peak_allocated_gib"] is None
            assert row["peak_reserved_gib"] is None
        else:
            assert row["xla_peak_in_use_gib"] is None


def test_render_writes_three_png_and_header_free_pdf(tmp_path: Path, capsys, monkeypatch) -> None:
    header_gids: dict[str, list[tuple[str, str | None]]] = {}
    orig_save = pvb.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        header_gids[stem] = [(t.get_text(), t.get_gid()) for t in fig.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvb.fs, "save", _spy_save)

    rc = pvb.main(
        [
            "--h100-data",
            str(H100_JSON),
            "--pro6000-data",
            str(PRO6000_JSON),
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        f"[{pvb.STEM_H100}]",
        "cold_s=397.8",
        "cold_s=1290.2",
        "xla=17.98 GiB",
        "xla=44.26 GiB",
        f"[{pvb.STEM_CEILINGS}]",
        "H100 official-af3: [3,802, 8,256)",
        "PRO6000 boltz2         : [2,248, 3,802)",
        "PRO6000 openfold3      : [2,248, 3,802)",
        f"[{pvb.STEM_TRADEOFF}]",
        "cold_s=264.6",
        "cold_s=817.0",
        "cold_s=344.2",
        "cold_s=95.8",
        "cold_s=306.4",
        "cold_s=297.1",
        "cold_s=65.6",
        "cold_s=217.1",
        "bonds=0",
        "bonds=1",
        "bonds=4",
        "bonds=23",
        "bonds=168",
        "bonds=802",
        "bonds=50",
        "bonds=403",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"

    pdftotext = shutil.which("pdftotext")
    for stem in pvb.STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 8_000, f"missing or tiny {pdf}"

        # Each figure carries only a title + 1-line subtitle (no bottom footnotes),
        # both tagged with figstyle._HEADER_GID so figstyle.save strips them from PDF.
        assert len(header_gids[stem]) == 2
        assert all(gid == pvb.fs._HEADER_GID for _, gid in header_gids[stem])

        if pdftotext:
            pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert pvb.TITLES[stem] not in pdf_txt, f"header title leaked into {pdf}"
            assert "fuse1 27:00.0" not in pdf_txt, f"H100 subtitle leaked into {pdf}"
            assert "RTX PRO 6000 96 GB (fuse3)" not in pdf_txt, f"PRO 6000 subtitle leaked into {pdf}"


def test_plotted_artists_match_both_json_datasets_exactly(tmp_path: Path, monkeypatch) -> None:
    h100_doc = pvb.load_json(H100_JSON)
    pro_doc = pvb.load_json(PRO6000_JSON)
    h100_agg = pvb.aggregate_h100(h100_doc)
    pro_agg = pvb.aggregate_pro6000(pro_doc)

    captured: dict[str, dict[str, object]] = {}
    orig_save = pvb.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        axes_info = []
        for ax in fig.axes:
            bars = [[p.get_height() for p in c.patches] for c in ax.containers if hasattr(c, "patches")]
            texts = [t.get_text() for t in ax.texts]
            hlines = [list(line.get_ydata()) for line in ax.lines]
            xticks = [t.get_text() for t in ax.get_xticklabels()]
            axes_info.append({"bars": bars, "texts": texts, "hlines": hlines, "xticks": xticks})
        captured[stem] = {
            "axes": axes_info,
            "fig_texts": [t.get_text() for t in fig.texts],
        }
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvb.fs, "save", _spy_save)
    pvb.draw(h100_doc, pro_doc, tmp_path)

    # Figure 1: concise 2-panel H100 official-af3 (no Panel c, no floating callouts, no footnotes)
    assert len(captured[pvb.STEM_H100]["axes"]) == 2
    ax_time, ax_mem = captured[pvb.STEM_H100]["axes"]
    expected_h100_xticks = ["30GD\n(N=2,248)", "10FD\n(N=3,802)", "8VB4\n(N=8,256)"]
    assert ax_time["xticks"] == expected_h100_xticks
    assert ax_mem["xticks"] == expected_h100_xticks
    assert ax_time["bars"][0] == pytest.approx(
        [h100_agg["2k_30gd"]["cold_s"]["median"], h100_agg["4k_10fd"]["cold_s"]["median"]], abs=1e-9
    )
    time_txt = "\n".join(ax_time["texts"])
    for expected in ("398 s", "1,290 s", "OOM"):
        assert expected in time_txt
    assert "3.24×" not in time_txt

    assert ax_mem["bars"][0] == pytest.approx(
        [
            h100_agg["2k_30gd"]["xla_peak_in_use_gib"]["median"],
            h100_agg["4k_10fd"]["xla_peak_in_use_gib"]["median"],
        ],
        abs=1e-9,
    )
    assert [80.0, 80.0] in ax_mem["hlines"]
    mem_txt = "\n".join(ax_mem["texts"])
    for expected in ("18.0 GiB", "44.3 GiB", "80 GB cap", "OOM"):
        assert expected in mem_txt

    # Figure 2: concise length ceiling matrix with 1-line 2k..32k x-ticks and no footnotes
    (ax_ceil,) = captured[pvb.STEM_CEILINGS]["axes"]
    assert ax_ceil["xticks"] == ["2k", "4k", "8k", "12k", "16k", "20k", "24k", "28k", "32k"]
    ceil_txt = "\n".join(ax_ceil["texts"])
    assert ceil_txt.count("[3,802, 8,256)") == 4
    assert ceil_txt.count("[2,248, 3,802)") == 2
    for expected in ("FIT (3/3)\n18.0 GiB", "FIT (3/3)\n44.3 GiB", "OOM (3/3)\nXLA", "OOM (5/5)\n93.5 GiB", "OOM (5/5)\n89.7 GiB"):
        assert expected in ceil_txt

    # Figure 3: concise 2-panel RTX PRO 6000 tradeoff (no floating callout boxes, no footnotes)
    ax_p_time, ax_p_bond = captured[pvb.STEM_TRADEOFF]["axes"]
    assert ax_p_time["xticks"] == ["2k (2,248)", "4k (3,802)"]
    assert ax_p_bond["xticks"] == ["2k (2,248)", "4k (3,802)"]

    plotted_cold = [vals[0] for vals in ax_p_time["bars"]]
    expected_cold = [
        pro_agg[(t, spec["key"])]["cold_s"]["median"]
        for t in ("2k_30gd", "4k_10fd")
        for spec in pvb.PRO6000_MODELS
        if pro_agg[(t, spec["key"])]["status"] == "fit"
    ]
    assert plotted_cold == pytest.approx(expected_cold, abs=1e-9)
    p_time_txt = "\n".join(ax_p_time["texts"])
    for expected in ("265", "344", "96", "297", "66", "817", "306", "217", "OOM"):
        assert expected in p_time_txt
    assert "as fast" not in p_time_txt

    plotted_bonds = [vals[0] for vals in ax_p_bond["bars"]]
    expected_bonds = [
        pro_agg[(t, spec["key"])]["bond_outliers_top"]["median"]
        for t in ("2k_30gd", "4k_10fd")
        for spec in pvb.PRO6000_MODELS
        if pro_agg[(t, spec["key"])]["status"] == "fit"
    ]
    assert plotted_bonds == pytest.approx(expected_bonds, abs=1e-9)
    p_bond_txt = "\n".join(ax_p_bond["texts"])
    for expected in ("0", "4", "168", "23", "50", "1", "802", "403", "OOM"):
        assert expected in p_bond_txt
    assert "breakdown" not in p_bond_txt


def test_script_recomputes_all_values_when_inputs_are_perturbed(tmp_path: Path, monkeypatch) -> None:
    h100_doc = copy.deepcopy(pvb.load_json(H100_JSON))
    pro_doc = copy.deepcopy(pvb.load_json(PRO6000_JSON))

    for row in h100_doc["rows"]:
        if row["target"] == "2k_30gd":
            row["cold_s"] = 250.0
            row["xla_peak_in_use_gib"] = 21.5
        elif row["target"] == "4k_10fd":
            row["cold_s"] = 1000.0
            row["xla_peak_in_use_gib"] = 51.3
        elif row["target"] == "8k_8vb4":
            row["tokens"] = 8400

    for row in pro_doc["rows"]:
        key = (row["target"], row["model"], str(row["precision"]))
        if key == ("2k_30gd", "boltz2", "bf16-mixed"):
            row["cold_s"] = 500.0
        elif key == ("2k_30gd", "bioir_boltz2", "bf16-mixed"):
            row["cold_s"] = 111.0
            row["bond_outliers_top"] = 222
        elif key == ("4k_10fd", "bioir_boltz2", "bf16-mixed"):
            row["bond_outliers_top"] = 911

    p_h100 = tmp_path / "h100_perturbed.json"
    p_pro = tmp_path / "pro_perturbed.json"
    p_h100.write_text(json.dumps(h100_doc), encoding="utf-8")
    p_pro.write_text(json.dumps(pro_doc), encoding="utf-8")

    captured: dict[str, str] = {}
    captured_xticks: dict[str, list[str]] = {}
    orig_save = pvb.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        parts = [t.get_text() for t in fig.texts]
        ticks: list[str] = []
        for ax in fig.axes:
            parts.extend(t.get_text() for t in ax.texts)
            ticks.extend(t.get_text() for t in ax.get_xticklabels())
        captured[stem] = "\n".join(parts)
        captured_xticks[stem] = ticks
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvb.fs, "save", _spy_save)
    rc = pvb.main(["--h100-data", str(p_h100), "--pro6000-data", str(p_pro), "--out-dir", str(tmp_path / "out")])
    assert rc == 0

    assert "250 s" in captured[pvb.STEM_H100]
    assert "1,000 s" in captured[pvb.STEM_H100]
    assert "21.5 GiB" in captured[pvb.STEM_H100]
    assert "51.3 GiB" in captured[pvb.STEM_H100]
    assert "8VB4\n(N=8,400)" in captured_xticks[pvb.STEM_H100]
    assert "398 s" not in captured[pvb.STEM_H100]

    assert "[3,802, 8,400)" in captured[pvb.STEM_CEILINGS]

    assert "500" in captured[pvb.STEM_TRADEOFF]
    assert "111" in captured[pvb.STEM_TRADEOFF]
    assert "222" in captured[pvb.STEM_TRADEOFF]
    assert "911" in captured[pvb.STEM_TRADEOFF]
    assert "802" not in captured[pvb.STEM_TRADEOFF]


def test_script_has_no_hardcoded_vault_paths_or_raw_hex_colors() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    for forbidden in ("report-note", "streamfold-note", "/Users/", "#F8F8F8", "#F2F2F2", "#F3F3F3", "fs.footnote("):
        assert forbidden not in src, f"forbidden literal {forbidden!r} in {SCRIPT_PATH}"
