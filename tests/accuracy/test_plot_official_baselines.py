"""Tests for ``benchmarks/figures/plot_official_baselines.py`` and audited 5-model JSON."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import benchmarks.figures.plot_official_baselines as pb

REPO = Path(__file__).resolve().parents[2]
AUDITED_JSON = REPO / "benchmarks" / "result-data" / "official_baselines_pro6000.json"


def test_plot_official_baselines_writes_five_png_and_header_free_pdf(tmp_path, capsys):
    doc = pb.load_data(AUDITED_JSON)
    assert len(doc["rows"]) == 95
    keys = {(r["target"], r["model"], str(r["precision"]), int(r["seed"])) for r in doc["rows"]}
    assert len(keys) == 95
    batch_counts: dict[str, int] = {}
    for row in doc["rows"]:
        sb = row["source_batch"]
        batch_counts[sb] = batch_counts.get(sb, 0) + 1
        if row["status"] == "not_run":
            assert row["cold_s"] is None
            assert row["tm_score"] is None
    assert batch_counts == {"s5_d8064ee": 35, "s5_f5c1d1c": 20, "9real_v2_s1": 35, "not_run": 5}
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
        "n=5/5",
        "0.9914",
        "0.8185",
        "0.6912",
        "0.6928",
        "0.7741",
        "0.6927",
        "0.7065",
        "0.7897",
        "17.98",
        "44.26",
        "53.31",
        "30.78",
        "51.96",
        "28.89",
        "264.6",
        "817.0",
        "344.2",
        "95.8",
        "306.4",
        "297.1",
        "65.6",
        "217.1",
        "bond=168",
        "bond=802",
        "bond=403",
        "3.59x",
        "4.53x",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"

    pdftotext = shutil.which("pdftotext")
    for stem in pb.STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 8_000, f"missing or tiny {pdf}"
        if pdftotext:
            txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert pb.TITLES[stem] not in txt, f"header leaked into {pdf}"
            assert "95.0 GiB usable" not in txt, f"subtitle leaked into {pdf}"
            assert "Never ratio XLA" not in txt, f"footnote leaked into {pdf}"


def test_plot_official_baselines_computes_ratios_and_brackets_from_data(tmp_path, capsys, monkeypatch):
    doc = copy.deepcopy(pb.load_data(AUDITED_JSON))
    for key, fit_tok, oom_tok in (("af3", 2500, 4500), ("bioir_boltz2", 2600, 4600), ("bioir_openfold3", 2700, 4700)):
        doc["ceilings"][key]["largest_fit_tokens"] = fit_tok
        doc["ceilings"][key]["smallest_oom_tokens"] = oom_tok
        doc["ceilings"][key]["bracket"] = f"[{fit_tok}, {oom_tok})"

    # Perturb all 5 seeds so n=5 medians genuinely move.
    for row in doc["rows"]:
        key = (row["target"], row["model"], str(row["precision"]))
        if key == ("2k_30gd", "boltz2", "bf16-mixed"):
            row["cold_s"] = 490.0
        elif key == ("2k_30gd", "bioir_boltz2", "bf16-mixed"):
            row["cold_s"] = 100.0
            row["bond_outliers_top"] = 333
        elif key == ("2k_30gd", "openfold3", "32-true"):
            row["cold_s"] = 550.0
        elif key == ("2k_30gd", "bioir_openfold3", "bf16-mixed"):
            row["cold_s"] = 100.0
        elif key == ("4k_10fd", "bioir_boltz2", "bf16-mixed"):
            row["cold_s"] = 400.0
            row["bond_outliers_top"] = 999

    perturbed_json = tmp_path / "perturbed.json"
    perturbed_json.write_text(json.dumps(doc), encoding="utf-8")

    captured_texts: dict[str, list[str]] = {}
    orig_save = pb.fs.save

    def _spy_save(fig, out_dir, stem):
        texts = [t.get_text() for t in fig.texts]
        for ax in fig.axes:
            texts.extend(t.get_text() for t in ax.texts)
        captured_texts[stem] = texts
        return orig_save(fig, out_dir, stem)

    monkeypatch.setattr(pb.fs, "save", _spy_save)

    out_dir = tmp_path / "figs"
    rc = pb.main(["--data", str(perturbed_json), "--out-dir", str(out_dir)])
    assert rc == 0

    stdout = capsys.readouterr().out
    assert "4.90x" in stdout
    assert "5.50x" in stdout
    assert "bond=333" in stdout

    ceiling_texts = "\n".join(captured_texts["fig-official-baselines-ceilings"])
    assert "[2,500, 4,500)" in ceiling_texts
    assert "[2,600, 4,600)" in ceiling_texts
    assert "[2,700, 4,700)" in ceiling_texts
    assert "[3,802, 8,256)" not in ceiling_texts

    time_texts = "\n".join(captured_texts["fig-official-baselines-time"])
    assert "2.17x to 4.00x across fitting models" in time_texts

    acc_texts = "\n".join(captured_texts["fig-official-baselines-accuracy"])
    assert "333" in acc_texts
    assert "50 to 999 CCP4 bond outliers" in acc_texts

    pareto_texts = "\n".join(captured_texts["fig-official-baselines-pareto"])
    assert "4.90×" in pareto_texts
    assert "5.50× (BF16/FP32)" in pareto_texts
    assert "5.50x (BF16 vs. 32-true)" in pareto_texts
    assert "4.90x" in pareto_texts
    assert "3.59×" not in pareto_texts
    assert "4.53×" not in pareto_texts
