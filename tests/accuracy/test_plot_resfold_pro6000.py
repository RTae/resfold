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
    assert len(rf_doc["rows"]) == 325
    assert len({r["record_path"] for r in rf_doc["rows"]}) == 325
    s2_s5 = [r for r in rf_doc["rows"] if r["suite"] == "stagea2_s5"]
    assert len(s2_s5) == 33
    assert all(r["status"] == "fit" and r["geometry_status"] == "ok" and r["tm_score"] is not None for r in s2_s5)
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
        "8k_8vb4",
        "n4592_8fef",
        "resfold_mxfp8_head_mixed",
        "resfold_int4_head_mixed",
        "resfold_int4_u2_only",
        "status=oom (0/5)",
        "status=oom (0/1)",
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
            assert "RTX PRO 6000" not in txt, f"subtitle leaked into {pdf}"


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
            elif row["arm"] == "resfold_int4_int4":
                row["diffusion_comm_wait_s"] = 42.5
        elif row["suite"] == "stagea1_s1" and row["model"] == "af3" and row["target"] == "4k_10fd":
            if row["arm"] == "resfold_mxfp8_int4":
                row["cold_s"] = 650.0
        elif row["suite"] == "stagea2_8k" and row["model"] == "boltz2" and row["target"] == "8k_8vb4":
            if row["arm"] == "resfold_int4_u2_only":
                row["cold_s"] = 2111.0
                row["peak_allocated_gib"] = 29.5
        elif row["suite"] == "stagea2_s5" and row["model"] == "af3" and row["target"] == "8k_8vb4":
            if row["arm"] == "resfold_int4_u2_only":
                row["tm_score"] = 0.4321
                if row["seed"] == 1:
                    row["trunk_peak_allocated_gib"] = 22.22
                    row["diffusion_peak_allocated_gib"] = 21.11
                    row["peak_allocated_gib"] = 22.22
                    row["trunk_s"] = 7777.7
                    row["diffusion_s"] = 8888.8
                    row["cold_s"] = 9999.9
                    row["trunk_comm_h2d_gib"] = 45056.0
                    row["comm_d2h_gib"] = 0.0
                    row["trunk_comm_wait_s"] = 555.5
                    row["diffusion_comm_h2d_gib"] = 66.6
                    row["diffusion_comm_wait_s"] = 77.7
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

    captured_texts: dict[str, list[str]] = {}
    captured_fig_texts: dict[str, list[str]] = {}
    captured_fig_legend_counts: dict[str, int] = {}
    captured_ax_text_weights: dict[str, list[tuple[str, str]]] = {}
    captured_xs: dict[str, list[float]] = {}
    orig_save = pr.fs.save

    def _spy(fig, out_dir, stem):
        fig_txts = [t.get_text() for t in fig.texts]
        captured_fig_texts[stem] = fig_txts
        captured_fig_legend_counts[stem] = len(fig.legends)
        texts = list(fig_txts)
        ax_weights: list[tuple[str, str]] = []
        for leg in fig.legends:
            texts.extend(t.get_text() for t in leg.get_texts())
        xs: list[float] = []
        for ax in fig.axes:
            for t in ax.texts:
                txt = t.get_text()
                texts.append(txt)
                ax_weights.append((txt, str(t.get_fontweight())))
            texts.extend(t.get_text() for t in ax.get_xticklabels())
            texts.extend(t.get_text() for t in ax.get_yticklabels())
            for col in ax.collections:
                offs = col.get_offsets()
                if len(offs):
                    xs.extend(float(pt[0]) for pt in offs)
            for line in ax.lines:
                xs.extend(float(v) for v in line.get_xdata())
        captured_texts[stem] = texts
        captured_ax_text_weights[stem] = ax_weights
        captured_xs[stem] = xs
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
    stdout = capsys.readouterr().out

    # Every figure has only title + subtitle in fig.texts (no bottom explanatory footers) and drops 2k/4k/8k labels.
    for stem in pr.STEMS:
        assert len(captured_fig_texts[stem]) == 2, f"unexpected footer text in {stem}: {captured_fig_texts[stem]}"
        joined = "\n".join(captured_texts[stem])
        assert "2k" not in joined and "4k" not in joined and "8k" not in joined, f"unexpected 2k/4k/8k label in {stem}: {joined}"
        assert "n=5" not in joined and "n=25" not in joined, f"unexpected n= label in {stem}: {joined}"
        assert "u2_max" not in joined and "INT4 + 2-bit" not in joined, f"legacy 2-bit label in {stem}: {joined}"
        assert "head-mixed" not in joined, f"unrun-at-8k head-mixed bar leaked into {stem}: {joined}"
        assert "ResFold" not in joined, f"inconsistent ResFold label in {stem}: {joined}"
        assert "shaded band" not in joined, f"unexpected shaded band legend in {stem}: {joined}"
    for stem in (
        "fig-resfold-pro6000-e2e-memory",
        "fig-resfold-pro6000-e2e-time",
        "fig-resfold-pro6000-accuracy-internal-af3",
        "fig-resfold-pro6000-accuracy-internal-boltz2",
    ):
        assert "Our (INT4 + UINT2)" in "\n".join(captured_texts[stem]), f"missing Our (INT4 + UINT2) label in {stem}"
    assert captured_fig_legend_counts["fig-resfold-pro6000-accuracy-internal-af3"] == 0
    assert captured_fig_legend_counts["fig-resfold-pro6000-accuracy-internal-boltz2"] == 0
    for stem in (
        "fig-resfold-pro6000-memory-diffusion",
        "fig-resfold-pro6000-e2e-time",
        "fig-resfold-pro6000-accuracy-internal-af3",
        "fig-resfold-pro6000-accuracy-internal-boltz2",
    ):
        assert "INT4 + UINT2" in "\n".join(captured_texts[stem]), f"missing INT4 + UINT2 label in {stem}"
    assert "30GD\n(N=2,248)" in captured_texts["fig-resfold-pro6000-e2e-time"]
    assert "10FD\n(N=3,802)" in captured_texts["fig-resfold-pro6000-e2e-time"]
    assert "8VB4\n(N=8,256)" in captured_texts["fig-resfold-pro6000-e2e-time"]
    assert "8VB4\n(N=8,256)" in captured_texts["fig-resfold-pro6000-e2e-memory"]
    assert "(c) 8VB4 (N=8,256)" in captured_texts["fig-resfold-pro6000-accuracy-internal-af3"]
    assert "(c) 8VB4 (N=8,256)" in captured_texts["fig-resfold-pro6000-accuracy-internal-boltz2"]
    assert "8QK8 (N=495)" in captured_texts["fig-resfold-pro6000-accuracy-external"]

    assert "10.00" in captured_texts["fig-resfold-pro6000-memory-diffusion"]
    assert "30.00" in captured_texts["fig-resfold-pro6000-memory-diffusion"]
    assert "22.22" in captured_texts["fig-resfold-pro6000-memory-trunk"]
    assert "21.11" in captured_texts["fig-resfold-pro6000-memory-diffusion"]
    assert "22.2" in captured_texts["fig-resfold-pro6000-e2e-memory"]
    assert "150.0" in captured_texts["fig-resfold-pro6000-time-diffusion"]
    assert "600.0" in captured_texts["fig-resfold-pro6000-time-diffusion"]
    assert "650" in captured_texts["fig-resfold-pro6000-e2e-time"]
    assert "2111" in captured_texts["fig-resfold-pro6000-e2e-time"]
    assert "29.5" in captured_texts["fig-resfold-pro6000-e2e-memory"]
    assert "3.0" in captured_texts["fig-resfold-pro6000-pcie-trunk"]
    assert "12.0" in captured_texts["fig-resfold-pro6000-pcie-trunk"]
    assert "42.5" in captured_texts["fig-resfold-pro6000-pcie-diffusion"]
    # Dual-GPU stagea2_s5 timing and PCIe sentinels must never leak into runtime or PCIe figures.
    for stem in (
        "fig-resfold-pro6000-time-trunk",
        "fig-resfold-pro6000-time-diffusion",
        "fig-resfold-pro6000-e2e-time",
        "fig-resfold-pro6000-pcie-trunk",
        "fig-resfold-pro6000-pcie-diffusion",
    ):
        joined = "\n".join(captured_texts[stem])
        for leaked in ("7777.7", "8888.8", "10000", "9999.9", "44.0", "555.5", "66.6", "77.7"):
            assert leaked not in joined, f"dual-GPU sentinel {leaked!r} leaked into {stem}"
    # Winner bolding follows displayed bar labels (tied 192.3 bars share bolding; non-winning 621.2 stays normal).
    assert ("609.6", "bold") in captured_ax_text_weights["fig-resfold-pro6000-time-trunk"]
    assert ("621.2", "normal") in captured_ax_text_weights["fig-resfold-pro6000-time-trunk"]
    diff_192_weights = [w for txt, w in captured_ax_text_weights["fig-resfold-pro6000-time-diffusion"] if txt == "192.3"]
    assert diff_192_weights == ["bold", "bold"], f"tied 192.3 bars should share winner bolding: {diff_192_weights}"
    # Exact OOM badge counts distinguish 5-seed OOM at 10FD from 1-seed OOM at 8VB4.
    assert captured_texts["fig-resfold-pro6000-e2e-memory"].count("OOM (5/5)") == 1
    assert captured_texts["fig-resfold-pro6000-e2e-memory"].count("OOM") == 3
    assert captured_texts["fig-resfold-pro6000-e2e-time"].count("OOM (5/5)") == 1
    assert captured_texts["fig-resfold-pro6000-e2e-time"].count("OOM") == 3
    assert captured_texts["fig-resfold-pro6000-accuracy-internal-af3"].count("OOM (5/5)") == 0
    assert captured_texts["fig-resfold-pro6000-accuracy-internal-af3"].count("OOM") == 6
    assert captured_texts["fig-resfold-pro6000-accuracy-internal-boltz2"].count("OOM (5/5)") == 6
    assert captured_texts["fig-resfold-pro6000-accuracy-internal-boltz2"].count("OOM") == 12
    # 5-seed union for stagea2_s5 AF3 8k_8vb4 INT4 + UINT2 plots its perturbed TM-score median.
    af3_int_xs = captured_xs["fig-resfold-pro6000-accuracy-internal-af3"]
    assert any(abs(v - 0.4321) < 1e-6 for v in af3_int_xs), "perturbed AF3 8k INT4+UINT2 TM not plotted"
    assert "NVIDIA BioNeMo Boltz-2" in "\n".join(captured_texts["fig-resfold-pro6000-e2e-memory"])
    assert "NVIDIA BioNeMo Boltz-2" in "\n".join(captured_texts["fig-resfold-pro6000-e2e-time"])
    assert "NVIDIA BioNeMo Boltz-2" in "\n".join(captured_texts["fig-resfold-pro6000-accuracy-internal-boltz2"])
    ext_txt = "\n".join(captured_texts["fig-resfold-pro6000-accuracy-external"])
    assert "DockQ 0.77" in ext_txt
    ext_xs = captured_xs["fig-resfold-pro6000-accuracy-external"]
    assert any(abs(v - 0.85) < 1e-6 for v in ext_xs), "perturbed AF3 INT4+INT4 TM not plotted"
    assert any(abs(v - 0.9123) < 1e-6 for v in ext_xs), "perturbed 8UXT AF3 ref not plotted"
    assert any(abs(v - 0.91) < 1e-6 for v in ext_xs), "perturbed 8FEF CASP15 ref not plotted"
    assert "0.9123" in stdout and "CASP15_top(tm~0.91" in stdout
