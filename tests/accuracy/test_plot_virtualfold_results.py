"""Real-matplotlib tests for VirtualFold's seven concise audited H100 figures."""

from __future__ import annotations

import copy
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib.colors as mcolors
import pytest
from matplotlib.container import ErrorbarContainer

import benchmarks.figures.plot_virtualfold_results as plot_mod

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "benchmarks" / "result-data"
COMMITTED_JSON = DATA_DIR / "virtualfold_h100_proofs.json"
SCRIPT_PATH = REPO / "benchmarks" / "figures" / "plot_virtualfold_results.py"


def _load_committed() -> dict:
    return json.loads(COMMITTED_JSON.read_text(encoding="utf-8"))


def test_data_file_exact_values_and_provenance() -> None:
    assert COMMITTED_JSON.is_file(), f"missing audited data file: {COMMITTED_JSON}"
    doc = _load_committed()

    runs = doc["e2e_h100"]["runs"]
    assert [r["run_id"] for r in runs] == [
        "4k_10fd_af3",
        "4k_10fd_boltz2",
        "8k_8vb4_af3",
        "8k_8vb4_boltz2",
        "16k_8wht_af3",
    ]
    for r in runs[:4]:
        assert r["provenance_tag"] == "[M]"
        assert r["pure_cs"] is True
        assert r["hostname"] == "fuse2"
        assert r["pci_bus_id"].endswith("D8:00.0")
        assert r["is_card_of_record"] is False
    r16 = runs[4]
    assert r16["provenance_tag"] == "[M-Bfly]"
    assert r16["pure_cs"] is False
    assert r16["hostname"] == "fuse1"
    assert r16["pci_bus_id"].endswith("27:00.0")
    assert r16["is_card_of_record"] is True

    ooc = doc["ooc_pcie_16k_m2"]
    assert ooc["trials"] == 1
    assert ooc["ring_window_ooc"]["active_pinned_bytes_after"] == 0
    assert ooc["dense_ooc"]["active_pinned_bytes_after"] == 0
    assert ooc["ring_window_ooc"]["hardware_h2d_gib"] + ooc["ring_window_ooc"]["hardware_d2h_gib"] == pytest.approx(
        ooc["ring_window_ooc"]["hardware_total_pcie_gib"]
    )
    assert ooc["dense_ooc"]["hardware_h2d_gib"] + ooc["dense_ooc"]["hardware_d2h_gib"] == pytest.approx(
        ooc["dense_ooc"]["hardware_total_pcie_gib"]
    )

    p1 = doc["host_l_orb_overlap"]
    assert p1["persistent_l_orb_memory"]["active_pinned_bytes_after"] == 0
    assert [m["model"] for m in p1["models"]] == ["af3", "boltz2"]
    for m in p1["models"]:
        assert m["parity"]["bit_exact"] is True
        assert m["parity"]["max_abs"] == 0.0
        assert m["determinism_matches"] == m["determinism_iters"] == 10


def test_render_writes_three_concise_png_and_header_free_pdf(tmp_path: Path, capsys, monkeypatch) -> None:
    header_gids: dict[str, list[tuple[str, str | None]]] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        header_gids[stem] = [(t.get_text(), t.get_gid()) for t in fig.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)

    rc = plot_mod.main(["--data", str(COMMITTED_JSON), "--out-dir", str(tmp_path)])
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        f"[{plot_mod.STEM_E2E}]",
        "alloc=28.08 (28.1) GiB",
        "alloc=24.07 (24.1) GiB",
        "alloc=22.65 (22.6) GiB",
        "alloc=17.75 (17.7) GiB",
        "alloc=30.47 (30.5) GiB",
        "wall=680.1 s (11.3m",
        "wall=671.7 s (11.2m",
        "wall=1482.7 s (24.7m",
        "wall=1518.7 s (25.3m",
        "wall=7441.4 s (124.0m",
        f"[{plot_mod.STEM_OOC}]",
        "Ring=288.0 (H2D=160.0, D2H=128.0)",
        "Dense=448.0 (H2D=320.0, D2H=128.0)",
        "1.56x less",
        "Ring=96.0 vs Dense=128.0",
        "Ring=31.04 vs Dense=38.03",
        "Ring=7.59 vs Dense=9.19 -> 1.21x as fast",
        f"[{plot_mod.STEM_HOSTSTACK}]",
        "GPU-Res=7.7666 GiB vs HostStack=0.6482 GiB (-91.7%",
        "GPU-Res=649.60 (650) ms vs HostStack=658.27 (658) ms (+8.67 ms, +1.3%)",
        "GPU-Res=788.32 (788) ms vs HostStack=795.15 (795) ms (+6.82 ms, +0.9%)",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"

    pdftotext = shutil.which("pdftotext")
    for stem in plot_mod.STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 8_000, f"missing or tiny {pdf}"

        # Concise figures have strictly title + 1-line subtitle in fig.texts (no footnotes).
        assert len(header_gids[stem]) == 2, f"unexpected footnote in {stem}: {header_gids[stem]}"
        assert all(gid == plot_mod.fs._HEADER_GID for _, gid in header_gids[stem])
        joined_hdr = "\n".join(txt for txt, _ in header_gids[stem])
        assert "Pure-CS" not in joined_hdr
        assert "AUDIT_P1" not in joined_hdr

        if pdftotext:
            pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert plot_mod.TITLES[stem] not in pdf_txt, f"header title leaked into {pdf}"
            assert "H100 80 GB" not in pdf_txt, f"subtitle leaked into {pdf}"


def test_plotted_artists_match_committed_json_exactly(tmp_path: Path, monkeypatch) -> None:
    doc = _load_committed()
    captured: dict[str, dict[str, object]] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        axes_info = []
        for ax in fig.axes:
            bars = [[p.get_height() for p in c.patches] for c in ax.containers if hasattr(c, "patches")]
            texts = [t.get_text() for t in ax.texts if t.get_text()]
            boxed_texts = [t.get_text() for t in ax.texts if t.get_text() and t.get_bbox_patch() is not None]
            xticks = [t.get_text() for t in ax.get_xticklabels()]
            hlines = [list(line.get_ydata()) for line in ax.lines]
            axes_info.append(
                {"bars": bars, "texts": texts, "boxed_texts": boxed_texts, "xticks": xticks, "hlines": hlines}
            )
        captured[stem] = {
            "axes": axes_info,
            "fig_texts": [t.get_text() for t in fig.texts],
        }
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_all(COMMITTED_JSON, tmp_path)

    # Figure 1: E2E H100 (allocated-only Panel a, concise minutes Panel b)
    e2e_runs = doc["e2e_h100"]["runs"]
    e2e_ax0, e2e_ax1 = captured[plot_mod.STEM_E2E]["axes"]
    assert len(e2e_ax0["bars"]) == 1, "Panel (a) should show allocated peak bars only"
    assert e2e_ax0["bars"][0] == pytest.approx([r["peak_allocated_gib"] for r in e2e_runs], abs=1e-9)
    assert [80.0, 80.0] in e2e_ax0["hlines"]
    assert e2e_ax0["xticks"] == ["4k\nAF3", "4k\nB2", "8k\nAF3", "8k\nB2", "16k\nAF3"]
    assert e2e_ax1["xticks"] == ["4k\nAF3", "4k\nB2", "8k\nAF3", "8k\nB2", "16k\nAF3"]
    for lbl in ("28.1", "24.1", "22.6", "17.7", "30.5", "80 GB HBM"):
        assert lbl in e2e_ax0["texts"]
    assert len(e2e_ax1["bars"]) == 3
    assert e2e_ax1["bars"][0] == pytest.approx([r["trunk_s"] / 60.0 for r in e2e_runs], abs=1e-9)
    assert e2e_ax1["bars"][1] == pytest.approx([r["diffusion_s"] / 60.0 for r in e2e_runs], abs=1e-9)
    assert e2e_ax1["bars"][2] == pytest.approx([r["confidence_s"] / 60.0 for r in e2e_runs], abs=1e-9)
    assert e2e_ax1["texts"] == ["11.3m", "11.2m", "24.7m", "25.3m", "124.0m"]

    # Figure 2: OOC PCIe proof
    ooc = doc["ooc_pcie_16k_m2"]
    ring = ooc["ring_window_ooc"]
    dense = ooc["dense_ooc"]
    ooc_ax0, ooc_ax1, ooc_ax2 = captured[plot_mod.STEM_OOC]["axes"]
    assert ooc_ax0["bars"][0] == pytest.approx([ring["hardware_h2d_gib"], dense["hardware_h2d_gib"]], abs=1e-9)
    assert ooc_ax0["bars"][1] == pytest.approx([ring["hardware_d2h_gib"], dense["hardware_d2h_gib"]], abs=1e-9)
    assert "1.56× less" in ooc_ax0["texts"]
    assert ooc_ax1["bars"][0] == pytest.approx([ring["peak_pinned_host_gib"], ring["peak_gpu_alloc_gib"]], abs=1e-9)
    assert ooc_ax1["bars"][1] == pytest.approx([dense["peak_pinned_host_gib"], dense["peak_gpu_alloc_gib"]], abs=1e-9)
    for lbl in ("96", "128", "31.0", "38.0", "1.33× less", "1.23× less"):
        assert lbl in ooc_ax1["texts"]
    assert ooc_ax2["bars"][0] == pytest.approx([ring["wall_s"], dense["wall_s"]], abs=1e-9)
    for lbl in ("7.59 s", "9.19 s", "1.21× as fast"):
        assert lbl in ooc_ax2["texts"]

    # Figure 3: HostStack L_orb overlap (no floating text boxes)
    p1 = doc["host_l_orb_overlap"]
    mem = p1["persistent_l_orb_memory"]
    m_af3, m_b2 = p1["models"]
    hs_ax0, hs_ax1 = captured[plot_mod.STEM_HOSTSTACK]["axes"]
    assert hs_ax0["boxed_texts"] == [], f"unexpected floating text box in Panel (a): {hs_ax0['boxed_texts']}"
    assert hs_ax1["boxed_texts"] == [], f"unexpected floating text box in Panel (b): {hs_ax1['boxed_texts']}"
    assert hs_ax0["bars"][0] == pytest.approx([mem["logical_l_orb_gib"], mem["gpu_slice_buffers_gib"]], abs=1e-9)
    assert hs_ax0["texts"] == ["7.77 GiB", "0.65 GiB", "-91.7%"]
    assert hs_ax1["bars"][0] == pytest.approx(
        [m_af3["step_timing_gpu_res"]["median_ms"], m_b2["step_timing_gpu_res"]["median_ms"]], abs=1e-9
    )
    assert hs_ax1["bars"][1] == pytest.approx(
        [m_af3["step_timing_host_stack"]["median_ms"], m_b2["step_timing_host_stack"]["median_ms"]], abs=1e-9
    )
    assert hs_ax1["texts"] == ["650", "658", "+1.3%", "788", "795", "+0.9%"]


def test_script_recomputes_all_numbers_from_json_without_hardcoding(tmp_path: Path, monkeypatch) -> None:
    doc = copy.deepcopy(_load_committed())

    doc["hardware_summary"]["gpu_vram_ceiling_gib"] = 96.0
    for idx, run in enumerate(doc["e2e_h100"]["runs"]):
        run["peak_allocated_gib"] = 11.1 + idx
        run["trunk_s"] = 120.0
        run["diffusion_s"] = 180.0
        run["confidence_s"] = 60.0
        run["wall_s"] = 360.0

    ooc = doc["ooc_pcie_16k_m2"]
    ooc["trials"] = 3
    ooc["ring_window_ooc"]["hardware_h2d_gib"] = 100.0
    ooc["ring_window_ooc"]["hardware_d2h_gib"] = 50.0
    ooc["ring_window_ooc"]["hardware_total_pcie_gib"] = 150.0
    ooc["ring_window_ooc"]["peak_pinned_host_gib"] = 40.0
    ooc["ring_window_ooc"]["peak_gpu_alloc_gib"] = 15.0
    ooc["ring_window_ooc"]["wall_s"] = 4.0
    ooc["dense_ooc"]["hardware_h2d_gib"] = 200.0
    ooc["dense_ooc"]["hardware_d2h_gib"] = 100.0
    ooc["dense_ooc"]["hardware_total_pcie_gib"] = 300.0
    ooc["dense_ooc"]["peak_pinned_host_gib"] = 80.0
    ooc["dense_ooc"]["peak_gpu_alloc_gib"] = 30.0
    ooc["dense_ooc"]["wall_s"] = 8.0

    p1 = doc["host_l_orb_overlap"]
    p1["repeats"] = 7
    p1["persistent_l_orb_memory"]["logical_l_orb_gib"] = 10.0
    p1["persistent_l_orb_memory"]["gpu_slice_buffers_gib"] = 2.0
    for m in p1["models"]:
        m["step_timing_gpu_res"] = {"median_ms": 500.0, "min_ms": 495.0, "max_ms": 505.0, "spread_ms": 10.0, "repeats": 7}
        m["step_timing_host_stack"] = {"median_ms": 510.0, "min_ms": 505.0, "max_ms": 515.0, "spread_ms": 10.0, "repeats": 7}

    perturbed_path = tmp_path / "perturbed.json"
    perturbed_path.write_text(json.dumps(doc), encoding="utf-8")

    captured: dict[str, str] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        parts = [t.get_text() for t in fig.texts]
        for ax in fig.axes:
            parts.append(ax.get_title())
            parts.extend(t.get_text() for t in ax.texts)
        captured[stem] = "\n".join(parts)
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_all(perturbed_path, tmp_path / "out")

    assert "11.1" in captured[plot_mod.STEM_E2E]
    assert "6.0m" in captured[plot_mod.STEM_E2E]
    assert "96 GB HBM" in captured[plot_mod.STEM_E2E]
    assert "28.1" not in captured[plot_mod.STEM_E2E]
    assert "124.0m" not in captured[plot_mod.STEM_E2E]

    assert "150 GiB" in captured[plot_mod.STEM_OOC]
    assert "300 GiB" in captured[plot_mod.STEM_OOC]
    assert "2.00× less" in captured[plot_mod.STEM_OOC]
    assert "2.00× as fast" in captured[plot_mod.STEM_OOC]
    assert "n = 3" in captured[plot_mod.STEM_OOC]
    assert "288 GiB" not in captured[plot_mod.STEM_OOC]
    assert "448 GiB" not in captured[plot_mod.STEM_OOC]

    assert "10.00 GiB" in captured[plot_mod.STEM_HOSTSTACK]
    assert "2.00 GiB" in captured[plot_mod.STEM_HOSTSTACK]
    assert "-80.0%" in captured[plot_mod.STEM_HOSTSTACK]
    assert "500" in captured[plot_mod.STEM_HOSTSTACK]
    assert "510" in captured[plot_mod.STEM_HOSTSTACK]
    assert "+2.0%" in captured[plot_mod.STEM_HOSTSTACK]
    assert "n = 7" in captured[plot_mod.STEM_HOSTSTACK]
    assert "7.77 GiB" not in captured[plot_mod.STEM_HOSTSTACK]
    assert "650" not in captured[plot_mod.STEM_HOSTSTACK]


def test_script_has_no_hardcoded_vault_paths() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    for forbidden in ("report-note", "streamfold-note"):
        assert forbidden not in src, f"forbidden external vault reference {forbidden!r} in {SCRIPT_PATH}"


def test_render_writes_four_new_e2e_png_and_header_free_pdf(tmp_path: Path, capsys, monkeypatch) -> None:
    header_gids: dict[str, list[tuple[str, str | None]]] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        header_gids[stem] = [(t.get_text(), t.get_gid()) for t in fig.texts]
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)

    rc = plot_mod.main(
        ["--data", str(COMMITTED_JSON), "--data-dir", str(DATA_DIR), "--out-dir", str(tmp_path)]
    )
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        f"[{plot_mod.STEM_E2E_MEMORY}] ceiling=80 GiB | Official(fuse1 n=3) vs Ours(fuse1 n=3)",
        "Official_XLA=17.98 (18.0) | Ours_alloc=5.48 (5.5)",
        "Official_XLA=44.26 (44.3) | Ours_alloc=8.47 (8.5)",
        "Official_XLA=OOM | Ours_alloc=22.14 (22.1)",
        "Official_XLA=SKIP | Ours_alloc=37.35 (37.3)",
        f"[{plot_mod.STEM_E2E_SPEED}] Official AF3 (fuse1 n=3) vs. Ours (fuse1 n=3); separate jobs, no cross-job ratios",
        "2k  | Official(fuse1)=397.78 [397.49, 398.29] s | Ours(fuse1)=286.82 [279.71, 291.33] s (Trunk=153, Diff=110, Confidence=22 | share=54%/39%/8%)",
        "4k  | Official(fuse1)=1290.20 [1279.02, 1290.35] s | Ours(fuse1)=728.36 [728.19, 743.06] s (Trunk=453, Diff=227, Confidence=48 | share=62%/31%/7%)",
        "8k  | Official(fuse1)=OOM | Ours(fuse1)=1547.22 [1543.73, 1597.98] s (Trunk=526, Diff=808, Confidence=214 | share=34%/52%/14%)",
        "16k | Official(fuse1)=SKIP | Ours(fuse1)=6619.83 [6529.60, 6632.98] s (Trunk=1411, Diff=2597, Confidence=2592 | share=21%/39%/39%)",
        f"[{plot_mod.STEM_E2E_ACCURACY}]",
        "Ours 0-bond=9/9",
        "2k   | Off TM=0.990 [0.854, 0.992] lDDT=0.933 [0.919, 0.937] | Ours TM=0.991 [0.854, 0.992] lDDT=0.937 [0.921, 0.937]",
        "4k   | Off TM=0.819 [0.783, 0.828] lDDT=0.811 [0.808, 0.814] | Ours TM=0.816 [0.781, 0.817] lDDT=0.815 [0.804, 0.819]",
        "8k   | Off TM=OOM lDDT=OOM | Ours TM=0.931 [0.899, 0.934] lDDT=0.766 [0.714, 0.767]",
        "16k* | Off TM=SKIP lDDT=SKIP | Ours TM=0.273 [0.262, 0.276] lDDT=0.704 [0.624, 0.713]",
        "2k   clashes | Off=11 [9, 20] | Ours=11 [0, 19]",
        "4k   clashes | Off=81 [59, 83] | Ours=86 [57, 92]",
        "8k   clashes | Off=OOM | Ours=173 [150, 286]",
        "16k* geom    | Ours clashes=180275 (180k) | CCP4_bonds=56 | OST_bad_bonds=0",
        f"[{plot_mod.STEM_BATCHA_ACCURACY}] targets=6, n_seeds=3",
        "8QK8 (Dedup, M=3)",
        "alloc=1.98 (2.0) GiB | bonds=0",
        "8QVC (Dedup, M=2)",
        "alloc=2.87 (2.9) GiB | bonds=0",
        "8H6Q (Dedup, M=4)",
        "alloc=3.76 (3.8) GiB | bonds=0",
        "8UXT (Dense, M=1)",
        "alloc=4.38 (4.4) GiB | bonds=0",
        "9H1G (Dense, M=1)",
        "alloc=8.28 (8.3) GiB | bonds=2",
        "8FEF (Dense, M=1)",
        "alloc=16.97 (17.0) GiB | bonds=67",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"

    pdftotext = shutil.which("pdftotext")
    for stem in plot_mod.E2E_STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000, f"missing or tiny {png}"
        assert pdf.is_file() and pdf.stat().st_size > 8_000, f"missing or tiny {pdf}"

        # Strictly title + 1-line subtitle in fig.texts (no bottom footnotes).
        assert len(header_gids[stem]) == 2, f"unexpected footnote in {stem}: {header_gids[stem]}"
        assert all(gid == plot_mod.fs._HEADER_GID for _, gid in header_gids[stem])

        if pdftotext:
            pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert plot_mod.TITLES[stem] not in pdf_txt, f"header title leaked into {pdf}"
            assert "H100 80 GB" not in pdf_txt, f"subtitle leaked into {pdf}"
            assert "USalign/CCP4" not in pdf_txt, f"subtitle leaked into {pdf}"
            assert "USalign & CCP4" not in pdf_txt, f"subtitle leaked into {pdf}"
            assert "virtualfold" not in pdf_txt.lower(), f"banned 'VirtualFold' name in {pdf}"
            assert "VF " not in pdf_txt, f"banned 'VF' label in {pdf}"
            assert "CoW" not in pdf_txt, f"banned 'CoW' label in {pdf}"
            assert "4090" not in pdf_txt, f"banned '4090' label in {pdf}"
            assert "Heads" not in pdf_txt, f"banned 'Heads' label in {pdf}"
            assert "fuse2" not in pdf_txt, f"stale 'fuse2' label in {pdf}"


def test_new_e2e_plotted_artists_match_csvs_and_json_exactly(tmp_path: Path, monkeypatch) -> None:
    off = plot_mod._summarize_official(plot_mod.load_csv_rows(DATA_DIR / plot_mod.CSV_OFFICIAL_AF3))
    ours = plot_mod._summarize_vf(
        plot_mod.load_csv_rows(DATA_DIR / plot_mod.CSV_FORCE_OOC_FAST)
        + plot_mod.load_csv_rows(DATA_DIR / plot_mod.CSV_16K_OOC_FAST)
    )
    batcha = plot_mod.load_csv_rows(DATA_DIR / plot_mod.CSV_BATCHA_OOC_FAST)

    # Confirm M = 1 rows in the audited force_ooc Batch A dataset genuinely have comm_d2h_gib > 0.
    m1_rows = [r for r in batcha if plot_mod.BATCHA_STOICH_M[r["case"]] == 1]
    assert len(m1_rows) == 9
    assert all(float(r["comm_d2h_gib"]) > 0.0 for r in m1_rows)

    captured: dict[str, dict[str, object]] = {}
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        all_labels = [t.get_text() for t in fig.texts]
        fig_legends = [[t.get_text() for t in leg.get_texts()] for leg in fig.legends]
        for leg_txts in fig_legends:
            all_labels.extend(leg_txts)
        axes_info = []
        for ax in fig.axes:
            bars = [[p.get_height() for p in c.patches] for c in ax.containers if hasattr(c, "patches")]
            bar_colors = [[p.get_facecolor() for p in c.patches] for c in ax.containers if hasattr(c, "patches")]
            errorbars = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
            texts = [t.get_text() for t in ax.texts if t.get_text()]
            text_items = [
                {
                    "text": t.get_text(),
                    "y": float(t.get_position()[1]),
                    "bbox": t.get_bbox_patch(),
                }
                for t in ax.texts
                if t.get_text()
            ]
            # Catch any floating/framed callout box (borderless white mask allowed ONLY on pure-digit bar labels).
            boxed_texts = [
                item["text"]
                for item in text_items
                if item["bbox"] is not None
                and not (
                    item["text"].isdigit()
                    and item["bbox"].get_edgecolor()[3] == 0.0
                    and item["bbox"].get_facecolor() == (1.0, 1.0, 1.0, 1.0)
                )
            ]
            xticks = [t.get_text() for t in ax.get_xticklabels()]
            yticks = [float(v) for v in ax.get_yticks()]
            hlines = [list(line.get_ydata()) for line in ax.lines]
            leg_txts = [t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else []
            left_title = ax.get_title(loc="left") or ax.get_title()
            all_labels.extend([left_title, ax.get_ylabel(), *texts, *xticks, *leg_txts])
            axes_info.append(
                {
                    "bars": bars,
                    "bar_colors": bar_colors,
                    "n_errorbars": len(errorbars),
                    "texts": texts,
                    "text_items": text_items,
                    "boxed_texts": boxed_texts,
                    "xticks": xticks,
                    "yticks": yticks,
                    "hlines": hlines,
                    "yscale": ax.get_yscale(),
                    "ylabel": ax.get_ylabel(),
                    "title": left_title,
                    "legend": leg_txts,
                }
            )
        captured[stem] = {"axes": axes_info, "fig_legends": fig_legends, "all_text": "\n".join(all_labels)}
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_all(COMMITTED_JSON, tmp_path, data_dir=DATA_DIR)

    # Zero floating boxes and zero banned/stale strings across all 4 E2E figures.
    for stem in plot_mod.E2E_STEMS:
        joined_all = captured[stem]["all_text"]
        assert "virtualfold" not in joined_all.lower(), f"banned 'VirtualFold' name in {stem}: {joined_all}"
        assert "VF " not in joined_all and "VF\n" not in joined_all, f"banned 'VF' label in {stem}: {joined_all}"
        assert "Res-First" not in joined_all and "Old OOC" not in joined_all, f"dropped arm leaked into {stem}"
        assert "CoW" not in joined_all, f"banned 'CoW' jargon in {stem}: {joined_all}"
        assert "4090" not in joined_all, f"banned '4090' reference in {stem}: {joined_all}"
        assert "Heads" not in joined_all, f"banned 'Heads' label in {stem}: {joined_all}"
        assert "fuse2" not in joined_all, f"stale 'fuse2' label in {stem}: {joined_all}"
        for ax_info in captured[stem]["axes"]:
            assert ax_info["boxed_texts"] == [], f"unexpected floating text box in {stem}: {ax_info['boxed_texts']}"

    cases4 = ("2k_30gd", "4k_10fd", "8k_8vb4", "16k_8wht")
    arm = "virtualfold_bf16_force_ooc"

    # 1. fig-virtualfold-e2e-memory (Official AF3 vs Ours, fuse1 n=3; H100 80 GiB line only; zero XLA/PyTorch ratios!)
    assert len(captured[plot_mod.STEM_E2E_MEMORY]["axes"]) == 1
    mem_ax0 = captured[plot_mod.STEM_E2E_MEMORY]["axes"][0]
    assert len(mem_ax0["bars"]) == 2
    assert mem_ax0["bars"][0] == pytest.approx(
        [off["2k_30gd"]["xla_peak_in_use_gib"][0], off["4k_10fd"]["xla_peak_in_use_gib"][0]], abs=1e-6
    )
    assert mem_ax0["bars"][1] == pytest.approx(
        [ours[(arm, c)]["peak_allocated_gib"][0] for c in cases4], abs=1e-6
    )
    assert mem_ax0["legend"] == [
        "Official AF3 (XLA in-use, fuse1 n=3)",
        "Ours (PyTorch alloc, fuse1 n=3)",
    ]
    assert [80.0, 80.0] in mem_ax0["hlines"]
    assert [24.0, 24.0] not in mem_ax0["hlines"]
    assert mem_ax0["texts"].count("OOM") == 1
    assert mem_ax0["texts"].count("Skip") == 1
    assert all("×" not in t for t in mem_ax0["texts"]), f"forbidden ratio in memory figure: {mem_ax0['texts']}"
    assert "H100 80 GB (fuse1 27:00.0), AF3 (5 samples, 200 steps, n=3)." in captured[plot_mod.STEM_E2E_MEMORY]["all_text"]

    # 2. fig-virtualfold-e2e-speed (fuse1 n=3 wall time + error bars, NO cross-job ratio annotations + 100% phase share)
    assert len(captured[plot_mod.STEM_E2E_SPEED]["axes"]) == 2
    spd_ax0, spd_ax1 = captured[plot_mod.STEM_E2E_SPEED]["axes"]
    assert spd_ax0["yscale"] == "log"
    assert "log scale" in spd_ax0["ylabel"]
    assert len(spd_ax0["bars"]) == 2
    assert spd_ax0["n_errorbars"] == 6, "both Official (2) and Ours (4) must show n=3 [min, max] error bars"
    assert spd_ax0["bars"][0] == pytest.approx([off["2k_30gd"]["cold_s"][0], off["4k_10fd"]["cold_s"][0]], abs=1e-6)
    assert spd_ax0["bars"][1] == pytest.approx([ours[(arm, c)]["cold_s"][0] for c in cases4], abs=1e-6)
    assert spd_ax0["legend"] == ["Official AF3 (fuse1, n=3)", "Ours (fuse1, n=3)"]
    assert spd_ax0["texts"].count("OOM") == 1
    assert spd_ax0["texts"].count("Skip") == 1
    assert all(
        "×" not in t and "x" not in t.lower() and "as fast" not in t.lower() for t in spd_ax0["texts"]
    ), f"forbidden cross-job ratio annotation in speed panel: {spd_ax0['texts']}"
    for tok in ("398", "287", "1,290", "728", "1,547", "6,620"):
        assert tok in spd_ax0["texts"]
    assert spd_ax1["ylabel"] == "Phase time share (%)"
    assert spd_ax1["legend"] == ["Trunk", "Diffusion", "Confidence"]
    assert spd_ax1["xticks"] == ["2k", "4k", "8k", "16k"]
    assert len(spd_ax1["bars"]) == 3
    expected_t_pcts = []
    expected_d_pcts = []
    expected_c_pcts = []
    for c in cases4:
        s = ours[(arm, c)]
        t_s, d_s, c_s = s["trunk_s"][0], s["diffusion_s"][0], s["heads_s"][0]
        p_sum = t_s + d_s + c_s
        expected_t_pcts.append(100.0 * t_s / p_sum)
        expected_d_pcts.append(100.0 * d_s / p_sum)
        expected_c_pcts.append(100.0 * c_s / p_sum)
    assert spd_ax1["bars"][0] == pytest.approx(expected_t_pcts, abs=1e-6)
    assert spd_ax1["bars"][1] == pytest.approx(expected_d_pcts, abs=1e-6)
    assert spd_ax1["bars"][2] == pytest.approx(expected_c_pcts, abs=1e-6)
    assert [t + d + c for t, d, c in zip(*spd_ax1["bars"])] == pytest.approx([100.0] * 4, abs=1e-6)
    for tok in ("287 s", "728 s", "1,547 s", "6,620 s", "54%", "39%", "8%", "62%", "31%", "7%", "34%", "52%", "14%", "21%"):
        assert tok in spd_ax1["texts"]
    assert "H100 80 GB (fuse1 27:00.0, separate jobs), AF3 (5 samples, 200 steps, n=3 median [min, max])." in captured[plot_mod.STEM_E2E_SPEED]["all_text"]

    # 3. fig-virtualfold-e2e-accuracy (fuse1 n=3 Official AF3 vs Ours, BOTH with error bars across all 3 panels)
    acc_ax0, acc_ax1, acc_ax2 = captured[plot_mod.STEM_E2E_ACCURACY]["axes"]
    assert captured[plot_mod.STEM_E2E_ACCURACY]["fig_legends"] == [
        ["Official AF3 (fuse1, n=3)", "Ours (fuse1, n=3)"]
    ]
    assert acc_ax0["xticks"] == ["2k", "4k", "8k", "16k*"]
    assert acc_ax1["xticks"] == ["2k", "4k", "8k", "16k*"]
    assert len(acc_ax0["bars"]) == 2 and len(acc_ax1["bars"]) == 2 and len(acc_ax2["bars"]) == 2
    assert acc_ax0["n_errorbars"] == 6, "Panel (a) must draw [min, max] error bars for Official (2) and Ours (4)"
    assert acc_ax1["n_errorbars"] == 6, "Panel (b) must draw [min, max] error bars for Official (2) and Ours (4)"
    assert acc_ax2["n_errorbars"] == 5, "Panel (c) must draw [min, max] error bars for Official (2) and Ours (3)"
    assert acc_ax0["bars"][0] == pytest.approx([off["2k_30gd"]["tm_score"][0], off["4k_10fd"]["tm_score"][0]], abs=1e-6)
    assert acc_ax0["bars"][1] == pytest.approx([ours[(arm, c)]["tm_score"][0] for c in cases4], abs=1e-6)
    assert acc_ax1["bars"][0] == pytest.approx([off["2k_30gd"]["lddt"][0], off["4k_10fd"]["lddt"][0]], abs=1e-6)
    assert acc_ax1["bars"][1] == pytest.approx([ours[(arm, c)]["lddt"][0] for c in cases4], abs=1e-6)
    assert acc_ax0["texts"].count("OOM") == 1 and acc_ax0["texts"].count("Skip") == 1
    assert acc_ax1["texts"].count("OOM") == 1 and acc_ax1["texts"].count("Skip") == 1
    assert acc_ax2["yscale"] == "linear"
    assert acc_ax2["bars"][0] == pytest.approx(
        [off["2k_30gd"]["clashes_top"][0], off["4k_10fd"]["clashes_top"][0]], abs=1e-6
    )
    assert acc_ax2["bars"][1] == pytest.approx(
        [ours[(arm, c)]["clashes_top"][0] for c in ("2k_30gd", "4k_10fd", "8k_8vb4")],
        abs=1e-6,
    )
    assert acc_ax2["yticks"] == [0.0, 100.0, 200.0, 300.0, 400.0]
    clash_num_items = [item for item in acc_ax2["text_items"] if item["text"].isdigit()]
    assert len(clash_num_items) == 5
    for item in clash_num_items:
        assert item["y"] < 400.0, f"clash label {item['text']} sits above spine top: y={item['y']}"
        assert item["bbox"] is not None, f"missing white gridline mask on clash label {item['text']}"
        assert item["bbox"].get_facecolor() == (1.0, 1.0, 1.0, 1.0)
        assert item["bbox"].get_edgecolor()[3] == 0.0
    joined_c = "\n".join(acc_ax2["texts"])
    for tok in ("11", "81", "86", "173", "OOM", "Ours (9/9)"):
        assert tok in joined_c
    acc_all_text = captured[plot_mod.STEM_E2E_ACCURACY]["all_text"]
    assert "H100 80 GB (fuse1, n=3 median [min, max])." in acc_all_text
    assert "Official 4k: 1 bond; Ours: 0 bonds, 9/9" in acc_all_text
    assert "180k clashes, 56 CCP4 / 0 OST bonds" in acc_all_text

    # 4. fig-virtualfold-batcha-accuracy (fuse1 n=3 force_ooc_fast; M >= 2 blue_main vs M = 1 gray despite comm_d2h_gib > 0)
    ba_ax0, ba_ax1 = captured[plot_mod.STEM_BATCHA_ACCURACY]["axes"]
    assert "Dense fallback (M = 1)" in ba_ax0["texts"]
    assert "Dense Fallback (M = 1)" not in ba_ax0["texts"]
    assert ba_ax1["ylabel"] == "Peak allocated VRAM (GiB)"
    assert ba_ax1["title"] == "(b) Peak allocated VRAM and CCP4 broken bonds"
    assert ba_ax1["legend"] == ["Ours (Dedup, M ≥ 2)", "Ours (Dense fallback, M = 1)"]
    assert ba_ax0["xticks"] == [
        "8QK8\n(M=3)",
        "8QVC\n(M=2)",
        "8H6Q\n(M=4)",
        "8UXT\n(M=1)",
        "9H1G\n(M=1)",
        "8FEF\n(M=1)",
    ]
    assert ba_ax1["xticks"] == [
        "8QK8\nM=3 · 0b",
        "8QVC\nM=2 · 0b",
        "8H6Q\nM=4 · 0b",
        "8UXT\nM=1 · 0b",
        "9H1G\nM=1 · 2b",
        "8FEF\nM=1 · 67b",
    ]
    expected_vrams = [
        float(next(r["peak_allocated_gib"] for r in batcha if r["case"] == c))
        for c in ("n495_8qk8", "n944_8qvc", "n1464_8h6q", "n1596_8uxt", "n2624_9h1g", "n4592_8fef")
    ]
    assert ba_ax1["bars"][0] == pytest.approx(expected_vrams, abs=1e-6)
    blue_rgba = mcolors.to_rgba(plot_mod.fs.PALETTE["blue_main"])
    gray_rgba = mcolors.to_rgba(plot_mod.fs.PALETTE["gray"])
    assert ba_ax1["bar_colors"][0][:3] == [blue_rgba] * 3, "M >= 2 targets must render in blue_main"
    assert ba_ax1["bar_colors"][0][3:] == [gray_rgba] * 3, "M = 1 targets must render in gray even when comm_d2h_gib > 0"
    assert ba_ax1["yticks"] == [0.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    for tok in ("2.0", "2.9", "3.8", "4.4", "8.3", "17.0"):
        assert tok in ba_ax1["texts"]
    assert [24.0, 24.0] not in ba_ax1["hlines"]
    assert "H100 80 GB (fuse1 27:00.0). Ours (AF3, BF16, PyTorch alloc.), n=3 median [min, max], 5 samples, 200 steps." in captured[plot_mod.STEM_BATCHA_ACCURACY]["all_text"]


def test_new_e2e_figures_recompute_all_numbers_from_csvs_without_hardcoding(tmp_path: Path, monkeypatch) -> None:
    pdir = tmp_path / "perturbed_data"
    pdir.mkdir()

    doc = copy.deepcopy(_load_committed())
    p_json = pdir / "virtualfold_h100_proofs.json"
    p_json.write_text(json.dumps(doc), encoding="utf-8")

    def _write_csv(name: str, mutate_fn) -> None:
        with (DATA_DIR / name).open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        for row in rows:
            mutate_fn(row)
        with (pdir / name).open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _mut_off(r: dict[str, str]) -> None:
        if r["status"] == "fit":
            r["xla_peak_in_use_gib"] = "33.3" if r["target"] == "2k_30gd" else "55.5"
            r["cold_s"] = "600.0" if r["target"] == "2k_30gd" else "1000.0"
            r["clashes_top"] = "19" if r["target"] == "2k_30gd" else "91"
            r["bond_outliers_top"] = "4"

    def _mut_ooc_fast(r: dict[str, str]) -> None:
        r["peak_allocated_gib"] = "6.7" if r["case"] == "2k_30gd" else ("12.3" if r["case"] == "4k_10fd" else "27.8")
        r["cold_s"] = "300.0" if r["case"] == "2k_30gd" else ("400.0" if r["case"] == "4k_10fd" else "900.0")
        r["trunk_s"] = "150.0"
        r["diffusion_s"] = "100.0"
        r["heads_s"] = "50.0"
        r["clashes_top"] = "22" if r["case"] == "2k_30gd" else ("44" if r["case"] == "4k_10fd" else "144")
        r["bond_outliers_top"] = "1" if (r["case"] == "2k_30gd" and r["seed"] == "2") else "0"

    def _mut_16k_ooc(r: dict[str, str]) -> None:
        r["peak_allocated_gib"] = "31.9"
        r["cold_s"] = "3600.0"
        r["trunk_s"] = "1000.0"
        r["diffusion_s"] = "1200.0"
        r["heads_s"] = "1400.0"
        r["clashes_top"] = "222000"
        r["bond_outliers_top"] = "77"
        r["ost_model_bad_bonds"] = "2"

    def _mut_ba(r: dict[str, str]) -> None:
        r["peak_allocated_gib"] = "9.9"
        r["bond_outliers_top"] = "13"
        r["tm_score"] = "0.88"
        r["lddt"] = "0.77"
        r["comm_d2h_gib"] = "99999.0"

    _write_csv(plot_mod.CSV_OFFICIAL_AF3, _mut_off)
    _write_csv(plot_mod.CSV_FORCE_OOC_FAST, _mut_ooc_fast)
    _write_csv(plot_mod.CSV_16K_OOC_FAST, _mut_16k_ooc)
    _write_csv(plot_mod.CSV_BATCHA_OOC_FAST, _mut_ba)

    captured: dict[str, str] = {}
    captured_ba_colors: list[tuple[float, float, float, float]] = []
    orig_save = plot_mod.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        parts = [t.get_text() for t in fig.texts]
        for ax in fig.axes:
            parts.append(ax.get_title())
            parts.extend(t.get_text() for t in ax.texts if t.get_text())
            parts.extend(t.get_text() for t in ax.get_xticklabels())
        captured[stem] = "\n".join(parts)
        if stem == plot_mod.STEM_BATCHA_ACCURACY:
            captured_ba_colors.extend(p.get_facecolor() for p in fig.axes[1].containers[0].patches)
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(plot_mod.fs, "save", _spy_save)
    plot_mod.plot_all(p_json, tmp_path / "out", data_dir=pdir)

    for tok in ("33.3", "55.5", "6.7", "12.3", "27.8", "31.9"):
        assert tok in captured[plot_mod.STEM_E2E_MEMORY]
    for old in ("44.3", "37.3", "22.1"):
        assert old not in captured[plot_mod.STEM_E2E_MEMORY]

    for tok in ("600", "1,000", "300 s", "400 s", "900 s", "3,600 s", "50%", "33%", "17%", "28%", "39%"):
        assert tok in captured[plot_mod.STEM_E2E_SPEED]
    for old in ("1,290", "1,547", "6,620", "287", "1.39×", "1.77×", "2.00×", "2.50×", "54%", "62%", "52%"):
        assert old not in captured[plot_mod.STEM_E2E_SPEED]

    for tok in ("19", "91", "22", "44", "144", "Ours (8/9)", "Official 4k: 4 bonds; Ours: 0 bonds, 8/9", "222k clashes", "77 CCP4 / 2 OST bonds"):
        assert tok in captured[plot_mod.STEM_E2E_ACCURACY]
    for old in ("173", "180k clashes", "56 CCP4", "Ours (9/9)"):
        assert old not in captured[plot_mod.STEM_E2E_ACCURACY]

    assert "9.9" in captured[plot_mod.STEM_BATCHA_ACCURACY]
    assert "M=3 · 13b" in captured[plot_mod.STEM_BATCHA_ACCURACY]
    assert "17.0" not in captured[plot_mod.STEM_BATCHA_ACCURACY]
    assert "67b" not in captured[plot_mod.STEM_BATCHA_ACCURACY]
    blue_rgba = mcolors.to_rgba(plot_mod.fs.PALETTE["blue_main"])
    gray_rgba = mcolors.to_rgba(plot_mod.fs.PALETTE["gray"])
    assert captured_ba_colors[:3] == [blue_rgba] * 3
    assert captured_ba_colors[3:] == [gray_rgba] * 3
