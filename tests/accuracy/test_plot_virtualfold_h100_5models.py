"""Real-matplotlib tests for the two separated H100 five-framework baseline figures."""

from __future__ import annotations

import copy
import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import benchmarks.figures.plot_virtualfold_h100_5models as pvh

REPO = Path(__file__).resolve().parents[2]
DATA_JSON = REPO / "benchmarks" / "result-data" / "official_5models_h100_2k_8k.json"
DATA_CSV = REPO / "benchmarks" / "result-data" / "official_5models_h100_2k_8k.csv"
SCRIPT_PATH = REPO / "benchmarks" / "figures" / "plot_virtualfold_h100_5models.py"


def _collect_legend_labels(fig) -> list[str]:
    labels: list[str] = []
    seen: set[int] = set()
    for leg in list(fig.legends) + [a for a in fig.artists if hasattr(a, "get_texts")]:
        if id(leg) in seen:
            continue
        seen.add(id(leg))
        labels.extend(t.get_text() for t in leg.get_texts())
    return labels


def test_audited_dataset_provenance_counter_separation_and_csv_parity() -> None:
    raw_json_text = DATA_JSON.read_text(encoding="utf-8")
    raw_csv_text = DATA_CSV.read_text(encoding="utf-8")
    for forbidden in ("hostname", "fuse1", "/Users/"):
        assert forbidden not in raw_json_text, f"forbidden {forbidden!r} in JSON"
        assert forbidden not in raw_csv_text, f"forbidden {forbidden!r} in CSV"

    doc = pvh.load_json(DATA_JSON)
    assert doc["audit_status"] == "PASS"
    assert doc["hardware"]["pci_bus"] == "00000000:27:00.0"
    assert doc["comparison_rules"]["xla_to_pytorch_memory_ratio_permitted"] is False
    assert doc["comparison_rules"]["cross_model_speedup_ratio_permitted"] is False
    assert doc["ceilings"] == {
        "af3": "[3,802, 8,256)",
        "boltz2": "[2,248, 3,802)",
        "bioir_boltz2": "[3,802, 8,256)",
        "openfold3": "[2,248, 3,802)",
        "bioir_openfold3": "[3,802, 8,256)",
    }
    retry_src = doc["sources"]["openfold3_4k_retry"]
    assert retry_src["job_id"] == 48776
    assert retry_src["commit"] == "154d42c"
    assert retry_src["pci_bus"] == "00000000:27:00.0"
    assert retry_src["precision"] == "32-true"
    assert retry_src["allocator"] == "pytorch default"
    assert retry_src["node_isolation_logged"] is False
    assert len(doc["rows"]) == 21

    by_key = {(r["model"], r["target"], int(r["seed"])): r for r in doc["rows"]}
    assert len(by_key) == 21

    for row in doc["rows"]:
        assert row["pci_bus"] == "00000000:27:00.0"
        assert row["samples"] == 5
        assert row["steps"] == 200
        if row["model"] == "af3":
            assert row["recycles"] == 10
            assert row["peak_allocated_gib"] is None
            assert row["peak_reserved_gib"] is None
            assert row["memory_counter"] == "XLA peak_bytes_in_use"
            if row["status"] == "fit":
                assert row["geometry_status"] == "ok"
                assert row["xla_peak_in_use_gib"] is not None
        else:
            expected_job = 48776 if (row["model"] == "openfold3" and row["target"] == "4k_10fd") else 48176
            assert row["job_id"] == expected_job
            assert row["commit"] == "154d42c"
            assert row["recycles"] == 3
            assert row["node_isolation_logged"] is False
            assert row["xla_peak_in_use_gib"] is None
            assert row["memory_counter"] == "PyTorch max_memory_allocated / max_memory_reserved"
            assert row["allocator"] == "pytorch default"
            if row["status"] == "fit":
                assert row["geometry_status"] == "not_requested"
            if row["model"] == "bioir_openfold3":
                assert "frame_reuse_period='auto' active" in row["caveats"]

    # Normalized boltz2/8k_8vb4 skipped_after_oom row
    b_skip = by_key[("boltz2", "8k_8vb4", 1)]
    assert b_skip["status"] == "skipped_after_oom"
    assert b_skip["memory_counter"] == "PyTorch max_memory_allocated / max_memory_reserved"
    assert b_skip["peak_allocated_gib"] is None
    assert b_skip["peak_reserved_gib"] is None

    # Resolved Job 48776 openfold3/4k_10fd OOM row
    of3_4k = by_key[("openfold3", "4k_10fd", 1)]
    assert of3_4k["job_id"] == 48776
    assert of3_4k["status"] == "oom"
    assert of3_4k["failure_class"] == "oom"
    assert of3_4k["peak_allocated_gib"] == pytest.approx(72.74475145339966, abs=1e-12)
    assert of3_4k["peak_reserved_gib"] == pytest.approx(74.86328125, abs=1e-12)
    assert of3_4k["tokens"] == 3802
    assert of3_4k["padded_tokens"] == 3802
    assert of3_4k["atoms"] == 29976
    assert of3_4k["cold_s"] is None
    assert of3_4k["coords_finite"] is None
    assert of3_4k["geometry_status"] == "not_scored"
    assert of3_4k["record_path"] == "/mnt/fuse4_data/tae/runs/official_of3_4k_h100_s1/openfold3/4k_10fd/seed-1/record.json"
    assert of3_4k["first_error_line"].startswith(
        "OpenFold3 caught exception: OutOfMemoryError: CUDA out of memory. Tried to allocate 6.89 GiB."
    )

    # openfold3/8k_8vb4 retained as measured OOM row from Job 48176 (NOT overwritten with skipped_after_oom)
    of3_8k = by_key[("openfold3", "8k_8vb4", 1)]
    assert of3_8k["job_id"] == 48176
    assert of3_8k["status"] == "oom"
    assert of3_8k["failure_class"] == "oom"
    assert of3_8k["peak_allocated_gib"] == pytest.approx(47.83541536331177, abs=1e-12)
    assert of3_8k["peak_reserved_gib"] == pytest.approx(48.353515625, abs=1e-12)

    with DATA_CSV.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 21
    for jrow, crow in zip(doc["rows"], csv_rows, strict=True):
        assert crow["target"] == jrow["target"]
        assert crow["model"] == jrow["model"]
        assert crow["seed"] == str(jrow["seed"])
        assert crow["job_id"] == ("" if jrow["job_id"] is None else str(jrow["job_id"]))
        assert crow["status"] == jrow["status"]
        assert crow["memory_counter"] == jrow["memory_counter"]
        assert crow["record_path"] == jrow["record_path"]
        for num_col in ("cold_s", "peak_allocated_gib", "peak_reserved_gib", "xla_peak_in_use_gib"):
            expected = "" if jrow[num_col] is None else str(jrow[num_col])
            assert crow[num_col] == expected


def test_render_writes_two_png_and_header_free_pdf_with_zero_prohibited_tokens(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    captured_headers: dict[str, list[tuple[str, str | None]]] = {}
    captured_all_text: dict[str, list[str]] = {}
    captured_legends: dict[str, list[str]] = {}
    orig_save = pvh.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        captured_headers[stem] = [(t.get_text(), t.get_gid()) for t in fig.texts]
        leg_labels = _collect_legend_labels(fig)
        captured_legends[stem] = leg_labels
        texts = [t.get_text() for t in fig.texts] + list(leg_labels)
        for ax in fig.axes:
            texts.append(ax.get_xlabel())
            texts.append(ax.get_ylabel())
            texts.extend(t.get_text() for t in ax.texts)
            texts.extend(t.get_text() for t in ax.get_xticklabels())
            texts.extend(t.get_text() for t in ax.get_yticklabels())
        captured_all_text[stem] = texts
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvh.fs, "save", _spy_save)
    rc = pvh.main(["--data", str(DATA_JSON), "--out-dir", str(tmp_path)])
    assert rc == 0

    stdout = capsys.readouterr().out
    for expected in (
        f"[{pvh.STEM_MEMORY}] & [{pvh.STEM_TIME}]",
        "xla_in_use=17.98 GiB",
        "xla_in_use=44.26 GiB",
        "pt_alloc=53.31 GiB",
        "pt_alloc=23.78 GiB",
        "pt_alloc=51.96 GiB",
        "pt_alloc=27.60 GiB",
        "pt_alloc=50.94 GiB",
        "pt_alloc=52.11 GiB",
        "cold_s=397.8",
        "cold_s=1290.2",
        "cold_s=512.7",
        "cold_s=69.2",
        "cold_s=486.8",
        "cold_s=50.9",
        "cold_s=225.8",
        "cold_s=171.1",
        "openfold3       n=1 status=oom",
        "boltz2          n=1 status=skipped_after_oom",
    ):
        assert expected in stdout, f"missing {expected!r} in stdout:\n{stdout}"
    assert "status=missing" not in stdout

    prohibited_canvas = (
        "dense",
        "fuse1",
        "48176",
        "48776",
        "154d42c",
        "27:00.0",
        "cd772ac",
        "/Users/",
        "/mnt/",
        "/home/",
        "benchmarks/",
        "×",
        "as fast",
        "speedup",
        "3/3",
        "official",
        "native",
        "32-true",
        "80 gib",
        "n/a",
        "preflight timeout",
    )
    prohibited_canvas_exact = ("n=3", "n=1", "n = 3", "n = 1")
    prohibited_stdout = (
        "dense",
        "fuse1",
        "48176",
        "48776",
        "154d42c",
        "27:00.0",
        "cd772ac",
        "/Users/",
        "/mnt/",
        "/home/",
        "benchmarks/",
        "×",
        "as fast",
        "speedup",
    )
    for tok in prohibited_stdout:
        assert tok.lower() not in stdout.lower(), f"prohibited token {tok!r} leaked into stdout"

    expected_subtitles = {
        pvh.STEM_MEMORY: (
            "NVIDIA H100 PCIe 80 GB. 5 samples, 200 steps. "
            "AF3 hatched (XLA); PyTorch solid (alloc). Boltz-2 skipped 8k after 4k OOM."
        ),
        pvh.STEM_TIME: (
            "NVIDIA H100 PCIe 80 GB. 5 samples, 200 steps. "
            "AF3 (10 recycles); PyTorch (3 recycles). Boltz-2 skipped 8k after 4k OOM."
        ),
    }

    pdftotext = shutil.which("pdftotext")
    for stem in pvh.STEMS:
        png = tmp_path / f"{stem}.png"
        pdf = tmp_path / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 20_000
        assert pdf.is_file() and pdf.stat().st_size > 8_000

        # Strictly title + 1-line subtitle tagged with _HEADER_GID; zero bottom footnotes.
        assert len(captured_headers[stem]) == 2
        assert all(gid == pvh.fs._HEADER_GID for _, gid in captured_headers[stem])
        assert captured_headers[stem][0][0] == pvh.TITLES[stem]
        assert captured_headers[stem][1][0] == expected_subtitles[stem]

        # Dynamic Row 2 legend collapses cleanly to ONLY OOM on the resolved live dataset.
        assert "N/A = preflight timeout" not in captured_legends[stem]
        assert "skip = skipped after OOM" not in captured_legends[stem]
        assert "OOM = GPU out of memory" in captured_legends[stem]
        assert len(captured_legends[stem]) == 6  # 5 frameworks + 1 OOM status item

        combined = "\n".join(captured_all_text[stem])
        for tok in prohibited_canvas:
            assert tok.lower() not in combined.lower(), f"prohibited token {tok!r} in {stem}:\n{combined}"
        for tok in prohibited_canvas_exact:
            assert tok not in combined, f"prohibited run-count token {tok!r} in {stem}:\n{combined}"

        if pdftotext:
            pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert pvh.TITLES[stem] not in pdf_txt, f"title leaked into {pdf}"
            assert "NVIDIA H100 PCIe 80 GB" not in pdf_txt, f"subtitle leaked into {pdf}"
            assert "N/A = preflight timeout" not in pdf_txt, f"obsolete N/A legend leaked into {pdf}"
            assert "skip = skipped after OOM" not in pdf_txt, f"obsolete skip legend leaked into {pdf}"
            for kept in (
                "AlphaFold 3",
                "Boltz-2",
                "BioIR Boltz-2",
                "OpenFold3",
                "BioIR OpenFold3",
                "OOM = GPU out of memory",
            ):
                assert kept in pdf_txt, f"expected legend label {kept!r} missing from {pdf}:\n{pdf_txt}"
            if stem == pvh.STEM_MEMORY:
                assert "80 GB H100" in pdf_txt
                assert "Peak memory (GiB)" in pdf_txt
            else:
                assert "Compute time (s)" in pdf_txt


def test_plotted_bars_hatches_and_status_markers_match_json_exactly(tmp_path: Path, monkeypatch) -> None:
    doc = pvh.load_json(DATA_JSON)
    agg = pvh.aggregate_h100_5models(doc)
    captured: dict[str, dict[str, object]] = {}
    orig_save = pvh.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        (ax,) = fig.axes
        bars = [
            {
                "x": float(p.get_x() + p.get_width() * 0.5),
                "height": float(p.get_height()),
                "hatch": p.get_hatch(),
            }
            for c in ax.containers
            if hasattr(c, "patches")
            for p in c.patches
        ]
        texts = [(float(t.get_position()[0]), float(t.get_position()[1]), t.get_text()) for t in ax.texts]
        hlines = [
            float(line.get_ydata()[0])
            for line in ax.lines
            if len(line.get_ydata()) == 2 and float(line.get_ydata()[0]) == float(line.get_ydata()[1])
        ]
        xticks = [t.get_text() for t in ax.get_xticklabels()]
        captured[stem] = {
            "bars": bars,
            "texts": texts,
            "hlines": hlines,
            "xticks": xticks,
            "legend_labels": _collect_legend_labels(fig),
            "ylabel": ax.get_ylabel(),
        }
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvh.fs, "save", _spy_save)
    pvh.draw(doc, tmp_path)

    expected_xticks = ["30GD\n(N=2,248)", "10FD\n(N=3,802)", "8VB4\n(N=8,256)"]
    mem = captured[pvh.STEM_MEMORY]
    tim = captured[pvh.STEM_TIME]
    assert mem["xticks"] == expected_xticks
    assert tim["xticks"] == expected_xticks
    assert mem["ylabel"] == "Peak memory (GiB)"
    assert tim["ylabel"] == "Compute time (s)"
    assert mem["hlines"] == pytest.approx([80.0], abs=1e-12)
    assert any(txt == "80 GB H100" for _, _, txt in mem["texts"])

    expected_mem_heights = [
        agg[("2k_30gd", "af3")]["xla_peak_in_use_gib"]["median"],
        agg[("2k_30gd", "boltz2")]["peak_allocated_gib"]["median"],
        agg[("2k_30gd", "bioir_boltz2")]["peak_allocated_gib"]["median"],
        agg[("2k_30gd", "openfold3")]["peak_allocated_gib"]["median"],
        agg[("2k_30gd", "bioir_openfold3")]["peak_allocated_gib"]["median"],
        agg[("4k_10fd", "af3")]["xla_peak_in_use_gib"]["median"],
        agg[("4k_10fd", "bioir_boltz2")]["peak_allocated_gib"]["median"],
        agg[("4k_10fd", "bioir_openfold3")]["peak_allocated_gib"]["median"],
    ]
    expected_time_heights = [
        agg[("2k_30gd", "af3")]["cold_s"]["median"],
        agg[("2k_30gd", "boltz2")]["cold_s"]["median"],
        agg[("2k_30gd", "bioir_boltz2")]["cold_s"]["median"],
        agg[("2k_30gd", "openfold3")]["cold_s"]["median"],
        agg[("2k_30gd", "bioir_openfold3")]["cold_s"]["median"],
        agg[("4k_10fd", "af3")]["cold_s"]["median"],
        agg[("4k_10fd", "bioir_boltz2")]["cold_s"]["median"],
        agg[("4k_10fd", "bioir_openfold3")]["cold_s"]["median"],
    ]

    mem_bars = mem["bars"]
    tim_bars = tim["bars"]
    assert isinstance(mem_bars, list) and len(mem_bars) == 8
    assert isinstance(tim_bars, list) and len(tim_bars) == 8
    np.testing.assert_allclose([b["height"] for b in mem_bars], expected_mem_heights, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose([b["height"] for b in tim_bars], expected_time_heights, atol=1e-12, rtol=0.0)

    # Exact 1:1 x-slot alignment between Memory and Time charts
    np.testing.assert_allclose([b["x"] for b in mem_bars], [b["x"] for b in tim_bars], atol=1e-12, rtol=0.0)

    # AlphaFold 3 hatched ('///') on BOTH charts; PyTorch models solid (None)
    expected_hatches = ["///", None, None, None, None, "///", None, None]
    assert [b["hatch"] for b in mem_bars] == expected_hatches
    assert [b["hatch"] for b in tim_bars] == expected_hatches

    # Resolved live dataset: 7 OOM markers (2 at 10FD + all 5 at 8VB4 incl. skipped_after_oom), 0 skip, 0 N/A.
    expected_oom_xs = sorted([
        1.0 - 0.158,  # boltz2 / 4k_10fd
        1.0 + 0.158,  # openfold3 / 4k_10fd (Job 48776)
        2.0 - 2 * 0.158,  # af3 / 8k_8vb4
        2.0 - 0.158,  # boltz2 / 8k_8vb4 (skipped_after_oom rendered as OOM, disclosed in subtitle)
        2.0,  # bioir_boltz2 / 8k_8vb4
        2.0 + 0.158,  # openfold3 / 8k_8vb4 (Job 48176)
        2.0 + 2 * 0.158,  # bioir_openfold3 / 8k_8vb4
    ])
    for stem_info in (mem, tim):
        lbls = [txt for _, _, txt in stem_info["texts"]]
        assert lbls.count("OOM") == 7
        assert lbls.count("skip") == 0
        assert lbls.count("N/A") == 0
        assert "N/A = preflight timeout" not in stem_info["legend_labels"]
        assert "skip = skipped after OOM" not in stem_info["legend_labels"]
        assert stem_info["legend_labels"] == [
            "AlphaFold 3",
            "Boltz-2",
            "BioIR Boltz-2",
            "OpenFold3",
            "BioIR OpenFold3",
            "OOM = GPU out of memory",
        ]
        oom_xs = sorted(x for x, _, txt in stem_info["texts"] if txt == "OOM")
        assert oom_xs == pytest.approx(expected_oom_xs, abs=1e-9)


def test_synthetic_missing_cell_renders_na_and_never_oom(tmp_path: Path, monkeypatch) -> None:
    doc = copy.deepcopy(pvh.load_json(DATA_JSON))
    for row in doc["rows"]:
        if row["model"] == "openfold3" and row["target"] == "4k_10fd":
            row["status"] = "missing"
            row["failure_class"] = "missing"
            row["first_error_line"] = "preflight git status timeout (15 s)"
            row["peak_allocated_gib"] = None
            row["peak_reserved_gib"] = None
            row["cold_s"] = None

    synth_path = tmp_path / "synthetic_missing.json"
    synth_path.write_text(json.dumps(doc), encoding="utf-8")

    captured: dict[str, dict[str, object]] = {}
    orig_save = pvh.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        (ax,) = fig.axes
        captured[stem] = {
            "texts": [(float(t.get_position()[0]), float(t.get_position()[1]), t.get_text()) for t in ax.texts],
            "legend_labels": _collect_legend_labels(fig),
        }
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvh.fs, "save", _spy_save)
    assert pvh.main(["--data", str(synth_path), "--out-dir", str(tmp_path)]) == 0

    pdftotext = shutil.which("pdftotext")
    for stem in pvh.STEMS:
        info = captured[stem]
        lbls = [txt for _, _, txt in info["texts"]]
        assert lbls.count("OOM") == 6
        assert lbls.count("skip") == 0
        assert lbls.count("N/A") == 1
        assert "N/A = preflight timeout" in info["legend_labels"]
        assert "skip = skipped after OOM" not in info["legend_labels"]
        na_xs = [x for x, _, txt in info["texts"] if txt == "N/A"]
        assert na_xs == pytest.approx([1.158], abs=1e-9)
        oom_xs = [x for x, _, txt in info["texts"] if txt == "OOM"]
        assert all(abs(x - 1.158) > 1e-3 for x in oom_xs)
        if pdftotext:
            pdf = tmp_path / f"{stem}.pdf"
            pdf_txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert "N/A = preflight timeout" in pdf_txt


def test_recomputes_from_perturbed_json_and_enforces_ratio_guardrails(tmp_path: Path, monkeypatch) -> None:
    doc = copy.deepcopy(pvh.load_json(DATA_JSON))
    doc["targets"][0]["tokens"] = 2300
    doc["sources"]["pytorch_4models"]["recycles"] = 4
    for row in doc["rows"]:
        if row["model"] == "boltz2" and row["target"] == "2k_30gd":
            row["peak_allocated_gib"] = 61.4
            row["cold_s"] = 605.0
        elif row["model"] == "af3" and row["target"] == "4k_10fd":
            row["xla_peak_in_use_gib"] = 49.7
            row["cold_s"] = 1350.0

    perturbed_path = tmp_path / "perturbed.json"
    perturbed_path.write_text(json.dumps(doc), encoding="utf-8")

    captured: dict[str, dict[str, object]] = {}
    orig_save = pvh.fs.save

    def _spy_save(fig, out_dir, stem, **kwargs):
        (ax,) = fig.axes
        captured[stem] = {
            "subtitle": fig.texts[1].get_text(),
            "xticks": [t.get_text() for t in ax.get_xticklabels()],
            "texts": [t.get_text() for t in ax.texts],
            "legend_labels": _collect_legend_labels(fig),
        }
        return orig_save(fig, out_dir, stem, **kwargs)

    monkeypatch.setattr(pvh.fs, "save", _spy_save)
    assert pvh.main(["--data", str(perturbed_path), "--out-dir", str(tmp_path)]) == 0

    assert "30GD\n(N=2,300)" in captured[pvh.STEM_MEMORY]["xticks"]
    assert "4 recycles" in str(captured[pvh.STEM_TIME]["subtitle"])
    assert "61.4" in captured[pvh.STEM_MEMORY]["texts"]
    assert "49.7" in captured[pvh.STEM_MEMORY]["texts"]
    assert "605" in captured[pvh.STEM_TIME]["texts"]
    assert "1,350" in captured[pvh.STEM_TIME]["texts"]
    for stem in pvh.STEMS:
        leg_labels = captured[stem]["legend_labels"]
        assert "N/A = preflight timeout" not in leg_labels
        assert "skip = skipped after OOM" not in leg_labels
        assert "OOM = GPU out of memory" in leg_labels

    bad_mem = copy.deepcopy(doc)
    bad_mem["comparison_rules"]["xla_to_pytorch_memory_ratio_permitted"] = True
    with pytest.raises(ValueError, match="xla_to_pytorch_memory_ratio_permitted"):
        pvh.aggregate_h100_5models(bad_mem)

    bad_speed = copy.deepcopy(doc)
    bad_speed["comparison_rules"]["cross_model_speedup_ratio_permitted"] = True
    with pytest.raises(ValueError, match="cross_model_speedup_ratio_permitted"):
        pvh.aggregate_h100_5models(bad_speed)

    bad_mix = copy.deepcopy(doc)
    bad_mix["rows"][0]["peak_allocated_gib"] = 12.3
    with pytest.raises(ValueError, match="PyTorch memory fields"):
        pvh.aggregate_h100_5models(bad_mix)


def test_script_imports_figstyle_and_hardcodes_no_vault_paths() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "import figstyle as fs" in src
    assert "fs.apply(" in src
    assert "fs.header(" in src
    assert "fs.save(" in src
    assert "fs.settings(" in src
    assert "report-note" not in src
    assert "streamfold-note" not in src
