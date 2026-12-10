"""Tests for opt-in timeline tracing and macro/micro overlap figure rendering."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.figures import plot_timeline as ptl  # noqa: E402
from benchmarks.run import timeline_trace as tt  # noqa: E402


def _synthetic_timeline(
    model: str,
    arm: str,
    *,
    gpu_peak: float,
    cpu_peak: float,
    bw_gib_s: float,
    stall_frac: float,
    has_diff_copies: bool = False,
) -> dict:
    samples = [
        {"t_s": 0.0, "phase": "trunk", "gpu_alloc_gib": 3.0, "gpu_resv_gib": 3.5, "cpu_rss_gib": 4.0, "cpu_pinned_gib": 1.2},
        {"t_s": 4.0, "phase": "trunk", "gpu_alloc_gib": gpu_peak * 0.7, "gpu_resv_gib": gpu_peak * 0.8, "cpu_rss_gib": 6.5, "cpu_pinned_gib": 3.5},
        {"t_s": 8.0, "phase": "diffusion", "gpu_alloc_gib": gpu_peak, "gpu_resv_gib": gpu_peak + 0.5, "cpu_rss_gib": 7.0, "cpu_pinned_gib": 2.0},
        {"t_s": 12.0, "phase": "heads", "gpu_alloc_gib": 4.2, "gpu_resv_gib": 4.8, "cpu_rss_gib": cpu_peak, "cpu_pinned_gib": 1.0},
    ]
    phase_spans = [
        {"phase": "trunk", "start_s": 0.0, "end_s": 6.0, "duration_s": 6.0},
        {"phase": "diffusion", "start_s": 6.0, "end_s": 10.0, "duration_s": 4.0},
        {"phase": "heads", "start_s": 10.0, "end_s": 12.0, "duration_s": 2.0},
    ]
    nbytes_bin = int(bw_gib_s * (1024**3))
    copies = [
        {"phase": "trunk", "kind": "load", "start_s": 1.0, "end_s": 1.4, "nbytes": nbytes_bin // 2, "item": "band"},
        {"phase": "trunk", "kind": "store", "start_s": 1.2, "end_s": 1.6, "nbytes": nbytes_bin // 2, "item": "band"},
        {"phase": "trunk", "kind": "load", "start_s": 3.0, "end_s": 3.4, "nbytes": nbytes_bin // 2, "item": "band"},
    ]
    if has_diff_copies:
        copies.append({"phase": "diffusion", "kind": "load", "start_s": 8.1, "end_s": 8.5, "nbytes": nbytes_bin // 4, "item": "slab"})
    kernels = [
        {"phase": "trunk", "kind": "unpack", "start_s": 1.4, "end_s": 1.45},
        {"phase": "trunk", "kind": "pack", "start_s": 1.5, "end_s": 1.56},
    ]
    stalls = [
        {"phase": "trunk", "ring": "update", "band": "inner", "start_s": 1.3, "end_s": 1.3 + stall_frac},
    ]
    computes = [
        {"phase": "trunk", "kind": "band", "start_s": 1.45, "end_s": 1.5},
        {"phase": "trunk", "kind": "band", "start_s": 3.45, "end_s": 3.95},
        {"phase": "diffusion", "kind": "diffusion", "start_s": 6.05, "end_s": 6.95},
        {"phase": "diffusion", "kind": "diffusion", "start_s": 8.2, "end_s": 9.1},
    ]
    if has_diff_copies:
        stalls.append({"phase": "diffusion", "ring": "read_only", "band": "first", "start_s": 8.4, "end_s": 8.6})
    return tt.build_timeline_payload(
        meta={
            "model": model,
            "arm": arm,
            "case": "4k_10fd",
            "pdb_id": "10FD",
            "tokens": 3802,
            "seed": 1,
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "samples": 5,
            "steps": 200,
        },
        samples=samples,
        phase_spans=phase_spans,
        raw_events={"copies": copies, "kernels": kernels, "stalls": stalls, "computes": computes},
        wall_s=12.0,
        bin_s=1.0,
        window_s=1.5,
    )


def test_timeline_sampler_and_binning_invariants() -> None:
    sampler = tt.TimelineSampler(torch.device("cpu"), interval_s=0.02)
    sampler.start(initial_phase="trunk")
    time.sleep(0.05)
    sampler.mark_phase_end("trunk", next_phase="diffusion")
    time.sleep(0.03)
    sampler.mark_phase_end("diffusion")
    sampler.stop()
    n_after_first_stop = len(sampler.samples)
    sampler.stop()  # idempotent
    assert len(sampler.samples) == n_after_first_stop
    assert [sp["phase"] for sp in sampler.phase_spans] == ["trunk", "diffusion"]
    assert len(sampler.samples) >= 3
    assert all(s["t_s"] >= 0.0 and s["cpu_rss_gib"] > 0.0 for s in sampler.samples)

    # Overlapping H2D + D2H intervals crossing a bin boundary stay bounded in [0, 1].
    raw = {
        "copies": [
            {"phase": "trunk", "kind": "load", "start_s": 0.5, "end_s": 1.5, "nbytes": 2 * (1024**3), "item": "band"},
            {"phase": "trunk", "kind": "store", "start_s": 0.75, "end_s": 1.25, "nbytes": 1024**3, "item": "band"},
        ],
        "kernels": [{"phase": "trunk", "kind": "pack", "start_s": 0.8, "end_s": 0.9}],
        "stalls": [{"phase": "trunk", "ring": "update", "band": "inner", "start_s": 1.0, "end_s": 1.2}],
        "computes": [
            {"phase": "trunk", "kind": "band", "start_s": 0.1, "end_s": 0.8},
            {"phase": "trunk", "kind": "band", "start_s": 1.2, "end_s": 1.9},
        ],
    }
    bins = tt.bin_stream_events(raw, wall_s=2.0, bin_s=1.0)
    assert len(bins) == 2
    assert bins[0]["h2d_gib_per_s"] == pytest.approx(1.0, abs=1e-3)
    assert bins[0]["d2h_gib_per_s"] == pytest.approx(0.5, abs=1e-3)
    assert bins[0]["copy_busy_frac"] == pytest.approx(0.5, abs=1e-3)
    assert bins[0]["quant_busy_frac"] == pytest.approx(0.1, abs=1e-3)
    assert bins[0]["compute_busy_frac"] == pytest.approx(0.7, abs=1e-3)
    assert bins[1]["compute_busy_frac"] == pytest.approx(0.7, abs=1e-3)
    assert bins[1]["stall_busy_frac"] == pytest.approx(0.2, abs=1e-3)
    assert all(0.0 <= b["copy_busy_frac"] <= 1.0 for b in bins)

    # Diffusion window ignores startup-only copies and anchors inside the denoising compute loop.
    diff_raw = {
        "copies": [{"phase": "diffusion", "kind": "load", "start_s": 100.0, "end_s": 100.4, "nbytes": 1024, "item": "slice"}],
        "kernels": [],
        "stalls": [],
        "computes": [
            {"phase": "diffusion", "kind": "diffusion", "start_s": 101.0 + i * 2.0, "end_s": 102.5 + i * 2.0}
            for i in range(40)
        ],
    }
    win = tt.extract_micro_window(diff_raw, phase="diffusion", anchor_frac=0.82, window_s=1.5, phase_span=(100.0, 185.0))
    assert win is not None
    assert win["window_start_s"] > 150.0
    assert len(win["computes"]) >= 1


def test_plot_timeline_renders_macro_and_micro_with_real_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d_bf16 = _synthetic_timeline("boltz2", "control_bf16", gpu_peak=20.1, cpu_peak=50.6, bw_gib_s=24.0, stall_frac=0.35)
    d_i4 = _synthetic_timeline("boltz2", "resfold_int4_int4", gpu_peak=14.4, cpu_peak=50.7, bw_gib_s=14.0, stall_frac=0.12)
    d_hm = _synthetic_timeline(
        "boltz2", "resfold_int4_head_mixed", gpu_peak=14.4, cpu_peak=51.3, bw_gib_s=14.0, stall_frac=0.15, has_diff_copies=True
    )
    d_u2 = _synthetic_timeline("boltz2", "resfold_int4_u2_only", gpu_peak=14.4, cpu_peak=51.3, bw_gib_s=14.0, stall_frac=0.12)

    trace_dir = tmp_path / "traces"
    for arm, doc in [
        ("control_bf16", d_bf16),
        ("resfold_int4_int4", d_i4),
        ("resfold_int4_head_mixed", d_hm),
        ("resfold_int4_u2_only", d_u2),
    ]:
        p = trace_dir / "boltz2" / arm / "4k_10fd" / "seed-1" / "timeline.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc), encoding="utf-8")

    captured_fig_texts: dict[str, list[str]] = {}
    captured_all_texts: dict[str, list[str]] = {}
    captured_line_ys: dict[str, list[float]] = {}
    orig_save = ptl.fs.save

    def _spy_save(fig, out_dir, stem, dpi=300):
        captured_fig_texts[stem] = [t.get_text() for t in fig.texts]
        all_t = [t.get_text() for t in fig.texts]
        for lg in fig.legends:
            all_t.extend(t.get_text() for t in lg.get_texts())
        ys: list[float] = []
        for ax in fig.axes:
            all_t.extend(t.get_text() for t in ax.texts)
            for ln in ax.lines:
                ys.extend(float(v) for v in ln.get_ydata())
        captured_all_texts[stem] = all_t
        captured_line_ys[stem] = ys
        return orig_save(fig, out_dir, stem, dpi=dpi)

    monkeypatch.setattr(ptl.fs, "save", _spy_save)

    out_dir = tmp_path / "figs"
    rc = ptl.main(["--traces", str(trace_dir), "--out-dir", str(out_dir)])
    assert rc == 0

    pdftotext = shutil.which("pdftotext")
    for stem in ("fig-timeline-macro-boltz2", "fig-timeline-micro-boltz2"):
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 10_000
        assert pdf.is_file() and pdf.stat().st_size > 5_000
        assert len(captured_fig_texts[stem]) == 2, f"expected title+subtitle only in {stem}"
        joined = "\n".join(captured_all_texts[stem])
        assert "INT4 + UINT2" in joined, f"missing INT4 + UINT2 label in {stem}"
        assert "u2_max" not in joined and "INT4 + 2-bit" not in joined
        if pdftotext:
            pdf_str = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert "RTX PRO 6000" not in pdf_str, f"subtitle leaked into {pdf}"
            assert "u2_max" not in pdf_str and "INT4 + 2-bit" not in pdf_str

    macro_ys = captured_line_ys["fig-timeline-macro-boltz2"]
    assert any(abs(v - 51.3) < 1e-6 for v in macro_ys), "perturbed CPU RSS peak not plotted"
    assert any(abs(v - 20.1) < 1e-6 for v in macro_ys), "perturbed GPU VRAM peak not plotted"
    assert any(abs(v - 90.0) < 1e-6 for v in macro_ys), "GPU compute activity % not plotted"
    assert "GPU Compute" in "\n".join(captured_all_texts["fig-timeline-micro-boltz2"])
    plt.close("all")
