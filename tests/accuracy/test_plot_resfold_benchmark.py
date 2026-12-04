"""Real-matplotlib tests for ``benchmarks/figures/plot_resfold_benchmark.py``."""

from __future__ import annotations

import json
import shutil
import subprocess

from benchmarks.figures import plot_resfold_benchmark as pb


def _synthetic_bench_summary() -> dict:
    cases = [
        ("2k_30gd", 2248),
        ("4k_10fd", 3802),
        ("8k_8vb4", 7992),
        ("12k_9r9h", 12000),
        ("16k_8wht", 16000),
        ("20k_31li", 20000),
        ("24k_9k09", 24000),
        ("28k_9cba", 28000),
        ("32k_9e7z", 32000),
    ]
    rows = []
    # control_bf16 fits up to 12k, OOMs at 16k
    for name, tok in cases[:5]:
        fit = tok <= 12000
        rows.append({
            "model": "af3",
            "arm": "control_bf16",
            "case": name,
            "tokens": tok,
            "seed": 1,
            "status": "fit" if fit else "oom",
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "gpu_total_gib": 96.0,
            "recycles": 10,
            "steps": 200,
            "samples": 5,
            "warmup": 1,
            "repeats": 3,
            "cold_s": (tok / 1000.0) * 18.0 if fit else None,
            "warm_median_s": (tok / 1000.0) * 15.0 if fit else None,
            "warm_spread_pct": 1.2 if fit else None,
            "trunk_s": (tok / 1000.0) * 10.5 if fit else None,
            "diffusion_s": (tok / 1000.0) * 3.8 if fit else None,
            "heads_s": (tok / 1000.0) * 0.7 if fit else None,
            "peak_allocated_gib": round(10.0 + tok / 160.0, 2) if fit else 95.8,
            "trunk_peak_allocated_gib": round(8.0 + tok / 220.0, 2) if fit else None,
            "diffusion_peak_allocated_gib": round(10.0 + tok / 160.0, 2) if fit else None,
            "heads_peak_allocated_gib": round(6.0 + tok / 300.0, 2) if fit else None,
            "tm_score": 0.91 - tok * 1.2e-6 if fit else None,
            "lddt": 0.87 - tok * 1.0e-6 if fit else None,
            "geometry_status": "ok" if fit else "not_requested",
            "clashes_top": 1 if fit else None,
            "bond_outliers_top": 0 if fit else None,
            "angle_outliers_top": 2 if fit else None,
            "coord_rmsd_vs_control": None,
            "speedup_vs_control": None,
            "comm_h2d_gib": round(tok * 0.012, 3) if fit else None,
            "comm_d2h_gib": round(tok * 0.008, 3) if fit else None,
            "comm_total_gib": round(tok * 0.020, 3) if fit else None,
            "comm_h2d_gib_per_s": 38.0 if fit else None,
            "comm_exposed_wait_s": round(tok * 0.0012, 3) if fit else None,
            "comm_wait_pct": 6.8 if fit else None,
            "comm_overlap_pct": 62.0 if fit else None,
            "comm_traffic_reduction_vs_control": None,
        })
    # resfold_mxfp8_u2_pruned fits up to 24k, OOMs at 28k
    for name, tok in cases[:8]:
        fit = tok <= 24000
        ctrl_t = (tok / 1000.0) * 15.0
        arm_t = (tok / 1000.0) * 11.5
        rows.append({
            "model": "af3",
            "arm": "resfold_mxfp8_u2_pruned",
            "case": name,
            "tokens": tok,
            "seed": 1,
            "status": "fit" if fit else "oom",
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "gpu_total_gib": 96.0,
            "recycles": 10,
            "steps": 200,
            "samples": 5,
            "warmup": 1,
            "repeats": 3,
            "cold_s": arm_t * 1.15 if fit else None,
            "warm_median_s": arm_t if fit else None,
            "warm_spread_pct": 1.1 if fit else None,
            "trunk_s": arm_t * 0.72 if fit else None,
            "diffusion_s": arm_t * 0.22 if fit else None,
            "heads_s": arm_t * 0.06 if fit else None,
            "peak_allocated_gib": round(8.0 + tok / 320.0, 2) if fit else 95.6,
            "trunk_peak_allocated_gib": round(6.5 + tok / 410.0, 2) if fit else None,
            "diffusion_peak_allocated_gib": round(7.5 + tok / 360.0, 2) if fit else None,
            "heads_peak_allocated_gib": round(5.0 + tok / 520.0, 2) if fit else None,
            "tm_score": 0.909 - tok * 1.2e-6 if fit else None,
            "lddt": 0.869 - tok * 1.0e-6 if fit else None,
            "geometry_status": "ok" if fit else "not_requested",
            "clashes_top": 1 if fit else None,
            "bond_outliers_top": 0 if fit else None,
            "angle_outliers_top": 2 if fit else None,
            "coord_rmsd_vs_control": 0.22 if tok <= 12000 else None,
            "speedup_vs_control": round(ctrl_t / arm_t, 3) if tok <= 12000 else None,
            "comm_h2d_gib": round(tok * 0.004, 3) if fit else None,
            "comm_d2h_gib": round(tok * 0.002, 3) if fit else None,
            "comm_total_gib": round(tok * 0.006, 3) if fit else None,
            "comm_h2d_gib_per_s": 42.0 if fit else None,
            "comm_exposed_wait_s": round(tok * 0.0004, 3) if fit else None,
            "comm_wait_pct": 2.9 if fit else None,
            "comm_overlap_pct": 81.0 if fit else None,
            "comm_traffic_reduction_vs_control": round(0.020 / 0.006, 2) if (fit and tok <= 12000) else None,
        })
    # resfold_mxfp8_head_mixed fits all the way through 32k
    for name, tok in cases:
        ctrl_t = (tok / 1000.0) * 15.0
        arm_t = (tok / 1000.0) * 9.8
        rows.append({
            "model": "af3",
            "arm": "resfold_mxfp8_head_mixed",
            "case": name,
            "tokens": tok,
            "seed": 1,
            "status": "fit",
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "gpu_total_gib": 96.0,
            "recycles": 10,
            "steps": 200,
            "samples": 5,
            "warmup": 1,
            "repeats": 3,
            "cold_s": arm_t * 1.15,
            "warm_median_s": arm_t,
            "warm_spread_pct": 0.9,
            "trunk_s": arm_t * 0.70,
            "diffusion_s": arm_t * 0.23,
            "heads_s": arm_t * 0.07,
            "peak_allocated_gib": round(7.0 + tok / 520.0, 2),
            "trunk_peak_allocated_gib": round(6.0 + tok / 620.0, 2),
            "diffusion_peak_allocated_gib": round(6.8 + tok / 540.0, 2),
            "heads_peak_allocated_gib": round(4.5 + tok / 800.0, 2),
            "tm_score": 0.908 - tok * 1.2e-6,
            "lddt": 0.868 - tok * 1.0e-6,
            "geometry_status": "ok",
            "clashes_top": 1,
            "bond_outliers_top": 0,
            "angle_outliers_top": 2,
            "coord_rmsd_vs_control": 0.25 if tok <= 12000 else None,
            "speedup_vs_control": round(ctrl_t / arm_t, 3) if tok <= 12000 else None,
            "comm_h2d_gib": round(tok * 0.002, 3),
            "comm_d2h_gib": round(tok * 0.001, 3),
            "comm_total_gib": round(tok * 0.003, 3),
            "comm_h2d_gib_per_s": 44.5,
            "comm_exposed_wait_s": round(tok * 0.0002, 3),
            "comm_wait_pct": 1.6,
            "comm_overlap_pct": 91.0,
            "comm_traffic_reduction_vs_control": round(0.020 / 0.003, 2) if tok <= 12000 else None,
        })
    return {"schema_version": 1, "models": ["af3"], "rows": rows}


def _synthetic_official_summary() -> dict:
    return {
        "rows": [
            {
                "model": "af3",
                "program": "official-af3",
                "target": "2k_30gd",
                "tokens": 2248,
                "status": "fit",
                "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "xla_peak_in_use_gib": 34.2,
                "peak_allocated_gib": None,
                "cold_s": 58.0,
                "warm_median_s": 44.0,
                "warm_spread_pct": 0.8,
                "tm_score": 0.912,
                "lddt": 0.872,
                "geometry_status": "ok",
                "clashes_top": 1,
                "bond_outliers_top": 0,
                "angle_outliers_top": 1,
            },
            {
                "model": "af3",
                "program": "official-af3",
                "target": "4k_10fd",
                "tokens": 3802,
                "status": "fit",
                "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "xla_peak_in_use_gib": 78.5,
                "peak_allocated_gib": None,
                "cold_s": 132.0,
                "warm_median_s": 110.0,
                "warm_spread_pct": 1.0,
                "tm_score": 0.908,
                "lddt": 0.869,
                "geometry_status": "ok",
                "clashes_top": 1,
                "bond_outliers_top": 0,
                "angle_outliers_top": 2,
            },
            {
                "model": "af3",
                "program": "official-af3",
                "target": "8k_8vb4",
                "tokens": 7992,
                "status": "oom",
                "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "xla_peak_in_use_gib": None,
                "peak_allocated_gib": None,
            },
        ]
    }


def test_plot_resfold_benchmark_with_official_overlay_and_no_header_in_pdf(tmp_path, capsys):
    summary_path = tmp_path / "benchmark_summary.json"
    official_path = tmp_path / "baseline_summary.json"
    out_dir = tmp_path / "figures"
    summary_path.write_text(json.dumps(_synthetic_bench_summary()), encoding="utf-8")
    official_path.write_text(json.dumps(_synthetic_official_summary()), encoding="utf-8")

    rc = pb.main([
        "--summary", str(summary_path),
        "--official-summary", str(official_path),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "resfold_mxfp8_head_mixed" in stdout
    assert "official-af3" in stdout

    stems = (
        "fig-benchmark-memory",
        "fig-benchmark-speed",
        "fig-benchmark-accuracy",
        "fig-benchmark-comm",
        "fig-benchmark-overview",
    )
    pdftotext = shutil.which("pdftotext")
    for stem in stems:
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 10_000
        assert pdf.is_file() and pdf.stat().st_size > 5_000
        if pdftotext:
            txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert "Peak GPU memory and length ceilings" not in txt
            assert "Host-GPU communication and overlap" not in txt
            assert "ResFold E2E benchmark overview" not in txt
            assert "Official AF3 reports XLA peak_bytes_in_use" not in txt


def test_plot_resfold_benchmark_multi_model_and_errors(tmp_path):
    doc = _synthetic_bench_summary()
    for row in doc["rows"]:
        row["geometry_status"] = "not_requested"
        row["clashes_top"] = None
        row["bond_outliers_top"] = None
        row["angle_outliers_top"] = None
    # Add one boltz2 row to verify multi-model suffixed filenames.
    doc["rows"].append({
        "model": "boltz2",
        "arm": "resfold_mxfp8_head_mixed",
        "case": "2k_30gd",
        "tokens": 2248,
        "seed": 1,
        "status": "fit",
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "gpu_total_gib": 96.0,
        "cold_s": 22.0,
        "warm_median_s": None,
        "peak_allocated_gib": 14.5,
        "tm_score": 0.90,
        "lddt": 0.86,
        "geometry_status": "not_requested",
    })
    summary_path = tmp_path / "bench_multi.json"
    summary_path.write_text(json.dumps(doc), encoding="utf-8")
    out_dir = tmp_path / "figs_multi"

    rc = pb.main(["--summary", str(summary_path), "--out-dir", str(out_dir)])
    assert rc == 0
    for m in ("af3", "boltz2"):
        assert (out_dir / f"fig-benchmark-memory-{m}.png").is_file()
        assert (out_dir / f"fig-benchmark-overview-{m}.pdf").is_file()

    # Error handling checks
    assert pb.main(["--summary", str(tmp_path / "missing.json"), "--out-dir", str(out_dir)]) == 2
    empty = tmp_path / "empty.json"
    empty.write_text('{"rows": []}', encoding="utf-8")
    assert pb.main(["--summary", str(empty), "--out-dir", str(out_dir)]) == 2
