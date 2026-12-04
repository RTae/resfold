"""Real-matplotlib tests for ``benchmarks/figures/plot_comm_profile.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from benchmarks.figures import plot_comm_profile as cp


def make_synthetic_comm_doc() -> dict:
    """Build realistic 2k-10k PCIe Gen5 communication benchmark JSON for plot verification."""
    tokens = [2048, 4096, 8192, 10240]
    trunk_z: dict[str, dict] = {}
    diffusion_l: dict[str, dict] = {}

    for n in tokens:
        s = n / 2048.0
        n2 = s * s
        t_arms: dict[str, dict] = {}
        if n <= 8192:
            t_arms["bf16_resident"] = {
                "part": "trunk", "arm": "bf16_resident", "tokens": n, "status": "fit", "overlap": True,
                "wall_median_s": 0.055 * n2, "compute_s": 0.055 * n2, "quant_s": 0.0,
                "exposed_wait_s": 0.0, "wait_pct_of_wall": 0.0, "quant_pct_of_wall": 0.0,
                "h2d_gib": 0.0, "d2h_gib": 0.0, "total_gib": 0.0,
                "h2d_gib_per_s": None, "d2h_gib_per_s": None, "h2d_util_pct": None, "d2h_util_pct": None,
                "overlap_pct": None,
            }
        else:
            t_arms["bf16_resident"] = {"part": "trunk", "arm": "bf16_resident", "tokens": n, "status": "oom", "overlap": True}

        t_arms["bf16_offload"] = {
            "part": "trunk", "arm": "bf16_offload", "tokens": n, "status": "fit", "overlap": True,
            "wall_median_s": 0.088 * n2, "compute_s": 0.058 * n2, "quant_s": 0.0,
            "exposed_wait_s": 0.030 * n2, "wait_pct_of_wall": 34.1, "quant_pct_of_wall": 0.0,
            "h2d_gib": 3.0 * n2, "d2h_gib": 3.0 * n2, "total_gib": 6.0 * n2,
            "h2d_gib_per_s": 44.2, "d2h_gib_per_s": 41.8, "h2d_util_pct": 84.4, "d2h_util_pct": 82.3,
            "overlap_pct": 54.0,
        }
        t_arms["bf16_offload_no_overlap"] = {
            "part": "trunk", "arm": "bf16_offload_no_overlap", "tokens": n, "status": "fit", "overlap": False,
            "wall_median_s": 0.132 * n2, "compute_s": 0.058 * n2, "quant_s": 0.0,
            "exposed_wait_s": 0.074 * n2, "wait_pct_of_wall": 56.1, "quant_pct_of_wall": 0.0,
            "h2d_gib": 3.0 * n2, "d2h_gib": 3.0 * n2, "total_gib": 6.0 * n2,
            "h2d_gib_per_s": 45.1, "d2h_gib_per_s": 43.0, "h2d_util_pct": 86.1, "d2h_util_pct": 84.6,
            "overlap_pct": 4.5,
        }
        t_arms["mxfp8_i4lo"] = {
            "part": "trunk", "arm": "mxfp8_i4lo", "tokens": n, "status": "fit", "overlap": True,
            "wall_median_s": 0.056 * n2, "compute_s": 0.049 * n2, "quant_s": 0.0045 * n2,
            "exposed_wait_s": 0.0025 * n2, "wait_pct_of_wall": 4.5, "quant_pct_of_wall": 8.0,
            "h2d_gib": 0.25 * n2, "d2h_gib": 0.50 * n2, "total_gib": 0.75 * n2,
            "h2d_gib_per_s": 39.6, "d2h_gib_per_s": 37.9, "h2d_util_pct": 75.6, "d2h_util_pct": 74.6,
            "overlap_pct": 86.5,
        }
        t_arms["mxfp8_i4lo_no_overlap"] = {
            "part": "trunk", "arm": "mxfp8_i4lo_no_overlap", "tokens": n, "status": "fit", "overlap": False,
            "wall_median_s": 0.072 * n2, "compute_s": 0.049 * n2, "quant_s": 0.0045 * n2,
            "exposed_wait_s": 0.0185 * n2, "wait_pct_of_wall": 25.7, "quant_pct_of_wall": 6.2,
            "h2d_gib": 0.25 * n2, "d2h_gib": 0.50 * n2, "total_gib": 0.75 * n2,
            "h2d_gib_per_s": 41.2, "d2h_gib_per_s": 39.0, "h2d_util_pct": 78.6, "d2h_util_pct": 76.8,
            "overlap_pct": 3.0,
        }
        t_arms["int4_i8lo"] = {
            "part": "trunk", "arm": "int4_i8lo", "tokens": n, "status": "fit", "overlap": True,
            "wall_median_s": 0.064 * n2, "compute_s": 0.050 * n2, "quant_s": 0.0055 * n2,
            "exposed_wait_s": 0.0085 * n2, "wait_pct_of_wall": 13.3, "quant_pct_of_wall": 8.6,
            "h2d_gib": 1.0 * n2, "d2h_gib": 1.0 * n2, "total_gib": 2.0 * n2,
            "h2d_gib_per_s": 42.1, "d2h_gib_per_s": 40.4, "h2d_util_pct": 80.3, "d2h_util_pct": 79.5,
            "overlap_pct": 79.0,
        }
        trunk_z[str(n)] = t_arms

        d_arms: dict[str, dict] = {}
        if n <= 8192:
            d_arms["bf16_resident"] = {
                "part": "diffusion", "arm": "bf16_resident", "tokens": n, "status": "fit", "overlap": True,
                "wall_median_s": 14.0 * n2, "compute_s": 14.0 * n2, "cpu_pack_s": 0.0,
                "exposed_wait_s": 0.0, "wait_pct_of_wall": 0.0, "cpu_pack_pct_of_wall": 0.0,
                "h2d_gib": 0.0, "total_gib": 0.0, "h2d_util_pct": None, "overlap_pct": None,
            }
        else:
            d_arms["bf16_resident"] = {"part": "diffusion", "arm": "bf16_resident", "tokens": n, "status": "oom", "overlap": True}

        d_arms["bf16_offload"] = {
            "part": "diffusion", "arm": "bf16_offload", "tokens": n, "status": "fit", "overlap": True,
            "wall_median_s": 31.0 * n2, "compute_s": 14.5 * n2, "cpu_pack_s": 0.2 * s,
            "exposed_wait_s": 16.3 * n2, "wait_pct_of_wall": 52.6, "cpu_pack_pct_of_wall": 0.6,
            "h2d_gib": 580.0 * n2, "total_gib": 580.0 * n2, "h2d_util_pct": 87.2, "overlap_pct": 38.0,
        }
        d_arms["bf16_offload_no_overlap"] = {
            "part": "diffusion", "arm": "bf16_offload_no_overlap", "tokens": n, "status": "fit", "overlap": False,
            "wall_median_s": 44.5 * n2, "compute_s": 14.5 * n2, "cpu_pack_s": 0.2 * s,
            "exposed_wait_s": 29.8 * n2, "wait_pct_of_wall": 67.0, "cpu_pack_pct_of_wall": 0.4,
            "h2d_gib": 580.0 * n2, "total_gib": 580.0 * n2, "h2d_util_pct": 89.1, "overlap_pct": 1.2,
        }
        d_arms["int4_gpu"] = {
            "part": "diffusion", "arm": "int4_gpu", "tokens": n, "status": "fit", "overlap": True,
            "wall_median_s": 15.2 * n2, "compute_s": 15.2 * n2, "cpu_pack_s": 0.0,
            "exposed_wait_s": 0.0, "wait_pct_of_wall": 0.0, "cpu_pack_pct_of_wall": 0.0,
            "h2d_gib": 0.0, "total_gib": 0.0, "h2d_util_pct": None, "overlap_pct": None,
        }
        active_frac = min(0.32, 0.22 / s)
        slab_gib = max(0.8, 11.2 * n2 * active_frac)
        d_arms["u2max_3d"] = {
            "part": "diffusion", "arm": "u2max_3d", "tokens": n, "status": "fit", "overlap": True,
            "wall_median_s": 17.5 * n2, "compute_s": 15.8 * n2, "cpu_pack_s": 0.9 * s,
            "exposed_wait_s": 0.8 * n2, "wait_pct_of_wall": 4.6, "cpu_pack_pct_of_wall": 2.4,
            "h2d_gib": slab_gib, "total_gib": slab_gib, "h2d_util_pct": 71.4, "overlap_pct": 84.2,
        }
        d_arms["u2max_3d_no_overlap"] = {
            "part": "diffusion", "arm": "u2max_3d_no_overlap", "tokens": n, "status": "fit", "overlap": False,
            "wall_median_s": 21.8 * n2, "compute_s": 15.8 * n2, "cpu_pack_s": 0.9 * s,
            "exposed_wait_s": 5.1 * n2, "wait_pct_of_wall": 23.4, "cpu_pack_pct_of_wall": 1.9,
            "h2d_gib": slab_gib, "total_gib": slab_gib, "h2d_util_pct": 74.0, "overlap_pct": 2.1,
        }
        d_arms["head_mixed"] = {
            "part": "diffusion", "arm": "head_mixed", "tokens": n, "status": "fit", "overlap": True,
            "wall_median_s": 16.4 * n2, "compute_s": 15.4 * n2, "cpu_pack_s": 0.65 * s,
            "exposed_wait_s": 0.35 * n2, "wait_pct_of_wall": 2.1, "cpu_pack_pct_of_wall": 1.8,
            "h2d_gib": 0.15 * slab_gib, "total_gib": 0.15 * slab_gib, "h2d_util_pct": 66.8, "overlap_pct": 88.7,
        }
        diffusion_l[str(n)] = d_arms

    return {
        "benchmark": "resfold_host_comm_bench",
        "commit": "deadbeef",
        "hardware": {"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "gpu_total_gib": 94.97},
        "config": {"tokens": tokens, "warmup": 1, "repeats": 3},
        "pcie_ceiling": {"enabled": True, "h2d_gib_per_s": 52.4, "d2h_gib_per_s": 50.8},
        "trunk_z": trunk_z,
        "diffusion_l": diffusion_l,
    }


def test_plot_comm_profile_writes_all_four_pairs_and_headerless_pdfs(tmp_path: Path):
    data_path = tmp_path / "comm.json"
    out_dir = tmp_path / "figs"
    data_path.write_text(json.dumps(make_synthetic_comm_doc()), encoding="utf-8")

    paths = cp.main(["--data", str(data_path), "--out-dir", str(out_dir)])
    assert len(paths) == 8

    pdftotext = shutil.which("pdftotext")
    for stem in cp.STEMS:
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 15_000
        assert pdf.is_file() and pdf.stat().st_size > 5_000
        if pdftotext:
            txt = subprocess.run([pdftotext, str(pdf), "-"], capture_output=True, text=True, check=True).stdout
            assert cp.TITLES[stem] not in txt
            assert "PCIe ceiling H2D" not in txt
            assert "Separates Triton pack/unpack" not in txt
            assert "Projected 200 steps" not in txt
