"""Gate 108 Stage 3 (P3a): Pure-CS Ring-Window TriMul Self-Check, 16k M=2 T_A=1 PCIe Proof, and A/B GPU Probe.

Standalone benchmark and verification probe strictly outside ``src/`` covering three stages:

  - ``--stage check``: fast CPU exactness and negative-control suite verifying:
      1. ``orbit_trimul_ring_window`` (in-VRAM) and ``orbit_trimul_ring_window_ooc`` (OOC ``T_A = 1``)
         parity against dense ``reference_triangle_multiplication`` and ``gate103.orbit_trimul_fft_fast``
         for both ``outgoing=True`` and ``outgoing=False`` across non-symmetric ``M = 2, 3, 4``;
      2. Exact OOC PCIe byte accounting (``9 * S_d / M`` default recomputing gate in Stage 3;
         ``11 * S_d / M`` with ``store_gate=True``; ``T_A = 1``; slabs ``<= 3 * S_d / M``);
      3. Pure-spatial ``orbit_msa_attention_spatial`` parity for ``max_additive`` and ``pair_additive``;
      4. Planted shift-sign negative control on ``M = 3`` (wrong sign ``(t + r) % M`` MUST fail parity);
      5. Zero pinned memory leak (``active_pinned_bytes() == 0``).
  - ``--stage pcie_16k_m2``: single-block ``16k M = 2`` (``N = 16384, M = 2, L = 8192, C = 128``) GPU
      out-of-core proof measuring wall time, peak GPU VRAM (allocated + reserved), peak pinned host RAM,
      and exact logical + hardware ``offload_events.Recorder`` H2D/D2H bytes for ``orbit_trimul_ring_window_ooc``
      (``T_A = 1``), paired against dense ``src/runtime/pair_stream.py`` tiled ``TriMul`` under a strict
      host-RAM guard so it never host-OOMs ``fuse2``'s ``180G`` Slurm allocation.
  - ``--stage ab_trimul_gpu``: paired alternating A/B kernel timing (``gpu-ab-kernel-timing`` compliant:
      per-case untimed warm-up in both orders, sync, alternating ``fft`` vs ``ring_window``, median + spread +
      drop-first check + per-round ``_query_gpu_telemetry()``) across ``4k_10fd``, ``8k_8vb4``, and ``16k_8wht``
      for outgoing and incoming.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES, allocator_in_effect  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import _gate108_ring_window as g108_ring  # noqa: E402
from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102  # noqa: E402
from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103  # noqa: E402
from benchmarks.accuracy import gate104_symfold_whole_bench as gate104  # noqa: E402
from benchmarks.accuracy import gate105_whole_trunk_bench as gate105  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head, _query_gpu_telemetry  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from src.kernels.primitives import full_float32_matmul  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationWeights,
    reference_triangle_multiplication,
)
from src.models.af3 import fast_trunk as af3_fast_trunk  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.ops import msa as msa_ops  # noqa: E402
from src.runtime import pair_stream  # noqa: E402
from src.runtime.constants import GIB, TILE_HALVES, TILE_SLAB_TOKENS  # noqa: E402
from src.runtime.host_grid import HostGrid, HostSlabs, active_pinned_bytes  # noqa: E402
from src.runtime.offload_events import Recorder as OffloadEventRecorder  # noqa: E402
from src.runtime.offload_events import set_recorder as set_offload_recorder  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

VALID_STAGES: tuple[str, ...] = ("check", "pcie_16k_m2", "ab_trimul_gpu")
DEFAULT_AB_SHAPES: tuple[str, ...] = ("4k_10fd", "8k_8vb4", "16k_8wht")
DEFAULT_DIRECTIONS: tuple[str, ...] = ("outgoing", "incoming")

AB_SHAPE_SPECS: dict[str, dict[str, int]] = {
    "4k_10fd": {"n_tokens": 3802, "m_copies": 2, "unit_len": 1901, "channels": 128},
    "8k_8vb4": {"n_tokens": 8256, "m_copies": 12, "unit_len": 688, "channels": 128},
    "16k_8wht": {"n_tokens": 15522, "m_copies": 26, "unit_len": 597, "channels": 128},
}


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _read_peaks(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    torch.cuda.synchronize(device)
    alloc = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6)
    res = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6)
    return alloc, res


def _error_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    diff = got.float() - ref.float()
    max_abs = float(diff.abs().max().item())
    ref_norm = max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))
    rel_rmse = float(torch.linalg.vector_norm(diff).item()) / ref_norm
    return {"max_abs": max_abs, "rel_rmse": rel_rmse}


def _make_trimul_weights(
    channels: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 108,
) -> TriangleMultiplicationWeights:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    scale = 1.0 / math.sqrt(float(channels))

    def _r(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(device=device, dtype=dtype)

    return TriangleMultiplicationWeights(
        ln_scale=torch.ones(channels, device=device, dtype=torch.float32),
        ln_offset=torch.zeros(channels, device=device, dtype=torch.float32),
        w_projection=_r(channels, 2 * channels),
        w_gate=_r(channels, 2 * channels),
        center_scale=torch.ones(channels, device=device, dtype=torch.float32),
        center_offset=torch.zeros(channels, device=device, dtype=torch.float32),
        w_output=_r(channels, channels),
        w_gating=_r(channels, channels),
    )


def _round_stats(samples_ms: Sequence[float]) -> dict[str, Any]:
    vals = [float(x) for x in samples_ms]
    med = statistics.median(vals)
    lo, hi = min(vals), max(vals)
    drop_first_med = statistics.median(vals[1:]) if len(vals) > 1 else med
    return {
        "repeats": len(vals),
        "median_ms": round(med, 4),
        "median_ms_drop_first": round(drop_first_med, 4),
        "min_ms": round(lo, 4),
        "max_ms": round(hi, 4),
        "spread_ms": round(hi - lo, 4),
        "samples_ms": [round(v, 4) for v in vals],
    }


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    text = str(val).strip()
    if not text or text.startswith("[") or text.upper() in ("N/A", "NA", "NONE", "NAN", "INF", "-INF"):
        return None
    try:
        f = float(text)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def _summarize_gpu_telemetry(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    clocks: list[float] = []
    powers: list[float] = []
    throttles_set: set[str] = set()
    for s in samples:
        clk = _safe_float(s.get("sm_clock_mhz"))
        if clk is not None:
            clocks.append(clk)
        p_raw = s.get("power_draw_w")
        if p_raw is None:
            p_raw = s.get("power_w")
        pwr = _safe_float(p_raw)
        if pwr is not None:
            powers.append(pwr)
        thr = s.get("throttle_reasons")
        if thr is not None:
            throttles_set.add(str(thr))
    power_med = round(statistics.median(powers), 2) if powers else None
    return {
        "sample_count": len(samples),
        "sm_clock_mhz_min": round(min(clocks), 1) if clocks else None,
        "sm_clock_mhz_median": round(statistics.median(clocks), 1) if clocks else None,
        "sm_clock_mhz_max": round(max(clocks), 1) if clocks else None,
        "power_draw_w_median": power_med,
        "power_w_median": power_med,
        "throttle_reasons": sorted(throttles_set),
    }


def detect_host_ram_budget_gib() -> dict[str, Any]:
    """Detect effective host RAM ceiling (Slurm / cgroup / /proc/meminfo) to guard dense 16k against host OOM."""
    limits: list[tuple[str, float]] = []

    slurm_mb = os.environ.get("SLURM_MEM_PER_NODE", "").strip()
    if slurm_mb.isdigit() and int(slurm_mb) > 0:
        limits.append(("SLURM_MEM_PER_NODE", float(int(slurm_mb)) / 1024.0))

    for cg_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(cg_path)
        if p.is_file():
            try:
                raw = p.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    val = int(raw)
                    if 0 < val < (1 << 50):  # ignore sentinel "unlimited" (~2^63)
                        limits.append((cg_path, float(val) / GIB))
            except OSError:
                pass

    mem_avail_gib: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        mem_avail_gib = float(int(parts[1]) * 1024) / GIB
                        limits.append(("/proc/meminfo:MemAvailable", mem_avail_gib))
                    break
        except OSError:
            pass

    if not limits:
        return {"effective_gib": None, "source": "unknown", "candidates": {}}
    src, eff = min(limits, key=lambda kv: kv[1])
    return {
        "effective_gib": round(eff, 3),
        "source": src,
        "candidates": {k: round(v, 3) for k, v in limits},
    }


def estimate_dense_ooc_host_gib(n_tokens: int, channels: int, dtype: torch.dtype) -> dict[str, float]:
    """Return exact dense ``pair_stream._tiles`` pinned host RAM (``HostGrid + HostSlabs = 2 * S_d``)."""
    elem_bytes = int(torch.empty((), dtype=dtype).element_size())
    s_d_bytes = int(n_tokens) * int(n_tokens) * int(channels) * elem_bytes
    return {
        "s_d_gib": round(float(s_d_bytes) / GIB, 4),
        "host_grid_gib": round(float(s_d_bytes) / GIB, 4),
        "host_slabs_gib": round(float(s_d_bytes) / GIB, 4),
        "total_pinned_host_gib": round(float(2 * s_d_bytes) / GIB, 4),
    }


def _planted_wrong_sign_ring_chunk(
    ac: torch.Tensor,
    bc: torch.Tensor,
    *,
    outgoing: bool,
) -> torch.Tensor:
    """Negative control: flips the cyclic shift from ``(M - r) % M`` to ``r % M`` (``(t + r) % M``)."""
    cc, m, unit_len, _ = (int(x) for x in ac.shape)
    n_tot = m * unit_len
    if outgoing:
        a_mat = ac.permute(0, 2, 1, 3).reshape(cc, unit_len, n_tot).contiguous()
        b_t = bc.transpose(2, 3)
        b_ring = torch.cat([b_t, b_t], dim=1).reshape(cc, 2 * n_tot, unit_len)
    else:
        a_mat = ac.reshape(cc, n_tot, unit_len).contiguous()
        b_ring = torch.cat([bc, bc], dim=1).reshape(cc, 2 * n_tot, unit_len)
    out = torch.empty((cc, m, unit_len, unit_len), device=ac.device, dtype=ac.dtype)
    for r in range(m):
        bad_start = r % m  # WRONG SIGN on M >= 3!
        b_win = b_ring[:, bad_start * unit_len : (bad_start + m) * unit_len, :]
        out[:, r] = torch.bmm(a_mat, b_win) if outgoing else torch.bmm(b_win.transpose(1, 2), a_mat)
    return out


# ------------------------------------------------------------------ Stage: check (Fast CPU Self-Check)


def run_stage_check() -> dict[str, Any]:
    """Run fast CPU verification of Ring-Window TriMul (in-VRAM + OOC), spatial MSA, and negative control."""
    cpu = torch.device("cpu")
    trimul_rows: dict[str, Any] = {}
    msa_rows: dict[str, Any] = {}

    with full_float32_matmul():
        # 1. Exactness of in-VRAM & OOC Ring-Window TriMul on non-symmetric M = 2, 3, 4 (outgoing + incoming)
        for m in (2, 3, 4):
            unit_len, channels = 7, 16
            n_tot = m * unit_len
            w = _make_trimul_weights(channels, cpu, dtype=torch.float32, seed=1080 + m)
            g = torch.Generator(device="cpu").manual_seed(2080 + m)
            z_orb = torch.randn((m, unit_len, unit_len, channels), generator=g, dtype=torch.float32) * 0.4
            u_idx = torch.arange(n_tot, dtype=torch.long).view(m, unit_len)
            layout = gate102.CyclicUnitLayout(
                m=m, unit_len=unit_len, unit_idx=u_idx,
                entity_copy_counts={0: m}, entity_lengths={0: unit_len},
            )
            z_dense = torch.zeros((n_tot, n_tot, channels), dtype=torch.float32)
            gate102.expand_orbit_to_pair(z_orb, z_dense, layout)
            pair_mask = torch.ones((n_tot, n_tot), dtype=torch.float32)

            for outgoing in (True, False):
                direction = "outgoing" if outgoing else "incoming"
                ref_dense = z_dense + reference_triangle_multiplication(
                    z_dense, pair_mask, w, outgoing=outgoing, fast_variance=True,
                )
                ref_orb = gate102.project_pair_to_orbit(ref_dense, layout)
                got_fft = gate103.orbit_trimul_fft_fast(
                    w, z_orb.clone(), outgoing=outgoing, fast_variance=True, channel_chunk=8, backend="torch",
                )
                got_ring = g108_ring.orbit_trimul_ring_window(
                    w, z_orb.clone(), outgoing=outgoing, fast_variance=True, channel_chunk=8, backend="torch",
                )
                got_ooc, tel_ooc = g108_ring.orbit_trimul_ring_window_ooc(
                    w, z_orb.clone(), outgoing=outgoing, fast_variance=True,
                    channel_chunk=8, row_band=3, backend="torch", store_gate=False,
                )
                got_ooc_g, tel_ooc_g = g108_ring.orbit_trimul_ring_window_ooc(
                    w, z_orb.clone(), outgoing=outgoing, fast_variance=True,
                    channel_chunk=8, row_band=3, backend="torch", store_gate=True,
                )

                err_ring = _error_metrics(got_ring, ref_orb)
                err_ooc = _error_metrics(got_ooc, ref_orb)
                err_ooc_g = _error_metrics(got_ooc_g, ref_orb)
                err_vs_fft = _error_metrics(got_ring, got_fft)
                assert err_ring["rel_rmse"] <= 1e-5, f"M={m} {direction} ring mismatch: {err_ring}"
                assert err_ooc["rel_rmse"] <= 1e-5, f"M={m} {direction} ooc mismatch: {err_ooc}"
                assert err_ooc_g["rel_rmse"] <= 1e-5, f"M={m} {direction} ooc(store_gate) mismatch: {err_ooc_g}"
                assert err_vs_fft["rel_rmse"] <= 1e-5, f"M={m} {direction} ring vs fft mismatch: {err_vs_fft}"

                unit_b = tel_ooc["unit_bytes"]
                assert tel_ooc["t_a_sweeps"] == 1
                assert tel_ooc["peak_slab_bytes"] == 2 * unit_b <= 3 * unit_b
                assert tel_ooc["total_h2d_bytes"] == 5 * unit_b
                assert tel_ooc["total_d2h_bytes"] == 4 * unit_b
                assert tel_ooc["total_pcie_bytes"] == 9 * unit_b
                assert tel_ooc_g["peak_slab_bytes"] == 3 * unit_b
                assert tel_ooc_g["total_h2d_bytes"] == 6 * unit_b
                assert tel_ooc_g["total_d2h_bytes"] == 5 * unit_b
                assert tel_ooc_g["total_pcie_bytes"] == 11 * unit_b
                assert active_pinned_bytes() == 0

                trimul_rows[f"M{m}_{direction}"] = {
                    "ring_rel_rmse": round(err_ring["rel_rmse"], 9),
                    "ooc_rel_rmse": round(err_ooc["rel_rmse"], 9),
                    "vs_fft_rel_rmse": round(err_vs_fft["rel_rmse"], 9),
                    "ooc_pcie_multiple": tel_ooc["pcie_multiple_of_unit"],
                    "ooc_store_gate_pcie_multiple": tel_ooc_g["pcie_multiple_of_unit"],
                }

        # 2. Pure-spatial MSAAttention exactness (both max_additive & pair_additive, copy-inv & asymmetric masks)
        policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)
        for m in (2, 3):
            unit_len = 7
            n_val = m * unit_len
            n_pad = n_val + 2
            asym = torch.repeat_interleave(torch.arange(m, dtype=torch.long), unit_len)
            ent = torch.zeros(n_val, dtype=torch.long)
            sym = asym + 1
            layout = gate104.build_orbit_layout(
                asym, ent, sym, torch.arange(n_val), n_pad, device=cpu, use_cyclic_relsym=True,
            )
            assert layout is not None
            w_attn, _ = gate105._make_random_msa_weights(cm=16, cz=16, h=4, c_head=8, c_opm=8, device=cpu, seed=3080 + m)
            g = torch.Generator(device="cpu").manual_seed(4080 + m)
            msa_act = torch.randn((8, n_pad, 16), generator=g, dtype=torch.float32) * 0.4
            msa_act[:, n_val:] = 0.0
            msa_mask = torch.ones((8, n_pad), dtype=torch.float32)
            msa_mask[:, n_val:] = 0.0
            msa_mask[:, 2] = 0.0  # copy-asymmetric masked column on copy 0 only!
            z_orb = torch.randn((m, unit_len, unit_len, 16), generator=g, dtype=torch.float32) * 0.3
            z_dense = torch.zeros((n_pad, n_pad, 16), dtype=torch.float32)
            gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
            seq_m = torch.zeros(n_pad, dtype=torch.float32)
            seq_m[:n_val] = 1.0
            pair_mask = seq_m[:, None] * seq_m[None, :]

            for tag, conv in (
                ("af3_max_additive", af3_fast_trunk.AF3_TRUNK_CONVENTIONS),
                ("boltz2_pair_additive", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS),
            ):
                ref = msa_ops.msa_attention(
                    msa_act, msa_mask, z_dense, w_attn,
                    backend="torch",
                    fast_variance=conv.msa_attention_fast_variance,
                    mask_mode=conv.msa_mask_mode,
                    pair_mask=pair_mask if conv.msa_mask_mode == "pair_additive" else None,
                )
                got = g108_ring.orbit_msa_attention_spatial(
                    w_attn, msa_act, msa_mask, z_orb, layout,
                    policy=policy, conventions=conv, seq_chunk=4, q_band=3,
                )
                err = _error_metrics(got[:, :n_val], ref[:, :n_val])
                assert err["rel_rmse"] <= 1e-5, f"M={m} {tag} spatial MSA mismatch: {err}"
                msa_rows[f"M{m}_{tag}"] = {"rel_rmse": round(err["rel_rmse"], 9), "max_abs": round(err["max_abs"], 9)}

        # 3. Planted shift-sign negative control on M = 3 (MUST fail parity with rel_rmse > 1e-1)
        g_neg = torch.Generator(device="cpu").manual_seed(9081)
        ac_neg = torch.randn((8, 3, 7, 7), generator=g_neg, dtype=torch.float32)
        bc_neg = torch.randn((8, 3, 7, 7), generator=g_neg, dtype=torch.float32)
        neg_results: dict[str, float] = {}
        for outgoing in (True, False):
            good = g108_ring.contract_orbit_chunk_ring_window(
                ac_neg, bc_neg, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32,
            )
            bad = _planted_wrong_sign_ring_chunk(ac_neg, bc_neg, outgoing=outgoing)
            neg_err = _error_metrics(bad, good)["rel_rmse"]
            assert neg_err > 1e-1, f"planted wrong-sign negative control failed to trigger: rel_rmse={neg_err}"
            neg_results["outgoing" if outgoing else "incoming"] = round(neg_err, 6)

    assert active_pinned_bytes() == 0
    doc = {
        "gate": "gate108_ring_window_check",
        "status": "PASS",
        "commit": _git_head(),
        "trimul_exactness": trimul_rows,
        "msa_spatial_exactness": msa_rows,
        "planted_wrong_sign_m3_rel_rmse": neg_results,
        "active_pinned_bytes_after": active_pinned_bytes(),
    }
    print(json.dumps(doc, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ Stage: pcie_16k_m2 (Single-Block T_A = 1 Proof)


def _summarize_ring_recorder(rec: OffloadEventRecorder, prefix: str) -> dict[str, Any]:
    summary = rec.summary()
    items = rec.items()
    stages: dict[str, Any] = {}
    h2d_gib = 0.0
    d2h_gib = 0.0
    copy_s = 0.0
    load_s = 0.0
    store_s = 0.0
    loads = 0
    stores = 0
    for st_idx in (1, 2, 3):
        pname = f"{prefix}_stage{st_idx}"
        s = summary.get(pname)
        if s is None:
            continue
        sl_load = items.get(pname, {}).get(("slab", "load"))
        sl_store = items.get(pname, {}).get(("slab", "store"))
        stages[pname] = {
            "gib_loaded": round(float(s["gib_loaded"]), 6),
            "gib_stored": round(float(s["gib_stored"]), 6),
            "copy_s": round(float(s["copy_s"]), 6),
            "load_s": round(float(s["load_s"]), 6),
            "store_s": round(float(s["store_s"]), 6),
            "loads": int(s["loads"]),
            "stores": int(s["stores"]),
            "slab_load_gib_per_s": round(float(sl_load["gib_per_s"]), 3) if sl_load else None,
            "slab_store_gib_per_s": round(float(sl_store["gib_per_s"]), 3) if sl_store else None,
        }
        h2d_gib += float(s["gib_loaded"])
        d2h_gib += float(s["gib_stored"])
        copy_s += float(s["copy_s"])
        load_s += float(s["load_s"])
        store_s += float(s["store_s"])
        loads += int(s["loads"])
        stores += int(s["stores"])
    total_gib = h2d_gib + d2h_gib
    return {
        "stages": stages,
        "hardware_h2d_gib": round(h2d_gib, 6),
        "hardware_d2h_gib": round(d2h_gib, 6),
        "hardware_total_pcie_gib": round(total_gib, 6),
        "hardware_copy_s": round(copy_s, 6),
        "hardware_load_s": round(load_s, 6),
        "hardware_store_s": round(store_s, 6),
        "hardware_loads": loads,
        "hardware_stores": stores,
        "hardware_achieved_h2d_gib_per_s": round(h2d_gib / load_s, 3) if load_s > 0.0 else None,
        "hardware_achieved_d2h_gib_per_s": round(d2h_gib / store_s, 3) if store_s > 0.0 else None,
    }


def _fill_host_tensor_uniform_(flat: torch.Tensor, low: float = -0.2, high: float = 0.2, *, seed: int = 108) -> None:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    chunk_elems = 1 << 24  # 16M elements (~32 MiB BF16) per chunk
    for off in range(0, int(flat.numel()), chunk_elems):
        flat[off : off + chunk_elems].uniform_(low, high, generator=gen)


def _render_pcie_markdown(doc: Mapping[str, Any]) -> str:
    ring = doc["ring_window_ooc"]
    dense = doc["dense_ooc"]
    comp = doc.get("comparison") or {}
    lines = [
        "# Gate 108 Stage 3 (P3a) — Single-Block Out-of-Core `T_A = 1` PCIe Proof",
        "",
        f"- **Commit:** `{doc.get('commit')}`",
        f"- **Host / GPU:** `{doc.get('hostname')}` / `{doc.get('gpu_name')}`",
        f"- **Shape:** `N={doc['n_tokens']}, M={doc['m_copies']}, L={doc['unit_len']}, C={doc['channels']}, dtype={doc['dtype']}, direction={doc['direction']}`",
        f"- **Dense `S_d` / Orbit `S_d / M`:** `{doc['s_d_gib']} GiB` / `{doc['unit_gib']} GiB`",
        f"- **Allocator:** `{doc.get('allocator')}`",
        "",
        "| Variant | Status | T_A | Wall (s) | Page-Lock (s) | GPU Alloc (GiB) | GPU Res (GiB) | Pinned Host (GiB) | H2D (GiB) | D2H (GiB) | Total PCIe (GiB) | Pinned Leak |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `ring_window_ooc` | `{ring['status']}` | `{ring['t_a_sweeps']}` | {ring['wall_s']} | "
        f"{ring.get('page_lock_s')} | {ring['peak_gpu_alloc_gib']} | {ring['peak_gpu_res_gib']} | "
        f"{ring['peak_pinned_host_gib']} | {ring['logical_h2d_gib']} | {ring['logical_d2h_gib']} | "
        f"{ring['logical_total_pcie_gib']} | {ring['active_pinned_bytes_after']} |",
        f"| `dense_pair_stream_tiles` | `{dense['status']}` | `{dense.get('t_a_sweeps')}` | {dense.get('wall_s')} | "
        f"{dense.get('page_lock_s')} | {dense.get('peak_gpu_alloc_gib')} | {dense.get('peak_gpu_res_gib')} | "
        f"{dense.get('peak_pinned_host_gib')} | "
        f"{dense.get('hardware_h2d_gib', dense.get('projected_h2d_gib'))} | "
        f"{dense.get('hardware_d2h_gib', dense.get('projected_d2h_gib'))} | "
        f"{dense.get('hardware_total_pcie_gib', dense.get('projected_total_pcie_gib'))} | "
        f"{dense.get('active_pinned_bytes_after')} |",
        "",
    ]
    if comp:
        lines.extend([
            "## Paired Ratios",
            f"- **Speed ratio (`dense / ring`):** `{comp.get('ring_vs_dense_speed_ratio')}x` (times as fast as dense `pair_stream` `_tiles`)",
            f"- **PCIe reduction (`dense / ring`):** `{comp.get('pcie_reduction_ratio')}x`",
            f"- **Pinned Host RAM reduction (`dense / ring`):** `{comp.get('host_ram_reduction_ratio')}x`",
            f"- **GPU Peak Alloc VRAM reduction (`dense / ring`):** `{comp.get('gpu_vram_reduction_ratio')}x`",
            "",
        ])
    return "\n".join(lines)


def run_stage_pcie_16k_m2(args: argparse.Namespace) -> dict[str, Any]:
    """Run single-block 16k M=2 T_A=1 OOC Ring-Window PCIe proof paired with dense StreamFold _tiles."""
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"--device {args.device!r} requested CUDA, but CUDA is unavailable; no fallback")
    backend = g108_ring._validate_backend(str(args.backend), device)
    dt = torch.bfloat16 if str(args.dtype).lower() == "bf16" else torch.float32
    bmm_dt = dt if str(args.bmm_dtype).lower() == "auto" else (
        torch.bfloat16 if str(args.bmm_dtype).lower() == "bf16" else torch.float32
    )

    n_tokens = int(args.n_tokens)
    m_copies = int(args.m_copies)
    channels = int(args.channels)
    if n_tokens % m_copies != 0:
        raise ValueError(f"n_tokens ({n_tokens}) must be divisible by m_copies ({m_copies})")
    unit_len = n_tokens // m_copies
    outgoing = str(args.direction) == "outgoing"
    eff_cc = int(args.channel_chunk)
    eff_row_band = min(unit_len, int(args.row_band))
    elem_bytes = int(torch.empty((), dtype=dt).element_size())
    s_d_bytes = n_tokens * n_tokens * channels * elem_bytes
    unit_bytes = s_d_bytes // m_copies
    pin = device.type == "cuda"

    w = _make_trimul_weights(channels, device, dtype=torch.float32, seed=int(args.seed))
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    # Untimed kernel warm-up on a tiny shape so Triton/CuTe JIT compilation never contaminates timed 16k runs.
    warm_l = min(unit_len, 128)
    warm_n = m_copies * warm_l
    warm_cc = min(channels, eff_cc)
    warm_rb = min(warm_l, 64)
    warm_table = g108_ring.HostOrbitTable(m_copies, warm_l, channels, dt, row_band=warm_rb, pin=pin)
    try:
        warm_table.fill_uniform_(seed=1)
        g108_ring.orbit_trimul_ring_window_ooc(
            w, warm_table, outgoing=outgoing, fast_variance=True,
            device=device, bmm_dtype=bmm_dt, channel_chunk=warm_cc, row_band=warm_rb,
            backend=backend, residual=True, store_gate=bool(args.store_gate), pin=pin,
        )
    finally:
        warm_table.close()
    assert active_pinned_bytes() == 0

    if not args.skip_dense:
        warm_slab = min(warm_n, 64)
        warm_slab = max(16, (warm_slab // 16) * 16) if warm_n >= 16 else warm_n
        if backend == "torch" or (warm_n >= 16 and warm_n % 16 == 0):
            w_grid = HostGrid(warm_n, channels, dt, layout="rows", pin=pin)
            w_slabs = HostSlabs(warm_n, channels, dt, slab=warm_slab, pin=pin) if backend != "torch" else None
            try:
                w_stream = pair_stream.PairStream(w_grid, device, warm_slab, slabs=w_slabs)
                w_mask = torch.ones((warm_n, warm_n), device=device, dtype=dt)
                pair_stream.triangle_multiplication(
                    w_stream, w_mask, w, outgoing=outgoing, band_rows=None,
                    contraction="triton", backend=backend, fast_variance=True, slabs=w_slabs,
                )
                del w_mask, w_stream
            finally:
                if w_slabs is not None:
                    w_slabs.close()
                w_grid.close()
    assert active_pinned_bytes() == 0
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---------------- 1. Timed Ring-Window OOC (T_A = 1)
    # Pre-allocate and pin HostOrbitTable + HostRingScratchSlabs OUTSIDE t0..t1 (matching dense pair_stream)
    # so both arms measure steady-state compute + PCIe wall time symmetrically, while logging page_lock_s separately.
    telem_before = _query_gpu_telemetry() if device.type == "cuda" else None
    host_z = g108_ring.HostOrbitTable(m_copies, unit_len, channels, dt, row_band=eff_row_band, pin=pin)
    ring_scratch: g108_ring.HostRingScratchSlabs | None = None
    ring_rec_summary: dict[str, Any] | None = None
    try:
        ring_scratch = g108_ring.HostRingScratchSlabs(
            m_copies, unit_len, channels, dt,
            channel_chunk=eff_cc, row_band=eff_row_band, store_gate=bool(args.store_gate), pin=pin,
        )
        ring_page_lock_s = round(host_z.page_lock_s + ring_scratch.page_lock_s, 6)
        host_z.fill_uniform_(seed=int(args.seed))
        _reset_peak(device)
        rec = OffloadEventRecorder() if device.type == "cuda" else None
        prev_rec = set_offload_recorder(rec) if rec is not None else None
        try:
            _sync(device)
            t0 = time.perf_counter()
            _, ring_tel = g108_ring.orbit_trimul_ring_window_ooc(
                w,
                host_z,
                outgoing=outgoing,
                fast_variance=True,
                device=device,
                bmm_dtype=bmm_dt,
                channel_chunk=eff_cc,
                row_band=eff_row_band,
                backend=backend,
                residual=True,
                store_gate=bool(args.store_gate),
                pin=pin,
                scratch_slabs=ring_scratch,
                recorder_phase_prefix="ring_ooc",
            )
            _sync(device)
            ring_wall_s = time.perf_counter() - t0
        finally:
            if rec is not None:
                set_offload_recorder(prev_rec)
        ring_alloc_gib, ring_res_gib = _read_peaks(device)
        if rec is not None:
            ring_rec_summary = _summarize_ring_recorder(rec, "ring_ooc")
            hw_h2d = float(ring_rec_summary["hardware_h2d_gib"])
            hw_d2h = float(ring_rec_summary["hardware_d2h_gib"])
            if abs(hw_h2d - float(ring_tel["total_h2d_gib"])) > 1e-3:
                raise RuntimeError(
                    f"hardware H2D GiB ({hw_h2d}) != logical H2D GiB ({ring_tel['total_h2d_gib']})"
                )
            if abs(hw_d2h - float(ring_tel["total_d2h_gib"])) > 1e-3:
                raise RuntimeError(
                    f"hardware D2H GiB ({hw_d2h}) != logical D2H GiB ({ring_tel['total_d2h_gib']})"
                )
    finally:
        if ring_scratch is not None:
            ring_scratch.close()
        host_z.close()

    ring_pinned_after = active_pinned_bytes()
    if ring_pinned_after != 0:
        raise RuntimeError(f"Ring-Window OOC leaked pinned host memory: {ring_pinned_after} bytes")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ring_result: dict[str, Any] = {
        "status": "fit",
        "t_a_sweeps": int(ring_tel["t_a_sweeps"]),
        "wall_s": round(ring_wall_s, 4),
        "page_lock_s": ring_page_lock_s,
        "stage1_s": ring_tel["stage1_s"],
        "stage2_s": ring_tel["stage2_s"],
        "stage3_s": ring_tel["stage3_s"],
        "peak_gpu_alloc_gib": ring_alloc_gib,
        "peak_gpu_res_gib": ring_res_gib,
        "peak_pinned_host_gib": round(float(ring_tel["peak_pinned_bytes_observed"]) / GIB, 4),
        "slab_host_gib": round(float(ring_tel["peak_slab_bytes"]) / GIB, 4),
        "logical_h2d_gib": ring_tel["total_h2d_gib"],
        "logical_d2h_gib": ring_tel["total_d2h_gib"],
        "logical_total_pcie_gib": ring_tel["total_pcie_gib"],
        "pcie_multiple_of_unit": ring_tel["pcie_multiple_of_unit"],
        "logical_telemetry": ring_tel,
        "offload_events": ring_rec_summary,
        "active_pinned_bytes_after": ring_pinned_after,
    }

    # ---------------- 2. Paired Dense StreamFold Out-of-Core Comparison (with Host RAM Guard!)
    dense_host_est = estimate_dense_ooc_host_gib(n_tokens, channels, dt)
    ram_budget = detect_host_ram_budget_gib()
    safety_margin_gib = float(args.host_ram_safety_margin_gib)
    dense_required_gib = dense_host_est["total_pinned_host_gib"] + safety_margin_gib
    dense_tile_budget = args.dense_tile_a_budget_gib
    if dense_tile_budget is not None:
        dense_expected_ta = max(TILE_HALVES, math.ceil(float(s_d_bytes) / (float(dense_tile_budget) * GIB)))
    else:
        dense_expected_ta = TILE_HALVES
    proj_dense_h2d_gib = round(float((3 + dense_expected_ta) * s_d_bytes) / GIB, 4)
    proj_dense_d2h_gib = round(float(2 * s_d_bytes) / GIB, 4)
    proj_dense_total_gib = round(proj_dense_h2d_gib + proj_dense_d2h_gib, 4)

    dense_result: dict[str, Any]
    can_run_dense = not bool(args.skip_dense)
    skip_reason: str | None = "skip_dense_flag" if args.skip_dense else None
    if can_run_dense and ram_budget["effective_gib"] is not None:
        if float(ram_budget["effective_gib"]) < dense_required_gib:
            can_run_dense = False
            skip_reason = (
                f"host_ram_guard: effective={ram_budget['effective_gib']} GiB "
                f"({ram_budget['source']}) < required={dense_required_gib:.2f} GiB "
                f"(dense_pinned={dense_host_est['total_pinned_host_gib']} + margin={safety_margin_gib})"
            )

    if not can_run_dense:
        dense_result = {
            "status": "skipped",
            "skip_reason": skip_reason,
            "t_a_sweeps": dense_expected_ta,
            "host_ram_budget": ram_budget,
            "dense_host_estimate": dense_host_est,
            "projected_h2d_gib": proj_dense_h2d_gib,
            "projected_d2h_gib": proj_dense_d2h_gib,
            "projected_total_pcie_gib": proj_dense_total_gib,
            "active_pinned_bytes_after": active_pinned_bytes(),
        }
    else:
        dense_slab = min(n_tokens, int(args.dense_slab_tokens))
        use_tiles = backend != "torch"
        grid = HostGrid(n_tokens, channels, dt, layout="rows", pin=pin)
        slabs: HostSlabs | None = None
        dense_rec_summary: dict[str, Any] | None = None
        dense_items_summary: dict[str, Any] = {}
        try:
            slabs = HostSlabs(n_tokens, channels, dt, slab=dense_slab, pin=pin) if use_tiles else None
            dense_page_lock_s = round(float(grid.register_s) + (0.0 if slabs is None else float(slabs.register_s)), 6)
            assert grid.data is not None
            _fill_host_tensor_uniform_(grid.data, seed=int(args.seed) + 1)
            dense_peak_pinned = active_pinned_bytes()
            pair_mask = torch.ones((n_tokens, n_tokens), device=device, dtype=dt)
            stream = pair_stream.PairStream(grid, device, dense_slab, slabs=slabs)
            _reset_peak(device)
            rec_d = OffloadEventRecorder() if device.type == "cuda" else None
            prev_rec_d = set_offload_recorder(rec_d) if rec_d is not None else None
            try:
                if rec_d is not None:
                    _sync(device)
                    rec_d.phase("dense_ooc")
                _sync(device)
                t_d0 = time.perf_counter()
                pair_stream.triangle_multiplication(
                    stream,
                    pair_mask,
                    w,
                    outgoing=outgoing,
                    band_rows=None,
                    contraction="triton",
                    backend=backend,
                    fast_variance=True,
                    slabs=slabs,
                    tile_a_budget_gib=dense_tile_budget,
                )
                _sync(device)
                dense_wall_s = time.perf_counter() - t_d0
            finally:
                if rec_d is not None:
                    set_offload_recorder(prev_rec_d)
            dense_alloc_gib, dense_res_gib = _read_peaks(device)
            del pair_mask, stream
            if rec_d is not None:
                s_d = rec_d.summary().get("dense_ooc", {})
                items_d = rec_d.items().get("dense_ooc", {})
                dense_rec_summary = {
                    "gib_loaded": round(float(s_d.get("gib_loaded", 0.0)), 6),
                    "gib_stored": round(float(s_d.get("gib_stored", 0.0)), 6),
                    "copy_s": round(float(s_d.get("copy_s", 0.0)), 6),
                    "load_s": round(float(s_d.get("load_s", 0.0)), 6),
                    "store_s": round(float(s_d.get("store_s", 0.0)), 6),
                    "loads": int(s_d.get("loads", 0)),
                    "stores": int(s_d.get("stores", 0)),
                }
                for (it, kd), val in items_d.items():
                    dense_items_summary[f"{it}_{kd}"] = {
                        "copies": int(val["copies"]),
                        "gib": round(float(val["gib"]), 6),
                        "copy_s": round(float(val["copy_s"]), 6),
                        "gib_per_s": round(float(val["gib_per_s"]), 3) if math.isfinite(float(val["gib_per_s"])) else None,
                    }
        finally:
            if slabs is not None:
                slabs.close()
            grid.close()

        dense_pinned_after = active_pinned_bytes()
        if dense_pinned_after != 0:
            raise RuntimeError(f"Dense OOC leaked pinned host memory: {dense_pinned_after} bytes")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        hw_d_h2d = dense_rec_summary["gib_loaded"] if dense_rec_summary else proj_dense_h2d_gib
        hw_d_d2h = dense_rec_summary["gib_stored"] if dense_rec_summary else proj_dense_d2h_gib
        hw_d_tot = round(float(hw_d_h2d) + float(hw_d_d2h), 6)
        slab_load_gib = dense_items_summary.get("slab_load", {}).get("gib")
        measured_ta = (
            round(float(slab_load_gib) / (float(s_d_bytes) / GIB), 4)
            if slab_load_gib is not None and s_d_bytes > 0
            else dense_expected_ta
        )
        dense_result = {
            "status": "fit",
            "t_a_sweeps": measured_ta,
            "expected_t_a_sweeps": dense_expected_ta,
            "tile_a_budget_gib": dense_tile_budget,
            "slab_tokens": dense_slab,
            "wall_s": round(dense_wall_s, 4),
            "page_lock_s": dense_page_lock_s,
            "peak_gpu_alloc_gib": dense_alloc_gib,
            "peak_gpu_res_gib": dense_res_gib,
            "peak_pinned_host_gib": round(float(dense_peak_pinned) / GIB, 4),
            "hardware_h2d_gib": hw_d_h2d,
            "hardware_d2h_gib": hw_d_d2h,
            "hardware_total_pcie_gib": hw_d_tot,
            "projected_h2d_gib": proj_dense_h2d_gib,
            "projected_d2h_gib": proj_dense_d2h_gib,
            "projected_total_pcie_gib": proj_dense_total_gib,
            "offload_events": dense_rec_summary,
            "offload_items": dense_items_summary,
            "host_ram_budget": ram_budget,
            "active_pinned_bytes_after": dense_pinned_after,
        }

    telem_after = _query_gpu_telemetry() if device.type == "cuda" else None
    comparison: dict[str, Any] = {}
    if dense_result.get("status") == "fit":
        d_wall = float(dense_result["wall_s"])
        r_wall = float(ring_result["wall_s"])
        d_pcie = float(dense_result["hardware_total_pcie_gib"])
        r_pcie = float(ring_result["logical_total_pcie_gib"])
        d_host = float(dense_result["peak_pinned_host_gib"])
        r_host = float(ring_result["peak_pinned_host_gib"])
        d_gpu = dense_result.get("peak_gpu_alloc_gib")
        r_gpu = ring_result.get("peak_gpu_alloc_gib")
        comparison = {
            "ring_vs_dense_speed_ratio": round(d_wall / r_wall, 4) if r_wall > 0.0 else None,
            "pcie_reduction_ratio": round(d_pcie / r_pcie, 4) if r_pcie > 0.0 else None,
            "host_ram_reduction_ratio": round(d_host / r_host, 4) if r_host > 0.0 else None,
            "gpu_vram_reduction_ratio": (
                round(float(d_gpu) / float(r_gpu), 4)
                if (d_gpu is not None and r_gpu is not None and float(r_gpu) > 0.0)
                else None
            ),
        }

    doc: dict[str, Any] = {
        "gate": "gate108_pcie_16k_m2",
        "status": "PASS",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "device": str(device),
        "backend": backend,
        "dtype": str(dt).removeprefix("torch."),
        "bmm_dtype": str(bmm_dt).removeprefix("torch."),
        "direction": str(args.direction),
        "n_tokens": n_tokens,
        "m_copies": m_copies,
        "unit_len": unit_len,
        "channels": channels,
        "channel_chunk": eff_cc,
        "row_band": eff_row_band,
        "store_gate": bool(args.store_gate),
        "warmup_shape": {"n_tokens": warm_n, "m_copies": m_copies, "unit_len": warm_l, "channels": channels},
        "s_d_gib": round(float(s_d_bytes) / GIB, 4),
        "unit_gib": round(float(unit_bytes) / GIB, 4),
        "ring_window_ooc": ring_result,
        "dense_ooc": dense_result,
        "ring_page_lock_s": ring_result.get("page_lock_s"),
        "dense_page_lock_s": dense_result.get("page_lock_s"),
        "comparison": comparison,
        "gpu_telemetry_before": telem_before,
        "gpu_telemetry_after": telem_after,
        "active_pinned_bytes_after": active_pinned_bytes(),
    }
    if args.out is not None:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate108_pcie_16k_m2.json", doc)
        (out_dir / "gate108_pcie_16k_m2.md").write_text(_render_pcie_markdown(doc), encoding="utf-8")
    print(json.dumps(doc, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ Stage: ab_trimul_gpu (Paired Alternating A/B)


def _render_ab_markdown(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 108 Stage 3 (P3a) — Paired Alternating A/B TriMul (`ring_window` vs `fft`)",
        "",
        f"- **Commit:** `{doc.get('commit')}`",
        f"- **Host / GPU:** `{doc.get('hostname')}` / `{doc.get('gpu_name')}`",
        f"- **Backend / Dtype / bmm_dtype / cc:** `{doc.get('backend')}` / `{doc.get('dtype')}` / `{doc.get('bmm_dtype')}` / `{doc.get('channel_chunk')}`",
        f"- **Warm-up / Repeats:** `{doc.get('warmup')}` pairs (both orders) / `{doc.get('repeats')}` alternating rounds",
        "",
        "| Shape | Dir | M / L | Parity rel_rmse | FFT Med (ms) | FFT Spread (ms) | Ring Med (ms) | Ring Spread (ms) | Ring vs FFT | Unresolved | Drop-1 Flip | FFT Alloc (GiB) | Ring Alloc (GiB) | SM Clock Med (MHz) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for r in doc.get("rows") or []:
        f_st = r["timing_fft"]
        rw_st = r["timing_ring_window"]
        gt = r["gpu_telemetry_summary"]
        lines.append(
            f"| `{r['shape']}` | `{r['direction']}` | `{r['m_copies']}/{r['unit_len']}` | "
            f"{r['parity']['rel_rmse']:.3e} | {f_st['median_ms']} | {f_st['spread_ms']} | "
            f"{rw_st['median_ms']} | {rw_st['spread_ms']} | `{r['ring_vs_fft_speed_ratio']}x` | "
            f"{'yes' if r['gap_unresolved_within_spread'] else 'no'} | "
            f"{'yes' if r['drop_first_changes_verdict'] else 'no'} | "
            f"{r['peak_alloc_gib_fft']} | {r['peak_alloc_gib_ring_window']} | "
            f"{gt.get('sm_clock_mhz_median')} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_stage_ab_trimul_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Paired alternating A/B TriMul timing (ring_window vs fft) compliant with gpu-ab-kernel-timing."""
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"--device {args.device!r} requested CUDA, but CUDA is unavailable; no fallback")
    backend = g108_ring._validate_backend(str(args.backend), device)
    dt = torch.bfloat16 if str(args.dtype).lower() == "bf16" else torch.float32
    bmm_dt = dt if str(args.bmm_dtype).lower() == "auto" else (
        torch.bfloat16 if str(args.bmm_dtype).lower() == "bf16" else torch.float32
    )
    shapes = _split_items(args.shapes)
    directions = _split_items(args.directions)
    for sh in shapes:
        if sh not in AB_SHAPE_SPECS:
            raise ValueError(f"unknown shape {sh!r}; expected one of {tuple(AB_SHAPE_SPECS)}")
    for d in directions:
        if d not in DEFAULT_DIRECTIONS:
            raise ValueError(f"unknown direction {d!r}; expected one of {DEFAULT_DIRECTIONS}")

    warmup = max(1, int(args.warmup))
    repeats = max(1, int(args.repeats))
    cc = int(args.channel_chunk)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    rows: list[dict[str, Any]] = []
    for sh in shapes:
        spec = AB_SHAPE_SPECS[sh]
        m_copies = int(spec["m_copies"])
        unit_len = int(spec["unit_len"])
        channels = int(spec["channels"])
        w = _make_trimul_weights(channels, device, dtype=torch.float32, seed=int(args.seed) + m_copies)
        g = torch.Generator(device="cpu").manual_seed(int(args.seed) + unit_len)
        z_init = (torch.randn((m_copies, unit_len, unit_len, channels), generator=g, dtype=torch.float32) * 0.25).to(
            device=device, dtype=dt,
        )
        z_work = torch.empty_like(z_init)

        for direction in directions:
            outgoing = direction == "outgoing"

            def _call_fft(
                buf: torch.Tensor,
                *,
                w_cur: TriangleMultiplicationWeights = w,
                is_out: bool = outgoing,
            ) -> torch.Tensor:
                return gate103.orbit_trimul_fft_fast(
                    w_cur, buf, outgoing=is_out, fast_variance=True,
                    bmm_dtype=bmm_dt, channel_chunk=cc, backend=backend,
                )

            def _call_ring(
                buf: torch.Tensor,
                *,
                w_cur: TriangleMultiplicationWeights = w,
                is_out: bool = outgoing,
            ) -> torch.Tensor:
                return g108_ring.orbit_trimul_ring_window(
                    w_cur, buf, outgoing=is_out, fast_variance=True,
                    bmm_dtype=bmm_dt, channel_chunk=cc, backend=backend,
                )

            # 1. Pre-check parity on exact timed inputs
            z_fft_ref = z_init.clone()
            _call_fft(z_fft_ref)
            z_ring_ref = z_init.clone()
            _call_ring(z_ring_ref)
            _sync(device)
            if not (bool(z_fft_ref.isfinite().all().item()) and bool(z_ring_ref.isfinite().all().item())):
                raise RuntimeError(f"nonfinite output on {sh}/{direction}")
            parity = _error_metrics(z_ring_ref, z_fft_ref)
            del z_fft_ref, z_ring_ref

            # 2. Per-case untimed warm-up in BOTH orders (gpu-ab-kernel-timing)
            for _ in range(warmup):
                z_work.copy_(z_init)
                _call_fft(z_work)
                z_work.copy_(z_init)
                _call_ring(z_work)
                z_work.copy_(z_init)
                _call_ring(z_work)
                z_work.copy_(z_init)
                _call_fft(z_work)
            _sync(device)

            # 3. Dedicated post-warmup peak memory capture per variant
            _reset_peak(device)
            z_work.copy_(z_init)
            _call_fft(z_work)
            peak_alloc_fft, peak_res_fft = _read_peaks(device)

            _reset_peak(device)
            z_work.copy_(z_init)
            _call_ring(z_work)
            peak_alloc_ring, peak_res_ring = _read_peaks(device)

            # 4. Alternating timed rounds with per-round GPU telemetry
            fft_ms: list[float] = []
            ring_ms: list[float] = []
            telem_samples: list[dict[str, Any]] = []
            resolved_order: list[str] = []
            for r in range(repeats):
                order = ("fft", "ring_window") if (r % 2 == 0) else ("ring_window", "fft")
                for variant in order:
                    resolved_order.append(variant)
                    z_work.copy_(z_init)
                    _sync(device)
                    t0 = time.perf_counter()
                    if variant == "fft":
                        _call_fft(z_work)
                    else:
                        _call_ring(z_work)
                    _sync(device)
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    if variant == "fft":
                        fft_ms.append(dt_ms)
                    else:
                        ring_ms.append(dt_ms)
                if device.type == "cuda":
                    telem_samples.append(_query_gpu_telemetry())

            fft_stats = _round_stats(fft_ms)
            ring_stats = _round_stats(ring_ms)
            f_med = float(fft_stats["median_ms"])
            r_med = float(ring_stats["median_ms"])
            f_drop = float(fft_stats["median_ms_drop_first"])
            r_drop = float(ring_stats["median_ms_drop_first"])
            speed_ratio = round(f_med / r_med, 4) if r_med > 0.0 else None
            speed_ratio_drop = round(f_drop / r_drop, 4) if r_drop > 0.0 else None
            unresolved = abs(r_med - f_med) <= max(float(fft_stats["spread_ms"]), float(ring_stats["spread_ms"]))
            verdict_full = "ring_faster" if r_med < f_med else "fft_faster"
            verdict_drop = "ring_faster" if r_drop < f_drop else "fft_faster"

            rows.append({
                "shape": sh,
                "direction": direction,
                "n_tokens": int(spec["n_tokens"]),
                "m_copies": m_copies,
                "unit_len": unit_len,
                "channels": channels,
                "channel_chunk": cc,
                "parity": {"max_abs": round(parity["max_abs"], 6), "rel_rmse": round(parity["rel_rmse"], 6)},
                "warmup_pairs": warmup,
                "resolved_order": resolved_order,
                "timing_fft": fft_stats,
                "timing_ring_window": ring_stats,
                "ring_vs_fft_speed_ratio": speed_ratio,
                "ring_vs_fft_speed_ratio_drop_first": speed_ratio_drop,
                "gap_unresolved_within_spread": unresolved,
                "drop_first_changes_verdict": verdict_full != verdict_drop,
                "peak_alloc_gib_fft": peak_alloc_fft,
                "peak_res_gib_fft": peak_res_fft,
                "peak_alloc_gib_ring_window": peak_alloc_ring,
                "peak_res_gib_ring_window": peak_res_ring,
                "gpu_telemetry_summary": _summarize_gpu_telemetry(telem_samples),
                "gpu_telemetry_samples": telem_samples,
            })

        del w, z_init, z_work
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    doc: dict[str, Any] = {
        "gate": "gate108_ab_trimul_gpu",
        "status": "PASS",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "device": str(device),
        "backend": backend,
        "dtype": str(dt).removeprefix("torch."),
        "bmm_dtype": str(bmm_dt).removeprefix("torch."),
        "channel_chunk": cc,
        "warmup": warmup,
        "repeats": repeats,
        "rows": rows,
    }
    if args.out is not None:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate108_ab_trimul_gpu.json", doc)
        (out_dir / "gate108_ab_trimul_gpu.md").write_text(_render_ab_markdown(doc), encoding="utf-8")
    print(json.dumps(doc, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 108 Stage 3 (P3a): Pure-CS Ring-Window TriMul Self-Check, 16k M=2 PCIe Proof, and A/B Probe",
    )
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backend", default="cute", choices=("cute", "triton", "torch"))
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--bmm-dtype", default="bf16", choices=("bf16", "fp32", "auto"))
    p.add_argument("--channel-chunk", type=int, default=None)
    p.add_argument("--seed", type=int, default=108)
    # pcie_16k_m2 args
    p.add_argument("--n-tokens", type=int, default=16384)
    p.add_argument("--m-copies", type=int, default=2)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--row-band", type=int, default=g108_ring.DEFAULT_OOC_ROW_BAND)
    p.add_argument("--direction", default="outgoing", choices=DEFAULT_DIRECTIONS)
    p.add_argument("--store-gate", action="store_true")
    p.add_argument("--skip-dense", action="store_true")
    p.add_argument("--dense-slab-tokens", type=int, default=TILE_SLAB_TOKENS)
    p.add_argument("--dense-tile-a-budget-gib", type=float, default=None)
    p.add_argument("--host-ram-safety-margin-gib", type=float, default=16.0)
    # ab_trimul_gpu args
    p.add_argument("--shapes", default=",".join(DEFAULT_AB_SHAPES))
    p.add_argument("--directions", default=",".join(DEFAULT_DIRECTIONS))
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=15)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.channel_chunk is None:
        args.channel_chunk = (
            g108_ring.DEFAULT_OOC_CHANNEL_CHUNK
            if args.stage == "pcie_16k_m2"
            else g108_ring.DEFAULT_RING_CHANNEL_CHUNK
        )
    if args.stage == "pcie_16k_m2":
        run_stage_pcie_16k_m2(args)
        return 0
    if args.stage == "ab_trimul_gpu":
        run_stage_ab_trimul_gpu(args)
        return 0
    raise ValueError(f"unsupported stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
