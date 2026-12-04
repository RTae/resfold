"""Measure Host-GPU PCIe communication overhead across Trunk Z and Diffusion L.

Addresses four core systems metrics separately for Trunk Z (read-write H2D+D2H bands)
and Diffusion L (read-only sparse 3D H2D slabs + GPU/host base comparison):
  1. Volume moved (``h2d_gib``, ``d2h_gib``, ``total_gib``).
  2. Achieved transfer bandwidth (``GiB/s`` and ``% of same-job PCIe ceiling``).
  3. Exact time attribution (``compute_s``, ``quant_s``, ``cpu_pack_s``, ``exposed_wait_s``).
  4. Asynchronous overlap (``overlap_pct`` plus explicit overlap-ON vs overlap-OFF arms).

Runs cleanly on CPU (``--device cpu --backend torch``) for unit tests and on an exclusive
Slurm GPU card (e.g., ``fuse3`` RTX PRO 6000 ``38:00.0``) for real ``2k`` to ``10k`` hardware runs.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.run.resfold_benchmark import summarize_communication  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.packed_bias_attention import packed_bias_attention  # noqa: E402
from src.ops.weights import (  # noqa: E402
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from src.runtime import offload_events  # noqa: E402
from src.runtime.constants import GIB  # noqa: E402
from src.runtime.host_grid import HostGrid, HostStack, read_slices, slice_buffers  # noqa: E402
from src.runtime.packed_logits import PackedLogitCache, PackedLogitSession, PackedLogitWriter  # noqa: E402
from src.runtime.pair_stream import PairStream  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.runtime.residual_pair_stream import ResidualPairStream  # noqa: E402
from src.stacks import gpu as gpu_stacks  # noqa: E402
from src.stacks import host as host_stacks  # noqa: E402
from src.stacks.conventions import TrunkConventions  # noqa: E402
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights  # noqa: E402

DEFAULT_TRUNK_ARMS = (
    "bf16_resident",
    "bf16_offload",
    "bf16_offload_no_overlap",
    "mxfp8_i4lo",
    "mxfp8_i4lo_no_overlap",
    "int4_i8lo",
)

DEFAULT_DIFF_ARMS = (
    "bf16_resident",
    "bf16_offload",
    "bf16_offload_no_overlap",
    "int4_gpu",
    "u2max_3d",
    "u2max_3d_no_overlap",
    "head_mixed",
)

AF3_TRUNK_CONVENTIONS = TrunkConventions(
    triangle_multiplication_fast_variance=True,
    triangle_attention_fast_variance=True,
    key_mask_swapped=True,
    bias_from_untransposed=True,
    triangle_mask_mode="where",
    transition_fast_variance=True,
    single_logits_fast_variance=True,
    single_attention_fast_variance=False,
    single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=True,
    outer_product_mean_normalization="bias_then_divide",
    msa_attention_fast_variance=True,
    msa_mask_mode="max_additive",
    msa_transition_masked=False,
    skip_last_msa_update=False,
    msa_block_order="opm_first",
)

AF3_BLOCKS = 48
AF3_PASSES = 11
DIFF_LOW_NOISE_STEPS = 68
DIFF_HIGH_NOISE_STEPS = 132

_CSV_FIELDS = (
    "part",
    "arm",
    "tokens",
    "status",
    "noise_regime",
    "overlap",
    "wall_median_s",
    "wall_spread_pct",
    "compute_s",
    "quant_s",
    "cpu_pack_s",
    "exposed_wait_s",
    "wait_pct_of_wall",
    "quant_pct_of_wall",
    "cpu_pack_pct_of_wall",
    "h2d_gib",
    "d2h_gib",
    "total_gib",
    "copy_s",
    "h2d_gib_per_s",
    "d2h_gib_per_s",
    "h2d_util_pct",
    "d2h_util_pct",
    "overlap_pct",
    "peak_allocated_gib",
    "peak_reserved_gib",
    "gpu_state_gib",
    "host_state_gib",
    "active_tile_frac",
)


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=REPO,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _nvidia_smi_target(idx: int) -> str:
    """Resolve PyTorch local device index to the physical nvidia-smi GPU selector."""
    card_bus = os.environ.get("SF_CARD_BUS", "").strip()
    if idx == 0 and card_bus:
        return card_bus
    visible = [tok.strip() for tok in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if tok.strip()]
    if 0 <= idx < len(visible):
        return visible[idx]
    return str(idx)


def _nvidia_smi_hw(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {
            "device": "cpu",
            "gpu_name": "CPU",
            "pci_bus": None,
            "pcie_gen_current": None,
            "pcie_gen_max": None,
            "pcie_width_current": None,
            "pcie_width_max": None,
            "allocator": "cpu",
        }
    idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(idx)
    info: dict[str, Any] = {
        "device": f"cuda:{idx}",
        "gpu_name": str(props.name),
        "total_vram_gib": round(float(props.total_memory) / GIB, 3),
        "pci_bus": os.environ.get("SF_CARD_BUS"),
        "pcie_gen_current": None,
        "pcie_gen_max": None,
        "pcie_width_current": None,
        "pcie_width_max": None,
        "allocator": torch.cuda.get_allocator_backend() if hasattr(torch.cuda, "get_allocator_backend") else "default",
    }
    try:
        q = "pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
        out = subprocess.run(
            ["nvidia-smi", "-i", _nvidia_smi_target(idx), f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) == 5:
            info["pci_bus"] = parts[0]
            info["pcie_gen_current"] = int(parts[1])
            info["pcie_gen_max"] = int(parts[2])
            info["pcie_width_current"] = int(parts[3])
            info["pcie_width_max"] = int(parts[4])
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return info


def _spread_pct(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    med = statistics.median(vals)
    if med <= 0:
        return 0.0
    return round(100.0 * (max(vals) - min(vals)) / med, 4)


def _med(vals: Sequence[float | None], digits: int = 6) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return round(statistics.median(clean), digits)


def measure_pcie_ceiling(
    device: torch.device,
    *,
    probe_mib: int = 1024,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure pinned H2D and D2H PCIe bandwidth ceiling on ``device`` (no-op on CPU)."""
    if device.type != "cuda":
        return {
            "enabled": False,
            "probe_gib": 0.0,
            "h2d_gib_per_s": None,
            "d2h_gib_per_s": None,
            "h2d_rates_gib_per_s": [],
            "d2h_rates_gib_per_s": [],
        }
    nbytes = int(probe_mib) * (1024**2)
    gib = float(nbytes) / GIB
    host_buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    dev_buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
    try:
        for _ in range(max(1, warmup)):
            dev_buf.copy_(host_buf, non_blocking=True)
            host_buf.copy_(dev_buf, non_blocking=True)
        _sync_device(device)

        h2d_rates: list[float] = []
        d2h_rates: list[float] = []
        for direction, rates in (("h2d", h2d_rates), ("d2h", d2h_rates)):
            for _ in range(max(1, repeats)):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                _sync_device(device)
                ev0.record()
                if direction == "h2d":
                    dev_buf.copy_(host_buf, non_blocking=True)
                else:
                    host_buf.copy_(dev_buf, non_blocking=True)
                ev1.record()
                _sync_device(device)
                dt = ev0.elapsed_time(ev1) / 1e3
                if dt > 0:
                    rates.append(round(gib / dt, 4))
        return {
            "enabled": True,
            "probe_gib": round(gib, 4),
            "h2d_gib_per_s": _med(h2d_rates, 4),
            "d2h_gib_per_s": _med(d2h_rates, 4),
            "h2d_rates_gib_per_s": h2d_rates,
            "d2h_rates_gib_per_s": d2h_rates,
        }
    finally:
        del host_buf, dev_buf
        _cleanup_cuda(device)


def _make_pairformer_weights(
    device: torch.device,
    *,
    cz: int = 128,
    cs: int = 384,
    tri_heads: int = 4,
    tri_dim: int = 32,
    single_heads: int = 16,
    single_dim: int = 24,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 17,
) -> PairformerBlockWeights:
    gen = torch.Generator().manual_seed(seed)

    def _w(*shape: int, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(device=device, dtype=dtype)

    def _ones(n: int) -> torch.Tensor:
        return torch.ones(n, device=device, dtype=dtype)

    def _zeros(n: int) -> torch.Tensor:
        return torch.zeros(n, device=device, dtype=dtype)

    def _trimul() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=_ones(cz),
            ln_offset=_zeros(cz),
            w_projection=_w(cz, 2 * cz),
            w_gate=_w(cz, 2 * cz),
            center_scale=_ones(cz),
            center_offset=_zeros(cz),
            w_output=_w(cz, cz),
            w_gating=_w(cz, cz),
        )

    def _triatt() -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=_ones(cz),
            norm_offset=_zeros(cz),
            pair_bias=_w(cz, tri_heads),
            q=_w(cz, tri_heads * tri_dim),
            k=_w(cz, tri_heads * tri_dim),
            v=_w(cz, tri_heads * tri_dim),
            gate=_w(cz, tri_heads * tri_dim),
            output=_w(tri_heads * tri_dim, cz),
            num_heads=tri_heads,
        )

    def _trans(c: int, mult: int = 4) -> TransitionWeights:
        return TransitionWeights(
            norm_scale=_ones(c),
            norm_offset=_zeros(c),
            glu=_w(c, 2, mult * c),
            output=_w(mult * c, c),
        )

    pair = PairUpdateWeights(
        triangle_multiplication_outgoing=_trimul(),
        triangle_multiplication_incoming=_trimul(),
        triangle_attention_starting=_triatt(),
        triangle_attention_ending=_triatt(),
        pair_transition=_trans(cz, 4),
    )
    return PairformerBlockWeights(
        pair=pair,
        single_pair_logits=PairLogitsWeights(
            norm_scale=_ones(cz), norm_offset=_zeros(cz), projection=_w(cz, single_heads)
        ),
        single_attention=PairBiasAttentionWeights(
            norm_scale=_ones(cs),
            norm_offset=_zeros(cs),
            q=_w(cs, single_heads * single_dim),
            q_bias=_w(single_heads * single_dim),
            k=_w(cs, single_heads * single_dim),
            v=_w(cs, single_heads * single_dim),
            gate=_w(cs, single_heads * single_dim),
            output=_w(single_heads * single_dim, cs),
            num_heads=single_heads,
        ),
        single_transition=_trans(cs, 4),
    )


def _summarize_phase_runs(
    wall_list: list[float],
    comm_list: list[dict[str, Any]],
    *,
    phase_key: str,
    peak_alloc_gib: float,
    peak_resv_gib: float,
    gpu_state_gib: float,
    host_state_gib: float,
) -> dict[str, Any]:
    wall_med = _med(wall_list, 6) or 0.0
    quant_vals: list[float] = []
    cpu_vals: list[float] = []
    wait_vals: list[float] = []
    comp_vals: list[float] = []
    h2d_vals: list[float] = []
    d2h_vals: list[float] = []
    tot_vals: list[float] = []
    copy_vals: list[float] = []
    h2d_rates: list[float | None] = []
    d2h_rates: list[float | None] = []
    h2d_utils: list[float | None] = []
    d2h_utils: list[float | None] = []
    ov_vals: list[float | None] = []
    tile_vals: list[float | None] = []

    for w, cm in zip(wall_list, comm_list, strict=True):
        ph = (cm.get("by_phase") or {}).get(phase_key, cm)
        q_s = float(ph.get("quant_s") or 0.0)
        c_s = float(ph.get("cpu_pack_s") or 0.0)
        e_s = float(ph.get("exposed_wait_s") or 0.0)
        quant_vals.append(q_s)
        cpu_vals.append(c_s)
        wait_vals.append(e_s)
        comp_vals.append(max(0.0, float(w) - q_s - c_s - e_s))
        h2d_vals.append(float(ph.get("h2d_gib") or 0.0))
        d2h_vals.append(float(ph.get("d2h_gib") or 0.0))
        tot_vals.append(float(ph.get("total_gib") or 0.0))
        copy_vals.append(float(ph.get("copy_s") or 0.0))
        h2d_rates.append(ph.get("h2d_gib_per_s"))
        d2h_rates.append(ph.get("d2h_gib_per_s"))
        h2d_utils.append(ph.get("h2d_util_pct"))
        d2h_utils.append(ph.get("d2h_util_pct"))
        ov_vals.append(ph.get("overlap_pct"))
        tile_vals.append(cm.get("diffusion_active_tile_frac"))

    q_med = _med(quant_vals, 6) or 0.0
    cpu_med = _med(cpu_vals, 6) or 0.0
    e_med = _med(wait_vals, 6) or 0.0
    comp_med = _med(comp_vals, 6) or 0.0
    return {
        "status": "fit",
        "wall_median_s": wall_med,
        "wall_min_s": round(min(wall_list), 6),
        "wall_max_s": round(max(wall_list), 6),
        "wall_spread_pct": _spread_pct(wall_list),
        "compute_s": comp_med,
        "quant_s": q_med,
        "cpu_pack_s": cpu_med,
        "exposed_wait_s": e_med,
        "wait_pct_of_wall": round(100.0 * e_med / wall_med, 4) if wall_med > 0 else None,
        "quant_pct_of_wall": round(100.0 * q_med / wall_med, 4) if wall_med > 0 else None,
        "cpu_pack_pct_of_wall": round(100.0 * cpu_med / wall_med, 4) if wall_med > 0 else None,
        "h2d_gib": _med(h2d_vals, 6),
        "d2h_gib": _med(d2h_vals, 6),
        "total_gib": _med(tot_vals, 6),
        "copy_s": _med(copy_vals, 6),
        "h2d_gib_per_s": _med(h2d_rates, 4),
        "d2h_gib_per_s": _med(d2h_rates, 4),
        "h2d_util_pct": _med(h2d_utils, 4),
        "d2h_util_pct": _med(d2h_utils, 4),
        "overlap_pct": _med(ov_vals, 4),
        "peak_allocated_gib": round(peak_alloc_gib, 4),
        "peak_reserved_gib": round(peak_resv_gib, 4),
        "gpu_state_gib": round(gpu_state_gib, 4),
        "host_state_gib": round(host_state_gib, 4),
        "active_tile_frac": _med(tile_vals, 6),
    }


def benchmark_trunk_arm(
    n: int,
    arm: str,
    device: torch.device,
    backend: str,
    *,
    band_rows: int,
    trimul_band: int,
    warmup: int,
    repeats: int,
    pcie_peak: Mapping[str, Any],
) -> dict[str, Any]:
    """Benchmark 1 AF3 Pairformer block communication & quant overhead for ``arm`` at length ``n``."""
    cz = 128
    cs = 384
    pin = device.type == "cuda"
    bf16 = torch.bfloat16
    policy = FastPolicy(backend=backend, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
    single_heads = 16
    single_dim = cs // single_heads

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    weights = None
    pair_tensor = None
    pair_mask = None
    single = None
    seq_mask = None
    grid = None
    stream: PairStream | ResidualPairStream | None = None

    try:
        weights = _make_pairformer_weights(
            device, cz=cz, cs=cs, tri_heads=4, tri_dim=min(32, cz // 4),
            single_heads=single_heads, single_dim=single_dim, dtype=bf16,
        )
        pair_mask = torch.ones((n, n), device=device, dtype=torch.bool)
        single = torch.randn((n, cs), device=device, dtype=bf16) * 0.1
        seq_mask = torch.ones(n, device=device, dtype=torch.bool)

        if arm == "bf16_resident":
            overlap = True
            pair_tensor = torch.randn((n, n, cz), device=device, dtype=bf16) * 0.1
            gpu_state_gib = pair_tensor.nbytes / GIB
            host_state_gib = 0.0

            def _run_once() -> None:
                nonlocal pair_tensor, single
                assert pair_tensor is not None
                pair_tensor, single = gpu_stacks.pairformer_iteration(
                    weights, pair_tensor, pair_mask, single, seq_mask,
                    policy=policy, conventions=AF3_TRUNK_CONVENTIONS, inplace=True,
                )

        elif arm in ("bf16_offload", "bf16_offload_no_overlap"):
            overlap = arm == "bf16_offload"
            depth = 1 if overlap else 0
            grid = HostGrid(n, cz, bf16, pin=pin)
            init_slice = torch.randn((min(n, band_rows), n, cz), device="cpu", dtype=bf16) * 0.1
            for r0 in range(0, n, band_rows):
                r1 = min(n, r0 + band_rows)
                grid.store("rows", r0, r1, init_slice[: r1 - r0])
            del init_slice
            stream = PairStream(grid, device, band_rows, prefetch_depth=depth)
            gpu_state_gib = 0.0
            host_state_gib = grid.nbytes / GIB

            def _run_once() -> None:
                nonlocal single
                assert stream is not None
                _, single = host_stacks.pairformer_iteration(
                    weights, stream, pair_mask, single, seq_mask,
                    policy=policy, conventions=AF3_TRUNK_CONVENTIONS, chained=True,
                )

        elif arm in ("mxfp8_i4lo", "mxfp8_i4lo_no_overlap", "int4_i8lo"):
            fmt = "int4_i8lo" if arm == "int4_i8lo" else "mxfp8_i4lo"
            overlap = arm != "mxfp8_i4lo_no_overlap"
            depth = 1 if overlap else 0
            stream = ResidualPairStream(n, device, band_rows, fmt=fmt, backend=backend, prefetch_depth=depth)
            z_init = torch.randn((n, n, cz), device=device if n <= 4096 else "cpu", dtype=bf16) * 0.1
            stream.initialize_from_tensor(z_init, band_rows=band_rows)
            del z_init
            _cleanup_cuda(device)
            gpu_state_gib = stream.gpu_z_nbytes / GIB
            host_state_gib = stream.host_z_nbytes / GIB

            def _run_once() -> None:
                nonlocal single
                assert stream is not None
                _, single = host_stacks.pairformer_iteration(
                    weights, stream, pair_mask, single, seq_mask,
                    policy=policy, conventions=AF3_TRUNK_CONVENTIONS, chained=True,
                )

        else:
            raise ValueError(f"Unknown trunk arm {arm!r}")

        for _ in range(max(0, warmup)):
            _run_once()
        _sync_device(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        wall_list: list[float] = []
        comm_list: list[dict[str, Any]] = []
        for _ in range(max(1, repeats)):
            rec = offload_events.Recorder() if device.type == "cuda" else None
            prev = offload_events.set_recorder(rec) if rec is not None else None
            try:
                if rec is not None:
                    rec.phase("trunk")
                _sync_device(device)
                t0 = time.perf_counter()
                _run_once()
                _sync_device(device)
                wall_s = time.perf_counter() - t0
            finally:
                if rec is not None:
                    offload_events.set_recorder(prev)
            comm = summarize_communication(
                rec,
                {"trunk": "trunk"},
                wall_s,
                None,
                pcie_peak_h2d_gib_per_s=pcie_peak.get("h2d_gib_per_s"),
                pcie_peak_d2h_gib_per_s=pcie_peak.get("d2h_gib_per_s"),
            )
            wall_list.append(wall_s)
            comm_list.append(comm)

        peak_alloc = torch.cuda.max_memory_allocated(device) / GIB if device.type == "cuda" else 0.0
        peak_resv = torch.cuda.max_memory_reserved(device) / GIB if device.type == "cuda" else 0.0
        out = _summarize_phase_runs(
            wall_list,
            comm_list,
            phase_key="trunk",
            peak_alloc_gib=peak_alloc,
            peak_resv_gib=peak_resv,
            gpu_state_gib=gpu_state_gib,
            host_state_gib=host_state_gib,
        )
        out.update({"part": "trunk", "arm": arm, "tokens": n, "noise_regime": "all_blocks", "overlap": overlap})
        return out
    except torch.cuda.OutOfMemoryError as err:
        return {
            "part": "trunk",
            "arm": arm,
            "tokens": n,
            "status": "oom",
            "noise_regime": "all_blocks",
            "overlap": arm not in ("bf16_offload_no_overlap", "mxfp8_i4lo_no_overlap"),
            "error": str(err).splitlines()[0],
        }
    finally:
        if stream is not None and isinstance(stream, ResidualPairStream) and not stream.closed:
            stream.close()
        if grid is not None and not grid.closed:
            grid.close()
        weights = pair_tensor = pair_mask = single = seq_mask = grid = stream = None
        _cleanup_cuda(device)


def _protein_coords(n: int, device: torch.device, seed: int = 23) -> torch.Tensor:
    """Compact globular polymer walk (~O(1/N) active 3D tiles at 12 A across 2k-10k)."""
    gen = torch.Generator().manual_seed(seed)
    radius = max(12.0, 2.8 * (float(n) ** (1.0 / 3.0)))
    pts = torch.empty((n, 3), dtype=torch.float32)
    pos = torch.zeros(3, dtype=torch.float32)
    for i in range(n):
        step = torch.randn(3, generator=gen)
        step = step / step.norm().clamp(min=1e-6) * 3.8
        nxt = pos + step
        if float(nxt.norm()) > radius:
            nxt = pos - step
        pos = nxt
        pts[i] = pos
    return pts.to(device)


def _populate_packed_cache(
    n: int,
    fmt: str,
    device: torch.device,
    backend: str,
    *,
    num_blocks: int,
    num_heads: int,
    band_rows: int,
    tier_int4_frac: float,
    tier_u2_3d_frac: float,
    host_bases: bool = False,
) -> PackedLogitCache:
    chunk = min(n, max(16, band_rows))
    if chunk < n:
        chunk = ((chunk + 15) // 16) * 16
    gen = torch.Generator().manual_seed(41)
    sample_band = (torch.randn((num_heads, chunk, n), generator=gen, dtype=torch.float32) * 2.5).to(
        device if device.type == "cuda" else "cpu"
    )
    tier_scores = (
        [[float(num_blocks * num_heads - (b * num_heads + h)) for h in range(num_heads)] for b in range(num_blocks)]
        if fmt == "u2max-3d-tiered"
        else None
    )
    with PackedLogitWriter(
        num_blocks,
        num_heads,
        n,
        fmt,
        device,
        band_rows=chunk,
        host_bases=host_bases,
        tier_int4_frac=tier_int4_frac,
        tier_u2_3d_frac=tier_u2_3d_frac,
        tier_scores=tier_scores,
    ) as writer:
        for b in range(num_blocks):
            for r0 in range(0, n, chunk):
                r1 = min(n, r0 + chunk)
                writer.write_band(b, r0, sample_band[:, : r1 - r0, :], backend=backend)
        return writer.finish()


def benchmark_diffusion_arm(
    n: int,
    arm: str,
    device: torch.device,
    backend: str,
    *,
    samples: int,
    num_blocks: int,
    num_heads: int,
    head_dim: int,
    band_rows: int,
    r_cut: float,
    sigma_cut: float,
    res_keep_frac: float,
    tier_int4_frac: float,
    tier_u2_3d_frac: float,
    warmup: int,
    repeats: int,
    pcie_peak: Mapping[str, Any],
) -> dict[str, Any]:
    """Benchmark 1 low-noise and 1 high-noise 24-block diffusion attention step, plus 200-step projection."""
    pin = device.type == "cuda"
    bf16 = torch.bfloat16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    q = k = v = key_mask = out = None
    bias_gpu = None
    stack: HostStack | None = None
    cache: PackedLogitCache | None = None
    session: PackedLogitSession | None = None
    bufs: list[torch.Tensor] = []

    try:
        q = torch.randn((samples, num_heads, n, head_dim), device=device, dtype=bf16) * 0.2
        k = torch.randn((samples, num_heads, n, head_dim), device=device, dtype=bf16) * 0.2
        v = torch.randn((samples, num_heads, n, head_dim), device=device, dtype=bf16) * 0.2
        key_mask = torch.ones((samples, n), device=device, dtype=torch.bool)
        out = torch.empty_like(q)
        coords = _protein_coords(n, device)
        valid_mask = torch.ones(n, device=device, dtype=torch.bool)
        overlap = arm not in ("bf16_offload_no_overlap", "u2max_3d_no_overlap")

        if arm == "bf16_resident":
            bias_gpu = torch.randn((num_blocks, 1, num_heads, n, n), device=device, dtype=bf16) * 2.0
            bias_exp = bias_gpu.expand(num_blocks, samples, num_heads, n, n)
            gpu_state_gib = bias_gpu.nbytes / GIB
            host_state_gib = 0.0

            def _run_step(sigma: float) -> dict[str, Any]:
                del sigma
                for b in range(num_blocks):
                    flash_attention(
                        q, k, v, bias=bias_exp[b], key_mask=key_mask, scale=1.0,
                        mask_mode="additive", backend=backend, out=out, allow_tf32=False,
                    )
                return {}

        elif arm in ("bf16_offload", "bf16_offload_no_overlap"):
            depth = 1 if overlap else 0
            stack = HostStack(num_blocks * num_heads, n, dtype=bf16, pin=pin)
            blk_init = torch.randn((num_heads, n, n), device="cpu", dtype=bf16) * 2.0
            for b in range(num_blocks):
                stack.store_rows(b * num_heads, (b + 1) * num_heads, 0, n, blk_init)
            del blk_init
            bufs = slice_buffers(stack, num_heads, device, prefetch_depth=depth)
            gpu_state_gib = sum(buf.nbytes for buf in bufs) / GIB
            host_state_gib = stack.nbytes / GIB

            def _run_step(sigma: float) -> dict[str, Any]:
                del sigma
                assert stack is not None
                for _, _, b_bias in read_slices(stack, num_heads, device, buffers=bufs, prefetch_depth=depth):
                    flash_attention(
                        q, k, v, bias=b_bias[None].expand(samples, num_heads, n, n),
                        key_mask=key_mask, scale=1.0, mask_mode="additive",
                        backend=backend, out=out, allow_tf32=False,
                    )
                return {}

        elif arm in ("int4_gpu", "u2max_3d", "u2max_3d_no_overlap", "head_mixed"):
            fmt = (
                "int4"
                if arm == "int4_gpu"
                else ("u2max-3d-tiered" if arm == "head_mixed" else "u2max-3d-res")
            )
            cache = _populate_packed_cache(
                n,
                fmt,
                device,
                backend,
                num_blocks=num_blocks,
                num_heads=num_heads,
                band_rows=band_rows,
                tier_int4_frac=tier_int4_frac,
                tier_u2_3d_frac=tier_u2_3d_frac,
            )
            session = PackedLogitSession(
                cache,
                r_cut=r_cut,
                sigma_cut=sigma_cut,
                res_keep_frac=res_keep_frac if arm in ("u2max_3d", "u2max_3d_no_overlap") else 1.0,
                overlap=overlap,
            )
            gpu_state_gib = cache.gpu_nbytes / GIB
            host_state_gib = (cache.host_base_nbytes + cache.host_res_nbytes) / GIB

            def _run_step(sigma: float) -> dict[str, Any]:
                assert session is not None
                session.update_centroids(coords, valid_mask, slot=0)
                before_bytes = int(session.telemetry()["pcie_h2d_bytes"])
                for blk_bias in session.blocks_for_step(sigma, slot=0):
                    packed_bias_attention(
                        q, k, v, blk_bias, key_mask=key_mask, scale=1.0,
                        mask_mode="additive", allow_tf32=False, rows=1, backend=backend, out=out,
                    )
                tel = dict(session.telemetry())
                tel["pcie_h2d_bytes"] = int(tel["pcie_h2d_bytes"]) - before_bytes
                return tel

        else:
            raise ValueError(f"Unknown diffusion arm {arm!r}")

        regimes: dict[str, dict[str, Any]] = {}
        for rname, sigma_val in (("low_noise", 0.5), ("high_noise", max(30.0, sigma_cut + 5.0))):
            for _ in range(max(0, warmup)):
                _run_step(sigma_val)
            _sync_device(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            wall_list: list[float] = []
            comm_list: list[dict[str, Any]] = []
            for _ in range(max(1, repeats)):
                rec = offload_events.Recorder() if device.type == "cuda" else None
                prev = offload_events.set_recorder(rec) if rec is not None else None
                try:
                    if rec is not None:
                        rec.phase("diffusion")
                    _sync_device(device)
                    t0 = time.perf_counter()
                    tel = _run_step(sigma_val)
                    _sync_device(device)
                    wall_s = time.perf_counter() - t0
                finally:
                    if rec is not None:
                        offload_events.set_recorder(prev)
                comm = summarize_communication(
                    rec,
                    {"diffusion": "diffusion"},
                    wall_s,
                    tel,
                    pcie_peak_h2d_gib_per_s=pcie_peak.get("h2d_gib_per_s"),
                    pcie_peak_d2h_gib_per_s=pcie_peak.get("d2h_gib_per_s"),
                )
                wall_list.append(wall_s)
                comm_list.append(comm)

            peak_alloc = torch.cuda.max_memory_allocated(device) / GIB if device.type == "cuda" else 0.0
            peak_resv = torch.cuda.max_memory_reserved(device) / GIB if device.type == "cuda" else 0.0
            regimes[rname] = _summarize_phase_runs(
                wall_list,
                comm_list,
                phase_key="diffusion",
                peak_alloc_gib=peak_alloc,
                peak_resv_gib=peak_resv,
                gpu_state_gib=gpu_state_gib,
                host_state_gib=host_state_gib,
            )

        lo = regimes["low_noise"]
        hi = regimes["high_noise"]
        proj_wall = DIFF_LOW_NOISE_STEPS * float(lo["wall_median_s"]) + DIFF_HIGH_NOISE_STEPS * float(hi["wall_median_s"])
        proj_comp = DIFF_LOW_NOISE_STEPS * float(lo["compute_s"]) + DIFF_HIGH_NOISE_STEPS * float(hi["compute_s"])
        proj_cpu = DIFF_LOW_NOISE_STEPS * float(lo["cpu_pack_s"]) + DIFF_HIGH_NOISE_STEPS * float(hi["cpu_pack_s"])
        proj_wait = DIFF_LOW_NOISE_STEPS * float(lo["exposed_wait_s"]) + DIFF_HIGH_NOISE_STEPS * float(hi["exposed_wait_s"])
        proj_h2d = DIFF_LOW_NOISE_STEPS * float(lo["h2d_gib"] or 0.0) + DIFF_HIGH_NOISE_STEPS * float(hi["h2d_gib"] or 0.0)
        proj_copy = DIFF_LOW_NOISE_STEPS * float(lo["copy_s"] or 0.0) + DIFF_HIGH_NOISE_STEPS * float(hi["copy_s"] or 0.0)
        proj_rate = round(proj_h2d / proj_copy, 4) if proj_copy > 0 else None
        peak_h2d = pcie_peak.get("h2d_gib_per_s")
        return {
            "part": "diffusion",
            "arm": arm,
            "tokens": n,
            "status": "fit",
            "noise_regime": "projected_200step",
            "overlap": overlap,
            "low_noise": lo,
            "high_noise": hi,
            "wall_median_s": round(proj_wall, 6),
            "wall_spread_pct": lo["wall_spread_pct"],
            "compute_s": round(proj_comp, 6),
            "quant_s": 0.0,
            "cpu_pack_s": round(proj_cpu, 6),
            "exposed_wait_s": round(proj_wait, 6),
            "wait_pct_of_wall": round(100.0 * proj_wait / proj_wall, 4) if proj_wall > 0 else None,
            "quant_pct_of_wall": 0.0,
            "cpu_pack_pct_of_wall": round(100.0 * proj_cpu / proj_wall, 4) if proj_wall > 0 else None,
            "h2d_gib": round(proj_h2d, 6),
            "d2h_gib": 0.0,
            "total_gib": round(proj_h2d, 6),
            "copy_s": round(proj_copy, 6),
            "h2d_gib_per_s": proj_rate,
            "d2h_gib_per_s": None,
            "h2d_util_pct": round(100.0 * proj_rate / float(peak_h2d), 4) if proj_rate and peak_h2d else None,
            "d2h_util_pct": None,
            "overlap_pct": lo["overlap_pct"],
            "peak_allocated_gib": round(max(float(lo["peak_allocated_gib"]), float(hi["peak_allocated_gib"])), 4),
            "peak_reserved_gib": round(max(float(lo["peak_reserved_gib"]), float(hi["peak_reserved_gib"])), 4),
            "gpu_state_gib": round(gpu_state_gib, 4),
            "host_state_gib": round(host_state_gib, 4),
            "active_tile_frac": lo["active_tile_frac"],
        }
    except torch.cuda.OutOfMemoryError as err:
        return {
            "part": "diffusion",
            "arm": arm,
            "tokens": n,
            "status": "oom",
            "noise_regime": "projected_200step",
            "overlap": arm not in ("bf16_offload_no_overlap", "u2max_3d_no_overlap"),
            "error": str(err).splitlines()[0],
        }
    finally:
        if session is not None and not session.closed:
            session.close()
        if cache is not None and not cache.closed:
            cache.close()
        if stack is not None and not stack.closed:
            stack.close()
        bufs.clear()
        q = k = v = key_mask = out = bias_gpu = stack = cache = session = None
        _cleanup_cuda(device)


def build_e2e_summary(
    tokens: Sequence[int],
    trunk_rows: Mapping[str, Mapping[str, dict[str, Any]]],
    diff_rows: Mapping[str, Mapping[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build projected 528-block Trunk + 200-step Diffusion end-to-end wait summary (R)."""
    scale_blocks = AF3_BLOCKS * AF3_PASSES
    combos = (
        ("bf16_offload", "bf16_offload", "bf16_offload"),
        ("resfold_mxfp8_u2_3d", "mxfp8_i4lo", "u2max_3d"),
        ("resfold_mxfp8_head_mixed", "mxfp8_i4lo", "head_mixed"),
        ("resfold_int4_u2_3d", "int4_i8lo", "u2max_3d"),
        ("resfold_mxfp8_u2_3d_no_overlap", "mxfp8_i4lo_no_overlap", "u2max_3d_no_overlap"),
    )
    out: list[dict[str, Any]] = []
    for n in tokens:
        t_map = trunk_rows.get(str(n), {})
        d_map = diff_rows.get(str(n), {})
        for label, t_arm, d_arm in combos:
            tr = t_map.get(t_arm)
            df = d_map.get(d_arm)
            if not tr or not df or tr.get("status") != "fit" or df.get("status") != "fit":
                continue
            tr_w = scale_blocks * float(tr["wall_median_s"])
            tr_wait = scale_blocks * float(tr["exposed_wait_s"])
            tr_quant = scale_blocks * float(tr["quant_s"])
            tr_gib = scale_blocks * float(tr["total_gib"] or 0.0)
            df_w = float(df["wall_median_s"])
            df_wait = float(df["exposed_wait_s"])
            df_cpu = float(df["cpu_pack_s"])
            df_gib = float(df["total_gib"] or 0.0)
            tot_w = tr_w + df_w
            tot_wait = tr_wait + df_wait
            out.append({
                "tokens": n,
                "config": label,
                "trunk_arm": t_arm,
                "diffusion_arm": d_arm,
                "trunk_wall_s_R": round(tr_w, 3),
                "diff_wall_s_R": round(df_w, 3),
                "e2e_wall_s_R": round(tot_w, 3),
                "trunk_quant_s_R": round(tr_quant, 3),
                "diff_cpu_pack_s_R": round(df_cpu, 3),
                "e2e_exposed_wait_s_R": round(tot_wait, 3),
                "e2e_wait_pct_R": round(100.0 * tot_wait / tot_w, 4) if tot_w > 0 else None,
                "e2e_pcie_gib_R": round(tr_gib + df_gib, 3),
            })
    return out


def _flatten_csv_rows(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for part_key, group in (("trunk", doc.get("trunk_z", {})), ("diffusion", doc.get("diffusion_l", {}))):
        for tok_str, arms_map in group.items():
            for arm_name, rec in arms_map.items():
                row = {k: rec.get(k) for k in _CSV_FIELDS}
                row.setdefault("part", part_key)
                row.setdefault("arm", arm_name)
                row.setdefault("tokens", int(tok_str))
                flat.append(row)
    return flat


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute requested communication benchmark parts and persist JSON/CSV outputs."""
    device = torch.device(args.device)
    backend = ("triton" if device.type == "cuda" else "torch") if args.backend == "auto" else args.backend
    parts = tuple(p.strip() for p in args.parts.split(",") if p.strip())
    tokens = [int(t) for t in args.tokens]
    trunk_arms = [a.strip() for a in args.trunk_arms.split(",") if a.strip()]
    diff_arms = [a.strip() for a in args.diff_arms.split(",") if a.strip()]

    hw = _nvidia_smi_hw(device)
    pcie_peak: dict[str, Any] = {"enabled": False, "h2d_gib_per_s": None, "d2h_gib_per_s": None}
    if "pcie" in parts:
        pcie_peak = measure_pcie_ceiling(
            device, probe_mib=args.probe_mib, warmup=max(1, args.warmup), repeats=args.repeats
        )

    trunk_z: dict[str, dict[str, Any]] = {}
    if "trunk" in parts:
        for n in tokens:
            t_map: dict[str, Any] = {}
            for arm in trunk_arms:
                res = benchmark_trunk_arm(
                    n,
                    arm,
                    device,
                    backend,
                    band_rows=args.band_rows,
                    trimul_band=args.trimul_band,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    pcie_peak=pcie_peak,
                )
                t_map[arm] = res
                print(
                    f"[trunk N={n} {arm}] status={res['status']} wall={res.get('wall_median_s')}s "
                    f"wait={res.get('exposed_wait_s')}s quant={res.get('quant_s')}s "
                    f"pcie={res.get('total_gib')}GiB ov={res.get('overlap_pct')}%",
                    flush=True,
                )
            trunk_z[str(n)] = t_map

    diffusion_l: dict[str, dict[str, Any]] = {}
    if "diffusion" in parts:
        for n in tokens:
            d_map: dict[str, Any] = {}
            for arm in diff_arms:
                res = benchmark_diffusion_arm(
                    n,
                    arm,
                    device,
                    backend,
                    samples=args.samples,
                    num_blocks=args.blocks,
                    num_heads=args.heads,
                    head_dim=args.head_dim,
                    band_rows=args.band_rows,
                    r_cut=args.r_cut,
                    sigma_cut=args.sigma_cut,
                    res_keep_frac=args.res_keep_frac,
                    tier_int4_frac=args.tier_int4_frac,
                    tier_u2_3d_frac=args.tier_u2_3d_frac,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    pcie_peak=pcie_peak,
                )
                d_map[arm] = res
                print(
                    f"[diff N={n} {arm}] status={res['status']} 200step_wall={res.get('wall_median_s')}s "
                    f"wait={res.get('exposed_wait_s')}s cpu_pack={res.get('cpu_pack_s')}s "
                    f"pcie={res.get('h2d_gib')}GiB ov={res.get('overlap_pct')}% tiles={res.get('active_tile_frac')}",
                    flush=True,
                )
            diffusion_l[str(n)] = d_map

    doc: dict[str, Any] = {
        "benchmark": "resfold_host_comm_bench",
        "commit": _git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "hardware": hw,
        "torch": torch.__version__,
        "config": {
            "tokens": tokens,
            "parts": list(parts),
            "backend": backend,
            "warmup": int(args.warmup),
            "repeats": int(args.repeats),
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
            "samples": int(args.samples),
            "blocks": int(args.blocks),
            "heads": int(args.heads),
            "head_dim": int(args.head_dim),
            "r_cut": float(args.r_cut),
            "sigma_cut": float(args.sigma_cut),
            "res_keep_frac": float(args.res_keep_frac),
            "tier_int4_frac": float(args.tier_int4_frac),
            "tier_u2_3d_frac": float(args.tier_u2_3d_frac),
            "af3_trunk_scale": AF3_BLOCKS * AF3_PASSES,
            "diff_low_steps": DIFF_LOW_NOISE_STEPS,
            "diff_high_steps": DIFF_HIGH_NOISE_STEPS,
        },
        "pcie_ceiling": pcie_peak,
        "trunk_z": trunk_z,
        "diffusion_l": diffusion_l,
        "e2e_summary": build_e2e_summary(tokens, trunk_z, diffusion_l),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
    if args.out_csv is not None:
        rows = _flatten_csv_rows(doc)
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(_CSV_FIELDS))
            w.writeheader()
            w.writerows(rows)
    return doc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tokens", type=int, nargs="+", default=[2048, 4096, 8192, 10240])
    p.add_argument("--parts", default="pcie,trunk,diffusion")
    p.add_argument("--trunk-arms", default=",".join(DEFAULT_TRUNK_ARMS))
    p.add_argument("--diff-arms", default=",".join(DEFAULT_DIFF_ARMS))
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=48)
    p.add_argument("--probe-mib", type=int, default=1024)
    p.add_argument("--r-cut", type=float, default=12.0)
    p.add_argument("--sigma-cut", type=float, default=16.0)
    p.add_argument("--res-keep-frac", type=float, default=0.35)
    p.add_argument("--tier-int4-frac", type=float, default=0.15)
    p.add_argument("--tier-u2-3d-frac", type=float, default=0.15)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "triton", "cute"))
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-csv", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
