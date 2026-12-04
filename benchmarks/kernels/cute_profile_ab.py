"""Paired CuTe vs Triton profiling and real AF3 E2E comparison harness.

Measures three questions before any CuTe optimization work:
  1. ``--stage check`` (0-GPU safe): verifies kernel/AF3 symbol imports and analysis helpers.
  2. ``--stage ops`` (1 GPU): isolates Python wrapper overhead and pairs Triton vs CuTe across
     9 realistic AF3 ``N=2048`` shapes with CUPTI host-gap vs GPU-kernel time decomposition.
  3. ``--stage e2e`` (1 GPU): pairs Triton vs CuTe on real AF3 weights and real `.pkl.zst` inputs
     (cold + warm phases, coordinate Kabsch RMSD parity) plus a 1-block real-weights CUPTI trace.
"""

from __future__ import annotations

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse
import gc
import json
import math
import pickle
import socket
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

GIB = float(2**30)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _query_gpu_telemetry() -> dict[str, Any]:
    """Read live SM clock, power draw, temperature, and throttle reasons for the pinned GPU."""
    bus_id = os.environ.get("SF_CARD_BUS", "").strip()
    cmd = [
        "nvidia-smi",
        *(["-i", bus_id] if bus_id else []),
        "--query-gpu=pci.bus_id,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active",
        "--format=csv,noheader,nounits",
    ]
    try:
        raw = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return {}
    if not raw:
        return {}
    first = raw.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 5:
        return {"raw": first}
    return {
        "pci_bus_id": parts[0],
        "sm_clock_mhz": parts[1],
        "power_draw_w": parts[2],
        "temperature_c": parts[3],
        "throttle_reasons": parts[4],
    }


def _evt_self_gpu_us(evt: Any) -> float:
    """Read self CUDA/device time in microseconds across PyTorch profiler versions."""
    val = getattr(evt, "self_device_time_total", None)
    if val is None:
        val = getattr(evt, "self_cuda_time_total", 0.0)
    return float(val or 0.0)


def _is_cuda_kernel_evt(evt: Any) -> bool:
    """Return True strictly for CUDA device kernel events with positive self GPU time."""
    return getattr(evt, "device_type", None) == torch.autograd.DeviceType.CUDA and _evt_self_gpu_us(evt) > 0.0


def _classify_kernel(name: str) -> str:
    """Bucket a CUDA kernel name into a compact ResFold operation category."""
    low = name.lower()
    if any(tok in low for tok in ("packed_bias", "pack_int4", "pack_u2", "_decode_base", "_decode_i4", "_decode_u2")):
        return "packed_bias"
    if any(tok in low for tok in ("residual_pair", "pack_residual", "unpack_residual")):
        return "residual_pair"
    if any(tok in low for tok in ("flash", "stage_bias", "triattn")):
        return "flash_attention"
    if any(tok in low for tok in ("trimul", "_contract", "_epilogue")):
        return "triangle_multiplication"
    if "transition" in low:
        return "fused_transition"
    if any(tok in low for tok in ("lnlinear", "ln_linear", "gatedprojection", "gated_proj")):
        return "fused_linear"
    if "projection" in low or "_project_kernel" in low:
        return "projection"
    if any(tok in low for tok in ("cublas", "nvjet", "gemm", "cutlass_tensorop", "cutlass_simt")):
        return "cublas_gemm"
    return "other"


def _extract_cupti_summary(
    prof: Any,
    iters: int,
    *,
    wall_ms_per_call: float,
    cpu_dispatch_us_per_call: float,
    top_n: int = 10,
) -> dict[str, Any]:
    """Summarize CUDA-only CUPTI kernel events vs host-side wall and dispatch gaps."""
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    cuda_evts = [evt for evt in prof.key_averages() if _is_cuda_kernel_evt(evt)]
    total_gpu_us = sum(_evt_self_gpu_us(evt) for evt in cuda_evts)
    gpu_ms_per_call = (total_gpu_us / iters) / 1000.0
    if gpu_ms_per_call <= 0.0:
        raise RuntimeError("CUPTI captured 0.0 ms of CUDA kernel time; refusing empty profile")

    by_name: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [us, count]
    by_cat_us: dict[str, float] = defaultdict(float)
    total_launches = 0.0
    for evt in cuda_evts:
        name = str(getattr(evt, "key", getattr(evt, "name", "unknown")))
        us = _evt_self_gpu_us(evt)
        cnt = float(getattr(evt, "count", 0))
        by_name[name][0] += us
        by_name[name][1] += cnt
        by_cat_us[_classify_kernel(name)] += us
        total_launches += cnt

    top_sorted = sorted(by_name.items(), key=lambda kv: kv[1][0], reverse=True)[:top_n]
    top_kernels = [
        {
            "name": name,
            "count_per_call": round(cnt / iters, 3),
            "gpu_ms_per_call": round((us / iters) / 1000.0, 5),
            "share_pct": round(100.0 * us / total_gpu_us, 2),
        }
        for name, (us, cnt) in top_sorted
    ]
    cat_share = {
        cat: round(100.0 * us / total_gpu_us, 2)
        for cat, us in sorted(by_cat_us.items(), key=lambda kv: kv[1], reverse=True)
    }
    host_gap_ms = max(0.0, float(wall_ms_per_call) - gpu_ms_per_call)
    return {
        "iters": int(iters),
        "wall_ms_per_call": round(float(wall_ms_per_call), 4),
        "gpu_kernel_ms_per_call": round(gpu_ms_per_call, 4),
        "host_gap_ms_per_call": round(host_gap_ms, 4),
        "host_gap_pct": round(100.0 * host_gap_ms / wall_ms_per_call, 2) if wall_ms_per_call > 0.0 else 0.0,
        "cpu_dispatch_us_per_call": round(float(cpu_dispatch_us_per_call), 2),
        "kernel_launches_per_call": round(total_launches / iters, 3),
        "category_share_pct": cat_share,
        "top_kernels": top_kernels,
    }


def _kabsch_rmsd(pred: torch.Tensor, ref: torch.Tensor) -> float:
    """Compute float64 SVD Kabsch-aligned RMSD between masked coordinate sets ``[M, 3]``."""
    p = pred.detach().to(dtype=torch.float64, device="cpu").reshape(-1, 3)
    q = ref.detach().to(dtype=torch.float64, device="cpu").reshape(-1, 3)
    if p.shape != q.shape:
        raise ValueError(f"coordinate shapes must match, got {tuple(p.shape)} vs {tuple(q.shape)}")
    if p.shape[0] == 0:
        return 0.0
    pc = p - p.mean(dim=0, keepdim=True)
    qc = q - q.mean(dim=0, keepdim=True)
    u, _, vh = torch.linalg.svd(pc.transpose(0, 1) @ qc)
    v = vh.transpose(0, 1)
    det = float(torch.linalg.det(v @ u.transpose(0, 1)).item())
    diag = torch.tensor([1.0, 1.0, -1.0 if det < 0.0 else 1.0], dtype=torch.float64)
    rot = v @ torch.diag(diag) @ u.transpose(0, 1)
    aligned = pc @ rot.transpose(0, 1)
    return float(torch.sqrt(((aligned - qc) ** 2).sum(dim=-1).mean()).item())


def _paired_ab_timed(
    fn_triton: Callable[[], Any],
    fn_cute: Callable[[], Any],
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Run interleaved A/B CUDA-event timing after warming both backends in both orders."""
    for _ in range(warmup):
        fn_triton()
        fn_cute()
        fn_cute()
        fn_triton()
    torch.cuda.synchronize()

    tele_before = _query_gpu_telemetry()
    tri_ms: list[float] = []
    cute_ms: list[float] = []
    for rep in range(repeats):
        order = ("triton", "cute") if (rep % 2 == 0) else ("cute", "triton")
        for kind in order:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            ev0.record()
            if kind == "triton":
                fn_triton()
            else:
                fn_cute()
            ev1.record()
            torch.cuda.synchronize()
            dt = float(ev0.elapsed_time(ev1))
            if kind == "triton":
                tri_ms.append(dt)
            else:
                cute_ms.append(dt)

    tele_after = _query_gpu_telemetry()
    t_med = float(statistics.median(tri_ms))
    c_med = float(statistics.median(cute_ms))
    if t_med <= 0.0 or c_med <= 0.0:
        raise RuntimeError(f"non-positive median timing measured: triton={t_med}, cute={c_med}")
    t_drop = float(statistics.median(tri_ms[1:])) if len(tri_ms) > 1 else t_med
    c_drop = float(statistics.median(cute_ms[1:])) if len(cute_ms) > 1 else c_med
    return {
        "repeats": repeats,
        "warmup": warmup,
        "triton_median_ms": round(t_med, 4),
        "triton_drop_first_median_ms": round(t_drop, 4),
        "triton_spread_ms": [round(min(tri_ms), 4), round(max(tri_ms), 4)],
        "cute_median_ms": round(c_med, 4),
        "cute_drop_first_median_ms": round(c_drop, 4),
        "cute_spread_ms": [round(min(cute_ms), 4), round(max(cute_ms), 4)],
        "speedup_triton_over_cute": round(t_med / c_med, 4),
        "drop_first_speedup_triton_over_cute": round(t_drop / c_drop, 4),
        "telemetry_before": tele_before,
        "telemetry_after": tele_after,
    }


def _profile_host_vs_gpu(
    fn: Callable[[], Any],
    *,
    warmup: int,
    prof_iters: int,
    top_n: int = 10,
) -> dict[str, Any]:
    """Measure async Python dispatch overhead, synced wall time, and CUPTI CUDA kernel time."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(prof_iters):
        fn()
    t_dispatch = time.perf_counter()
    torch.cuda.synchronize()
    t_wall = time.perf_counter()

    cpu_dispatch_us = ((t_dispatch - t0) / prof_iters) * 1e6
    wall_ms = ((t_wall - t0) / prof_iters) * 1000.0

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as prof:
        for _ in range(prof_iters):
            fn()
        torch.cuda.synchronize()

    return _extract_cupti_summary(
        prof,
        prof_iters,
        wall_ms_per_call=wall_ms,
        cpu_dispatch_us_per_call=cpu_dispatch_us,
        top_n=top_n,
    )


def _measure_cute_wrapper_overhead_us(device: torch.device, n_iters: int = 1000) -> dict[str, float]:
    """Isolate constant Python host wrapper costs inside `src.kernels._cute_common` + scalar boxing."""
    import cutlass

    from src.kernels._cute_common import check_cute_device, current_cu_stream

    check_cute_device(device)
    current_cu_stream(device)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        check_cute_device(device)
    t1 = time.perf_counter()

    for _ in range(n_iters):
        current_cu_stream(device)
    t2 = time.perf_counter()

    for _ in range(n_iters):
        _ = (
            cutlass.Int64(1), cutlass.Int64(2), cutlass.Int64(3), cutlass.Int64(4), cutlass.Int64(5),
            cutlass.Int32(64), cutlass.Int32(128), cutlass.Int32(256), cutlass.Int32(512), cutlass.Int32(1024),
            cutlass.Int64(1), cutlass.Int64(2), cutlass.Int64(3), cutlass.Int64(4), cutlass.Int64(5),
            cutlass.Int32(1), cutlass.Int32(2), cutlass.Int32(3), cutlass.Int32(4), cutlass.Int32(5),
            cutlass.Int64(1), cutlass.Int64(2), cutlass.Int64(3), cutlass.Float32(1e-5), cutlass.Int32(32),
        )
    t3 = time.perf_counter()

    return {
        "check_cute_device_us": round(((t1 - t0) / n_iters) * 1e6, 3),
        "current_cu_stream_us": round(((t2 - t1) / n_iters) * 1e6, 3),
        "cutlass_25x_scalar_box_us": round(((t3 - t2) / n_iters) * 1e6, 3),
    }


def _check_imports_and_helpers() -> dict[str, Any]:
    """CPU/0-GPU self-check verifying public kernel, AF3, runtime symbols, and helper math."""
    from src.kernels import flash_attention as fa_mod
    from src.kernels import fused_linear as fl_mod
    from src.kernels import fused_transition as ft_mod
    from src.kernels import packed_bias_attention as pb_mod
    from src.kernels import projection as proj_mod
    from src.kernels import residual_pair as rp_mod
    from src.kernels import triangle_multiplication as tm_mod
    from src.models.af3 import OfficialAF3Config, load_official_params
    from src.models.af3.features import batch_from_arrays
    from src.models.af3.model import Model as AF3Model
    from src.models.af3.model import resfold_fold as af3_resfold_fold
    from src.models.af3.stream_trunk import stream_pairformer_iteration
    from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE
    from src.models.af3.weights import ParamScope
    from src.runtime.resfold import ResFoldConfig
    from src.runtime.residual_pair_stream import ResidualPairStream

    symbols = {
        "flash_attention": callable(fa_mod.flash_attention),
        "fused_linear": callable(fl_mod.layer_norm_linear) and callable(fl_mod.gated_projection),
        "fused_transition": callable(ft_mod.fused_transition),
        "packed_bias_attention": callable(pb_mod.packed_bias_attention),
        "projection": callable(proj_mod.fixed_tile_projection),
        "residual_pair": callable(rp_mod.pack_residual_pair_band) and callable(rp_mod.unpack_residual_pair_band),
        "triangle_multiplication": callable(tm_mod.triangle_multiplication),
        "af3": callable(load_official_params) and callable(af3_resfold_fold) and callable(batch_from_arrays)
        and callable(stream_pairformer_iteration) and isinstance(TRUNK_PAIRFORMER_SCOPE, str)
        and OfficialAF3Config is not None and ParamScope is not None and AF3Model is not None,
        "runtime": ResidualPairStream is not None and ResFoldConfig is not None,
    }
    if not all(symbols.values()):
        raise AssertionError(f"Missing expected symbols: {symbols}")

    pts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 1.0, 1.5]])
    rot_z = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    transformed = pts @ rot_z.T + torch.tensor([3.0, -2.0, 5.0])
    rmsd_exact = _kabsch_rmsd(transformed, pts)
    if rmsd_exact > 1e-6:
        raise AssertionError(f"Kabsch invariant check failed: {rmsd_exact}")
    perturbed = pts.clone()
    perturbed[0, 2] += 1.0
    if _kabsch_rmsd(perturbed, pts) <= 0.1:
        raise AssertionError("Kabsch perturbation check failed")

    return {
        "stage": "check",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "symbols_ok": symbols,
        "kabsch_invariant_rmsd": round(rmsd_exact, 9),
        "passed": True,
    }


def run_ops_stage(*, warmup: int = 2, repeats: int = 11, prof_iters: int = 5) -> dict[str, Any]:
    """Run paired A/B timings and CUPTI host/GPU breakdown across 9 realistic AF3 N=2048 shapes."""
    if not torch.cuda.is_available():
        raise RuntimeError("--stage ops requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())

    from src.kernels import flash_attention as fa_mod
    from src.kernels import fused_linear as fl_mod
    from src.kernels import fused_transition as ft_mod
    from src.kernels import packed_bias_attention as pb_mod
    from src.kernels import projection as proj_mod
    from src.kernels import residual_pair as rp_mod
    from src.kernels import triangle_multiplication as tm_mod
    from src.kernels._cute_common import cute_dsl_version

    bf16 = torch.bfloat16
    report: dict[str, Any] = {
        "stage": "ops",
        "input_source": "generated_randn_n2048_af3_shapes",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "gpu_name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cutlass_version": cute_dsl_version(),
        "cute_wrapper_overhead_us": _measure_cute_wrapper_overhead_us(device),
        "ops": {},
        "passed": True,
    }

    def _bench_op(name: str, builder: Callable[[], tuple[Callable[[], Any], Callable[[], Any]]]) -> None:
        torch.cuda.empty_cache()
        fn_triton, fn_cute = builder()
        timed = _paired_ab_timed(fn_triton, fn_cute, warmup=warmup, repeats=repeats)
        cupti_triton = _profile_host_vs_gpu(fn_triton, warmup=1, prof_iters=prof_iters)
        cupti_cute = _profile_host_vs_gpu(fn_cute, warmup=1, prof_iters=prof_iters)
        report["ops"][name] = {
            "timed": timed,
            "cupti_triton": cupti_triton,
            "cupti_cute": cupti_cute,
        }
        del fn_triton, fn_cute
        gc.collect()
        torch.cuda.empty_cache()

    def _b_flash() -> tuple[Callable[[], Any], Callable[[], Any]]:
        q = torch.randn(64, 4, 2048, 32, device=device, dtype=bf16)
        k = torch.randn(64, 4, 2048, 32, device=device, dtype=bf16)
        v = torch.randn(64, 4, 2048, 32, device=device, dtype=bf16)
        bias = torch.randn(1, 4, 2048, 2048, device=device, dtype=bf16).expand(64, 4, 2048, 2048)
        km = torch.ones(64, 2048, device=device, dtype=torch.bool)
        out = torch.empty_like(q)
        return (
            lambda: fa_mod.flash_attention(q, k, v, bias=bias, key_mask=km, mask_mode="where", out=out, rows=3, backend="triton"),
            lambda: fa_mod.flash_attention(q, k, v, bias=bias, key_mask=km, mask_mode="where", out=out, rows=3, backend="cute"),
        )

    def _make_trimul(n: int) -> Callable[[], tuple[Callable[[], Any], Callable[[], Any]]]:
        def _build() -> tuple[Callable[[], Any], Callable[[], Any]]:
            act = torch.randn(n, n, 128, device=device, dtype=bf16)
            mask = torch.ones(n, n, device=device, dtype=bf16)
            lsc = torch.ones(128, device=device, dtype=torch.float32)
            lof = torch.zeros(128, device=device, dtype=torch.float32)
            w = tm_mod.TriangleMultiplicationWeights(
                lsc, lof,
                torch.randn(128, 256, device=device, dtype=bf16) * 0.1,
                torch.randn(128, 256, device=device, dtype=bf16) * 0.1,
                lsc, lof,
                torch.randn(128, 128, device=device, dtype=bf16) * 0.1,
                torch.randn(128, 128, device=device, dtype=bf16) * 0.1,
            )
            return (
                lambda: tm_mod.triangle_multiplication(act, mask, w, outgoing=True, fast_variance=True, band_rows=256, backend="triton"),
                lambda: tm_mod.triangle_multiplication(act, mask, w, outgoing=True, fast_variance=True, band_rows=256, backend="cute"),
            )

        return _build

    def _b_transition() -> tuple[Callable[[], Any], Callable[[], Any]]:
        x = torch.randn(64 * 2048, 128, device=device, dtype=bf16)
        sc = torch.ones(128, device=device, dtype=torch.float32)
        of = torch.zeros(128, device=device, dtype=torch.float32)
        w1 = torch.randn(128, 2, 512, device=device, dtype=bf16) * 0.1
        w2 = torch.randn(512, 128, device=device, dtype=bf16) * 0.1
        return (
            lambda: ft_mod.fused_transition(x, sc, of, w1, w2, activation="swish", fast_variance=True, residual=False, backend="triton"),
            lambda: ft_mod.fused_transition(x, sc, of, w1, w2, activation="swish", fast_variance=True, residual=False, backend="cute"),
        )

    def _b_ln_linear() -> tuple[Callable[[], Any], Callable[[], Any]]:
        x = torch.randn(64, 2048, 128, device=device, dtype=bf16)
        sc = torch.ones(128, device=device, dtype=torch.float32)
        of = torch.zeros(128, device=device, dtype=torch.float32)
        w = torch.randn(128, 384, device=device, dtype=bf16) * 0.1
        b = torch.randn(384, device=device, dtype=bf16)
        out = torch.empty(64, 2048, 384, device=device, dtype=bf16)
        return (
            lambda: fl_mod.layer_norm_linear(x, sc, of, w, bias=b, out=out, fast_variance=True, backend="triton"),
            lambda: fl_mod.layer_norm_linear(x, sc, of, w, bias=b, out=out, fast_variance=True, backend="cute"),
        )

    def _b_gated_proj() -> tuple[Callable[[], Any], Callable[[], Any]]:
        o = torch.randn(64, 2048, 128, device=device, dtype=bf16)
        g = torch.randn(64, 2048, 128, device=device, dtype=bf16)
        w = torch.randn(128, 128, device=device, dtype=bf16) * 0.1
        out = torch.empty(64, 2048, 128, device=device, dtype=bf16)
        return (
            lambda: fl_mod.gated_projection(o, g, w, residual=None, out=out, backend="triton"),
            lambda: fl_mod.gated_projection(o, g, w, residual=None, out=out, backend="cute"),
        )

    def _b_fixed_proj() -> tuple[Callable[[], Any], Callable[[], Any]]:
        x = torch.randn(64, 2048, 128, device=device, dtype=bf16)
        w = torch.randn(128, 64, device=device, dtype=torch.float32) * 0.1
        out = torch.empty(64, 2048, 64, device=device, dtype=bf16)
        return (
            lambda: proj_mod.fixed_tile_projection(x, w, out=out, allow_tf32=True, backend="triton"),
            lambda: proj_mod.fixed_tile_projection(x, w, out=out, allow_tf32=True, backend="cute"),
        )

    def _b_residual_pair() -> tuple[Callable[[], Any], Callable[[], Any]]:
        band = torch.randn(64, 2048, 128, device=device, dtype=bf16)
        hi_bytes, lo_bytes = rp_mod.RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
        hi = torch.empty((64, 2048, hi_bytes), dtype=torch.uint8, device=device)
        lo = torch.empty((64, 2048, lo_bytes), dtype=torch.uint8, device=device)
        out = torch.empty_like(band)

        def _run(bk: str) -> None:
            rp_mod.pack_residual_pair_band(band, hi, lo, fmt="mxfp8_i4lo", backend=bk)
            rp_mod.unpack_residual_pair_band(hi, lo, out=out, fmt="mxfp8_i4lo", backend=bk)

        return (lambda: _run("triton"), lambda: _run("cute"))

    def _b_packed_bias() -> tuple[Callable[[], Any], Callable[[], Any]]:
        n, h, d = 2048, 16, 48
        q = torch.randn(1, h, n, d, device=device, dtype=bf16)
        k = torch.randn(1, h, n, d, device=device, dtype=bf16)
        v = torch.randn(1, h, n, d, device=device, dtype=bf16)
        bias = torch.randn(h, n, n, device=device, dtype=bf16)
        vk = torch.ones(n, device=device, dtype=torch.bool)
        u2, rc, rs = pb_mod.pack_u2max_and_residuals(bias, valid_k=vk, backend="triton")
        del bias, vk
        nt = math.ceil(n / 16)
        active_idx = torch.arange(0, nt * nt, 4, device=device, dtype=torch.long)
        slot_flat = torch.full((nt * nt,), -1, dtype=torch.int32, device=device)
        slot_flat[active_idx] = torch.arange(int(active_idx.numel()), dtype=torch.int32, device=device)
        slot_map = slot_flat.reshape(nt, nt).contiguous()
        blk_has = (slot_map >= 0).reshape(nt // 4, 4, nt // 4, 4).any(dim=(1, 3)).to(torch.uint8).contiguous()
        sp_res = pb_mod.SparseResidualTiles(
            codes=rc.index_select(0, active_idx).contiguous(),
            scales=rs.index_select(0, active_idx).contiguous(),
            slot_map=slot_map,
            blk_has_res=blk_has,
            k_active=int(active_idx.numel()),
            nt=nt,
        )
        del rc, rs
        pb_block = pb_mod.PackedBlockBias(base=u2, sparse_res=sp_res)
        out = torch.empty_like(q)
        return (
            lambda: pb_mod.packed_bias_attention(q, k, v, pb_block, key_mask=None, mask_mode="additive", rows=1, out=out, backend="triton"),
            lambda: pb_mod.packed_bias_attention(q, k, v, pb_block, key_mask=None, mask_mode="additive", rows=1, out=out, backend="cute"),
        )

    for op_name, builder in (
        ("flash_triattn_64x4x2048x32_r3", _b_flash),
        ("trimul_1024_b256", _make_trimul(1024)),
        ("trimul_2048_b256", _make_trimul(2048)),
        ("transition_64x2048_128_512", _b_transition),
        ("ln_linear_64x2048_128_384", _b_ln_linear),
        ("gated_proj_64x2048_128", _b_gated_proj),
        ("fixed_projection_64x2048_128_64", _b_fixed_proj),
        ("residual_pair_pack_unpack_64x2048", _b_residual_pair),
        ("packed_bias_attn_1x16x2048x48_u2res", _b_packed_bias),
    ):
        print(f"[ops] profiling {op_name} ...", flush=True)
        _bench_op(op_name, builder)

    return report


def run_e2e_stage(
    *,
    input_path: Path | None,
    weights_path: Path | None,
    arm: str,
    recycles: int,
    steps: int,
    samples: int,
    band_rows: int,
    trimul_band: int,
    seed: int,
) -> dict[str, Any]:
    """Run paired real-weights AF3 E2E passes and 1-block real-weights CUPTI trace."""
    if not torch.cuda.is_available():
        raise RuntimeError("--stage e2e requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())

    resolved_weights = weights_path or (
        Path(os.environ["STREAMFOLD_AF3_WEIGHTS"]) if os.environ.get("STREAMFOLD_AF3_WEIGHTS") else None
    )
    if resolved_weights is None or not resolved_weights.exists():
        raise FileNotFoundError(f"AF3 weights not found: {resolved_weights!r}")
    if input_path is None or not input_path.exists():
        raise FileNotFoundError(f"AF3 batch input not found: {input_path!r}")

    import zstandard

    from src.kernels._cute_common import cute_dsl_version
    from src.models.af3 import OfficialAF3Config, load_official_params
    from src.models.af3 import PrecisionPolicy as AF3PrecisionPolicy
    from src.models.af3.features import batch_from_arrays
    from src.models.af3.model import Model as AF3Model
    from src.models.af3.model import resfold_fold as af3_resfold_fold
    from src.models.af3.stream_trunk import stream_pairformer_iteration
    from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE
    from src.models.af3.weights import ParamScope
    from src.runtime.allocator import allocator_in_effect
    from src.runtime.memory import close_pair, restore_pair
    from src.runtime.policy import FastPolicy
    from src.runtime.resfold import ResFoldConfig
    from src.runtime.residual_pair_stream import ResidualPairStream

    params = load_official_params(resolved_weights).to(device=device)
    config = OfficialAF3Config()
    with zstandard.open(input_path, "rb") as handle:
        payload = pickle.load(handle)
    arrays = payload["batch"] if isinstance(payload, dict) and "batch" in payload else payload
    batch = batch_from_arrays(arrays, device=device)
    n_tokens = int(batch["seq_mask"].shape[0])
    coord_mask = batch["pred_dense_atom_mask"].detach().cpu().bool()[None].expand(samples, -1, -1)

    def _run_once(bk: str) -> tuple[torch.Tensor, dict[str, Any]]:
        phase_records: dict[str, dict[str, Any]] = {}
        t_phase = time.perf_counter()
        t_total0 = t_phase
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        def _mark(name: str) -> None:
            nonlocal t_phase
            torch.cuda.synchronize(device)
            now = time.perf_counter()
            phase_records[name] = {
                "seconds": round(now - t_phase, 6),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / GIB, 6),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / GIB, 6),
            }
            torch.cuda.reset_peak_memory_stats(device)
            t_phase = time.perf_counter()

        tele: dict[str, Any] = {}
        gen = torch.Generator(device=device).manual_seed(seed)
        if arm == "control_bf16":
            policy = FastPolicy(backend=bk, dtype=torch.bfloat16, band_rows=band_rows, trimul_band_rows=trimul_band)
            model = AF3Model(
                params, config, AF3PrecisionPolicy("official"),
                fast_policy=policy, offload_whole_trunk=True, offload_whole_chained=True,
            )
            gathers = model.atom_gathers(batch)
            embeddings = model.run_trunk(batch, num_recycles=recycles, generator=gen, gathers=gathers)
            _mark("trunk")
            try:
                diff_out = model.sample_diffusion(
                    batch, embeddings, num_steps=steps, num_samples=samples,
                    attention_backend=bk, token_bias_projection="triton",
                    band_rows=band_rows, offload_whole=True, cache_dtype=torch.bfloat16,
                    gathers=gathers, generator=gen,
                )
                _mark("diffusion")
                restore_pair(embeddings, embeddings["single"].device)
                conf = model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                dist = model.distogram_head(batch, embeddings)
                _ = (conf, dist)
                _mark("heads")
                coords = diff_out["atom_positions"].detach().cpu().float()
            finally:
                close_pair(embeddings)
        else:
            packed_cache = "u2max-3d-tiered" if arm == "resfold_mxfp8_head_mixed" else "u2max-3d-res"
            cfg = ResFoldConfig(
                residual_pair_format="mxfp8_i4lo",
                packed_cache=packed_cache,
                band_rows=band_rows,
                trimul_band_rows=trimul_band,
                backend=bk,
            )
            out = af3_resfold_fold(
                params, batch, cfg, config=config,
                num_recycles=recycles, num_samples=samples, steps=steps,
                generator=gen, on_phase=_mark, packed_telemetry_out=tele,
            )
            coords = out["diffusion_samples"]["atom_positions"].detach().cpu().float()
            del out

        torch.cuda.synchronize(device)
        total_sec = round(time.perf_counter() - t_total0, 6)
        if not bool(coords.isfinite().all().item()):
            raise RuntimeError(f"Non-finite coordinates produced by backend={bk}")
        return coords, {
            "total_seconds": total_sec,
            "phases": phase_records,
            "telemetry_summary": _query_gpu_telemetry(),
            "packed_telemetry_keys": sorted(tele.keys()),
        }

    e2e_runs: dict[str, Any] = {}
    warm_coords: dict[str, torch.Tensor] = {}
    for bk in ("triton", "cute"):
        torch.cuda.empty_cache()
        print(f"[e2e] running {bk} cold pass ...", flush=True)
        _, cold_rec = _run_once(bk)
        torch.cuda.empty_cache()
        print(f"[e2e] running {bk} warm pass ...", flush=True)
        w_coords, warm_rec = _run_once(bk)
        warm_coords[bk] = w_coords
        e2e_runs[bk] = {"cold": cold_rec, "warm": warm_rec}
        gc.collect()
        torch.cuda.empty_cache()

    pred_c = warm_coords["cute"][coord_mask]
    pred_t = warm_coords["triton"][coord_mask]
    diff = pred_c - pred_t
    parity = {
        "max_abs_diff": float(diff.abs().max().item()) if diff.numel() else 0.0,
        "unaligned_rmsd": float(torch.sqrt((diff**2).mean()).item()) if diff.numel() else 0.0,
        "kabsch_rmsd": _kabsch_rmsd(pred_c, pred_t),
    }

    w_tri = e2e_runs["triton"]["warm"]
    w_cute = e2e_runs["cute"]["warm"]
    warm_speedups = {
        "total": round(w_tri["total_seconds"] / w_cute["total_seconds"], 4),
        "trunk": round(w_tri["phases"]["trunk"]["seconds"] / w_cute["phases"]["trunk"]["seconds"], 4),
        "diffusion": round(w_tri["phases"]["diffusion"]["seconds"] / w_cute["phases"]["diffusion"]["seconds"], 4),
        "heads": round(w_tri["phases"]["heads"]["seconds"] / w_cute["phases"]["heads"]["seconds"], 4),
    }

    # 1-block real-weights Pairformer CUPTI trace at sequence length n_tokens
    print("[e2e] profiling 1-block real-weights Pairformer under CUPTI ...", flush=True)
    p0 = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, 0)
    seq_mask = batch["seq_mask"]
    pair_mask = torch.outer(seq_mask.bool(), seq_mask.bool()).to(dtype=torch.bfloat16, device=device)
    g_cpu = torch.Generator(device="cpu").manual_seed(seed + 7)
    single_act = (torch.randn(n_tokens, config.seq_channel, generator=g_cpu) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    z_init = (torch.randn(n_tokens, n_tokens, config.pair_channel, generator=g_cpu) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )

    block0_cupti: dict[str, Any] = {}
    for bk in ("triton", "cute"):
        torch.cuda.empty_cache()
        policy = FastPolicy(backend=bk, dtype=torch.bfloat16, band_rows=band_rows, trimul_band_rows=trimul_band)
        stream = ResidualPairStream(n_tokens, device, band_rows, fmt="mxfp8_i4lo", backend=bk)
        try:
            stream.initialize_from_tensor(z_init, band_rows=band_rows)
            torch.cuda.synchronize(device)
            block0_cupti[bk] = _profile_host_vs_gpu(
                lambda st=stream, pol=policy: stream_pairformer_iteration(
                    p0, st, pair_mask, single_act, seq_mask, policy=pol, chained=True
                ),
                warmup=1,
                prof_iters=1,
                top_n=15,
            )
        finally:
            stream.close()
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "stage": "e2e",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "gpu_name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "allocator": allocator_in_effect(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cutlass_version": cute_dsl_version(),
        "config": {
            "arm": arm,
            "input_path": str(input_path),
            "weights_path": str(resolved_weights),
            "tokens": n_tokens,
            "recycles": recycles,
            "steps": steps,
            "samples": samples,
            "band_rows": band_rows,
            "trimul_band": trimul_band,
            "seed": seed,
        },
        "e2e": e2e_runs,
        "warm_speedup_triton_over_cute": warm_speedups,
        "warm_coords_parity_cute_vs_triton": parity,
        "trunk_block0_cupti": {
            "activations": "real_af3_block0_weights_and_seq_mask_randn_acts",
            **block0_cupti,
        },
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired CuTe vs Triton profiling and AF3 E2E benchmark")
    p.add_argument("--stage", choices=("check", "ops", "e2e", "all"), default="check")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--prof-iters", type=int, default=5)
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--arm", default="resfold_mxfp8_u2_pruned", choices=("resfold_mxfp8_u2_pruned", "control_bf16", "resfold_mxfp8_head_mixed"))
    p.add_argument("--recycles", type=int, default=0)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "check":
        rep: dict[str, Any] = _check_imports_and_helpers()
    elif args.stage == "ops":
        rep = run_ops_stage(warmup=args.warmup, repeats=args.repeats, prof_iters=args.prof_iters)
    elif args.stage == "e2e":
        rep = run_e2e_stage(
            input_path=args.input,
            weights_path=args.weights,
            arm=args.arm,
            recycles=args.recycles,
            steps=args.steps,
            samples=args.samples,
            band_rows=args.band_rows,
            trimul_band=args.trimul_band,
            seed=args.seed,
        )
    else:
        rep = {
            "stage": "all",
            "check": _check_imports_and_helpers(),
            "ops": run_ops_stage(warmup=args.warmup, repeats=args.repeats, prof_iters=args.prof_iters),
            "e2e": run_e2e_stage(
                input_path=args.input,
                weights_path=args.weights,
                arm=args.arm,
                recycles=args.recycles,
                steps=args.steps,
                samples=args.samples,
                band_rows=args.band_rows,
                trimul_band=args.trimul_band,
                seed=args.seed,
            ),
            "passed": True,
        }

    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0 if rep.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
