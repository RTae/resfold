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


def _measure_cute_wrapper_overhead_us(device: torch.device, n_iters: int = 1000) -> dict[str, Any]:
    """Isolate constant Python host wrapper costs inside `src.kernels._cute_common` + scalar boxing."""
    import cutlass

    from src.kernels._cute_common import check_cute_device, current_cu_stream, cute_launcher

    dummy_t = torch.empty((1,), device=device, dtype=torch.bfloat16)
    check_cute_device(device)
    current_cu_stream(device)
    cute_launcher("_linear_cute", dummy_t)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        check_cute_device(device)
    t1 = time.perf_counter()

    for _ in range(n_iters):
        current_cu_stream(device)
    t2 = time.perf_counter()

    for _ in range(n_iters):
        cute_launcher("_linear_cute", dummy_t)
    t3 = time.perf_counter()

    for _ in range(n_iters):
        _ = (
            cutlass.Int64(1), cutlass.Int64(2), cutlass.Int64(3), cutlass.Int64(4), cutlass.Int64(5),
            cutlass.Int32(64), cutlass.Int32(128), cutlass.Int32(256), cutlass.Int32(512), cutlass.Int32(1024),
            cutlass.Int64(1), cutlass.Int64(2), cutlass.Int64(3), cutlass.Int64(4), cutlass.Int64(5),
            cutlass.Int32(1), cutlass.Int32(2), cutlass.Int32(3), cutlass.Int32(4), cutlass.Int32(5),
            cutlass.Int64(1), cutlass.Int64(2), cutlass.Int64(3), cutlass.Float32(1e-5), cutlass.Int32(32),
        )
    t4 = time.perf_counter()

    raw_probe: dict[str, Any] = {"supported": False}
    try:
        import cuda.bindings.driver as cuda_driver
        import cutlass.cute as cute

        def _noop_probe(a, b, c, s):
            _ = (a, b, c, s)

        _noop_probe.__annotations__ = {
            "a": cutlass.Int64,
            "b": cutlass.Int32,
            "c": cutlass.Float32,
            "s": cuda_driver.CUstream,
        }
        _noop_probe = cute.jit(_noop_probe)

        probe_stream = current_cu_stream(device)
        boxed_args = (cutlass.Int64(1), cutlass.Int32(2), cutlass.Float32(1.0), probe_stream)
        compiled_probe = cute.compile(_noop_probe, *boxed_args)
        compiled_probe(*boxed_args)
        tb0 = time.perf_counter()
        for _ in range(n_iters):
            compiled_probe(*boxed_args)
        tb1 = time.perf_counter()
        compiled_probe(1, 2, 1.0, probe_stream)
        tr0 = time.perf_counter()
        for _ in range(n_iters):
            compiled_probe(1, 2, 1.0, probe_stream)
        tr1 = time.perf_counter()
        raw_probe = {
            "supported": True,
            "boxed_us": round(((tb1 - tb0) / n_iters) * 1e6, 3),
            "raw_us": round(((tr1 - tr0) / n_iters) * 1e6, 3),
        }
    except Exception as exc:
        raw_probe = {"supported": False, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "check_cute_device_us": round(((t1 - t0) / n_iters) * 1e6, 3),
        "current_cu_stream_us": round(((t2 - t1) / n_iters) * 1e6, 3),
        "cute_launcher_us": round(((t3 - t2) / n_iters) * 1e6, 3),
        "cutlass_25x_scalar_box_us": round(((t4 - t3) / n_iters) * 1e6, 3),
        "raw_python_scalar_call": raw_probe,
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
        "unaligned_rmsd": float(torch.sqrt((diff**2).sum(dim=-1).mean()).item()) if diff.numel() else 0.0,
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


def _tensor_err_stats(got: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    """Compare two tensors on CPU in float64 chunks (finite check, scale, max/mean abs diff, rel L2, cosine)."""
    if got.numel() != ref.numel():
        raise ValueError(f"tensor sizes must match, got {got.numel()} vs {ref.numel()}")
    n_elems = int(got.numel())
    if n_elems == 0:
        all_fin = bool(got.detach().isfinite().all().item() and ref.detach().isfinite().all().item())
        return {
            "all_finite": all_fin,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "ref_max_abs": 0.0,
            "ref_rms": 0.0,
            "rel_l2": 0.0,
            "cosine_sim": 1.0,
        }

    g_flat = got.detach().reshape(-1)
    r_flat = ref.detach().reshape(-1)
    chunk = 8_388_608
    all_fin = True
    max_abs = 0.0
    sum_abs = 0.0
    ref_max = 0.0
    d_sq = 0.0
    r_sq = 0.0
    g_sq = 0.0
    dot = 0.0
    for start in range(0, n_elems, chunk):
        stop = min(start + chunk, n_elems)
        gc = g_flat[start:stop].to(device="cpu", dtype=torch.float64)
        rc = r_flat[start:stop].to(device="cpu", dtype=torch.float64)
        if not (bool(gc.isfinite().all().item()) and bool(rc.isfinite().all().item())):
            all_fin = False
        dc = gc - rc
        abs_dc = dc.abs()
        abs_rc = rc.abs()
        max_abs = max(max_abs, float(abs_dc.max().item()))
        ref_max = max(ref_max, float(abs_rc.max().item()))
        sum_abs += float(abs_dc.sum().item())
        d_sq += float(torch.dot(dc, dc).item())
        r_sq += float(torch.dot(rc, rc).item())
        g_sq += float(torch.dot(gc, gc).item())
        dot += float(torch.dot(gc, rc).item())

    r_norm = math.sqrt(r_sq)
    d_norm = math.sqrt(d_sq)
    g_norm = math.sqrt(g_sq)
    denom = g_norm * r_norm
    if denom > 0.0 and math.isfinite(denom) and math.isfinite(dot):
        cos = max(-1.0, min(1.0, dot / denom))
    elif not all_fin:
        cos = float("nan")
    else:
        cos = 1.0
    return {
        "all_finite": all_fin,
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(sum_abs / n_elems, 6),
        "ref_max_abs": round(ref_max, 6),
        "ref_rms": round(math.sqrt(r_sq / n_elems), 6),
        "rel_l2": round(d_norm / max(r_norm, 1e-12), 6),
        "cosine_sim": round(cos, 8),
    }


def _unpack_pairformer_single(res: Any) -> torch.Tensor:
    """Return the single-track tensor from ``stream_pairformer_iteration``'s ``(stream, single)`` or bare tensor."""
    single = res[1] if isinstance(res, tuple) and len(res) == 2 else res
    if not isinstance(single, torch.Tensor):
        raise TypeError(f"expected single-track Tensor from pairformer iteration, got {type(single).__name__}")
    return single


def _extract_pair_cpu(pair_obj: Any) -> torch.Tensor:
    """Materialize a dense CPU pair tensor from a Tensor, HostGrid, PairStream, or ResidualPairStream."""
    from src.runtime.host_grid import HostGrid
    from src.runtime.pair_stream import PairStream
    from src.runtime.residual_pair_stream import ResidualPairStream

    if isinstance(pair_obj, ResidualPairStream):
        hg = pair_obj.export_to_host_grid(pin=False)
        try:
            return hg.to_dense().detach().cpu()
        finally:
            hg.close()
    if isinstance(pair_obj, PairStream):
        pair_obj = pair_obj.grid
    return (pair_obj.to_dense() if isinstance(pair_obj, HostGrid) else pair_obj).detach().cpu()


def run_parity_stage(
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
    """Localize CuTe vs Triton parity across N=2560 ops, 1-block, 48-block trunk, and diffusion."""
    if not torch.cuda.is_available():
        raise RuntimeError("--stage parity requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())

    resolved_weights = weights_path or (
        Path(os.environ["STREAMFOLD_AF3_WEIGHTS"]) if os.environ.get("STREAMFOLD_AF3_WEIGHTS") else None
    )
    if resolved_weights is None or not resolved_weights.exists():
        raise FileNotFoundError(f"AF3 weights not found: {resolved_weights!r}")
    if input_path is None or not input_path.exists():
        raise FileNotFoundError(f"AF3 batch input not found: {input_path!r}")

    import zstandard

    from src.kernels import flash_attention as fa_mod
    from src.kernels import fused_linear as fl_mod
    from src.kernels import fused_transition as ft_mod
    from src.kernels import residual_pair as rp_mod
    from src.kernels import triangle_multiplication as tm_mod
    from src.kernels._cute_common import cute_dsl_version
    from src.models.af3 import OfficialAF3Config, load_official_params
    from src.models.af3 import PrecisionPolicy as AF3PrecisionPolicy
    from src.models.af3.evoformer import (
        PAIRFORMER_SUBSCOPE,
        embed_pair_to_host,
        embed_process_msa,
        embed_single,
        embed_template_pair,
    )
    from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block
    from src.models.af3.features import MSA, batch_from_arrays
    from src.models.af3.model import Model as AF3Model
    from src.models.af3.model import msa_pass_permutations
    from src.models.af3.stream_trunk import stream_pairformer_iteration
    from src.models.af3.templates import template_channels
    from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE
    from src.models.af3.weights import ParamScope
    from src.ops import attention as attention_ops
    from src.ops import transition as transition_ops
    from src.ops import triangle as tri_ops
    from src.runtime import pair_stream as stream_ops
    from src.runtime.host_grid import HostGrid, HostSlabs
    from src.runtime.memory import close_pair, release_cached_blocks
    from src.runtime.pair_stream import PairStream
    from src.runtime.policy import FastPolicy
    from src.runtime.resfold import ResFoldConfig
    from src.runtime.residual_pair_stream import ResidualPairStream
    from src.stacks import gpu as stacks_gpu
    from src.stacks import host as stacks_host

    params = load_official_params(resolved_weights).to(device=device)
    config = OfficialAF3Config()
    with zstandard.open(input_path, "rb") as handle:
        payload = pickle.load(handle)
    arrays = payload["batch"] if isinstance(payload, dict) and "batch" in payload else payload
    batch = batch_from_arrays(arrays, device=device)
    n_tokens = int(batch["seq_mask"].shape[0])
    seq_mask = batch["seq_mask"]
    pair_mask = torch.outer(seq_mask.bool(), seq_mask.bool()).to(dtype=torch.bfloat16, device=device)
    coord_mask = batch["pred_dense_atom_mask"].detach().cpu().bool()[None].expand(samples, -1, -1)

    bf16 = torch.bfloat16
    g_cpu = torch.Generator(device="cpu").manual_seed(seed + 13)
    ops_parity: dict[str, Any] = {}

    # (a) Per-op N=2560 padded-mask parity
    print(f"[parity] running N={n_tokens} per-op parity ...", flush=True)
    x_ln = (torch.randn(band_rows, n_tokens, 128, generator=g_cpu) * 0.25).to(device=device, dtype=bf16)
    lsc = torch.ones(128, device=device, dtype=torch.float32)
    lof = torch.zeros(128, device=device, dtype=torch.float32)
    w_ln = (torch.randn(128, 384, generator=g_cpu) * 0.1).to(device=device, dtype=bf16)
    b_ln = (torch.randn(384, generator=g_cpu) * 0.05).to(device=device, dtype=bf16)
    out_tri_ln = fl_mod.layer_norm_linear(x_ln, lsc, lof, w_ln, bias=b_ln, fast_variance=True, backend="triton")
    out_cute_ln = fl_mod.layer_norm_linear(x_ln, lsc, lof, w_ln, bias=b_ln, fast_variance=True, backend="cute")
    ops_parity["ln_linear_64xN_128_384"] = _tensor_err_stats(out_cute_ln, out_tri_ln)

    # Strided permuted out (matches TriangleAttentionBands.bias_rows layout)
    w_pb = (torch.randn(128, 4, generator=g_cpu) * 0.1).to(device=device, dtype=bf16)
    bias_strided_tri = torch.empty((4, n_tokens, n_tokens), device=device, dtype=bf16)
    bias_strided_cute = torch.empty_like(bias_strided_tri)
    fl_mod.layer_norm_linear(
        x_ln, lsc, lof, w_pb, out=bias_strided_tri.permute(1, 2, 0)[:band_rows], fast_variance=True, backend="triton"
    )
    fl_mod.layer_norm_linear(
        x_ln, lsc, lof, w_pb, out=bias_strided_cute.permute(1, 2, 0)[:band_rows], fast_variance=True, backend="cute"
    )
    ops_parity["ln_linear_strided_bias_rows"] = _tensor_err_stats(
        bias_strided_cute[:, :band_rows], bias_strided_tri[:, :band_rows]
    )

    go = (torch.randn(band_rows, n_tokens, 128, generator=g_cpu) * 0.25).to(device=device, dtype=bf16)
    gg = (torch.randn(band_rows, n_tokens, 128, generator=g_cpu) * 0.25).to(device=device, dtype=bf16)
    gw = (torch.randn(128, 128, generator=g_cpu) * 0.1).to(device=device, dtype=bf16)
    res_tri = x_ln.clone()
    res_cute = x_ln.clone()
    fl_mod.gated_projection(go, gg, gw, residual=res_tri, out=res_tri, backend="triton")
    fl_mod.gated_projection(go, gg, gw, residual=res_cute, out=res_cute, backend="cute")
    ops_parity["gated_proj_64xN_128_res"] = _tensor_err_stats(res_cute, res_tri)

    tw1 = (torch.randn(128, 2, 512, generator=g_cpu) * 0.1).to(device=device, dtype=bf16)
    tw2 = (torch.randn(512, 128, generator=g_cpu) * 0.1).to(device=device, dtype=bf16)
    ops_parity["transition_64xN_128_512"] = _tensor_err_stats(
        ft_mod.fused_transition(x_ln.view(-1, 128), lsc, lof, tw1, tw2, activation="swish", fast_variance=True, backend="cute"),
        ft_mod.fused_transition(x_ln.view(-1, 128), lsc, lof, tw1, tw2, activation="swish", fast_variance=True, backend="triton"),
    )

    q = (torch.randn(band_rows, 4, n_tokens, 32, generator=g_cpu) * 0.25).to(device=device, dtype=bf16)
    k = (torch.randn(band_rows, 4, n_tokens, 32, generator=g_cpu) * 0.25).to(device=device, dtype=bf16)
    v = (torch.randn(band_rows, 4, n_tokens, 32, generator=g_cpu) * 0.25).to(device=device, dtype=bf16)
    bias_fa = (torch.randn(1, 4, n_tokens, n_tokens, generator=g_cpu) * 0.2).to(device=device, dtype=bf16)
    km = seq_mask.bool()[None].expand(band_rows, n_tokens).contiguous()
    for r_val in (1, 3):
        out_fa_t = fa_mod.flash_attention(q, k, v, bias=bias_fa, key_mask=km, mask_mode="where", rows=r_val, backend="triton")
        out_fa_c = fa_mod.flash_attention(q, k, v, bias=bias_fa, key_mask=km, mask_mode="where", rows=r_val, backend="cute")
        ops_parity[f"flash_triattn_N{n_tokens}_r{r_val}"] = _tensor_err_stats(out_fa_c, out_fa_t)

    tm_n = min(1024, n_tokens)
    tm_act = (torch.randn(tm_n, tm_n, 128, generator=g_cpu) * 0.2).to(device=device, dtype=bf16)
    tm_w = tm_mod.TriangleMultiplicationWeights(
        lsc, lof,
        (torch.randn(128, 256, generator=g_cpu) * 0.1).to(device=device, dtype=bf16),
        (torch.randn(128, 256, generator=g_cpu) * 0.1).to(device=device, dtype=bf16),
        lsc, lof,
        (torch.randn(128, 128, generator=g_cpu) * 0.1).to(device=device, dtype=bf16),
        (torch.randn(128, 128, generator=g_cpu) * 0.1).to(device=device, dtype=bf16),
    )
    for out_flag, tag in ((True, "trimul_out_N1024"), (False, "trimul_in_N1024")):
        tm_t = tm_mod.triangle_multiplication(
            tm_act, pair_mask[:tm_n, :tm_n], tm_w, outgoing=out_flag, fast_variance=True, band_rows=trimul_band, backend="triton"
        )
        tm_c = tm_mod.triangle_multiplication(
            tm_act, pair_mask[:tm_n, :tm_n], tm_w, outgoing=out_flag, fast_variance=True, band_rows=trimul_band, backend="cute"
        )
        ops_parity[tag] = _tensor_err_stats(tm_c, tm_t)

    hi_b, lo_b = rp_mod.RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
    rp_hi_t = torch.empty((band_rows, n_tokens, hi_b), dtype=torch.uint8, device=device)
    rp_lo_t = torch.empty((band_rows, n_tokens, lo_b), dtype=torch.uint8, device=device)
    rp_hi_c = torch.empty_like(rp_hi_t)
    rp_lo_c = torch.empty_like(rp_lo_t)
    rp_mod.pack_residual_pair_band(x_ln, rp_hi_t, rp_lo_t, fmt="mxfp8_i4lo", backend="triton")
    rp_mod.pack_residual_pair_band(x_ln, rp_hi_c, rp_lo_c, fmt="mxfp8_i4lo", backend="cute")
    ops_parity["residual_pair_mxfp8_i4lo"] = {
        "exact_bit_match": bool(torch.equal(rp_hi_t, rp_hi_c) and torch.equal(rp_lo_t, rp_lo_c)),
    }
    print(f"[parity] ops_n2560_real_mask: {json.dumps(ops_parity, sort_keys=True)}", flush=True)
    del x_ln, out_tri_ln, out_cute_ln, bias_strided_tri, bias_strided_cute, go, gg, res_tri, res_cute
    del q, k, v, bias_fa, km, tm_act, rp_hi_t, rp_lo_t, rp_hi_c, rp_lo_c
    gc.collect()
    torch.cuda.empty_cache()

    # (b) 1-block real-weights Pairformer parity at full sequence length + sublayer bisection
    print(f"[parity] running 1-block real-weights Pairformer parity at N={n_tokens} ...", flush=True)
    p0 = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, 0)
    bw = pairformer_block(p0, single=True)
    single_act = (torch.randn(n_tokens, config.seq_channel, generator=g_cpu) * 0.1).to(device=device, dtype=bf16)
    z_init = (torch.randn(n_tokens, n_tokens, config.pair_channel, generator=g_cpu) * 0.1).to(device=device, dtype=bf16)
    seq_valid_cpu = seq_mask.detach().cpu().bool()
    pair_valid_cpu = pair_mask.detach().cpu().bool()
    has_padded_pairs = bool((~pair_valid_cpu).any().item())

    def _pair_cmp(c_t: torch.Tensor, t_t: torch.Tensor) -> dict[str, Any]:
        res: dict[str, Any] = {
            "all": _tensor_err_stats(c_t, t_t),
            "valid": _tensor_err_stats(c_t[pair_valid_cpu], t_t[pair_valid_cpu]),
        }
        if has_padded_pairs:
            res["padded"] = _tensor_err_stats(c_t[~pair_valid_cpu], t_t[~pair_valid_cpu])
        return res

    def _single_cmp(c_t: torch.Tensor, t_t: torch.Tensor) -> dict[str, Any]:
        return {
            "all": _tensor_err_stats(c_t, t_t),
            "valid": _tensor_err_stats(c_t[seq_valid_cpu], t_t[seq_valid_cpu]),
        }

    blk_out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for bk in ("triton", "cute"):
        policy = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
        stream = ResidualPairStream(n_tokens, device, band_rows, fmt="mxfp8_i4lo", backend=bk)
        try:
            stream.initialize_from_tensor(z_init, band_rows=band_rows)
            s_out = _unpack_pairformer_single(
                stream_pairformer_iteration(
                    p0, stream, pair_mask, single_act.clone(), seq_mask, policy=policy, chained=True
                )
            )
            p_dense = _extract_pair_cpu(stream)
            blk_out[bk] = (s_out.detach().cpu(), p_dense)
        finally:
            stream.close()
        gc.collect()
        torch.cuda.empty_cache()
    s_c_b0, p_c_b0 = blk_out["cute"]
    s_t_b0, p_t_b0 = blk_out["triton"]
    block0_parity: dict[str, Any] = {
        "valid_tokens": int(seq_valid_cpu.sum().item()),
        "total_tokens": n_tokens,
        "single": _tensor_err_stats(s_c_b0, s_t_b0),
        "single_valid": _tensor_err_stats(s_c_b0[seq_valid_cpu], s_t_b0[seq_valid_cpu]),
        "pair": _tensor_err_stats(p_c_b0, p_t_b0),
        "pair_valid": _tensor_err_stats(p_c_b0[pair_valid_cpu], p_t_b0[pair_valid_cpu]),
    }
    if has_padded_pairs:
        block0_parity["pair_padded"] = _tensor_err_stats(p_c_b0[~pair_valid_cpu], p_t_b0[~pair_valid_cpu])
    print(f"[parity] trunk_block0_real_weights: {json.dumps(block0_parity, sort_keys=True)}", flush=True)
    del blk_out, s_c_b0, p_c_b0, s_t_b0, p_t_b0
    gc.collect()
    torch.cuda.empty_cache()

    # (b1) Independent sublayer-by-sublayer bisection at full N=n_tokens on shared inputs
    print(f"[parity] running block0 sublayer bisection at N={n_tokens} ...", flush=True)
    sublayer_bisection: dict[str, Any] = {}

    rp_bands: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for bk in ("triton", "cute"):
        stream = ResidualPairStream(n_tokens, device, band_rows, fmt="mxfp8_i4lo", backend=bk)
        try:
            stream.initialize_from_tensor(z_init, band_rows=band_rows)
            hi_r = stream.read_band("rows", 0, min(band_rows, n_tokens), exact=False).detach().cpu()
            hi_c = stream.read_band("columns", 0, min(band_rows, n_tokens), exact=False).detach().cpu()
            dense_rp = _extract_pair_cpu(stream)
            rp_bands[bk] = (hi_r, hi_c, dense_rp)
        finally:
            stream.close()
        gc.collect()
        torch.cuda.empty_cache()
    sublayer_bisection["residual_pair_init_export"] = {
        "hi_row_band0": _tensor_err_stats(rp_bands["cute"][0], rp_bands["triton"][0]),
        "hi_col_band0": _tensor_err_stats(rp_bands["cute"][1], rp_bands["triton"][1]),
        "dense_export": _pair_cmp(rp_bands["cute"][2], rp_bands["triton"][2]),
    }
    del rp_bands
    gc.collect()
    torch.cuda.empty_cache()

    for sub_name, sub_w, is_out in (
        ("trimul_out", bw.pair.triangle_multiplication_outgoing, True),
        ("trimul_in", bw.pair.triangle_multiplication_incoming, False),
    ):
        tm_dense: dict[str, torch.Tensor] = {}
        for bk in ("triton", "cute"):
            pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
            stream = ResidualPairStream(n_tokens, device, band_rows, fmt="mxfp8_i4lo", backend=bk)
            try:
                stream.initialize_from_tensor(z_init, band_rows=band_rows)
                stacks_host.triangle_multiplication(
                    sub_w, stream, pair_mask, outgoing=is_out, policy=pol, conventions=AF3_TRUNK_CONVENTIONS
                )
                tm_dense[bk] = _extract_pair_cpu(stream)
            finally:
                stream.close()
            gc.collect()
            torch.cuda.empty_cache()
        sublayer_bisection[sub_name] = _pair_cmp(tm_dense["cute"], tm_dense["triton"])
        del tm_dense
        gc.collect()
        torch.cuda.empty_cache()

    for sub_name, sub_w, is_trans in (
        ("triattn_start", bw.pair.triangle_attention_starting, False),
        ("triattn_end", bw.pair.triangle_attention_ending, True),
    ):
        ta_biases: dict[str, torch.Tensor] = {}
        ta_dense: dict[str, torch.Tensor] = {}
        for bk in ("triton", "cute"):
            pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
            stream = ResidualPairStream(n_tokens, device, band_rows, fmt="mxfp8_i4lo", backend=bk)
            try:
                stream.initialize_from_tensor(z_init, band_rows=band_rows)
                attn_b = tri_ops.TriangleAttentionBands(
                    pair_mask,
                    sub_w,
                    dtype=bf16,
                    backend=bk,
                    fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                    key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
                    bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
                    mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                    cute_fp16=pol.triangle_attention_cute,
                )
                bias_b = attn_b.new_bias(n_tokens, device)
                for b_start, _, b_band in stream.read():
                    attn_b.bias_rows(b_band, bias_b, b_start)
                ta_biases[bk] = bias_b.detach().cpu()
                del attn_b
                stacks_host.triangle_attention(
                    sub_w,
                    stream,
                    pair_mask,
                    transpose=is_trans,
                    policy=pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    bias=bias_b,
                )
                del bias_b
                ta_dense[bk] = _extract_pair_cpu(stream)
            finally:
                stream.close()
            gc.collect()
            torch.cuda.empty_cache()
        sublayer_bisection[f"{sub_name}_bias"] = _tensor_err_stats(ta_biases["cute"], ta_biases["triton"])
        sublayer_bisection[sub_name] = _pair_cmp(ta_dense["cute"], ta_dense["triton"])
        del ta_biases, ta_dense
        gc.collect()
        torch.cuda.empty_cache()

    pt_dense: dict[str, torch.Tensor] = {}
    for bk in ("triton", "cute"):
        pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
        stream = ResidualPairStream(n_tokens, device, band_rows, fmt="mxfp8_i4lo", backend=bk)
        try:
            stream.initialize_from_tensor(z_init, band_rows=band_rows)
            stacks_host.pair_transition(bw.pair.pair_transition, stream, pol, AF3_TRUNK_CONVENTIONS)
            pt_dense[bk] = _extract_pair_cpu(stream)
        finally:
            stream.close()
        gc.collect()
        torch.cuda.empty_cache()
    sublayer_bisection["pair_transition"] = _pair_cmp(pt_dense["cute"], pt_dense["triton"])
    del pt_dense
    gc.collect()
    torch.cuda.empty_cache()

    logits_tri_gpu: torch.Tensor | None = None
    logits_cpu: dict[str, torch.Tensor] = {}
    for bk in ("triton", "cute"):
        pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
        stream = ResidualPairStream(n_tokens, device, band_rows, fmt="mxfp8_i4lo", backend=bk)
        try:
            stream.initialize_from_tensor(z_init, band_rows=band_rows)
            lg = stream_ops.pair_logits(
                stream,
                bw.single_pair_logits,
                backend=bk,
                fast_variance=AF3_TRUNK_CONVENTIONS.single_logits_fast_variance,
                dtype=pol.single_track_dtype,
            )
            logits_cpu[bk] = lg.detach().cpu()
            if bk == "triton":
                logits_tri_gpu = lg
            else:
                del lg
        finally:
            stream.close()
        gc.collect()
        torch.cuda.empty_cache()
    sublayer_bisection["single_pair_logits"] = _tensor_err_stats(logits_cpu["cute"], logits_cpu["triton"])
    del logits_cpu

    assert logits_tri_gpu is not None
    sa_out: dict[str, torch.Tensor] = {}
    for bk in ("triton", "cute"):
        pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
        s_in = single_act.clone()
        stacks_gpu.single_attention(
            bw.single_attention, s_in, seq_mask, logits_tri_gpu, pol, AF3_TRUNK_CONVENTIONS
        )
        sa_out[bk] = s_in.detach().cpu()
        del s_in
    del logits_tri_gpu
    gc.collect()
    torch.cuda.empty_cache()
    sublayer_bisection["single_attention_shared_logits"] = {
        "all": _tensor_err_stats(sa_out["cute"], sa_out["triton"]),
        "valid": _tensor_err_stats(sa_out["cute"][seq_valid_cpu], sa_out["triton"][seq_valid_cpu]),
    }
    del sa_out

    st_out: dict[str, torch.Tensor] = {}
    for bk in ("triton", "cute"):
        pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
        s_in = single_act.clone()
        stacks_gpu.transition(bw.single_transition, s_in, pol, AF3_TRUNK_CONVENTIONS)
        st_out[bk] = s_in.detach().cpu()
        del s_in
    sublayer_bisection["single_transition"] = {
        "all": _tensor_err_stats(st_out["cute"], st_out["triton"]),
        "valid": _tensor_err_stats(st_out["cute"][seq_valid_cpu], st_out["triton"][seq_valid_cpu]),
    }
    del st_out
    print(f"[parity] block0_sublayer_bisection: {json.dumps(sublayer_bisection, sort_keys=True)}", flush=True)

    # (b2) Dense N<=256 real-weights control vs torch reference (including fast_variance=False checks)
    def _run_b2(z_full: torch.Tensor, s_full: torch.Tensor) -> dict[str, Any]:
        n_s = min(256, n_tokens)
        n_valid_s = (3 * n_s) // 4
        z_s = z_full[:n_s, :n_s].contiguous()
        s_s = s_full[:n_s].contiguous()
        sm_s = torch.zeros(n_s, device=device, dtype=bf16)
        sm_s[:n_valid_s] = 1.0
        pm_s = torch.outer(sm_s.bool(), sm_s.bool()).to(dtype=bf16, device=device)

        def _tri_cmp(outs: dict[str, torch.Tensor]) -> dict[str, Any]:
            return {
                "cute_vs_torch": _tensor_err_stats(outs["cute"], outs["torch"]),
                "triton_vs_torch": _tensor_err_stats(outs["triton"], outs["torch"]),
                "cute_vs_triton": _tensor_err_stats(outs["cute"], outs["triton"]),
            }

        logits_s_ref = attention_ops.project_pair_logits(
            z_s, bw.single_pair_logits, backend="torch", fast_variance=AF3_TRUNK_CONVENTIONS.single_logits_fast_variance
        ).to(dtype=bf16)
        out_map: dict[str, Any] = {}
        for name_s, fn_s in (
            (
                "trimul_out",
                lambda bk, pol: stacks_gpu.triangle_multiplication(
                    bw.pair.triangle_multiplication_outgoing, z_s.clone(), pm_s, outgoing=True, policy=pol, conventions=AF3_TRUNK_CONVENTIONS
                ),
            ),
            (
                "trimul_in",
                lambda bk, pol: stacks_gpu.triangle_multiplication(
                    bw.pair.triangle_multiplication_incoming, z_s.clone(), pm_s, outgoing=False, policy=pol, conventions=AF3_TRUNK_CONVENTIONS
                ),
            ),
            (
                "triattn_start",
                lambda bk, pol: stacks_gpu.triangle_attention(
                    bw.pair.triangle_attention_starting, z_s.clone(), pm_s, transpose=False, policy=pol, conventions=AF3_TRUNK_CONVENTIONS
                ),
            ),
            (
                "triattn_end",
                lambda bk, pol: stacks_gpu.triangle_attention(
                    bw.pair.triangle_attention_ending, z_s.clone(), pm_s, transpose=True, policy=pol, conventions=AF3_TRUNK_CONVENTIONS
                ),
            ),
            (
                "pair_transition",
                lambda bk, pol: stacks_gpu.transition(bw.pair.pair_transition, z_s.clone(), pol, AF3_TRUNK_CONVENTIONS),
            ),
            (
                "single_attention",
                lambda bk, pol: stacks_gpu.single_attention(
                    bw.single_attention, s_s.clone(), sm_s, logits_s_ref, pol, AF3_TRUNK_CONVENTIONS
                ),
            ),
            (
                "single_transition",
                lambda bk, pol: stacks_gpu.transition(bw.single_transition, s_s.clone(), pol, AF3_TRUNK_CONVENTIONS),
            ),
            (
                "trimul_out_twopass_var",
                lambda bk, pol: tri_ops.triangle_multiplication(
                    z_s.clone(),
                    pm_s,
                    bw.pair.triangle_multiplication_outgoing,
                    outgoing=True,
                    band_rows=band_rows,
                    contraction=pol.trimul_contraction,
                    backend=bk,
                    fast_variance=False,
                ),
            ),
            (
                "pair_transition_twopass_var",
                lambda bk, pol: transition_ops.transition(
                    z_s.clone(),
                    bw.pair.pair_transition,
                    backend=bk,
                    fast_variance=False,
                    update_mask=None,
                    band_rows=pol.transition_band_rows,
                ),
            ),
        ):
            outs_s: dict[str, torch.Tensor] = {}
            for bk in ("torch", "triton", "cute"):
                pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
                outs_s[bk] = fn_s(bk, pol).detach().cpu()
            out_map[name_s] = _tri_cmp(outs_s)
            del outs_s

        full_dense_p: dict[str, torch.Tensor] = {}
        full_dense_s: dict[str, torch.Tensor] = {}
        for bk in ("torch", "triton", "cute"):
            pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
            dp, ds = stacks_gpu.pairformer_iteration(
                bw, z_s, pm_s, s_s, sm_s, policy=pol, conventions=AF3_TRUNK_CONVENTIONS, inplace=False
            )
            full_dense_p[bk] = dp.detach().cpu()
            full_dense_s[bk] = ds.detach().cpu()
            del dp, ds
        out_map["full_block0_dense"] = {
            "pair": _tri_cmp(full_dense_p),
            "single": _tri_cmp(full_dense_s),
        }
        return out_map

    vs_torch_n256 = _run_b2(z_init, single_act)
    print(f"[parity] block0_vs_torch_n256: {json.dumps(vs_torch_n256, sort_keys=True)}", flush=True)
    del single_act, z_init
    gc.collect()
    torch.cuda.empty_cache()

    # (c) Full 48-block real-weights trunk + (d) diffusion-only comparison
    print(f"[parity] running full 48-block trunk + diffusion parity at N={n_tokens} ...", flush=True)

    def _make_model(bk: str) -> tuple[AF3Model, dict[str, Any]]:
        if arm == "control_bf16":
            pol = FastPolicy(backend=bk, dtype=bf16, band_rows=band_rows, trimul_band_rows=trimul_band)
            mdl = AF3Model(
                params, config, AF3PrecisionPolicy("official"),
                fast_policy=pol, offload_whole_trunk=True, offload_whole_chained=True,
            )
            skw: dict[str, Any] = {
                "attention_backend": bk, "token_bias_projection": "triton",
                "band_rows": band_rows, "offload_whole": True, "cache_dtype": bf16,
            }
            return mdl, skw
        packed_cache = "u2max-3d-tiered" if arm == "resfold_mxfp8_head_mixed" else "u2max-3d-res"
        cfg = ResFoldConfig(
            residual_pair_format="mxfp8_i4lo", packed_cache=packed_cache,
            band_rows=band_rows, trimul_band_rows=trimul_band, backend=bk,
        )
        plan = cfg.resolve_plan(n_tokens, device, channels=128, diffusion_blocks=24, diffusion_heads=16)
        pol = cfg.fast_policy(dtype=bf16, device=device, plan=plan)
        use_tiles = plan.trimul_tiles and pol.backend in ("triton", "cute")
        mdl = AF3Model(
            params, config, AF3PrecisionPolicy("official"), fast_policy=pol,
            offload_whole_trunk=True, offload_whole_template=True, offload_whole_chained=not use_tiles,
            msa_placement="pinned" if use_tiles else "device",
            trimul_tiles=use_tiles, template_trimul_tiles=use_tiles, template_sum_in_host=use_tiles,
            residual_pair_format=cfg.residual_pair_format, residual_read_only_hi_bypass=cfg.read_only_hi_bypass,
            residual_pair_hi_placement="host" if plan.pair_hi_on_host else "gpu", residual_pair_backend=cfg.backend,
        )
        skw = {
            "attention_backend": pol.backend, "token_bias_projection": "triton", "band_rows": cfg.band_rows,
            "offload_whole": True, "packed_cache": cfg.packed_cache, "packed_r_cut": cfg.r_cut,
            "packed_sigma_cut": cfg.sigma_cut, "packed_res_keep_frac": cfg.res_keep_frac,
            "packed_tier_int4_frac": cfg.tier_int4_frac, "packed_tier_u2_3d_frac": cfg.tier_u2_3d_frac,
            "packed_host_bases": plan.packed_bases_on_host,
        }
        return mdl, skw

    mdl_tri, skw_tri = _make_model("triton")
    mdl_cute, skw_cute = _make_model("cute")
    gathers_t = mdl_tri.atom_gathers(batch)

    # (c0) Pre-Pairformer trunk stage bisection on real batch (embedder -> template -> MSA -> block 0)
    print(f"[parity] running pre-Pairformer trunk stage bisection at N={n_tokens} ...", flush=True)

    def _run_c0(m_tri: AF3Model, m_cute: AF3Model, gathers_ref: Any) -> dict[str, Any]:
        tf_tri = m_tri.create_target_feat(batch, gathers_ref)
        tf_cute = m_cute.create_target_feat(batch, gathers_ref)
        stage_out: dict[str, Any] = {
            "input_embedder": _single_cmp(tf_cute.detach().cpu(), tf_tri.detach().cpu()),
        }
        del tf_cute
        target_feat = tf_tri
        perm = msa_pass_permutations(batch["msa_mask"], 1, generator=torch.Generator(device=device).manual_seed(seed))[0]
        msa_obj = MSA.from_batch(batch)
        pm_bool = batch["seq_mask"].to(torch.bool)
        pm_evo = (pm_bool[:, None] & pm_bool[None, :]).to(target_feat.dtype)
        sm_evo = batch["seq_mask"].to(target_feat.dtype)

        snapshots: dict[str, dict[str, torch.Tensor]] = {}
        for bk_name, mdl_ref in (("triton", m_tri), ("cute", m_cute)):
            ops = mdl_ref.trunk_ops
            if not ops.offload_whole_trunk:
                raise RuntimeError("trunk_stage_bisection expects offload_whole_trunk=True")
            p_evo = mdl_ref.evoformer_scope
            residual_stream = grid = template_grid = sum_grid = slabs = None
            snap: dict[str, torch.Tensor] = {}
            try:
                if ops.trimul_tiles:
                    slabs = HostSlabs(n_tokens, config.pair_channel, target_feat.dtype, pin=True)
                if ops.residual_pair_format is not None:
                    residual_stream = ResidualPairStream(
                        n_tokens,
                        device,
                        ops.band_rows,
                        fmt=ops.residual_pair_format,
                        backend=ops.residual_pair_backend,
                        prefetch_depth=ops.copy.depth("trunk"),
                        read_only_hi_bypass=ops.residual_read_only_hi_bypass,
                        hi_placement=ops.residual_pair_hi_placement,
                        slabs=slabs,
                    )
                    stream: Any = residual_stream
                else:
                    grid = HostGrid(n_tokens, config.pair_channel, target_feat.dtype, pin=True)
                    stream = PairStream(
                        grid, device, ops.band_rows, prefetch_depth=ops.copy.depth("trunk"), slabs=slabs
                    )
                template_grid = HostGrid(
                    n_tokens, template_channels(p_evo.child("template_embedding")), target_feat.dtype, pin=True
                )
                if ops.template_sum_in_host:
                    sum_grid = HostGrid(n_tokens, template_grid.channels, target_feat.dtype, pin=True)

                embed_pair_to_host(
                    p_evo,
                    batch,
                    target_feat,
                    stream,
                    recycled=False,
                    max_relative_idx=config.max_relative_idx,
                    max_relative_chain=config.max_relative_chain,
                )
                snap["post_embed"] = _extract_pair_cpu(stream)

                stream = embed_template_pair(
                    p_evo, batch, stream, pm_evo, ops=ops, template_grid=template_grid, template_sum_grid=sum_grid
                )
                snap["post_template"] = _extract_pair_cpu(stream)

                stream = embed_process_msa(p_evo, msa_obj, stream, pm_evo, target_feat, permutation=perm, num_msa=config.num_msa, ops=ops)
                snap["post_msa"] = _extract_pair_cpu(stream)

                prev_single = torch.zeros(n_tokens, config.seq_channel, dtype=torch.float32, device=device)
                single0 = embed_single(p_evo, target_feat, prev_single)
                del prev_single
                snap["post_single_embed"] = single0.detach().cpu()

                pair1, single1 = ops.pairformer_stack(
                    p_evo.params,
                    stream,
                    single0,
                    pm_evo,
                    sm_evo,
                    scope=p_evo.full_scope(PAIRFORMER_SUBSCOPE),
                    num_layers=1,
                )
                snap["post_block0_real_pair"] = _extract_pair_cpu(pair1)
                snap["post_block0_real_single"] = single1.detach().cpu()
                del single0, single1, pair1
            finally:
                if slabs is not None:
                    slabs.close()
                if sum_grid is not None:
                    sum_grid.close()
                if template_grid is not None:
                    template_grid.close()
                if residual_stream is not None:
                    residual_stream.close()
                    release_cached_blocks(device)
                if grid is not None:
                    grid.close()
            snapshots[bk_name] = snap
            gc.collect()
            torch.cuda.empty_cache()

        for key_p in ("post_embed", "post_template", "post_msa", "post_block0_real_pair"):
            stage_out[key_p] = _pair_cmp(snapshots["cute"][key_p], snapshots["triton"][key_p])
        for key_s in ("post_single_embed", "post_block0_real_single"):
            stage_out[key_s] = _single_cmp(snapshots["cute"][key_s], snapshots["triton"][key_s])
        return stage_out

    trunk_stage_bisection = _run_c0(mdl_tri, mdl_cute, gathers_t)
    print(f"[parity] trunk_stage_bisection: {json.dumps(trunk_stage_bisection, sort_keys=True)}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    emb_t = mdl_tri.run_trunk(batch, num_recycles=recycles, generator=torch.Generator(device=device).manual_seed(seed), gathers=gathers_t)
    tri_s_cpu = emb_t["single"].detach().cpu()
    tri_p_cpu = _extract_pair_cpu(emb_t["pair"])

    def _diff_coords(mdl: AF3Model, skw: dict[str, Any], emb: dict[str, Any]) -> torch.Tensor:
        out = mdl.sample_diffusion(
            batch, emb, num_steps=steps, num_samples=samples, gathers=gathers_t,
            generator=torch.Generator(device=device).manual_seed(seed + 101), **skw,
        )
        return out["atom_positions"].detach().cpu().float()

    coords_tri_on_tri = _diff_coords(mdl_tri, skw_tri, emb_t)
    coords_cute_on_tri = _diff_coords(mdl_cute, skw_cute, emb_t)
    emb_pert = dict(emb_t)
    emb_pert["single"] = emb_t["single"] + (torch.randn(emb_t["single"].shape, generator=g_cpu) * 1e-3).to(
        device=device, dtype=emb_t["single"].dtype
    )
    coords_tri_pert1e3 = _diff_coords(mdl_tri, skw_tri, emb_pert)
    del emb_pert
    close_pair(emb_t)
    del emb_t
    gc.collect()
    torch.cuda.empty_cache()

    emb_c = mdl_cute.run_trunk(batch, num_recycles=recycles, generator=torch.Generator(device=device).manual_seed(seed), gathers=gathers_t)
    cute_s_cpu = emb_c["single"].detach().cpu()
    cute_p_cpu = _extract_pair_cpu(emb_c["pair"])
    coords_tri_on_cute = _diff_coords(mdl_tri, skw_tri, emb_c)
    close_pair(emb_c)
    del emb_c
    gc.collect()
    torch.cuda.empty_cache()

    def _coord_diff(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
        pa, pb = a[coord_mask], b[coord_mask]
        d = pa - pb
        return {
            "max_abs_diff": round(float(d.abs().max().item()), 6) if d.numel() else 0.0,
            "unaligned_rmsd": round(float(torch.sqrt((d**2).sum(dim=-1).mean()).item()), 6) if d.numel() else 0.0,
            "kabsch_rmsd": round(_kabsch_rmsd(pa, pb), 6),
        }

    return {
        "stage": "parity",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "gpu_name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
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
        "ops_n2560_real_mask": ops_parity,
        "trunk_block0_real_weights": block0_parity,
        "block0_sublayer_bisection": sublayer_bisection,
        "block0_vs_torch_n256": vs_torch_n256,
        "trunk_stage_bisection": trunk_stage_bisection,
        "full_trunk_48_blocks": {
            "single": _tensor_err_stats(cute_s_cpu, tri_s_cpu),
            "pair": _tensor_err_stats(cute_p_cpu, tri_p_cpu),
        },
        "diffusion_isolation": {
            "cute_vs_triton_same_triton_trunk": _coord_diff(coords_cute_on_tri, coords_tri_on_tri),
            "triton_cute_trunk_vs_triton_trunk": _coord_diff(coords_tri_on_cute, coords_tri_on_tri),
            "triton_1e3_single_perturbation_floor": _coord_diff(coords_tri_pert1e3, coords_tri_on_tri),
        },
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired CuTe vs Triton profiling and AF3 E2E benchmark")
    p.add_argument("--stage", choices=("check", "ops", "parity", "e2e", "all"), default="check")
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
    elif args.stage == "parity":
        rep = run_parity_stage(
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
