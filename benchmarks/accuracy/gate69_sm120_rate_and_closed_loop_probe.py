"""Gate 69 follow-up probe: SM120 precision rate probe, 4k TriAttn FP8 rescue, and fixed closed-loop chain control.

Answers the three Decision 7(a) questions without editing ``src/``:
  - Part 1 (Hardware Rate Probe, ``--part rate``): Measures cuBLAS (``BF16``, ``FP16``, ``FP8 E4M3`` tensor & rowwise,
    ``INT8``) and Triton ``tl.dot`` (``BF16``, ``FP16``, ``FP8 E4M3``, ``INT8`` + PTX MMA audit) ops/SM/clock on the
    active GPU (RTX PRO 6000 ``sm_120``) across ``8192^3``, ``4096^3``, and banded ``256x4096x4096`` shapes with
    warm interleaved rounds, drop-first-call checks, and live SM-clock/power/throttle telemetry, plus an installed
    CuTe DSL (``cutlass``) 8-bit MMA/dtype file:line audit.
  - Part 2 (``TriAttn`` ``FP8`` 4k Rescue, ``--part triattn_fp8``): Tests whether exact ``FP32`` scaling (vs UE8M0
    MXFP8), FlashAttention-3 tilewise ``1x64`` scaling, and zero-cost weight-folded ``R_32`` combined with ``O(w N^2)``
    diagonal excision rescue ``FP8`` ``TriAttn`` at ``4k_10fd`` (and ``2k_30gd``) across ``AF3`` and ``Boltz-2``.
  - Part 3 (Fixed Closed-Loop Chain Control, ``--part closed_loop``): Fixes Gate 68's ``cf_pf_wrapper`` block-47
    basis-mismatch bug (preserving ``pair_in`` across blocks during delta-skip and restoring ``prev_pair`` only at the
    recycle boundary), tests true ``delta_skip`` and ``late_half_skip`` on converged ``intra`` / ``distant_inter``
    blocks, tests causal role-aware ``adaptive_prec_inter_guard``, and evaluates interface-guarded early stopping.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import gc  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.attention_input_error import RULE_7_BAR, RULE_B_BAR  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    E4M3_MAX,
    _bf16_ulp_noise,
    _fp32_attn,
    _null_mean,
    _patched_attrs,
    _query_gpu_stats,
    _ratio_record,
    _round_e4m3,
    _sampled_blocks,
    error_summary,
    per_vector_errors,
    quant_int8_sym,
    quant_mxfp8,
)
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload  # noqa: E402
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    _rel_rmse,
    apply_channel_rotation,
    randomized_hadamard,
)
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    DEFAULT_AF3_RECYCLES,
    DEFAULT_BOLTZ2_RECYCLES,
    _boltz2_contact_mass,
    _StopAfterTrunkRecycles,
    quantize_diag_excised_2d,
)
from benchmarks.accuracy.gate68_diag_compute_and_chain_probe import (  # noqa: E402
    DEFAULT_TRIATTN_ROWS,
    _aggregate_triattn,
    _build_frozen_token_mask,
    _score_contact_jaccard,
    _score_pair_by_category,
    build_chain_info,
    chain_contact_matrix,
    classify_chain_blocks,
    compute_chain_block_deltas,
    diag_excised_triattn_lse,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

DEFAULT_RATE_SHAPES: tuple[tuple[int, int, int], ...] = (
    (8192, 8192, 8192),
    (4096, 4096, 4096),
    (256, 4096, 4096),
)
DEFAULT_FP8_BAND_WIDTHS = (0, 1, 4, 8)
DEFAULT_TILE_K = 64


# ------------------------------------------------------------------ Part 1: Hardware Precision Rate Probe


def _query_gpu_telemetry(pci_bus_id: str | None = None) -> dict[str, Any]:
    """Read live SM clock (MHz), power (W), and throttle reason from nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=pci.bus_id,clocks.current.sm,clocks.max.sm,power.draw,power.limit,clocks_throttle_reasons.active",
        "--format=csv,noheader,nounits",
    ]
    if pci_bus_id:
        cmd.insert(1, f"--id={pci_bus_id}")
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        if not out:
            return {"error": "empty nvidia-smi output"}
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            return {"raw": line}
        return {
            "pci_bus_id": parts[0],
            "sm_clock_mhz": float(parts[1]) if parts[1] not in ("N/A", "[N/A]") else None,
            "sm_clock_max_mhz": float(parts[2]) if parts[2] not in ("N/A", "[N/A]") else None,
            "power_draw_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]") else None,
            "power_limit_w": float(parts[4]) if parts[4] not in ("N/A", "[N/A]") else None,
            "throttle_reasons": parts[5],
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _active_pci_bus_id(device: torch.device) -> str | None:
    bus = os.environ.get("SF_CARD_BUS", "").strip()
    if bus:
        return bus
    if device.type == "cuda" and hasattr(torch.cuda, "get_device_properties"):
        idx = device.index or 0
        try:
            # Query via nvidia-smi order if CUDA_VISIBLE_DEVICES is single numeric index.
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            if cvd.isdigit():
                out = subprocess.check_output(
                    ["nvidia-smi", f"--id={cvd}", "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
                if out:
                    return out.splitlines()[0].strip()
        except Exception:
            pass
        _ = idx
    return None


def compute_ops_per_sm_per_clock(
    m: int,
    n: int,
    k: int,
    median_ms: float,
    sm_count: int,
    sm_clock_mhz: float | None,
) -> dict[str, Any]:
    """Compute TFLOPS/TOPS and ops/SM/clock from median duration and sampled SM clock."""
    ops = 2.0 * float(m) * float(n) * float(k)
    sec = max(float(median_ms) * 1e-3, 1e-12)
    tops = ops / sec / 1e12
    ops_per_sm_clk = None
    if sm_clock_mhz is not None and sm_clock_mhz > 0 and sm_count > 0:
        ops_per_sm_clk = round(ops / (sec * float(sm_count) * float(sm_clock_mhz) * 1e6), 1)
    return {
        "tops": round(tops, 2),
        "ops_per_sm_per_clock_proxy": ops_per_sm_clk,
    }


def _interleaved_time_variants(
    variants: dict[str, Callable[[], Any]],
    *,
    warmup: int = 5,
    repeats: int = 15,
    pci_bus_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Warm every variant in both orders, then time alternating rounds with clock telemetry."""
    names = list(variants.keys())
    if not names:
        return {}
    # Warm every variant forward and reverse (gpu-ab-kernel-timing rule).
    for _ in range(max(1, warmup)):
        for nm in names:
            variants[nm]()
        for nm in reversed(names):
            variants[nm]()
    torch.cuda.synchronize()

    times_ms: dict[str, list[float]] = {nm: [] for nm in names}
    clocks_mhz: dict[str, list[float]] = {nm: [] for nm in names}
    powers_w: dict[str, list[float]] = {nm: [] for nm in names}
    throttles: dict[str, set[str]] = {nm: set() for nm in names}

    for r in range(repeats):
        order = names if (r % 2 == 0) else list(reversed(names))
        for nm in order:
            fn = variants[nm]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times_ms[nm].append(float(start.elapsed_time(end)))
            if r in (0, repeats // 2, repeats - 1):
                tel = _query_gpu_telemetry(pci_bus_id)
                if tel.get("sm_clock_mhz") is not None:
                    clocks_mhz[nm].append(float(tel["sm_clock_mhz"]))
                if tel.get("power_draw_w") is not None:
                    powers_w[nm].append(float(tel["power_draw_w"]))
                if tel.get("throttle_reasons"):
                    throttles[nm].add(str(tel["throttle_reasons"]))

    out: dict[str, dict[str, Any]] = {}
    for nm in names:
        ts = times_ms[nm]
        med = statistics.median(ts)
        drop1_med = statistics.median(ts[1:]) if len(ts) > 1 else med
        clk_med = statistics.median(clocks_mhz[nm]) if clocks_mhz[nm] else None
        pwr_med = statistics.median(powers_w[nm]) if powers_w[nm] else None
        out[nm] = {
            "rounds": len(ts),
            "median_ms": round(med, 4),
            "drop_first_median_ms": round(drop1_med, 4),
            "min_ms": round(min(ts), 4),
            "max_ms": round(max(ts), 4),
            "sm_clock_mhz_med": round(clk_med, 1) if clk_med is not None else None,
            "power_draw_w_med": round(pwr_med, 1) if pwr_med is not None else None,
            "throttle_reasons": sorted(throttles[nm]),
        }
    return out


def _run_triton_dot_probe(
    m: int,
    n: int,
    k: int,
    *,
    warmup: int = 3,
    repeats: int = 11,
    pci_bus_id: str | None = None,
    sm_count: int = 1,
) -> dict[str, Any]:
    """Probe Triton ``tl.dot`` runnability, PTX MMA instructions, and ops/SM/clock for BF16, FP16, FP8, INT8."""
    try:
        import triton
        import triton.language as tl
    except Exception as exc:
        return {"error": f"triton unavailable: {type(exc).__name__}: {exc}"}

    @triton.jit
    def _gemm_kernel(
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        OUT_INT32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32 if OUT_INT32 else tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            if OUT_INT32:
                acc = tl.dot(a, b, acc, out_dtype=tl.int32)
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc)

    dev = torch.device("cuda")
    bm, bn, bk = 128, 128, 64
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    configs: list[tuple[str, torch.dtype, torch.dtype, bool]] = [
        ("triton_bf16", torch.bfloat16, torch.float32, False),
        ("triton_fp16", torch.float16, torch.float32, False),
        ("triton_int8", torch.int8, torch.int32, True),
    ]
    if hasattr(torch, "float8_e4m3fn"):
        configs.append(("triton_fp8_e4m3", torch.float8_e4m3fn, torch.float32, False))

    runnable: dict[str, Callable[[], Any]] = {}
    ptx_info: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    tensors: list[torch.Tensor] = []

    for name, in_dt, out_dt, is_i32 in configs:
        try:
            if in_dt == torch.int8:
                a = torch.randint(-4, 5, (m, k), device=dev, dtype=torch.int8)
                b = torch.randint(-4, 5, (k, n), device=dev, dtype=torch.int8)
            else:
                a = torch.randn((m, k), device=dev, dtype=torch.float32).to(in_dt)
                b = torch.randn((k, n), device=dev, dtype=torch.float32).to(in_dt)
            c = torch.empty((m, n), device=dev, dtype=out_dt)
            tensors.extend([a, b, c])
            compiled = _gemm_kernel[grid](
                a, b, c, m, n, k,
                a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, OUT_INT32=is_i32,
                num_warps=4, num_stages=3,
            )
            torch.cuda.synchronize()
            ptx_text = ""
            if hasattr(compiled, "asm") and isinstance(compiled.asm, dict):
                ptx_text = str(compiled.asm.get("ptx", ""))
            mma_lines = sorted(
                set(re.findall(r"(?:mma|wgmma|tcgen05)\.[a-zA-Z0-9._]+", ptx_text))
            )[:8]
            ptx_info[name] = {
                "runnable": True,
                "mma_opcodes": mma_lines,
                "has_native_mma": bool(mma_lines),
            }
            runnable[name] = (
                lambda _a=a, _b=b, _c=c, _i32=is_i32: _gemm_kernel[grid](
                    _a, _b, _c, m, n, k,
                    _a.stride(0), _a.stride(1), _b.stride(0), _b.stride(1), _c.stride(0), _c.stride(1),
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, OUT_INT32=_i32,
                    num_warps=4, num_stages=3,
                )
            )
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"

    timed = _interleaved_time_variants(runnable, warmup=warmup, repeats=repeats, pci_bus_id=pci_bus_id)
    bf16_ms = timed.get("triton_bf16", {}).get("median_ms")
    bf16_ops = None
    for name, rec in timed.items():
        stats = compute_ops_per_sm_per_clock(m, n, k, rec["median_ms"], sm_count, rec["sm_clock_mhz_med"])
        rec.update(stats)
        rec.update(ptx_info.get(name, {}))
        if name == "triton_bf16":
            bf16_ops = stats["ops_per_sm_per_clock_proxy"]
    for name, rec in timed.items():
        if bf16_ms and rec["median_ms"] > 0:
            rec["speedup_vs_triton_bf16"] = round(bf16_ms / rec["median_ms"], 3)
        if bf16_ops and rec.get("ops_per_sm_per_clock_proxy"):
            rec["ops_per_sm_clock_ratio_proxy_vs_bf16"] = round(rec["ops_per_sm_per_clock_proxy"] / bf16_ops, 3)

    tensors.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return {"shape": [m, n, k], "variants": timed, "errors": errors}


def audit_cute_dsl_8bit_support() -> dict[str, Any]:
    """Audit installed CuTe DSL (``cutlass``) for native 8-bit / 4-bit dtypes and MMA atoms with file:line citations."""
    try:
        import cutlass
        import cutlass.cute as cute
    except Exception as exc:
        return {"installed": False, "error": f"{type(exc).__name__}: {exc}"}

    root = Path(inspect.getfile(cutlass)).resolve().parent
    dtype_attrs = {}
    for attr in ("Float8E4M3FN", "Float8E5M2", "Float4E2M1FN", "Int8", "Uint8", "BFloat16", "Float16"):
        if hasattr(cutlass, attr):
            dtype_attrs[attr] = repr(getattr(cutlass, attr))
        elif hasattr(cute, attr):
            dtype_attrs[attr] = repr(getattr(cute, attr))

    patterns = (
        ("sm120_or_blackwell_mma", re.compile(r"SM120|MmaF8|MmaF4|MmaI8|Float8E4M3FN|Float4E2M1FN|block_scaled")),
    )
    hits: list[dict[str, Any]] = []
    for py_file in sorted(root.rglob("*.py")):
        if len(hits) >= 24:
            break
        try:
            text = py_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if any(pat.search(line) for _, pat in patterns):
                if any(k in line for k in ("class ", "def ", "Float8E4M3", "Float4E2M1", "SM120", "Mma")):
                    hits.append({"file_line": f"{py_file.relative_to(root.parent)}:{lineno}", "snippet": line.strip()[:120]})
                    if len(hits) >= 24:
                        break
    return {
        "installed": True,
        "version": getattr(cutlass, "__version__", "unknown"),
        "package_root": str(root),
        "dtype_attrs": dtype_attrs,
        "citations": hits,
    }


def run_hardware_rate_probe(
    device: torch.device,
    *,
    shapes: Sequence[tuple[int, int, int]] = DEFAULT_RATE_SHAPES,
    warmup: int = 5,
    repeats: int = 15,
) -> dict[str, Any]:
    """Run Part 1: cuBLAS + Triton ``tl.dot`` + CuTe DSL audit on the active GPU."""
    if device.type != "cuda":
        return {"error": "CUDA device required for hardware rate probe", "cute_audit": audit_cute_dsl_8bit_support()}

    props = torch.cuda.get_device_properties(device)
    sm_count = int(props.multi_processor_count)
    pci_bus = _active_pci_bus_id(device)
    baseline_tel = _query_gpu_telemetry(pci_bus)

    cublas_results: dict[str, Any] = {}
    for m, n, k in shapes:
        tag = f"{m}x{n}x{k}"
        # Use identical TN layout ([M, K] @ [N, K]^T) across BF16, FP16, INT8, and FP8 for fair cuBLAS comparison.
        a_bf = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        b_bf = torch.randn((n, k), device=device, dtype=torch.bfloat16).t()
        a_fp = a_bf.to(torch.float16)
        b_fp = torch.randn((n, k), device=device, dtype=torch.float16).t()

        variants: dict[str, Callable[[], Any]] = {
            "cublas_bf16": lambda _a=a_bf, _b=b_bf: torch.mm(_a, _b),
            "cublas_fp16": lambda _a=a_fp, _b=b_fp: torch.mm(_a, _b),
        }
        errors: dict[str, str] = {}
        extra_tensors: list[torch.Tensor] = [a_bf, b_bf, a_fp, b_fp]

        # INT8 cuBLAS via torch._int_mm (TN layout [M, K] @ [N, K]^T)
        if hasattr(torch, "_int_mm"):
            try:
                a_i8 = torch.randint(-4, 5, (m, k), device=device, dtype=torch.int8)
                b_i8 = torch.randint(-4, 5, (n, k), device=device, dtype=torch.int8).t()
                _ = torch._int_mm(a_i8, b_i8)
                torch.cuda.synchronize()
                extra_tensors.extend([a_i8, b_i8])
                variants["cublas_int8"] = lambda _a=a_i8, _b=b_i8: torch._int_mm(_a, _b)
            except Exception as exc:
                errors["cublas_int8"] = f"{type(exc).__name__}: {exc}"

        # FP8 E4M3 cuBLAS via torch._scaled_mm (tensor-scaled fast/accurate & rowwise-scaled)
        if hasattr(torch, "float8_e4m3fn") and hasattr(torch, "_scaled_mm"):
            a_f8 = a_bf.to(torch.float8_e4m3fn)
            b_f8_col = torch.randn((n, k), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
            sa_1 = torch.ones((1,), device=device, dtype=torch.float32)
            sb_1 = torch.ones((1,), device=device, dtype=torch.float32)
            extra_tensors.extend([a_f8, b_f8_col, sa_1, sb_1])

            for vname, sa, sb, fast_acc in (
                ("cublas_fp8_e4m3_tensor_fast", sa_1, sb_1, True),
                ("cublas_fp8_e4m3_tensor_acc", sa_1, sb_1, False),
                (
                    "cublas_fp8_e4m3_rowwise",
                    torch.ones((m, 1), device=device, dtype=torch.float32),
                    torch.ones((1, n), device=device, dtype=torch.float32),
                    True,
                ),
            ):
                try:
                    _ = torch._scaled_mm(
                        a_f8, b_f8_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=fast_acc
                    )
                    torch.cuda.synchronize()
                    extra_tensors.extend([sa, sb])
                    variants[vname] = (
                        lambda _a=a_f8, _b=b_f8_col, _sa=sa, _sb=sb, _fa=fast_acc: torch._scaled_mm(
                            _a, _b, scale_a=_sa, scale_b=_sb, out_dtype=torch.bfloat16, use_fast_accum=_fa
                        )
                    )
                except Exception as exc:
                    errors[vname] = f"{type(exc).__name__}: {exc}"

        timed = _interleaved_time_variants(variants, warmup=warmup, repeats=repeats, pci_bus_id=pci_bus)
        bf_ms = timed["cublas_bf16"]["median_ms"]
        bf_ops_clk = compute_ops_per_sm_per_clock(
            m, n, k, bf_ms, sm_count, timed["cublas_bf16"]["sm_clock_mhz_med"]
        )["ops_per_sm_per_clock_proxy"]
        for vname, rec in timed.items():
            stats = compute_ops_per_sm_per_clock(m, n, k, rec["median_ms"], sm_count, rec["sm_clock_mhz_med"])
            rec.update(stats)
            rec["speedup_vs_bf16"] = round(bf_ms / max(rec["median_ms"], 1e-9), 3)
            if bf_ops_clk and stats["ops_per_sm_per_clock_proxy"]:
                rec["ops_per_sm_clock_ratio_proxy_vs_bf16"] = round(
                    stats["ops_per_sm_per_clock_proxy"] / bf_ops_clk, 3
                )
        cublas_results[tag] = {"shape": [m, n, k], "variants": timed, "errors": errors}
        extra_tensors.clear()
        gc.collect()
        torch.cuda.empty_cache()

    triton_4k = _run_triton_dot_probe(4096, 4096, 4096, warmup=3, repeats=11, pci_bus_id=pci_bus, sm_count=sm_count)
    return {
        "gpu_name": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "sm_count": sm_count,
        "pci_bus_id": pci_bus,
        "baseline_telemetry": baseline_tel,
        "note": (
            "ops_per_sm_per_clock_proxy uses sampled nvidia-smi SM clocks (time-times-clock proxy, "
            "not independently profiled hardware cycles)."
        ),
        "cublas": cublas_results,
        "triton_dot_4096": triton_4k,
        "cute_audit": audit_cute_dsl_8bit_support(),
    }


# ------------------------------------------------------------------ Part 2: TriAttn FP8 4k Rescue Quantizers


def quant_fp8_fp32scale_last(x: torch.Tensor) -> torch.Tensor:
    """Per-vector FP8 E4M3FN using exact FP32 scale ``amax / 448`` (no UE8M0 power-of-two quantization loss)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, (amax / E4M3_MAX).clamp_min(1e-30), torch.ones_like(amax))
    dec = _round_e4m3(xf / scale) * scale
    return torch.where(amax > 0, dec, torch.zeros_like(dec)).to(x.dtype)


def quant_fp8_tile_token(x: torch.Tensor, tile_k: int = DEFAULT_TILE_K, *, exact_scale: bool = True) -> torch.Tensor:
    """FlashAttention-3 style blockwise FP8 E4M3FN over ``[tile_k, D]`` tiles along the sequence axis ``dim=-2``.

    Each tile of ``tile_k`` tokens shares one scale (per ``(batch, head, tile)``), matching hardware FlashAttention-3
    ``K/V`` tile scaling without any extra HBM scale traffic.
    """
    xf = x.float()
    n = xf.shape[-2]
    d = xf.shape[-1]
    pad = (-n) % tile_k
    if pad:
        xf = F.pad(xf, (0, 0, 0, pad))
    tiles = xf.unflatten(-2, (-1, tile_k))  # [..., n_tiles, tile_k, D]
    amax = tiles.abs().amax(dim=(-2, -1), keepdim=True)
    if exact_scale:
        scale = torch.where(amax > 0, (amax / E4M3_MAX).clamp_min(1e-30), torch.ones_like(amax))
    else:
        raw = (amax / E4M3_MAX).clamp_min(2.0**-127)
        exp = torch.clamp(torch.ceil(torch.log2(raw)), min=-127.0, max=127.0)
        scale = torch.where(amax > 0, torch.pow(2.0, exp), torch.ones_like(amax))
    dec = _round_e4m3(tiles / scale) * scale
    dec = torch.where(amax > 0, dec, torch.zeros_like(dec))
    out = dec.reshape(*xf.shape[:-2], -1, d)[..., :n, :]
    return out.to(x.dtype)


def evaluate_triattn_fp8_rescue(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    widths: Sequence[int] = DEFAULT_FP8_BAND_WIDTHS,
    sample_rows: int = DEFAULT_TRIATTN_ROWS,
    seed: int = 1,
) -> dict[str, Any]:
    """Part 2: Evaluate FP32-scaled, FA3 tilewise, and weight-folded R_32 + diagonal-band FP8 TriAttn."""
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads

    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    b_full = torch.empty((heads, n, n), device=act.device, dtype=act.dtype)
    layer_norm_linear(
        act, w.norm_scale, w.norm_offset, w.pair_bias,
        out=b_full.permute(1, 2, 0), fast_variance=fast_variance, backend="torch",
    )
    b_eff = b_full.transpose(-1, -2) if (transpose and not bias_from_untransposed) else b_full
    b_ex = b_eff[:, valid_idx][:, :, valid_idx].contiguous()
    del b_full, b_eff

    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    rows = act.transpose(0, 1)[row_idx][:, valid_idx] if transpose else act[row_idx][:, valid_idx]
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_variance, backend="torch")
    q_ex, k_ex, v_ex = proj.split(hd, dim=-1)
    q_ex = q_ex.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    k_ex = k_ex.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    v_ex = v_ex.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    del proj, rows, w_qkv

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_sub = km_raw[row_idx][:, valid_idx].bool()

    ref_out = _fp32_attn(q_ex, k_ex, v_ex, b_ex, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    all_null_stats = []
    for s_idx in range(3):
        g_q = torch.Generator(device=act.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=act.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=act.device).manual_seed(seed * 2011 + 300 + s_idx)
        g_b = torch.Generator(device=act.device).manual_seed(seed * 2011 + 400 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_ex, g_q), _bf16_ulp_noise(k_ex, g_k), _bf16_ulp_noise(v_ex, g_v),
            _bf16_ulp_noise(b_ex, g_b), km_sub, mask_mode=mask_mode,
        )
        all_null_stats.append(
            error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec))
        )
    null_all = _null_mean(all_null_stats)

    def _score(ao: torch.Tensor) -> dict[str, Any]:
        return _ratio_record(per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec), null_all)

    qf, kf, vf, bf = q_ex.float(), k_ex.float(), v_ex.float(), b_ex.float()
    r32 = randomized_hadamard(dim, seed=0, device=act.device)
    qr = apply_channel_rotation(qf, r32, inverse=False)
    kr = apply_channel_rotation(kf, r32, inverse=False)
    vr = apply_channel_rotation(vf, r32, inverse=False)

    # Quantized operands: MXFP8 (UE8M0), exact FP32-scaled per-token FP8, FA3 tile64 FP8, and INT8 controls.
    q_mx, k_mx, v_mx = quant_mxfp8(qf, dim), quant_mxfp8(kf, dim), quant_mxfp8(vf, dim)
    q_f32, k_f32, v_f32 = quant_fp8_fp32scale_last(qf), quant_fp8_fp32scale_last(kf), quant_fp8_fp32scale_last(vf)
    q_t64, k_t64, v_t64 = (
        quant_fp8_tile_token(qf, DEFAULT_TILE_K),
        quant_fp8_tile_token(kf, DEFAULT_TILE_K),
        quant_fp8_tile_token(vf, DEFAULT_TILE_K),
    )

    qr_mx, kr_mx = quant_mxfp8(qr, dim), quant_mxfp8(kr, dim)
    qr_f32, kr_f32, vr_f32 = quant_fp8_fp32scale_last(qr), quant_fp8_fp32scale_last(kr), quant_fp8_fp32scale_last(vr)
    qr_t64, kr_t64, vr_t64 = (
        quant_fp8_tile_token(qr, DEFAULT_TILE_K),
        quant_fp8_tile_token(kr, DEFAULT_TILE_K),
        quant_fp8_tile_token(vr, DEFAULT_TILE_K),
    )

    q_i8, k_i8, v_i8 = quant_int8_sym(qf, dim), quant_int8_sym(kf, dim), quant_int8_sym(vf, dim)

    # Unrotate Q,K back for exact band + rotated bulk equivalence (R_32 is orthonormal: (Q R)(K R)^T == Q K^T).
    # In exact diag-excised attention, exact band uses (qf, kf, vf) while off-band bulk uses quantized (q_bg, k_bg, v_bg).
    # For rotated V, we run attention with vr_q then apply R_32^T to the output!
    def _rot_v_attn(q_bg, k_bg, vr_bg, bw: int | None) -> torch.Tensor:
        if bw is None:
            out_r = _fp32_attn(q_bg, k_bg, vr_bg, bf, km_sub, mask_mode=mask_mode)
            return apply_channel_rotation(out_r, r32, inverse=True)
        # Note: exact band uses (qf, kf, vr) in rotated-V basis so LSE merge happens cleanly before single R_32^T!
        out_r = diag_excised_triattn_lse(qf, kf, vr, bf, q_bg, k_bg, vr_bg, bf, row_pos, width=bw, key_mask_sub=km_sub)
        return apply_channel_rotation(out_r, r32, inverse=True)

    arms_out: dict[str, Any] = {
        # Reference controls
        "qkv_int8_w4_ctrl": _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_i8, k_i8, v_i8, bf, row_pos, width=4, key_mask_sub=km_sub)
        ),
        "qk_mxfp8_raw": _score(_fp32_attn(q_mx, k_mx, vf, bf, km_sub, mask_mode=mask_mode)),
        "qk_mxfp8_r32": _score(_fp32_attn(qr_mx, kr_mx, vf, bf, km_sub, mask_mode=mask_mode)),
        "qkv_mxfp8_w4_ctrl": _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_mx, k_mx, v_mx, bf, row_pos, width=4, key_mask_sub=km_sub)
        ),
        # Exact FP32-scale FP8 (no UE8M0 loss), raw and R_32
        "qk_fp8s_raw": _score(_fp32_attn(q_f32, k_f32, vf, bf, km_sub, mask_mode=mask_mode)),
        "qkv_fp8s_raw": _score(_fp32_attn(q_f32, k_f32, v_f32, bf, km_sub, mask_mode=mask_mode)),
        "qk_fp8s_r32": _score(_fp32_attn(qr_f32, kr_f32, vf, bf, km_sub, mask_mode=mask_mode)),
        "qkv_fp8s_r32qk": _score(_fp32_attn(qr_f32, kr_f32, v_f32, bf, km_sub, mask_mode=mask_mode)),
        "qkv_fp8s_r32qkv": _score(_rot_v_attn(qr_f32, kr_f32, vr_f32, None)),
        # FlashAttention-3 tile64 FP8 raw & R_32
        "qkv_fp8_tile64_raw": _score(_fp32_attn(q_t64, k_t64, v_t64, bf, km_sub, mask_mode=mask_mode)),
        "qkv_fp8_r32qk_tile64_raw": _score(_fp32_attn(qr_t64, kr_t64, v_t64, bf, km_sub, mask_mode=mask_mode)),
    }

    for bw in widths:
        # 1. Exact FP32-scale FP8 + diagonal band (zero rotation!)
        arms_out[f"qk_fp8s_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_f32, k_f32, vf, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_fp8s_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_f32, k_f32, v_f32, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        # 2. Free weight-folded R_32 on Q,K + diagonal band (zero runtime rotation!)
        arms_out[f"qk_mxfp8_r32_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, qr_mx, kr_mx, vf, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qk_fp8s_r32_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, qr_f32, kr_f32, vf, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_fp8s_r32qk_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, qr_f32, kr_f32, v_f32, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        # 3. Full R_32 on Q,K,V (O(N^2) epilogue R_32^T) + diagonal band
        arms_out[f"qkv_fp8s_r32qkv_w{bw}"] = _score(_rot_v_attn(qr_f32, kr_f32, vr_f32, int(bw)))
        # 4. FlashAttention-3 tile64 FP8 + diagonal band (and with free weight-folded R_32 on Q,K / Q,K,V)
        arms_out[f"qkv_fp8_tile64_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, q_t64, k_t64, v_t64, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_fp8_r32qk_tile64_w{bw}"] = _score(
            diag_excised_triattn_lse(qf, kf, vf, bf, qr_t64, kr_t64, v_t64, bf, row_pos, width=int(bw), key_mask_sub=km_sub)
        )
        arms_out[f"qkv_fp8_r32qkv_tile64_w{bw}"] = _score(_rot_v_attn(qr_t64, kr_t64, vr_t64, int(bw)))

    return {
        "transpose": bool(transpose),
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "arms": arms_out,
    }


# ------------------------------------------------------------------ Part 3: Fixed Closed-Loop Chain Control


def apply_closed_loop_precision_chunked(
    pair_gpu: torch.Tensor,
    v_idx: torch.Tensor,
    chain_indices: Sequence[torch.Tensor],
    tier_mat: torch.Tensor,
    *,
    chunk_rows: int = 128,
    inplace: bool = False,
) -> torch.Tensor:
    """Row-chunked bit-exact version of Gate 68's ``_apply_closed_loop_precision_to_grid``.

    Processes ``chunk_rows`` (multiple of 16 for ``de0_t16_*`` tile alignment) valid rows at a time so
    three simultaneous full ``N x N x C`` FP32 quantization buffers are never materialized on GPU.
    """
    if chunk_rows <= 0 or (chunk_rows % 16) != 0:
        raise ValueError(f"chunk_rows must be a positive multiple of 16, got {chunk_rows}")
    n_v = int(v_idx.numel())
    tier_arms = {0: "de0_t16_i4_0lo", 1: "de0_t16_fp8_0lo", 2: "de0_t16_i4_i4lo"}
    used_tiers = set(int(x) for x in torch.unique(tier_mat).tolist())
    out_full = pair_gpu if inplace else pair_gpu.clone()
    if n_v == 0:
        return out_full

    tmap: torch.Tensor | None = None
    if len(used_tiers) > 1:
        tmap = torch.full((n_v, n_v), 2, device=pair_gpu.device, dtype=torch.int8)
        m = len(chain_indices)
        for i in range(m):
            ii = chain_indices[i].to(device=pair_gpu.device)
            for j in range(m):
                jj = chain_indices[j].to(device=pair_gpu.device)
                tmap[ii[:, None], jj[None, :]] = int(tier_mat[i, j].item())

    only_tier = next(iter(used_tiers)) if len(used_tiers) == 1 else None
    for r0 in range(0, n_v, chunk_rows):
        r1 = min(n_v, r0 + chunk_rows)
        rows_i = v_idx[r0:r1]
        z_chunk = pair_gpu[rows_i][:, v_idx]
        if only_tier is not None:
            out_chunk = quantize_diag_excised_2d(z_chunk, tier_arms[only_tier], row_offset=r0).to(z_chunk.dtype)
        else:
            assert tmap is not None
            t_chunk = tmap[r0:r1]
            out_chunk = z_chunk.clone()
            chunk_tiers = set(int(x) for x in torch.unique(t_chunk).tolist())
            for t_id in chunk_tiers:
                q_chunk = quantize_diag_excised_2d(z_chunk, tier_arms[t_id], row_offset=r0).to(z_chunk.dtype)
                out_chunk = torch.where((t_chunk == t_id).unsqueeze(-1), q_chunk, out_chunk)
                del q_chunk
        out_full[rows_i[:, None], v_idx[None, :]] = out_chunk
        del z_chunk, out_chunk

    if tmap is not None:
        del tmap
    return out_full


def choose_role_aware_tiers(
    deltas: torch.Tensor,
    prev_deltas: torch.Tensor | None,
    blk_cat: torch.Tensor,
) -> torch.Tensor:
    """Role-aware closed-loop precision tiers driven by live ``delta_{c1,c2}`` and causal chain roles.

    Tiers: ``0`` = DiagExcised 4-bit GPU-only (0-bit host), ``1`` = DiagExcised FP8 GPU-only (0-bit host),
    ``2`` = DiagExcised 4b+4b GPU+host polish.

    Rules (no hardcoded pass index):
      - ``distant_inter`` (cat == 2): stays in tier ``0`` (``4b_0lo``) unless ``delta <= 0.04`` -> tier ``1`` (still 0-host).
      - ``intra`` (cat == 0): ``delta > 0.08`` -> tier ``0``, ``0.05 < delta <= 0.08`` -> tier ``1``,
        ``delta <= 0.05`` or plateau -> tier ``2`` polish.
      - ``active_inter`` (cat == 1, docking interfaces): never drops below tier ``1`` (``fp8_0lo``); promotes to
        tier ``2`` (``4b+4b`` polish) once ``delta <= 0.09`` or plateau.
    """
    m = deltas.shape[0]
    tiers = torch.zeros((m, m), dtype=torch.int8)
    for i in range(m):
        for j in range(m):
            d = float(deltas[i, j].item())
            cat = int(blk_cat[i, j].item())
            plateau = False
            if prev_deltas is not None:
                pd = float(prev_deltas[i, j].item())
                if pd > 1e-6 and (d / pd) > 0.85 and d < 0.10:
                    plateau = True
            if cat == 2:
                tiers[i, j] = 1 if d <= 0.04 else 0
            elif cat == 1:
                tiers[i, j] = 2 if (plateau or d <= 0.09) else 1
            else:
                if plateau or d <= 0.05:
                    tiers[i, j] = 2
                elif d <= 0.08:
                    tiers[i, j] = 1
                else:
                    tiers[i, j] = 0
    return tiers


def apply_fixed_delta_skip_stack(
    blocks: Sequence[Any],
    pair_in: torch.Tensor,
    single: torch.Tensor | None,
    pair_mask: torch.Tensor,
    seq_mask: torch.Tensor,
    *,
    policy: FastPolicy,
    conventions: Any,
    inplace: bool,
    extra_logit_bias: Any,
    fmask: torch.Tensor,
    frozen_blocks: torch.Tensor,
    chain_indices: Sequence[torch.Tensor],
    prev_pair_v: torch.Tensor,
    v_idx_ref: torch.Tensor,
    skip_start_block: int = 0,
    restore_prev_at_end: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fixed Pairformer stack with basis-consistent delta skipping on frozen chain blocks.

    Unlike Gate 68's buggy ``cf_pf_wrapper`` (which injected end-of-block-47 ``prev_pair_v`` into block 0),
    this keeps frozen entries in the exact basis of ``skip_start_block`` (suppressing ``Delta_b`` residual updates
    for ``b >= skip_start_block`` using packed ``act[fmask]`` to avoid a full ``N x N x C`` clone) and optionally
    restores ``prev_pair_v`` block-by-block in place ONLY after the final block at the recycle boundary.
    """
    act = trunk_gpu.working_copy(pair_in, policy.dtype, inplace=inplace)
    s_act = (
        trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
        if single is not None
        else None
    )
    frozen_vals: torch.Tensor | None = None

    for b_idx, blk in enumerate(blocks):
        if b_idx == skip_start_block:
            frozen_vals = act[fmask].clone()
        act, s_act = trunk_gpu._pairformer_iteration(
            blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias,
        )
        if frozen_vals is not None and b_idx >= skip_start_block:
            act[fmask] = frozen_vals

    if frozen_vals is not None:
        del frozen_vals

    if restore_prev_at_end:
        m_ch = len(chain_indices)
        for ci in range(m_ch):
            ti = chain_indices[ci]
            gi = v_idx_ref[ti]
            for cj in range(m_ch):
                if not bool(frozen_blocks[ci, cj].item()):
                    continue
                tj = chain_indices[cj]
                gj = v_idx_ref[tj]
                sub_prev = prev_pair_v[ti][:, tj].to(device=act.device, dtype=act.dtype)
                act[gi[:, None], gj[None, :]] = sub_prev
                del sub_prev

    return act, s_act


# ------------------------------------------------------------------ Model Runner & Aggregation


def evaluate_gate69_verdict(models_data: dict[str, Any]) -> dict[str, Any]:
    verdict: dict[str, Any] = {}
    for m, md in models_data.items():
        ta = md.get("triattn_fp8_summary", {})
        b2 = md.get("closed_loop_counterfactuals", {})
        fp8_winners = [
            k
            for k, v in ta.items()
            if "fp8" in k and v["total"] > 0 and v["rule7_pass"] >= int(0.8 * v["total"])
        ]
        safe_cl = []
        for k, v in b2.items():
            if not isinstance(v, dict) or "contact_scores" not in v:
                continue
            cs = v["contact_scores"]
            pr = v["pair_rel_rmse"]["all"]
            saved = float(v.get("compute_saved_frac", v.get("frozen_n2_area_frac", 0.0)) or 0.0)
            zero_host = 0.0
            if "tier_area_frac" in v:
                zero_host = float(v["tier_area_frac"].get("4b_0lo", 0.0) + v["tier_area_frac"].get("fp8_0lo", 0.0))
            if (saved > 0.01 or zero_host > 0.25) and cs["j50_all"] >= 0.985 and cs["j50_inter"] >= 0.93 and pr <= 0.12:
                safe_cl.append(k)
        verdict[m] = {
            "triattn_fp8_winners_ge80pct": fp8_winners,
            "closed_loop_safe_nonvacuous_arms": safe_cl,
        }
    return verdict


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int,
    num_recycles: int | None,
    probe_recycle: int,
    triattn_rows: int,
    run_triattn_fp8: bool,
    run_closed_loop: bool,
    skip_refuted_freeze: bool = False,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    wpath = weights_path if weights_path is not None else e2e_driver._resolve_weights_path(model_name, None)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    default_rec = DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES
    recycles = default_rec if num_recycles is None else int(num_recycles)
    target_probe_pass = min(max(0, int(probe_recycle)), recycles)

    args_ns = argparse.Namespace(
        model=model_name, release="preview2", seed=seed, weights=weights_path,
        band_rows=64, trimul_band=256, backend=backend,
    )
    params, config = e2e_driver._load_model_params(args_ns, device, wpath)
    bpath = case_spec.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch in {case_dir}: {bpath}")
    batch, n_tokens, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
    asym_full = batch["asym_id"].reshape(-1).detach().cpu() if "asym_id" in batch else None

    policy = FastPolicy(backend=backend, band_rows=64, trimul_band_rows=256)
    af3_model = (
        AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
        if model_name == "af3"
        else None
    )
    af3_gathers = af3_model.atom_gathers(batch) if af3_model is not None else None
    b2_prec = (
        boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
        if model_name == "boltz2"
        else None
    )
    b2_msa_idx = (
        boltz2_model.msa_indices_for_passes(batch, recycles + 1, generator=torch.Generator("cpu").manual_seed(seed))
        if model_name == "boltz2"
        else None
    )

    orig_pf_stack = trunk_gpu.pairformer_stack
    triattn_cells: list[dict[str, Any]] = []

    base_state: dict[str, Any] = {
        "pass_idx": -1,
        "n_blocks": 48 if model_name == "af3" else 64,
        "v_idx": None,
        "chain_indices": None,
        "chain_lengths": None,
        "prev_pair_v": None,
        "prev_contact_v": None,
        "prev_blk_cat": None,
        "final_pair_v": None,
        "final_single_v": None,
        "final_contact_v": None,
        "final_tok_cat": None,
        "early_stop_inter_guard": None,
        "early_stop_orig": None,
        "pass_snapshots": {},
        "b1_pass_logs": [],
    }

    af3_ref = [af3_model]
    params_ref = [params]
    batch_ref = [batch]
    config_ref = [config]

    def _compute_contact_valid(pair_t: torch.Tensor, seq_mask_t: torch.Tensor | None, v_idx: torch.Tensor) -> torch.Tensor:
        if model_name == "af3":
            sm = seq_mask_t if seq_mask_t is not None else pair_t.new_ones(pair_t.shape[0])
            dg = af3_heads.distogram_head(af3_ref[0].distogram_scope, pair_t, sm, band_rows=64)
            return dg["contact_probs"][v_idx][:, v_idx].detach().cpu().float()
        cm = _boltz2_contact_mass(params_ref[0], pair_t, band_rows=64)
        return cm[v_idx][:, v_idx].detach().cpu().float()

    def _run_trunk_once(pf_wrapper_fn) -> None:
        with _patched_attrs([(trunk_gpu, "pairformer_stack", pf_wrapper_fn)]), contextlib.suppress(_StopAfterTrunkRecycles):
            if model_name == "af3":
                af3_ref[0].run_trunk(
                    batch_ref[0],
                    num_recycles=recycles,
                    generator=torch.Generator("cpu").manual_seed(seed),
                    gathers=af3_gathers,
                )
            else:
                draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
                boltz2_model.fold(
                    params_ref[0],
                    batch_ref[0],
                    recycling_steps=recycles,
                    sampling_steps=2,
                    samples=1,
                    msa_indices=b2_msa_idx,
                    draws=draws,
                    mode="recompute",
                    precision=b2_prec,
                    config=config_ref[0],
                    offload=_boltz2_probe_offload(),
                )

    @torch.no_grad()
    def baseline_pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < 20:
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        base_state["pass_idx"] += 1
        base_state["n_blocks"] = len(blocks)
        p_idx = int(base_state["pass_idx"])
        n = int(pair.shape[0])
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        v_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)
        n_v = int(v_idx.numel())
        base_state["v_idx"] = v_idx

        if base_state["chain_indices"] is None:
            asym_v = (
                asym_full[v_idx.cpu()]
                if (asym_full is not None and int(asym_full.numel()) >= n)
                else torch.zeros(n_v, dtype=torch.long)
            )
            c_idx, c_len = build_chain_info(asym_v)
            base_state["chain_indices"] = c_idx
            base_state["chain_lengths"] = c_len

        if run_triattn_fp8 and p_idx == target_probe_pass:
            sampled = _sampled_blocks(len(blocks))
            act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
            s_act = (
                trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
                if single is not None
                else None
            )
            for b_idx, blk in enumerate(blocks):
                if b_idx in sampled:
                    pw = blk.pair
                    for transpose, ta_w in (
                        (False, pw.triangle_attention_starting),
                        (True, pw.triangle_attention_ending),
                    ):
                        cell = evaluate_triattn_fp8_rescue(
                            act,
                            pair_mask,
                            ta_w,
                            transpose=transpose,
                            fast_variance=conventions.triangle_attention_fast_variance,
                            bias_from_untransposed=conventions.bias_from_untransposed,
                            key_mask_swapped=conventions.key_mask_swapped,
                            mask_mode=conventions.triangle_mask_mode,
                            widths=DEFAULT_FP8_BAND_WIDTHS,
                            sample_rows=triattn_rows,
                            seed=seed + b_idx * 47 + (1 if transpose else 0),
                        )
                        cell["block"] = b_idx
                        triattn_cells.append(cell)
                act, s_act = trunk_gpu._pairformer_iteration(
                    blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias,
                )
            out_p, out_s = act, s_act
            if not run_closed_loop:
                base_state["final_pair_v"] = out_p[v_idx][:, v_idx].detach().cpu()
                raise _StopAfterTrunkRecycles()
        else:
            out_p, out_s = orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        cur_p_v = out_p[v_idx][:, v_idx].detach().cpu()
        cur_s_v = out_s[v_idx].detach().cpu() if out_s is not None else None
        cur_contact_v = _compute_contact_valid(out_p, seq_mask, v_idx)
        c_idx = base_state["chain_indices"]
        c_max = chain_contact_matrix(cur_contact_v, c_idx)
        blk_cat10, tok_cat10 = classify_chain_blocks(c_max, c_idx, n_v, p_thr=0.10)

        if base_state["prev_pair_v"] is not None:
            cat_d = _score_pair_by_category(cur_p_v, base_state["prev_pair_v"], tok_cat10)
            c_jac = _score_contact_jaccard(cur_contact_v, base_state["prev_contact_v"], tok_cat10)
            act_d = cat_d["active_inter"] if cat_d["active_inter"] is not None else cat_d["all"]
            base_state["b1_pass_logs"].append({
                "pass_idx": p_idx,
                "delta_by_category": cat_d,
                "contact_step": c_jac,
            })
            if base_state["early_stop_orig"] is None and c_jac["j50_all"] >= 0.990 and (act_d or 0.0) < 0.08:
                base_state["early_stop_orig"] = p_idx
                base_state["pass_snapshots"][p_idx] = (cur_p_v.clone(), cur_s_v.clone() if cur_s_v is not None else None, cur_contact_v.clone())
            if (
                base_state["early_stop_inter_guard"] is None
                and c_jac["j50_all"] >= 0.990
                and (c_jac["j50_inter"] if c_jac["j50_inter"] is not None else 1.0) >= 0.950
                and (act_d or 0.0) < 0.08
            ):
                base_state["early_stop_inter_guard"] = p_idx
                base_state["pass_snapshots"][p_idx] = (cur_p_v.clone(), cur_s_v.clone() if cur_s_v is not None else None, cur_contact_v.clone())

        base_state["prev_pair_v"] = cur_p_v
        base_state["prev_contact_v"] = cur_contact_v
        base_state["prev_blk_cat"] = blk_cat10
        if p_idx == recycles:
            base_state["final_pair_v"] = cur_p_v
            base_state["final_single_v"] = cur_s_v
            base_state["final_contact_v"] = cur_contact_v
            base_state["final_tok_cat"] = tok_cat10
            if model_name == "boltz2":
                raise _StopAfterTrunkRecycles()
        return out_p, out_s

    try:
        _run_trunk_once(baseline_pf_wrapper)
    except _StopAfterTrunkRecycles:
        pass

    cl_results: dict[str, Any] = {}
    if run_closed_loop and base_state["final_pair_v"] is not None:
        final_p = base_state["final_pair_v"]
        final_s = base_state["final_single_v"]
        final_c = base_state["final_contact_v"]
        final_cat = base_state["final_tok_cat"]
        c_idx = base_state["chain_indices"]
        c_len = base_state["chain_lengths"]
        v_idx_ref = base_state["v_idx"]
        n_v_ref = int(v_idx_ref.numel())
        n2_tot = max(n_v_ref * n_v_ref, 1)

        for key in ("early_stop_orig", "early_stop_inter_guard"):
            if base_state[key] is not None:
                es_p = int(base_state[key])
                ep, es, ec = base_state["pass_snapshots"][es_p]
                cl_results[key] = {
                    "stopped_at_pass": es_p,
                    "passes_run": es_p + 1,
                    "passes_total": recycles + 1,
                    "compute_saved_frac": round(1.0 - (es_p + 1) / float(recycles + 1), 4),
                    "pair_rel_rmse": _score_pair_by_category(ep, final_p, final_cat),
                    "single_rel_rmse": _rel_rmse(es, final_s) if (es is not None and final_s is not None) else None,
                    "contact_scores": _score_contact_jaccard(ec, final_c, final_cat),
                }
        base_state["pass_snapshots"].clear()

        if len(c_idx) >= 2:
            half_blk = int(base_state["n_blocks"]) // 2
            all_cf_arms = (
                (
                    "delta_skip_intra_tau08",
                    {"freeze_intra_tau": 0.08, "freeze_distant_p": None, "skip_start_block": 0, "restore_prev_at_end": True, "adaptive_prec": False},
                ),
                (
                    "delta_skip_distant_p10",
                    {"freeze_intra_tau": None, "freeze_distant_p": 0.10, "skip_start_block": 0, "restore_prev_at_end": True, "adaptive_prec": False},
                ),
                (
                    "late_half_skip_intra_distant",
                    {"freeze_intra_tau": 0.08, "freeze_distant_p": 0.10, "skip_start_block": half_blk, "restore_prev_at_end": False, "adaptive_prec": False},
                ),
                (
                    "adaptive_prec_inter_guard",
                    {"freeze_intra_tau": None, "freeze_distant_p": None, "skip_start_block": 0, "restore_prev_at_end": False, "adaptive_prec": True},
                ),
            )
            cf_arms = tuple(a for a in all_cf_arms if a[1]["adaptive_prec"]) if skip_refuted_freeze else all_cf_arms
            m_chains = len(c_idx)
            block_areas = torch.tensor(
                [[c_len[i] * c_len[j] for j in range(m_chains)] for i in range(m_chains)], dtype=torch.float32
            )

            for arm_name, cfg in cf_arms:
                # Start pass 0 with role-agnostic safe tier: tier 1 (fp8_0lo) on pass 0 before contact graph is known.
                init_tiers = torch.ones((m_chains, m_chains), dtype=torch.int8) if cfg["adaptive_prec"] else torch.zeros((m_chains, m_chains), dtype=torch.int8)
                cf_state: dict[str, Any] = {
                    "pass_idx": -1,
                    "prev_pair_v": None,
                    "prev_contact_v": None,
                    "prev_deltas": None,
                    "prev_blk_cat": None,
                    "frozen_blocks": torch.zeros((m_chains, m_chains), dtype=torch.bool),
                    "tier_mat": init_tiers,
                    "frozen_block_area_sum": 0.0,
                    "tier_area_sums": {0: 0.0, 1: 0.0, 2: 0.0},
                    "final_pair_v": None,
                    "final_single_v": None,
                    "final_contact_v": None,
                    "early_stop_snapshot": None,
                }

                @torch.no_grad()
                def cf_pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None, _cfg=cfg, _st=cf_state):
                    if len(blocks) < 20:
                        return orig_pf_stack(
                            blocks, pair, single, pair_mask, seq_mask,
                            policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                        )
                    _st["pass_idx"] += 1
                    p_idx = int(_st["pass_idx"])

                    pair_in_pass = pair
                    if _cfg["adaptive_prec"]:
                        tmat = _st["tier_mat"]
                        for t_id in (0, 1, 2):
                            _st["tier_area_sums"][t_id] += float(block_areas[tmat == t_id].sum().item())
                        pair_in_pass = apply_closed_loop_precision_chunked(pair, v_idx_ref, c_idx, tmat, inplace=False)

                    frozen = _st["frozen_blocks"]
                    if bool(frozen.any()) and _st["prev_pair_v"] is not None:
                        skip_frac = (len(blocks) - int(_cfg["skip_start_block"])) / float(len(blocks))
                        _st["frozen_block_area_sum"] += float(block_areas[frozen].sum().item()) * skip_frac
                        fmask = _build_frozen_token_mask(int(pair.shape[0]), v_idx_ref, c_idx, frozen, pair.device)
                        out_p, out_s = apply_fixed_delta_skip_stack(
                            blocks,
                            pair_in_pass,
                            single,
                            pair_mask,
                            seq_mask,
                            policy=policy,
                            conventions=conventions,
                            inplace=inplace,
                            extra_logit_bias=extra_logit_bias,
                            fmask=fmask,
                            frozen_blocks=frozen,
                            chain_indices=c_idx,
                            prev_pair_v=_st["prev_pair_v"],
                            v_idx_ref=v_idx_ref,
                            skip_start_block=int(_cfg["skip_start_block"]),
                            restore_prev_at_end=bool(_cfg["restore_prev_at_end"]),
                        )
                        del fmask
                    else:
                        out_p, out_s = orig_pf_stack(
                            blocks, pair_in_pass, single, pair_mask, seq_mask,
                            policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                        )

                    if _cfg["adaptive_prec"]:
                        out_p = apply_closed_loop_precision_chunked(out_p, v_idx_ref, c_idx, _st["tier_mat"], inplace=True)

                    cur_p_v = out_p[v_idx_ref][:, v_idx_ref].detach().cpu()
                    cur_s_v = out_s[v_idx_ref].detach().cpu() if out_s is not None else None
                    cur_c_v = _compute_contact_valid(out_p, seq_mask, v_idx_ref)
                    c_max_cf = chain_contact_matrix(cur_c_v, c_idx)
                    blk_cat_cf, tok_cat_cf = classify_chain_blocks(c_max_cf, c_idx, n_v_ref, p_thr=float(_cfg["freeze_distant_p"] or 0.10))

                    if _st["prev_pair_v"] is not None:
                        deltas = compute_chain_block_deltas(cur_p_v, _st["prev_pair_v"], c_idx)
                        cat_d = _score_pair_by_category(cur_p_v, _st["prev_pair_v"], tok_cat_cf)
                        c_jac = _score_contact_jaccard(cur_c_v, _st["prev_contact_v"], tok_cat_cf)
                        act_d = cat_d["active_inter"] if cat_d["active_inter"] is not None else cat_d["all"]
                        if (
                            _cfg["adaptive_prec"]
                            and _st["early_stop_snapshot"] is None
                            and c_jac["j50_all"] >= 0.990
                            and (c_jac["j50_inter"] if c_jac["j50_inter"] is not None else 1.0) >= 0.950
                            and (act_d or 0.0) < 0.08
                        ):
                            _st["early_stop_snapshot"] = (
                                p_idx,
                                cur_p_v.clone(),
                                cur_s_v.clone() if cur_s_v is not None else None,
                                cur_c_v.clone(),
                                dict(_st["tier_area_sums"]),
                            )
                        if _cfg["freeze_intra_tau"] is not None:
                            tau = float(_cfg["freeze_intra_tau"])
                            for i in range(m_chains):
                                if float(deltas[i, i].item()) < tau:
                                    _st["frozen_blocks"][i, i] = True
                        if _cfg["freeze_distant_p"] is not None and _st["prev_blk_cat"] is not None:
                            flips = int((blk_cat_cf != _st["prev_blk_cat"]).sum().item()) // 2
                            if flips == 0:
                                _st["frozen_blocks"] |= (blk_cat_cf == 2)
                        if _cfg["adaptive_prec"]:
                            _st["tier_mat"] = choose_role_aware_tiers(deltas, _st["prev_deltas"], blk_cat_cf)
                        _st["prev_deltas"] = deltas

                    _st["prev_pair_v"] = cur_p_v
                    _st["prev_contact_v"] = cur_c_v
                    _st["prev_blk_cat"] = blk_cat_cf
                    if p_idx == recycles:
                        _st["final_pair_v"] = cur_p_v
                        _st["final_single_v"] = cur_s_v
                        _st["final_contact_v"] = cur_c_v
                        if model_name == "boltz2":
                            raise _StopAfterTrunkRecycles()
                    return out_p, out_s

                t_cf = time.perf_counter()
                _run_trunk_once(cf_pf_wrapper)
                tot_pass_area = float((recycles + 1) * n2_tot)
                rec_cf: dict[str, Any] = {
                    "elapsed_s": round(time.perf_counter() - t_cf, 2),
                    "frozen_n2_area_frac": round(cf_state["frozen_block_area_sum"] / tot_pass_area, 4),
                    "pair_rel_rmse": _score_pair_by_category(cf_state["final_pair_v"], final_p, final_cat),
                    "single_rel_rmse": _rel_rmse(cf_state["final_single_v"], final_s)
                    if (cf_state["final_single_v"] is not None and final_s is not None)
                    else None,
                    "contact_scores": _score_contact_jaccard(cf_state["final_contact_v"], final_c, final_cat),
                }
                if cfg["adaptive_prec"]:
                    rec_cf["tier_area_frac"] = {
                        "4b_0lo": round(cf_state["tier_area_sums"][0] / tot_pass_area, 4),
                        "fp8_0lo": round(cf_state["tier_area_sums"][1] / tot_pass_area, 4),
                        "4b_4b_polish": round(cf_state["tier_area_sums"][2] / tot_pass_area, 4),
                    }
                    if cf_state["early_stop_snapshot"] is not None:
                        es_p, ep, es, ec, t_sums = cf_state["early_stop_snapshot"]
                        es_area = float((es_p + 1) * n2_tot)
                        cl_results["adaptive_prec_plus_early_stop"] = {
                            "stopped_at_pass": es_p,
                            "passes_run": es_p + 1,
                            "passes_total": recycles + 1,
                            "compute_saved_frac": round(1.0 - (es_p + 1) / float(recycles + 1), 4),
                            "tier_area_frac": {
                                "4b_0lo": round(t_sums[0] / es_area, 4),
                                "fp8_0lo": round(t_sums[1] / es_area, 4),
                                "4b_4b_polish": round(t_sums[2] / es_area, 4),
                            },
                            "pair_rel_rmse": _score_pair_by_category(ep, final_p, final_cat),
                            "single_rel_rmse": _rel_rmse(es, final_s) if (es is not None and final_s is not None) else None,
                            "contact_scores": _score_contact_jaccard(ec, final_c, final_cat),
                        }
                cl_results[arm_name] = rec_cf
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    params_ref.clear()
    af3_ref.clear()
    batch_ref.clear()
    config_ref.clear()
    del params, config, batch, af3_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "num_recycles": recycles,
        "probe_recycle": target_probe_pass,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **_query_gpu_stats(device),
        "triattn_fp8_summary": _aggregate_triattn(triattn_cells),
        "triattn_fp8_cells": triattn_cells,
        "b1_pass_logs": base_state["b1_pass_logs"],
        "closed_loop_counterfactuals": cl_results,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 69: SM120 rate probe, 4k TriAttn FP8 rescue, and fixed closed-loop probe")
    p.add_argument("--part", default="all", choices=("all", "rate", "triattn_fp8", "closed_loop", "model"))
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=Path("autoresearch/gate69_sm120_closed_loop"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-recycles", type=int, default=None)
    p.add_argument("--probe-recycle", type=int, default=1)
    p.add_argument("--triattn-rows", type=int, default=DEFAULT_TRIATTN_ROWS)
    p.add_argument("--rate-warmup", type=int, default=5)
    p.add_argument("--rate-repeats", type=int, default=15)
    p.add_argument("--skip-refuted-freeze", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    if args.part in ("all", "rate"):
        rate_payload = {
            "gate": "gate69_sm120_rate_probe",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "device": str(dev),
            "result": run_hardware_rate_probe(dev, warmup=args.rate_warmup, repeats=args.rate_repeats),
            "passed": True,
        }
        rate_path = args.out_dir / "gate69_sm120_rate.json"
        rate_path.write_text(json.dumps(rate_payload, indent=2) + "\n")
        c8 = rate_payload["result"].get("cublas", {}).get("8192x8192x8192", {}).get("variants", {})
        print(
            "[rate 8192^3]",
            {
                k: (v.get("median_ms"), v.get("ops_per_sm_per_clock_proxy"), v.get("ops_per_sm_clock_ratio_proxy_vs_bf16"))
                for k, v in c8.items()
            },
            f"-> {rate_path}",
        )
        if args.part == "rate":
            return 0

    run_ta = args.part in ("all", "model", "triattn_fp8")
    run_cl = args.part in ("all", "model", "closed_loop")
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    if args.weights is not None and len(models) != 1:
        raise ValueError("--weights applies only when running a single model")

    results: dict[str, Any] = {}
    for model_name in models:
        res = run_model_probe(
            model_name,
            case_dir=args.case_dir,
            backend=args.backend,
            device=dev,
            weights_path=args.weights,
            seed=args.seed,
            num_recycles=args.num_recycles,
            probe_recycle=args.probe_recycle,
            triattn_rows=args.triattn_rows,
            run_triattn_fp8=run_ta,
            run_closed_loop=run_cl,
            skip_refuted_freeze=bool(args.skip_refuted_freeze),
        )
        results[model_name] = res
        tas = res["triattn_fp8_summary"]
        if tas:
            print(
                f"[{model_name}] TriAttn FP8: "
                f"qkv_fp8s_w4={tas.get('qkv_fp8s_w4', {}).get('rule7_pass')}/10 "
                f"qk_fp8s_r32_w4={tas.get('qk_fp8s_r32_w4', {}).get('rule7_pass')}/10 "
                f"qkv_r32qkv_w4={tas.get('qkv_fp8s_r32qkv_w4', {}).get('rule7_pass')}/10 "
                f"t64_w4={tas.get('qkv_fp8_tile64_w4', {}).get('rule7_pass')}/10 "
                f"r32qk_t64_w4={tas.get('qkv_fp8_r32qk_tile64_w4', {}).get('rule7_pass')}/10"
            )
        cl = res["closed_loop_counterfactuals"]
        if cl:
            print(
                f"[{model_name}] Closed-loop: "
                + ", ".join(
                    f"{k}(rmse={v['pair_rel_rmse']['all']:.3f},j50i={v['contact_scores'].get('j50_inter')})"
                    for k, v in cl.items()
                    if isinstance(v, dict) and "pair_rel_rmse" in v
                )
            )

    verdict = evaluate_gate69_verdict(results)
    out_path = args.out_dir / f"gate69_{args.case_dir.name}_results.json"
    payload = {
        "gate": "gate69_sm120_rate_and_closed_loop",
        "rule_b_bar": RULE_B_BAR,
        "rule_7_bar": RULE_7_BAR,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "case": args.case_dir.name,
        "models": results,
        "verdict": verdict,
        "passed": True,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Gate 69 verdict={verdict} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
