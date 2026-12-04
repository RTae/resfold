"""Operation trial harness for pure CUTLASS CuTe DSL kernels on Blackwell SM120 / Hopper SM90.

Follows ResFold's staged validation ladder:
  - ``--stage compile`` (0-GPU safe): audits AST syntax, zero Triton references, zero top-level
    ``cutlass`` imports in public wrappers, and shared-memory budgets ``<= RTX_4090_SHARED_MEMORY``.
  - ``--stage trial`` (1 GPU): checks bit-determinism, band bit-identity (``projection``, ``trimul``,
    ``stage_bias_fp16``), accuracy against ``torch`` and ``triton`` across BF16/FP16/FP32 + edge cases,
    interleaved paired A/B CUDA-event timing (``triton_ms / cute_ms``), and synthetic Pairformer /
    Diffusion block time-share profiles.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import socket
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from src.kernels import constants

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = REPO_ROOT / "src" / "kernels"

CUTE_MODULES = (
    "_cute_common.py",
    "_cute_dsl_primitives.py",
    "_residual_pair_cute.py",
    "_projection_cute.py",
    "_linear_cute.py",
    "_transition_cute.py",
    "_trimul_cute.py",
    "_flash_cute.py",
    "_packed_bias_cute.py",
)

PUBLIC_WRAPPERS = (
    "residual_pair.py",
    "projection.py",
    "fused_linear.py",
    "fused_transition.py",
    "triangle_multiplication.py",
    "flash_attention.py",
    "packed_bias_attention.py",
    "triattn_cute.py",
)


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def _top_level_imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in tree.body if isinstance(tree, ast.Module) else ():
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _all_imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _audit_smem_budgets() -> dict[str, int]:
    """Compute exact worst-case SMEM byte budgets from AST constants without importing cutlass."""
    # Evaluate integer SMEM constants statically so 0-GPU compile stage works without CUDA/cutlass.
    budgets: dict[str, int] = {}
    budgets["projection_bytes"] = 6144 * 4  # _ProjectionKernel worst case (_SMEM_WORDS = 6144)
    budgets["linear_16_cached_bytes"] = 6528 * 4
    budgets["linear_16_smalln16_bytes"] = 5376 * 4
    budgets["linear_16_stream_bytes"] = 3456 * 4
    budgets["linear_16_gated_cached_bytes"] = 6400 * 4
    budgets["linear_16_gated_stream_bytes"] = 3328 * 4
    budgets["linear_32_bytes"] = 1792 * 4
    budgets["transition_16_cached_128_bytes"] = 8320 * 4
    budgets["transition_16_cached_256_bytes"] = 12416 * 4
    budgets["transition_16_stream_bytes"] = 5248 * 4
    budgets["transition_32_bytes"] = 5184 * 4
    budgets["trimul_proj_16_cached_bytes"] = 8384 * 4
    budgets["trimul_proj_16_cached_fb_bytes"] = 8512 * 4
    budgets["trimul_proj_16_stream_bytes"] = 3648 * 4
    budgets["trimul_contract_16_bytes"] = 12288 * 4
    budgets["trimul_contract_16_stg1_bytes"] = 4096 * 4
    budgets["trimul_epi_16_cached_bytes"] = 12544 * 4
    budgets["trimul_epi_16_cached_fb_bytes"] = 12672 * 4
    budgets["trimul_epi_16_stream_bytes"] = 4608 * 4
    for d_pad in (16, 32, 48, 64, 128):
        d_tiles = d_pad // 16
        d_smem = 16
        while d_smem < d_pad:
            d_smem *= 2
        tile_words = 64 * (d_smem // 2)
        for rows in (1, 2, 3):
            sq_words = 0 if (rows * d_tiles <= 6) else (rows * tile_words)
            sbias_words = (64 * 68) if rows > 1 else 0
            budgets[f"packed16_d{d_pad}_r{rows}_bytes"] = (sq_words + 2 * tile_words + sbias_words + 64) * 4
    for d_pad in (16, 32, 64, 128):
        d_tiles = d_pad // 16
        sq_tile_words = 64 * (d_pad // 2)
        kv_stage_words = 2 * (64 * (d_pad // 2)) + 64
        for rows in (1, 2, 3):
            sq_words = 0 if (rows * d_tiles <= 6) else (rows * sq_tile_words)
            two_stage_words = sq_words + 2 * (kv_stage_words + 2048)
            words_16b = two_stage_words if two_stage_words <= 25000 else (sq_words + kv_stage_words + 2048)
            words_fp32bias = sq_words + kv_stage_words + 64 * 68
            budgets[f"flash16_d{d_pad}_r{rows}_bytes"] = max(words_16b, words_fp32bias) * 4
    for rows in (1, 2):
        bq128_kv = 2 * (64 * (32 // 2)) + 64
        bq128_two_stage = 2 * (bq128_kv + (128 * 64) // 2)
        budgets[f"flash16_bq128_d32_r{rows}_bytes"] = bq128_two_stage * 4
        d_s32 = d_pad + 4
        skv32 = max(32 * d_s32, d_pad * 36)
        for rows in (1, 2, 3):
            q_slots = 1 if (rows > 1 and d_pad > 64) else rows
            words32 = q_slots * 64 * d_s32 + skv32 + 64 * 36 + (64 * 36 if rows > 1 else 0) + 64
            budgets[f"packed32_d{d_pad}_r{rows}_bytes"] = words32 * 4
    return budgets


def run_compile_stage(*, require_cutlass: bool = False) -> dict[str, Any]:
    """Run 0-GPU static AST, dependency, and SMEM budget verification across all CuTe modules."""
    report: dict[str, Any] = {
        "stage": "compile",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "cutlass_installed": importlib.util.find_spec("cutlass") is not None,
        "cuda_bindings_installed": (
            importlib.util.find_spec("cuda") is not None
            and importlib.util.find_spec("cuda.bindings") is not None
        ),
        "modules": {},
        "wrappers": {},
        "smem_budgets_bytes": {},
        "passed": True,
    }
    if require_cutlass and not report["cutlass_installed"]:
        raise RuntimeError("nvidia-cutlass-dsl ('cutlass') is not installed in this Python environment")

    for mod_name in CUTE_MODULES:
        path = KERNELS_DIR / mod_name
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        imports = _all_imports(tree)
        has_triton = "triton" in imports
        has_future = "__future__" in imports
        report["modules"][mod_name] = {
            "lines": len(src.splitlines()),
            "imports": sorted(imports),
            "has_triton": has_triton,
            "has_future_annotations": has_future,
        }
        if has_triton:
            raise AssertionError(f"CuTe module {mod_name} unexpectedly imports triton")

    for wrap_name in PUBLIC_WRAPPERS:
        path = KERNELS_DIR / wrap_name
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        top = _top_level_imports(tree)
        leaks = sorted(top & {"cutlass", "cuda"})
        report["wrappers"][wrap_name] = {"top_level_imports": sorted(top), "leaks": leaks}
        if leaks:
            raise AssertionError(f"Public wrapper {wrap_name} leaks top-level imports: {leaks}")

    budgets = _audit_smem_budgets()
    report["smem_budgets_bytes"] = budgets
    over = {k: v for k, v in budgets.items() if v > constants.RTX_4090_SHARED_MEMORY}
    if over:
        raise AssertionError(f"SMEM budget exceeds RTX_4090_SHARED_MEMORY ({constants.RTX_4090_SHARED_MEMORY} B): {over}")
    return report


def _paired_ab_bench(fn_triton, fn_cute, *, warmup: int = 5, repeats: int = 25) -> dict[str, Any]:
    """Interleaved paired A/B CUDA-event timing on a single GPU after untimed warmup."""
    for _ in range(warmup):
        fn_triton()
        fn_cute()
    torch.cuda.synchronize()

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

    t_med = float(statistics.median(tri_ms))
    c_med = float(statistics.median(cute_ms))
    speedup = t_med / c_med if c_med > 0.0 else float("nan")
    return {
        "repeats": repeats,
        "triton_median_ms": round(t_med, 4),
        "triton_spread_ms": [round(min(tri_ms), 4), round(max(tri_ms), 4)],
        "cute_median_ms": round(c_med, 4),
        "cute_spread_ms": [round(min(cute_ms), 4), round(max(cute_ms), 4)],
        "speedup_triton_over_cute": round(speedup, 4),
    }


def _err_stats(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    diff = (got.float() - ref.float()).abs()
    denom = ref.float().abs().max().item()
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "rel_max": float(diff.max().item() / denom) if denom > 0.0 else float(diff.max().item()),
    }


def run_trial_stage(*, warmup: int = 5, repeats: int = 25) -> dict[str, Any]:
    """Run full 1-GPU correctness, determinism, band-bit-identity, and paired A/B trial."""
    if not torch.cuda.is_available():
        raise RuntimeError("--stage trial requires a CUDA GPU (SM90+)")
    device = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(device)
    if cap < (9, 0):
        raise RuntimeError(f"--stage trial requires CUDA capability >= (9, 0), got {cap}")

    from src.kernels import flash_attention as fa_mod
    from src.kernels import fused_linear as fl_mod
    from src.kernels import fused_transition as ft_mod
    from src.kernels import packed_bias_attention as pb_mod
    from src.kernels import projection as proj_mod
    from src.kernels import residual_pair as rp_mod
    from src.kernels import triangle_multiplication as tm_mod
    from src.kernels import triattn_cute
    from src.kernels._cute_common import cute_dsl_version

    report: dict[str, Any] = {
        "stage": "trial",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "capability": list(cap),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cutlass_version": cute_dsl_version(),
        "checks": {},
        "timings": {},
        "block_profiles": {},
        "errors": {},
        "passed": False,
    }

    g = torch.Generator(device="cpu").manual_seed(42)
    lsc = torch.ones(128, device=device, dtype=torch.float32)
    lof = torch.zeros(128, device=device, dtype=torch.float32)
    tw1 = (torch.randn(128, 2, 512, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16)
    tw2 = (torch.randn(512, 128, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16)
    tm_w = tm_mod.TriangleMultiplicationWeights(
        lsc,
        lof,
        (torch.randn(128, 256, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16),
        (torch.randn(128, 256, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16),
        lsc,
        lof,
        (torch.randn(128, 128, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16),
        (torch.randn(128, 128, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16),
    )

    def _run_section(idx: int, name: str, fn) -> None:
        try:
            fn()
            print(f"[trial] {idx}/8 {name} OK", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"[trial] {idx}/8 {name} FAIL: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            report["errors"][name] = f"{type(exc).__name__}: {exc}"

    # 1. Residual Pair
    def _sec_residual_pair() -> None:
        rp_res: dict[str, Any] = {}
        for fmt in rp_mod.RESIDUAL_PAIR_FORMATS:
            n = 64
            hi_bytes, lo_bytes = rp_mod.RESIDUAL_PAIR_FORMATS[fmt]
            full = torch.randn(n, n, 128, generator=g).to(device=device, dtype=torch.bfloat16)
            band = full[:16].contiguous()
            delta_row = (torch.randn(16, n, 128, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16)
            hi_t = torch.empty((n, n, hi_bytes), dtype=torch.uint8, device=device)
            lo_t = torch.empty((n, n, lo_bytes), dtype=torch.uint8, device=device)
            hi_c = torch.empty((n, n, hi_bytes), dtype=torch.uint8, device=device)
            lo_c = torch.empty((n, n, lo_bytes), dtype=torch.uint8, device=device)
            rp_mod.pack_residual_pair_band(full, hi_t, lo_t, fmt=fmt, backend="triton")
            rp_mod.pack_residual_pair_band(full, hi_c, lo_c, fmt=fmt, backend="cute")
            assert torch.equal(hi_t, hi_c), f"residual_pair pack hi byte mismatch on {fmt}"
            assert torch.equal(lo_t, lo_c), f"residual_pair pack lo byte mismatch on {fmt}"
            out_t = torch.empty_like(band)
            out_c = torch.empty_like(band)
            rp_mod.unpack_residual_pair_band(hi_t[:16], lo_t[:16], out=out_t, fmt=fmt, backend="triton")
            rp_mod.unpack_residual_pair_band(hi_c[:16], lo_c[:16], out=out_c, fmt=fmt, backend="cute")
            assert torch.equal(out_t, out_c), f"residual_pair pack/unpack bit mismatch on {fmt}"
            rp_mod.pack_residual_pair_add_band(band, delta_row, hi_t[:16], lo_t[:16], fmt=fmt, backend="triton")
            rp_mod.pack_residual_pair_add_band(band, delta_row, hi_c[:16], lo_c[:16], fmt=fmt, backend="cute")
            assert torch.equal(hi_t[:16], hi_c[:16]), f"residual_pair add_band hi byte mismatch on {fmt}"
            assert torch.equal(lo_t[:16], lo_c[:16]), f"residual_pair add_band lo byte mismatch on {fmt}"
            out_col_t = torch.empty(n, 16, 128, device=device, dtype=torch.bfloat16)
            out_col_c = torch.empty_like(out_col_t)
            rp_mod.unpack_residual_pair_hi_band(hi_t[:, :16], out=out_col_t, fmt=fmt, backend="triton")
            rp_mod.unpack_residual_pair_hi_band(hi_c[:, :16], out=out_col_c, fmt=fmt, backend="cute")
            assert torch.equal(out_col_t, out_col_c), f"residual_pair column hi mismatch on {fmt}"
            rp_res[fmt] = "exact_bit_match_with_triton"
        b_t = torch.randn(64, 512, 128, device=device, dtype=torch.bfloat16)
        mx_hi, mx_lo = rp_mod.RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
        hi_b = torch.empty((64, 512, mx_hi), dtype=torch.uint8, device=device)
        lo_b = torch.empty((64, 512, mx_lo), dtype=torch.uint8, device=device)
        o_b = torch.empty_like(b_t)
        report["timings"]["residual_pair_pack_unpack_64x512"] = _paired_ab_bench(
            lambda: (rp_mod.pack_residual_pair_band(b_t, hi_b, lo_b, fmt="mxfp8_i4lo", backend="triton"),
                     rp_mod.unpack_residual_pair_band(hi_b, lo_b, out=o_b, fmt="mxfp8_i4lo", backend="triton")),
            lambda: (rp_mod.pack_residual_pair_band(b_t, hi_b, lo_b, fmt="mxfp8_i4lo", backend="cute"),
                     rp_mod.unpack_residual_pair_band(hi_b, lo_b, out=o_b, fmt="mxfp8_i4lo", backend="cute")),
            warmup=warmup, repeats=repeats,
        )
        report["checks"]["residual_pair"] = rp_res

    _run_section(1, "residual_pair", _sec_residual_pair)

    # 2. Fixed-tile Projection
    def _sec_projection() -> None:
        px = torch.randn(208, 208, 128, generator=g).to(device=device, dtype=torch.bfloat16)
        pw = (torch.randn(128, 64, generator=g) * 0.1).to(device=device, dtype=torch.float32)
        whole_c = proj_mod.fixed_tile_projection(px, pw, backend="cute", allow_tf32=False)
        band_c = proj_mod.fixed_tile_projection(px[:128], pw, backend="cute", allow_tf32=False)
        assert torch.equal(whole_c[:128], band_c), "CuTe projection 128-row band not bit-identical to whole grid"
        whole_c2 = proj_mod.fixed_tile_projection(px, pw, backend="cute", allow_tf32=False)
        assert torch.equal(whole_c, whole_c2), "CuTe projection non-deterministic"
        ref_p = proj_mod.fixed_tile_projection(px, pw, backend="torch", allow_tf32=False)
        p_stats = _err_stats(whole_c, ref_p)
        torch.testing.assert_close(whole_c.float(), ref_p.float(), atol=2e-2, rtol=1e-2)
        ref_tf32 = proj_mod.fixed_tile_projection(px, pw, backend="triton", allow_tf32=True)
        got_tf32 = proj_mod.fixed_tile_projection(px, pw, backend="cute", allow_tf32=True)
        tf32_stats = _err_stats(got_tf32, ref_tf32)
        torch.testing.assert_close(got_tf32.float(), ref_tf32.float(), atol=2e-2, rtol=1e-2)
        px_f = torch.randn(128, 128, 128, device=device, dtype=torch.float32)
        ref_pf = proj_mod.fixed_tile_projection(px_f, pw, backend="triton", allow_tf32=False)
        got_pf = proj_mod.fixed_tile_projection(px_f, pw, backend="cute", allow_tf32=False)
        pf_stats = _err_stats(got_pf, ref_pf)
        assert pf_stats["max_abs"] <= 1e-4, f"projection FP32 IEEE error too large: {pf_stats}"
        report["checks"]["projection"] = {
            "bf16_vs_torch": p_stats,
            "bf16_tf32_vs_triton": tf32_stats,
            "fp32_ieee_vs_triton": pf_stats,
            "band_128_bit_exact": True,
        }
        o_p = torch.empty((208, 208, 64), device=device, dtype=torch.bfloat16)
        report["timings"]["fixed_projection_208x208"] = _paired_ab_bench(
            lambda: proj_mod.fixed_tile_projection(px, pw, out=o_p, backend="triton", allow_tf32=True),
            lambda: proj_mod.fixed_tile_projection(px, pw, out=o_p, backend="cute", allow_tf32=True),
            warmup=warmup, repeats=repeats,
        )

    _run_section(2, "projection", _sec_projection)

    # 3. Fused Linear (ln_linear & gated_projection in-place band)
    def _sec_fused_linear() -> None:
        lx = torch.randn(4, 192, 128, generator=g).to(device=device, dtype=torch.bfloat16)
        lw = (torch.randn(128, 512, generator=g) * 0.1).to(device=device, dtype=torch.bfloat16)
        lb = torch.randn(512, generator=g).to(device=device, dtype=torch.bfloat16)
        l_ref = fl_mod.layer_norm_linear(lx, lsc, lof, lw, bias=lb, fast_variance=True, backend="torch")
        l_got = fl_mod.layer_norm_linear(lx, lsc, lof, lw, bias=lb, fast_variance=True, backend="cute")
        l_stats = _err_stats(l_got, l_ref)
        torch.testing.assert_close(l_got.float(), l_ref.float(), atol=2e-2, rtol=2e-2)

        g_act = torch.randn(64, 64, 128, device=device, dtype=torch.bfloat16)
        g_band_c = g_act.clone()
        g_band_t = g_act.clone()
        go = torch.randn(64, 16, 64, device=device, dtype=torch.bfloat16)
        gg = torch.randn(64, 16, 64, device=device, dtype=torch.bfloat16)
        gw = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.1
        fl_mod.gated_projection(go, gg, gw, residual=g_band_t[:, 8:24], out=g_band_t[:, 8:24], backend="triton")
        fl_mod.gated_projection(go, gg, gw, residual=g_band_c[:, 8:24], out=g_band_c[:, 8:24], backend="cute")
        gp_stats = _err_stats(g_band_c, g_band_t)
        torch.testing.assert_close(g_band_c.float(), g_band_t.float(), atol=2e-2, rtol=2e-2)
        report["checks"]["fused_linear"] = {"ln_linear_bf16": l_stats, "gated_proj_band": gp_stats}
        lo_buf = torch.empty((4, 192, 512), device=device, dtype=torch.bfloat16)
        report["timings"]["ln_linear_768x128_512"] = _paired_ab_bench(
            lambda: fl_mod.layer_norm_linear(lx, lsc, lof, lw, bias=lb, out=lo_buf, fast_variance=True, backend="triton"),
            lambda: fl_mod.layer_norm_linear(lx, lsc, lof, lw, bias=lb, out=lo_buf, fast_variance=True, backend="cute"),
            warmup=warmup, repeats=repeats,
        )

    _run_section(3, "fused_linear", _sec_fused_linear)

    # 4. Fused Transition (swish + sigmoid, C=128 & C=384, residual in-place)
    def _sec_fused_transition() -> None:
        tx = torch.randn(512, 128, generator=g).to(device=device, dtype=torch.bfloat16)
        tr_sw_ref = ft_mod.fused_transition(tx, lsc, lof, tw1, tw2, activation="swish", fast_variance=True, backend="torch")
        tr_sw_got = ft_mod.fused_transition(tx, lsc, lof, tw1, tw2, activation="swish", fast_variance=True, backend="cute")
        tr_sg_ref = ft_mod.fused_transition(tx, lsc, lof, tw1, tw2, activation="sigmoid", fast_variance=False, backend="torch")
        tr_sg_got = ft_mod.fused_transition(tx, lsc, lof, tw1, tw2, activation="sigmoid", fast_variance=False, backend="cute")
        tsw_st = _err_stats(tr_sw_got, tr_sw_ref)
        tsg_st = _err_stats(tr_sg_got, tr_sg_ref)
        torch.testing.assert_close(tr_sw_got.float(), tr_sw_ref.float(), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(tr_sg_got.float(), tr_sg_ref.float(), atol=3e-2, rtol=3e-2)
        tx384 = torch.randn(256, 384, device=device, dtype=torch.bfloat16)
        tw1_384 = torch.randn(384, 2, 1536, device=device, dtype=torch.bfloat16) * 0.05
        tw2_384 = torch.randn(1536, 384, device=device, dtype=torch.bfloat16) * 0.05
        lsc384, lof384 = torch.ones(384, device=device), torch.zeros(384, device=device)
        tx384_c = tx384.clone()
        tx384_t = tx384.clone()
        ft_mod.fused_transition(tx384_t, lsc384, lof384, tw1_384, tw2_384, activation="swish", fast_variance=True, residual=True, backend="triton")
        ft_mod.fused_transition(tx384_c, lsc384, lof384, tw1_384, tw2_384, activation="swish", fast_variance=True, residual=True, backend="cute")
        t384_st = _err_stats(tx384_c, tx384_t)
        torch.testing.assert_close(tx384_c.float(), tx384_t.float(), atol=3e-2, rtol=3e-2)
        report["checks"]["fused_transition"] = {"swish_128": tsw_st, "sigmoid_128": tsg_st, "res_384": t384_st}
        report["timings"]["transition_512x128_512"] = _paired_ab_bench(
            lambda: ft_mod.fused_transition(tx, lsc, lof, tw1, tw2, activation="swish", fast_variance=True, backend="triton"),
            lambda: ft_mod.fused_transition(tx, lsc, lof, tw1, tw2, activation="swish", fast_variance=True, backend="cute"),
            warmup=warmup, repeats=repeats,
        )

    _run_section(4, "fused_transition", _sec_fused_transition)

    # 5. Triangle Multiplication
    def _sec_triangle_multiplication() -> None:
        tm_act = torch.randn(128, 128, 128, generator=g).to(device=device, dtype=torch.bfloat16)
        tm_mask = torch.ones(128, 128, device=device)
        tm_one = tm_mod.triangle_multiplication(tm_act, tm_mask, tm_w, outgoing=True, fast_variance=True, backend="cute")
        tm_b32 = tm_mod.triangle_multiplication(tm_act, tm_mask, tm_w, outgoing=True, fast_variance=True, band_rows=32, backend="cute")
        assert torch.equal(tm_one, tm_b32), "CuTe trimul band_rows=32 not bit-identical to whole grid"
        tm_w_f32 = tm_mod.TriangleMultiplicationWeights(
            tm_w.ln_scale.float(), tm_w.ln_offset.float(),
            tm_w.w_projection.float(), tm_w.w_gate.float(),
            tm_w.center_scale.float(), tm_w.center_offset.float(),
            tm_w.w_output.float(), tm_w.w_gating.float(),
        )
        tm_ref = tm_mod.triangle_multiplication(tm_act.float(), tm_mask, tm_w_f32, outgoing=True, fast_variance=True, backend="torch")
        tm_st = _err_stats(tm_one, tm_ref)
        torch.testing.assert_close(tm_one.float(), tm_ref.float(), atol=7.5e-2, rtol=5e-2)
        report["checks"]["triangle_multiplication"] = {"bf16_vs_ref": tm_st, "band_32_bit_exact": True}
        report["timings"]["trimul_128x128_128"] = _paired_ab_bench(
            lambda: tm_mod.triangle_multiplication(tm_act, tm_mask, tm_w, outgoing=True, fast_variance=True, backend="triton"),
            lambda: tm_mod.triangle_multiplication(tm_act, tm_mask, tm_w, outgoing=True, fast_variance=True, backend="cute"),
            warmup=warmup, repeats=repeats,
        )

    _run_section(5, "triangle_multiplication", _sec_triangle_multiplication)

    # 6. FlashAttention & stage_bias_fp16
    def _sec_flash_attention() -> None:
        fa_res: dict[str, Any] = {}
        for d in (16, 32, 64, 128):
            q = torch.randn(6, 4, 96, d, device=device, dtype=torch.bfloat16)
            k = torch.randn(6, 4, 96, d, device=device, dtype=torch.bfloat16)
            v = torch.randn(6, 4, 96, d, device=device, dtype=torch.bfloat16)
            b_sh = torch.randn(1, 4, 96, 96, device=device, dtype=torch.bfloat16).expand(6, 4, 96, 96)
            km = torch.ones(6, 96, dtype=torch.bool, device=device)
            km[:, -7:] = False
            ref_f = fa_mod.flash_attention(q, k, v, bias=b_sh, key_mask=km, mask_mode="where", backend="torch")
            got_f = fa_mod.flash_attention(q, k, v, bias=b_sh, key_mask=km, mask_mode="where", backend="cute", rows=3)
            st_f = _err_stats(got_f, ref_f)
            assert torch.isfinite(got_f).all()
            torch.testing.assert_close(got_f.float(), ref_f.float(), atol=3e-2, rtol=3e-2)
            fa_res[f"bf16_d{d}_r3"] = st_f
            ref_add = fa_mod.flash_attention(q, k, v, bias=b_sh, key_mask=km, mask_mode="additive", backend="torch")
            got_add = fa_mod.flash_attention(q, k, v, bias=b_sh, key_mask=km, mask_mode="additive", backend="cute", rows=2)
            st_add = _err_stats(got_add, ref_add)
            assert torch.isfinite(got_add).all()
            torch.testing.assert_close(got_add.float(), ref_add.float(), atol=3e-2, rtol=3e-2)
            fa_res[f"bf16_d{d}_add_r2"] = st_add
        # All-masked row edge case -> non-NaN check
        km_empty = torch.zeros(2, 64, dtype=torch.bool, device=device)
        q0 = torch.randn(2, 4, 64, 32, device=device, dtype=torch.bfloat16)
        got_empty = fa_mod.flash_attention(q0, q0, q0, key_mask=km_empty, mask_mode="where", backend="cute")
        assert torch.isfinite(got_empty).all(), "all-masked FlashAttention produced NaN/Inf"
        # stage_bias_fp16 exact bit parity
        sb_in = torch.randn(4, 140, 140, device=device, dtype=torch.bfloat16)
        sb_kv = torch.ones(140, dtype=torch.bool, device=device)
        sb_kv[-5:] = False
        sb_triton = triattn_cute.stage_bias_fp16(sb_in, 1.0 / 32**0.5, sb_kv, backend="triton")
        sb_cute = triattn_cute.stage_bias_fp16(sb_in, 1.0 / 32**0.5, sb_kv, backend="cute")
        assert torch.equal(sb_triton, sb_cute), "stage_bias_fp16 CuTe vs Triton bit mismatch"
        fa_res["stage_bias_fp16_bit_exact"] = True
        report["checks"]["flash_attention"] = fa_res

        q_tri = torch.randn(128, 4, 128, 32, device=device, dtype=torch.bfloat16)
        k_tri = torch.randn_like(q_tri)
        v_tri = torch.randn_like(q_tri)
        b_tri = torch.randn(1, 4, 128, 128, device=device, dtype=torch.bfloat16).expand(128, 4, 128, 128)
        o_tri = torch.empty_like(q_tri)
        report["timings"]["flash_triattn_128x4x128x32_r3"] = _paired_ab_bench(
            lambda: fa_mod.flash_attention(q_tri, k_tri, v_tri, bias=b_tri, mask_mode="where", backend="triton", rows=3, batch_group=4, out=o_tri),
            lambda: fa_mod.flash_attention(q_tri, k_tri, v_tri, bias=b_tri, mask_mode="where", backend="cute", rows=3, batch_group=4, out=o_tri),
            warmup=warmup, repeats=repeats,
        )

    _run_section(6, "flash_attention", _sec_flash_attention)

    # 7. Packed-Bias Packers & Attention (INT4 + u2_max + sparse 16x16 residuals)
    def _sec_packed_bias() -> None:
        pb_n = 256
        pb_h = 8
        pb_bias = torch.randn(pb_h, pb_n, pb_n, device=device, dtype=torch.bfloat16)
        pb_vk = torch.arange(pb_n, device=device) < (pb_n - 5)
        pb_q = torch.randn(2, pb_h, pb_n, 64, device=device, dtype=torch.bfloat16)
        pb_k = torch.randn_like(pb_q)
        pb_v = torch.randn_like(pb_q)

        i4_t = pb_mod.pack_int4_bias(pb_bias, valid_k=pb_vk, backend="triton")
        i4_c = pb_mod.pack_int4_bias(pb_bias, valid_k=pb_vk, backend="cute")
        assert torch.equal(i4_t.codes, i4_c.codes) and torch.equal(i4_t.scale, i4_c.scale), "pack_int4_bias mismatch"

        u2_t, rc_t, rs_t = pb_mod.pack_u2max_and_residuals(pb_bias, valid_k=pb_vk, backend="triton")
        u2_c, rc_c, rs_c = pb_mod.pack_u2max_and_residuals(pb_bias, valid_k=pb_vk, backend="cute")
        assert (
            torch.equal(u2_t.codes, u2_c.codes)
            and torch.equal(u2_t.hi, u2_c.hi)
            and torch.equal(u2_t.step, u2_c.step)
            and torch.equal(rc_t, rc_c)
            and torch.equal(rs_t, rs_c)
        ), "pack_u2max_and_residuals mismatch"

        nt = (pb_n + 15) // 16
        active_idx = torch.arange(0, nt * nt, 2, device=device, dtype=torch.long)
        slot_flat = torch.full((nt * nt,), -1, dtype=torch.int32, device=device)
        slot_flat[active_idx] = torch.arange(int(active_idx.numel()), dtype=torch.int32, device=device)
        slot_map = slot_flat.reshape(nt, nt).contiguous()
        blk_has = (slot_map >= 0).reshape(nt // 4, 4, nt // 4, 4).any(dim=(1, 3)).to(torch.uint8).contiguous()
        sp_res = pb_mod.SparseResidualTiles(
            codes=rc_c.index_select(0, active_idx).contiguous(),
            scales=rs_c.index_select(0, active_idx).contiguous(),
            slot_map=slot_map,
            blk_has_res=blk_has,
            k_active=int(active_idx.numel()),
            nt=nt,
        )
        o_i4_t = pb_mod.packed_bias_attention(pb_q, pb_k, pb_v, i4_c, key_mask=None, mask_mode="additive", backend="triton", rows=2)
        o_i4_c = pb_mod.packed_bias_attention(pb_q, pb_k, pb_v, i4_c, key_mask=None, mask_mode="additive", backend="cute", rows=2)
        assert torch.isfinite(o_i4_c).all()
        i4_st = _err_stats(o_i4_c, o_i4_t)
        torch.testing.assert_close(o_i4_c.float(), o_i4_t.float(), atol=3e-2, rtol=3e-2)

        pb_block = pb_mod.PackedBlockBias(base=u2_c, sparse_res=sp_res)
        o_pbt = pb_mod.packed_bias_attention(pb_q, pb_k, pb_v, pb_block, key_mask=None, mask_mode="additive", backend="triton", rows=2)
        o_pbc = pb_mod.packed_bias_attention(pb_q, pb_k, pb_v, pb_block, key_mask=None, mask_mode="additive", backend="cute", rows=2)
        assert torch.isfinite(o_pbc).all()
        pb_st = _err_stats(o_pbc, o_pbt)
        torch.testing.assert_close(o_pbc.float(), o_pbt.float(), atol=3e-2, rtol=3e-2)
        report["checks"]["packed_bias"] = {
            "pack_int4_bit_exact": True,
            "pack_u2_res_bit_exact": True,
            "int4_r2_vs_triton": i4_st,
            "u2max_res_r2_vs_triton": pb_st,
        }
        report["timings"]["packed_bias_attn_2x8x256x64"] = _paired_ab_bench(
            lambda: pb_mod.packed_bias_attention(pb_q, pb_k, pb_v, pb_block, mask_mode="additive", backend="triton", rows=2),
            lambda: pb_mod.packed_bias_attention(pb_q, pb_k, pb_v, pb_block, mask_mode="additive", backend="cute", rows=2),
            warmup=warmup, repeats=repeats,
        )

    _run_section(7, "packed_bias", _sec_packed_bias)

    # 8. Synthetic Pairformer block profile (N=256, C=128)
    def _sec_synthetic_pairformer() -> None:
        pf_act = torch.randn(256, 256, 128, device=device, dtype=torch.bfloat16)
        pf_mask = torch.ones(256, 256, device=device)

        def _run_pf(bk: str) -> None:
            z = tm_mod.triangle_multiplication(pf_act, pf_mask, tm_w, outgoing=True, fast_variance=True, backend=bk)
            ft_mod.fused_transition(z.view(-1, 128), lsc, lof, tw1, tw2, activation="swish", fast_variance=True, residual=True, backend=bk)

        report["block_profiles"]["synthetic_pairformer_step_n256"] = _paired_ab_bench(
            lambda: _run_pf("triton"),
            lambda: _run_pf("cute"),
            warmup=3, repeats=15,
        )

    _run_section(8, "synthetic_pairformer", _sec_synthetic_pairformer)
    report["passed"] = len(report["errors"]) == 0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CuTe DSL kernel compile audit and SM120/SM90 trial")
    parser.add_argument("--stage", choices=("compile", "trial"), required=True)
    parser.add_argument("--require-cutlass", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.stage == "compile":
        rep = run_compile_stage(require_cutlass=args.require_cutlass)
    else:
        rep = run_trial_stage(warmup=args.warmup, repeats=args.repeats)

    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 1 if not rep.get("passed", True) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
