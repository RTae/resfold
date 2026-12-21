"""Gate 91: Standalone SM120 Blackwell TriAttn Breakout Micro-Trial.

Strictly outside ``src/``. Evaluates four coupled SM120 Blackwell attention breakthroughs on top of
``FP8 QK`` + fused Stage-1/strided zero-copy prequant:
  1. Degree-3 FP32 minimax FMA polynomial ``exp2`` (50/50 interleaved with ``MUFU.EX2``)
  2. FlashAttention-4 exact conditional rescaling (``tau = 7.0``)
  3. Warp-uniform online dead-tile skipping (``skip_thresh = 16.0``, ``__all_sync``)
  4. Zero-``MUFU.RCP`` pre-``exp2`` power-of-2 ``UE4M3`` logit-shifted ``Direct-NVFP4 P @ V``
     (``m16n8k64``) + optional ``LightNobel``-style ``DiagTile`` exact ``BF16`` protection (``qt == kt``)

Staged CLI (``--stage check|kernel|fullop|all``):
  - ``--stage check --device cpu``: Mac-safe self-check covering FMA-``exp2`` error, ``tau=7.0``
    conditional rescaling equivalence, logit-shifted ``Direct-NVFP4 P`` tail improvement (>= 5x),
    dead-tile skip bound & non-zero skip rate, ``DiagTile`` improvement, broken swapped-head
    stand-in guard, packed ``[1, rows, N, H, D]`` layout guard, tail-band + all-masked row pre-check,
    SMEM budget, CUDA PTX static/clang++ syntax checks, and ``ARM_SPECS`` symbol resolution.
  - ``--stage kernel`` / ``--stage fullop`` / ``--stage all`` (CUDA): card-pinned SM120 trial with
    child-process precheck (calling every prepared kernel >= 2x on real-shaped, all-masked, and
    partial tail ``N=95, rows=37`` bands), 5x determinism gate, FP32 accuracy + ratio-to-BF16 error,
    warm alternating steady stretches with SM clock & throttle telemetry, and GO/NO-GO verdict.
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
import gc  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _query_gpu_telemetry,
)
from benchmarks.kernels import _gate91_sm120_triattn_cuda as g91_cuda  # noqa: E402
from benchmarks.kernels import gate81b_fp8_triattn_fused_trial as g81b  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.kernels.gate75_diagtile_triattn_trial import (  # noqa: E402
    DEFAULT_CASES,
    DEFAULT_ORIENTATIONS,
    DEFAULT_PREPARED_DIR,
    GIB,
    SYNTHETIC_CASE_TOKENS,
    _check_determinism_5x,
    _validate_card_pin,
    _write_json_atomic,
    load_real_af3_block0_triattn_input,
    make_synthetic_triattn_input,
)
from src.kernels import constants  # noqa: E402
from src.kernels._cute_common import check_cute_device, cute_dsl_version  # noqa: E402
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.ops.triangle import TriangleAttentionBands, triangle_attention  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402

# ------------------------------------------------------------------ Constants, Arm Specs & Thresholds

ARM_SPECS: dict[str, dict[str, Any]] = {
    "ref_bf16_cute": {
        "kind": "shipping_bf16",
        "backend": "cute",
        "precision_class": "bf16",
        "symbol_refs": (
            ("src.ops.triangle", "triangle_attention"),
            ("src.kernels.flash_attention", "flash_attention"),
        ),
    },
    "ctrl_fp8_mufu": {
        "kind": "gate81b_fp8",
        "bq": 128,
        "rows": 2,
        "precision_class": "fp8",
        "symbol_refs": (
            ("benchmarks.kernels.gate81b_fp8_triattn_fused_trial", "FusedFP8CuteTriAttnRunner"),
            ("benchmarks.kernels.gate81b_fp8_triattn_fused_trial", "launch_flash_fp8_variant"),
            ("benchmarks.kernels.gate81b_fp8_triattn_fused_trial", "compute_static_kv_fp8_scales"),
        ),
    },
    "fp8_fma_exp2_noskip": {
        "kind": "gate91_sm120a",
        "mode": g91_cuda.MODE_FP8_QKVP,
        "hp_mode": g91_cuda.HP_MODE_BULK,
        "exp_mode": g91_cuda.EXP_MODE_HYBRID,
        "tau": g91_cuda.DEFAULT_TAU,
        "skip_thresh": 0.0,
        "precision_class": "fp8",
        "symbol_refs": (
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "compile_gate91_sm120a_extension"),
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "triattn_breakout_cpu_ref"),
        ),
    },
    "fp8_fma_exp2_skip": {
        "kind": "gate91_sm120a",
        "mode": g91_cuda.MODE_FP8_QKVP,
        "hp_mode": g91_cuda.HP_MODE_BULK,
        "exp_mode": g91_cuda.EXP_MODE_HYBRID,
        "tau": g91_cuda.DEFAULT_TAU,
        "skip_thresh": g91_cuda.DEFAULT_SKIP_THRESH,
        "precision_class": "fp8",
        "symbol_refs": (
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "compile_gate91_sm120a_extension"),
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "triattn_breakout_cpu_ref"),
        ),
    },
    "fp8qk_nvfp4pv_direct": {
        "kind": "gate91_sm120a",
        "mode": g91_cuda.MODE_FP8QK_NVFP4PV,
        "hp_mode": g91_cuda.HP_MODE_BULK,
        "exp_mode": g91_cuda.EXP_MODE_HYBRID,
        "tau": g91_cuda.DEFAULT_TAU,
        "skip_thresh": g91_cuda.DEFAULT_SKIP_THRESH,
        "precision_class": "nvfp4_pv",
        "symbol_refs": (
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "compile_gate91_sm120a_extension"),
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "direct_nvfp4_p_block_ref"),
        ),
    },
    "fp8qk_nvfp4pv_diagtile": {
        "kind": "gate91_sm120a",
        "mode": g91_cuda.MODE_FP8QK_NVFP4PV,
        "hp_mode": g91_cuda.HP_MODE_DIAGTILE,
        "exp_mode": g91_cuda.EXP_MODE_HYBRID,
        "tau": g91_cuda.DEFAULT_TAU,
        "skip_thresh": g91_cuda.DEFAULT_SKIP_THRESH,
        "precision_class": "nvfp4_pv",
        "symbol_refs": (
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "compile_gate91_sm120a_extension"),
            ("benchmarks.kernels._gate91_sm120_triattn_cuda", "triattn_breakout_cpu_ref"),
        ),
    },
}
DEFAULT_ARMS: tuple[str, ...] = tuple(ARM_SPECS.keys())

# Hard Gate 91 GO/NO-GO criteria.
MIN_SPEEDUP_VS_BF16_8K = 1.60
MIN_SPEEDUP_VS_CTRL_FP8_8K = 1.25
MIN_COS_F64_FP8 = 0.999
MIN_COS_F64_NVFP4 = 0.995

# Desk Amdahl E2E shares (explicitly labelled desk estimate, never measured E2E).
TRIATTN_SHARE_TRUNK = 0.6664
TRIMUL_SHARE_TRUNK = 0.2835
TRUNK_SHARE_E2E = 0.846
DIFFUSION_SHARE_E2E = 1.0 - TRUNK_SHARE_E2E


def _log(msg: str) -> None:
    print(f"[gate91-triattn] {msg}", flush=True)


# ------------------------------------------------------------------ Symbol, Layout, Accuracy & Amdahl Helpers


def resolve_arm_symbols(arm_specs: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Resolve every ``(module, symbol)`` referenced by ``ARM_SPECS`` without compiling or touching CUDA."""
    specs = ARM_SPECS if arm_specs is None else arm_specs
    resolved: dict[str, list[str]] = {}
    missing: list[str] = []
    for arm, cfg in specs.items():
        refs = cfg.get("symbol_refs") or ()
        if not refs:
            missing.append(f"{arm}:<no symbol_refs>")
            continue
        ok_refs: list[str] = []
        for mod_name, sym_name in refs:
            try:
                mod = importlib.import_module(mod_name)
                obj = getattr(mod, sym_name)
                if obj is None:
                    missing.append(f"{arm}:{mod_name}:{sym_name}=None")
                else:
                    ok_refs.append(f"{mod_name}:{sym_name}")
            except Exception as exc:
                missing.append(f"{arm}:{mod_name}:{sym_name} ({type(exc).__name__}: {exc})")
        resolved[arm] = ok_refs
    return {"passed": len(missing) == 0, "resolved": resolved, "missing": missing}


def assert_packed_5d_layout(t: torch.Tensor, *, expected_head_dim: int = g91_cuda.TRIATTN_D) -> None:
    """Assert packed ``[1, rows, N, H, D]`` inner layout required by launchers forwarding only outer strides."""
    if t.ndim != 5:
        raise ValueError(f"Expected 5D [1, rows, N, H, D] view, got shape={tuple(t.shape)}")
    b0, rows, n_tok, heads, dim = (int(x) for x in t.shape)
    if b0 != 1:
        raise ValueError(f"Expected leading dim 1 for packed [1, rows, N, H, D], got {b0}")
    if dim != expected_head_dim:
        raise ValueError(f"Expected head dim D={expected_head_dim}, got D={dim}")
    s0, s1, s2, s3, s4 = (int(s) for s in t.stride())
    expected_s4 = 1
    expected_s3 = dim
    expected_s2 = heads * dim
    expected_s1 = n_tok * heads * dim
    if s4 != expected_s4:
        raise ValueError(f"Unpacked D stride: got stride(4)={s4}, expected {expected_s4}")
    if heads > 1 and s3 != expected_s3:
        raise ValueError(f"Unpacked H stride: got stride(3)={s3}, expected {expected_s3}")
    if n_tok > 1 and s2 != expected_s2:
        raise ValueError(f"Unpacked N stride: got stride(2)={s2}, expected {expected_s2}")
    if rows > 1 and s1 != expected_s1:
        raise ValueError(f"Unpacked rows stride: got stride(1)={s1}, expected {expected_s1}")
    _ = s0


def ensure_packed_5d_layout(
    t_5d: torch.Tensor,
    *,
    expected_head_dim: int = g91_cuda.TRIATTN_D,
) -> tuple[torch.Tensor, bool]:
    """Return ``(packed_view, copied)`` for ``[1, rows, N, H, D]`` copying ONLY when inner dims are unpacked."""
    if t_5d.ndim != 5 or int(t_5d.shape[0]) != 1 or int(t_5d.shape[4]) != expected_head_dim:
        raise ValueError(
            f"Expected [1, rows, N, H, {expected_head_dim}] tensor, got shape={tuple(t_5d.shape)}"
        )
    try:
        assert_packed_5d_layout(t_5d, expected_head_dim=expected_head_dim)
        return t_5d, False
    except ValueError:
        packed = t_5d.contiguous()
        assert_packed_5d_layout(packed, expected_head_dim=expected_head_dim)
        return packed, True


@torch.no_grad()
def accuracy_metrics_f64(
    pred: torch.Tensor,
    ref_f32: torch.Tensor,
    *,
    bf16_ref: torch.Tensor | None = None,
    max_rows: int = 256,
) -> dict[str, Any]:
    """Compute float64 accuracy metrics against FP32 reference and optional ratio to BF16 error."""
    n = int(pred.shape[0])
    step = max(1, n // max_rows) if n > max_rows else 1
    p = pred[::step].detach().to(torch.float64).cpu()
    r = ref_f32[::step].detach().to(torch.float64).cpu()
    finite = bool(torch.isfinite(p).all().item() and torch.isfinite(r).all().item())
    diff = p - r
    rmse = math.sqrt(float(diff.square().mean().item())) if diff.numel() > 0 else 0.0
    ref_rms = math.sqrt(max(float(r.square().mean().item()), 1e-30)) if r.numel() > 0 else 1.0
    rel_rmse = rmse / ref_rms
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    p_norm = math.sqrt(max(float(p.square().sum().item()), 1e-30))
    r_norm = math.sqrt(max(float(r.square().sum().item()), 1e-30))
    cos_f64 = max(-1.0, min(1.0, float((p * r).sum().item() / (p_norm * r_norm))))

    out: dict[str, Any] = {
        "finite": finite,
        "rmse": round(rmse, 6),
        "rel_rmse": round(rel_rmse, 6),
        "max_abs": round(max_abs, 6),
        "cos_f64": round(cos_f64, 6),
    }
    if bf16_ref is not None:
        b = bf16_ref[::step].detach().to(torch.float64).cpu()
        b_rmse = math.sqrt(float((b - r).square().mean().item())) if b.numel() > 0 else 0.0
        b_rel = b_rmse / ref_rms
        out["bf16_rel_rmse"] = round(b_rel, 6)
        out["ratio_to_bf16_err"] = round(rel_rmse / max(b_rel, 1e-9), 4)
    return out


def make_swapped_head_standin(t: torch.Tensor, *, heads: int = g91_cuda.TRIATTN_H) -> torch.Tensor:
    """Deliberately corrupt tensor by swapping attention heads ``[0,1,2,3] -> [1,0,3,2]``."""
    perm = [1, 0, 3, 2] if heads == 4 else list(reversed(range(heads)))
    if t.ndim == 4 and int(t.shape[1]) == heads:
        return t[:, perm].contiguous()
    if t.ndim == 3 and (int(t.shape[-1]) % heads) == 0:
        d = int(t.shape[-1]) // heads
        return t.unflatten(-1, (heads, d))[..., perm, :].reshape_as(t).contiguous()
    raise ValueError(f"Cannot build swapped-head stand-in for shape={tuple(t.shape)}, heads={heads}")


def check_attention_parity_with_standin_guard(
    cand: torch.Tensor,
    ref_f32: torch.Tensor,
    *,
    bf16_ref: torch.Tensor | None = None,
    min_cos_f64: float = MIN_COS_F64_NVFP4,
    max_rel_rmse: float = 0.12,
    heads: int = g91_cuda.TRIATTN_H,
) -> dict[str, Any]:
    """Check candidate accuracy vs FP32 reference AND require a swapped-head stand-in to FAIL."""
    cand_m = accuracy_metrics_f64(cand, ref_f32, bf16_ref=bf16_ref)
    cand_ok = bool(cand_m["finite"] and cand_m["cos_f64"] >= min_cos_f64 and cand_m["rel_rmse"] <= max_rel_rmse)

    swapped = make_swapped_head_standin(cand, heads=heads)
    swap_m = accuracy_metrics_f64(swapped, ref_f32, bf16_ref=bf16_ref)
    standin_rejected = bool((swap_m["cos_f64"] < min_cos_f64) or (swap_m["rel_rmse"] > max_rel_rmse))

    return {
        "passed": bool(cand_ok and standin_rejected),
        "candidate_ok": cand_ok,
        "standin_rejected": standin_rejected,
        "candidate": cand_m,
        "swapped_head_standin": swap_m,
    }


def compute_desk_amdahl_e2e_estimate(
    triattn_speedup: float,
    *,
    trimul_speedup: float = 1.0,
    diffusion_speedup: float = 1.0,
) -> dict[str, Any]:
    """Compute labelled desk Amdahl E2E speedup estimate (TriAttn 66.64%, TriMul 28.35%, trunk 84.6%, diff 1.0x)."""
    ta_s = max(float(triattn_speedup), 1e-9)
    tm_s = max(float(trimul_speedup), 1e-9)
    df_s = max(float(diffusion_speedup), 1e-9)
    other_trunk_share = max(0.0, 1.0 - TRIATTN_SHARE_TRUNK - TRIMUL_SHARE_TRUNK)

    trunk_time_frac = (
        TRIATTN_SHARE_TRUNK / ta_s
        + TRIMUL_SHARE_TRUNK / tm_s
        + other_trunk_share
    )
    trunk_speedup = 1.0 / trunk_time_frac
    e2e_time_frac = TRUNK_SHARE_E2E / trunk_speedup + DIFFUSION_SHARE_E2E / df_s
    e2e_speedup = 1.0 / e2e_time_frac

    return {
        "label": "desk_estimate_not_measured_e2e",
        "triattn_share_of_trunk": TRIATTN_SHARE_TRUNK,
        "trimul_share_of_trunk": TRIMUL_SHARE_TRUNK,
        "other_trunk_share": round(other_trunk_share, 6),
        "trunk_share_of_e2e": TRUNK_SHARE_E2E,
        "diffusion_share_of_e2e": round(DIFFUSION_SHARE_E2E, 6),
        "triattn_speedup": round(ta_s, 4),
        "trimul_speedup_assumed": round(tm_s, 4),
        "diffusion_speedup_assumed": round(df_s, 4),
        "unwired_modes_at_1x": ["trimul (1.0x)", "other_trunk (1.0x)", "diffusion (1.0x)"],
        "est_trunk_speedup": round(trunk_speedup, 4),
        "est_e2e_speedup": round(e2e_speedup, 4),
    }


# ------------------------------------------------------------------ Precheck Case Builders & Validators


def build_precheck_cases() -> list[dict[str, Any]]:
    """Build mandatory precheck cases covering tail band ``N=95, rows=37``, all-masked rows, & multi-tile."""
    return [
        {
            "name": "tail_band_95x37",
            "n_tok": 95,
            "rows": 37,
            "heads": g91_cuda.TRIATTN_H,
            "dim": g91_cuda.TRIATTN_D,
            "has_all_masked_row": True,
            "is_tail_band": True,
            "seed": 9101,
        },
        {
            "name": "masked_64x4",
            "n_tok": 64,
            "rows": 4,
            "heads": g91_cuda.TRIATTN_H,
            "dim": g91_cuda.TRIATTN_D,
            "has_all_masked_row": True,
            "is_tail_band": False,
            "seed": 9102,
        },
        {
            "name": "mixed_131x5",
            "n_tok": 131,
            "rows": 5,
            "heads": g91_cuda.TRIATTN_H,
            "dim": g91_cuda.TRIATTN_D,
            "has_all_masked_row": True,
            "is_tail_band": True,
            "seed": 9103,
        },
    ]


def validate_precheck_cases(
    cases: Sequence[dict[str, Any]],
    *,
    min_calls_per_kernel: int = 2,
) -> dict[str, Any]:
    """Validate that precheck cases cover partial tail band, all-masked row, and >= 2 calls/kernel."""
    reasons: list[str] = []
    if not cases:
        reasons.append("empty precheck case list")
    has_tail_tok = any((int(c.get("n_tok", 0)) % g91_cuda.TRIATTN_BK) != 0 for c in cases)
    has_tail_rows = any((int(c.get("rows", 0)) % 16) != 0 for c in cases)
    has_tail_band = any(
        (int(c.get("n_tok", 0)) % g91_cuda.TRIATTN_BK) != 0 and (int(c.get("rows", 0)) % 16) != 0
        for c in cases
    )
    has_all_masked = any(bool(c.get("has_all_masked_row")) for c in cases)

    if not has_tail_tok:
        reasons.append("missing partial tail token length (n_tok % 64 != 0)")
    if not has_tail_rows:
        reasons.append("missing partial tail row band (rows % 16 != 0)")
    if not has_tail_band:
        reasons.append("missing combined partial tail band (n_tok % 64 != 0 and rows % 16 != 0)")
    if not has_all_masked:
        reasons.append("missing all-masked row precheck case")
    if int(min_calls_per_kernel) < 2:
        reasons.append(f"min_calls_per_kernel={min_calls_per_kernel} < 2 (must exercise cached launch path)")

    return {
        "passed": len(reasons) == 0,
        "case_count": len(cases),
        "has_tail_band": has_tail_band,
        "has_all_masked_row": has_all_masked,
        "min_calls_per_kernel": int(min_calls_per_kernel),
        "reasons": reasons,
    }


def _make_precheck_tensors(
    case: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic structured precheck ``(q, k, v, bias, key_mask_u8)`` including row-0 all-masked."""
    rows = int(case["rows"])
    heads = int(case["heads"])
    n_tok = int(case["n_tok"])
    dim = int(case["dim"])
    gen = torch.Generator(device="cpu").manual_seed(int(case["seed"]))

    # Distinct per-head projections so swapped-head stand-in always fails cleanly.
    head_offset = torch.arange(heads, dtype=torch.float32).view(1, heads, 1, 1) * 0.45
    q = (0.4 * torch.randn((rows, heads, n_tok, dim), generator=gen) + head_offset).to(device=device, dtype=torch.bfloat16)
    k = (0.4 * torch.randn((rows, heads, n_tok, dim), generator=gen) - 0.5 * head_offset).to(device=device, dtype=torch.bfloat16)
    v = (0.5 + 0.35 * torch.randn((rows, heads, n_tok, dim), generator=gen) + head_offset).to(device=device, dtype=torch.bfloat16)
    bias = (0.3 * torch.randn((heads, n_tok, n_tok), generator=gen)).to(device=device, dtype=torch.bfloat16)
    idx = torch.arange(n_tok, device=device)
    bias[:, idx, idx] = (bias[:, idx, idx].float() + 5.0).to(torch.bfloat16)

    km = torch.ones((rows, n_tok), device=device, dtype=torch.uint8)
    if case.get("has_all_masked_row"):
        km[0, :] = 0
    if rows > 1:
        km[1, max(1, n_tok // 2) :] = 0
    if rows > 2 and n_tok > 5:
        km[2, -5:] = 0
    return q.contiguous(), k.contiguous(), v.contiguous(), bias.contiguous(), km.contiguous()


# ------------------------------------------------------------------ Mac-Safe CPU Self-Check Stage


def run_stage_check() -> dict[str, Any]:
    """Comprehensive Mac-safe CPU self-check for ``--stage check --device cpu``."""
    # 1. FMA degree-3 polynomial exp2 accuracy & edge cases.
    xs_unit = torch.linspace(0.0, 1.0, 4097, dtype=torch.float32)
    poly_unit = g91_cuda.fma_poly_exp2_torch(xs_unit)
    true_unit = torch.exp2(xs_unit)
    unit_max_rel = float(((poly_unit - true_unit).abs() / true_unit).max().item())

    xs_wide = torch.linspace(-20.0, 10.0, 6001, dtype=torch.float32)
    poly_wide = g91_cuda.fma_poly_exp2_torch(xs_wide)
    true_wide = torch.exp2(xs_wide)
    wide_max_rel = float(((poly_wide - true_wide).abs() / true_wide).max().item())

    edges = torch.tensor([-1e30, -126.0, 0.0, 1.0, 7.0, 127.0, 200.0], dtype=torch.float32)
    edge_vals = g91_cuda.fma_poly_exp2_torch(edges)
    exp2_edges_ok = (
        float(edge_vals[0].item()) == 0.0
        and float(edge_vals[1].item()) == 0.0
        and float(edge_vals[2].item()) == 1.0
        and float(edge_vals[3].item()) == 2.0
        and float(edge_vals[4].item()) == 128.0
        and bool(torch.isfinite(edge_vals).all().item())
    )
    fma_exp2_check = {
        "passed": bool(unit_max_rel < 1.5e-4 and wide_max_rel < 1.5e-4 and exp2_edges_ok),
        "unit_max_rel_err": round(unit_max_rel, 7),
        "wide_max_rel_err": round(wide_max_rel, 7),
        "edges_ok": exp2_edges_ok,
    }

    # 2. Conditional rescaling mathematical equivalence (tau=7.0 vs tau=0.0) + reduced rescale_frac.
    gen_r = torch.Generator(device="cpu").manual_seed(9110)
    b_r, h_r, n_r, d_r = 2, 4, 192, 32
    q_r = (0.4 * torch.randn((b_r, h_r, n_r, d_r), generator=gen_r)).to(torch.bfloat16)
    k_r = (0.4 * torch.randn((b_r, h_r, n_r, d_r), generator=gen_r)).to(torch.bfloat16)
    v_r = (0.5 + 0.3 * torch.randn((b_r, h_r, n_r, d_r), generator=gen_r)).to(torch.bfloat16)
    # Rising bias across tiles (+0, +2, +4) triggers rescaling for tau=0.0 but NOT for tau=7.0!
    bias_r = (0.2 * torch.randn((h_r, n_r, n_r), generator=gen_r))
    bias_r[:, :, 64:128] += 2.0
    bias_r[:, :, 128:192] += 4.0
    bias_r = bias_r.to(torch.bfloat16)
    km_r = torch.ones((b_r, n_r), dtype=torch.uint8)

    out_tau0, st_tau0 = g91_cuda.triattn_breakout_cpu_ref(
        q_r, k_r, v_r, bias_r, km_r,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_MUFU, tau=0.0, skip_thresh=0.0,
    )
    out_tau7, st_tau7 = g91_cuda.triattn_breakout_cpu_ref(
        q_r, k_r, v_r, bias_r, km_r,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_MUFU, tau=7.0, skip_thresh=0.0,
    )
    tau_metrics = accuracy_metrics_f64(out_tau7, out_tau0.float())
    tau_check = {
        "passed": bool(
            tau_metrics["cos_f64"] >= 0.9999
            and tau_metrics["rel_rmse"] < 0.01
            and st_tau7["rescale_frac"] < st_tau0["rescale_frac"]
        ),
        "tau0_rescale_frac": st_tau0["rescale_frac"],
        "tau7_rescale_frac": st_tau7["rescale_frac"],
        **tau_metrics,
    }

    # 3. Logit-shifted Direct-NVFP4 P tail improvement (>= 5x vs naive unshifted NVFP4 P) + UE4M3 exact bits.
    sh_all = torch.arange(-7, 7, dtype=torch.int32)
    ue_bytes, scale_f32 = g91_cuda.encode_ue4m3_pow2(sh_all)
    ue_decoded = ue_bytes.view(torch.float8_e4m3fn).float()
    ue_exact = bool(torch.equal(ue_decoded, scale_f32))

    gen_nv = torch.Generator(device="cpu").manual_seed(9120)
    tail_logits = 0.6 * torch.randn((4, 4, 64, 64), generator=gen_nv) - 6.0
    m_run_nv = torch.zeros((4, 4, 64, 1), dtype=torch.float32)
    nv_res = g91_cuda.direct_nvfp4_p_block_ref(tail_logits, m_run_nv, skip_thresh=0.0)
    err_naive = float((nv_res["p_naive"] - nv_res["p_true"]).norm().item())
    err_direct = float((nv_res["p_direct"] - nv_res["p_true"]).norm().item())
    nv_impr = err_naive / max(err_direct, 1e-12)
    direct_nvfp4_check = {
        "passed": bool(ue_exact and nv_impr >= 5.0),
        "ue4m3_pow2_exact": ue_exact,
        "naive_tail_err": round(err_naive, 6),
        "direct_tail_err": round(err_direct, 6),
        "tail_improvement_x": round(nv_impr, 3),
    }

    # 4. Dead-tile skip bound & non-zero skip rate (covalent diagonal peak >> 16 log2 units above off-diag).
    gen_sk = torch.Generator(device="cpu").manual_seed(9130)
    q_sk = (0.3 * torch.randn((2, 4, 192, 32), generator=gen_sk)).to(torch.bfloat16)
    k_sk = (0.3 * torch.randn((2, 4, 192, 32), generator=gen_sk)).to(torch.bfloat16)
    v_sk = (0.5 + 0.3 * torch.randn((2, 4, 192, 32), generator=gen_sk)).to(torch.bfloat16)
    bias_sk = (0.2 * torch.randn((4, 192, 192), generator=gen_sk))
    # First tile (0..63) has strong anchor (+16 natural = +23.1 log2); tiles 1 & 2 stay ~0 -> dead for skip=16!
    bias_sk[:, :, :64] += 16.0
    bias_sk = bias_sk.to(torch.bfloat16)
    km_sk = torch.ones((2, 192), dtype=torch.uint8)

    out_noskip, st_noskip = g91_cuda.triattn_breakout_cpu_ref(
        q_sk, k_sk, v_sk, bias_sk, km_sk,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=0.0,
    )
    out_skip, st_skip = g91_cuda.triattn_breakout_cpu_ref(
        q_sk, k_sk, v_sk, bias_sk, km_sk,
        mode=g91_cuda.MODE_FP8_QKVP, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
    )
    skip_metrics = accuracy_metrics_f64(out_skip, out_noskip.float())
    skip_check = {
        "passed": bool(
            st_noskip["tile_skip_frac"] == 0.0
            and st_skip["tile_skip_frac"] > 0.3
            and skip_metrics["rel_rmse"] < 1e-3
            and skip_metrics["max_abs"] <= 0.01
        ),
        "noskip_tile_skip_frac": st_noskip["tile_skip_frac"],
        "skip_tile_skip_frac": st_skip["tile_skip_frac"],
        "rel_rmse_vs_noskip": skip_metrics["rel_rmse"],
        "max_abs_vs_noskip": skip_metrics["max_abs"],
        "cos_f64_vs_noskip": skip_metrics["cos_f64"],
    }

    # 5. DiagTile exact BF16 improvement on diagonal-spiked Q/K/V/bias.
    gen_dt = torch.Generator(device="cpu").manual_seed(9140)
    n_dt = 128
    head_off = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1) * 0.5
    q_dt = (0.4 * torch.randn((2, 4, n_dt, 32), generator=gen_dt) + head_off).to(torch.bfloat16)
    k_dt = (0.4 * torch.randn((2, 4, n_dt, 32), generator=gen_dt) - 0.5 * head_off).to(torch.bfloat16)
    v_dt = (0.5 + 0.35 * torch.randn((2, 4, n_dt, 32), generator=gen_dt) + head_off).to(torch.bfloat16)
    # Strong diagonal outliers in V and bias simulate AF3 covalent-bond peak.
    v_dt[:, :, ::16, 0] = 24.0
    bias_dt = (0.25 * torch.randn((4, n_dt, n_dt), generator=gen_dt))
    idx_dt = torch.arange(n_dt)
    bias_dt[:, idx_dt, idx_dt] += 6.0
    bias_dt = bias_dt.to(torch.bfloat16)
    km_dt = torch.ones((2, n_dt), dtype=torch.uint8)

    ref_dt_f32 = reference_attention(
        q_dt.float(), k_dt.float(), v_dt.float(),
        bias=bias_dt.float()[None].expand(2, 4, n_dt, n_dt),
        key_mask=km_dt.bool(), mask_mode="where",
    )
    bf16_dt = reference_attention(
        q_dt, k_dt, v_dt,
        bias=bias_dt[None].expand(2, 4, n_dt, n_dt),
        key_mask=km_dt.bool(), mask_mode="where",
    )
    out_nv_bulk, _ = g91_cuda.triattn_breakout_cpu_ref(
        q_dt, k_dt, v_dt, bias_dt, km_dt,
        mode=g91_cuda.MODE_FP8QK_NVFP4PV, hp_mode=g91_cuda.HP_MODE_BULK,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
    )
    out_nv_diag, _ = g91_cuda.triattn_breakout_cpu_ref(
        q_dt, k_dt, v_dt, bias_dt, km_dt,
        mode=g91_cuda.MODE_FP8QK_NVFP4PV, hp_mode=g91_cuda.HP_MODE_DIAGTILE,
        exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
    )
    m_bulk = accuracy_metrics_f64(out_nv_bulk, ref_dt_f32, bf16_ref=bf16_dt)
    m_diag = accuracy_metrics_f64(out_nv_diag, ref_dt_f32, bf16_ref=bf16_dt)
    diagtile_check = {
        "passed": bool(m_diag["rel_rmse"] < m_bulk["rel_rmse"] and m_diag["cos_f64"] >= MIN_COS_F64_NVFP4),
        "bulk_nvfp4": m_bulk,
        "diagtile_nvfp4": m_diag,
    }

    # 6. Swapped-head stand-in guard (MUST pass valid candidate and FAIL swapped heads).
    standin_guard = check_attention_parity_with_standin_guard(
        out_nv_diag, ref_dt_f32, bf16_ref=bf16_dt, min_cos_f64=MIN_COS_F64_NVFP4, max_rel_rmse=0.12
    )

    # 7. Packed [1, rows, N, H, D] layout check (zero-copy when packed, copies when unpacked, fake launcher rejects).
    packed_in = torch.randn((1, 5, 37, 4, 32), dtype=torch.bfloat16)
    p_view, copied_packed = ensure_packed_5d_layout(packed_in)
    unpacked_in = torch.randn((1, 5, 4, 37, 32), dtype=torch.bfloat16).permute(0, 1, 3, 2, 4)
    unpacked_rejected = False
    try:
        assert_packed_5d_layout(unpacked_in)
    except ValueError:
        unpacked_rejected = True
    u_view, copied_unpacked = ensure_packed_5d_layout(unpacked_in)
    layout_check = {
        "passed": bool((not copied_packed) and copied_unpacked and unpacked_rejected and p_view.data_ptr() == packed_in.data_ptr() and u_view.is_contiguous()),
        "packed_copied": copied_packed,
        "unpacked_copied": copied_unpacked,
        "unpacked_rejected_by_guard": unpacked_rejected,
    }

    # 8. Tail-band (N=95, rows=37) + all-masked row pre-check validation & CPU ref execution.
    pre_cases = build_precheck_cases()
    pre_val = validate_precheck_cases(pre_cases, min_calls_per_kernel=2)
    pre_runs: list[dict[str, Any]] = []
    pre_exec_ok = bool(pre_val["passed"])
    for c in pre_cases:
        qc, kc, vc, bc, kmc = _make_precheck_tensors(c, torch.device("cpu"))
        ref_c = reference_attention(
            qc.float(), kc.float(), vc.float(),
            bias=bc.float()[None].expand(int(c["rows"]), int(c["heads"]), int(c["n_tok"]), int(c["n_tok"])),
            key_mask=kmc.bool(), mask_mode="where",
        )
        for m_id, hp_id in (
            (g91_cuda.MODE_FP8_QKVP, g91_cuda.HP_MODE_BULK),
            (g91_cuda.MODE_FP8QK_NVFP4PV, g91_cuda.HP_MODE_DIAGTILE),
        ):
            out_c, st_c = g91_cuda.triattn_breakout_cpu_ref(
                qc, kc, vc, bc, kmc,
                mode=m_id, hp_mode=hp_id, exp_mode=g91_cuda.EXP_MODE_HYBRID,
                tau=g91_cuda.DEFAULT_TAU, skip_thresh=g91_cuda.DEFAULT_SKIP_THRESH,
            )
            all_masked_zero = bool((out_c[0] == 0.0).all().item())
            acc_c = accuracy_metrics_f64(out_c[1:], ref_c[1:])
            ok_c = bool(acc_c["finite"] and all_masked_zero and acc_c["cos_f64"] >= 0.99)
            pre_exec_ok = pre_exec_ok and ok_c
            pre_runs.append({
                "case": c["name"],
                "mode": m_id,
                "hp_mode": hp_id,
                "all_masked_zero": all_masked_zero,
                "stats": st_c,
                **acc_c,
                "ok": ok_c,
            })
    precheck_cpu = {"passed": pre_exec_ok, "validation": pre_val, "runs": pre_runs}

    # 9 & 10. SMEM budget + CUDA PTX static/clang++ syntax check.
    cuda_syntax = g91_cuda.check_gate91_cuda_syntax()

    # 11. ARM_SPECS symbol resolution.
    arm_syms = resolve_arm_symbols()

    # 12. Desk Amdahl E2E sanity check.
    amdahl_ref = compute_desk_amdahl_e2e_estimate(MIN_SPEEDUP_VS_BF16_8K)

    all_passed = bool(
        fma_exp2_check["passed"]
        and tau_check["passed"]
        and direct_nvfp4_check["passed"]
        and skip_check["passed"]
        and diagtile_check["passed"]
        and standin_guard["passed"]
        and layout_check["passed"]
        and precheck_cpu["passed"]
        and cuda_syntax["passed"]
        and arm_syms["passed"]
    )
    return {
        "passed": all_passed,
        "fma_exp2": fma_exp2_check,
        "conditional_rescaling_tau7": tau_check,
        "direct_nvfp4_p": direct_nvfp4_check,
        "dead_tile_skip": skip_check,
        "diagtile_protection": diagtile_check,
        "swapped_head_standin_guard": standin_guard,
        "packed_5d_layout": layout_check,
        "precheck_cpu": precheck_cpu,
        "cuda_syntax_and_smem": cuda_syntax,
        "arm_symbol_resolution": arm_syms,
        "desk_amdahl_at_1p60x_bar": amdahl_ref,
    }


# ------------------------------------------------------------------ Gate 91 SM120a CUDA Runner


class Gate91TriAttnRunner:
    """Reusable SM120a Gate 91 Breakout TriAttn runner with zero per-band allocation."""

    def __init__(
        self,
        ext: Any,
        *,
        sf_layout: int,
        n_tok: int,
        band_rows: int,
        heads: int = g91_cuda.TRIATTN_H,
        dim: int = g91_cuda.TRIATTN_D,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.ext = ext
        self.sf_layout = int(sf_layout)
        self.n_tok = int(n_tok)
        self.band_rows = int(band_rows)
        self.heads = int(heads)
        self.dim = int(dim)
        self.device = device
        self.dtype = dtype
        self.n_ktiles = (self.n_tok + g91_cuda.TRIATTN_BK - 1) // g91_cuda.TRIATTN_BK

        b, h, n, d = self.band_rows, self.heads, self.n_tok, self.dim
        hd = h * d
        self.q_fp8 = torch.empty((b, h, n, d), device=device, dtype=torch.uint8)
        self.k_fp8 = torch.empty((b, h, n, d), device=device, dtype=torch.uint8)
        self.q_sf = torch.empty((b, h, n), device=device, dtype=torch.float32)
        self.k_sf = torch.empty((b, h, n), device=device, dtype=torch.float32)
        self.v_fp8_t = torch.empty((b, h, self.n_ktiles, d, g91_cuda.TRIATTN_BK), device=device, dtype=torch.uint8)
        self.v_nv4_t = torch.empty((b, h, self.n_ktiles, d, 32), device=device, dtype=torch.uint8)
        self.v_sf_t = torch.empty((b, h, self.n_ktiles, d), device=device, dtype=torch.float32)
        self.v_ue_t = torch.empty((b, h, self.n_ktiles, d, 4), device=device, dtype=torch.uint8)
        self.out_bh = torch.empty((b, h, n, d), device=device, dtype=dtype)
        self.out_row = torch.empty((b, n, hd), device=device, dtype=dtype)
        self.out_col = torch.empty((n, b, hd), device=device, dtype=dtype)
        self.empty_stats = torch.empty((0,), device=device, dtype=torch.int64)
        self.diag_stats = torch.zeros((4,), device=device, dtype=torch.int64)

    def prequant_band(
        self,
        q_bh: torch.Tensor,
        k_bh: torch.Tensor,
        v_bh: torch.Tensor,
        *,
        mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = int(q_bh.shape[0])
        v_q = self.v_fp8_t[:b] if mode == g91_cuda.MODE_FP8_QKVP else self.v_nv4_t[:b]
        v_ue = self.v_ue_t[:b]
        self.ext.triattn_prequant_breakout(
            q_bh, k_bh, v_bh,
            self.q_fp8[:b], self.q_sf[:b], self.k_fp8[:b], self.k_sf[:b],
            v_q, self.v_sf_t[:b], v_ue,
            int(mode),
        )
        return self.q_fp8[:b], self.q_sf[:b], self.k_fp8[:b], self.k_sf[:b], v_q, self.v_sf_t[:b], v_ue

    def run_band_kernel_only(
        self,
        q_bh: torch.Tensor,
        k_bh: torch.Tensor,
        v_bh: torch.Tensor,
        q_fp8: torch.Tensor,
        q_sf: torch.Tensor,
        k_fp8: torch.Tensor,
        k_sf: torch.Tensor,
        v_q: torch.Tensor,
        v_sf: torch.Tensor,
        v_ue: torch.Tensor,
        bias: torch.Tensor,
        key_mask_u8: torch.Tensor,
        *,
        mode: int,
        hp_mode: int,
        exp_mode: int,
        tau: float,
        skip_thresh: float,
        bias_prescaled_log2: bool = False,
        out: torch.Tensor | None = None,
        stats_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = int(q_bh.shape[0])
        out_t = self.out_bh[:b] if out is None else out
        stats_t = self.empty_stats if stats_buf is None else stats_buf
        sc = 1.0 / math.sqrt(self.dim)
        self.ext.triattn_breakout_sm120a(
            q_bh, k_bh, v_bh,
            q_fp8, q_sf, k_fp8, k_sf, v_q, v_sf, v_ue,
            bias, key_mask_u8, out_t, stats_t,
            float(sc), float(tau), float(skip_thresh),
            int(mode), int(hp_mode), int(exp_mode),
            1 if bias_prescaled_log2 else 0,
            self.sf_layout,
        )
        return out_t

    def run_band_attention(
        self,
        q_bh: torch.Tensor,
        k_bh: torch.Tensor,
        v_bh: torch.Tensor,
        bias: torch.Tensor,
        key_mask_u8: torch.Tensor,
        *,
        mode: int,
        hp_mode: int,
        exp_mode: int,
        tau: float,
        skip_thresh: float,
        bias_prescaled_log2: bool = False,
        out: torch.Tensor | None = None,
        stats_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_fp8, q_sf, k_fp8, k_sf, v_q, v_sf, v_ue = self.prequant_band(q_bh, k_bh, v_bh, mode=mode)
        return self.run_band_kernel_only(
            q_bh, k_bh, v_bh, q_fp8, q_sf, k_fp8, k_sf, v_q, v_sf, v_ue,
            bias, key_mask_u8,
            mode=mode, hp_mode=hp_mode, exp_mode=exp_mode,
            tau=tau, skip_thresh=skip_thresh,
            bias_prescaled_log2=bias_prescaled_log2,
            out=out, stats_buf=stats_buf,
        )

    def run_full_op(
        self,
        act: torch.Tensor,
        pair_mask: torch.Tensor,
        w: TriangleAttentionWeights,
        *,
        transpose: bool,
        mode: int,
        hp_mode: int,
        exp_mode: int,
        tau: float,
        skip_thresh: float,
        collect_stats: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        """Full-op ``act += Gate91_TriAttn(act)`` with zero intermediate Q/K/V/out transpose copies."""
        n = int(act.shape[0])
        heads, dim = self.heads, self.dim
        hd = heads * dim
        attn_bands = TriangleAttentionBands(
            pair_mask,
            w,
            dtype=act.dtype,
            backend="cute",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )
        bias = attn_bands.new_bias(n, act.device)
        w_bias_log2 = (w.pair_bias.float() * constants.LOG2_E).to(act.dtype).contiguous()
        layer_norm_linear(
            act,
            w.norm_scale,
            w.norm_offset,
            w_bias_log2,
            out=bias.permute(1, 2, 0),
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            backend="cute",
        )
        staged_bias = attn_bands.prepare_bias(bias, transpose=transpose)
        del bias
        key_mask_u8 = (
            attn_bands.key_mask
            if attn_bands.key_mask.dtype == torch.uint8
            else attn_bands.key_mask.to(torch.uint8).contiguous()
        )
        w_qkvg = attn_bands.w_qkvg
        w_out = attn_bands.w_out

        stats_buf: torch.Tensor | None = None
        if collect_stats:
            self.diag_stats.zero_()
            stats_buf = self.diag_stats

        for r0 in range(0, n, self.band_rows):
            band = min(self.band_rows, n - r0)
            rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
            proj = layer_norm_linear(
                rows,
                w.norm_scale,
                w.norm_offset,
                w_qkvg,
                fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                backend="cute",
            )
            q, k, v, gate = proj.split(hd, dim=-1)

            def _view_bh(t: torch.Tensor) -> torch.Tensor:
                u = t.unflatten(-1, (heads, dim))
                return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

            out_band = (
                self.out_col.view(-1)[: n * band * hd].view(n, band, hd)
                if transpose
                else self.out_row[:band]
            )
            out_bh = _view_bh(out_band)
            self.run_band_attention(
                _view_bh(q), _view_bh(k), _view_bh(v),
                staged_bias, key_mask_u8[r0 : r0 + band],
                mode=mode, hp_mode=hp_mode, exp_mode=exp_mode,
                tau=tau, skip_thresh=skip_thresh,
                bias_prescaled_log2=True,
                out=out_bh,
                stats_buf=stats_buf,
            )
            gated_projection(out_band, gate, w_out, residual=rows, out=rows, backend="cute")
            del proj, q, k, v, gate

        stats_dict: dict[str, Any] | None = None
        if collect_stats:
            torch.cuda.synchronize(self.device)
            sv = [int(x) for x in self.diag_stats.cpu().tolist()]
            stats_dict = {
                "total_warp_tiles": sv[0],
                "skipped_warp_tiles": sv[1],
                "tile_skip_frac": round(sv[1] / max(sv[0], 1), 6),
                "eligible_row_tiles": sv[2],
                "rescale_events": sv[3],
                "rescale_frac": round(sv[3] / max(sv[2], 1), 6),
            }
        del staged_bias, attn_bands
        return act, stats_dict


# ------------------------------------------------------------------ Child-Process GPU Precheck


def run_precheck_child(device: torch.device) -> dict[str, Any]:
    """Child-process GPU precheck calling every prepared kernel >= 2x on tail, masked, & fullop cases."""
    torch.cuda.set_device(device)
    cases = build_precheck_cases()
    val = validate_precheck_cases(cases, min_calls_per_kernel=2)
    if not val["passed"]:
        return {"passed": False, "validation": val, "checks": []}

    ext, meta = g91_cuda.compile_gate91_sm120a_extension()
    sf_layout = int(meta["nvfp4_sf_layout"])
    checks: list[dict[str, Any]] = []
    all_ok = True

    for c in cases:
        n_tok = int(c["n_tok"])
        rows = int(c["rows"])
        q, k, v, bias, km = _make_precheck_tensors(c, device)
        runner = Gate91TriAttnRunner(ext, sf_layout=sf_layout, n_tok=n_tok, band_rows=rows, device=device)

        # Packed [1, rows, N, H, D] layout check for shipping/third-party kernel adapter.
        q_5d, _ = ensure_packed_5d_layout(q.permute(0, 2, 1, 3).unsqueeze(0))
        assert_packed_5d_layout(q_5d)

        # Precheck shipping CuTe BF16 kernel (>= 2 calls, checking exact mask_mode="where" parity).
        out_bf1 = flash_attention(
            q, k, v, bias=bias[None].expand(rows, 4, n_tok, n_tok),
            key_mask=km.bool(), mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
            backend="cute", batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
        )
        out_bf2 = flash_attention(
            q, k, v, bias=bias[None].expand(rows, 4, n_tok, n_tok),
            key_mask=km.bool(), mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
            backend="cute", batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
        )
        torch.cuda.synchronize(device)
        bf_ref_cpu = reference_attention(
            q.detach().cpu(), k.detach().cpu(), v.detach().cpu(),
            bias=bias.detach().cpu()[None].expand(rows, 4, n_tok, n_tok),
            key_mask=km.detach().cpu().bool(),
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )
        bf_bit_match = bool(torch.equal(out_bf1, out_bf2))
        bf_finite = bool(torch.isfinite(out_bf1).all().item())
        bf_max_abs = float((out_bf1.detach().float().cpu() - bf_ref_cpu.float()).abs().max().item())
        bf_ok = bool(bf_bit_match and bf_finite and bf_max_abs <= 0.05)
        all_ok = all_ok and bf_ok
        checks.append({
            "case": c["name"],
            "arm": "ref_bf16_cute",
            "calls": 2,
            "bit_match_2x": bf_bit_match,
            "finite": bf_finite,
            "max_abs_vs_ref": round(bf_max_abs, 5),
            "ok": bf_ok,
        })

        # Precheck Gate 91 modes (all active arm configs, >= 2 calls each, verifying 2nd cached call bit-match + CPU parity).
        for arm_name in ("fp8_fma_exp2_noskip", "fp8_fma_exp2_skip", "fp8qk_nvfp4pv_direct", "fp8qk_nvfp4pv_diagtile"):
            spec = ARM_SPECS[arm_name]
            stats_t = torch.zeros((4,), device=device, dtype=torch.int64)
            o1 = runner.run_band_attention(
                q, k, v, bias, km,
                mode=spec["mode"], hp_mode=spec["hp_mode"], exp_mode=spec["exp_mode"],
                tau=spec["tau"], skip_thresh=spec["skip_thresh"],
                stats_buf=stats_t,
            ).clone()
            o2 = runner.run_band_attention(
                q, k, v, bias, km,
                mode=spec["mode"], hp_mode=spec["hp_mode"], exp_mode=spec["exp_mode"],
                tau=spec["tau"], skip_thresh=spec["skip_thresh"],
                stats_buf=None,
            ).clone()
            torch.cuda.synchronize(device)
            ref_cpu, _ = g91_cuda.triattn_breakout_cpu_ref(
                q, k, v, bias, km,
                mode=spec["mode"], hp_mode=spec["hp_mode"], exp_mode=spec["exp_mode"],
                tau=spec["tau"], skip_thresh=spec["skip_thresh"],
            )
            g_cpu = o2.detach().float().cpu()
            r_cpu = ref_cpu.detach().float().cpu()
            bit_match_2x = bool(torch.equal(o1, o2))
            finite = bool(torch.isfinite(g_cpu).all().item())
            all_masked_zero = bool((g_cpu[0] == 0.0).all().item())
            m_vs_cpu = accuracy_metrics_f64(o2, r_cpu)
            max_abs = float((g_cpu - r_cpu).abs().max().item())
            tol = 0.09 if spec["mode"] == g91_cuda.MODE_FP8_QKVP else 0.16
            ok = bit_match_2x and finite and all_masked_zero and (max_abs <= tol)
            all_ok = all_ok and ok
            checks.append({
                "case": c["name"],
                "arm": arm_name,
                "calls": 2,
                "bit_match_2x": bit_match_2x,
                "finite": finite,
                "all_masked_zero": all_masked_zero,
                "max_abs_vs_cpu_ref": round(max_abs, 5),
                "rmse_vs_cpu_ref": m_vs_cpu["rmse"],
                "cos_f64_vs_cpu_ref": m_vs_cpu["cos_f64"],
                "ok": ok,
            })

    # Full-op both orientations on partial tail N=95 (>= 2 calls each) for Gate 91 & Gate 81B ctrl.
    act_95_cpu, pmask_95, ws_95, we_95 = make_synthetic_triattn_input(95, device, seed=9155)
    act_95 = act_95_cpu.to(device)
    runner_95 = Gate91TriAttnRunner(ext, sf_layout=sf_layout, n_tok=95, band_rows=37, device=device)
    ctrl_95 = g81b.FusedFP8CuteTriAttnRunner(n_tok=95, band_rows=37, bq=128, rows=2, device=device)
    for orient, w_op, tr in (("starting", ws_95, False), ("ending", we_95, True)):
        w1, _ = runner_95.run_full_op(
            act_95.clone(), pmask_95, w_op, transpose=tr,
            mode=g91_cuda.MODE_FP8QK_NVFP4PV, hp_mode=g91_cuda.HP_MODE_DIAGTILE,
            exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
        )
        w2, _ = runner_95.run_full_op(
            act_95.clone(), pmask_95, w_op, transpose=tr,
            mode=g91_cuda.MODE_FP8QK_NVFP4PV, hp_mode=g91_cuda.HP_MODE_DIAGTILE,
            exp_mode=g91_cuda.EXP_MODE_HYBRID, tau=7.0, skip_thresh=16.0,
        )
        c1 = ctrl_95.run_full_op(act_95.clone(), pmask_95, w_op, transpose=tr)
        c2 = ctrl_95.run_full_op(act_95.clone(), pmask_95, w_op, transpose=tr)
        torch.cuda.synchronize(device)
        g91_ok = bool(torch.equal(w1, w2) and torch.isfinite(w1).all().item())
        ctrl_ok = bool(torch.equal(c1, c2) and torch.isfinite(c1).all().item())
        all_ok = all_ok and g91_ok and ctrl_ok
        checks.append({"case": "fullop_tail_95x37", "orientation": orient, "g91_ok": g91_ok, "ctrl_fp8_ok": ctrl_ok, "ok": bool(g91_ok and ctrl_ok)})

    return {
        "passed": all_ok,
        "validation": val,
        "nvfp4_sf_layout": sf_layout,
        "ptxas_verbose": meta.get("ptxas_verbose"),
        "sass_audit": meta.get("sass_audit"),
        "checks": checks,
    }


def _spawn_child_precheck(device_str: str, timeout_s: int = 120) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--precheck-child", "--device", device_str]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"passed": False, "timed_out": True, "timeout_s": timeout_s, "error": f"precheck timed out after {timeout_s}s"}
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if lines:
        try:
            parsed = json.loads(lines[-1])
            if isinstance(parsed, dict):
                if proc.returncode != 0:
                    parsed["passed"] = False
                    parsed["returncode"] = proc.returncode
                    if proc.stderr:
                        parsed["stderr"] = proc.stderr[-1200:]
                return parsed
        except json.JSONDecodeError:
            pass
    if proc.returncode != 0:
        return {
            "passed": False,
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "")[-1200:],
            "stdout_tail": (proc.stdout or "")[-1200:],
        }
    return {"passed": False, "error": "precheck child produced no JSON output"}


# ------------------------------------------------------------------ Warm Alternating Steady Stretches


def _time_alternating_steady_stretches(
    arm_fns: list[tuple[str, Callable[[], Any]]],
    device: torch.device,
    *,
    warmup: int,
    repeats: int,
    stretch_sec: float,
    reset_fn: Callable[[], None] | None = None,
    pci_bus_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run warm alternating steady stretches across arms with SM clock/throttle & drop-first checks."""
    # Warm every arm on this case before timed rounds.
    for _, fn in arm_fns:
        for _ in range(max(1, warmup)):
            if reset_fn is not None:
                reset_fn()
            fn()
    torch.cuda.synchronize(device)

    per_arm_samples: dict[str, list[float]] = {name: [] for name, _ in arm_fns}
    per_arm_clocks: dict[str, list[float]] = {name: [] for name, _ in arm_fns}
    per_arm_throttles: dict[str, set[str]] = {name: set() for name, _ in arm_fns}
    per_arm_power: dict[str, list[float]] = {name: [] for name, _ in arm_fns}
    per_arm_wall_s: dict[str, float] = {name: 0.0 for name, _ in arm_fns}
    per_arm_peak_alloc: dict[str, float] = {name: 0.0 for name, _ in arm_fns}
    per_arm_peak_res: dict[str, float] = {name: 0.0 for name, _ in arm_fns}

    # Two alternating orders (forward, then reversed) so each arm gets >=2 steady stretches.
    min_per_stretch = max(2, (max(3, repeats) + 1) // 2)
    half_stretch_s = max(0.0, float(stretch_sec) * 0.5)
    orders = [list(arm_fns), list(reversed(arm_fns))]

    for order in orders:
        for name, fn in order:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            n_cur = 0
            while n_cur < min_per_stretch or (time.perf_counter() - t0) < half_stretch_s:
                if reset_fn is not None:
                    reset_fn()
                    torch.cuda.synchronize(device)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize(device)
                per_arm_samples[name].append(float(ev0.elapsed_time(ev1)))
                n_cur += 1
                if n_cur >= 200:
                    break
            per_arm_wall_s[name] += time.perf_counter() - t0
            per_arm_peak_alloc[name] = max(per_arm_peak_alloc[name], torch.cuda.max_memory_allocated(device) / GIB)
            per_arm_peak_res[name] = max(per_arm_peak_res[name], torch.cuda.max_memory_reserved(device) / GIB)

            tel = _query_gpu_telemetry(pci_bus_id)
            if isinstance(tel.get("sm_clock_mhz"), (int, float)):
                per_arm_clocks[name].append(float(tel["sm_clock_mhz"]))
            if isinstance(tel.get("power_draw_w"), (int, float)):
                per_arm_power[name].append(float(tel["power_draw_w"]))
            if tel.get("throttle_reasons"):
                per_arm_throttles[name].add(str(tel["throttle_reasons"]))

    out: dict[str, dict[str, Any]] = {}
    for name, _ in arm_fns:
        vals = per_arm_samples[name]
        all_med = float(statistics.median(vals)) if vals else 0.0
        drop_first = vals[1:] if len(vals) > 1 else vals
        med = float(statistics.median(drop_first)) if drop_first else 0.0
        spread_pct = ((max(drop_first) - min(drop_first)) / med * 100.0) if (drop_first and med > 0.0) else 0.0
        df_delta_pct = (abs(med - all_med) / med * 100.0) if med > 0.0 else 0.0
        clk_med = statistics.median(per_arm_clocks[name]) if per_arm_clocks[name] else None
        pwr_med = statistics.median(per_arm_power[name]) if per_arm_power[name] else None
        out[name] = {
            "median_ms": round(med, 4),
            "all_samples_median_ms": round(all_med, 4),
            "drop_first_ms": round(vals[0], 4) if vals else 0.0,
            "drop_first_delta_pct": round(df_delta_pct, 3),
            "min_ms": round(min(drop_first), 4) if drop_first else 0.0,
            "max_ms": round(max(drop_first), 4) if drop_first else 0.0,
            "spread_pct": round(spread_pct, 3),
            "repeats": len(drop_first),
            "wall_stretch_s": round(per_arm_wall_s[name], 2),
            "peak_alloc_gib": round(per_arm_peak_alloc[name], 4),
            "peak_reserved_gib": round(per_arm_peak_res[name], 4),
            "sm_clock_mhz": round(clk_med, 1) if clk_med is not None else None,
            "power_draw_w": round(pwr_med, 1) if pwr_med is not None else None,
            "throttle_reasons": sorted(per_arm_throttles[name]),
        }
    return out


# ------------------------------------------------------------------ Kernel & Full-Op CUDA Stages


def _run_kernel_stage_case(
    *,
    case_name: str,
    origin: str,
    act0: torch.Tensor,
    pmask: torch.Tensor,
    ws: TriangleAttentionWeights,
    arms: list[str],
    band_rows: int,
    ext: Any,
    sf_layout: int,
    card_info: dict[str, Any],
    warmup: int,
    repeats: int,
    stretch_sec: float,
    device: torch.device,
) -> dict[str, Any]:
    """Run kernel-only paired A/B comparison across all arms on one real/synthetic band."""
    n_tok = int(act0.shape[0])
    l2_bytes = max(int(card_info["l2_cache_bytes"]), 1)
    rows0 = act0[:band_rows]
    w_qkv = torch.cat([ws.q, ws.k, ws.v], dim=1).to(act0.dtype).contiguous()
    proj = layer_norm_linear(
        rows0, ws.norm_scale, ws.norm_offset, w_qkv,
        fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance, backend="cute",
    )
    qb_f, kb_f, vb_f = proj.split(128, dim=-1)
    qb_bh = qb_f.unflatten(-1, (4, 32)).permute(0, 2, 1, 3).contiguous()
    kb_bh = kb_f.unflatten(-1, (4, 32)).permute(0, 2, 1, 3).contiguous()
    vb_bh = vb_f.unflatten(-1, (4, 32)).permute(0, 2, 1, 3).contiguous()

    # Validate packed [1, rows, N, H, D] layout on input band.
    q_5d, _ = ensure_packed_5d_layout(qb_f.unflatten(-1, (4, 32)).unsqueeze(0))
    assert_packed_5d_layout(q_5d)

    attn_b = TriangleAttentionBands(
        pmask, ws, dtype=act0.dtype, backend="cute",
        fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
        key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
        bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
        mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
    )
    bias_raw = attn_b.new_bias(n_tok, device)
    layer_norm_linear(
        act0, ws.norm_scale, ws.norm_offset, ws.pair_bias.to(act0.dtype),
        out=bias_raw.permute(1, 2, 0), fast_variance=True, backend="cute",
    )
    bias_bf = attn_b.prepare_bias(bias_raw, transpose=False)
    del bias_raw
    bias_l2_raw = (bias_bf.float() * constants.LOG2_E).to(act0.dtype).contiguous()
    bias_l2 = attn_b.prepare_bias(bias_l2_raw, transpose=False)
    del bias_l2_raw
    km_raw = attn_b.key_mask[:band_rows]
    km_band = (km_raw if km_raw.dtype == torch.uint8 else km_raw.to(torch.uint8)).contiguous()

    # FP32 reference on first 4 rows (keeps VRAM tiny at N=8256!).
    ref_rows = min(4, band_rows)
    ref_f32 = reference_attention(
        qb_bh[:ref_rows].float(), kb_bh[:ref_rows].float(), vb_bh[:ref_rows].float(),
        bias=bias_bf[None].expand(ref_rows, 4, n_tok, n_tok).float(),
        key_mask=km_band[:ref_rows].bool(),
        mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
    )

    runner_g91 = Gate91TriAttnRunner(ext, sf_layout=sf_layout, n_tok=n_tok, band_rows=band_rows, device=device)
    g81b_runner = g81b.FusedFP8CuteTriAttnRunner(n_tok=n_tok, band_rows=band_rows, bq=128, rows=2, device=device)
    s_k_s, s_v_s = g81b.compute_static_kv_fp8_scales(ws.norm_scale, ws.norm_offset, ws.k, ws.v, heads=4, dim=32)
    q_f8_81, s_q_81, k_f8_81, s_k_81, v_p_81, s_v_81, _ = g81b.ln_qkvg_fp8_triton(
        rows0, ws.norm_scale, ws.norm_offset,
        ws.q.to(act0.dtype).contiguous(), ws.k.to(act0.dtype).contiguous(),
        ws.v.to(act0.dtype).contiguous(), ws.gate.to(act0.dtype).contiguous(),
        torch.div(1.0, s_k_s).contiguous(), torch.div(1.0, s_v_s).contiguous(),
        s_k_s[None, :].expand(band_rows, 4).contiguous(),
        s_v_s[None, :, :].expand(band_rows, 4, 32).contiguous(),
        heads=4, dim=32, transpose=False, out_bufs=g81b_runner.bufs_row,
    )

    out_bufs = {a: torch.empty((band_rows, 4, n_tok, 32), device=device, dtype=act0.dtype) for a in arms}
    # Pre-quantize FP8 and NVFP4 V once for pure kernel-only timing.
    g91_fp8_pack = runner_g91.prequant_band(qb_bh, kb_bh, vb_bh, mode=g91_cuda.MODE_FP8_QKVP)
    g91_fp8_pack = tuple(t.clone() for t in g91_fp8_pack)
    g91_nv4_pack = runner_g91.prequant_band(qb_bh, kb_bh, vb_bh, mode=g91_cuda.MODE_FP8QK_NVFP4PV)
    g91_nv4_pack = tuple(t.clone() for t in g91_nv4_pack)

    arm_callables: list[tuple[str, Callable[[], torch.Tensor]]] = []
    arm_diag_stats: dict[str, dict[str, Any]] = {}
    arm_acc: dict[str, dict[str, Any]] = {}
    arm_det5: dict[str, bool] = {}

    bf16_ref_out: torch.Tensor | None = None

    for arm in arms:
        spec = ARM_SPECS[arm]
        out_a = out_bufs[arm]
        if spec["kind"] == "shipping_bf16":
            def _fn_bf(_o=out_a):
                return flash_attention(
                    qb_bh, kb_bh, vb_bh,
                    bias=bias_bf[None].expand(band_rows, 4, n_tok, n_tok),
                    key_mask=km_band, mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                    backend="cute", batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP, out=_o,
                )
            fn = _fn_bf
        elif spec["kind"] == "gate81b_fp8":
            def _fn_81(_o=out_a, _s=spec):
                o_, _ = g81b.launch_flash_fp8_variant(
                    q_f8_81, s_q_81, k_f8_81, s_k_81, v_p_81, s_v_81,
                    tk=n_tok, d=32, bq=_s["bq"], rows=_s["rows"],
                    bias=bias_l2[None].expand(band_rows, 4, n_tok, n_tok),
                    key_mask=km_band, mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                    bias_prescaled_log2=True, out=_o,
                    batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
                )
                return o_
            fn = _fn_81
        else:
            pack = g91_fp8_pack if spec["mode"] == g91_cuda.MODE_FP8_QKVP else g91_nv4_pack
            def _fn_g91(_o=out_a, _s=spec, _p=pack):
                return runner_g91.run_band_kernel_only(
                    qb_bh, kb_bh, vb_bh, _p[0], _p[1], _p[2], _p[3], _p[4], _p[5], _p[6],
                    bias_l2, km_band,
                    mode=_s["mode"], hp_mode=_s["hp_mode"], exp_mode=_s["exp_mode"],
                    tau=_s["tau"], skip_thresh=_s["skip_thresh"],
                    bias_prescaled_log2=True, out=_o, stats_buf=None,
                )
            fn = _fn_g91

        # 5x determinism check BEFORE accuracy or timing!
        o_ref_det = fn()[:ref_rows].detach().clone()
        torch.cuda.synchronize(device)
        det_ok = True
        for _ in range(4):
            o_cur = fn()[:ref_rows]
            torch.cuda.synchronize(device)
            if not torch.equal(o_ref_det, o_cur):
                det_ok = False
                break
        arm_det5[arm] = det_ok

        # Untimed diagnostic stats (tile_skip_frac & rescale_frac) for Gate 91 arms.
        if spec["kind"] == "gate91_sm120a":
            pack = g91_fp8_pack if spec["mode"] == g91_cuda.MODE_FP8_QKVP else g91_nv4_pack
            runner_g91.diag_stats.zero_()
            runner_g91.run_band_kernel_only(
                qb_bh, kb_bh, vb_bh, pack[0], pack[1], pack[2], pack[3], pack[4], pack[5], pack[6],
                bias_l2, km_band,
                mode=spec["mode"], hp_mode=spec["hp_mode"], exp_mode=spec["exp_mode"],
                tau=spec["tau"], skip_thresh=spec["skip_thresh"],
                bias_prescaled_log2=True, out=out_a, stats_buf=runner_g91.diag_stats,
            )
            torch.cuda.synchronize(device)
            sv = [int(x) for x in runner_g91.diag_stats.cpu().tolist()]
            arm_diag_stats[arm] = {
                "total_warp_tiles": sv[0],
                "skipped_warp_tiles": sv[1],
                "tile_skip_frac": round(sv[1] / max(sv[0], 1), 6),
                "eligible_row_tiles": sv[2],
                "rescale_events": sv[3],
                "rescale_frac": round(sv[3] / max(sv[2], 1), 6),
            }
        else:
            arm_diag_stats[arm] = {"tile_skip_frac": 0.0, "rescale_frac": None}

        if arm == "ref_bf16_cute":
            bf16_ref_out = o_ref_det.clone()
        min_cos = MIN_COS_F64_NVFP4 if spec["precision_class"] == "nvfp4_pv" else MIN_COS_F64_FP8
        arm_acc[arm] = check_attention_parity_with_standin_guard(
            o_ref_det, ref_f32, bf16_ref=bf16_ref_out, min_cos_f64=min_cos, max_rel_rmse=0.15,
        )
        arm_callables.append((arm, fn))

    timings = _time_alternating_steady_stretches(
        arm_callables, device, warmup=warmup, repeats=repeats, stretch_sec=stretch_sec,
        pci_bus_id=card_info.get("pci_bus_id"),
    )

    bf_ms = timings.get("ref_bf16_cute", {}).get("median_ms")
    ctrl_ms = timings.get("ctrl_fp8_mufu", {}).get("median_ms")
    bf_clk = timings.get("ref_bf16_cute", {}).get("sm_clock_mhz")

    band_bytes = band_rows * n_tok * 128 * 2
    bias_bytes = 4 * n_tok * n_tok * 2
    rows_out: list[dict[str, Any]] = []
    for arm in arms:
        t = timings[arm]
        ms = float(t["median_ms"])
        sp_bf = round(bf_ms / ms, 4) if (bf_ms and ms > 0.0) else None
        sp_ctrl = round(ctrl_ms / ms, 4) if (ctrl_ms and ms > 0.0) else None
        clk_proxy = (
            round(sp_bf * (t["sm_clock_mhz"] / bf_clk), 4)
            if (sp_bf is not None and bf_clk and t.get("sm_clock_mhz"))
            else None
        )
        rec = {
            "stage": "kernel",
            "case": case_name,
            "tokens": n_tok,
            "band_rows": band_rows,
            "arm": arm,
            "input_origin": origin,
            "band_l2_multiple": round(band_bytes / l2_bytes, 3),
            "bias_l2_multiple": round(bias_bytes / l2_bytes, 3),
            "det5x": arm_det5[arm],
            "speedup_vs_bf16": sp_bf,
            "speedup_vs_ctrl_fp8": sp_ctrl,
            "clock_adjusted_proxy_not_profiled_cycles": clk_proxy,
            "stats": arm_diag_stats[arm],
            "accuracy": arm_acc[arm],
            **t,
        }
        rows_out.append(rec)
        _log(
            f"KERNEL {case_name}/{arm}: med={ms:.3f}ms vs_bf16={sp_bf}x vs_ctrl={sp_ctrl}x "
            f"cos={arm_acc[arm]['candidate']['cos_f64']:.6f} skip={arm_diag_stats[arm].get('tile_skip_frac')} "
            f"det5x={arm_det5[arm]} clk={t['sm_clock_mhz']}MHz"
        )

    return {"case": case_name, "tokens": n_tok, "rows": rows_out}


def _run_fullop_stage_cell(
    *,
    case_name: str,
    origin: str,
    orient: str,
    transpose: bool,
    act_saved_pin: torch.Tensor,
    act_work: torch.Tensor,
    pmask: torch.Tensor,
    w_op: TriangleAttentionWeights,
    arms: list[str],
    band_rows: int,
    ext: Any,
    sf_layout: int,
    card_info: dict[str, Any],
    warmup: int,
    repeats: int,
    stretch_sec: float,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run paired full-op A/B comparison across all arms for one ``(case, orientation)`` cell."""
    n_tok = int(act_work.shape[0])
    l2_bytes = max(int(card_info["l2_cache_bytes"]), 1)
    band_bytes = band_rows * n_tok * 128 * 2
    grid_bytes = act_work.nbytes
    bias_bytes = 4 * n_tok * n_tok * 2

    runner_g91 = Gate91TriAttnRunner(ext, sf_layout=sf_layout, n_tok=n_tok, band_rows=band_rows, device=device)
    runner_ctrl = g81b.FusedFP8CuteTriAttnRunner(n_tok=n_tok, band_rows=band_rows, bq=128, rows=2, device=device)

    arm_fns: list[tuple[str, Callable[[], torch.Tensor]]] = []
    arm_det5: dict[str, bool] = {}
    arm_acc: dict[str, dict[str, Any]] = {}
    arm_stats: dict[str, dict[str, Any]] = {}
    ref_bf16_cpu: torch.Tensor | None = None

    for arm in arms:
        spec = ARM_SPECS[arm]
        if spec["kind"] == "shipping_bf16":
            def _fn_bf():
                return triangle_attention(
                    act_work, pmask, w_op, transpose=transpose, band_rows=band_rows, backend="cute",
                    fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                    key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
                    bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
                    mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                )
            fn = _fn_bf
        elif spec["kind"] == "gate81b_fp8":
            def _fn_ctrl():
                return runner_ctrl.run_full_op(act_work, pmask, w_op, transpose=transpose)
            fn = _fn_ctrl
        else:
            def _fn_g91(_s=spec):
                out_, _ = runner_g91.run_full_op(
                    act_work, pmask, w_op, transpose=transpose,
                    mode=_s["mode"], hp_mode=_s["hp_mode"], exp_mode=_s["exp_mode"],
                    tau=_s["tau"], skip_thresh=_s["skip_thresh"], collect_stats=False,
                )
                return out_
            fn = _fn_g91

        # 5x determinism check BEFORE accuracy or timing!
        arm_det5[arm] = _check_determinism_5x(fn, act_saved_pin, act_work, device)

        # Untimed diagnostic pass for accuracy + tile_skip_frac / rescale_frac.
        act_work.copy_(act_saved_pin, non_blocking=False)
        if spec["kind"] == "gate91_sm120a":
            _, st_d = runner_g91.run_full_op(
                act_work, pmask, w_op, transpose=transpose,
                mode=spec["mode"], hp_mode=spec["hp_mode"], exp_mode=spec["exp_mode"],
                tau=spec["tau"], skip_thresh=spec["skip_thresh"], collect_stats=True,
            )
            arm_stats[arm] = st_d or {}
        else:
            fn()
            torch.cuda.synchronize(device)
            arm_stats[arm] = {"tile_skip_frac": 0.0, "rescale_frac": None}

        if arm == "ref_bf16_cute":
            ref_bf16_cpu = act_work.detach().cpu()
            arm_acc[arm] = {
                "finite": bool(torch.isfinite(ref_bf16_cpu[:: max(1, n_tok // 64)]).all().item()),
                "rel_rmse": 0.0,
                "max_abs": 0.0,
                "cos_f64": 1.0,
            }
        elif ref_bf16_cpu is not None:
            arm_acc[arm] = accuracy_metrics_f64(act_work, ref_bf16_cpu)
        else:
            arm_acc[arm] = {"finite": bool(torch.isfinite(act_work[:16]).all().item())}

        arm_fns.append((arm, fn))

    def _reset_act() -> None:
        act_work.copy_(act_saved_pin, non_blocking=False)

    timings = _time_alternating_steady_stretches(
        arm_fns, device, warmup=warmup, repeats=repeats, stretch_sec=stretch_sec,
        reset_fn=_reset_act, pci_bus_id=card_info.get("pci_bus_id"),
    )

    bf_ms = timings.get("ref_bf16_cute", {}).get("median_ms")
    ctrl_ms = timings.get("ctrl_fp8_mufu", {}).get("median_ms")
    bf_clk = timings.get("ref_bf16_cute", {}).get("sm_clock_mhz")

    rows_out: list[dict[str, Any]] = []
    for arm in arms:
        t = timings[arm]
        ms = float(t["median_ms"])
        sp_bf = round(bf_ms / ms, 4) if (bf_ms and ms > 0.0) else None
        sp_ctrl = round(ctrl_ms / ms, 4) if (ctrl_ms and ms > 0.0) else None
        clk_proxy = (
            round(sp_bf * (t["sm_clock_mhz"] / bf_clk), 4)
            if (sp_bf is not None and bf_clk and t.get("sm_clock_mhz"))
            else None
        )
        row = {
            "stage": "fullop",
            "case": case_name,
            "tokens": n_tok,
            "orientation": orient,
            "arm": arm,
            "band_rows": int(band_rows),
            "input_origin": origin,
            "band_l2_multiple": round(band_bytes / l2_bytes, 3),
            "bias_l2_multiple": round(bias_bytes / l2_bytes, 3),
            "grid_l2_multiple": round(grid_bytes / l2_bytes, 3),
            "extra_saved_pin_copy_noted": True,
            "det5x": arm_det5[arm],
            "speedup_vs_bf16": sp_bf,
            "speedup_vs_ctrl_fp8": sp_ctrl,
            "clock_adjusted_proxy_not_profiled_cycles": clk_proxy,
            "stats": arm_stats[arm],
            "accuracy_vs_bf16_f64": arm_acc[arm],
            **t,
        }
        rows_out.append(row)
        _log(
            f"FULL-OP {case_name}/{orient}/{arm}: med={ms:.2f}ms vs_bf16={sp_bf}x vs_ctrl={sp_ctrl}x "
            f"cos={arm_acc[arm].get('cos_f64')} skip={arm_stats[arm].get('tile_skip_frac')} "
            f"det5x={arm_det5[arm]} peak={t['peak_alloc_gib']:.2f}GiB"
        )

    return rows_out


# ------------------------------------------------------------------ Hard GO/NO-GO Verdict Evaluator


def evaluate_gate91_verdict(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Gate 91 GO/NO-GO verdict.

    GO requires:
      - ``precheck.passed == True``
      - every row has positive finite ``median_ms > 0.0`` and ``det5x == True``
      - candidate arms meet ``cos_f64 >= 0.999`` (FP8) or ``>= 0.995`` (NVFP4 PV)
      - at least one qualifying Gate 91 arm achieves ``>= 1.60x`` over ``ref_bf16_cute`` AND
        ``>= 1.25x`` over ``ctrl_fp8_mufu`` at ``8k_8vb4`` (worst orientation)
      - real AF3 inputs (``input_origin != "generated_input"``)
    """
    reasons: list[str] = []
    pre = report.get("precheck") or {}
    if not pre.get("passed"):
        reasons.append("GPU child precheck failed")

    sass = (pre.get("sass_audit") or report.get("sass_audit") or {})
    dup_syms = sass.get("duplicate_symbols")
    if isinstance(dup_syms, list) and len(dup_syms) > 0:
        reasons.append(f"cuobjdump duplicate_symbols non-empty: {dup_syms}")

    fullop_rows = report.get("fullop_rows") or []
    kernel_rows = report.get("kernel_rows") or []
    all_rows = list(kernel_rows) + list(fullop_rows)
    if not all_rows:
        reasons.append("no benchmark rows recorded")

    # Map kernel-stage FP32 cos_f64 by (case, arm) and validate all rows.
    kernel_cos: dict[tuple[str, str], float] = {}
    has_generated = False
    for row in all_rows:
        label = f"{row.get('stage')}/{row.get('case')}/{row.get('orientation', '-')}/{row.get('arm')}"
        if row.get("input_origin") == "generated_input":
            has_generated = True
        ms = row.get("median_ms")
        if not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms <= 0.0:
            reasons.append(f"non-positive median_ms={ms!r} for {label}")
        if row.get("det5x") is not True:
            reasons.append(f"det5x failed for {label}")

        arm = str(row.get("arm", ""))
        if row.get("stage") == "kernel":
            acc = row.get("accuracy") or {}
            cand = acc.get("candidate") or acc
            if cand.get("finite") is False:
                reasons.append(f"non-finite kernel output for {label}")
            if acc.get("standin_rejected") is False:
                reasons.append(f"swapped-head stand-in guard failed to reject for {label}")
            cos = cand.get("cos_f64")
            if isinstance(cos, (int, float)):
                kernel_cos[(str(row.get("case")), arm)] = float(cos)
        elif row.get("stage") == "fullop":
            acc_f = row.get("accuracy_vs_bf16_f64") or {}
            if acc_f.get("finite") is False:
                reasons.append(f"non-finite fullop output for {label}")

    if has_generated:
        reasons.append("generated_input cannot decide keep; rerun on real AF3 block-0 inputs")

    # Evaluate Gate 91 arms on 8k_8vb4 (fullop preferred, falling back to kernel if fullop wasn't run).
    eval_rows = fullop_rows if fullop_rows else kernel_rows
    arm_8k_bf: dict[str, list[float]] = {}
    arm_8k_ctrl: dict[str, list[float]] = {}
    arm_8k_cos: dict[str, list[float]] = {}

    for row in eval_rows:
        arm = str(row.get("arm", ""))
        spec = ARM_SPECS.get(arm)
        if not spec or spec["kind"] != "gate91_sm120a":
            continue
        toks = int(row.get("tokens", 0))
        cname = str(row.get("case", ""))
        if not (toks >= 8000 or "8k" in cname):
            continue
        sp_bf = row.get("speedup_vs_bf16")
        sp_ctrl = row.get("speedup_vs_ctrl_fp8")
        if isinstance(sp_bf, (int, float)) and math.isfinite(sp_bf):
            arm_8k_bf.setdefault(arm, []).append(float(sp_bf))
        if isinstance(sp_ctrl, (int, float)) and math.isfinite(sp_ctrl):
            arm_8k_ctrl.setdefault(arm, []).append(float(sp_ctrl))
        cos_val = kernel_cos.get((cname, arm))
        if cos_val is None:
            acc_f = row.get("accuracy_vs_bf16_f64") or row.get("accuracy") or {}
            cos_val = (acc_f.get("candidate") or acc_f).get("cos_f64")
        if isinstance(cos_val, (int, float)):
            arm_8k_cos.setdefault(arm, []).append(float(cos_val))

    best_arm: str | None = None
    best_bf_8k = 0.0
    best_ctrl_8k = 0.0
    for arm, bfs in arm_8k_bf.items():
        spec = ARM_SPECS[arm]
        min_cos_req = MIN_COS_F64_NVFP4 if spec["precision_class"] == "nvfp4_pv" else MIN_COS_F64_FP8
        cos_list = arm_8k_cos.get(arm, [])
        cos_ok = bool(cos_list) and min(cos_list) >= min_cos_req
        w_bf = min(bfs)
        w_ctrl = min(arm_8k_ctrl.get(arm, [0.0]))
        if cos_ok and w_bf > best_bf_8k:
            best_bf_8k = w_bf
            best_ctrl_8k = w_ctrl
            best_arm = arm

    if best_arm is None:
        reasons.append("no Gate 91 arm met 8k cos_f64 accuracy bar (FP8 >= 0.999, NVFP4 >= 0.995)")
    else:
        if best_bf_8k < MIN_SPEEDUP_VS_BF16_8K:
            reasons.append(f"best 8k speedup vs bf16 {best_bf_8k:.4f}x < {MIN_SPEEDUP_VS_BF16_8K:.2f}x ({best_arm})")
        if best_ctrl_8k < MIN_SPEEDUP_VS_CTRL_FP8_8K:
            reasons.append(f"best 8k speedup vs ctrl_fp8 {best_ctrl_8k:.4f}x < {MIN_SPEEDUP_VS_CTRL_FP8_8K:.2f}x ({best_arm})")

    status = "GO" if not reasons else "NO_GO"
    return {
        "status": status,
        "passed": status == "GO",
        "best_qualifying_arm_8k": best_arm,
        "best_8k_speedup_vs_bf16": round(best_bf_8k, 4),
        "best_8k_speedup_vs_ctrl_fp8": round(best_ctrl_8k, 4),
        "bar_vs_bf16_8k": MIN_SPEEDUP_VS_BF16_8K,
        "bar_vs_ctrl_fp8_8k": MIN_SPEEDUP_VS_CTRL_FP8_8K,
        "desk_amdahl_e2e": compute_desk_amdahl_e2e_estimate(best_bf_8k if best_bf_8k > 0.0 else 1.0),
        "reasons": reasons,
    }


# ------------------------------------------------------------------ CUDA Stage Driver & CLI


def run_stage_cuda(args: argparse.Namespace) -> dict[str, Any]:
    """Run CUDA precheck, kernel stage, and/or fullop stage on pinned SM120 card."""
    t_run0 = time.perf_counter()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    check_cute_device(device)
    card_info = _validate_card_pin(args.node, args.card, device)
    _log(f"card={card_info['device_name']} bus={card_info['pci_bus_id']} sm={card_info['sm']} l2={card_info['l2_cache_mib']}MiB")

    _log(f"spawning child precheck (timeout={args.precheck_timeout}s)...")
    precheck = _spawn_child_precheck(args.device, timeout_s=int(args.precheck_timeout))
    _log(f"child precheck passed={precheck.get('passed')} sf_layout={precheck.get('nvfp4_sf_layout')}")
    if not precheck.get("passed"):
        report = {
            "gate": "gate91_sm120_triattn_breakout",
            "stage": args.stage,
            "git_head": _git_head(),
            "hostname": socket.gethostname(),
            "card": card_info,
            "precheck": precheck,
            "kernel_rows": [],
            "fullop_rows": [],
            "wall_total_s": round(time.perf_counter() - t_run0, 2),
        }
        report["verdict"] = evaluate_gate91_verdict(report)
        return report

    ext, ext_meta = g91_cuda.compile_gate91_sm120a_extension()
    sf_layout = int(ext_meta["nvfp4_sf_layout"])

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    orientations = [o.strip() for o in args.orientations.split(",") if o.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm {a!r}; expected one of {list(ARM_SPECS)}")

    kernel_rows: list[dict[str, Any]] = []
    fullop_rows: list[dict[str, Any]] = []

    for case_name in cases:
        case_dir = Path(args.prepared_dir) / case_name
        if args.synthetic:
            n_syn = SYNTHETIC_CASE_TOKENS.get(case_name, 4096)
            act_cpu, pair_mask, w_start, w_end = make_synthetic_triattn_input(n_syn, device, seed=9180)
            origin = "generated_input"
        else:
            act_cpu, pair_mask, w_start, w_end = load_real_af3_block0_triattn_input(
                case_dir, Path(args.weights) if args.weights else None, device
            )
            origin = "real_af3_block0"

        n_tok = int(act_cpu.shape[0])
        _log(f"loaded case={case_name} tokens={n_tok} origin={origin}")
        act_saved_pin = act_cpu.pin_memory()
        del act_cpu
        act_work = torch.empty((n_tok, n_tok, 128), device=device, dtype=torch.bfloat16)

        if args.stage in ("kernel", "all"):
            act_work.copy_(act_saved_pin, non_blocking=False)
            k_res = _run_kernel_stage_case(
                case_name=case_name,
                origin=origin,
                act0=act_work,
                pmask=pair_mask,
                ws=w_start,
                arms=arms,
                band_rows=int(args.band_rows),
                ext=ext,
                sf_layout=sf_layout,
                card_info=card_info,
                warmup=int(args.warmup),
                repeats=int(args.repeats),
                stretch_sec=float(args.stretch_sec),
                device=device,
            )
            kernel_rows.extend(k_res["rows"])
            gc.collect()
            torch.cuda.empty_cache()

        if args.stage in ("fullop", "all"):
            for orient in orientations:
                tr = orient == "ending"
                w_op = w_end if tr else w_start
                f_rows = _run_fullop_stage_cell(
                    case_name=case_name,
                    origin=origin,
                    orient=orient,
                    transpose=tr,
                    act_saved_pin=act_saved_pin,
                    act_work=act_work,
                    pmask=pair_mask,
                    w_op=w_op,
                    arms=arms,
                    band_rows=int(args.band_rows),
                    ext=ext,
                    sf_layout=sf_layout,
                    card_info=card_info,
                    warmup=int(args.warmup),
                    repeats=int(args.repeats),
                    stretch_sec=float(args.stretch_sec),
                    device=device,
                )
                fullop_rows.extend(f_rows)
                gc.collect()
                torch.cuda.empty_cache()
                if args.out is not None:
                    _write_json_atomic(
                        args.out,
                        {
                            "gate": "gate91_sm120_triattn_breakout",
                            "partial": True,
                            "stage": args.stage,
                            "git_head": _git_head(),
                            "card": card_info,
                            "precheck": precheck,
                            "kernel_rows": kernel_rows,
                            "fullop_rows": fullop_rows,
                        },
                    )

        del act_saved_pin, act_work, pair_mask, w_start, w_end
        gc.collect()
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "gate": "gate91_sm120_triattn_breakout",
        "partial": False,
        "stage": args.stage,
        "git_head": _git_head(),
        "hostname": socket.gethostname(),
        "cute_dsl_version": cute_dsl_version(),
        "card": card_info,
        "smem_bytes": g91_cuda.compute_gate91_smem_bytes(),
        "nvfp4_sf_layout": sf_layout,
        "ptxas_verbose": ext_meta.get("ptxas_verbose"),
        "sass_audit": ext_meta.get("sass_audit"),
        "precheck": precheck,
        "kernel_rows": kernel_rows,
        "fullop_rows": fullop_rows,
        "wall_total_s": round(time.perf_counter() - t_run0, 2),
    }
    report["verdict"] = evaluate_gate91_verdict(report)
    _log(f"finished wall={report['wall_total_s']:.1f}s verdict={report['verdict']['status']}")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 91: Standalone SM120 Blackwell TriAttn Breakout Micro-Trial")
    p.add_argument("--stage", default="check", choices=("check", "kernel", "fullop", "all"))
    p.add_argument("--node", default="fuse3")
    p.add_argument("--card", default="pro6000-any")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES))
    p.add_argument("--orientations", default=",".join(DEFAULT_ORIENTATIONS))
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--stretch-sec", type=float, default=6.0)
    p.add_argument("--precheck-timeout", type=int, default=120)
    p.add_argument("--precheck-child", action="store_true")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.precheck_child:
        res = run_precheck_child(torch.device(args.device))
        print(json.dumps(res))
        return 0 if res.get("passed") else 1

    t0 = time.perf_counter()
    if args.dry_run:
        chk = run_stage_check()
        doc = {
            "gate": "gate91_sm120_triattn_breakout",
            "dry_run": True,
            "stage": args.stage,
            "node": args.node,
            "card": args.card,
            "cases": [c.strip() for c in args.cases.split(",") if c.strip()],
            "orientations": [o.strip() for o in args.orientations.split(",") if o.strip()],
            "arms": [a.strip() for a in args.arms.split(",") if a.strip()],
            "precheck_timeout": int(args.precheck_timeout),
            "check_passed": chk["passed"],
            "wall_s": round(time.perf_counter() - t0, 3),
        }
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0 if chk["passed"] else 1

    chk = run_stage_check()
    if args.stage == "check":
        doc = {
            "gate": "gate91_sm120_triattn_breakout",
            "stage": "check",
            "git_head": _git_head(),
            "wall_s": round(time.perf_counter() - t0, 3),
            **chk,
        }
        if args.out is not None:
            _write_json_atomic(args.out, doc)
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0 if chk["passed"] else 1

    if not chk["passed"]:
        raise RuntimeError(f"Gate 91 CPU self-check failed before CUDA stage: {json.dumps(chk, indent=2)}")

    cuda_doc = run_stage_cuda(args)
    doc = {"check": chk, **cuda_doc}
    if args.out is not None:
        _write_json_atomic(args.out, doc)
    print(json.dumps(doc["verdict"], indent=2, sort_keys=True))
    return 0 if doc["verdict"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
