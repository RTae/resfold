"""Gate 86 (Decision 40a): Level-4 Blackwell SM120 Hardware Benchmark for Polymer NVFP4 TriMul & Probe C TriAttn.

Standalone SM120 operation benchmark strictly outside ``src/`` validating real Blackwell hardware speedups,
peak VRAM, determinism (5x bit-identical), and float32 accuracy on real ``AF3`` pair activations & weights
(``4k_10fd``, optional ``2k_30gd``), strictly following ``operation-trial-before-e2e-benchmark`` and
``gpu-ab-kernel-timing``:

  Part A (``--ops trimul``): Native Blackwell SM120 ``cuBLASLt`` ``VEC16_UE4M3`` NVFP4 Polymer ``TriMul``
    - ``bf16_shipping``: shipping ``src.kernels.triangle_multiplication`` (``backend="cute", contraction="cublas"``).
    - ``nvfp4_raw_gate72``: Gate 72 pure-bulk raw NVFP4 ceiling reference (fast, high UE4M3 underflow error).
    - ``polymer_nvfp4_w16_46``: exact ``L + B(W=16) + 4/6 NVFP4`` (fused Triton 1-pass ``(r,c)`` reduction,
      1-pass ``far_amax+s+u`` reduction, 1-pass ``Four Over Six`` nibble pack + direct ``128x4`` cuBLASLt scale
      swizzle, native SM120 cuBLASLt batched NVFP4 GEMM, and fused Triton Tensor-Core ``W=16`` banded correction
      + exact ``O(N^2)`` rank-5 FP32 epilogue). Reports sub-stage millisecond breakdown.

  Part B (``--ops triattn``): SM120 CuTe DSL FP8 ``TriAttn`` + Probe C Pair-Bias Contact-Sparsity Tile Skip
    - ``bf16_cute``: shipping ``src.ops.triangle.triangle_attention(..., backend="cute")``.
    - ``fp8_cute_g81b``: Gate 81B fused 1-pass Triton ``LN-QKVG-to-FP8`` + CuTe ``_FlashFwdFp8Kernel``.
    - ``fp8_cute_probe_c_skip``: compact CSR active K-tile double-buffered CuTe FP8 kernel skipping provably
      dead far-field pair-bias K-tiles (exact Cauchy-Schwarz + shared 2D pair-bias upper bound
      ``ub < m_diag_lb - delta_cut``, ``delta_cut = 16.0`` base-2 -> guaranteed ``< 1.5e-5`` weight).
    - Also audits exact dead-tile fractions across ``delta_cut in {12.0, 16.0, 20.0}`` on real block-0 (and
      optional deeper Pairformer block activations captured from a real BF16 trunk pass).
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
import socket  # noqa: E402
import statistics  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84  # noqa: E402
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.kernels import gate72_nvfp4_trimul_trial as gate72  # noqa: E402
from benchmarks.kernels import gate75_diagtile_triattn_trial as gate75  # noqa: E402
from benchmarks.kernels import gate78_fp8_cute_triattn_trial as gate78  # noqa: E402
from benchmarks.kernels import gate81b_fp8_triattn_fused_trial as gate81b  # noqa: E402
from benchmarks.kernels._gate72_cublaslt_nvfp4 import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
    TorchScaledMMDispatcher,
    dequantize_nvfp4_packed_torch,
    encode_e2m1_codes,
    load_gate72_cublaslt_extension,
    nvfp4_scale_shape,
    pack_e2m1_nibbles,
    round_up,
    swizzle_nvfp4_scales,
    verify_cublaslt_batched_per_channel_scales,
    verify_nvfp4_nonuniform_scales,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from src.kernels import constants  # noqa: E402
from src.kernels._cute_common import (  # noqa: E402
    ceil_div,
    check_cute_device,
    dtype_code,
    is_cute_dsl_available,
    launch_compiled,
    make_aligned_smem_struct,
    raw_cuda_stream,
)
from src.kernels.flash_attention import reference_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
    triangle_multiplication,
)
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.ops.triangle import TriangleAttentionBands, triangle_attention  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU macOS without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

GIB = float(2**30)
E2M1_ALT_MAX = 4.0
DEFAULT_BAND_W = 16
POLYMER_BAND_STRIDE = 40  # >= 2*16+1=33, 16-byte aligned in bf16 (80 B/row, ~0.66 MB/channel at 8k)
POLYMER_BAND_PAD = 64  # power-of-2 tl.arange span covering 0..2*16
DEFAULT_DELTA_CUTS: tuple[float, ...] = (12.0, 16.0, 20.0)
_COMPILED_PROBE_C_FP8: dict[tuple[Any, ...], Any] = {}


def _log(msg: str) -> None:
    print(f"[gate86-l4] {msg}", flush=True)


def _ratio(num: float, den: float) -> float | None:
    if den <= 0.0 or not (math.isfinite(num) and math.isfinite(den)):
        return None
    return round(float(num / den), 4)


# ------------------------------------------------------------------ Exact Accuracy & Timing Helpers


def accuracy_metrics_f64(
    cand: torch.Tensor,
    ref: torch.Tensor,
    mask2d: torch.Tensor | None = None,
    *,
    chunk_rows: int = 256,
) -> dict[str, float]:
    """Compute exact float64 ``rel_rmse``, ``max_abs``, and ``cosine_sim`` chunked along dim 0 (OOM-free at 4k+)."""
    c_det = cand.detach()
    r_det = ref.detach()
    n0 = int(c_det.shape[0]) if c_det.ndim >= 1 else 0
    if n0 == 0 or c_det.numel() == 0:
        return {"rel_rmse": 0.0, "max_abs": 0.0, "cosine_sim": 1.0}

    m_dev = mask2d.to(device=c_det.device, dtype=torch.bool) if mask2d is not None else None
    step = max(1, int(chunk_rows))
    ref_sq = 0.0
    diff_sq = 0.0
    cand_sq = 0.0
    dot = 0.0
    max_abs = 0.0
    for i0 in range(0, n0, step):
        i1 = min(i0 + step, n0)
        cf = c_det[i0:i1].to(torch.float64)
        rf = r_det[i0:i1].to(torch.float64)
        if m_dev is not None:
            mc = m_dev[i0:i1]
            if mc.ndim == 2 and cf.ndim == 3:
                cf = cf[mc]
                rf = rf[mc]
            elif mc.ndim == cf.ndim:
                cf = cf[mc]
                rf = rf[mc]
        if cf.numel() == 0:
            continue
        diff = cf - rf
        ref_sq += float((rf * rf).sum().item())
        cand_sq += float((cf * cf).sum().item())
        diff_sq += float((diff * diff).sum().item())
        dot += float((cf * rf).sum().item())
        c_max = float(diff.abs().max().item())
        if c_max > max_abs:
            max_abs = c_max
    ref_norm = math.sqrt(ref_sq)
    diff_norm = math.sqrt(diff_sq)
    cand_norm = math.sqrt(cand_sq)
    rel_rmse = diff_norm / max(ref_norm, 1e-12)
    cos = dot / max(cand_norm * ref_norm, 1e-12)
    return {
        "rel_rmse": round(rel_rmse, 6),
        "max_abs": round(max_abs, 6),
        "cosine_sim": round(min(max(cos, -1.0), 1.0), 7),
    }


def summarize_timings_ms(vals: Sequence[float]) -> dict[str, Any]:
    """Report median, drop-first median, min, max, spread %, and repeat count."""
    xs = [float(v) for v in vals]
    if not xs:
        raise ValueError("summarize_timings_ms requires at least one measurement")
    med = statistics.median(xs)
    drop1_med = statistics.median(xs[1:]) if len(xs) >= 2 else med
    spread_pct = ((max(xs) - min(xs)) / max(med, 1e-9)) * 100.0
    return {
        "median_ms": round(med, 4),
        "drop_first_median_ms": round(drop1_med, 4),
        "min_ms": round(min(xs), 4),
        "max_ms": round(max(xs), 4),
        "spread_pct": round(spread_pct, 3),
        "repeats": len(xs),
        "samples_ms": [round(v, 4) for v in xs],
    }


def _check_det_5x(
    fn: Callable[[], torch.Tensor],
    device: torch.device,
    *,
    before_call: Callable[[], None] | None = None,
) -> bool:
    """Run ``fn()`` 5 times on CUDA and require exact bit-identity across all 5 runs (CPU offload for >5 GiB)."""
    if before_call is not None:
        before_call()
    ref0 = fn().detach()
    torch.cuda.synchronize(device)
    offload = ref0.nbytes > (5 * 1024**3)
    ref = ref0.cpu() if offload else ref0.clone()
    del ref0
    for _ in range(4):
        if before_call is not None:
            before_call()
        cur0 = fn().detach()
        torch.cuda.synchronize(device)
        cur = cur0.cpu() if offload else cur0
        del cur0
        if not torch.equal(ref, cur):
            return False
        del cur
    return True


@torch.no_grad()
def reference_trimul_fp32_subset(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool = True,
    max_rows: int = 256,
    band_cols: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact float32 ``TriMul`` reference on ``<= max_rows`` sampled rows ``row_idx`` (OOM-free at 8k+)."""
    n, _, c = (int(s) for s in act.shape)
    dev = act.device
    if n <= max_rows:
        row_idx = torch.arange(n, device=dev, dtype=torch.long)
    else:
        half = max_rows // 2
        r_mid = max(half, n // 2 - half // 2)
        row_idx = torch.cat(
            [
                torch.arange(0, half, device=dev, dtype=torch.long),
                torch.arange(r_mid, min(r_mid + (max_rows - half), n), device=dev, dtype=torch.long),
            ]
        )
    s_rows = int(row_idx.numel())
    ln_s = w.ln_scale.to(device=dev, dtype=torch.float32)
    ln_o = w.ln_offset.to(device=dev, dtype=torch.float32)
    cen_s = w.center_scale.to(device=dev, dtype=torch.float32)
    cen_o = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out_f = w.w_output.to(device=dev, dtype=torch.float32)
    w_gate_f = w.w_gating.to(device=dev, dtype=torch.float32)
    glu_a = torch.stack([w.w_gate[:, 0::2], w.w_projection[:, 0::2]], dim=1).to(device=dev, dtype=torch.float32)
    glu_b = torch.stack([w.w_gate[:, 1::2], w.w_projection[:, 1::2]], dim=1).to(device=dev, dtype=torch.float32)

    x_rows = layer_norm(act[row_idx].float(), ln_s, ln_o, fast_variance=fast_variance)
    out_cij = torch.empty((c, s_rows, n), device=dev, dtype=torch.float32)
    if outgoing:
        m_rows = pair_mask[row_idx].float()
        a_sub = gated_linear_unit(x_rows, glu_a, "sigmoid").permute(2, 0, 1) * m_rows[None]
        for j0 in range(0, n, band_cols):
            j1 = min(j0 + band_cols, n)
            x_b = layer_norm(act[j0:j1].float(), ln_s, ln_o, fast_variance=fast_variance)
            m_b = pair_mask[j0:j1].float()
            b_band = gated_linear_unit(x_b, glu_b, "sigmoid").permute(2, 0, 1) * m_b[None]
            out_cij[:, :, j0:j1] = torch.bmm(a_sub, b_band.transpose(1, 2))
            del x_b, m_b, b_band
        del a_sub, m_rows
    else:
        x_cols_i = layer_norm(act[:, row_idx].float(), ln_s, ln_o, fast_variance=fast_variance)
        m_cols_i = pair_mask[:, row_idx].float()
        b_sub = (
            (gated_linear_unit(x_cols_i, glu_b, "sigmoid").permute(2, 0, 1) * m_cols_i[None])
            .transpose(1, 2)
            .contiguous()
        )
        del x_cols_i, m_cols_i
        for j0 in range(0, n, band_cols):
            j1 = min(j0 + band_cols, n)
            x_c = layer_norm(act[:, j0:j1].float(), ln_s, ln_o, fast_variance=fast_variance)
            m_c = pair_mask[:, j0:j1].float()
            a_band = gated_linear_unit(x_c, glu_a, "sigmoid").permute(2, 0, 1) * m_c[None]
            out_cij[:, :, j0:j1] = torch.bmm(b_sub, a_band)
            del x_c, m_c, a_band
        del b_sub

    out_ln = layer_norm(out_cij.movedim(0, -1), cen_s, cen_o, fast_variance=fast_variance)
    upd = linear(out_ln, w_out_f) * torch.sigmoid(linear(x_rows, w_gate_f))
    return upd.contiguous(), row_idx


def time_steady_stretch_cuda(
    fn: Callable[[], torch.Tensor],
    *,
    warmup: int,
    repeats: int,
    device: torch.device,
    before_call: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Warm up and time a single kernel in a steady stretch with SM clock/power and peak VRAM."""
    for _ in range(warmup):
        if before_call is not None:
            before_call()
        out = fn()
        del out
    torch.cuda.synchronize(device)

    gc.collect()
    torch.cuda.empty_cache()
    if before_call is not None:
        before_call()
        torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    out_mem = fn()
    torch.cuda.synchronize(device)
    peak_alloc_gib = float(torch.cuda.max_memory_allocated(device)) / GIB
    peak_resv_gib = float(torch.cuda.max_memory_reserved(device)) / GIB
    del out_mem

    bus_id = _active_pci_bus_id(device)
    tel_before = _query_gpu_telemetry(bus_id)
    times_ms: list[float] = []
    for _ in range(repeats):
        if before_call is not None:
            before_call()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        ev0.record()
        out = fn()
        ev1.record()
        torch.cuda.synchronize(device)
        times_ms.append(float(ev0.elapsed_time(ev1)))
        del out
    tel_after = _query_gpu_telemetry(bus_id)
    stats = summarize_timings_ms(times_ms)
    mem = {
        "peak_allocated_gib": round(peak_alloc_gib, 4),
        "peak_reserved_gib": round(peak_resv_gib, 4),
    }
    telemetry = {"before": tel_before, "after": tel_after}
    return stats, telemetry, mem


# ------------------------------------------------------------------ Part A: Polymer NVFP4 TriMul (Torch Ref)


def polymer_compute_rc_and_stats_torch(
    x_cnn: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int,
    c_other: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Exact PyTorch reference for 1-pass ``(r, c)``, ``far_amax``, ``s``, and optional ``u``."""
    cc, n, _ = x_cnn.shape
    xf = x_cnn.to(torch.float32)
    valid2d = m1d[:, None] & m1d[None, :]
    _, far_mask = gate84._band_and_far_masks(n, m1d, band_w)
    xf = torch.where(valid2d, xf, 0.0)

    row_cnt_far = far_mask.sum(dim=-1).to(torch.float32)
    col_cnt_far = far_mask.sum(dim=-2).to(torch.float32)
    use_far_row = row_cnt_far > 0
    use_far_col = col_cnt_far > 0

    far_x = torch.where(far_mask, xf, 0.0)
    row_sum_far = far_x.sum(dim=-1)
    col_sum_far = far_x.sum(dim=-2)

    row_num = torch.where(use_far_row, row_sum_far, xf.sum(dim=-1))
    row_den = torch.where(use_far_row, row_cnt_far, valid2d.sum(dim=-1).to(torch.float32).clamp(min=1.0))
    r = torch.where(m1d, row_num / row_den, 0.0)

    # Exact algebraic shortcut for column mean of x1 = x - r[:, None]:
    # sum_{i: far(i,k)} (x[i,k] - r[i]) == col_sum_far[k] - sum_{i: far(i,k)} r[i].
    far_f = far_mask.to(torch.float32)
    r_far_col_sum = r @ far_f  # [Cc, N]
    val_f = valid2d.to(torch.float32)
    r_val_col_sum = r @ val_f
    col_num = torch.where(use_far_col, col_sum_far - r_far_col_sum, xf.sum(dim=-2) - r_val_col_sum)
    col_den = torch.where(use_far_col, col_cnt_far, valid2d.sum(dim=-2).to(torch.float32).clamp(min=1.0))
    c = torch.where(m1d, col_num / col_den, 0.0)

    e = torch.where(valid2d, xf - r.unsqueeze(-1) - c.unsqueeze(-2), 0.0)
    far_r = torch.where(far_mask, e, 0.0)
    far_amax = far_r.abs().amax(dim=(-2, -1))
    s_vec = e.sum(dim=-1)
    out: dict[str, torch.Tensor] = {
        "r": r.contiguous(),
        "c": c.contiguous(),
        "far_amax": far_amax.contiguous(),
        "s": s_vec.contiguous(),
    }
    if c_other is not None:
        mc_other = (m1d.to(torch.float32) * c_other).sum(dim=-1)
        out["u"] = (torch.einsum("cik,ck->ci", e, c_other) + mc_other.unsqueeze(-1) * r).contiguous()
    return out


def polymer_pack_swizzle_46_torch(
    x_cnn: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    g_scale: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for Polymer ``L + B(W) + 4/6 NVFP4`` -> cuBLASLt packed ``(q_u8, s_swiz_u8)``."""
    cc, n, _ = x_cnn.shape
    k_pad = round_up(n, 32)
    n_pad, kb_pad = nvfp4_scale_shape(n, k_pad)
    _, far_mask = gate84._band_and_far_masks(n, m1d, band_w)

    xf = x_cnn.to(torch.float32)
    e = xf - r.unsqueeze(-1) - c.unsqueeze(-2)
    far_r = torch.where(far_mask, e, 0.0)

    far_pad = torch.zeros((cc, n_pad, k_pad), device=x_cnn.device, dtype=torch.float32)
    far_pad[:, :n, :n] = far_r
    grp = far_pad.unflatten(-1, (k_pad // 16, 16))  # [C, n_pad, k_pad//16, 16]
    b_max = grp.abs().amax(dim=-1)  # [C, n_pad, kb]
    gs = g_scale.to(device=x_cnn.device, dtype=torch.float32).view(cc, 1, 1)
    alpha_pos = gs > 0.0
    safe_gs = torch.where(alpha_pos, gs, torch.ones_like(gs))

    # Candidate 6 (max = 6.0)
    s6_raw = torch.where(alpha_pos, b_max / (E2M1_MAX * safe_gs), torch.zeros_like(b_max))
    s6_fp8 = s6_raw.clamp(0.0, E4M3_MAX).to(torch.float8_e4m3fn)
    s6_f32 = s6_fp8.to(torch.float32)
    eff6 = gs * s6_f32
    safe_eff6 = torch.where(eff6 > 0.0, eff6, torch.ones_like(eff6))
    c6 = torch.where((eff6 > 0.0).unsqueeze(-1), encode_e2m1_codes(grp / safe_eff6.unsqueeze(-1)), torch.zeros_like(grp, dtype=torch.uint8))
    dq6 = dequantize_nvfp4_packed_torch(pack_e2m1_nibbles(c6.reshape(cc, n_pad, k_pad)), swizzle_nvfp4_scales(s6_fp8.view(torch.uint8)), g_scale, n_pad, k_pad).unflatten(-1, (k_pad // 16, 16))

    # Candidate 4 (max = 4.0)
    s4_raw = torch.where(alpha_pos, b_max / (E2M1_ALT_MAX * safe_gs), torch.zeros_like(b_max))
    s4_fp8 = s4_raw.clamp(0.0, E4M3_MAX).to(torch.float8_e4m3fn)
    s4_f32 = s4_fp8.to(torch.float32)
    eff4 = gs * s4_f32
    safe_eff4 = torch.where(eff4 > 0.0, eff4, torch.ones_like(eff4))
    c4 = torch.where((eff4 > 0.0).unsqueeze(-1), encode_e2m1_codes(grp / safe_eff4.unsqueeze(-1)), torch.zeros_like(grp, dtype=torch.uint8))
    dq4 = dequantize_nvfp4_packed_torch(pack_e2m1_nibbles(c4.reshape(cc, n_pad, k_pad)), swizzle_nvfp4_scales(s4_fp8.view(torch.uint8)), g_scale, n_pad, k_pad).unflatten(-1, (k_pad // 16, 16))

    mse6 = (grp - dq6).pow(2).sum(dim=-1)
    mse4 = (grp - dq4).pow(2).sum(dim=-1)
    pick4 = mse4 < mse6

    codes = torch.where(pick4.unsqueeze(-1), c4, c6).reshape(cc, n_pad, k_pad)
    s_chosen = torch.where(pick4, s4_fp8.view(torch.uint8), s6_fp8.view(torch.uint8))
    # Zero blocks get exact 0x00 scale and 0x00 nibbles.
    nz_blk = b_max > 0.0
    s_chosen = torch.where(nz_blk, s_chosen, torch.zeros_like(s_chosen))
    codes = torch.where(nz_blk.unsqueeze(-1).expand_as(grp).reshape(cc, n_pad, k_pad), codes, torch.zeros_like(codes))

    q_u8 = pack_e2m1_nibbles(codes)
    s_swiz_u8 = swizzle_nvfp4_scales(s_chosen)
    assert s_swiz_u8.shape == (cc, n_pad, kb_pad)
    return q_u8.contiguous(), s_swiz_u8.contiguous()


def polymer_band_epilogue_torch(
    o_far_pad: torch.Tensor,
    a_cnn: torch.Tensor,
    b_cnn: torch.Tensor,
    r_a: torch.Tensor,
    c_a: torch.Tensor,
    r_b: torch.Tensor,
    c_b: torch.Tensor,
    s_a: torch.Tensor,
    s_b: torch.Tensor,
    u_a: torch.Tensor,
    v_b: torch.Tensor,
    g_ab: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int,
) -> torch.Tensor:
    """Exact PyTorch reference for ``g_ab * O_far + D_A E_B^T + A_far D_B^T + Rank5_Epilogue`` -> ``[C, N, N]``."""
    cc, n, _ = a_cnn.shape
    m_f = m1d.to(torch.float32)
    m_count = float(m_f.sum().item())
    valid2d = m1d[:, None] & m1d[None, :]
    band_mask, far_mask = gate84._band_and_far_masks(n, m1d, band_w)

    ea = torch.where(valid2d, a_cnn.to(torch.float32) - r_a.unsqueeze(-1) - c_a.unsqueeze(-2), 0.0)
    eb = torch.where(valid2d, b_cnn.to(torch.float32) - r_b.unsqueeze(-1) - c_b.unsqueeze(-2), 0.0)
    da = torch.where(band_mask, ea, 0.0).to(torch.bfloat16).to(torch.float32)
    db = torch.where(band_mask, eb, 0.0).to(torch.bfloat16).to(torch.float32)
    af = torch.where(far_mask, ea, 0.0).to(torch.bfloat16).to(torch.float32)
    eb_bf = eb.to(torch.bfloat16).to(torch.float32)

    out = o_far_pad[:, :n, :n].to(torch.float32) * g_ab.view(cc, 1, 1)
    out = out + torch.bmm(da, eb_bf.transpose(-1, -2)) + torch.bmm(af, db.transpose(-1, -2))

    gamma = (c_a * c_b).sum(dim=-1)
    epilogue = (
        m_count * (r_a.unsqueeze(-1) * r_b.unsqueeze(-2))
        + s_a.unsqueeze(-1) * r_b.unsqueeze(-2)
        + r_a.unsqueeze(-1) * s_b.unsqueeze(-2)
        + u_a.unsqueeze(-1) * m_f.view(1, 1, -1)
        + m_f.view(1, -1, 1) * v_b.unsqueeze(-2)
        + gamma.view(cc, 1, 1) * (m_f.view(1, -1, 1) * m_f.view(1, 1, -1))
    )
    out = torch.where(valid2d, out + epilogue, 0.0)
    return out.to(torch.bfloat16).contiguous()


def polymer_extract_band_torch(
    x_cnn: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int = DEFAULT_BAND_W,
    band_stride: int = POLYMER_BAND_STRIDE,
) -> torch.Tensor:
    """Extract compact exact BF16 diagonal band (``[C, N]`` for ``band_w==0``, ``[C, N, band_stride]`` for ``band_w>0``)."""
    cc, n, _ = x_cnn.shape
    dev = x_cnn.device
    if int(band_w) == 0:
        diag = torch.diagonal(x_cnn.to(torch.float32), dim1=-2, dim2=-1)
        d_val = torch.where(m1d.unsqueeze(0), diag - r - c, 0.0)
        return d_val.to(torch.bfloat16).contiguous()
    if int(band_w) < 0:
        raise ValueError(f"band_w must be >= 0 for band extraction, got {band_w}")
    span = 2 * int(band_w) + 1
    if band_stride < span:
        raise ValueError(f"band_stride {band_stride} < 2*band_w+1 ({span})")
    d_out = torch.zeros((cc, n, band_stride), device=dev, dtype=torch.bfloat16)
    i_idx = torch.arange(n, device=dev, dtype=torch.long)[:, None]
    offs = torch.arange(span, device=dev, dtype=torch.long)[None, :]
    k_idx = i_idx - int(band_w) + offs
    in_bounds = (k_idx >= 0) & (k_idx < n)
    k_safe = k_idx.clamp(0, max(n - 1, 0))
    valid = in_bounds & m1d[i_idx] & m1d[k_safe]
    xf = x_cnn.to(torch.float32)
    x_gather = torch.gather(xf, dim=2, index=k_safe.unsqueeze(0).expand(cc, n, span))
    c_gather = c[:, k_safe]  # [C, N, span]
    d_val = torch.where(valid.unsqueeze(0), x_gather - r.unsqueeze(-1) - c_gather, 0.0)
    d_out[:, :, :span] = d_val.to(torch.bfloat16)
    return d_out


def polymer_band_epilogue_q_torch(
    o_far_pad: torch.Tensor,
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q: torch.Tensor,
    b_s: torch.Tensor,
    d_a: torch.Tensor | None,
    d_b: torch.Tensor | None,
    r_a: torch.Tensor,
    c_a: torch.Tensor,
    r_b: torch.Tensor,
    c_b: torch.Tensor,
    s_a: torch.Tensor,
    s_b: torch.Tensor,
    u_a: torch.Tensor,
    v_b: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    g_ab: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int = DEFAULT_BAND_W,
) -> torch.Tensor:
    """Exact PyTorch reference for Gate 86 Stage 4 (``band_w in (-1, 0, 16)``)."""
    cc, n = (int(r_a.shape[0]), int(r_a.shape[1]))
    n_pad = int(a_q.shape[1])
    k_pad = int(a_q.shape[2]) * 2
    dev = r_a.device
    m_f = m1d.to(device=dev, dtype=torch.float32)
    m_count = float(m_f.sum().item())
    valid2d = m1d[:, None] & m1d[None, :]

    out = o_far_pad[:, :n, :n].to(torch.float32) * g_ab.view(cc, 1, 1)
    bw = int(band_w)
    if bw == 0:
        assert d_a is not None and d_b is not None
        af_q = dequantize_nvfp4_packed_torch(a_q, a_s, g_a, n_pad, k_pad)[:, :n, :n]
        bf_q = dequantize_nvfp4_packed_torch(b_q, b_s, g_b, n_pad, k_pad)[:, :n, :n]
        da_f = d_a.to(torch.float32)
        db_f = d_b.to(torch.float32)
        out = out + da_f.unsqueeze(-1) * bf_q.transpose(-1, -2) + af_q * db_f.unsqueeze(-2)
        diag = torch.arange(n, device=dev)
        out[:, diag, diag] = out[:, diag, diag] + da_f * db_f
    elif bw > 0:
        assert d_a is not None and d_b is not None
        da_dense = torch.zeros((cc, n, n), device=dev, dtype=torch.bfloat16)
        db_dense = torch.zeros((cc, n, n), device=dev, dtype=torch.bfloat16)
        span = 2 * bw + 1
        i_idx = torch.arange(n, device=dev, dtype=torch.long)[:, None]
        offs = torch.arange(span, device=dev, dtype=torch.long)[None, :]
        k_idx = i_idx - bw + offs
        in_b = (k_idx >= 0) & (k_idx < n)
        ri, ki = torch.broadcast_tensors(i_idx, k_idx)
        ri_v = ri[in_b]
        ki_v = ki[in_b]
        off_v = (ki_v - ri_v + bw).long()
        da_dense[:, ri_v, ki_v] = d_a[:, ri_v, off_v]
        db_dense[:, ri_v, ki_v] = d_b[:, ri_v, off_v]

        af_q = dequantize_nvfp4_packed_torch(a_q, a_s, g_a, n_pad, k_pad)[:, :n, :n].to(torch.bfloat16).to(torch.float32)
        bf_q = dequantize_nvfp4_packed_torch(b_q, b_s, g_b, n_pad, k_pad)[:, :n, :n].to(torch.bfloat16).to(torch.float32)
        da_f = da_dense.to(torch.float32)
        db_f = db_dense.to(torch.float32)
        out = out + torch.bmm(da_f, (bf_q + db_f).transpose(-1, -2)) + torch.bmm(af_q, db_f.transpose(-1, -2))

    gamma = (c_a * c_b).sum(dim=-1)
    epilogue = (
        m_count * (r_a.unsqueeze(-1) * r_b.unsqueeze(-2))
        + s_a.unsqueeze(-1) * r_b.unsqueeze(-2)
        + r_a.unsqueeze(-1) * s_b.unsqueeze(-2)
        + u_a.unsqueeze(-1) * m_f.view(1, 1, -1)
        + m_f.view(1, -1, 1) * v_b.unsqueeze(-2)
        + gamma.view(cc, 1, 1) * (m_f.view(1, -1, 1) * m_f.view(1, 1, -1))
    )
    out = torch.where(valid2d, out + epilogue, 0.0)
    return out.to(torch.bfloat16).contiguous()


def _polymer_rc_from_partials_torch(
    row_far: torch.Tensor,
    row_val: torch.Tensor,
    col_far: torch.Tensor,
    col_val: torch.Tensor,
    row_fmax: torch.Tensor,
    row_fmin: torch.Tensor,
    m1d: torch.Tensor,
    *,
    band_w: int,
    row_cnt_far: torch.Tensor | None = None,
    col_cnt_far: torch.Tensor | None = None,
    row_cnt_val: torch.Tensor | None = None,
    col_cnt_val: torch.Tensor | None = None,
    m_count: float | None = None,
    band_lo: torch.Tensor | None = None,
    band_hi: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(CN) deterministic recovery of ``(r, c, s, far_amax_ub)`` from 1-pass row/col partials."""
    cc, n = row_far.shape
    dev = row_far.device
    m_f = m1d.to(device=dev, dtype=torch.float32)
    if m_count is None:
        m_count = float(m_f.sum().item())
    if band_lo is None or band_hi is None:
        idx = torch.arange(n, device=dev, dtype=torch.long)
        if int(band_w) < 0:
            band_lo = idx
            band_hi = idx
        else:
            band_lo = (idx - int(band_w)).clamp(min=0)
            band_hi = (idx + int(band_w) + 1).clamp(max=n)
    if row_cnt_far is None or col_cnt_far is None or row_cnt_val is None or col_cnt_val is None:
        m_pref = torch.zeros((n + 1,), device=dev, dtype=torch.float32)
        m_pref[1:] = torch.cumsum(m_f, dim=0)
        band_cnt = (m_pref[band_hi] - m_pref[band_lo]) * m_f
        cnt_far = (m_count - band_cnt) * m_f
        cnt_val = torch.full((n,), max(m_count, 1.0), device=dev, dtype=torch.float32)
        row_cnt_far = col_cnt_far = cnt_far
        row_cnt_val = col_cnt_val = cnt_val

    use_fr = row_cnt_far > 0
    use_fc = col_cnt_far > 0
    r = torch.where(m1d, torch.where(use_fr, row_far, row_val) / torch.where(use_fr, row_cnt_far, row_cnt_val), 0.0)

    # Exact O(CN) 1D prefix-sum window replacing [C, N] @ [N, N] FP32 matmuls.
    r_pref = torch.zeros((cc, n + 1), device=dev, dtype=torch.float32)
    r_pref[:, 1:] = torch.cumsum(r, dim=-1)
    r_total = r_pref[:, n : n + 1]
    r_band_col = r_pref[:, band_hi] - r_pref[:, band_lo]
    r_far_col = (r_total - r_band_col) * m_f.unsqueeze(0)
    r_val_col = r_total * m_f.unsqueeze(0)
    c = torch.where(
        m1d,
        torch.where(use_fc, col_far - r_far_col, col_val - r_val_col) / torch.where(use_fc, col_cnt_far, col_cnt_val),
        0.0,
    )

    c_sum = c.sum(dim=-1, keepdim=True)
    s_vec = torch.where(m1d, row_val - m_count * r - c_sum, 0.0)

    has_far_row = m1d & use_fr
    row_fmax_safe = torch.where(has_far_row, row_fmax, r)
    row_fmin_safe = torch.where(has_far_row, row_fmin, r)
    r_span = torch.maximum((row_fmax_safe - r).abs(), (row_fmin_safe - r).abs())
    has_any_far = has_far_row.any()
    c_absmax = c.abs().amax(dim=-1)
    far_amax_ub = torch.where(has_any_far, r_span.amax(dim=-1) + c_absmax, torch.zeros_like(c_absmax))
    return r.contiguous(), c.contiguous(), s_vec.contiguous(), far_amax_ub.contiguous()


# ------------------------------------------------------------------ Part A: Fused Triton Kernels (CUDA)

if _HAS_TRITON:
    _LAYER_NORM_EPS = tl.constexpr(constants.LAYER_NORM_EPS)

    @triton.jit
    def _t_quant_e2m1_mag(ax):
        """Fused E2M1 magnitude quantize + dequantize in one 7-threshold chain (exact parity with encode+decode)."""
        code = tl.zeros_like(ax).to(tl.int32) + 6
        val = tl.zeros_like(ax).to(tl.float32) + 4.0
        gt5 = ax > 5.0
        code = tl.where(gt5, 7, code)
        val = tl.where(gt5, 6.0, val)
        lt35 = ax < 3.5
        code = tl.where(lt35, 5, code)
        val = tl.where(lt35, 3.0, val)
        le25 = ax <= 2.5
        code = tl.where(le25, 4, code)
        val = tl.where(le25, 2.0, val)
        lt175 = ax < 1.75
        code = tl.where(lt175, 3, code)
        val = tl.where(lt175, 1.5, val)
        le125 = ax <= 1.25
        code = tl.where(le125, 2, code)
        val = tl.where(le125, 1.0, val)
        lt075 = ax < 0.75
        code = tl.where(lt075, 1, code)
        val = tl.where(lt075, 0.5, val)
        le025 = ax <= 0.25
        code = tl.where(le025, 0, code)
        val = tl.where(le025, 0.0, val)
        return code.to(tl.uint8), val

    @triton.jit
    def _t_decode_e2m1_f32(nib_u32):
        """Branchless IEEE-754 bitwise decode of 4-bit FP4 E2M1 nibble (uint32 in 0..15) -> float32."""
        u32_0 = tl.full((), 0, tl.uint32)
        u32_base = tl.full((), 0x3F000000, tl.uint32)
        mag = (nib_u32 & 7).to(tl.uint32)
        sign_bits = ((nib_u32 & 8).to(tl.uint32)) << 28
        bits = tl.where(mag >= 2, (mag << 22) + u32_base, tl.where(mag == 1, u32_base, u32_0))
        return (bits | sign_bits).to(tl.float32, bitcast=True)

    @triton.jit
    def _polymer_rc_partials_kernel(
        X_ptr,
        M1D_ptr,
        ROW_FAR_PART_ptr,
        ROW_VAL_PART_ptr,
        ROW_FMAX_PART_ptr,
        ROW_FMIN_PART_ptr,
        COL_FAR_PART_ptr,
        COL_VAL_PART_ptr,
        N,
        N_KB,
        N_IB,
        BAND_W: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        STEPS_M: tl.constexpr,
    ):
        """Deterministic 0-atomic 1-pass partial reductions (C outermost, streaming eviction)."""
        kb = tl.program_id(0).to(tl.int64)
        ib = tl.program_id(1).to(tl.int64)
        c = tl.program_id(2).to(tl.int64)
        n64 = tl.full((), N, tl.int64)
        nkb64 = tl.full((), N_KB, tl.int64)
        nib64 = tl.full((), N_IB, tl.int64)

        k_offs = kb * BN + tl.arange(0, BN).to(tl.int64)
        k_in = k_offs < n64
        mk = (tl.load(M1D_ptr + k_offs, mask=k_in, other=0) != 0) & k_in

        c_far = tl.zeros((BN,), dtype=tl.float32)
        c_val = tl.zeros((BN,), dtype=tl.float32)

        x_c_base = c * n64 * n64
        r_part_base = (c * nkb64 + kb) * n64
        neg_big = tl.full((BM, BN), -3.0e38, dtype=tl.float32)
        pos_big = tl.full((BM, BN), 3.0e38, dtype=tl.float32)

        for step in range(STEPS_M):
            i_offs = (ib * STEPS_M + step) * BM + tl.arange(0, BM).to(tl.int64)
            i_in = i_offs < n64
            mi = (tl.load(M1D_ptr + i_offs, mask=i_in, other=0) != 0) & i_in
            valid = mi[:, None] & mk[None, :]
            dist = tl.abs(i_offs[:, None] - k_offs[None, :])
            is_far = valid & (dist > BAND_W)

            xv = tl.load(
                X_ptr + x_c_base + i_offs[:, None] * n64 + k_offs[None, :],
                mask=i_in[:, None] & k_in[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            xv = tl.where(valid, xv, 0.0)
            xf = tl.where(is_far, xv, 0.0)

            r_far = tl.sum(xf, axis=1)
            r_fmax = tl.max(tl.where(is_far, xv, neg_big), axis=1)
            r_fmin = tl.min(tl.where(is_far, xv, pos_big), axis=1)

            tl.store(ROW_FAR_PART_ptr + r_part_base + i_offs, r_far, mask=i_in, eviction_policy="evict_first")
            tl.store(ROW_FMAX_PART_ptr + r_part_base + i_offs, r_fmax, mask=i_in, eviction_policy="evict_first")
            tl.store(ROW_FMIN_PART_ptr + r_part_base + i_offs, r_fmin, mask=i_in, eviction_policy="evict_first")
            c_far += tl.sum(xf, axis=0)
            if BAND_W >= 0:
                r_val = tl.sum(xv, axis=1)
                tl.store(ROW_VAL_PART_ptr + r_part_base + i_offs, r_val, mask=i_in, eviction_policy="evict_first")
                c_val += tl.sum(xv, axis=0)

        c_part_base = (c * nib64 + ib) * n64
        tl.store(COL_FAR_PART_ptr + c_part_base + k_offs, c_far, mask=k_in, eviction_policy="evict_first")
        if BAND_W >= 0:
            tl.store(COL_VAL_PART_ptr + c_part_base + k_offs, c_val, mask=k_in, eviction_policy="evict_first")

    @triton.jit
    def _polymer_pack_swizzle_46_u_kernel(
        X_ptr,
        R_ptr,
        C_ptr,
        C_OTHER_ptr,
        G_SCALE_ptr,
        M1D_ptr,
        Q_OUT_ptr,
        S_SWIZ_ptr,
        U_RAW_ptr,
        D_OUT_ptr,
        N,
        N_PAD,
        K_PAD,
        KB_PAD,
        BAND_W: tl.constexpr,
        BAND_STRIDE: tl.constexpr,
        BAND_PAD: tl.constexpr,
        BLOCK_KB: tl.constexpr,
    ):
        """1-CTA-per-row fused 4/6 NVFP4 pack + 128x4 swizzle + exact u_raw + compact BF16 diagonal band D."""
        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), N, tl.int64)
        np64 = tl.full((), N_PAD, tl.int64)
        kp64 = tl.full((), K_PAD, tl.int64)
        kbp64 = tl.full((), KB_PAD, tl.int64)

        n_cb = kbp64 // 4
        offs8 = tl.arange(0, 8).to(tl.int64)
        row_ok = r < n64
        mi = tl.load(M1D_ptr + r, mask=row_ok, other=0) != 0
        row_valid = row_ok & mi

        row_base = (c * n64 + r) * n64
        c_base = c * n64
        rv = tl.load(R_ptr + c_base + r, mask=row_ok, other=0.0).to(tl.float32)

        g_scale = tl.load(G_SCALE_ptr + c).to(tl.float32)
        gs_v = tl.full((BLOCK_KB,), 1.0, tl.float32) * g_scale
        gs_pos = gs_v > 0.0
        safe_gs = tl.where(gs_pos, gs_v, 1.0)
        ones_blk = tl.full((BLOCK_KB,), 1.0, tl.float32)
        inv_6gs = tl.where(gs_pos, tl.div_rn(ones_blk, tl.full((BLOCK_KB,), 6.0, tl.float32) * safe_gs), 0.0)
        inv_4gs = tl.where(gs_pos, tl.div_rn(ones_blk, tl.full((BLOCK_KB,), 4.0, tl.float32) * safe_gs), 0.0)

        q_stride_r = kp64 // 2
        q_row_base = c * np64 * q_stride_r + r * q_stride_r
        s_c_base = c * np64 * kbp64
        tile_r = r // 128
        r_in = r % 128
        r_swiz_const = (r_in % 32) * 16 + (r_in // 32) * 4

        u_acc = tl.full((), 0.0, tl.float32)
        for kb0 in range(0, KB_PAD, BLOCK_KB):
            kb_offs = kb0 + tl.arange(0, BLOCK_KB).to(tl.int64)
            kb_valid = kb_offs < kbp64
            ke = kb_offs[:, None] * 16 + offs8[None, :] * 2
            ko = ke + 1

            mke = (tl.load(M1D_ptr + ke, mask=(ke < n64), other=0) != 0) & (ke < n64)
            mko = (tl.load(M1D_ptr + ko, mask=(ko < n64), other=0) != 0) & (ko < n64)
            ve = row_valid & mke
            vo = row_valid & mko
            fe = ve & (tl.abs(r - ke) > BAND_W)
            fo = vo & (tl.abs(r - ko) > BAND_W)

            xe_raw = tl.load(X_ptr + row_base + ke, mask=ve, other=0.0, eviction_policy="evict_first").to(tl.float32)
            xo_raw = tl.load(X_ptr + row_base + ko, mask=vo, other=0.0, eviction_policy="evict_first").to(tl.float32)
            co_e = tl.load(C_OTHER_ptr + c_base + ke, mask=ve, other=0.0, eviction_policy="evict_last").to(tl.float32)
            co_o = tl.load(C_OTHER_ptr + c_base + ko, mask=vo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            u_acc += tl.sum(tl.sum(xe_raw * co_e + xo_raw * co_o, axis=1), axis=0)

            ce_vec = tl.load(C_ptr + c_base + ke, mask=fe, other=0.0, eviction_policy="evict_last").to(tl.float32)
            co_vec = tl.load(C_ptr + c_base + ko, mask=fo, other=0.0, eviction_policy="evict_last").to(tl.float32)
            xe = tl.where(fe, xe_raw - rv - ce_vec, 0.0)
            xo = tl.where(fo, xo_raw - rv - co_vec, 0.0)

            axe = tl.abs(xe)
            axo = tl.abs(xo)
            sign_e = tl.where(xe < 0.0, 8, 0).to(tl.uint8)
            sign_o = tl.where(xo < 0.0, 8, 0).to(tl.uint8)
            amax = tl.maximum(tl.max(axe, axis=1), tl.max(axo, axis=1))
            nz_blk = row_valid & ((kb_offs * 16) < n64) & (amax > 0.0) & gs_pos

            # Candidate 6 (max = 6.0): fused 1-pass quant+dequant on magnitude.
            s6_raw = tl.where(nz_blk, amax * inv_6gs, 0.0)
            s6_fp8 = tl.minimum(tl.maximum(s6_raw, 0.0), 448.0).to(tl.float8e4nv)
            eff6 = gs_v * s6_fp8.to(tl.float32)
            pos6 = eff6 > 0.0
            inv_eff6 = tl.where(pos6, tl.div_rn(ones_blk, tl.where(pos6, eff6, 1.0)), 0.0)
            ce6_m, ve6 = _t_quant_e2m1_mag(axe * inv_eff6[:, None])
            co6_m, vo6 = _t_quant_e2m1_mag(axo * inv_eff6[:, None])
            de6 = axe - tl.where(pos6[:, None], ve6 * eff6[:, None], 0.0)
            do6 = axo - tl.where(pos6[:, None], vo6 * eff6[:, None], 0.0)
            mse6 = tl.sum(de6 * de6 + do6 * do6, axis=1)

            # Candidate 4 (max = 4.0): fused 1-pass quant+dequant on magnitude.
            s4_raw = tl.where(nz_blk, amax * inv_4gs, 0.0)
            s4_fp8 = tl.minimum(tl.maximum(s4_raw, 0.0), 448.0).to(tl.float8e4nv)
            eff4 = gs_v * s4_fp8.to(tl.float32)
            pos4 = eff4 > 0.0
            inv_eff4 = tl.where(pos4, tl.div_rn(ones_blk, tl.where(pos4, eff4, 1.0)), 0.0)
            ce4_m, ve4 = _t_quant_e2m1_mag(axe * inv_eff4[:, None])
            co4_m, vo4 = _t_quant_e2m1_mag(axo * inv_eff4[:, None])
            de4 = axe - tl.where(pos4[:, None], ve4 * eff4[:, None], 0.0)
            do4 = axo - tl.where(pos4[:, None], vo4 * eff4[:, None], 0.0)
            mse4 = tl.sum(de4 * de4 + do4 * do4, axis=1)

            pick4 = mse4 < mse6
            ce = tl.where(
                pick4[:, None],
                tl.where(pos4[:, None], ce4_m | sign_e, 0),
                tl.where(pos6[:, None], ce6_m | sign_e, 0),
            ).to(tl.uint8)
            co = tl.where(
                pick4[:, None],
                tl.where(pos4[:, None], co4_m | sign_o, 0),
                tl.where(pos6[:, None], co6_m | sign_o, 0),
            ).to(tl.uint8)
            s_clean = tl.where(nz_blk, tl.where(pick4, s4_fp8.to(tl.float32), s6_fp8.to(tl.float32)), 0.0).to(tl.float8e4nv)
            packed = tl.where(nz_blk[:, None], (ce | (co << 4)).to(tl.uint8), tl.zeros([BLOCK_KB, 8], dtype=tl.uint8))

            q_mask = (r < np64) & ((kb_offs[:, None] * 16) < kp64)
            tl.store(
                Q_OUT_ptr + q_row_base + kb_offs[:, None] * 8 + offs8[None, :],
                packed,
                mask=q_mask,
                eviction_policy="evict_first",
            )

            tile_c = kb_offs // 4
            swiz_off = (tile_r * n_cb + tile_c) * 512 + r_swiz_const + (kb_offs % 4)
            tl.store(S_SWIZ_ptr + s_c_base + swiz_off, s_clean, mask=(r < np64) & kb_valid, eviction_policy="evict_first")

        tl.store(U_RAW_ptr + c_base + r, tl.where(row_valid, u_acc, 0.0), mask=row_ok)

        # Extract compact exact BF16 diagonal band D (1D [C, N] for W=0, 3D [C, N, BAND_STRIDE] for W>0).
        if BAND_W == 0:
            x_d = tl.load(X_ptr + row_base + r, mask=row_valid, other=0.0).to(tl.float32)
            c_d = tl.load(C_ptr + c_base + r, mask=row_valid, other=0.0).to(tl.float32)
            tl.store(D_OUT_ptr + c_base + r, tl.where(row_valid, x_d - rv - c_d, 0.0).to(tl.bfloat16), mask=row_ok)
        elif BAND_W > 0:
            d_offs = tl.arange(0, BAND_PAD).to(tl.int64)
            d_in = d_offs <= (2 * BAND_W)
            k_d = r - BAND_W + d_offs
            k_ok = row_valid & d_in & (k_d >= 0) & (k_d < n64)
            k_safe = tl.where(k_ok, k_d, 0)
            mk_d = (tl.load(M1D_ptr + k_safe, mask=k_ok, other=0) != 0) & k_ok
            x_d = tl.load(X_ptr + row_base + k_safe, mask=mk_d, other=0.0).to(tl.float32)
            c_d = tl.load(C_ptr + c_base + k_safe, mask=mk_d, other=0.0).to(tl.float32)
            d_val = tl.where(mk_d, x_d - rv - c_d, 0.0).to(tl.bfloat16)
            tl.store(
                D_OUT_ptr + (c * n64 + r) * BAND_STRIDE + d_offs,
                d_val,
                mask=row_ok & d_in,
                eviction_policy="evict_last",
            )

    @triton.jit
    def _polymer_band_w16_epilogue_kernel(
        OFAR_ptr,
        AQ_ptr,
        AS_ptr,
        BQ_ptr,
        BS_ptr,
        DA_ptr,
        DB_ptr,
        RA_ptr,
        RB_ptr,
        SA_ptr,
        SB_ptr,
        UA_ptr,
        VB_ptr,
        GA_ptr,
        GB_ptr,
        GAB_ptr,
        GAMMA_ptr,
        M1D_ptr,
        OUT_ptr,
        N,
        N_PAD,
        K_PAD,
        KB_PAD,
        OUT_S0,
        OUT_S1,
        M_COUNT,
        BAND_W: tl.constexpr,
        BAND_STRIDE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        K_STEPS: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused SM120 Stage-4: L2-resident compact D_A/D_B + on-the-fly 4-bit Q(A_far)/Q(B_far) + rank-5 FP32."""
        pid = tl.program_id(0)
        c = tl.program_id(1).to(tl.int64)
        num_ib = tl.cdiv(N, BM)
        num_jb = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_jb
        group_id = pid // num_pid_in_group
        first_ib = group_id * GROUP_M
        group_size_m = tl.minimum(num_ib - first_ib, GROUP_M)
        ib = first_ib + ((pid % num_pid_in_group) % group_size_m)
        jb = (pid % num_pid_in_group) // group_size_m
        i0 = ib * BM
        j0 = jb * BN
        i_offs = i0 + tl.arange(0, BM)
        j_offs = j0 + tl.arange(0, BN)
        i_in = i_offs < N
        j_in = j_offs < N
        i64 = i_offs.to(tl.int64)
        j64 = j_offs.to(tl.int64)

        mi_b = (tl.load(M1D_ptr + i64, mask=i_in, other=0) != 0) & i_in
        mj_b = (tl.load(M1D_ptr + j64, mask=j_in, other=0) != 0) & j_in
        mi_f = mi_b.to(tl.float32)
        mj_f = mj_b.to(tl.float32)
        valid_ij = mi_b[:, None] & mj_b[None, :]

        n64 = tl.full((), N, tl.int64)
        np64 = tl.full((), N_PAD, tl.int64)
        kp64 = tl.full((), K_PAD, tl.int64)
        kbp64 = tl.full((), KB_PAD, tl.int64)
        os0 = tl.full((), OUT_S0, tl.int64)
        os1 = tl.full((), OUT_S1, tl.int64)
        q_stride_r = kp64 // 2
        q_stride_r_i32 = K_PAD // 2
        q_c_base = c * np64 * q_stride_r
        s_c_base = c * np64 * kbp64
        n_cb = kbp64 // 4
        kb_max = K_PAD // 16
        c_vec_base = c * n64
        da_c_base = c * n64 * BAND_STRIDE
        db_c_base = c * n64 * BAND_STRIDE

        r_in_m = tl.arange(0, BM)
        r_swiz_m = ((r_in_m % 32) * 16 + (r_in_m // 32) * 4).to(tl.int64)
        r_in_n = tl.arange(0, BN)
        r_swiz_n = ((r_in_n % 32) * 16 + (r_in_n // 32) * 4).to(tl.int64)
        tile_r_i = ib.to(tl.int64)
        tile_r_j = jb.to(tl.int64)
        q_half_offs = tl.arange(0, BK // 2)
        is_lo_blk = q_half_offs[None, :] < 8

        ra = tl.load(RA_ptr + c_vec_base + i64, mask=i_in, other=0.0).to(tl.float32)
        rb = tl.load(RB_ptr + c_vec_base + j64, mask=j_in, other=0.0).to(tl.float32)
        sa = tl.load(SA_ptr + c_vec_base + i64, mask=i_in, other=0.0).to(tl.float32)
        sb = tl.load(SB_ptr + c_vec_base + j64, mask=j_in, other=0.0).to(tl.float32)
        ua = tl.load(UA_ptr + c_vec_base + i64, mask=i_in, other=0.0).to(tl.float32)
        vb = tl.load(VB_ptr + c_vec_base + j64, mask=j_in, other=0.0).to(tl.float32)
        ga = tl.load(GA_ptr + c).to(tl.float32)
        gb = tl.load(GB_ptr + c).to(tl.float32)
        gab = tl.load(GAB_ptr + c).to(tl.float32)
        gamma = tl.load(GAMMA_ptr + c).to(tl.float32)

        # 1. Far-field NVFP4 GEMM output * g_ab + exact rank-5 FP32 epilogue.
        ofar_ptrs = OFAR_ptr + c * np64 * np64 + i64[:, None] * np64 + j64[None, :]
        acc = tl.load(ofar_ptrs, mask=i_in[:, None] & j_in[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc = tl.where(valid_ij, acc * gab, 0.0)
        acc += (
            M_COUNT * (ra[:, None] * rb[None, :])
            + sa[:, None] * rb[None, :]
            + ra[:, None] * sb[None, :]
            + ua[:, None] * mj_f[None, :]
            + mi_f[:, None] * vb[None, :]
            + gamma * (mi_f[:, None] * mj_f[None, :])
        )

        # 2. Term 2: D_A @ (Q(B_far) + D_B)^T over k in [i0 - W, i0 + BM + W) (4-bit BQ + L2-resident D_A/D_B).
        near_diag = tl.abs(ib - jb) <= 1
        for ks in tl.static_range(K_STEPS):
            k0 = i0 - BAND_W + ks * BK
            k_t2 = k0 + tl.arange(0, BK)
            k_in = (k_t2 >= 0) & (k_t2 < N)
            off_a = k_t2[None, :] - i_offs[:, None] + BAND_W
            in_da = i_in[:, None] & k_in[None, :] & (off_a >= 0) & (off_a <= 2 * BAND_W)
            off_a_s = tl.where(in_da, off_a, 0).to(tl.int64)
            da = tl.load(
                DA_ptr + da_c_base + i64[:, None] * BAND_STRIDE + off_a_s,
                mask=in_da,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)

            kb0 = k0 // 16
            kb1 = kb0 + 1
            kb0_ok = (kb0 >= 0) & (kb0 < kb_max)
            kb1_ok = (kb1 >= 0) & (kb1 < kb_max)
            kb0_s = tl.where(kb0_ok, kb0, 0).to(tl.int64)
            kb1_s = tl.where(kb1_ok, kb1, 0).to(tl.int64)
            s0_off = (tile_r_j * n_cb + (kb0_s // 4)) * 512 + r_swiz_n + (kb0_s % 4)
            s1_off = (tile_r_j * n_cb + (kb1_s // 4)) * 512 + r_swiz_n + (kb1_s % 4)
            sb0 = tl.load(BS_ptr + s_c_base + s0_off, mask=j_in & kb0_ok, other=0.0, eviction_policy="evict_first").to(tl.float32) * gb
            sb1 = tl.load(BS_ptr + s_c_base + s1_off, mask=j_in & kb1_ok, other=0.0, eviction_policy="evict_first").to(tl.float32) * gb
            q_col = (k0 // 2) + q_half_offs
            q_ok = (q_col >= 0) & (q_col < q_stride_r_i32)
            q_col_s = tl.where(q_ok, q_col, 0).to(tl.int64)
            bq_u8 = tl.load(
                BQ_ptr + q_c_base + j64[:, None] * q_stride_r + q_col_s[None, :],
                mask=j_in[:, None] & q_ok[None, :],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.uint32)
            sc_b = tl.where(is_lo_blk, sb0[:, None], sb1[:, None])
            b_e = (_t_decode_e2m1_f32(bq_u8 & 0xF) * sc_b).to(tl.bfloat16)
            b_o = (_t_decode_e2m1_f32((bq_u8 >> 4) & 0xF) * sc_b).to(tl.bfloat16)
            b_tot = tl.interleave(b_e, b_o)

            if near_diag:
                off_b = k_t2[None, :] - j_offs[:, None] + BAND_W
                in_db = j_in[:, None] & k_in[None, :] & (off_b >= 0) & (off_b <= 2 * BAND_W)
                off_b_s = tl.where(in_db, off_b, 0).to(tl.int64)
                db_t2 = tl.load(
                    DB_ptr + db_c_base + j64[:, None] * BAND_STRIDE + off_b_s,
                    mask=in_db,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.bfloat16)
                b_tot = tl.where(in_db, db_t2, b_tot)

            acc = tl.dot(da, tl.trans(b_tot), acc)

        # 3. Term 3: Q(A_far) @ D_B^T over k in [j0 - W, j0 + BN + W) (Q(A_far) is already 0 on |i-k| <= W).
        for ks in tl.static_range(K_STEPS):
            k0 = j0 - BAND_W + ks * BK
            k_t3 = k0 + tl.arange(0, BK)
            k_in = (k_t3 >= 0) & (k_t3 < N)
            off_b = k_t3[None, :] - j_offs[:, None] + BAND_W
            in_db = j_in[:, None] & k_in[None, :] & (off_b >= 0) & (off_b <= 2 * BAND_W)
            off_b_s = tl.where(in_db, off_b, 0).to(tl.int64)
            db = tl.load(
                DB_ptr + db_c_base + j64[:, None] * BAND_STRIDE + off_b_s,
                mask=in_db,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)

            kb0 = k0 // 16
            kb1 = kb0 + 1
            kb0_ok = (kb0 >= 0) & (kb0 < kb_max)
            kb1_ok = (kb1 >= 0) & (kb1 < kb_max)
            kb0_s = tl.where(kb0_ok, kb0, 0).to(tl.int64)
            kb1_s = tl.where(kb1_ok, kb1, 0).to(tl.int64)
            s0_off = (tile_r_i * n_cb + (kb0_s // 4)) * 512 + r_swiz_m + (kb0_s % 4)
            s1_off = (tile_r_i * n_cb + (kb1_s // 4)) * 512 + r_swiz_m + (kb1_s % 4)
            sa0 = tl.load(AS_ptr + s_c_base + s0_off, mask=i_in & kb0_ok, other=0.0, eviction_policy="evict_first").to(tl.float32) * ga
            sa1 = tl.load(AS_ptr + s_c_base + s1_off, mask=i_in & kb1_ok, other=0.0, eviction_policy="evict_first").to(tl.float32) * ga
            q_col = (k0 // 2) + q_half_offs
            q_ok = (q_col >= 0) & (q_col < q_stride_r_i32)
            q_col_s = tl.where(q_ok, q_col, 0).to(tl.int64)
            aq_u8 = tl.load(
                AQ_ptr + q_c_base + i64[:, None] * q_stride_r + q_col_s[None, :],
                mask=i_in[:, None] & q_ok[None, :],
                other=0,
                eviction_policy="evict_first",
            ).to(tl.uint32)
            sc_a = tl.where(is_lo_blk, sa0[:, None], sa1[:, None])
            a_e = (_t_decode_e2m1_f32(aq_u8 & 0xF) * sc_a).to(tl.bfloat16)
            a_o = (_t_decode_e2m1_f32((aq_u8 >> 4) & 0xF) * sc_a).to(tl.bfloat16)
            af_q = tl.interleave(a_e, a_o)

            acc = tl.dot(af_q, tl.trans(db), acc)

        out_val = tl.where(valid_ij, acc, 0.0).to(tl.bfloat16)
        tl.store(
            OUT_ptr + c * os0 + i64[:, None] * os1 + j64[None, :],
            out_val,
            mask=i_in[:, None] & j_in[None, :],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _polymer_band_w0_epilogue_kernel(
        OFAR_ptr,
        AQ_ptr,
        AS_ptr,
        BQ_ptr,
        BS_ptr,
        DA_ptr,
        DB_ptr,
        RA_ptr,
        RB_ptr,
        SA_ptr,
        SB_ptr,
        UA_ptr,
        VB_ptr,
        GA_ptr,
        GB_ptr,
        GAB_ptr,
        GAMMA_ptr,
        M1D_ptr,
        OUT_ptr,
        N,
        N_PAD,
        K_PAD,
        KB_PAD,
        OUT_S0,
        OUT_S1,
        M_COUNT,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Coalesced 64x64 zero-dot Stage-4 for W=0 (exact self-pair diagonal i==k + j==k + rank-5 FP32)."""
        pid = tl.program_id(0)
        c = tl.program_id(1).to(tl.int64)
        num_ib = tl.cdiv(N, BM)
        num_jb = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_jb
        group_id = pid // num_pid_in_group
        first_ib = group_id * GROUP_M
        group_size_m = tl.minimum(num_ib - first_ib, GROUP_M)
        ib = first_ib + ((pid % num_pid_in_group) % group_size_m)
        jb = (pid % num_pid_in_group) // group_size_m
        i0 = ib * BM
        j0 = jb * BN
        i_offs = i0 + tl.arange(0, BM)
        j_offs = j0 + tl.arange(0, BN)
        i_in = i_offs < N
        j_in = j_offs < N
        i64 = i_offs.to(tl.int64)
        j64 = j_offs.to(tl.int64)

        mi_b = (tl.load(M1D_ptr + i64, mask=i_in, other=0) != 0) & i_in
        mj_b = (tl.load(M1D_ptr + j64, mask=j_in, other=0) != 0) & j_in
        mi_f = mi_b.to(tl.float32)
        mj_f = mj_b.to(tl.float32)
        valid_ij = mi_b[:, None] & mj_b[None, :]

        n64 = tl.full((), N, tl.int64)
        np64 = tl.full((), N_PAD, tl.int64)
        kp64 = tl.full((), K_PAD, tl.int64)
        kbp64 = tl.full((), KB_PAD, tl.int64)
        os0 = tl.full((), OUT_S0, tl.int64)
        os1 = tl.full((), OUT_S1, tl.int64)
        q_stride_r = kp64 // 2
        q_stride_r_i32 = K_PAD // 2
        q_c_base = c * np64 * q_stride_r
        s_c_base = c * np64 * kbp64
        n_cb = kbp64 // 4
        kb_max = K_PAD // 16
        c_vec_base = c * n64

        ra = tl.load(RA_ptr + c_vec_base + i64, mask=i_in, other=0.0).to(tl.float32)
        rb = tl.load(RB_ptr + c_vec_base + j64, mask=j_in, other=0.0).to(tl.float32)
        sa = tl.load(SA_ptr + c_vec_base + i64, mask=i_in, other=0.0).to(tl.float32)
        sb = tl.load(SB_ptr + c_vec_base + j64, mask=j_in, other=0.0).to(tl.float32)
        ua = tl.load(UA_ptr + c_vec_base + i64, mask=i_in, other=0.0).to(tl.float32)
        vb = tl.load(VB_ptr + c_vec_base + j64, mask=j_in, other=0.0).to(tl.float32)
        da_i = tl.load(DA_ptr + c_vec_base + i64, mask=i_in, other=0.0, eviction_policy="evict_last").to(tl.float32)
        db_j = tl.load(DB_ptr + c_vec_base + j64, mask=j_in, other=0.0, eviction_policy="evict_last").to(tl.float32)
        ga = tl.load(GA_ptr + c).to(tl.float32)
        gb = tl.load(GB_ptr + c).to(tl.float32)
        gab = tl.load(GAB_ptr + c).to(tl.float32)
        gamma = tl.load(GAMMA_ptr + c).to(tl.float32)

        ofar_ptrs = OFAR_ptr + c * np64 * np64 + i64[:, None] * np64 + j64[None, :]
        acc = tl.load(ofar_ptrs, mask=i_in[:, None] & j_in[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc = tl.where(valid_ij, acc * gab, 0.0)
        acc += (
            M_COUNT * (ra[:, None] * rb[None, :])
            + sa[:, None] * rb[None, :]
            + ra[:, None] * sb[None, :]
            + ua[:, None] * mj_f[None, :]
            + mi_f[:, None] * vb[None, :]
            + gamma * (mi_f[:, None] * mj_f[None, :])
        )

        # 64 cols = 4 NVFP4 blocks = 1 complete 128x4 swizzle tile_c -> single coalesced load per operand!
        kb4 = tl.arange(0, 4).to(tl.int64)
        kb4_i32 = tl.arange(0, 4)
        q32 = tl.arange(0, 32)
        r_in_i = (ib % 2) * 64 + tl.arange(0, BM)
        r_swiz_i = ((r_in_i % 32) * 16 + (r_in_i // 32) * 4).to(tl.int64)
        r_in_j = (jb % 2) * 64 + tl.arange(0, BN)
        r_swiz_j = ((r_in_j % 32) * 16 + (r_in_j // 32) * 4).to(tl.int64)
        tile_r_i = (ib // 2).to(tl.int64)
        tile_r_j = (jb // 2).to(tl.int64)
        tile_c_j = jb.to(tl.int64)
        tile_c_i = ib.to(tl.int64)

        # Term 3: Q(A_far)[c, i, j] * D_B[c, j]
        kb_a_ok = (jb * 4 + kb4_i32) < kb_max
        s_a_off = (tile_r_i * n_cb + tile_c_j) * 512 + r_swiz_i[:, None] + kb4[None, :]
        sa4 = tl.load(
            AS_ptr + s_c_base + s_a_off, mask=i_in[:, None] & kb_a_ok[None, :], other=0.0, eviction_policy="evict_first"
        ).to(tl.float32) * ga
        sc_a32 = tl.reshape(tl.broadcast_to(sa4[:, :, None], (BM, 4, 8)), (BM, 32))
        q_col_j = jb * 32 + q32
        q_ok_j = q_col_j < q_stride_r_i32
        aq_u8 = tl.load(
            AQ_ptr + q_c_base + i64[:, None] * q_stride_r + q_col_j[None, :].to(tl.int64),
            mask=i_in[:, None] & q_ok_j[None, :],
            other=0,
            eviction_policy="evict_first",
        ).to(tl.uint32)
        af_q = tl.interleave(_t_decode_e2m1_f32(aq_u8 & 0xF) * sc_a32, _t_decode_e2m1_f32((aq_u8 >> 4) & 0xF) * sc_a32)
        acc += af_q * db_j[None, :]

        # Term 2a: D_A[c, i] * Q(B_far)[c, j, i] (coalesced load of B[j, i] + in-register transpose!)
        kb_b_ok = (ib * 4 + kb4_i32) < kb_max
        s_b_off = (tile_r_j * n_cb + tile_c_i) * 512 + r_swiz_j[:, None] + kb4[None, :]
        sb4 = tl.load(
            BS_ptr + s_c_base + s_b_off, mask=j_in[:, None] & kb_b_ok[None, :], other=0.0, eviction_policy="evict_first"
        ).to(tl.float32) * gb
        sc_b32 = tl.reshape(tl.broadcast_to(sb4[:, :, None], (BN, 4, 8)), (BN, 32))
        q_col_i = ib * 32 + q32
        q_ok_i = q_col_i < q_stride_r_i32
        bq_u8 = tl.load(
            BQ_ptr + q_c_base + j64[:, None] * q_stride_r + q_col_i[None, :].to(tl.int64),
            mask=j_in[:, None] & q_ok_i[None, :],
            other=0,
            eviction_policy="evict_first",
        ).to(tl.uint32)
        bf_q = tl.interleave(_t_decode_e2m1_f32(bq_u8 & 0xF) * sc_b32, _t_decode_e2m1_f32((bq_u8 >> 4) & 0xF) * sc_b32)
        acc += da_i[:, None] * tl.trans(bf_q)

        # Term 2b: D_A[c, i] * D_B[c, i] on main diagonal i == j (ib == jb only).
        if ib == jb:
            acc += tl.where(i_offs[:, None] == j_offs[None, :], da_i[:, None] * db_j[None, :], 0.0)

        out_val = tl.where(valid_ij, acc, 0.0).to(tl.bfloat16)
        tl.store(
            OUT_ptr + c * os0 + i64[:, None] * os1 + j64[None, :],
            out_val,
            mask=i_in[:, None] & j_in[None, :],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _polymer_epilogue_rank5_stage5_kernel(
        OFAR_ptr,
        X_ptr,
        LN_SCALE,
        LN_OFFSET,
        CEN_SCALE,
        CEN_OFFSET,
        RA_ptr,
        RB_ptr,
        SA_ptr,
        SB_ptr,
        UA_ptr,
        VB_ptr,
        GAB_ptr,
        GAMMA_ptr,
        M1D_ptr,
        WOUT,
        WGATE,
        OUT_ptr,
        N,
        sdc,
        sdo,
        sxo,
        sxi,
        sxc,
        swo_i,
        swo_o,
        swg_i,
        swg_o,
        soo,
        soi,
        soc,
        M_COUNT,
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IEEE: tl.constexpr,
        HAS_RES: tl.constexpr,
        FAST_VAR: tl.constexpr,
    ):
        """Fused Stage 4+5 for W=-1 (L + 4/6): O_far*g_ab + rank-5 FP32 -> center_norm + out_proj + gate + res."""
        j = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        r = tl.program_id(1).to(tl.int64)
        j_ok = j < N
        j64 = j.to(tl.int64)
        n64 = tl.full((), N, tl.int64)
        x_off = r * sxo + j64 * sxi
        o_off = r * soo + j64 * soi
        cc = tl.arange(0, C)
        cc64 = cc.to(tl.int64)

        mi_b = tl.load(M1D_ptr + r) != 0
        mj_b = (tl.load(M1D_ptr + j64, mask=j_ok, other=0) != 0) & j_ok
        mi_f = tl.where(mi_b, 1.0, 0.0)
        mj_f = mj_b.to(tl.float32)
        valid_ij = mi_b & mj_b

        t = tl.load(
            OFAR_ptr + cc64[None, :] * sdc + r * sdo + j64[:, None],
            mask=j_ok[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        gab = tl.load(GAB_ptr + cc64).to(tl.float32)
        gamma = tl.load(GAMMA_ptr + cc64).to(tl.float32)
        ra = tl.load(RA_ptr + cc64 * n64 + r).to(tl.float32)
        sa = tl.load(SA_ptr + cc64 * n64 + r).to(tl.float32)
        ua = tl.load(UA_ptr + cc64 * n64 + r).to(tl.float32)
        rb = tl.load(
            RB_ptr + cc64[None, :] * n64 + j64[:, None], mask=j_ok[:, None], other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        sb = tl.load(
            SB_ptr + cc64[None, :] * n64 + j64[:, None], mask=j_ok[:, None], other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        vb = tl.load(
            VB_ptr + cc64[None, :] * n64 + j64[:, None], mask=j_ok[:, None], other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)

        t = tl.where(valid_ij[:, None], t * gab[None, :], 0.0)
        t = t + (
            M_COUNT * (ra[None, :] * rb)
            + sa[None, :] * rb
            + ra[None, :] * sb
            + ua[None, :] * mj_f[:, None]
            + mi_f * vb
            + gamma[None, :] * (mi_f * mj_f[:, None])
        )
        t = tl.where(valid_ij[:, None], t, 0.0)

        mean = tl.sum(t, 1) / C
        if FAST_VAR:
            var = tl.sum(t * t, 1) / C - mean * mean
        else:
            dev = t - mean[:, None]
            var = tl.sum(dev * dev, 1) / C
        t = (t - mean[:, None]) / tl.sqrt(tl.maximum(var, 0.0) + _LAYER_NORM_EPS)[:, None]
        t = t * tl.load(CEN_SCALE + cc).to(tl.float32)[None, :] + tl.load(CEN_OFFSET + cc).to(tl.float32)[None, :]
        t = t.to(WOUT.dtype.element_ty)

        xv = tl.load(X_ptr + x_off[:, None] + cc[None, :] * sxc, mask=j_ok[:, None], other=0.0).to(tl.float32)
        xm = tl.sum(xv, 1) / C
        if FAST_VAR:
            xvar = tl.sum(xv * xv, 1) / C - xm * xm
        else:
            xdev = xv - xm[:, None]
            xvar = tl.sum(xdev * xdev, 1) / C
        xn = (xv - xm[:, None]) / tl.sqrt(tl.maximum(xvar, 0.0) + _LAYER_NORM_EPS)[:, None]
        xn = (
            xn * tl.load(LN_SCALE + cc).to(tl.float32)[None, :] + tl.load(LN_OFFSET + cc).to(tl.float32)[None, :]
        ).to(WGATE.dtype.element_ty)

        for n0 in range(0, C, BLOCK_N):
            nn = n0 + tl.arange(0, BLOCK_N)
            wo = tl.load(WOUT + cc[:, None] * swo_i + nn[None, :] * swo_o)
            wg = tl.load(WGATE + cc[:, None] * swg_i + nn[None, :] * swg_o)
            if IEEE:
                proj = tl.dot(t, wo, input_precision="ieee")
                gate = tl.dot(xn, wg, input_precision="ieee")
            else:
                proj = tl.dot(t, wo)
                gate = tl.dot(xn, wg)
            proj = proj.to(OUT_ptr.dtype.element_ty).to(tl.float32)
            gate = gate.to(OUT_ptr.dtype.element_ty).to(tl.float32)
            y = (proj * tl.sigmoid(gate)).to(OUT_ptr.dtype.element_ty)
            if HAS_RES:
                res = tl.load(X_ptr + x_off[:, None] + nn[None, :] * sxc, mask=j_ok[:, None], other=0.0)
                y = (res.to(tl.float32) + y.to(tl.float32)).to(OUT_ptr.dtype.element_ty)
            tl.store(OUT_ptr + o_off[:, None] + nn[None, :] * soc, y, mask=j_ok[:, None])


def _polymer_rc_triton(
    x_cnn: torch.Tensor,
    m1d: torch.Tensor,
    m1d_u8: torch.Tensor,
    *,
    band_w: int,
    row_cnt_far: torch.Tensor,
    col_cnt_far: torch.Tensor,
    row_cnt_val: torch.Tensor,
    col_cnt_val: torch.Tensor,
    m_count: float,
    band_lo: torch.Tensor,
    band_hi: torch.Tensor,
    scratch: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic 0-atomic 1-pass Triton (r, c, s, far_amax_ub) with C outermost."""
    cc, n, _ = x_cnn.shape
    bm, bn, steps_m = 32, 256, 16
    n_kb = ceil_div(n, bn)
    n_ib = ceil_div(n, bm * steps_m)
    dev = x_cnn.device
    if scratch is not None:
        row_far_p = scratch["row_far_p"]
        row_val_p = scratch["row_val_p"]
        row_fmax_p = scratch["row_fmax_p"]
        row_fmin_p = scratch["row_fmin_p"]
        col_far_p = scratch["col_far_p"]
        col_val_p = scratch["col_val_p"]
    else:
        row_far_p = torch.empty((cc, n_kb, n), device=dev, dtype=torch.float32)
        row_val_p = torch.empty((cc, n_kb, n), device=dev, dtype=torch.float32)
        row_fmax_p = torch.empty((cc, n_kb, n), device=dev, dtype=torch.float32)
        row_fmin_p = torch.empty((cc, n_kb, n), device=dev, dtype=torch.float32)
        col_far_p = torch.empty((cc, n_ib, n), device=dev, dtype=torch.float32)
        col_val_p = torch.empty((cc, n_ib, n), device=dev, dtype=torch.float32)

    grid = (n_kb, n_ib, cc)
    _polymer_rc_partials_kernel[grid](
        x_cnn,
        m1d_u8,
        row_far_p,
        row_val_p,
        row_fmax_p,
        row_fmin_p,
        col_far_p,
        col_val_p,
        n,
        n_kb,
        n_ib,
        BAND_W=int(band_w),
        BM=bm,
        BN=bn,
        STEPS_M=steps_m,
        num_warps=8,
    )
    row_far = row_far_p.sum(dim=1)
    col_far = col_far_p.sum(dim=1)
    if int(band_w) < 0:
        row_val = row_far
        col_val = col_far
    else:
        row_val = row_val_p.sum(dim=1)
        col_val = col_val_p.sum(dim=1)
    row_fmax = row_fmax_p.amax(dim=1)
    row_fmin = row_fmin_p.amin(dim=1)
    return _polymer_rc_from_partials_torch(
        row_far,
        row_val,
        col_far,
        col_val,
        row_fmax,
        row_fmin,
        m1d,
        band_w=band_w,
        row_cnt_far=row_cnt_far,
        col_cnt_far=col_cnt_far,
        row_cnt_val=row_cnt_val,
        col_cnt_val=col_cnt_val,
        m_count=m_count,
        band_lo=band_lo,
        band_hi=band_hi,
    )


class PolymerNVFP4TriMulRunner:
    """Native Blackwell SM120 cuBLASLt NVFP4 Polymer ``TriMul`` supporting ``band_w in (-1, 0, 16)``."""

    def __init__(
        self,
        w: TriangleMultiplicationWeights,
        act_template: torch.Tensor,
        pair_mask: torch.Tensor,
        *,
        outgoing: bool,
        band_w: int = DEFAULT_BAND_W,
        fast_variance: bool = True,
        dispatch_mode: str = "nvfp4_cublaslt_batched",
        ext: Any | None = None,
        workspace: torch.Tensor | None = None,
    ) -> None:
        if int(band_w) not in (-1, 0, 16):
            raise ValueError(f"PolymerNVFP4TriMulRunner supports band_w in (-1, 0, 16), got {band_w}")
        self.w = w
        self.n = int(act_template.shape[0])
        self.c = int(act_template.shape[2])
        self.device = act_template.device
        self.outgoing = bool(outgoing)
        self.band_w = int(band_w)
        if self.band_w < 0 and not ((self.c & (self.c - 1)) == 0 and 16 <= self.c <= 128):
            raise ValueError(f"fused W=-1 Stage 4+5 requires power-of-2 C in [16, 128], got {self.c}")
        self.fast_variance = bool(fast_variance)
        self.dispatch_mode = dispatch_mode
        self.ext = ext
        self.workspace = workspace

        self.m1d = gate84._valid_1d_mask(pair_mask.to(device=self.device))
        self.m1d_u8 = self.m1d.to(torch.uint8).contiguous()
        m_f = self.m1d.to(torch.float32)
        self.m_count = float(m_f.sum().item())
        idx = torch.arange(self.n, device=self.device, dtype=torch.long)
        if self.band_w < 0:
            self.band_lo = idx
            self.band_hi = idx
        else:
            self.band_lo = (idx - self.band_w).clamp(min=0)
            self.band_hi = (idx + self.band_w + 1).clamp(max=self.n)
        m_pref = torch.zeros((self.n + 1,), device=self.device, dtype=torch.float32)
        m_pref[1:] = torch.cumsum(m_f, dim=0)
        band_cnt = (m_pref[self.band_hi] - m_pref[self.band_lo]) * m_f
        cnt_far = (self.m_count - band_cnt) * m_f
        cnt_val = torch.full((self.n,), max(self.m_count, 1.0), device=self.device, dtype=torch.float32)
        self.row_cnt_far = cnt_far
        self.col_cnt_far = cnt_far
        self.row_cnt_val = cnt_val
        self.col_cnt_val = cnt_val

        n_kb = ceil_div(self.n, 256)
        n_ib = ceil_div(self.n, 512)
        row_far_p = torch.empty((self.c, n_kb, self.n), device=self.device, dtype=torch.float32)
        col_far_p = torch.empty((self.c, n_ib, self.n), device=self.device, dtype=torch.float32)
        self._rc_scratch = {
            "row_far_p": row_far_p,
            "row_val_p": row_far_p if self.band_w < 0 else torch.empty((self.c, n_kb, self.n), device=self.device, dtype=torch.float32),
            "row_fmax_p": torch.empty((self.c, n_kb, self.n), device=self.device, dtype=torch.float32),
            "row_fmin_p": torch.empty((self.c, n_kb, self.n), device=self.device, dtype=torch.float32),
            "col_far_p": col_far_p,
            "col_val_p": col_far_p if self.band_w < 0 else torch.empty((self.c, n_ib, self.n), device=self.device, dtype=torch.float32),
        }
        self._u_raw_a = torch.empty((self.c, self.n), device=self.device, dtype=torch.float32)
        self._u_raw_b = torch.empty((self.c, self.n), device=self.device, dtype=torch.float32)

        self.stages = TriangleMultiplicationStages(
            w, act_template, contraction="cublas", fast_variance=fast_variance, backend="cute"
        )
        self._ln_scale_f = w.ln_scale.to(device=self.device, dtype=torch.float32).contiguous()
        self._ln_offset_f = w.ln_offset.to(device=self.device, dtype=torch.float32).contiguous()
        self._center_scale_f = w.center_scale.to(device=self.device, dtype=torch.float32).contiguous()
        self._center_offset_f = w.center_offset.to(device=self.device, dtype=torch.float32).contiguous()
        self._ones_c = torch.ones((self.c,), device=self.device, dtype=torch.float32)

        self.k_pad = round_up(self.n, 32)
        self.n_pad, self.kb_pad = nvfp4_scale_shape(self.n, self.k_pad)
        # Keep only small persistent buffers; allocate big a_q, b_q, o_far_pad per live window.
        self.a_s = torch.empty((self.c, self.n_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
        self.b_s = torch.empty((self.c, self.n_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
        if self.band_w < 0:
            self.d_a = torch.empty((1,), device=self.device, dtype=torch.bfloat16)
            self.d_b = torch.empty((1,), device=self.device, dtype=torch.bfloat16)
        elif self.band_w == 0:
            self.d_a = torch.empty((self.c, self.n), device=self.device, dtype=torch.bfloat16)
            self.d_b = torch.empty((self.c, self.n), device=self.device, dtype=torch.bfloat16)
        else:
            self.d_a = torch.empty((self.c, self.n, POLYMER_BAND_STRIDE), device=self.device, dtype=torch.bfloat16)
            self.d_b = torch.empty((self.c, self.n, POLYMER_BAND_STRIDE), device=self.device, dtype=torch.bfloat16)

        self._plan_id: int | None = None
        self._n_streams: int = 1
        self._torch_disp: TorchScaledMMDispatcher | None = None
        if self.device.type == "cuda":
            if self.dispatch_mode == "nvfp4_cublaslt_batched":
                assert self.ext is not None and self.workspace is not None
                self._plan_id = int(
                    self.ext.create_batched_plan(
                        self.c,
                        self.n_pad,
                        self.n_pad,
                        self.k_pad,
                        "bf16",
                        self.n_pad * self.k_pad,
                        self.n_pad * self.k_pad,
                        self.n_pad * self.n_pad,
                        self.b_s,
                        self.a_s,
                        int(self.workspace.nbytes),
                    )
                )
            elif self.dispatch_mode in ("nvfp4_cublaslt_cached_loop", "nvfp4_cublaslt_4stream"):
                assert self.ext is not None and self.workspace is not None
                self._n_streams = 4 if self.dispatch_mode == "nvfp4_cublaslt_4stream" else 1
                ws_per = int(self.workspace.nbytes) // self._n_streams
                self._plan_id = int(
                    self.ext.create_channel_plan(
                        self.n_pad, self.n_pad, self.k_pad, "bf16", self._n_streams, self.b_s[0], self.a_s[0], ws_per
                    )
                )
            elif self.dispatch_mode == "nvfp4_torch_scaled_mm_loop":
                self._torch_disp = TorchScaledMMDispatcher(
                    self.c, self.n_pad, self.n_pad, self.k_pad, self.device, graphed=False, use_out_kwarg=False
                )
            else:
                raise ValueError(f"unsupported dispatch_mode {self.dispatch_mode!r}")

    def close(self) -> None:
        if self._plan_id is not None and self.ext is not None and hasattr(self.ext, "destroy_plan"):
            self.ext.destroy_plan(self._plan_id)
        self._plan_id = None

    @torch.no_grad()
    def run(
        self,
        act: torch.Tensor,
        pair_mask: torch.Tensor,
        *,
        residual: bool = False,
        stage_ms_out: dict[str, float] | None = None,
    ) -> torch.Tensor:
        use_ev = stage_ms_out is not None and self.device.type == "cuda"

        def _mark() -> Any:
            if not use_ev:
                return None
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev

        e0 = _mark()
        mask_t = pair_mask.to(act.dtype)
        if self.outgoing:
            lhs = self.stages.operand_a(act, mask_t).view(self.c, self.n, self.n)
            rhs = self.stages.operand(act, mask_t).view(self.c, self.n, self.n)
        else:
            # Zero-copy transposed Stage 1: _trimul_cute.project reads transposed (stride(0), stride(1)) directly!
            act_t = act.transpose(0, 1)
            mask_tr = mask_t.transpose(0, 1)
            lhs = self.stages.operand(act_t, mask_tr).view(self.c, self.n, self.n)
            rhs = self.stages.operand_a(act_t, mask_tr).view(self.c, self.n, self.n)
        e1 = _mark()

        r_a, c_a, s_a, amax_a = _polymer_rc_triton(
            lhs,
            self.m1d,
            self.m1d_u8,
            band_w=self.band_w,
            row_cnt_far=self.row_cnt_far,
            col_cnt_far=self.col_cnt_far,
            row_cnt_val=self.row_cnt_val,
            col_cnt_val=self.col_cnt_val,
            m_count=self.m_count,
            band_lo=self.band_lo,
            band_hi=self.band_hi,
            scratch=self._rc_scratch,
        )
        r_b, c_b, s_b, amax_b = _polymer_rc_triton(
            rhs,
            self.m1d,
            self.m1d_u8,
            band_w=self.band_w,
            row_cnt_far=self.row_cnt_far,
            col_cnt_far=self.col_cnt_far,
            row_cnt_val=self.row_cnt_val,
            col_cnt_val=self.col_cnt_val,
            m_count=self.m_count,
            band_lo=self.band_lo,
            band_hi=self.band_hi,
            scratch=self._rc_scratch,
        )
        g_a = (amax_a / (E2M1_MAX * E4M3_MAX)).contiguous()
        g_b = (amax_b / (E2M1_MAX * E4M3_MAX)).contiguous()
        g_ab = (g_a * g_b).contiguous()
        gamma = (c_a * c_b).sum(dim=-1).contiguous()
        e1b = _mark()

        pack_grid = (self.n_pad, self.c)
        a_q = torch.empty((self.c, self.n_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
        _polymer_pack_swizzle_46_u_kernel[pack_grid](
            lhs,
            r_a,
            c_a,
            c_b,
            g_a,
            self.m1d_u8,
            a_q,
            self.a_s.view(torch.float8_e4m3fn),
            self._u_raw_a,
            self.d_a,
            self.n,
            self.n_pad,
            self.k_pad,
            self.kb_pad,
            BAND_W=self.band_w,
            BAND_STRIDE=POLYMER_BAND_STRIDE,
            BAND_PAD=POLYMER_BAND_PAD,
            BLOCK_KB=32,
            num_warps=4,
        )
        del lhs
        b_q = torch.empty((self.c, self.n_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
        _polymer_pack_swizzle_46_u_kernel[pack_grid](
            rhs,
            r_b,
            c_b,
            c_a,
            g_b,
            self.m1d_u8,
            b_q,
            self.b_s.view(torch.float8_e4m3fn),
            self._u_raw_b,
            self.d_b,
            self.n,
            self.n_pad,
            self.k_pad,
            self.kb_pad,
            BAND_W=self.band_w,
            BAND_STRIDE=POLYMER_BAND_STRIDE,
            BAND_PAD=POLYMER_BAND_PAD,
            BLOCK_KB=32,
            num_warps=4,
        )
        del rhs
        u_a = torch.where(self.m1d, self._u_raw_a - gamma.unsqueeze(-1), 0.0).contiguous()
        v_b = torch.where(self.m1d, self._u_raw_b - gamma.unsqueeze(-1), 0.0).contiguous()
        e2 = _mark()

        o_far_pad = torch.empty((self.c, self.n_pad, self.n_pad), device=self.device, dtype=torch.bfloat16)
        if self._plan_id is not None:
            assert self.ext is not None and self.workspace is not None
            if self.dispatch_mode == "nvfp4_cublaslt_batched":
                self.ext.run_batched_plan(
                    self._plan_id, b_q, a_q, self.b_s, self.a_s, o_far_pad, self.workspace
                )
            else:
                self.ext.run_channel_loop(
                    self._plan_id,
                    self.c,
                    b_q,
                    a_q,
                    self.b_s,
                    self.a_s,
                    o_far_pad,
                    self.workspace,
                    b_q[0].nbytes,
                    a_q[0].nbytes,
                    self.b_s[0].nbytes,
                    self.a_s[0].nbytes,
                    o_far_pad[0].nbytes,
                )
        else:
            assert self._torch_disp is not None
            self._torch_disp.run(a_q, b_q, self.a_s, self.b_s, o_far_pad)
        e3 = _mark()

        if self.band_w < 0:
            # W=-1 (L + 4/6): fuse rank-5 FP32 epilogue directly into Stage 5 -> 0 ms Stage 4 DRAM pass!
            del a_q, b_q
            e4 = _mark()
            dest = act if residual else torch.empty_like(act)
            block_m = constants.TRIMUL_EPILOGUE_BLOCK_M
            block_n = min(constants.TRIMUL_EPILOGUE_BLOCK_N, self.c)
            ieee = act.dtype == torch.float32
            num_stages = constants.FP32_NUM_STAGES if ieee else constants.HALF_NUM_STAGES
            grid5 = (ceil_div(self.n, block_m), self.n)
            _polymer_epilogue_rank5_stage5_kernel[grid5](
                o_far_pad,
                act,
                self._ln_scale_f,
                self._ln_offset_f,
                self._center_scale_f,
                self._center_offset_f,
                r_a,
                r_b,
                s_a,
                s_b,
                u_a,
                v_b,
                g_ab,
                gamma,
                self.m1d_u8,
                self.stages.w_out,
                self.stages.w_gating,
                dest,
                self.n,
                o_far_pad.stride(0),
                o_far_pad.stride(1),
                act.stride(0),
                act.stride(1),
                act.stride(2),
                self.stages.w_out.stride(0),
                self.stages.w_out.stride(1),
                self.stages.w_gating.stride(0),
                self.stages.w_gating.stride(1),
                dest.stride(0),
                dest.stride(1),
                dest.stride(2),
                self.m_count,
                C=self.c,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                IEEE=ieee,
                HAS_RES=bool(residual),
                FAST_VAR=bool(self.fast_variance),
                num_warps=constants.TRIMUL_NUM_WARPS,
                num_stages=num_stages,
            )
            del o_far_pad
            e5 = _mark()
        else:
            if self.band_w == 0:
                epi_grid = (ceil_div(self.n, 64) * ceil_div(self.n, 64), self.c)
                _polymer_band_w0_epilogue_kernel[epi_grid](
                    o_far_pad,
                    a_q,
                    self.a_s.view(torch.float8_e4m3fn),
                    b_q,
                    self.b_s.view(torch.float8_e4m3fn),
                    self.d_a,
                    self.d_b,
                    r_a,
                    r_b,
                    s_a,
                    s_b,
                    u_a,
                    v_b,
                    g_a,
                    g_b,
                    g_ab,
                    gamma,
                    self.m1d_u8,
                    o_far_pad,
                    self.n,
                    self.n_pad,
                    self.k_pad,
                    self.kb_pad,
                    self.n_pad * self.n_pad,
                    self.n_pad,
                    self.m_count,
                    BM=64,
                    BN=64,
                    GROUP_M=4,
                    num_warps=8,
                )
            else:
                # In-place Stage 4 into o_far_pad reading 4-bit a_q/b_q + L2-resident compact d_a/d_b.
                epi_grid = (ceil_div(self.n, 128) * ceil_div(self.n, 128), self.c)
                _polymer_band_w16_epilogue_kernel[epi_grid](
                    o_far_pad,
                    a_q,
                    self.a_s.view(torch.float8_e4m3fn),
                    b_q,
                    self.b_s.view(torch.float8_e4m3fn),
                    self.d_a,
                    self.d_b,
                    r_a,
                    r_b,
                    s_a,
                    s_b,
                    u_a,
                    v_b,
                    g_a,
                    g_b,
                    g_ab,
                    gamma,
                    self.m1d_u8,
                    o_far_pad,
                    self.n,
                    self.n_pad,
                    self.k_pad,
                    self.kb_pad,
                    self.n_pad * self.n_pad,
                    self.n_pad,
                    self.m_count,
                    BAND_W=self.band_w,
                    BAND_STRIDE=POLYMER_BAND_STRIDE,
                    BM=128,
                    BN=128,
                    BK=32,
                    K_STEPS=5,
                    GROUP_M=4,
                    num_warps=8,
                    num_stages=2,
                )
            del a_q, b_q
            e4 = _mark()

            dest = act if residual else torch.empty_like(act)
            if self.n == self.n_pad:
                self.stages._epilogue(o_far_pad, act, dest, residual)
            elif (self.c & (self.c - 1)) == 0 and 16 <= self.c <= 128:
                # Zero-copy strided Stage 5 directly from padded o_far_pad (eliminates .contiguous() copy at 8k!).
                gate72.epilogue_scaled_nvfp4_triton(
                    o_far_pad,
                    act,
                    self._ln_scale_f,
                    self._ln_offset_f,
                    self._center_scale_f,
                    self._center_offset_f,
                    self.stages.w_out,
                    self.stages.w_gating,
                    self._ones_c,
                    dest,
                    residual,
                    outgoing=True,
                    fast_variance=self.fast_variance,
                )
            else:
                band_epi = 512
                for r0 in range(0, self.n, band_epi):
                    rb = min(band_epi, self.n - r0)
                    cij_band = o_far_pad[:, r0 : r0 + rb, : self.n].contiguous()
                    self.stages._epilogue(cij_band, act[r0 : r0 + rb], dest[r0 : r0 + rb], residual)
                    del cij_band
            del o_far_pad
            e5 = _mark()

        if use_ev and stage_ms_out is not None:
            torch.cuda.synchronize(self.device)
            stage_ms_out["stage1_proj_ms"] = round(float(e0.elapsed_time(e1)), 4)
            stage_ms_out["stage2a_rc_ms"] = round(float(e1.elapsed_time(e1b)), 4)
            stage_ms_out["stage2b_pack_u_ms"] = round(float(e1b.elapsed_time(e2)), 4)
            stage_ms_out["stage2_rc_pack_ms"] = round(float(e1.elapsed_time(e2)), 4)
            stage_ms_out["stage3_nvfp4_gemm_ms"] = round(float(e2.elapsed_time(e3)), 4)
            stage_ms_out["stage4_band_epilogue_ms"] = round(float(e3.elapsed_time(e4)), 4)
            stage_ms_out["stage5_out_proj_ms"] = round(float(e4.elapsed_time(e5)), 4)
        return dest


# ------------------------------------------------------------------ Part B: Probe C Pair-Bias Contact Tile Skip


@torch.no_grad()
def precompute_pairbias_tile_stats_torch(
    bias_log2_hnn: torch.Tensor,
    *,
    bq: int = 128,
    bk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute per-tile ``bias_tmax [H, NQ, NK]`` and diagonal ``diag_bias [H, min(TQ, TK)]`` once per layer."""
    h, tq, tk = (int(s) for s in bias_log2_hnn.shape)
    nq = ceil_div(tq, bq)
    nk = ceil_div(tk, bk)
    dev = bias_log2_hnn.device
    b_pad = torch.full((h, nq * bq, nk * bk), float("-inf"), device=dev, dtype=torch.float32)
    b_pad[:, :tq, :tk] = bias_log2_hnn.to(torch.float32)
    bias_tmax = b_pad.view(h, nq, bq, nk, bk).amax(dim=(2, 4)).contiguous()
    n_diag = min(tq, tk)
    diag_bias = torch.diagonal(bias_log2_hnn[:, :n_diag, :n_diag].float(), dim1=-2, dim2=-1).contiguous()
    return bias_tmax, diag_bias


@torch.no_grad()
def build_pairbias_active_tiles_torch(
    q_bh: torch.Tensor,
    k_bh: torch.Tensor,
    bias_log2_hnn: torch.Tensor,
    key_mask_bn: torch.Tensor | None,
    *,
    bq: int = 128,
    bk: int = 64,
    rows: int = 2,
    delta_cut: float | None = 16.0,
    bias_tmax: torch.Tensor | None = None,
    diag_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build exact CTA-uniform compact CSR active K-tile lists ``(k_idx_i32, k_cnt_i32)`` via Cauchy-Schwarz + pair bias.

    Shapes:
      ``q_bh``: ``[B, H, TQ, D]``, ``k_bh``: ``[B, H, TK, D]``, ``bias_log2_hnn``: ``[H, TQ, TK]`` (prescaled by ``LOG2_E``).
      Returns:
        ``k_idx``: ``int32 [num_b, H, NQ, NK]`` (sorted diagonal-first; active entries packed in ``0..k_cnt-1``).
        ``k_cnt``: ``int32 [num_b, H, NQ]``.
    """
    b, h, tq, d = (int(s) for s in q_bh.shape)
    tk = int(k_bh.shape[2])
    nq = ceil_div(tq, bq)
    nk = ceil_div(tk, bk)
    num_b = ceil_div(b, rows)
    dev = q_bh.device

    # Diagonal-first base order per query tile qb: [NQ, NK].
    qb_idx = torch.arange(nq, device=dev, dtype=torch.int32)
    kb_idx = torch.arange(nk, device=dev, dtype=torch.int32)
    diag_kb = ((qb_idx * bq) // bk).clamp(max=max(nk - 1, 0))
    dist_kb = (kb_idx[None, :] - diag_kb[:, None]).abs()
    diag_order = torch.argsort(dist_kb, dim=-1, stable=True).to(torch.int32)  # [NQ, NK]

    if delta_cut is None or not math.isfinite(float(delta_cut)):
        k_idx = diag_order.view(1, 1, nq, nk).expand(num_b, h, nq, nk).contiguous()
        k_cnt = torch.full((num_b, h, nq), nk, device=dev, dtype=torch.int32)
        return k_idx, k_cnt, {"delta_cut": None, "active_frac": 1.0, "dead_frac": 0.0, "nq": nq, "nk": nk}

    scale_log2 = constants.LOG2_E / math.sqrt(float(d))
    pad_q = nq * bq - tq
    pad_k = nk * bk - tk

    if bias_tmax is None or diag_bias is None:
        bias_tmax, diag_bias = precompute_pairbias_tile_stats_torch(bias_log2_hnn, bq=bq, bk=bk)

    q_norm = q_bh.float().norm(dim=-1)  # [B, H, TQ]
    k_norm = k_bh.float().norm(dim=-1)  # [B, H, TK]
    if key_mask_bn is not None:
        km = key_mask_bn.to(device=dev, dtype=torch.bool)
        k_norm = torch.where(km[:, None, :], k_norm, torch.zeros_like(k_norm))
    if pad_q:
        q_norm = torch.nn.functional.pad(q_norm, (0, pad_q), value=0.0)
    if pad_k:
        k_norm = torch.nn.functional.pad(k_norm, (0, pad_k), value=0.0)
    q_tmax = q_norm.view(b, h, nq, bq).amax(dim=-1)  # [B, H, NQ]
    k_tmax = k_norm.view(b, h, nk, bk).amax(dim=-1)  # [B, H, NK]

    # Exact Cauchy-Schwarz upper bound on EVERY score in tile (b, h, qb, kb):
    ub = (q_tmax.unsqueeze(-1) * k_tmax.unsqueeze(-2)) * scale_log2 + bias_tmax.unsqueeze(0)  # [B, H, NQ, NK]

    # Exact guaranteed lower bound on each row's true max from the local diagonal score s(q, q):
    # For every valid query token q < min(tq, tk), s(q, q) = (q_vec . k_vec) * scale_log2 + bias[h, q, q] <= m_exact(q).
    n_diag = min(tq, tk)
    diag_dot = (q_bh[:, :, :n_diag, :].float() * k_bh[:, :, :n_diag, :].float()).sum(dim=-1) * scale_log2
    diag_score = diag_dot + diag_bias.unsqueeze(0)  # [B, H, n_diag]
    if key_mask_bn is not None:
        km_d = key_mask_bn[:, :n_diag].to(device=dev, dtype=torch.bool)
        q_valid_mask = km_d[:, None, :]  # [B, 1, n_diag]
    else:
        q_valid_mask = torch.ones((b, 1, n_diag), device=dev, dtype=torch.bool)
    if n_diag < nq * bq:
        diag_score = torch.nn.functional.pad(diag_score, (0, nq * bq - n_diag), value=float("inf"))
        q_valid_mask = torch.nn.functional.pad(q_valid_mask, (0, nq * bq - n_diag), value=False)
    # Minimum over valid q-rows inside each query tile qb -> exact lower bound for ALL valid rows in tile qb.
    diag_for_min = torch.where(q_valid_mask, diag_score, torch.full_like(diag_score, float("inf")))
    m_lb_tile = diag_for_min.view(b, h, nq, bq).amin(dim=-1)  # [B, H, NQ]
    m_lb_tile = torch.where(torch.isfinite(m_lb_tile), m_lb_tile, torch.full_like(m_lb_tile, float("-inf")))

    # A tile (b, h, qb, kb) is active iff ub >= m_lb_tile - delta_cut (always keeps the diagonal tile!).
    active_row = ub >= (m_lb_tile.unsqueeze(-1) - float(delta_cut))  # [B, H, NQ, NK]
    active_row.scatter_(-1, diag_kb.view(1, 1, nq, 1).expand(b, h, nq, 1).long(), True)

    # Reduce across R rows per CTA so the skip decision is 100% CTA-uniform.
    pad_b = num_b * rows - b
    if pad_b:
        active_row = torch.nn.functional.pad(active_row, (0, 0, 0, 0, 0, 0, 0, pad_b), value=False)
    active_cta = active_row.view(num_b, rows, h, nq, nk).any(dim=1)  # [num_b, H, NQ, NK]

    # Order along diagonal-first and compact active entries to the front of axis -1.
    ord_idx = diag_order.view(1, 1, nq, nk).expand(num_b, h, nq, nk)
    active_ord = torch.gather(active_cta, -1, ord_idx.long())  # [num_b, H, NQ, NK]
    # Stable sort puts True (0) before False (1).
    sort_key = (~active_ord).to(torch.int32)
    perm = torch.argsort(sort_key, dim=-1, stable=True)
    k_idx = torch.gather(ord_idx, -1, perm).to(torch.int32).contiguous()
    k_cnt = active_ord.sum(dim=-1).to(torch.int32).contiguous()
    active_frac = float(active_cta.float().mean().item())
    return k_idx, k_cnt, {
        "delta_cut": float(delta_cut),
        "active_frac": round(active_frac, 5),
        "dead_frac": round(1.0 - active_frac, 5),
        "nq": nq,
        "nk": nk,
    }


@torch.no_grad()
def attention_with_active_tiles_ref_torch(
    q_bh: torch.Tensor,
    k_bh: torch.Tensor,
    v_bh: torch.Tensor,
    bias_log2_hnn: torch.Tensor,
    key_mask_bn: torch.Tensor | None,
    k_idx: torch.Tensor,
    k_cnt: torch.Tensor,
    *,
    bq: int = 128,
    bk: int = 64,
    rows: int = 2,
) -> torch.Tensor:
    """Exact PyTorch reference for attention restricted to CTA active K-tile CSR list ``(k_idx, k_cnt)``."""
    b, h, tq, d = (int(s) for s in q_bh.shape)
    tk = int(k_bh.shape[2])
    nq = ceil_div(tq, bq)
    nk = ceil_div(tk, bk)
    dev = q_bh.device
    active_mask_cta = torch.zeros((int(k_idx.shape[0]), h, nq, nk), device=dev, dtype=torch.bool)
    pos = torch.arange(nk, device=dev, dtype=torch.int32).view(1, 1, 1, nk)
    in_cnt = pos < k_cnt.unsqueeze(-1)
    active_mask_cta.scatter_(-1, k_idx.long(), in_cnt)
    active_mask_b = active_mask_cta.repeat_interleave(rows, dim=0)[:b]  # [B, H, NQ, NK]
    token_mask = active_mask_b.repeat_interleave(bq, dim=2).repeat_interleave(bk, dim=3)[:, :, :tq, :tk]

    scale_log2 = constants.LOG2_E / math.sqrt(float(d))
    logits = torch.matmul(q_bh.float(), k_bh.float().transpose(-1, -2)) * scale_log2 + bias_log2_hnn.float().unsqueeze(0)
    if key_mask_bn is not None:
        km = key_mask_bn.to(device=dev, dtype=torch.bool)
        logits = logits.masked_fill(~km[:, None, None, :], float("-inf"))
    logits = logits.masked_fill(~token_mask, float("-inf"))
    m = logits.amax(dim=-1, keepdim=True)
    all_inf = ~torch.isfinite(m)
    p = torch.where(all_inf, torch.zeros_like(logits), torch.exp2(logits - torch.where(all_inf, torch.zeros_like(m), m)))
    l_sum = p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    out = torch.matmul(p / l_sum, v_bh.float())
    return torch.where(all_inf, torch.zeros_like(out), out).to(q_bh.dtype)


# ------------------------------------------------------------------ Part B: CuTe DSL SM120 Compact-Skip FP8 Kernel

_PROBE_C_ABI_FMT = "q" * 9 + "i" * 8 + "f" * 2 + "q" * 25 + "qqi" + "iiQ"  # 50 args matching __call__

if is_cute_dsl_available():
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cute_utils

    from src.kernels._cute_dsl_primitives import (
        cp_async_commit,
        cp_async_wait_group_0,
        div_rn_f32,
        i32_as_f32,
        ld_global_b32,
        ld_global_f32,
        ldmatrix_m8n8_x4_b16,
        pack_halfx2_f32,
        smem_ptr_u32,
        st_elem_f32,
        st_global_b32,
    )

    class _FlashFwdFp8TileSkipKernel(gate78._FlashFwdFp8Kernel):
        """Double-buffered SM120 CuTe FP8 FlashAttention iterating only active K-tiles from compact CSR list."""

        @cute.jit
        def __call__(
            self,
            q_ptr: cutlass.Int64,
            k_ptr: cutlass.Int64,
            v_ptr: cutlass.Int64,
            sq_scale_ptr: cutlass.Int64,
            sk_scale_ptr: cutlass.Int64,
            sv_scale_ptr: cutlass.Int64,
            bias_ptr: cutlass.Int64,
            mask_ptr: cutlass.Int64,
            out_ptr: cutlass.Int64,
            B: cutlass.Int32,
            H: cutlass.Int32,
            TQ: cutlass.Int32,
            TK: cutlass.Int32,
            D: cutlass.Int32,
            NUM_B: cutlass.Int32,
            NQ: cutlass.Int32,
            G: cutlass.Int32,
            scale: cutlass.Float32,
            mask_value: cutlass.Float32,
            sq0: cutlass.Int64,
            sq1: cutlass.Int64,
            sq2: cutlass.Int64,
            sk0: cutlass.Int64,
            sk1: cutlass.Int64,
            sk2: cutlass.Int64,
            sv0: cutlass.Int64,
            sv1: cutlass.Int64,
            sv2: cutlass.Int64,
            ssq0: cutlass.Int64,
            ssq1: cutlass.Int64,
            ssk0: cutlass.Int64,
            ssk1: cutlass.Int64,
            ssv0: cutlass.Int64,
            ssv1: cutlass.Int64,
            sb0: cutlass.Int64,
            sb1: cutlass.Int64,
            sb2: cutlass.Int64,
            sb3: cutlass.Int64,
            sm0: cutlass.Int64,
            sm1: cutlass.Int64,
            so0: cutlass.Int64,
            so1: cutlass.Int64,
            so2: cutlass.Int64,
            so3: cutlass.Int64,
            k_idx_ptr: cutlass.Int64,
            k_cnt_ptr: cutlass.Int64,
            NK_STRIDE: cutlass.Int32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            self.storage = make_aligned_smem_struct(self.words)
            self.kernel(
                q_ptr, k_ptr, v_ptr, sq_scale_ptr, sk_scale_ptr, sv_scale_ptr,
                bias_ptr, mask_ptr, out_ptr,
                B, H, TQ, TK, D, NUM_B, NQ, G, scale, mask_value,
                sq0, sq1, sq2, sk0, sk1, sk2, sv0, sv1, sv2,
                ssq0, ssq1, ssk0, ssk1, ssv0, ssv1,
                sb0, sb1, sb2, sb3, sm0, sm1, so0, so1, so2, so3,
                k_idx_ptr, k_cnt_ptr, NK_STRIDE,
            ).launch(grid=[grid_x, grid_y, 1], block=[self.threads, 1, 1], stream=stream)

        @cute.kernel
        def kernel(
            self,
            q_ptr: cutlass.Int64,
            k_ptr: cutlass.Int64,
            v_ptr: cutlass.Int64,
            sq_scale_ptr: cutlass.Int64,
            sk_scale_ptr: cutlass.Int64,
            sv_scale_ptr: cutlass.Int64,
            bias_ptr: cutlass.Int64,
            mask_ptr: cutlass.Int64,
            out_ptr: cutlass.Int64,
            B: cutlass.Int32,
            H: cutlass.Int32,
            TQ: cutlass.Int32,
            TK: cutlass.Int32,
            D: cutlass.Int32,
            NUM_B: cutlass.Int32,
            NQ: cutlass.Int32,
            G: cutlass.Int32,
            scale: cutlass.Float32,
            mask_value: cutlass.Float32,
            sq0: cutlass.Int64,
            sq1: cutlass.Int64,
            sq2: cutlass.Int64,
            sk0: cutlass.Int64,
            sk1: cutlass.Int64,
            sk2: cutlass.Int64,
            sv0: cutlass.Int64,
            sv1: cutlass.Int64,
            sv2: cutlass.Int64,
            ssq0: cutlass.Int64,
            ssq1: cutlass.Int64,
            ssk0: cutlass.Int64,
            ssk1: cutlass.Int64,
            ssv0: cutlass.Int64,
            ssv1: cutlass.Int64,
            sb0: cutlass.Int64,
            sb1: cutlass.Int64,
            sb2: cutlass.Int64,
            sb3: cutlass.Int64,
            sm0: cutlass.Int64,
            sm1: cutlass.Int64,
            so0: cutlass.Int64,
            so1: cutlass.Int64,
            so2: cutlass.Int64,
            so3: cutlass.Int64,
            k_idx_ptr: cutlass.Int64,
            k_cnt_ptr: cutlass.Int64,
            NK_STRIDE: cutlass.Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            pid_x, pid_y, _ = cute.arch.block_idx()

            pid_q, blk_or_b, h = gate78._compute_tile_coords(pid_x, pid_y, H, NUM_B, NQ, G, self.grouped)
            q0 = pid_q * self.bq
            warp = cute.arch.make_warp_uniform(tidx // 32)
            lane = tidx & 31
            gid = lane >> 2
            tid = lane & 3

            h64 = cutlass.Int64(h)
            neg_inf = i32_as_f32(cutlass.Int32(gate78._NEGINF_BITS))
            flt_min = cutlass.Float32(constants.FLOAT32_MIN)
            log2_e = cutlass.Float32(constants.LOG2_E)
            qk_scale = scale * log2_e
            add_mask = mask_value * log2_e

            if cutlass.const_expr(self.rows > 1):
                b_base = blk_or_b * self.rows
                rem_b = B - b_base
                count = cutlass.Int32(cutlass.select_(rem_b < self.rows, rem_b, cutlass.Int32(self.rows)))
            else:
                b_base = blk_or_b
                count = cutlass.Int32(1)

            storage = cute_utils.SmemAllocator().allocate(self.storage)
            smem_u32 = smem_ptr_u32(storage.buf.data_ptr())
            sq_base_u32 = smem_u32
            kv_base_u32 = smem_u32 + self.sq_words * 4
            sk_stage_bytes = self.sk_stage_words * 4
            sv_stage_bytes = self.sv_stage_words * 4
            kv_stage_bytes = self.kv_stage_words * 4
            sbias_base_u32 = kv_base_u32 + self.stages * kv_stage_bytes
            sbias_stage_bytes = self.sbias_stage_words * 4

            q_row_lo = q0 + warp * 16 + gid
            q_row_hi = q_row_lo + 8
            qk_scale_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
            for sc_r in cutlass.range_constexpr(self.rows):
                sc_br = b_base + cutlass.Int32(cutlass.select_(sc_r < count, cutlass.Int32(sc_r), count - 1))
                sc_br64 = cutlass.Int64(sc_br)
                sk_val = ld_global_f32(sk_scale_ptr + (sc_br64 * ssk0 + h64 * ssk1) * cutlass.Int64(4))
                sq_row_base = sq_scale_ptr + (sc_br64 * ssq0 + h64 * ssq1) * cutlass.Int64(4)
                sq_lo = cutlass.Float32(0.0)
                if q_row_lo < TQ:
                    sq_lo = ld_global_f32(sq_row_base + cutlass.Int64(q_row_lo) * cutlass.Int64(4))
                sq_hi = cutlass.Float32(0.0)
                if q_row_hi < TQ:
                    sq_hi = ld_global_f32(sq_row_base + cutlass.Int64(q_row_hi) * cutlass.Int64(4))
                qk_scale_reg[sc_r * 2 + 0] = qk_scale * sq_lo * sk_val
                qk_scale_reg[sc_r * 2 + 1] = qk_scale * sq_hi * sk_val

            q_reg_len = (self.rows * self.d_k32 * 4) if self.q_in_reg else 1
            q_reg = cute.make_rmem_tensor((q_reg_len,), cutlass.Int32)
            q_reg.fill(0)

            if cutlass.const_expr(self.q_in_reg):
                qr_loc = warp * 16 + (lane & 15)
                q_lane_hi = lane >> 4
                for p_r in cutlass.range_constexpr(self.rows):
                    p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
                    p_qb = q_ptr + cutlass.Int64(p_br) * sq0 + h64 * sq1
                    gate78._flash_fp8_load_q_async(
                        p_qb, kv_base_u32, q0, TQ, sq2, tidx, self.bq, self.d_chunks_fp8, self.threads
                    )
                    cp_async_commit()
                    cp_async_wait_group_0()
                    cute.arch.sync_threads()
                    for d_step in cutlass.range_constexpr(self.d_k32):
                        qk_chk = d_step * 2 + q_lane_hi
                        qa0, qa1, qa2, qa3 = ldmatrix_m8n8_x4_b16(
                            kv_base_u32 + (qr_loc * self.d_chunks_fp8 + gate78._flash_swz(qr_loc, qk_chk, self.d_chunks_fp8)) * 16
                        )
                        qb_idx = (p_r * self.d_k32 + d_step) * 4
                        q_reg[qb_idx + 0] = qa0
                        q_reg[qb_idx + 1] = qa1
                        q_reg[qb_idx + 2] = qa2
                        q_reg[qb_idx + 3] = qa3
                    cute.arch.sync_threads()
            else:
                for p_r in cutlass.range_constexpr(self.rows):
                    p_br = b_base + cutlass.Int32(cutlass.select_(p_r < count, cutlass.Int32(p_r), count - 1))
                    p_qb = q_ptr + cutlass.Int64(p_br) * sq0 + h64 * sq1
                    gate78._flash_fp8_load_q_async(
                        p_qb,
                        sq_base_u32 + p_r * self.sq_tile_words * 4,
                        q0, TQ, sq2, tidx, self.bq, self.d_chunks_fp8, self.threads,
                    )
                cp_async_commit()
                cp_async_wait_group_0()
                cute.arch.sync_threads()

            d_n8 = self.d_tiles_n16 * 2
            acc_stride = d_n8 * 4
            acc_o = cute.make_rmem_tensor((self.rows * acc_stride,), cutlass.Float32)
            m_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
            l_reg = cute.make_rmem_tensor((self.rows * 2,), cutlass.Float32)
            acc_o.fill(0.0)
            for ri in cutlass.range_constexpr(self.rows * 2):
                m_reg[ri] = neg_inf
            l_reg.fill(0.0)

            cta_flat = (cutlass.Int64(blk_or_b) * cutlass.Int64(H) + h64) * cutlass.Int64(NQ) + cutlass.Int64(pid_q)
            n_act = ld_global_b32(k_cnt_ptr + cta_flat * cutlass.Int64(4))
            k_list_base = k_idx_ptr + (cta_flat * cutlass.Int64(NK_STRIDE)) * cutlass.Int64(4)
            bb = bias_ptr + (cutlass.Int64(b_base) * sb0 + h64 * sb1) * cutlass.Int64(self.bias_bytes)

            if cutlass.const_expr(self.use_pipe):
                if n_act > 0:
                    k0_init = ld_global_b32(k_list_base) * gate78._BK_FP8
                    if cutlass.const_expr(self.has_bias):
                        gate78._flash_load_bias_async(
                            bb, sbias_base_u32, q0, k0_init, TQ, TK, sb2, tidx, self.bq, self.threads,
                            self.tk_aligned_bias,
                        )
                    br0_p = cutlass.Int64(b_base)
                    gate78._flash_fp8_load_kv_async(
                        k_ptr + br0_p * sk0 + h64 * sk1,
                        v_ptr + br0_p * sv0 + h64 * sv1,
                        kv_base_u32,
                        kv_base_u32 + sk_stage_bytes,
                        k0_init, sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                    )
                    if cutlass.const_expr(self.has_mask):
                        if cutlass.const_expr(self.vec_mask):
                            gate78._flash_load_mask_async(
                                mask_ptr + br0_p * sm0,
                                kv_base_u32 + sk_stage_bytes + sv_stage_bytes,
                                k0_init, TK, tidx, self.tk_aligned_mask,
                            )
                            cp_async_commit()
                        else:
                            cp_async_commit()
                            gate78._flash_load_mask_sync(
                                mask_ptr + br0_p * sm0,
                                kv_base_u32 + sk_stage_bytes + sv_stage_bytes,
                                k0_init, TK, sm1, tidx,
                            )
                    else:
                        cp_async_commit()

                for step_p in cutlass.range(n_act, unroll=1):
                    k0_p = ld_global_b32(k_list_base + cutlass.Int64(step_p) * cutlass.Int64(4)) * gate78._BK_FP8
                    b_cur = step_p & 1
                    b_nxt = b_cur ^ 1
                    sbias_cur = sbias_base_u32 + b_cur * sbias_stage_bytes
                    sbias_nxt = sbias_base_u32 + b_nxt * sbias_stage_bytes
                    for r_idx_p in cutlass.range_constexpr(self.rows):
                        cp_async_wait_group_0()
                        cute.arch.sync_threads()

                        kv_cur = (step_p * self.rows + r_idx_p) & 1
                        kv_nxt = kv_cur ^ 1
                        kv_cur_ptr = kv_base_u32 + kv_cur * kv_stage_bytes
                        kv_nxt_ptr = kv_base_u32 + kv_nxt * kv_stage_bytes

                        if cutlass.const_expr(r_idx_p + 1 < self.rows):
                            n_br = b_base + cutlass.Int32(
                                cutlass.select_((r_idx_p + 1) < count, cutlass.Int32(r_idx_p + 1), count - 1)
                            )
                            n_br64 = cutlass.Int64(n_br)
                            gate78._flash_fp8_load_kv_async(
                                k_ptr + n_br64 * sk0 + h64 * sk1,
                                v_ptr + n_br64 * sv0 + h64 * sv1,
                                kv_nxt_ptr,
                                kv_nxt_ptr + sk_stage_bytes,
                                k0_p, sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                            )
                            if cutlass.const_expr(self.has_mask):
                                if cutlass.const_expr(self.vec_mask):
                                    gate78._flash_load_mask_async(
                                        mask_ptr + n_br64 * sm0,
                                        kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                        k0_p, TK, tidx, self.tk_aligned_mask,
                                    )
                                    cp_async_commit()
                                else:
                                    cp_async_commit()
                                    gate78._flash_load_mask_sync(
                                        mask_ptr + n_br64 * sm0,
                                        kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                        k0_p, TK, sm1, tidx,
                                    )
                            else:
                                cp_async_commit()
                        else:
                            if step_p + 1 < n_act:
                                k0_next = (
                                    ld_global_b32(k_list_base + cutlass.Int64(step_p + 1) * cutlass.Int64(4))
                                    * gate78._BK_FP8
                                )
                                if cutlass.const_expr(self.has_bias):
                                    gate78._flash_load_bias_async(
                                        bb, sbias_nxt, q0, k0_next, TQ, TK, sb2, tidx, self.bq, self.threads,
                                        self.tk_aligned_bias,
                                    )
                                n0_br64 = cutlass.Int64(b_base)
                                gate78._flash_fp8_load_kv_async(
                                    k_ptr + n0_br64 * sk0 + h64 * sk1,
                                    v_ptr + n0_br64 * sv0 + h64 * sv1,
                                    kv_nxt_ptr,
                                    kv_nxt_ptr + sk_stage_bytes,
                                    k0_next, sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                                )
                                if cutlass.const_expr(self.has_mask):
                                    if cutlass.const_expr(self.vec_mask):
                                        gate78._flash_load_mask_async(
                                            mask_ptr + n0_br64 * sm0,
                                            kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                            k0_next, TK, tidx, self.tk_aligned_mask,
                                        )
                                        cp_async_commit()
                                    else:
                                        cp_async_commit()
                                        gate78._flash_load_mask_sync(
                                            mask_ptr + n0_br64 * sm0,
                                            kv_nxt_ptr + sk_stage_bytes + sv_stage_bytes,
                                            k0_next, TK, sm1, tidx,
                                        )
                                else:
                                    cp_async_commit()

                        gate78._flash_fp8_step_compute(
                            q_reg,
                            sq_base_u32 + r_idx_p * self.sq_tile_words * 4,
                            kv_cur_ptr,
                            kv_cur_ptr + sk_stage_bytes,
                            sbias_cur,
                            kv_cur_ptr + sk_stage_bytes + sv_stage_bytes,
                            qk_scale_reg, acc_o, m_reg, l_reg, r_idx_p, k0_p, TK, warp, lane,
                            add_mask, log2_e, neg_inf, flt_min,
                            self.bias_dt, self.d_k32, self.d_chunks_fp8, self.d_tiles_n16, self.bias_stride_f32,
                            self.q_in_reg, self.has_bias, self.has_mask, self.additive, self.vec_mask,
                            self.bias_prescaled_log2,
                        )
                cp_async_wait_group_0()
            else:
                sk0_u32 = kv_base_u32
                sv0_u32 = kv_base_u32 + sk_stage_bytes
                sm0_u32 = sv0_u32 + sv_stage_bytes
                for step_s in cutlass.range(n_act, unroll=1):
                    k0_s = ld_global_b32(k_list_base + cutlass.Int64(step_s) * cutlass.Int64(4)) * gate78._BK_FP8
                    if cutlass.const_expr(self.has_bias):
                        if cutlass.const_expr(self.vec_bias):
                            gate78._flash_load_bias_async(
                                bb, sbias_base_u32, q0, k0_s, TQ, TK, sb2, tidx, self.bq, self.threads,
                                self.tk_aligned_bias,
                            )
                            cp_async_commit()
                            cp_async_wait_group_0()
                        else:
                            gate78._flash_load_bias_scalar(
                                bb, sbias_base_u32, q0, k0_s, TQ, TK, sb2, sb3,
                                self.bias_dt, self.bias_bytes, self.bias_stride_f32, tidx, self.bq, self.threads,
                            )
                    for r_idx_s in cutlass.range_constexpr(self.rows):
                        br = b_base + cutlass.Int32(
                            cutlass.select_(r_idx_s < count, cutlass.Int32(r_idx_s), count - 1)
                        )
                        br64 = cutlass.Int64(br)
                        gate78._flash_fp8_load_kv_async(
                            k_ptr + br64 * sk0 + h64 * sk1,
                            v_ptr + br64 * sv0 + h64 * sv1,
                            sk0_u32, sv0_u32, k0_s, sk2, sv2, tidx, self.d_pad, self.d_chunks_fp8, self.threads,
                        )
                        mb = mask_ptr + br64 * sm0
                        if cutlass.const_expr(self.has_mask and self.vec_mask):
                            gate78._flash_load_mask_async(mb, sm0_u32, k0_s, TK, tidx, self.tk_aligned_mask)
                            cp_async_commit()
                            cp_async_wait_group_0()
                        else:
                            cp_async_commit()
                            cp_async_wait_group_0()
                            if cutlass.const_expr(self.has_mask):
                                gate78._flash_load_mask_sync(mb, sm0_u32, k0_s, TK, sm1, tidx)
                        cute.arch.sync_threads()
                        gate78._flash_fp8_step_compute(
                            q_reg,
                            sq_base_u32 + r_idx_s * self.sq_tile_words * 4,
                            sk0_u32, sv0_u32, sbias_base_u32, sm0_u32,
                            qk_scale_reg, acc_o, m_reg, l_reg, r_idx_s, k0_s, TK, warp, lane,
                            add_mask, log2_e, neg_inf, flt_min,
                            self.bias_dt, self.d_k32, self.d_chunks_fp8, self.d_tiles_n16, self.bias_stride_f32,
                            self.q_in_reg, self.has_bias, self.has_mask, self.additive, self.vec_mask,
                            self.bias_prescaled_log2,
                        )
                        cute.arch.sync_threads()

            # Epilogue identical to gate78._FlashFwdFp8Kernel.
            for ep_r in cutlass.range_constexpr(self.rows):
                if ep_r < count:
                    ep_br64 = cutlass.Int64(b_base + ep_r)
                    ob = out_ptr + (ep_br64 * so0 + h64 * so1) * cutlass.Int64(self.out_bytes)
                    sv_row_ptr = sv_scale_ptr + (ep_br64 * ssv0 + h64 * ssv1) * cutlass.Int64(4)
                    lv0 = l_reg[ep_r * 2 + 0]
                    lv1 = l_reg[ep_r * 2 + 1]
                    inv_l0 = cutlass.Float32(
                        cutlass.select_(lv0 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv0), 0.0)
                    )
                    inv_l1 = cutlass.Float32(
                        cutlass.select_(lv1 > cutlass.Float32(0.0), div_rn_f32(cutlass.Float32(1.0), lv1), 0.0)
                    )
                    ep_acc_base = ep_r * acc_stride
                    for ep_dj in cutlass.range_constexpr(d_n8):
                        d0 = ep_dj * 8 + 2 * tid
                        d1 = d0 + 1
                        sv_d0 = ld_global_f32(sv_row_ptr + cutlass.Int64(d0) * cutlass.Int64(4))
                        sv_d1 = ld_global_f32(sv_row_ptr + cutlass.Int64(d1) * cutlass.Int64(4))
                        ep_db = ep_acc_base + ep_dj * 4
                        if q_row_lo < TQ:
                            rptr_lo = ob + cutlass.Int64(q_row_lo) * so2 * cutlass.Int64(self.out_bytes)
                            v00 = acc_o[ep_db + 0] * (inv_l0 * sv_d0)
                            v01 = acc_o[ep_db + 1] * (inv_l0 * sv_d1)
                            if cutlass.const_expr(self.vec_out):
                                if d0 < D:
                                    st_global_b32(
                                        rptr_lo + cutlass.Int64(d0) * cutlass.Int64(2),
                                        pack_halfx2_f32(v00, v01, self.out_dt),
                                    )
                            else:
                                if d0 < D:
                                    st_elem_f32(
                                        rptr_lo + cutlass.Int64(d0) * so3 * cutlass.Int64(self.out_bytes),
                                        v00, self.out_dt,
                                    )
                                if d1 < D:
                                    st_elem_f32(
                                        rptr_lo + cutlass.Int64(d1) * so3 * cutlass.Int64(self.out_bytes),
                                        v01, self.out_dt,
                                    )
                        if q_row_hi < TQ:
                            rptr_hi = ob + cutlass.Int64(q_row_hi) * so2 * cutlass.Int64(self.out_bytes)
                            v10 = acc_o[ep_db + 2] * (inv_l1 * sv_d0)
                            v11 = acc_o[ep_db + 3] * (inv_l1 * sv_d1)
                            if cutlass.const_expr(self.vec_out):
                                if d0 < D:
                                    st_global_b32(
                                        rptr_hi + cutlass.Int64(d0) * cutlass.Int64(2),
                                        pack_halfx2_f32(v10, v11, self.out_dt),
                                    )
                            else:
                                if d0 < D:
                                    st_elem_f32(
                                        rptr_hi + cutlass.Int64(d0) * so3 * cutlass.Int64(self.out_bytes),
                                        v10, self.out_dt,
                                    )
                                if d1 < D:
                                    st_elem_f32(
                                        rptr_hi + cutlass.Int64(d1) * so3 * cutlass.Int64(self.out_bytes),
                                        v11, self.out_dt,
                                    )


def flash_fwd_fp8_probe_c_cute(
    q_fp8: torch.Tensor,
    s_q: torch.Tensor,
    k_fp8: torch.Tensor,
    s_k: torch.Tensor,
    v_fp8_perm: torch.Tensor,
    s_v: torch.Tensor,
    k_idx: torch.Tensor,
    k_cnt: torch.Tensor,
    *,
    tk: int,
    d: int,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    mask_mode: str = "additive",
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    scale: float | None = None,
    batch_group: int | None = constants.TRIANGLE_ATTENTION_BATCH_GROUP,
    bias_prescaled_log2: bool = True,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    bq: int = 128,
    rows: int = 2,
) -> torch.Tensor:
    """Launch ``_FlashFwdFp8TileSkipKernel`` on Blackwell SM120."""
    check_cute_device(q_fp8.device)
    batch, heads, tq, d_pad = (int(s) for s in q_fp8.shape)
    if out is None:
        out = torch.empty((batch, heads, tq, d), device=q_fp8.device, dtype=out_dtype)
    out_dt = dtype_code(out.dtype)
    sc = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)

    has_bias = bias is not None
    bias_arg = bias if has_bias else out
    bias_dt = dtype_code(bias.dtype) if has_bias else out_dt
    bias_strides = (bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3)) if has_bias else (0, 0, 0, 0)
    vec_bias = bool(has_bias and bias.dtype in (torch.bfloat16, torch.float16) and bias.stride(3) == 1)

    has_mask = key_mask is not None
    mask_u8 = key_mask.to(torch.uint8) if has_mask else out
    mask_strides = (mask_u8.stride(0), mask_u8.stride(1)) if has_mask else (0, 0)
    vec_mask = bool(has_mask and mask_u8.stride(1) == 1)
    vec_out = bool(out.dtype in (torch.bfloat16, torch.float16) and out.stride(3) == 1 and (d % 2) == 0)
    grouped = batch_group is not None
    g_val = int(batch_group) if grouped else 1
    nq = ceil_div(tq, bq)
    num_b = ceil_div(batch, rows)
    nk_stride = int(k_idx.shape[-1])
    grid_x = (heads * num_b * nq) if grouped else nq
    grid_y = 1 if grouped else (num_b * heads)
    tk_aligned_bias = (not vec_bias) or ((tk % 8) == 0)
    tk_aligned_mask = (not vec_mask) or ((tk % 16) == 0)
    stream = raw_cuda_stream(q_fp8.device)

    key = (
        "gate86_probe_c_fp8",
        bias_dt, out_dt, d_pad, rows, has_bias, has_mask, mask_mode == "additive",
        grouped, vec_bias, vec_out, bq, vec_mask, tk_aligned_bias, tk_aligned_mask, bool(bias_prescaled_log2),
    )
    launch_compiled(
        _COMPILED_PROBE_C_FP8,
        key,
        lambda: _FlashFwdFp8TileSkipKernel(
            bias_dt, out_dt, d_pad, rows, has_bias, has_mask, mask_mode == "additive",
            grouped, vec_bias, vec_out, bq, vec_mask, tk_aligned_bias, tk_aligned_mask, bool(bias_prescaled_log2),
        ),
        _PROBE_C_ABI_FMT,
        q_fp8.data_ptr(), k_fp8.data_ptr(), v_fp8_perm.data_ptr(),
        s_q.data_ptr(), s_k.data_ptr(), s_v.data_ptr(),
        bias_arg.data_ptr(), mask_u8.data_ptr(), out.data_ptr(),
        batch, heads, tq, tk, d, num_b, nq, g_val, float(sc), float(mask_value),
        q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
        k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2),
        v_fp8_perm.stride(0), v_fp8_perm.stride(1), v_fp8_perm.stride(2),
        s_q.stride(0), s_q.stride(1), s_k.stride(0), s_k.stride(1), s_v.stride(0), s_v.stride(1),
        bias_strides[0], bias_strides[1], bias_strides[2], bias_strides[3],
        mask_strides[0], mask_strides[1],
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        k_idx.data_ptr(), k_cnt.data_ptr(), nk_stride,
        grid_x, grid_y, stream, device=q_fp8.device,
    )
    return out


class ProbeCFP8TriAttnRunner:
    """Full-op SM120 CuTe FP8 ``TriAttn`` with Gate 81B fused LN-QKVG and Probe C pair-bias tile skip."""

    def __init__(
        self,
        w: TriangleAttentionWeights,
        act_template: torch.Tensor,
        *,
        transpose: bool,
        band_rows: int = 64,
        delta_cut: float | None = 16.0,
        bq: int = 128,
        rows: int = 2,
    ) -> None:
        self.w = w
        self.n = int(act_template.shape[0])
        self.device = act_template.device
        self.dtype = act_template.dtype
        self.transpose = bool(transpose)
        self.band_rows = int(band_rows)
        self.delta_cut = delta_cut
        self.bq = int(bq)
        self.rows = int(rows)
        self.heads = int(w.pair_bias.shape[-1])
        self.dim = int(w.q.shape[-1]) // self.heads
        self.d_pad = gate78._pad_dim_fp8(self.dim)
        self.tk_pad = gate78._pad_tk_fp8(self.n)
        self.w_bias_log2 = (w.pair_bias.float() * constants.LOG2_E).to(self.dtype).contiguous()
        self.wq_c = w.q.to(self.dtype).contiguous()
        self.wk_c = w.k.to(self.dtype).contiguous()
        self.wv_c = w.v.to(self.dtype).contiguous()
        self.wg_c = w.gate.to(self.dtype).contiguous()

        s_k_stat, s_v_stat = gate81b.compute_static_kv_fp8_scales(
            w.norm_scale, w.norm_offset, w.k, w.v, heads=self.heads, dim=self.dim
        )
        self.inv_sk = torch.div(1.0, s_k_stat).contiguous()
        self.inv_sv = torch.div(1.0, s_v_stat).contiguous()
        self.s_k_buf = s_k_stat[None, :].expand(self.band_rows, self.heads).contiguous()
        self.s_v_buf = s_v_stat[None, :, :].expand(self.band_rows, self.heads, self.d_pad).contiguous()

        b, h, n, dp, tkp = self.band_rows, self.heads, self.n, self.d_pad, self.tk_pad
        hd = h * self.dim
        self.bufs: dict[str, torch.Tensor] = {
            "q_fp8": torch.empty((b, h, n, dp), device=self.device, dtype=torch.float8_e4m3fn),
            "s_q": torch.empty((b, h, n), device=self.device, dtype=torch.float32),
            "k_fp8": torch.empty((b, h, tkp, dp), device=self.device, dtype=torch.float8_e4m3fn),
            "v_fp8_perm": torch.empty((b, h, dp, tkp), device=self.device, dtype=torch.float8_e4m3fn),
            "gate": torch.empty((n, b, hd) if self.transpose else (b, n, hd), device=self.device, dtype=self.dtype),
            "out": torch.empty((n, b, hd) if self.transpose else (b, n, hd), device=self.device, dtype=self.dtype),
        }
        self.last_active_frac: float = 1.0

    @torch.no_grad()
    def run(self, act: torch.Tensor, pair_mask: torch.Tensor, *, residual: bool = False) -> torch.Tensor:
        n = self.n
        attn_bands = TriangleAttentionBands(
            pair_mask,
            self.w,
            dtype=act.dtype,
            backend="cute",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )
        bias = attn_bands.new_bias(n, act.device)
        layer_norm_linear(
            act,
            self.w.norm_scale,
            self.w.norm_offset,
            self.w_bias_log2,
            out=bias.permute(1, 2, 0),
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            backend="cute",
        )
        staged_bias = attn_bands.prepare_bias(bias, transpose=self.transpose)
        del bias
        key_mask = attn_bands.key_mask
        w_out = attn_bands.w_out

        out = act if residual else torch.empty_like(act)
        act_fracs: list[float] = []
        bias_tmax: torch.Tensor | None = None
        diag_bias: torch.Tensor | None = None
        if self.delta_cut is not None:
            bias_tmax, diag_bias = precompute_pairbias_tile_stats_torch(staged_bias, bq=self.bq, bk=64)
        for r0 in range(0, n, self.band_rows):
            rb = min(self.band_rows, n - r0)
            rows_in = act[:, r0 : r0 + rb] if self.transpose else act[r0 : r0 + rb]
            dest = out[:, r0 : r0 + rb] if self.transpose else out[r0 : r0 + rb]

            q_fp8, s_q, k_fp8, sk_b, v_perm, sv_b, gate = gate81b.ln_qkvg_fp8_triton(
                rows_in,
                self.w.norm_scale,
                self.w.norm_offset,
                self.wq_c,
                self.wk_c,
                self.wv_c,
                self.wg_c,
                self.inv_sk,
                self.inv_sv,
                self.s_k_buf,
                self.s_v_buf,
                heads=self.heads,
                dim=self.dim,
                transpose=self.transpose,
                fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
                out_bufs=self.bufs,
            )
            out_band = self.bufs["out"][:, :rb] if self.transpose else self.bufs["out"][:rb]
            out_bh = (
                out_band.unflatten(-1, (self.heads, self.dim)).permute(1, 2, 0, 3)
                if self.transpose
                else out_band.unflatten(-1, (self.heads, self.dim)).permute(0, 2, 1, 3)
            )
            if self.delta_cut is None:
                gate81b.launch_flash_fp8_variant(
                    q_fp8, s_q, k_fp8, sk_b, v_perm, sv_b,
                    tk=n, d=self.dim, bq=self.bq, rows=self.rows,
                    bias=staged_bias[None].expand(rb, self.heads, n, n),
                    key_mask=key_mask[r0 : r0 + rb],
                    mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                    bias_prescaled_log2=True, out=out_bh,
                    batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
                )
                act_fracs.append(1.0)
            else:
                q_norm_in = q_fp8[:, :, :n, : self.dim].float() * s_q.unsqueeze(-1)
                k_norm_in = k_fp8[:, :, :n, : self.dim].float() * sk_b.unsqueeze(-1).unsqueeze(-1)
                k_idx, k_cnt, st = build_pairbias_active_tiles_torch(
                    q_norm_in, k_norm_in, staged_bias, key_mask[r0 : r0 + rb, :n],
                    bq=self.bq, bk=64, rows=self.rows, delta_cut=self.delta_cut,
                    bias_tmax=bias_tmax, diag_bias=diag_bias,
                )
                act_fracs.append(float(st["active_frac"]))
                flash_fwd_fp8_probe_c_cute(
                    q_fp8, s_q, k_fp8, sk_b, v_perm, sv_b, k_idx, k_cnt,
                    tk=n, d=self.dim,
                    bias=staged_bias[None].expand(rb, self.heads, n, n),
                    key_mask=key_mask[r0 : r0 + rb],
                    mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
                    bias_prescaled_log2=True, out=out_bh, bq=self.bq, rows=self.rows,
                    batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
                )

            gated_projection(
                out_band, gate, w_out,
                residual=(rows_in if residual else None),
                out=dest,
                backend="cute",
            )
        del staged_bias, attn_bands
        self.last_active_frac = float(sum(act_fracs) / max(len(act_fracs), 1))
        return out


# ------------------------------------------------------------------ Stage: check (CPU & CUDA Parity)


def verify_triton_polymer_parity_cuda(device: torch.device) -> dict[str, Any]:
    """Fail-fast multi-tile CUDA parity across W in (-1, 0, 16): (r,c), 4/6 pack, D, Stage 4, and fused Stage 4+5."""
    gen = torch.Generator(device="cpu").manual_seed(8609)
    # n=263 spans 3x3 128-tiles and 5x5 64-tiles (exercises negative kb0, tile_r>=1, tail n<n_pad, near/far diag).
    n, n_valid, cc = 263, 251, 4
    m1d = torch.zeros((n,), device=device, dtype=torch.bool)
    m1d[:n_valid] = True
    m1d_u8 = m1d.to(torch.uint8).contiguous()
    a = (torch.randn((cc, n, n), generator=gen) * 2.5).to(device=device, dtype=torch.bfloat16)
    b = (torch.randn((cc, n, n), generator=gen) * 2.5).to(device=device, dtype=torch.bfloat16)
    diag_i = torch.arange(n, device=device)
    a[:, diag_i, diag_i] += 18.0
    b[:, diag_i, diag_i] -= 15.0
    a = torch.where((m1d[:, None] & m1d[None, :]).unsqueeze(0), a, torch.zeros_like(a))
    b = torch.where((m1d[:, None] & m1d[None, :]).unsqueeze(0), b, torch.zeros_like(b))

    m_f = m1d.to(torch.float32)
    m_count = float(m_f.sum().item())
    idx = torch.arange(n, device=device, dtype=torch.long)
    m_pref = torch.zeros((n + 1,), device=device, dtype=torch.float32)
    m_pref[1:] = torch.cumsum(m_f, dim=0)
    cnt_val = torch.full((n,), max(m_count, 1.0), device=device, dtype=torch.float32)
    k_pad = round_up(n, 32)
    n_pad, kb_pad = nvfp4_scale_shape(n, k_pad)

    per_bw: dict[str, dict[str, Any]] = {}
    for bw in (-1, 0, 16):
        band_lo = idx if bw < 0 else (idx - bw).clamp(min=0)
        band_hi = idx if bw < 0 else (idx + bw + 1).clamp(max=n)
        cnt_far = (m_count - (m_pref[band_hi] - m_pref[band_lo]) * m_f) * m_f

        st_a = polymer_compute_rc_and_stats_torch(a, m1d, band_w=bw)
        st_b = polymer_compute_rc_and_stats_torch(b, m1d, band_w=bw, c_other=st_a["c"])
        st_a = polymer_compute_rc_and_stats_torch(a, m1d, band_w=bw, c_other=st_b["c"])

        r_a, c_a, s_a, amax_a = _polymer_rc_triton(
            a, m1d, m1d_u8, band_w=bw,
            row_cnt_far=cnt_far, col_cnt_far=cnt_far, row_cnt_val=cnt_val, col_cnt_val=cnt_val,
            m_count=m_count, band_lo=band_lo, band_hi=band_hi,
        )
        r_b, c_b, s_b, amax_b = _polymer_rc_triton(
            b, m1d, m1d_u8, band_w=bw,
            row_cnt_far=cnt_far, col_cnt_far=cnt_far, row_cnt_val=cnt_val, col_cnt_val=cnt_val,
            m_count=m_count, band_lo=band_lo, band_hi=band_hi,
        )
        rc_err = max(
            float((r_a - st_a["r"]).abs().max().item()),
            float((c_a - st_a["c"]).abs().max().item()),
            float((r_b - st_b["r"]).abs().max().item()),
            float((c_b - st_b["c"]).abs().max().item()),
            float((s_a - st_a["s"]).abs().max().item()),
            float((s_b - st_b["s"]).abs().max().item()),
        )
        ub_ok = bool(
            (amax_a >= st_a["far_amax"] - 1e-4).all().item()
            and (amax_b >= st_b["far_amax"] - 1e-4).all().item()
        )

        g_a = (amax_a / (E2M1_MAX * E4M3_MAX)).contiguous()
        g_b = (amax_b / (E2M1_MAX * E4M3_MAX)).contiguous()
        g_ab = (g_a * g_b).contiguous()
        gamma = (c_a * c_b).sum(dim=-1).contiguous()
        aq_ref, as_ref = polymer_pack_swizzle_46_torch(a, r_a, c_a, g_a, m1d, band_w=bw)
        aq_tri = torch.empty((cc, n_pad, k_pad // 2), device=device, dtype=torch.uint8)
        as_tri = torch.empty((cc, n_pad, kb_pad), device=device, dtype=torch.uint8)
        bq_tri = torch.empty((cc, n_pad, k_pad // 2), device=device, dtype=torch.uint8)
        bs_tri = torch.empty((cc, n_pad, kb_pad), device=device, dtype=torch.uint8)
        if bw < 0:
            da_tri = torch.zeros((1,), device=device, dtype=torch.bfloat16)
            db_tri = torch.zeros((1,), device=device, dtype=torch.bfloat16)
        elif bw == 0:
            da_tri = torch.zeros((cc, n), device=device, dtype=torch.bfloat16)
            db_tri = torch.zeros((cc, n), device=device, dtype=torch.bfloat16)
        else:
            da_tri = torch.zeros((cc, n, POLYMER_BAND_STRIDE), device=device, dtype=torch.bfloat16)
            db_tri = torch.zeros((cc, n, POLYMER_BAND_STRIDE), device=device, dtype=torch.bfloat16)
        u_raw_a = torch.empty((cc, n), device=device, dtype=torch.float32)
        u_raw_b = torch.empty((cc, n), device=device, dtype=torch.float32)
        _polymer_pack_swizzle_46_u_kernel[(n_pad, cc)](
            a, r_a, c_a, c_b, g_a, m1d_u8, aq_tri, as_tri.view(torch.float8_e4m3fn), u_raw_a, da_tri,
            n, n_pad, k_pad, kb_pad,
            BAND_W=bw, BAND_STRIDE=POLYMER_BAND_STRIDE, BAND_PAD=POLYMER_BAND_PAD, BLOCK_KB=32, num_warps=4,
        )
        _polymer_pack_swizzle_46_u_kernel[(n_pad, cc)](
            b, r_b, c_b, c_a, g_b, m1d_u8, bq_tri, bs_tri.view(torch.float8_e4m3fn), u_raw_b, db_tri,
            n, n_pad, k_pad, kb_pad,
            BAND_W=bw, BAND_STRIDE=POLYMER_BAND_STRIDE, BAND_PAD=POLYMER_BAND_PAD, BLOCK_KB=32, num_warps=4,
        )
        u_a = torch.where(m1d, u_raw_a - gamma.unsqueeze(-1), 0.0).contiguous()
        v_b = torch.where(m1d, u_raw_b - gamma.unsqueeze(-1), 0.0).contiguous()
        vec_err = max(
            float((u_a - st_a["u"]).abs().max().item()),
            float((v_b - st_b["u"]).abs().max().item()),
        )
        band_err = 0.0
        if bw == 0:
            da_ref = polymer_extract_band_torch(a, r_a, c_a, m1d, band_w=0)
            db_ref = polymer_extract_band_torch(b, r_b, c_b, m1d, band_w=0)
            band_err = max(
                float((da_tri.float() - da_ref.float()).abs().max().item()),
                float((db_tri.float() - db_ref.float()).abs().max().item()),
            )
        elif bw > 0:
            da_ref = polymer_extract_band_torch(a, r_a, c_a, m1d, band_w=bw, band_stride=POLYMER_BAND_STRIDE)
            db_ref = polymer_extract_band_torch(b, r_b, c_b, m1d, band_w=bw, band_stride=POLYMER_BAND_STRIDE)
            band_err = max(
                float((da_tri[:, :, : 2 * bw + 1].float() - da_ref[:, :, : 2 * bw + 1].float()).abs().max().item()),
                float((db_tri[:, :, : 2 * bw + 1].float() - db_ref[:, :, : 2 * bw + 1].float()).abs().max().item()),
            )

        dq_ref = dequantize_nvfp4_packed_torch(aq_ref, as_ref, g_a, n_pad, k_pad)[:, :n, :n]
        dq_tri = dequantize_nvfp4_packed_torch(aq_tri, as_tri, g_a, n_pad, k_pad)[:, :n, :n]
        pack_rel = float((dq_ref - dq_tri).norm().item() / max(float(dq_ref.norm().item()), 1e-6))

        epi_rel = 0.0
        if bw in (0, 16):
            dq_a_u = dequantize_nvfp4_packed_torch(aq_tri, as_tri, torch.ones_like(g_a), n_pad, k_pad)[:, :n, :n]
            dq_b_u = dequantize_nvfp4_packed_torch(bq_tri, bs_tri, torch.ones_like(g_b), n_pad, k_pad)[:, :n, :n]
            ofar_in = torch.zeros((cc, n_pad, n_pad), device=device, dtype=torch.bfloat16)
            ofar_in[:, :n, :n] = torch.bmm(dq_a_u, dq_b_u.transpose(-1, -2)).to(torch.bfloat16)
            o_epi_ref = polymer_band_epilogue_q_torch(
                ofar_in, aq_tri, as_tri, bq_tri, bs_tri, da_tri, db_tri,
                r_a, c_a, r_b, c_b, s_a, s_b, u_a, v_b, g_a, g_b, g_ab, m1d, band_w=bw,
            )
            ofar_out = ofar_in.clone()
            if bw == 0:
                _polymer_band_w0_epilogue_kernel[(ceil_div(n, 64) * ceil_div(n, 64), cc)](
                    ofar_out, aq_tri, as_tri.view(torch.float8_e4m3fn), bq_tri, bs_tri.view(torch.float8_e4m3fn),
                    da_tri, db_tri, r_a, r_b, s_a, s_b, u_a, v_b, g_a, g_b, g_ab, gamma,
                    m1d_u8, ofar_out, n, n_pad, k_pad, kb_pad, n_pad * n_pad, n_pad, m_count,
                    BM=64, BN=64, GROUP_M=4, num_warps=8,
                )
            else:
                _polymer_band_w16_epilogue_kernel[(ceil_div(n, 128) * ceil_div(n, 128), cc)](
                    ofar_out, aq_tri, as_tri.view(torch.float8_e4m3fn), bq_tri, bs_tri.view(torch.float8_e4m3fn),
                    da_tri, db_tri, r_a, r_b, s_a, s_b, u_a, v_b, g_a, g_b, g_ab, gamma,
                    m1d_u8, ofar_out, n, n_pad, k_pad, kb_pad, n_pad * n_pad, n_pad, m_count,
                    BAND_W=16, BAND_STRIDE=POLYMER_BAND_STRIDE, BM=128, BN=128, BK=32, K_STEPS=5, GROUP_M=4,
                    num_warps=8, num_stages=2,
                )
            epi_rel = float(
                (ofar_out[:, :n, :n].float() - o_epi_ref.float()).norm().item()
                / max(float(o_epi_ref.float().norm().item()), 1e-6)
            )
        ok_bw = ub_ok and rc_err < 1e-3 and vec_err < 1e-2 and band_err == 0.0 and pack_rel < 1e-2 and epi_rel < 5e-3
        if not ok_bw:
            raise RuntimeError(
                f"Gate 86 CUDA Triton parity failed (band_w={bw}): ub_ok={ub_ok} rc={rc_err} vec={vec_err} "
                f"band={band_err} pack={pack_rel} epi={epi_rel}"
            )
        per_bw[str(bw)] = {
            "rc_err": rc_err, "vec_err": vec_err, "band_err": band_err, "pack_rel": pack_rel, "epi_q_rel": epi_rel,
        }

    # Stage 5 strided parity (n=67 != n_pad=128, C=16) for BOTH gate72.epilogue_scaled_nvfp4_triton AND fused W=-1!
    n5, n5_valid, c5 = 67, 59, 16
    act5, _, w5_out, _ = gate72.make_synthetic_trimul_input(n5, device, c=c5, seed=8619)
    stages5 = TriangleMultiplicationStages(w5_out, act5, contraction="cublas", fast_variance=True, backend="cute")
    m5_1d = torch.zeros((n5,), device=device, dtype=torch.bool)
    m5_1d[:n5_valid] = True
    m5_u8 = m5_1d.to(torch.uint8).contiguous()
    m5_f = m5_1d.to(torch.float32)
    m5_cnt = float(m5_f.sum().item())
    d5_pad = torch.randn((c5, 128, 128), device=device, dtype=torch.bfloat16)
    out5_cute = torch.empty_like(act5)
    stages5._epilogue(d5_pad[:, :n5, :n5].contiguous(), act5, out5_cute, False)
    out5_tri = torch.empty_like(act5)
    ln_s5 = w5_out.ln_scale.to(device=device, dtype=torch.float32).contiguous()
    ln_o5 = w5_out.ln_offset.to(device=device, dtype=torch.float32).contiguous()
    cen_s5 = w5_out.center_scale.to(device=device, dtype=torch.float32).contiguous()
    cen_o5 = w5_out.center_offset.to(device=device, dtype=torch.float32).contiguous()
    gate72.epilogue_scaled_nvfp4_triton(
        d5_pad, act5, ln_s5, ln_o5, cen_s5, cen_o5,
        stages5.w_out, stages5.w_gating, torch.ones((c5,), device=device, dtype=torch.float32),
        out5_tri, False, outgoing=True, fast_variance=True,
    )
    epi5_rel = float((out5_tri.float() - out5_cute.float()).norm().item() / max(float(out5_cute.float().norm().item()), 1e-6))

    # Fused Stage 4+5 (_polymer_epilogue_rank5_stage5_kernel) vs explicit rank-5 + CuTe _epilogue!
    gen5 = torch.Generator(device="cpu").manual_seed(8623)
    ra5 = (torch.randn((c5, n5), generator=gen5) * 0.5).to(device) * m5_f
    rb5 = (torch.randn((c5, n5), generator=gen5) * 0.5).to(device) * m5_f
    sa5 = (torch.randn((c5, n5), generator=gen5) * 0.5).to(device) * m5_f
    sb5 = (torch.randn((c5, n5), generator=gen5) * 0.5).to(device) * m5_f
    ua5 = (torch.randn((c5, n5), generator=gen5) * 0.5).to(device) * m5_f
    vb5 = (torch.randn((c5, n5), generator=gen5) * 0.5).to(device) * m5_f
    gab5 = (torch.rand((c5,), generator=gen5) + 0.5).to(device)
    gam5 = (torch.randn((c5,), generator=gen5) * 0.5).to(device)
    valid5 = m5_1d[:, None] & m5_1d[None, :]
    cij5_ref = (
        d5_pad[:, :n5, :n5].float() * gab5.view(c5, 1, 1)
        + m5_cnt * (ra5.unsqueeze(-1) * rb5.unsqueeze(-2))
        + sa5.unsqueeze(-1) * rb5.unsqueeze(-2)
        + ra5.unsqueeze(-1) * sb5.unsqueeze(-2)
        + ua5.unsqueeze(-1) * m5_f.view(1, 1, -1)
        + m5_f.view(1, -1, 1) * vb5.unsqueeze(-2)
        + gam5.view(c5, 1, 1) * (m5_f.view(1, -1, 1) * m5_f.view(1, 1, -1))
    )
    cij5_ref = torch.where(valid5, cij5_ref, 0.0).to(torch.bfloat16).contiguous()
    out5_r5_cute = torch.empty_like(act5)
    stages5._epilogue(cij5_ref, act5, out5_r5_cute, False)
    out5_r5_fused = torch.empty_like(act5)
    bm5 = constants.TRIMUL_EPILOGUE_BLOCK_M
    bn5 = min(constants.TRIMUL_EPILOGUE_BLOCK_N, c5)
    _polymer_epilogue_rank5_stage5_kernel[(ceil_div(n5, bm5), n5)](
        d5_pad, act5, ln_s5, ln_o5, cen_s5, cen_o5,
        ra5, rb5, sa5, sb5, ua5, vb5, gab5, gam5, m5_u8,
        stages5.w_out, stages5.w_gating, out5_r5_fused,
        n5, d5_pad.stride(0), d5_pad.stride(1),
        act5.stride(0), act5.stride(1), act5.stride(2),
        stages5.w_out.stride(0), stages5.w_out.stride(1),
        stages5.w_gating.stride(0), stages5.w_gating.stride(1),
        out5_r5_fused.stride(0), out5_r5_fused.stride(1), out5_r5_fused.stride(2),
        m5_cnt, C=c5, BLOCK_M=bm5, BLOCK_N=bn5, IEEE=False, HAS_RES=False, FAST_VAR=True,
        num_warps=constants.TRIMUL_NUM_WARPS, num_stages=constants.HALF_NUM_STAGES,
    )
    epi5_r5_rel = float(
        (out5_r5_fused.float() - out5_r5_cute.float()).norm().item()
        / max(float(out5_r5_cute.float().norm().item()), 1e-6)
    )
    if not (epi5_rel < 5e-3 and epi5_r5_rel < 5e-3):
        raise RuntimeError(
            f"Gate 86 CUDA Stage-5 parity failed: epi5_strided={epi5_rel} epi5_rank5_fused={epi5_r5_rel}"
        )
    return {"ok": True, "per_band_w": per_bw, "epi5_strided_rel": epi5_rel, "epi5_rank5_fused_rel": epi5_r5_rel}


def run_stage_check(device_str: str = "cpu") -> dict[str, Any]:
    """Offline CPU (and optional CUDA) self-check for Gate 86 algebra, swizzle pack, and Probe C tile skip."""
    device = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(8601)
    n, n_valid, cc = 40, 35, 4
    m1d = torch.zeros((n,), device=device, dtype=torch.bool)
    m1d[:n_valid] = True
    valid2d = m1d[:, None] & m1d[None, :]
    _, far_mask = gate84._band_and_far_masks(n, m1d, 16)

    # 1. Exact algebraic identity for Polymer TriMul (unquantized far-field + banded W=16 + rank-5 epilogue == A B^T).
    a = (torch.randn((cc, n, n), generator=gen) * 1.8 + torch.randn((cc, n, 1), generator=gen) * 4.0).to(device=device, dtype=torch.bfloat16)
    b = (torch.randn((cc, n, n), generator=gen) * 1.8 + torch.randn((cc, 1, n), generator=gen) * 4.0).to(device=device, dtype=torch.bfloat16)
    a = torch.where(valid2d.unsqueeze(0), a, torch.zeros_like(a))
    b = torch.where(valid2d.unsqueeze(0), b, torch.zeros_like(b))

    st_a = polymer_compute_rc_and_stats_torch(a, m1d, band_w=16)
    st_b = polymer_compute_rc_and_stats_torch(b, m1d, band_w=16, c_other=st_a["c"])
    st_a = polymer_compute_rc_and_stats_torch(a, m1d, band_w=16, c_other=st_b["c"])

    ea_far = torch.where(far_mask, a.float() - st_a["r"].unsqueeze(-1) - st_a["c"].unsqueeze(-2), 0.0)
    eb_far = torch.where(far_mask, b.float() - st_b["r"].unsqueeze(-1) - st_b["c"].unsqueeze(-2), 0.0)
    k_pad = round_up(n, 32)
    n_pad, _ = nvfp4_scale_shape(n, k_pad)
    ofar_exact = torch.zeros((cc, n_pad, n_pad), device=device, dtype=torch.float32)
    ofar_exact[:, :n, :n] = torch.bmm(ea_far, eb_far.transpose(-1, -2))
    o_id = polymer_band_epilogue_torch(
        ofar_exact, a, b, st_a["r"], st_a["c"], st_b["r"], st_b["c"],
        st_a["s"], st_b["s"], st_a["u"], st_b["u"], torch.ones((cc,), device=device), m1d, band_w=16,
    )
    o_ref = torch.bmm(a.float(), b.float().transpose(-1, -2))
    id_rel = accuracy_metrics_f64(o_id, o_ref)["rel_rmse"]

    # 2. Polymer 4/6 swizzled pack matches Gate 84 4/6 NVFP4 dequantization.
    g_a = (st_a["far_amax"] / (E2M1_MAX * E4M3_MAX)).contiguous()
    aq, asw = polymer_pack_swizzle_46_torch(a, st_a["r"], st_a["c"], g_a, m1d, band_w=16)
    dq_swiz = dequantize_nvfp4_packed_torch(aq, asw, g_a, n_pad, k_pad)[:, :n, :n]
    dq_g84, _ = gate84.quantize_dequant_nvfp4(ea_far, global_amax=st_a["far_amax"], four_over_six=True, rht16=None)
    dq_g84 = torch.where(far_mask, dq_g84, 0.0)
    swiz_vs_g84_rel = accuracy_metrics_f64(dq_swiz, dq_g84)["rel_rmse"]

    # 3. Probe C active-tile builder: all-active matches reference_attention; strong negative far bias skips cleanly.
    b_sz, h_cnt, t_tok, d_dim = 4, 4, 256, 32
    q_t = (torch.randn((b_sz, h_cnt, t_tok, d_dim), generator=gen) * 0.4).to(device=device, dtype=torch.bfloat16)
    k_t = (torch.randn((b_sz, h_cnt, t_tok, d_dim), generator=gen) * 0.4).to(device=device, dtype=torch.bfloat16)
    v_t = (torch.randn((b_sz, h_cnt, t_tok, d_dim), generator=gen) * 0.5).to(device=device, dtype=torch.bfloat16)
    idx = torch.arange(t_tok, device=device)
    # Realistic polymer contact bias: positive on local band |i-j|<=16, strongly negative (-22) in far field.
    bias_raw = torch.where((idx[:, None] - idx[None, :]).abs() <= 16, 4.0, -22.0).unsqueeze(0).expand(h_cnt, t_tok, t_tok).contiguous()
    bias_log2 = (bias_raw * constants.LOG2_E).to(torch.bfloat16)
    km = torch.ones((b_sz, t_tok), device=device, dtype=torch.bool)
    km[:, -7:] = False

    ref_attn = reference_attention(q_t, k_t, v_t, bias=bias_raw[None].expand(b_sz, h_cnt, t_tok, t_tok), key_mask=km, mask_mode="additive")
    ki_all, kc_all, _ = build_pairbias_active_tiles_torch(q_t, k_t, bias_log2, km, bq=64, bk=64, rows=2, delta_cut=None)
    out_all = attention_with_active_tiles_ref_torch(q_t, k_t, v_t, bias_log2, km, ki_all, kc_all, bq=64, bk=64, rows=2)
    attn_all_rel = accuracy_metrics_f64(out_all, ref_attn)["rel_rmse"]

    ki_skip, kc_skip, st_skip = build_pairbias_active_tiles_torch(q_t, k_t, bias_log2, km, bq=64, bk=64, rows=2, delta_cut=16.0)
    out_skip = attention_with_active_tiles_ref_torch(q_t, k_t, v_t, bias_log2, km, ki_skip, kc_skip, bq=64, bk=64, rows=2)
    attn_skip_rel = accuracy_metrics_f64(out_skip, ref_attn)["rel_rmse"]

    triton_check = verify_triton_polymer_parity_cuda(device) if (device.type == "cuda" and _HAS_TRITON) else {"skipped": True}
    passed = bool(
        id_rel < 0.01
        and swiz_vs_g84_rel < 1e-4
        and attn_all_rel < 0.01
        and attn_skip_rel < 0.01
        and st_skip["dead_frac"] > 0.25
    )
    return {
        "gate": "gate86_check",
        "passed": passed,
        "polymer_identity_rel_rmse": id_rel,
        "polymer_swiz_vs_gate84_rel_rmse": swiz_vs_g84_rel,
        "probe_c_all_active_rel_rmse": attn_all_rel,
        "probe_c_skip16_rel_rmse": attn_skip_rel,
        "probe_c_synth_dead_frac": st_skip["dead_frac"],
        "triton_cuda_parity": triton_check,
    }


# ------------------------------------------------------------------ Stage: run (Real SM120 Benchmark)


def _polymer_arm_key(band_w: int) -> str:
    if int(band_w) < 0:
        return "polymer_nvfp4_rc_46"
    return f"polymer_nvfp4_w{int(band_w)}_46"


def run_trimul_bench(
    *,
    case: str,
    prepared_dir: Path,
    weights: Path | None,
    device: torch.device,
    orientations: Sequence[str],
    warmup: int,
    repeats: int,
    polymer_band_ws: Sequence[int] = (-1, 0, 16),
) -> dict[str, Any]:
    """Paired Level-4 SM120 TriMul benchmark on real AF3 block-0 input."""
    _log(f"[trimul] loading real AF3 block-0 input for {case}...")
    act, pair_mask, w_out, w_in = gate72.load_real_af3_block0_input(prepared_dir / case, weights, device)
    n, _, c = (int(s) for s in act.shape)
    _log(f"[trimul] loaded {case}: N={n}, C={c}; running mandatory cuBLASLt & Triton parity gates...")

    verify_triton_polymer_parity_cuda(device)
    ext, ext_info = load_gate72_cublaslt_extension()
    workspace = torch.empty((64 * 1024 * 1024,), device=device, dtype=torch.uint8)
    nv_chk = verify_nvfp4_nonuniform_scales(ext, device, workspace)
    if nv_chk.get("cublaslt", {}).get("status") != "verified":
        raise RuntimeError(f"cuBLASLt NVFP4 non-uniform scale verification failed: {nv_chk} (ext_info={ext_info})")
    batch_chk = verify_cublaslt_batched_per_channel_scales(ext, device, workspace)
    dispatch_mode = "nvfp4_cublaslt_batched" if batch_chk.get("status") == "verified" else "nvfp4_cublaslt_4stream"
    _log(f"[trimul] selected cuBLASLt NVFP4 dispatch_mode={dispatch_mode} (batched_status={batch_chk.get('status')})")

    results: dict[str, Any] = {
        "case": case, "tokens": n, "channels": c, "dispatch_mode": dispatch_mode, "orientations": {}
    }
    for orient in orientations:
        outgoing = orient == "outgoing"
        w = w_out if outgoing else w_in
        sampled_ref = n > 4096
        if sampled_ref:
            _log(f"[trimul/{orient}] computing exact float32 subset reference (256 rows, OOM-free at N={n})...")
            ref_sub_gpu, row_idx = reference_trimul_fp32_subset(
                act, pair_mask, w, outgoing=outgoing, fast_variance=True, max_rows=256
            )
            ref_cpu = ref_sub_gpu.cpu()
            mask_sub = pair_mask[row_idx]
            del ref_sub_gpu
            gc.collect()
            torch.cuda.empty_cache()

            def _score_out(out_t: torch.Tensor, _ref=ref_cpu, _ridx=row_idx, _m=mask_sub) -> dict[str, float]:
                ref_dev = _ref.to(device=out_t.device)
                res = accuracy_metrics_f64(out_t[_ridx], ref_dev, _m)
                del ref_dev
                return res
        else:
            _log(f"[trimul/{orient}] computing exact float32 reference...")
            ref_fp32 = gate72.reference_trimul_fp32(
                act, pair_mask, w, outgoing=outgoing, fast_variance=True, residual=False
            )
            ref_cpu = ref_fp32.cpu()
            del ref_fp32
            gc.collect()
            torch.cuda.empty_cache()

            def _score_out(out_t: torch.Tensor, _ref=ref_cpu) -> dict[str, float]:
                ref_dev = _ref.to(device=out_t.device)
                res = accuracy_metrics_f64(out_t, ref_dev, pair_mask)
                del ref_dev
                return res

        # 1. BF16 shipping arm (accuracy + timing, isolated from NVFP4 workspaces).
        def _run_bf16(_w=w, _out=outgoing) -> torch.Tensor:
            return triangle_multiplication(
                act, pair_mask, _w, outgoing=_out, fast_variance=True,
                backend="cute", residual=False, band_rows=256, contraction="cublas",
            )

        out_bf16 = _run_bf16()
        acc_bf16 = _score_out(out_bf16)
        del out_bf16
        gc.collect()
        torch.cuda.empty_cache()
        t_bf16, tel_bf16, mem_bf16 = time_steady_stretch_cuda(_run_bf16, warmup=warmup, repeats=repeats, device=device)

        # 2. Gate 72 raw NVFP4 arm (instantiated & freed alone so 8k never holds 2 NVFP4 runners concurrently).
        raw_runner = gate72.NVFP4TriMulRunner(
            w, act, dispatch_mode=dispatch_mode, band_rows=256, outgoing=outgoing,
            ext=ext, workspace=workspace, fast_variance=True, excise_w1=False, fused_stages=True,
        )

        def _run_raw(_r=raw_runner) -> torch.Tensor:
            return _r.run(act, pair_mask, residual=False)

        out_raw = _run_raw()
        acc_raw = _score_out(out_raw)
        del out_raw
        gc.collect()
        torch.cuda.empty_cache()
        t_raw, tel_raw, mem_raw = time_steady_stretch_cuda(_run_raw, warmup=warmup, repeats=repeats, device=device)
        if hasattr(raw_runner, "close"):
            raw_runner.close()
        del _run_raw, raw_runner
        gc.collect()
        torch.cuda.empty_cache()

        sp_raw_vs_bf16 = _ratio(t_bf16["median_ms"], t_raw["median_ms"])
        orient_doc: dict[str, Any] = {
            "reference_mode": "subset_256_rows_exact_fp32" if sampled_ref else "full_grid_exact_fp32",
            "bf16_shipping": {"timing": t_bf16, "memory": mem_bf16, "accuracy": acc_bf16, "telemetry": tel_bf16},
            "nvfp4_raw_gate72": {
                "timing": t_raw, "memory": mem_raw, "accuracy": acc_raw, "telemetry": tel_raw,
                "speedup_vs_bf16": sp_raw_vs_bf16,
            },
        }
        _log(
            f"[trimul/{orient}] bf16={t_bf16['median_ms']:.2f}ms (peak={mem_bf16['peak_allocated_gib']}GiB, "
            f"rmse={acc_bf16['rel_rmse']}) raw_nvfp4={t_raw['median_ms']:.2f}ms "
            f"({sp_raw_vs_bf16}x, peak={mem_raw['peak_allocated_gib']}GiB, rmse={acc_raw['rel_rmse']})"
        )

        # 3+. Polymer NVFP4 Pareto sweep across requested band widths (each runner isolated!).
        for bw in polymer_band_ws:
            arm_key = _polymer_arm_key(int(bw))
            poly_runner = PolymerNVFP4TriMulRunner(
                w, act, pair_mask, outgoing=outgoing, band_w=int(bw), fast_variance=True,
                dispatch_mode=dispatch_mode, ext=ext, workspace=workspace,
            )

            def _run_poly(_r=poly_runner) -> torch.Tensor:
                return _r.run(act, pair_mask, residual=False)

            out_poly = _run_poly()
            acc_poly = _score_out(out_poly)
            del out_poly
            gc.collect()
            torch.cuda.empty_cache()
            det_poly = _check_det_5x(_run_poly, device)

            stage_ms: dict[str, float] = {}
            stage_out = poly_runner.run(act, pair_mask, residual=False, stage_ms_out=stage_ms)
            del stage_out
            gc.collect()
            torch.cuda.empty_cache()
            t_poly, tel_poly, mem_poly = time_steady_stretch_cuda(_run_poly, warmup=warmup, repeats=repeats, device=device)
            poly_runner.close()
            del _run_poly, poly_runner
            gc.collect()
            torch.cuda.empty_cache()

            sp_poly_vs_bf16 = _ratio(t_bf16["median_ms"], t_poly["median_ms"])
            _log(
                f"[trimul/{orient}] {arm_key} (W={bw}): {t_poly['median_ms']:.2f}ms ({sp_poly_vs_bf16}x, "
                f"peak={mem_poly['peak_allocated_gib']}GiB, rmse={acc_poly['rel_rmse']}, det5x={det_poly}) "
                f"stages={stage_ms}"
            )
            orient_doc[arm_key] = {
                "band_w": int(bw),
                "timing": t_poly,
                "memory": mem_poly,
                "accuracy": acc_poly,
                "telemetry": tel_poly,
                "determinism_5x": det_poly,
                "stage_ms": stage_ms,
                "speedup_vs_bf16": sp_poly_vs_bf16,
            }

        del ref_cpu, _score_out
        gc.collect()
        torch.cuda.empty_cache()
        results["orientations"][orient] = orient_doc
    return results


def run_triattn_bench(
    *,
    case: str,
    prepared_dir: Path,
    weights: Path | None,
    device: torch.device,
    orientations: Sequence[str],
    warmup: int,
    repeats: int,
    delta_cut: float,
) -> dict[str, Any]:
    """Paired Level-4 SM120 TriAttn benchmark + real-data Probe C pair-bias contact-sparsity audit."""
    _log(f"[triattn] loading real AF3 block-0 input for {case}...")
    act_cpu, pair_mask, w_start, w_end = gate75.load_real_af3_block0_triattn_input(prepared_dir / case, weights, device)
    act = act_cpu.to(device=device, non_blocking=False)
    del act_cpu
    n, _, c = (int(s) for s in act.shape)
    results: dict[str, Any] = {"case": case, "tokens": n, "channels": c, "delta_cut": float(delta_cut), "orientations": {}}

    for orient in orientations:
        transpose = orient == "ending"
        w = w_end if transpose else w_start
        ta_conv = AF3_TRUNK_CONVENTIONS.triangle_attention()

        runner_dense = ProbeCFP8TriAttnRunner(w, act, transpose=transpose, band_rows=64, delta_cut=None)
        runner_skip = ProbeCFP8TriAttnRunner(w, act, transpose=transpose, band_rows=64, delta_cut=float(delta_cut))

        # 1. Exact pair-bias contact-sparsity audit on first 64-row band across delta_cuts.
        attn_bands = TriangleAttentionBands(
            pair_mask, w, dtype=act.dtype, backend="cute",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        )
        bias_tmp = attn_bands.new_bias(n, act.device)
        layer_norm_linear(
            act, w.norm_scale, w.norm_offset, runner_dense.w_bias_log2,
            out=bias_tmp.permute(1, 2, 0),
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance, backend="cute",
        )
        staged_bias = attn_bands.prepare_bias(bias_tmp, transpose=transpose)
        del bias_tmp
        rows0 = act[:, :64] if transpose else act[:64]
        q_fp8, s_q, k_fp8, sk_b, _, _, _ = gate81b.ln_qkvg_fp8_triton(
            rows0, w.norm_scale, w.norm_offset,
            runner_dense.wq_c, runner_dense.wk_c, runner_dense.wv_c, runner_dense.wg_c,
            runner_dense.inv_sk, runner_dense.inv_sv, runner_dense.s_k_buf, runner_dense.s_v_buf,
            heads=4, dim=32, transpose=transpose,
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            out_bufs=runner_dense.bufs,
        )
        q_deq = q_fp8[:, :, :n, :32].float() * s_q.unsqueeze(-1)
        k_deq = k_fp8[:, :, :n, :32].float() * sk_b.unsqueeze(-1).unsqueeze(-1)
        sparsity_audit: dict[str, Any] = {}
        for dc in DEFAULT_DELTA_CUTS:
            _, _, st = build_pairbias_active_tiles_torch(
                q_deq, k_deq, staged_bias, attn_bands.key_mask[:64, :n], bq=128, bk=64, rows=2, delta_cut=dc
            )
            sparsity_audit[f"delta_{int(dc)}"] = st
        del q_deq, k_deq, staged_bias, attn_bands

        # 2. Full-op SM120 CuTe timing & accuracy (all 3 arms in-place on ``work`` refreshed outside timing).
        work = torch.empty_like(act)

        def _reset_work(_w=work) -> None:
            _w.copy_(act)

        def _run_bf16(_w=w, _tr=transpose, _buf=work) -> torch.Tensor:
            return triangle_attention(
                _buf, pair_mask, _w, transpose=_tr, band_rows=64, backend="cute", **ta_conv
            )

        def _run_fp8_dense(_r=runner_dense, _buf=work) -> torch.Tensor:
            return _r.run(_buf, pair_mask, residual=True)

        def _run_fp8_skip(_r=runner_skip, _buf=work) -> torch.Tensor:
            return _r.run(_buf, pair_mask, residual=True)

        _reset_work()
        out_bf16 = _run_bf16().detach().clone()
        _reset_work()
        _run_fp8_dense()
        acc_dense = accuracy_metrics_f64(work, out_bf16, pair_mask)
        _reset_work()
        _run_fp8_skip()
        acc_skip = accuracy_metrics_f64(work, out_bf16, pair_mask)
        del out_bf16
        gc.collect()
        torch.cuda.empty_cache()
        det_skip = _check_det_5x(_run_fp8_skip, device, before_call=_reset_work)

        t_bf16, tel_bf16, mem_bf16 = time_steady_stretch_cuda(
            _run_bf16, warmup=warmup, repeats=repeats, device=device, before_call=_reset_work
        )
        t_dense, tel_dense, mem_dense = time_steady_stretch_cuda(
            _run_fp8_dense, warmup=warmup, repeats=repeats, device=device, before_call=_reset_work
        )
        t_skip, tel_skip, mem_skip = time_steady_stretch_cuda(
            _run_fp8_skip, warmup=warmup, repeats=repeats, device=device, before_call=_reset_work
        )
        last_active_frac = round(runner_skip.last_active_frac, 5)
        del work, runner_dense, runner_skip
        gc.collect()
        torch.cuda.empty_cache()

        sp_dense = _ratio(t_bf16["median_ms"], t_dense["median_ms"])
        sp_skip = _ratio(t_bf16["median_ms"], t_skip["median_ms"])
        _log(
            f"[triattn/{orient}] bf16={t_bf16['median_ms']:.2f}ms fp8_g81b={t_dense['median_ms']:.2f}ms ({sp_dense}x) "
            f"probe_c_skip={t_skip['median_ms']:.2f}ms ({sp_skip}x, active={last_active_frac:.3f}, "
            f"rmse_vs_bf16={acc_skip['rel_rmse']}, det5x={det_skip}) audit={sparsity_audit}"
        )
        results["orientations"][orient] = {
            "sparsity_audit_band0": sparsity_audit,
            "bf16_cute": {"timing": t_bf16, "memory": mem_bf16, "telemetry": tel_bf16},
            "fp8_cute_g81b": {
                "timing": t_dense, "memory": mem_dense, "accuracy_vs_bf16": acc_dense,
                "telemetry": tel_dense, "speedup_vs_bf16": sp_dense,
            },
            "fp8_cute_probe_c_skip": {
                "timing": t_skip, "memory": mem_skip, "accuracy_vs_bf16": acc_skip,
                "telemetry": tel_skip, "determinism_5x": det_skip,
                "active_tile_frac": last_active_frac,
                "speedup_vs_bf16": sp_skip,
            },
        }
    return results


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("check", "run"), default="check")
    p.add_argument("--ops", default="trimul,triattn")
    p.add_argument("--case", default="4k_10fd")
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--trimul-orientations", default="outgoing,incoming")
    p.add_argument("--polymer-band-ws", default="-1,0,16")
    p.add_argument("--triattn-orientations", default="starting,ending")
    p.add_argument("--delta-cut", type=float, default=16.0)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(dev)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("--stage run requires CUDA Blackwell GPU")
    ops = [x.strip() for x in args.ops.split(",") if x.strip()]
    doc: dict[str, Any] = {
        "gate": "gate86_polymer_sm120_l4",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "pci_bus_id": _active_pci_bus_id(device),
        "allocator": allocator_in_effect(),
        "case": args.case,
        "ops": ops,
        "results": {},
    }
    out_suffix = "" if ops == ["trimul", "triattn"] else ("_" + "_".join(ops))
    if "trimul" in ops:
        orients = [x.strip() for x in args.trimul_orientations.split(",") if x.strip()]
        band_ws = [int(x.strip()) for x in args.polymer_band_ws.split(",") if x.strip()]
        doc["results"]["trimul"] = run_trimul_bench(
            case=args.case, prepared_dir=args.prepared_dir, weights=args.weights,
            device=device, orientations=orients, warmup=int(args.warmup), repeats=int(args.repeats),
            polymer_band_ws=band_ws,
        )
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"gate86_l4_{args.case}{out_suffix}.json").write_text(
                json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        gc.collect()
        torch.cuda.empty_cache()
    if "triattn" in ops:
        orients = [x.strip() for x in args.triattn_orientations.split(",") if x.strip()]
        doc["results"]["triattn"] = run_triattn_bench(
            case=args.case, prepared_dir=args.prepared_dir, weights=args.weights,
            device=device, orientations=orients, warmup=int(args.warmup), repeats=int(args.repeats),
            delta_cut=float(args.delta_cut),
        )
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        out_path = args.out / f"gate86_l4_{args.case}{out_suffix}.json"
        out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _log(f"wrote {out_path}")
    else:
        print(json.dumps(doc, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
