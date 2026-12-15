"""Gate 72 Stage 0b: Standalone Blackwell sm_120 NVFP4 DiagExcised TriMul + 4b+4b Pair Operation Trial.

Measures real GPU wall time, peak allocated/reserved VRAM, determinism (5x bit-identical), and
accuracy parity BEFORE touching ``src/``:
  - ``--stage check``: Mac-side pure-CPU check (symbol resolution, C++20 syntax, 128x4 scale swizzle,
    exact DiagExcised w=1 algebraic identity on outgoing & incoming including non-128-multiple N).
  - ``--stage trimul``: Full 3-stage ``TriMul`` (``C=128``) comparing fastest shipping BF16 baseline
    against fused Stage-1 (DiagExcised w=1 + NVFP4 pack + 128x4 swizzle) + 4 Stage-2 NVFP4 dispatch
    paths (``cublaslt_batched``, ``cublaslt_cached_loop``, ``cublaslt_4stream``,
    ``torch_scaled_mm_loop``, ``torch_scaled_mm_graphed``) + fused Stage-3 O(w N^2) band epilogue.
  - ``--stage pair``: Fused Triton ``de0_t16_nvfp4_4b4b`` & ``de0_t16_i4_i4lo`` pack/unpack + >= 4 GiB
    pinned PCIe trial vs shipping ``int4_i8lo`` and ``mxfp8_i4lo``.
  - ``--stage all``: Runs ``check``, ``trimul``, and ``pair`` and emits combined hard GO/NO-GO verdict.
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
import dataclasses  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate71_blackwell_nvfp4_co_design as gate71  # noqa: E402
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.kernels._gate72_cublaslt_nvfp4 import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
    TorchScaledMMDispatcher,
    check_gate72_cpp_syntax,
    dequantize_nvfp4_packed_torch,
    load_gate72_cublaslt_extension,
    nvfp4_scale_shape,
    quantize_nvfp4_to_packed_torch,
    round_up,
    swizzle_nvfp4_scales,
    unswizzle_nvfp4_scales,
)
from benchmarks.kernels._gate72_pair_4b4b import (  # noqa: E402
    compute_exact_bytes_per_pair,
    pack_de0_t16_i4_i4lo_torch,
    pack_de0_t16_nvfp4_4b4b_torch,
    run_pair_4b4b_trial,
    unpack_de0_t16_i4_i4lo_torch,
    unpack_de0_t16_nvfp4_4b4b_torch,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3 import OfficialAF3Config  # noqa: E402
from src.models.af3 import bind as af3_bind  # noqa: E402
from src.models.af3 import load_official_params as load_af3_params  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE  # noqa: E402
from src.models.af3.weights import OfficialParams, ParamScope  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

GIB = float(2**30)
DEFAULT_PREPARED_DIR = Path("/home/tae/protein-sequence-input-data")
DEFAULT_CASES = ("2k_30gd", "4k_10fd", "8k_8vb4")
DEFAULT_BAND_ROWS = (256, 512, 1024, 2048)
BAND_W = 1
BAND_SLOTS = 2 * BAND_W + 1  # 3 slots: k = i-1, i, i+1


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
        import triton.language as tl  # noqa: F401

        return True
    except Exception:
        return False


# ------------------------------------------------------------------ Exact CPU / Torch DiagExcised w=1 Math


def extract_band_w1_and_zero_off(
    x: torch.Tensor,
    *,
    row_offset: int,
    n_total: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``x [C, R, N]`` into exact ``x_band [C, R, 3]`` (``k = i-1, i, i+1``) and zeroed ``x_off``."""
    c, r, n = x.shape
    if n != n_total:
        raise ValueError(f"expected last dim {n_total}, got {n}")
    x_off = x.clone()
    x_band = torch.zeros((c, r, BAND_SLOTS), device=x.device, dtype=x.dtype)
    rows = torch.arange(r, device=x.device)
    g_rows = rows + int(row_offset)
    for slot, delta in enumerate((-1, 0, 1)):
        cols = g_rows + delta
        valid = (cols >= 0) & (cols < n_total)
        if valid.any():
            rv = rows[valid]
            cv = cols[valid]
            x_band[:, rv, slot] = x[:, rv, cv]
            x_off[:, rv, cv] = 0
    return x_band, x_off


def diag_w1_contract_reference(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    row_offset: int,
    quantize_off: bool = False,
) -> torch.Tensor:
    """Exact algebraic 3-term ``w = 1`` contraction ``Y[c, u, j] = sum_k a[c, u, k] b[c, j, k]``.

    When ``quantize_off=False``, reconstructs ``a @ b^T`` exactly (to float32 rounding) on both
    aligned and non-128-multiple ``N``. When ``quantize_off=True``, applies NVFP4 to off-band bulk
    while keeping the ``|i - k| <= 1`` and ``|j - k| <= 1`` covalent bands exact.
    """
    c, rb, n = a.shape
    if b.shape != (c, n, n):
        raise ValueError(f"expected b shape {(c, n, n)}, got {tuple(b.shape)}")
    a_band, a_off = extract_band_w1_and_zero_off(a.float(), row_offset=row_offset, n_total=n)
    b_band, b_off = extract_band_w1_and_zero_off(b.float(), row_offset=0, n_total=n)

    k_pad = round_up(n, 32)
    if quantize_off:
        a_off_pad = torch.zeros((c, rb, k_pad), device=a.device, dtype=torch.float32)
        b_off_pad = torch.zeros((c, n, k_pad), device=b.device, dtype=torch.float32)
        a_off_pad[:, :, :n] = a_off
        b_off_pad[:, :, :n] = b_off
        ap, asw, ag = quantize_nvfp4_to_packed_torch(a_off_pad)
        bp, bsw, bg = quantize_nvfp4_to_packed_torch(b_off_pad)
        a_eff = dequantize_nvfp4_packed_torch(ap, asw, ag, rb, k_pad)[:, :, :n]
        b_eff = dequantize_nvfp4_packed_torch(bp, bsw, bg, n, k_pad)[:, :, :n]
    else:
        a_eff = a_off
        b_eff = b_off

    # Term 1 (Bulk): |i - k| > 1 and |j - k| > 1.
    y = torch.bmm(a_eff, b_eff.transpose(1, 2))  # [C, rb, N]

    # Term 2 (a in band: |i - k| <= 1, any j): uses b_full = b_eff + b_band at k = i + d.
    b_full = b_eff.clone()
    rows_n = torch.arange(n, device=b.device)
    for slot, d in enumerate((-1, 0, 1)):
        cols = rows_n + d
        v = (cols >= 0) & (cols < n)
        b_full[:, rows_n[v], cols[v]] = b_band[:, rows_n[v], slot]

    rows_r = torch.arange(rb, device=a.device)
    g_rows = rows_r + int(row_offset)
    for slot, d in enumerate((-1, 0, 1)):
        ks = g_rows + d
        v = (ks >= 0) & (ks < n)
        if v.any():
            rv = rows_r[v]
            kv = ks[v]
            # a_band[:, rv, slot] is [C, V]; b_full[:, :, kv] is [C, N, V] -> transpose to [C, V, N].
            y[:, rv, :] += a_band[:, rv, slot].unsqueeze(-1) * b_full[:, :, kv].transpose(1, 2)

    # Term 3 (b in band & a off-band: |j - k| <= 1 and |i - k| > 1).
    j_idx = torch.arange(n, device=a.device)
    for slot, d in enumerate((-1, 0, 1)):
        ks = j_idx + d
        v = (ks >= 0) & (ks < n)
        if v.any():
            jv = j_idx[v]
            kv = ks[v]
            # a_eff[:, :, kv] is [C, rb, V]; zero whenever |g_row - k| <= 1 (already 0 in a_eff!).
            not_a_band = (g_rows[:, None] - kv[None, :]).abs() > BAND_W  # [rb, V]
            contrib = a_eff[:, :, kv] * b_band[:, jv, slot].unsqueeze(1)
            y[:, :, jv] += torch.where(not_a_band.unsqueeze(0), contrib, torch.zeros_like(contrib))

    return y


def reference_trimul_fp32(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool = True,
    residual: bool = True,
) -> torch.Tensor:
    """Exact float32 PyTorch reference for ``TriangleMultiplication`` (both outgoing and incoming)."""
    act_f = act.float()
    mask_f = pair_mask.float()
    c = act_f.shape[-1]
    n = act_f.shape[0]
    x = layer_norm(act_f, w.ln_scale.float(), w.ln_offset.float(), fast_variance=fast_variance)
    glu = torch.stack([w.w_gate.float(), w.w_projection.float()], dim=1)
    p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_f[None]
    p = p.reshape(c, 2, n, n)
    a, b = p[:, 0], p[:, 1]
    out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a, b)
    out = layer_norm(out.movedim(0, -1), w.center_scale.float(), w.center_offset.float(), fast_variance=fast_variance)
    upd = linear(out, w.w_output.float()) * torch.sigmoid(linear(x, w.w_gating.float()))
    return (act_f + upd) if residual else upd


@torch.no_grad()
def compute_static_glu_nvfp4_g_scale(
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    w_proj_half: torch.Tensor,
    *,
    safety: float = 1.02,
) -> torch.Tensor:
    """Exact Cauchy-Schwarz per-channel NVFP4 ``g_scale`` upper bound for ``sigmoid(gate) * (LN(act) @ W) * mask``.

    Since normalized LayerNorm rows satisfy ``||xn||_2 <= sqrt(C)`` and ``0 < sigmoid(gate) < 1``, every
    output channel ``j`` is bounded strictly by ``sqrt(C) * ||ln_scale * w[:, j]||_2 + |sum(ln_offset * w[:, j])|``.
    """
    if w_proj_half.ndim != 2:
        raise ValueError(f"expected 2D w_proj_half [C, C_out], got {tuple(w_proj_half.shape)}")
    c = int(w_proj_half.shape[0])
    if ln_scale.shape != (c,) or ln_offset.shape != (c,):
        raise ValueError(
            f"expected ln_scale/ln_offset shape {(c,)}, got {tuple(ln_scale.shape)} and {tuple(ln_offset.shape)}"
        )
    if safety <= 0.0:
        raise ValueError(f"safety must be positive, got {safety}")
    dev = w_proj_half.device
    w_f = w_proj_half.float()
    ws = ln_scale.to(device=dev, dtype=torch.float32).unsqueeze(1) * w_f
    l2_term = math.sqrt(float(c)) * ws.pow(2).sum(dim=0).sqrt()
    off_term = (ln_offset.to(device=dev, dtype=torch.float32).unsqueeze(1) * w_f).sum(dim=0).abs()
    m_bound = float(safety) * (l2_term + off_term)
    return (m_bound / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30).contiguous()


@torch.no_grad()
def fused_pure_bulk_trimul_reference_torch(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool = True,
    residual: bool = True,
    band_rows: int | None = None,
) -> torch.Tensor:
    """Exact pure-Torch reference for the fused 3-stage pure-bulk NVFP4 ``TriMul`` algorithm."""
    act_f = act.float()
    mask_f = pair_mask.float()
    n, _, c = act_f.shape
    step = n if band_rows is None else min(int(band_rows), n)
    if step < 1:
        raise ValueError(f"band_rows must be positive, got {band_rows}")

    g_a = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 0::2]).to(act_f.device)
    g_b = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 1::2]).to(act_f.device)
    g_ab = (g_a * g_b).contiguous()
    ones_c = torch.ones_like(g_b)

    ln_s = w.ln_scale.to(device=act_f.device, dtype=torch.float32)
    ln_o = w.ln_offset.to(device=act_f.device, dtype=torch.float32)
    cen_s = w.center_scale.to(device=act_f.device, dtype=torch.float32)
    cen_o = w.center_offset.to(device=act_f.device, dtype=torch.float32)
    w_out_f = w.w_output.to(device=act_f.device, dtype=torch.float32)
    w_gate_f = w.w_gating.to(device=act_f.device, dtype=torch.float32)
    glu_a = torch.stack([w.w_gate[:, 0::2], w.w_projection[:, 0::2]], dim=1).to(device=act_f.device, dtype=torch.float32)
    glu_b = torch.stack([w.w_gate[:, 1::2], w.w_projection[:, 1::2]], dim=1).to(device=act_f.device, dtype=torch.float32)

    k_pad = round_up(n, 32)
    # Stage 1b: project and quantize persistent b [C, N, k_pad] with static Cauchy-Schwarz g_b.
    x_full = layer_norm(act_f, ln_s, ln_o, fast_variance=fast_variance)
    b_raw = gated_linear_unit(x_full, glu_b, "sigmoid").permute(2, 0, 1) * mask_f[None]
    b_src = b_raw if outgoing else b_raw.transpose(1, 2).contiguous()
    b_pad = torch.zeros((c, n, k_pad), device=act_f.device, dtype=torch.float32)
    b_pad[:, :, :n] = b_src
    b_q, b_s, _ = quantize_nvfp4_to_packed_torch(b_pad, g_scale=g_b)
    b_unscaled = dequantize_nvfp4_packed_torch(b_q, b_s, ones_c, n, k_pad)[:, :, :n]

    out_full = torch.empty_like(act_f)
    for r0 in range(0, n, step):
        rb = min(step, n - r0)
        if outgoing:
            rows, m_rows = act_f[r0 : r0 + rb], mask_f[r0 : r0 + rb]
        else:
            rows, m_rows = act_f[:, r0 : r0 + rb], mask_f[:, r0 : r0 + rb]

        # Stage 1a: band LayerNorm + GLU + mask -> NVFP4 packed with static g_a.
        x_rows = layer_norm(rows, ln_s, ln_o, fast_variance=fast_variance)
        a_raw = gated_linear_unit(x_rows, glu_a, "sigmoid").permute(2, 0, 1) * m_rows[None]
        a_src = a_raw if outgoing else a_raw.transpose(1, 2).contiguous()
        a_pad = torch.zeros((c, rb, k_pad), device=act_f.device, dtype=torch.float32)
        a_pad[:, :, :n] = a_src
        a_q, a_s, _ = quantize_nvfp4_to_packed_torch(a_pad, g_scale=g_a)
        a_unscaled = dequantize_nvfp4_packed_torch(a_q, a_s, ones_c, rb, k_pad)[:, :, :n]

        # Stage 2: NVFP4 contraction (unscaled by g_a * g_b, matching cuBLASLt VEC16_UE4M3).
        d_raw = torch.bmm(a_unscaled, b_unscaled.transpose(1, 2))  # [C, rb, N]

        # Stage 3: fold g_a * g_b directly into center_norm + w_output + gate + residual.
        d_scaled = d_raw * g_ab.view(c, 1, 1)
        d_spatial = (d_scaled.permute(1, 2, 0) if outgoing else d_scaled.permute(2, 1, 0)).contiguous()
        cn = layer_norm(d_spatial, cen_s, cen_o, fast_variance=fast_variance)
        gate_prob = torch.sigmoid(linear(x_rows, w_gate_f).double()).float()
        upd = linear(cn, w_out_f) * gate_prob
        res = (rows + upd) if residual else upd
        if outgoing:
            out_full[r0 : r0 + rb] = res
        else:
            out_full[:, r0 : r0 + rb] = res

    return out_full


# ------------------------------------------------------------------ Fused Triton Stage-1 & Stage-3 Kernels

if _triton_available():
    import triton
    import triton.language as tl

    LAYER_NORM_EPS = tl.constexpr(constants.LAYER_NORM_EPS)

    @triton.jit
    def _g72_row_offsets(rows64, INNER, s_outer, s_inner):
        return (rows64 // INNER) * s_outer + (rows64 % INNER) * s_inner

    @triton.jit
    def _g72_layer_norm_rows(X, x_off, row_ok, sxc, SCALE, OFFSET, cc, C: tl.constexpr, FAST_VAR: tl.constexpr):
        """LayerNorm of a [BLOCK_M, C] tile in float32 (mirrors ``src/kernels/_trimul_triton.py``)."""
        xv = tl.load(X + x_off[:, None] + cc[None, :] * sxc, mask=row_ok[:, None], other=0.0).to(tl.float32)
        mean = tl.sum(xv, 1) / C
        if FAST_VAR:
            var = tl.sum(xv * xv, 1) / C - mean * mean
        else:
            dev = xv - mean[:, None]
            var = tl.sum(dev * dev, 1) / C
        xn = (xv - mean[:, None]) / tl.sqrt(var + LAYER_NORM_EPS)[:, None]
        return xn * tl.load(SCALE + cc).to(tl.float32)[None, :] + tl.load(OFFSET + cc).to(tl.float32)[None, :]

    @triton.jit
    def _t_encode_e2m1(x):
        ax = tl.abs(x)
        code = tl.zeros_like(ax).to(tl.int32) + 6
        code = tl.where(ax > 5.0, 7, code)
        code = tl.where(ax < 3.5, 5, code)
        code = tl.where(ax <= 2.5, 4, code)
        code = tl.where(ax < 1.75, 3, code)
        code = tl.where(ax <= 1.25, 2, code)
        code = tl.where(ax < 0.75, 1, code)
        code = tl.where(ax <= 0.25, 0, code)
        sign = tl.where(x < 0.0, 8, tl.zeros_like(code))
        return (code | sign).to(tl.uint8)

    @triton.jit
    def _t_decode_e2m1_scalar(code):
        mag = (code & 7).to(tl.int32)
        val = tl.zeros_like(mag).to(tl.float32) + 6.0
        val = tl.where(mag == 0, 0.0, val)
        val = tl.where(mag == 1, 0.5, val)
        val = tl.where(mag == 2, 1.0, val)
        val = tl.where(mag == 3, 1.5, val)
        val = tl.where(mag == 4, 2.0, val)
        val = tl.where(mag == 5, 3.0, val)
        val = tl.where(mag == 6, 4.0, val)
        return tl.where((code & 8) != 0, -val, val)

    @triton.jit(
        do_not_specialize=[
            "n_cols",
            "row_offset",
            "x_stride_c",
            "x_stride_r",
            "x_stride_k",
            "out_stride_c",
        ]
    )
    def _row_off_amax_w1_kernel(
        x_ptr,
        row_amax_ptr,
        n_cols,
        row_offset,
        x_stride_c,
        x_stride_r,
        x_stride_k,
        out_stride_c,
        BLOCK_K: tl.constexpr,
        EXCISE_W1: tl.constexpr = True,
    ):
        """Zero-temporary per-row amax (off-band |g_row - k| > 1 when EXCISE_W1, else full row)."""
        c = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)
        g_row = r + row_offset
        row_base = c * x_stride_c + r * x_stride_r
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        acc = tl.full((), 0.0, dtype=tl.float32)
        for k0 in range(0, n_cols, BLOCK_K):
            k = k0 + offs_k
            if EXCISE_W1:
                m = (k < n_cols) & (tl.abs(g_row - k) > 1)
            else:
                m = k < n_cols
            v = tl.load(x_ptr + row_base + k * x_stride_k, mask=m, other=0.0).to(tl.float32)
            acc = tl.maximum(acc, tl.max(tl.abs(v), axis=0))
        tl.store(row_amax_ptr + c * out_stride_c + r, acc)

    @triton.jit(
        do_not_specialize=[
            "r_rows",
            "n_cols",
            "k_pad",
            "r_pad",
            "kb_pad",
            "row_offset",
            "x_stride_c",
            "x_stride_r",
            "x_stride_k",
            "q_stride_c",
            "q_stride_r",
            "s_stride_c",
            "b_stride_c",
            "b_stride_r",
        ]
    )
    def _pack_swizzle_nvfp4_w1_kernel(
        x_ptr,
        g_scale_ptr,
        q_out_ptr,
        s_swiz_fp8_ptr,
        band_out_ptr,
        r_rows,
        n_cols,
        k_pad,
        r_pad,
        kb_pad,
        row_offset,
        x_stride_c,
        x_stride_r,
        x_stride_k,
        q_stride_c,
        q_stride_r,
        s_stride_c,
        b_stride_c,
        b_stride_r,
        BLOCK_KB: tl.constexpr,
        EXCISE_W1: tl.constexpr = True,
    ):
        """Vectorized Stage-1: pack E2M1 & 128x4 swizzle UE4M3 (with optional w=1 excision when EXCISE_W1)."""
        c = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)
        kb_blk = tl.program_id(2).to(tl.int64)

        g_scale = tl.load(g_scale_ptr + c).to(tl.float32)
        g_row = r + row_offset
        n_cb = kb_pad // 4
        x_row_base = c * x_stride_c + r * x_stride_r
        c_6 = tl.full((), 6.0, dtype=tl.float32)

        # Extract the 3 covalent-band entries once per (c, r) on kb_blk == 0.
        if EXCISE_W1:
            if kb_blk == 0:
                if r < r_rows:
                    for slot in tl.static_range(3):
                        k_pos = g_row + (slot - 1)
                        in_b = (k_pos >= 0) & (k_pos < n_cols)
                        val_b = tl.load(x_ptr + x_row_base + k_pos * x_stride_k, mask=in_b, other=0.0)
                        tl.store(band_out_ptr + c * b_stride_c + r * b_stride_r + slot, val_b.to(tl.bfloat16))

        # Vectorized [BLOCK_KB, 8] coalesced load & pack across BLOCK_KB blocks of 16 elements.
        kb_offs = kb_blk * BLOCK_KB + tl.arange(0, BLOCK_KB).to(tl.int64)  # [BLOCK_KB]
        kb_valid = kb_offs < kb_pad
        offs8 = tl.arange(0, 8).to(tl.int64)  # [8]
        ke = kb_offs[:, None] * 16 + offs8[None, :] * 2  # [BLOCK_KB, 8]
        ko = ke + 1
        row_ok = r < r_rows
        if EXCISE_W1:
            me = row_ok & (ke < n_cols) & (tl.abs(g_row - ke) > 1)
            mo = row_ok & (ko < n_cols) & (tl.abs(g_row - ko) > 1)
        else:
            me = row_ok & (ke < n_cols)
            mo = row_ok & (ko < n_cols)
        xe = tl.load(x_ptr + x_row_base + ke * x_stride_k, mask=me, other=0.0).to(tl.float32)
        xo = tl.load(x_ptr + x_row_base + ko * x_stride_k, mask=mo, other=0.0).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))  # [BLOCK_KB]
        s_ideal = tl.minimum(tl.div_rn(amax, c_6 * g_scale), 448.0)
        s_fp8 = s_ideal.to(tl.float8e4nv)
        s_f32 = tl.maximum(s_fp8.to(tl.float32), 2.0**-9)
        is_nz = row_ok & ((kb_offs * 16) < n_cols) & (amax > 0.0)
        s_clean = tl.where(is_nz, s_f32, tl.zeros_like(s_f32)).to(tl.float8e4nv)
        s_eff = tl.where(is_nz, s_clean.to(tl.float32) * g_scale, tl.zeros_like(s_f32) + 1.0)

        ce = tl.where(
            is_nz[:, None],
            _t_encode_e2m1(tl.div_rn(xe, s_eff[:, None])),
            tl.zeros([BLOCK_KB, 8], dtype=tl.uint8),
        )
        co = tl.where(
            is_nz[:, None],
            _t_encode_e2m1(tl.div_rn(xo, s_eff[:, None])),
            tl.zeros([BLOCK_KB, 8], dtype=tl.uint8),
        )
        packed = (ce | (co << 4)).to(tl.uint8)

        q_mask = (r < r_pad) & ((kb_offs[:, None] * 16) < k_pad)
        tl.store(
            q_out_ptr + c * q_stride_c + r * q_stride_r + kb_offs[:, None] * 8 + offs8[None, :],
            packed,
            mask=q_mask,
        )

        # 128x4 swizzled flat offset inside channel c:
        # (r // 128, kb // 4, r % 32, (r % 128) // 32, kb % 4)
        tile_r = r // 128
        tile_c = kb_offs // 4
        r_in = r % 128
        swiz_off = ((tile_r * n_cb + tile_c) * 32 + (r_in % 32)) * 16 + (r_in // 32) * 4 + (kb_offs % 4)
        tl.store(s_swiz_fp8_ptr + c * s_stride_c + swiz_off, s_clean, mask=kb_valid)

    @triton.jit
    def _decode_packed_at(
        q_ptr, s_fp8_ptr, c, row, row_valid, col, n_cols, kb_pad, q_stride_c, q_stride_r, s_stride_c, g_scale
    ):
        """Decode off-band element ``(c, row, col)`` safely from packed NVFP4 + 128x4 swizzled UE4M3 scales."""
        valid = row_valid & (col >= 0) & (col < n_cols)
        z_i64 = tl.zeros_like(row)
        row_s = tl.where(valid, row, z_i64)
        col_s = tl.where(valid, col, z_i64)
        byte_idx = col_s // 2
        is_hi = (col_s & 1) != 0
        raw_b = tl.load(q_ptr + c * q_stride_c + row_s * q_stride_r + byte_idx, mask=valid, other=0)
        code = tl.where(is_hi, (raw_b >> 4) & 0x0F, raw_b & 0x0F)
        val = _t_decode_e2m1_scalar(code)

        kb = col_s // 16
        n_cb = kb_pad // 4
        tile_r = row_s // 128
        tile_c = kb // 4
        r_in = row_s % 128
        swiz_off = ((tile_r * n_cb + tile_c) * 32 + (r_in % 32)) * 16 + (r_in // 32) * 4 + (kb % 4)
        s_fp8 = tl.load(s_fp8_ptr + c * s_stride_c + swiz_off, mask=valid, other=0.0)
        scale = s_fp8.to(tl.float32) * g_scale
        return tl.where(valid, val * scale, tl.zeros_like(val))

    @triton.jit(
        do_not_specialize=[
            "n_cols",
            "row_offset",
            "kb_pad",
            "d_in_stride_c",
            "d_in_stride_r",
            "cij_out_stride_c",
            "cij_out_stride_r",
            "aq_stride_c",
            "aq_stride_r",
            "as_stride_c",
            "bq_stride_c",
            "bq_stride_r",
            "bs_stride_c",
            "ab_stride_c",
            "ab_stride_r",
            "bb_stride_c",
            "bb_stride_r",
        ]
    )
    def _diag_w1_epilogue_kernel(
        d_in_ptr,
        cij_out_ptr,
        a_band_ptr,
        b_band_ptr,
        a_q_ptr,
        a_s_fp8_ptr,
        b_q_ptr,
        b_s_fp8_ptr,
        g_a_ptr,
        g_b_ptr,
        n_cols,
        row_offset,
        kb_pad,
        d_in_stride_c,
        d_in_stride_r,
        cij_out_stride_c,
        cij_out_stride_r,
        aq_stride_c,
        aq_stride_r,
        as_stride_c,
        bq_stride_c,
        bq_stride_r,
        bs_stride_c,
        ab_stride_c,
        ab_stride_r,
        bb_stride_c,
        bb_stride_r,
        BLOCK_J: tl.constexpr,
    ):
        """Fused Stage-3 epilogue: read ``d_pad``, rescale by ``g_a*g_b``, add exact w=1 terms, write contiguous ``cij_out``."""
        c = tl.program_id(0).to(tl.int64)
        r = tl.program_id(1).to(tl.int64)
        j_blk = tl.program_id(2).to(tl.int64)

        g_a = tl.load(g_a_ptr + c).to(tl.float32)
        g_b = tl.load(g_b_ptr + c).to(tl.float32)
        g_ab = g_a * g_b
        g_row = r + row_offset

        zeros_j = tl.zeros([BLOCK_J], dtype=tl.int64)
        j_offs = j_blk * BLOCK_J + tl.arange(0, BLOCK_J).to(tl.int64)
        j_mask = j_offs < n_cols

        y = tl.load(d_in_ptr + c * d_in_stride_c + r * d_in_stride_r + j_offs, mask=j_mask, other=0.0).to(tl.float32) * g_ab

        # Term 2 (|i - k| <= 1, any j): sum_{slot=0..2} a_band[c, r, slot] * b_full[c, j, k = i + slot - 1].
        for slot in tl.static_range(3):
            k_pos = g_row + (slot - 1)
            k_ok = (k_pos >= 0) & (k_pos < n_cols)
            a_val = tl.load(a_band_ptr + c * ab_stride_c + r * ab_stride_r + slot, mask=k_ok, other=0.0).to(tl.float32)
            diff_jk = k_pos - j_offs
            in_b_band = j_mask & k_ok & (tl.abs(diff_jk) <= 1)
            b_slot = tl.where(in_b_band, diff_jk + 1, zeros_j)
            b_band_v = tl.load(
                b_band_ptr + c * bb_stride_c + j_offs * bb_stride_r + b_slot, mask=in_b_band, other=0.0
            ).to(tl.float32)
            b_off_v = _decode_packed_at(
                b_q_ptr, b_s_fp8_ptr, c, j_offs, j_mask, zeros_j + k_pos, n_cols, kb_pad,
                bq_stride_c, bq_stride_r, bs_stride_c, g_b,
            )
            b_full_v = tl.where(in_b_band, b_band_v, b_off_v)
            y = y + tl.where(j_mask & k_ok, a_val * b_full_v, tl.zeros_like(y))

        # Term 3 (|j - k| <= 1 and |i - k| > 1): sum_{slot=0..2} a_off[c, r, j + slot - 1] * b_band[c, j, slot].
        r_vec = zeros_j + r
        for slot in tl.static_range(3):
            k_vec = j_offs + (slot - 1)
            k_ok = j_mask & (k_vec >= 0) & (k_vec < n_cols) & (tl.abs(g_row - k_vec) > 1)
            b_val = tl.load(b_band_ptr + c * bb_stride_c + j_offs * bb_stride_r + slot, mask=k_ok, other=0.0).to(tl.float32)
            a_off_v = _decode_packed_at(
                a_q_ptr, a_s_fp8_ptr, c, r_vec, j_mask, k_vec, n_cols, kb_pad,
                aq_stride_c, aq_stride_r, as_stride_c, g_a,
            )
            y = y + tl.where(k_ok, a_off_v * b_val, tl.zeros_like(y))

        tl.store(cij_out_ptr + c * cij_out_stride_c + r * cij_out_stride_r + j_offs, y.to(tl.bfloat16), mask=j_mask)

    @triton.jit(
        do_not_specialize=[
            "r_rows",
            "n_cols",
            "q_cols",
            "n_cb",
            "sxr",
            "sxk",
            "smr",
            "smk",
            "q_stride_c",
            "q_stride_r",
            "s_stride_c",
        ]
    )
    def _project_nvfp4_fused_kernel(
        X,
        SCALE,
        OFFSET,
        W,
        MASK,
        G_SCALE,
        Q_OUT,
        S_SWIZ,
        r_rows,
        n_cols,
        q_cols,
        n_cb,
        sxr,
        sxk,
        sxc,
        smr,
        smk,
        swc,
        swg,
        swn,
        q_stride_c,
        q_stride_r,
        s_stride_c,
        C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        FAST_VAR: tl.constexpr,
        IEEE: tl.constexpr,
    ):
        """Fused Stage-1: LayerNorm -> GLU * mask -> NVFP4 E2M1 pack + 128x4 UE4M3 scale swizzle."""
        r = tl.program_id(0).to(tl.int64)
        kb4 = tl.program_id(1).to(tl.int64)

        r_in = r % 128
        swiz_base = (((r // 128) * n_cb + kb4) * 32 + (r_in % 32)) * 16 + (r_in // 32) * 4
        offs4 = tl.arange(0, 4).to(tl.int64)
        q_bytes = kb4 * 32 + tl.arange(0, 32).to(tl.int64)
        q_mask = q_bytes[None, :] < q_cols

        if r >= r_rows:
            z_q = tl.zeros([BLOCK_N, 32], dtype=tl.uint8)
            z_s = tl.zeros([BLOCK_N, 4], dtype=tl.float32).to(tl.float8e4nv)
            for n0 in range(0, C, BLOCK_N):
                nn64 = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
                tl.store(
                    Q_OUT + nn64[:, None] * q_stride_c + r * q_stride_r + q_bytes[None, :],
                    z_q,
                    mask=q_mask,
                )
                tl.store(
                    S_SWIZ + nn64[:, None] * s_stride_c + swiz_base + offs4[None, :],
                    z_s,
                )
        else:
            kk = kb4 * 64 + tl.arange(0, 64).to(tl.int64)
            k_ok = kk < n_cols
            cc = tl.arange(0, C)
            x_off = r * sxr + kk * sxk
            xn = _g72_layer_norm_rows(X, x_off, k_ok, sxc, SCALE, OFFSET, cc, C, FAST_VAR).to(W.dtype.element_ty)
            keep = tl.load(MASK + r * smr + kk * smk, mask=k_ok, other=0.0).to(tl.float32)
            c_6 = tl.full((), 6.0, dtype=tl.float32)
            kb_offs = kb4 * 4 + offs4

            for n0 in range(0, C, BLOCK_N):
                nn = n0 + tl.arange(0, BLOCK_N)
                nn64 = nn.to(tl.int64)
                wg = tl.load(W + cc[:, None] * swc + nn[None, :] * swn)
                wp = tl.load(W + cc[:, None] * swc + swg + nn[None, :] * swn)
                if IEEE:
                    gate = tl.dot(xn, wg, input_precision="ieee")
                    proj = tl.dot(xn, wp, input_precision="ieee")
                else:
                    gate = tl.dot(xn, wg)
                    proj = tl.dot(xn, wp)
                gate = gate.to(W.dtype.element_ty).to(tl.float32)
                proj = proj.to(W.dtype.element_ty).to(tl.float32)
                val = tl.where(
                    k_ok[:, None],
                    tl.sigmoid(gate) * proj * keep[:, None],
                    tl.zeros([64, BLOCK_N], dtype=tl.float32),
                )

                val_t = tl.trans(val)
                val_4x16 = tl.reshape(val_t, (BLOCK_N, 4, 16))
                amax = tl.max(tl.abs(val_4x16), axis=2)
                g_s = tl.load(G_SCALE + nn).to(tl.float32)
                s_ideal = tl.minimum(tl.div_rn(amax, c_6 * g_s[:, None]), 448.0)
                s_fp8 = s_ideal.to(tl.float8e4nv)
                s_f32 = tl.maximum(s_fp8.to(tl.float32), 2.0**-9)
                is_nz = ((kb_offs[None, :] * 16) < n_cols) & (amax > 0.0)
                s_clean = tl.where(is_nz, s_f32, tl.zeros([BLOCK_N, 4], dtype=tl.float32)).to(tl.float8e4nv)
                s_eff = tl.where(
                    is_nz,
                    s_clean.to(tl.float32) * g_s[:, None],
                    tl.full([BLOCK_N, 4], 1.0, dtype=tl.float32),
                )
                codes = tl.where(
                    is_nz[:, :, None],
                    _t_encode_e2m1(tl.div_rn(val_4x16, s_eff[:, :, None])),
                    tl.zeros([BLOCK_N, 4, 16], dtype=tl.uint8),
                )
                ce, co = tl.split(tl.reshape(codes, (BLOCK_N, 32, 2)))
                packed = (ce | (co << 4)).to(tl.uint8)
                tl.store(
                    Q_OUT + nn64[:, None] * q_stride_c + r * q_stride_r + q_bytes[None, :],
                    packed,
                    mask=q_mask,
                )
                tl.store(
                    S_SWIZ + nn64[:, None] * s_stride_c + swiz_base + offs4[None, :],
                    s_clean,
                )

    @triton.jit(
        do_not_specialize=[
            "M",
            "INNER",
            "sdc",
            "sdo",
            "sxo",
            "sxi",
            "soo",
            "soi",
        ]
    )
    def _epilogue_scaled_nvfp4_kernel(
        D_PAD,
        X,
        LN_SCALE,
        LN_OFFSET,
        CEN_SCALE,
        CEN_OFFSET,
        G_AB,
        WOUT,
        WGATE,
        OUT,
        M,
        INNER,
        sdc,
        sdo,
        sdi,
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
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IEEE: tl.constexpr,
        HAS_RES: tl.constexpr,
        FAST_VAR: tl.constexpr,
    ):
        """Fused Stage-3: direct strided ``D_PAD`` read + ``g_a*g_b`` fold + ``center_norm`` + out_proj + gate + res."""
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = rows < M
        rows64 = rows.to(tl.int64)
        d_off = _g72_row_offsets(rows64, INNER, sdo, sdi)
        x_off = _g72_row_offsets(rows64, INNER, sxo, sxi)
        o_off = _g72_row_offsets(rows64, INNER, soo, soi)
        cc = tl.arange(0, C)
        cc64 = cc.to(tl.int64)

        t = tl.load(
            D_PAD + cc64[None, :] * sdc + d_off[:, None],
            mask=row_ok[:, None],
            other=0.0,
        ).to(tl.float32)
        t = t * tl.load(G_AB + cc).to(tl.float32)[None, :]

        mean = tl.sum(t, 1) / C
        if FAST_VAR:
            var = tl.sum(t * t, 1) / C - mean * mean
        else:
            dev = t - mean[:, None]
            var = tl.sum(dev * dev, 1) / C
        t = (t - mean[:, None]) / tl.sqrt(var + LAYER_NORM_EPS)[:, None]
        t = t * tl.load(CEN_SCALE + cc).to(tl.float32)[None, :] + tl.load(CEN_OFFSET + cc).to(tl.float32)[None, :]
        t = t.to(WOUT.dtype.element_ty)

        xn = _g72_layer_norm_rows(X, x_off, row_ok, sxc, LN_SCALE, LN_OFFSET, cc, C, FAST_VAR).to(
            WGATE.dtype.element_ty
        )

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
            proj = proj.to(OUT.dtype.element_ty).to(tl.float32)
            gate = gate.to(OUT.dtype.element_ty).to(tl.float32)
            y = (proj * tl.sigmoid(gate)).to(OUT.dtype.element_ty)
            if HAS_RES:
                r = tl.load(X + x_off[:, None] + nn[None, :] * sxc, mask=row_ok[:, None], other=0.0)
                y = (r.to(tl.float32) + y.to(tl.float32)).to(OUT.dtype.element_ty)
            tl.store(OUT + o_off[:, None] + nn[None, :] * soc, y, mask=row_ok[:, None])


@torch.no_grad()
def pack_operand_nvfp4_w1_triton(
    x: torch.Tensor,
    *,
    row_offset: int,
    n_total: int,
    q_out: torch.Tensor | None = None,
    s_swiz_out: torch.Tensor | None = None,
    band_out: torch.Tensor | None = None,
    row_amax_buf: torch.Tensor | None = None,
    excise_w1: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused zero-temp Stage-1: pack ``x [C, R, N]`` -> ``(q_pack, s_swiz, g_scale, x_band)`` on GPU."""
    c, rb, _ = x.shape
    k_pad = round_up(n_total, 32)
    r_pad, kb_pad = nvfp4_scale_shape(rb, k_pad)

    # Zero-temp Triton per-row amax: [C, rb] fp32 is only 4 MiB even at N = 8,256.
    row_amax = (
        row_amax_buf[:c, :rb]
        if (row_amax_buf is not None and row_amax_buf.shape[0] >= c and row_amax_buf.shape[1] >= rb)
        else torch.empty((c, rb), device=x.device, dtype=torch.float32)
    )
    _row_off_amax_w1_kernel[(c, rb)](
        x,
        row_amax,
        n_total,
        int(row_offset),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        row_amax.stride(0),
        BLOCK_K=256,
        EXCISE_W1=bool(excise_w1),
        num_warps=4,
    )
    g_amax = row_amax.amax(dim=1)
    g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30).contiguous()

    if q_out is None:
        q_out = torch.empty((c, r_pad, k_pad // 2), device=x.device, dtype=torch.uint8)
    if s_swiz_out is None:
        s_swiz_out = torch.empty((c, r_pad, kb_pad), device=x.device, dtype=torch.uint8)
    if band_out is None:
        band_out = (
            torch.empty((c, rb, BAND_SLOTS), device=x.device, dtype=torch.bfloat16)
            if excise_w1
            else torch.empty((1, 1, BAND_SLOTS), device=x.device, dtype=torch.bfloat16)
        )

    block_kb = 8
    grid = (c, r_pad, (kb_pad + block_kb - 1) // block_kb)
    _pack_swizzle_nvfp4_w1_kernel[grid](
        x,
        g_scale,
        q_out,
        s_swiz_out.view(torch.float8_e4m3fn),
        band_out,
        rb,
        n_total,
        k_pad,
        r_pad,
        kb_pad,
        int(row_offset),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        s_swiz_out.stride(0),
        band_out.stride(0),
        band_out.stride(1),
        BLOCK_KB=block_kb,
        EXCISE_W1=bool(excise_w1),
        num_warps=2,
    )
    return q_out, s_swiz_out, g_scale, band_out


@torch.no_grad()
def apply_diag_w1_epilogue_triton(
    d_in: torch.Tensor,
    cij_out: torch.Tensor,
    a_band: torch.Tensor,
    b_band: torch.Tensor,
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q: torch.Tensor,
    b_s: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    *,
    row_offset: int,
    n_total: int,
) -> torch.Tensor:
    """Fused Stage-3 epilogue reading ``d_in [C, >=rb, >=N]`` and writing contiguous ``cij_out [C, rb, N]``."""
    c, rb, n = cij_out.shape
    kb_pad = int(a_s.shape[2])
    block_j = 64
    grid = (c, rb, (n + block_j - 1) // block_j)
    _diag_w1_epilogue_kernel[grid](
        d_in,
        cij_out,
        a_band,
        b_band,
        a_q,
        a_s.view(torch.float8_e4m3fn),
        b_q,
        b_s.view(torch.float8_e4m3fn),
        g_a,
        g_b,
        n_total,
        int(row_offset),
        kb_pad,
        d_in.stride(0),
        d_in.stride(1),
        cij_out.stride(0),
        cij_out.stride(1),
        a_q.stride(0),
        a_q.stride(1),
        a_s.stride(0),
        b_q.stride(0),
        b_q.stride(1),
        b_s.stride(0),
        a_band.stride(0),
        a_band.stride(1),
        b_band.stride(0),
        b_band.stride(1),
        BLOCK_J=block_j,
        num_warps=4,
    )
    return cij_out


def _as_fp32_contig(t: torch.Tensor) -> torch.Tensor:
    return t if (t.dtype == torch.float32 and t.is_contiguous()) else t.float().contiguous()


@torch.no_grad()
def project_nvfp4_fused_triton(
    x: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    glu: torch.Tensor,
    mask: torch.Tensor,
    g_scale: torch.Tensor,
    *,
    outgoing: bool,
    fast_variance: bool = True,
    q_out: torch.Tensor | None = None,
    s_swiz_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Stage-1: ``LayerNorm + GLU + mask -> NVFP4 E2M1 + 128x4 UE4M3 swizzle`` with zero BF16 operand."""
    if not _triton_available():
        raise RuntimeError("project_nvfp4_fused_triton requires Triton and CUDA")
    if x.device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("project_nvfp4_fused_triton requires CUDA tensors or TRITON_INTERPRET=1")
    if x.ndim != 3:
        raise ValueError(f"expected 3D x [D0, D1, C], got {tuple(x.shape)}")
    c = int(x.shape[2])
    if c < constants.DOT_MIN_SIZE or c > constants.TRIMUL_CHANNEL_CHUNK or (c & (c - 1)) != 0:
        raise ValueError(f"fused NVFP4 Stage-1 requires power-of-2 C in [16, 128], got {c}")
    if tuple(glu.shape) != (c, 2, c):
        raise ValueError(f"expected glu shape {(c, 2, c)}, got {tuple(glu.shape)}")
    if tuple(g_scale.shape) != (c,):
        raise ValueError(f"expected g_scale shape {(c,)}, got {tuple(g_scale.shape)}")

    if outgoing:
        r_rows, n_cols = int(x.shape[0]), int(x.shape[1])
        sxr, sxk, sxc = x.stride(0), x.stride(1), x.stride(2)
        smr, smk = mask.stride(0), mask.stride(1)
    else:
        r_rows, n_cols = int(x.shape[1]), int(x.shape[0])
        sxr, sxk, sxc = x.stride(1), x.stride(0), x.stride(2)
        smr, smk = mask.stride(1), mask.stride(0)

    k_pad = round_up(n_cols, 32)
    q_cols = k_pad // 2
    r_pad, kb_pad = nvfp4_scale_shape(r_rows, k_pad)
    n_cb = kb_pad // 4

    if q_out is None:
        q_out = torch.empty((c, r_pad, q_cols), device=x.device, dtype=torch.uint8)
    elif tuple(q_out.shape) != (c, r_pad, q_cols) or q_out.stride(2) != 1:
        raise ValueError(
            f"expected q_out shape {(c, r_pad, q_cols)} with stride(2)==1, got {tuple(q_out.shape)} {q_out.stride()}"
        )
    if s_swiz_out is None:
        s_swiz_out = torch.empty((c, r_pad, kb_pad), device=x.device, dtype=torch.uint8)
    elif tuple(s_swiz_out.shape) != (c, r_pad, kb_pad) or s_swiz_out.stride(2) != 1:
        raise ValueError(
            f"expected s_swiz_out shape {(c, r_pad, kb_pad)} with stride(2)==1, "
            f"got {tuple(s_swiz_out.shape)} {s_swiz_out.stride()}"
        )

    ieee = x.dtype == torch.float32
    block_n = min(32 if ieee else 64, c)
    grid = (r_pad, n_cb)
    # 1 pipeline stage keeps xn + wg + wp + val_t scratch <= 64 KiB (fits SM89/SM120 99 KiB smem cap).
    _project_nvfp4_fused_kernel[grid](
        x,
        _as_fp32_contig(ln_scale),
        _as_fp32_contig(ln_offset),
        glu,
        mask,
        _as_fp32_contig(g_scale),
        q_out,
        s_swiz_out.view(torch.float8_e4m3fn),
        r_rows,
        n_cols,
        q_cols,
        n_cb,
        sxr,
        sxk,
        sxc,
        smr,
        smk,
        glu.stride(0),
        glu.stride(1),
        glu.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        s_swiz_out.stride(0),
        C=c,
        BLOCK_N=block_n,
        FAST_VAR=bool(fast_variance),
        IEEE=ieee,
        num_warps=4,
        num_stages=1,
    )
    return q_out, s_swiz_out


@torch.no_grad()
def epilogue_scaled_nvfp4_triton(
    d_pad: torch.Tensor,
    x: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    center_scale: torch.Tensor,
    center_offset: torch.Tensor,
    w_out: torch.Tensor,
    w_gate: torch.Tensor,
    g_ab: torch.Tensor,
    out: torch.Tensor,
    residual: bool,
    *,
    outgoing: bool,
    fast_variance: bool = True,
) -> torch.Tensor:
    """Fused Stage-3: direct strided ``d_pad`` read with ``g_a*g_b`` folded into ``center_norm + out_proj + gate + res``."""
    if not _triton_available():
        raise RuntimeError("epilogue_scaled_nvfp4_triton requires Triton and CUDA")
    if x.device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("epilogue_scaled_nvfp4_triton requires CUDA tensors or TRITON_INTERPRET=1")
    if x.ndim != 3 or tuple(out.shape) != tuple(x.shape):
        raise ValueError(f"expected matching 3D x and out, got {tuple(x.shape)} vs {tuple(out.shape)}")
    c = int(x.shape[2])
    if c < constants.DOT_MIN_SIZE or c > constants.TRIMUL_CHANNEL_CHUNK or (c & (c - 1)) != 0:
        raise ValueError(f"fused NVFP4 Stage-3 requires power-of-2 C in [16, 128], got {c}")

    if outgoing:
        rb, n_total = int(x.shape[0]), int(x.shape[1])
        sxo, sxi, sxc = x.stride(0), x.stride(1), x.stride(2)
        soo, soi, soc = out.stride(0), out.stride(1), out.stride(2)
    else:
        n_total, rb = int(x.shape[0]), int(x.shape[1])
        sxo, sxi, sxc = x.stride(1), x.stride(0), x.stride(2)
        soo, soi, soc = out.stride(1), out.stride(0), out.stride(2)

    if (
        d_pad.ndim != 3
        or int(d_pad.shape[0]) != c
        or int(d_pad.shape[1]) < rb
        or int(d_pad.shape[2]) < n_total
        or d_pad.stride(2) != 1
    ):
        raise ValueError(
            f"expected d_pad [C={c}, >={rb}, >={n_total}] with stride(2)==1, "
            f"got {tuple(d_pad.shape)} strides {d_pad.stride()}"
        )
    if tuple(g_ab.shape) != (c,):
        raise ValueError(f"expected g_ab shape {(c,)}, got {tuple(g_ab.shape)}")

    ieee = x.dtype == torch.float32
    block_m = 32 if ieee else 64
    block_n = min(32 if ieee else 64, c)
    m = rb * n_total
    grid = ((m + block_m - 1) // block_m,)
    # 1 pipeline stage keeps t + xn + wo + wg <= 64 KiB with 64x64 tiles (fits SM89/SM120 99 KiB smem cap).
    _epilogue_scaled_nvfp4_kernel[grid](
        d_pad,
        x,
        _as_fp32_contig(ln_scale),
        _as_fp32_contig(ln_offset),
        _as_fp32_contig(center_scale),
        _as_fp32_contig(center_offset),
        _as_fp32_contig(g_ab),
        w_out,
        w_gate,
        out,
        m,
        n_total,
        d_pad.stride(0),
        d_pad.stride(1),
        d_pad.stride(2),
        sxo,
        sxi,
        sxc,
        w_out.stride(0),
        w_out.stride(1),
        w_gate.stride(0),
        w_gate.stride(1),
        soo,
        soi,
        soc,
        C=c,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IEEE=ieee,
        HAS_RES=bool(residual),
        FAST_VAR=bool(fast_variance),
        num_warps=4,
        num_stages=1,
    )
    return out


# ------------------------------------------------------------------ Full-Op NVFP4 TriMul Runner


class NVFP4TriMulRunner:
    """Full 3-stage NVFP4 ``TriangleMultiplication`` (DiagExcised w=1, pure-bulk, or fused pure-bulk)."""

    def __init__(
        self,
        w: TriangleMultiplicationWeights,
        act_template: torch.Tensor,
        *,
        dispatch_mode: str,
        band_rows: int,
        outgoing: bool,
        ext: Any | None,
        workspace: torch.Tensor,
        fast_variance: bool = True,
        use_out_kwarg: bool = False,
        excise_w1: bool = True,
        fused_stages: bool = False,
    ) -> None:
        if fused_stages and excise_w1:
            raise ValueError("fused_stages=True requires pure-bulk mode (excise_w1=False)")
        self.w = w
        self.dispatch_mode = dispatch_mode
        self.n = int(act_template.shape[0])
        self.c = int(act_template.shape[2])
        self.band_rows = min(int(band_rows), self.n)
        self.outgoing = bool(outgoing)
        self.excise_w1 = bool(excise_w1)
        self.fused_stages = bool(fused_stages)
        self.fast_variance = bool(fast_variance)
        self.ext = ext
        self.workspace = workspace
        self.use_out_kwarg = bool(use_out_kwarg)
        self.device = act_template.device
        self.stages = TriangleMultiplicationStages(
            w, act_template, contraction="cublas", fast_variance=fast_variance, backend="triton"
        )
        self.k_pad = round_up(self.n, 32)
        self.n_pad, self.kb_pad = nvfp4_scale_shape(self.n, self.k_pad)
        self._plans: dict[int, int] = {}
        self._torch_dispatchers: dict[int, TorchScaledMMDispatcher] = {}
        self._static_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._cij_bufs: dict[int, torch.Tensor] = {}

        # Pre-allocate persistent NVFP4 b buffers once per runner (mirrors shipping b allocation).
        self.b_q = torch.empty((self.c, self.n_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
        self.b_s = torch.empty((self.c, self.n_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
        self.b_band = (
            torch.empty((self.c, self.n, BAND_SLOTS), device=self.device, dtype=torch.bfloat16)
            if self.excise_w1
            else torch.empty((1, 1, BAND_SLOTS), device=self.device, dtype=torch.bfloat16)
        )
        self._row_amax_buf = (
            None
            if self.fused_stages
            else torch.empty((self.c, self.n), device=self.device, dtype=torch.float32)
        )
        if self.fused_stages:
            self._g_a = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 0::2]).to(
                self.device
            )
            self._g_b = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 1::2]).to(
                self.device
            )
            self._g_ab = (self._g_a * self._g_b).contiguous()
            self._ln_scale_f = w.ln_scale.to(device=self.device, dtype=torch.float32).contiguous()
            self._ln_offset_f = w.ln_offset.to(device=self.device, dtype=torch.float32).contiguous()
            self._center_scale_f = w.center_scale.to(device=self.device, dtype=torch.float32).contiguous()
            self._center_offset_f = w.center_offset.to(device=self.device, dtype=torch.float32).contiguous()

    def _get_buffers(self, rb: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        r_pad = round_up(rb, 128)
        if r_pad not in self._static_bufs:
            a_q = torch.empty((self.c, r_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
            a_s = torch.empty((self.c, r_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
            d_pad = torch.empty((self.c, r_pad, self.n_pad), device=self.device, dtype=torch.bfloat16)
            self._static_bufs[r_pad] = (a_q, a_s, d_pad)
        a_q, a_s, d_pad = self._static_bufs[r_pad]
        if self.fused_stages:
            return a_q, a_s, d_pad, None
        d_slice = d_pad[:, :rb, : self.n]
        if d_slice.is_contiguous():
            cij_out = d_slice
        else:
            if rb not in self._cij_bufs:
                self._cij_bufs[rb] = torch.empty((self.c, rb, self.n), device=self.device, dtype=torch.bfloat16)
            cij_out = self._cij_bufs[rb]
        return a_q, a_s, d_pad, cij_out

    def _contract(self, a_q: torch.Tensor, a_s: torch.Tensor, d_pad: torch.Tensor) -> None:
        r_pad = int(a_q.shape[1])
        m, n, k = r_pad, self.n_pad, self.k_pad
        if self.dispatch_mode == "nvfp4_cublaslt_batched":
            assert self.ext is not None
            if r_pad not in self._plans:
                self._plans[r_pad] = int(
                    self.ext.create_batched_plan(
                        self.c, m, n, k, "bf16", n * k, m * k, m * n, self.b_s, a_s, int(self.workspace.nbytes)
                    )
                )
            self.ext.run_batched_plan(self._plans[r_pad], self.b_q, a_q, self.b_s, a_s, d_pad, self.workspace)
        elif self.dispatch_mode in ("nvfp4_cublaslt_cached_loop", "nvfp4_cublaslt_4stream"):
            assert self.ext is not None
            n_streams = 4 if self.dispatch_mode == "nvfp4_cublaslt_4stream" else 1
            ws_per = int(self.workspace.nbytes) // n_streams
            if r_pad not in self._plans:
                self._plans[r_pad] = int(
                    self.ext.create_channel_plan(m, n, k, "bf16", n_streams, self.b_s[0], a_s[0], ws_per)
                )
            self.ext.run_channel_loop(
                self._plans[r_pad],
                self.c,
                self.b_q,
                a_q,
                self.b_s,
                a_s,
                d_pad,
                self.workspace,
                self.b_q[0].nbytes,
                a_q[0].nbytes,
                self.b_s[0].nbytes,
                a_s[0].nbytes,
                d_pad[0].nbytes,
            )
        elif self.dispatch_mode in ("nvfp4_torch_scaled_mm_loop", "nvfp4_torch_scaled_mm_graphed"):
            if r_pad not in self._torch_dispatchers:
                self._torch_dispatchers[r_pad] = TorchScaledMMDispatcher(
                    self.c,
                    m,
                    n,
                    k,
                    self.device,
                    graphed=(self.dispatch_mode == "nvfp4_torch_scaled_mm_graphed"),
                    use_out_kwarg=self.use_out_kwarg,
                )
            self._torch_dispatchers[r_pad].run(a_q, self.b_q, a_s, self.b_s, d_pad)
        else:
            raise ValueError(f"unknown dispatch_mode {self.dispatch_mode!r}")

    @torch.no_grad()
    def run(self, act: torch.Tensor, pair_mask: torch.Tensor, *, residual: bool = True) -> torch.Tensor:
        mask_t = pair_mask.to(act.dtype)
        if self.fused_stages:
            project_nvfp4_fused_triton(
                act,
                self._ln_scale_f,
                self._ln_offset_f,
                self.stages.glu_b,
                mask_t,
                self._g_b,
                outgoing=self.outgoing,
                fast_variance=self.fast_variance,
                q_out=self.b_q,
                s_swiz_out=self.b_s,
            )
            out = act if residual else torch.empty_like(act)
            for r0 in range(0, self.n, self.band_rows):
                rb = min(self.band_rows, self.n - r0)
                if self.outgoing:
                    rows, dest, m_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
                else:
                    rows, dest, m_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
                a_q, a_s, d_pad, _ = self._get_buffers(rb)
                project_nvfp4_fused_triton(
                    rows,
                    self._ln_scale_f,
                    self._ln_offset_f,
                    self.stages.glu_a,
                    m_rows,
                    self._g_a,
                    outgoing=self.outgoing,
                    fast_variance=self.fast_variance,
                    q_out=a_q,
                    s_swiz_out=a_s,
                )
                self._contract(a_q, a_s, d_pad)
                epilogue_scaled_nvfp4_triton(
                    d_pad,
                    rows,
                    self._ln_scale_f,
                    self._ln_offset_f,
                    self._center_scale_f,
                    self._center_offset_f,
                    self.stages.w_out,
                    self.stages.w_gating,
                    self._g_ab,
                    dest,
                    residual,
                    outgoing=self.outgoing,
                    fast_variance=self.fast_variance,
                )
            return out

        # Stage 1 for b: compute operand b and pack into persistent NVFP4 b_q/b_s/b_band.
        b_bf16 = self.stages.operand(act, mask_t).view(self.c, self.n, self.n)
        b_src = b_bf16 if self.outgoing else b_bf16.transpose(1, 2).contiguous()
        _, _, g_b, _ = pack_operand_nvfp4_w1_triton(
            b_src,
            row_offset=0,
            n_total=self.n,
            q_out=self.b_q,
            s_swiz_out=self.b_s,
            band_out=self.b_band,
            row_amax_buf=self._row_amax_buf,
            excise_w1=self.excise_w1,
        )
        del b_bf16, b_src

        out = act if residual else torch.empty_like(act)
        for r0 in range(0, self.n, self.band_rows):
            rb = min(self.band_rows, self.n - r0)
            if self.outgoing:
                rows, dest, m_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
                a_bf16 = self.stages.operand_a(rows, m_rows).view(self.c, rb, self.n)
            else:
                rows, dest, m_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
                a_bf16 = self.stages.operand_a(rows, m_rows).view(self.c, self.n, rb).transpose(1, 2).contiguous()

            a_q, a_s, d_pad, cij_out = self._get_buffers(rb)
            assert cij_out is not None
            _, _, g_a, a_band = pack_operand_nvfp4_w1_triton(
                a_bf16,
                row_offset=r0,
                n_total=self.n,
                q_out=a_q,
                s_swiz_out=a_s,
                row_amax_buf=self._row_amax_buf,
                excise_w1=self.excise_w1,
            )
            del a_bf16

            self._contract(a_q, a_s, d_pad)
            if self.excise_w1:
                apply_diag_w1_epilogue_triton(
                    d_pad,
                    cij_out,
                    a_band,
                    self.b_band,
                    a_q,
                    a_s,
                    self.b_q,
                    self.b_s,
                    g_a,
                    g_b,
                    row_offset=r0,
                    n_total=self.n,
                )
            else:
                scale = (g_a * g_b).to(cij_out.dtype).view(self.c, 1, 1)
                torch.mul(d_pad[:, :rb, : self.n], scale, out=cij_out)
            cij_epi = cij_out if self.outgoing else cij_out.transpose(1, 2).contiguous()
            self.stages._epilogue(cij_epi, rows, dest, residual)
            del a_band, cij_epi
        return out

    @torch.no_grad()
    def run_timed_stages(
        self, act: torch.Tensor, pair_mask: torch.Tensor, *, residual: bool = True
    ) -> dict[str, float]:
        """Run one full pass recording CUDA-event milliseconds for every stage."""
        def _mark() -> torch.cuda.Event:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev

        events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        mask_t = pair_mask.to(act.dtype)

        if self.fused_stages:
            e0 = _mark()
            project_nvfp4_fused_triton(
                act,
                self._ln_scale_f,
                self._ln_offset_f,
                self.stages.glu_b,
                mask_t,
                self._g_b,
                outgoing=self.outgoing,
                fast_variance=self.fast_variance,
                q_out=self.b_q,
                s_swiz_out=self.b_s,
            )
            e1 = _mark()
            events.append(("stage1_b_proj_ms", e0, e1))

            out = act if residual else torch.empty_like(act)
            for r0 in range(0, self.n, self.band_rows):
                rb = min(self.band_rows, self.n - r0)
                if self.outgoing:
                    rows, dest, m_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
                else:
                    rows, dest, m_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]

                a_q, a_s, d_pad, _ = self._get_buffers(rb)
                e0 = _mark()
                project_nvfp4_fused_triton(
                    rows,
                    self._ln_scale_f,
                    self._ln_offset_f,
                    self.stages.glu_a,
                    m_rows,
                    self._g_a,
                    outgoing=self.outgoing,
                    fast_variance=self.fast_variance,
                    q_out=a_q,
                    s_swiz_out=a_s,
                )
                e1 = _mark()
                events.append(("stage1_a_proj_ms", e0, e1))

                e0 = _mark()
                self._contract(a_q, a_s, d_pad)
                e1 = _mark()
                events.append(("stage2_contract_ms", e0, e1))

                e0 = _mark()
                epilogue_scaled_nvfp4_triton(
                    d_pad,
                    rows,
                    self._ln_scale_f,
                    self._ln_offset_f,
                    self._center_scale_f,
                    self._center_offset_f,
                    self.stages.w_out,
                    self.stages.w_gating,
                    self._g_ab,
                    dest,
                    residual,
                    outgoing=self.outgoing,
                    fast_variance=self.fast_variance,
                )
                e1 = _mark()
                events.append(("stage3_out_epilogue_ms", e0, e1))
        else:
            e0 = _mark()
            b_bf16 = self.stages.operand(act, mask_t).view(self.c, self.n, self.n)
            b_src = b_bf16 if self.outgoing else b_bf16.transpose(1, 2).contiguous()
            e1 = _mark()
            events.append(("stage1_b_proj_ms", e0, e1))

            e0 = _mark()
            _, _, g_b, _ = pack_operand_nvfp4_w1_triton(
                b_src,
                row_offset=0,
                n_total=self.n,
                q_out=self.b_q,
                s_swiz_out=self.b_s,
                band_out=self.b_band,
                row_amax_buf=self._row_amax_buf,
                excise_w1=self.excise_w1,
            )
            e1 = _mark()
            events.append(("stage1_b_pack_ms", e0, e1))
            del b_bf16, b_src

            out = act if residual else torch.empty_like(act)
            for r0 in range(0, self.n, self.band_rows):
                rb = min(self.band_rows, self.n - r0)
                e0 = _mark()
                if self.outgoing:
                    rows, dest, m_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
                    a_bf16 = self.stages.operand_a(rows, m_rows).view(self.c, rb, self.n)
                else:
                    rows, dest, m_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
                    a_bf16 = self.stages.operand_a(rows, m_rows).view(self.c, self.n, rb).transpose(1, 2).contiguous()
                e1 = _mark()
                events.append(("stage1_a_proj_ms", e0, e1))

                a_q, a_s, d_pad, cij_out = self._get_buffers(rb)
                assert cij_out is not None
                e0 = _mark()
                _, _, g_a, a_band = pack_operand_nvfp4_w1_triton(
                    a_bf16,
                    row_offset=r0,
                    n_total=self.n,
                    q_out=a_q,
                    s_swiz_out=a_s,
                    row_amax_buf=self._row_amax_buf,
                    excise_w1=self.excise_w1,
                )
                e1 = _mark()
                events.append(("stage1_a_pack_ms", e0, e1))
                del a_bf16

                e0 = _mark()
                self._contract(a_q, a_s, d_pad)
                e1 = _mark()
                events.append(("stage2_contract_ms", e0, e1))

                e0 = _mark()
                if self.excise_w1:
                    apply_diag_w1_epilogue_triton(
                        d_pad,
                        cij_out,
                        a_band,
                        self.b_band,
                        a_q,
                        a_s,
                        self.b_q,
                        self.b_s,
                        g_a,
                        g_b,
                        row_offset=r0,
                        n_total=self.n,
                    )
                else:
                    scale = (g_a * g_b).to(cij_out.dtype).view(self.c, 1, 1)
                    torch.mul(d_pad[:, :rb, : self.n], scale, out=cij_out)
                e1 = _mark()
                events.append(("stage3_post_contract_ms", e0, e1))

                e0 = _mark()
                cij_epi = cij_out if self.outgoing else cij_out.transpose(1, 2).contiguous()
                self.stages._epilogue(cij_epi, rows, dest, residual)
                e1 = _mark()
                events.append(("stage3_out_epilogue_ms", e0, e1))
                del a_band, cij_epi

        torch.cuda.synchronize(self.device)
        totals: dict[str, float] = {
            "stage1_b_proj_ms": 0.0,
            "stage1_b_pack_ms": 0.0,
            "stage1_a_proj_ms": 0.0,
            "stage1_a_pack_ms": 0.0,
            "stage2_contract_ms": 0.0,
            "stage3_post_contract_ms": 0.0,
            "stage3_out_epilogue_ms": 0.0,
        }
        for key, ev0, ev1 in events:
            totals[key] += float(ev0.elapsed_time(ev1))
        totals["stage_sum_ms"] = sum(totals.values())
        return totals

    def close(self) -> None:
        if self.ext is not None:
            for pid in self._plans.values():
                try:
                    self.ext.destroy_plan(pid)
                except Exception:
                    pass
        self._plans.clear()
        for disp in self._torch_dispatchers.values():
            disp.close()
        self._torch_dispatchers.clear()
        self._static_bufs.clear()
        self._cij_bufs.clear()


# ------------------------------------------------------------------ Real AF3 Block-0 Input Extraction


class _CaptureBlock0Done(Exception):
    """Control-flow sentinel stopping ``AF3Model.run_trunk`` right at Pairformer block 0."""


def _bind_block0_trimul_weights(
    params: OfficialParams,
    device: torch.device,
) -> tuple[TriangleMultiplicationWeights, TriangleMultiplicationWeights]:
    pf0 = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, 0)
    w_out_raw = af3_bind.triangle_multiplication(pf0.child("triangle_multiplication_outgoing"))
    w_in_raw = af3_bind.triangle_multiplication(pf0.child("triangle_multiplication_incoming"))

    def _to_dev(w: TriangleMultiplicationWeights) -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=w.ln_scale.to(device=device, dtype=torch.bfloat16).contiguous(),
            ln_offset=w.ln_offset.to(device=device, dtype=torch.bfloat16).contiguous(),
            w_gate=w.w_gate.to(device=device, dtype=torch.bfloat16).contiguous(),
            w_projection=w.w_projection.to(device=device, dtype=torch.bfloat16).contiguous(),
            center_scale=w.center_scale.to(device=device, dtype=torch.bfloat16).contiguous(),
            center_offset=w.center_offset.to(device=device, dtype=torch.bfloat16).contiguous(),
            w_output=w.w_output.to(device=device, dtype=torch.bfloat16).contiguous(),
            w_gating=w.w_gating.to(device=device, dtype=torch.bfloat16).contiguous(),
        )

    return _to_dev(w_out_raw), _to_dev(w_in_raw)


def extract_af3_block0_input(
    params: OfficialParams,
    config: OfficialAF3Config,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, TriangleMultiplicationWeights, TriangleMultiplicationWeights]:
    """Run AF3 evoformer embedding + MSA stack once and capture exact Pairformer block-0 inputs."""
    w_out, w_in = _bind_block0_trimul_weights(params, device)
    if device.type == "cuda":
        fast_policy = FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
        model = AF3Model(
            params,
            config,
            AF3PrecisionPolicy("official"),
            fast_policy=fast_policy,
            offload_whole_template=True,
            offload_whole_trunk=False,
        )
    else:
        model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=None)

    captured: dict[str, torch.Tensor] = {}

    def _capture_pf_stack(params_, pair, single, pair_mask, seq_mask, *args, **kwargs):
        del params_, single, seq_mask, args, kwargs
        captured["act"] = pair.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        captured["pair_mask"] = (pair_mask > 0.5).to(device=device, dtype=torch.bool).contiguous()
        raise _CaptureBlock0Done

    model.trunk_ops = dataclasses.replace(model.trunk_ops, pairformer_stack=_capture_pf_stack)
    gathers = model.atom_gathers(batch)
    with torch.no_grad(), contextlib.suppress(_CaptureBlock0Done):
        model.run_trunk(
            batch,
            num_recycles=0,
            generator=torch.Generator("cpu").manual_seed(seed),
            gathers=gathers,
        )
    if "act" not in captured:
        raise RuntimeError("AF3 block-0 capture hook was not invoked during run_trunk")
    act = captured["act"]
    pair_mask = captured["pair_mask"]
    captured.clear()
    del model, gathers
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return act, pair_mask, w_out, w_in


def load_real_af3_block0_input(
    case_dir: Path,
    weights_path: Path | None,
    device: torch.device,
    *,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, TriangleMultiplicationWeights, TriangleMultiplicationWeights]:
    """Load real AF3 weights + prepared batch and extract exact Pairformer block-0 inputs."""
    wpath = e2e_driver._resolve_weights_path("af3", weights_path)
    if wpath is None or not wpath.is_file():
        raise FileNotFoundError(f"Missing AF3 weights (set --weights or STREAMFOLD_AF3_WEIGHTS): {wpath}")
    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    bpath = case_spec.batch_for("af3")
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"Missing af3 batch under {case_dir}: {bpath}")

    params = load_af3_params(wpath).to(device=device)
    config = OfficialAF3Config()
    batch, _, _ = e2e_driver._load_batch_from_path("af3", bpath, device)
    try:
        return extract_af3_block0_input(params, config, batch, device, seed=seed)
    finally:
        del params, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def make_synthetic_trimul_input(
    n: int,
    device: torch.device,
    *,
    c: int = 128,
    seed: int = 72,
) -> tuple[torch.Tensor, torch.Tensor, TriangleMultiplicationWeights, TriangleMultiplicationWeights]:
    """Deterministic synthetic ``TriMul`` inputs with realistic covalent-band diagonal spikes."""
    gen = torch.Generator(device="cpu").manual_seed(seed + n)
    act = (0.4 * torch.randn((n, n, c), generator=gen, dtype=torch.float32)).to(device=device, dtype=torch.bfloat16)
    idx = torch.arange(n, device=device)
    act[idx, idx] *= 18.0
    if n > 1:
        act[idx[:-1], idx[1:]] *= 6.0
        act[idx[1:], idx[:-1]] *= 6.0
    pair_mask = torch.ones((n, n), device=device, dtype=torch.bool)

    def _mk_w(offset: int) -> TriangleMultiplicationWeights:
        g = torch.Generator(device="cpu").manual_seed(seed + offset)
        sc = 1.0 / math.sqrt(c)
        return TriangleMultiplicationWeights(
            ln_scale=torch.ones(c, dtype=torch.bfloat16, device=device),
            ln_offset=torch.zeros(c, dtype=torch.bfloat16, device=device),
            w_gate=(sc * torch.randn((c, 2 * c), generator=g)).to(device=device, dtype=torch.bfloat16),
            w_projection=(sc * torch.randn((c, 2 * c), generator=g)).to(device=device, dtype=torch.bfloat16),
            center_scale=torch.ones(c, dtype=torch.bfloat16, device=device),
            center_offset=torch.zeros(c, dtype=torch.bfloat16, device=device),
            w_output=(sc * torch.randn((c, c), generator=g)).to(device=device, dtype=torch.bfloat16),
            w_gating=(sc * torch.randn((c, c), generator=g)).to(device=device, dtype=torch.bfloat16),
        )

    return act, pair_mask, _mk_w(101), _mk_w(202)


# ------------------------------------------------------------------ Hard Stage 0 Stop-Rule Evaluator


def evaluate_trimul_stage0_verdict(trimul_report: dict[str, Any]) -> dict[str, Any]:
    """Hard Gate 72 Stage 0 TriMul GO/NO-GO rules (4k >= 1.25x, 8k >= 1.40x vs fastest BF16)."""
    reasons: list[str] = []
    cases = trimul_report.get("cases", {})
    if not cases:
        return {"verdict": "NO-GO", "reasons": ["no_trimul_cases_measured"]}

    best_by_len: dict[str, dict[str, Any]] = {}
    for ckey, crec in cases.items():
        n_tok = int(crec.get("tokens", 0))
        bf16_ms = crec.get("fastest_bf16_median_ms")
        if bf16_ms is None or float(bf16_ms) <= 0.0:
            reasons.append(f"{ckey}: invalid fastest_bf16_median_ms={bf16_ms}")
            continue
        best_spd = 0.0
        best_arm = None
        best_band = None
        for bkey, brec in crec.get("band_sweep", {}).items():
            for cname, cre in brec.get("candidates", {}).items():
                if cre.get("status") != "ok":
                    continue
                med = float(cre.get("median_ms", 0.0))
                if med <= 0.0:
                    reasons.append(f"{ckey}/{bkey}/{cname}: zero median_ms")
                    continue
                if not cre.get("deterministic_5x", False):
                    reasons.append(f"{ckey}/{bkey}/{cname}: nondeterministic")
                    continue
                if not cre.get("parity_ok", False):
                    continue
                spd = float(bf16_ms) / med
                if spd > best_spd:
                    best_spd = spd
                    best_arm = cname
                    best_band = bkey
        best_by_len[ckey] = {
            "tokens": n_tok,
            "fastest_bf16_ms": float(bf16_ms),
            "best_candidate": best_arm,
            "best_band": best_band,
            "best_speedup": round(best_spd, 4),
        }
        if 3500 <= n_tok <= 4600 and best_spd < 1.25:
            reasons.append(f"{ckey} (N={n_tok}): best speedup {best_spd:.3f}x < 1.25x stop rule")
        if n_tok >= 7500 and best_spd < 1.40:
            reasons.append(f"{ckey} (N={n_tok}): best speedup {best_spd:.3f}x < 1.40x stop rule")

    has_4k = any(3500 <= v["tokens"] <= 4600 for v in best_by_len.values())
    has_8k = any(v["tokens"] >= 7500 for v in best_by_len.values())
    if not has_4k:
        reasons.append("missing 4k case required for >= 1.25x stop rule")
    if not has_8k:
        reasons.append("missing 8k case required for >= 1.40x stop rule")

    return {
        "verdict": "GO" if not reasons else "NO-GO",
        "best_by_case": best_by_len,
        "reasons": reasons,
    }


def _chunked_parity_stats(
    out_gpu: torch.Tensor,
    ref_cpu: torch.Tensor,
    *,
    chunk_rows: int = 256,
) -> tuple[float, float, float]:
    """Compute ``(rms_diff, max_abs_diff, ref_rms)`` in row chunks so 8k checks stay <= 1 GiB VRAM."""
    n = int(out_gpu.shape[0])
    sum_sq_diff = 0.0
    sum_sq_ref = 0.0
    max_abs = 0.0
    total_elems = int(out_gpu.numel())
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        o_c = out_gpu[r0:r1].float()
        r_c = ref_cpu[r0:r1].to(device=out_gpu.device, dtype=torch.float32)
        d_c = (o_c - r_c).abs()
        sum_sq_diff += float(d_c.pow(2).sum().item())
        sum_sq_ref += float(r_c.pow(2).sum().item())
        c_max = float(d_c.max().item())
        if c_max > max_abs:
            max_abs = c_max
    rms_diff = math.sqrt(sum_sq_diff / max(total_elems, 1))
    ref_rms = max(math.sqrt(sum_sq_ref / max(total_elems, 1)), 1e-12)
    return rms_diff, max_abs, ref_rms


def _check_determinism_5x(run_fn: Callable[[], torch.Tensor], act_saved: torch.Tensor, act_work: torch.Tensor) -> bool:
    """Run candidate 5 times on identical inputs and require bit-identical output (CPU-chunked to avoid 8k OOM)."""
    ref_cpu: torch.Tensor | None = None
    for _ in range(5):
        act_work.copy_(act_saved)
        out = run_fn()
        torch.cuda.synchronize()
        if ref_cpu is None:
            ref_cpu = out.detach().cpu()
        else:
            n = int(out.shape[0])
            for r0 in range(0, n, 512):
                r1 = min(n, r0 + 512)
                if not torch.equal(out[r0:r1].detach().cpu(), ref_cpu[r0:r1]):
                    return False
    return True


def _time_steady_reset(
    run_fn: Callable[[], torch.Tensor],
    act_saved: torch.Tensor,
    act_work: torch.Tensor,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Warm up and time steady CUDA-event stretches, resetting ``act_work`` outside timer."""
    for _ in range(warmup):
        act_work.copy_(act_saved)
        run_fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        act_work.copy_(act_saved)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        run_fn()
        e.record()
        torch.cuda.synchronize()
        times.append(float(s.elapsed_time(e)))
    med = float(statistics.median(times))
    drop1 = float(statistics.median(times[1:])) if len(times) > 1 else med
    mn, mx = float(min(times)), float(max(times))
    return {
        "median_ms": round(med, 4),
        "drop_first_median_ms": round(drop1, 4),
        "min_ms": round(mn, 4),
        "max_ms": round(mx, 4),
        "spread_pct": round(100.0 * (mx - mn) / med, 2) if med > 0.0 else 0.0,
        "repeats": int(repeats),
        "warmup": int(warmup),
    }


def run_trimul_trial(
    device: torch.device,
    *,
    cases: Sequence[str],
    band_rows_list: Sequence[int],
    prepared_dir: Path,
    weights_path: Path | None,
    synthetic: bool,
    warmup: int,
    repeats: int,
    ext_build_dir: Path | None,
    capture_pair_band_rows: int = 256,
    captured_bands_out: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run Stage 0b Part 1: full-op TriMul A/B trial on CUDA."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("run_trimul_trial requires CUDA")

    from benchmarks.kernels._gate72_cublaslt_nvfp4 import (
        verify_cublaslt_batched_per_channel_scales,
        verify_nvfp4_nonuniform_scales,
    )

    pci_bus = _active_pci_bus_id(device)
    tel_before = _query_gpu_telemetry(pci_bus)
    workspace = torch.empty(4 * 32 * 1024 * 1024, device=device, dtype=torch.uint8)  # 4 x 32 MiB

    ext = None
    ext_info: dict[str, Any] = {}
    try:
        ext, ext_info = load_gate72_cublaslt_extension(build_dir=ext_build_dir)
    except Exception as exc:
        ext_info = {"error": f"{type(exc).__name__}: {exc}"}

    nonuniform_verify = verify_nvfp4_nonuniform_scales(ext, device, workspace)
    batched_verify = (
        verify_cublaslt_batched_per_channel_scales(ext, device, workspace)
        if ext is not None
        else {"status": "skipped_no_ext"}
    )
    use_out_kwarg = bool(nonuniform_verify.get("torch_scaled_mm", {}).get("supports_out_kwarg", False))

    dispatch_modes: list[str] = []
    if ext is not None and nonuniform_verify.get("cublaslt", {}).get("status") == "verified":
        if batched_verify.get("status") == "verified":
            dispatch_modes.append("nvfp4_cublaslt_batched")
        dispatch_modes.extend(["nvfp4_cublaslt_cached_loop", "nvfp4_cublaslt_4stream"])
    if nonuniform_verify.get("torch_scaled_mm", {}).get("status") == "verified":
        dispatch_modes.extend(["nvfp4_torch_scaled_mm_loop", "nvfp4_torch_scaled_mm_graphed"])

    synth_lens = {"2k_30gd": 2560, "4k_10fd": 4096, "8k_8vb4": 8256}
    cases_out: dict[str, Any] = {}

    for cname in cases:
        if synthetic:
            n_tok = synth_lens.get(cname, int(cname.lstrip("n")) if cname.lstrip("n").isdigit() else 2560)
            act_saved, pair_mask, w_out, w_in = make_synthetic_trimul_input(n_tok, device)
            input_origin = "generated_input"
        else:
            act_saved, pair_mask, w_out, w_in = load_real_af3_block0_input(prepared_dir / cname, weights_path, device)
            n_tok = int(act_saved.shape[0])
            input_origin = "real_af3_block0"

        if captured_bands_out is not None and not synthetic:
            cap_r = min(int(capture_pair_band_rows), n_tok)
            captured_bands_out[n_tok] = act_saved[:cap_r].detach().cpu()

        act_work = act_saved.clone()

        # Reference accuracy check (outgoing & incoming) across EVERY active dispatch mode (CPU-staged for 8k safety).
        parity_checks: dict[str, dict[str, Any]] = {}
        rb_p = min(512, n_tok)
        for orient_name, outgoing, ww in (("outgoing", True, w_out), ("incoming", False, w_in)):
            act_work.copy_(act_saved)
            st_bf16 = TriangleMultiplicationStages(ww, act_work, contraction="cublas", fast_variance=True, backend="triton")
            b_ref = st_bf16.new_operand(n_tok, device)
            mask_bf16 = pair_mask.to(torch.bfloat16)
            st_bf16.operand(act_work, mask_bf16, out=b_ref.view(128, n_tok * n_tok))
            for r0 in range(0, n_tok, rb_p):
                rb = min(rb_p, n_tok - r0)
                rows = act_work[r0 : r0 + rb] if outgoing else act_work[:, r0 : r0 + rb]
                m_r = mask_bf16[r0 : r0 + rb] if outgoing else mask_bf16[:, r0 : r0 + rb]
                st_bf16.update(rows, m_r, b_ref, outgoing=outgoing, dest=rows, residual=True)
            torch.cuda.synchronize(device)
            ref_bf16_cpu = act_work.detach().cpu()
            del b_ref, mask_bf16, st_bf16
            torch.cuda.empty_cache()

            act_work.copy_(act_saved)
            gate71.diag_excised_trimul_gate71(
                act_work,
                pair_mask,
                ww,
                outgoing=outgoing,
                fmt="nvfp4",
                width=1,
                band_rows=rb_p,
                contraction="cublas",
                backend="triton",
                fast_variance=True,
                residual=True,
            )
            torch.cuda.synchronize(device)
            rms_g71_bf16, _, ref_rms_g71_bf16 = _chunked_parity_stats(act_work, ref_bf16_cpu)
            g71_rel_bf16 = rms_g71_bf16 / ref_rms_g71_bf16
            ref_g71_cpu = act_work.detach().cpu()
            torch.cuda.empty_cache()

            orient_modes: dict[str, Any] = {}
            for dmode in dispatch_modes:
                for cand_key, ex_w1, fus_st in (
                    (dmode, True, False),
                    (f"{dmode}_fused_bulk", False, True),
                ):
                    runner_p = None
                    try:
                        runner_p = NVFP4TriMulRunner(
                            ww,
                            act_saved,
                            dispatch_mode=dmode,
                            band_rows=rb_p,
                            outgoing=outgoing,
                            ext=ext,
                            workspace=workspace,
                            use_out_kwarg=use_out_kwarg,
                            excise_w1=ex_w1,
                            fused_stages=fus_st,
                        )
                        act_work.copy_(act_saved)
                        out_hw = runner_p.run(act_work, pair_mask, residual=True)
                        torch.cuda.synchronize(device)
                        rms_g71, max_g71, _ = _chunked_parity_stats(out_hw, ref_g71_cpu)
                        rms_bf16, _, ref_rms = _chunked_parity_stats(out_hw, ref_bf16_cpu)
                        rel_g71 = rms_g71 / ref_rms
                        rel_bf16 = rms_bf16 / ref_rms
                        parity_ok = (
                            bool(math.isfinite(rel_g71) and rel_g71 < 0.02)
                            if ex_w1
                            else bool(math.isfinite(rel_bf16) and rel_bf16 < max(0.05, 1.5 * g71_rel_bf16))
                        )
                        orient_modes[cand_key] = {
                            "rms_vs_gate71_emul": round(rms_g71, 6),
                            "rel_rms_vs_gate71_emul": round(rel_g71, 6),
                            "max_abs_vs_gate71_emul": round(max_g71, 6),
                            "rel_rms_vs_bf16": round(rel_bf16, 6),
                            "parity_ok": parity_ok,
                        }
                    except Exception as exc:
                        orient_modes[cand_key] = {"parity_ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        if runner_p is not None:
                            runner_p.close()
                        gc.collect()
                        torch.cuda.empty_cache()
            parity_checks[orient_name] = orient_modes
            del ref_bf16_cpu, ref_g71_cpu
            gc.collect()
            torch.cuda.empty_cache()

        # Baselines: shipping BF16 (cublas+triton, triton contraction, and cute) across band_rows.
        band_sweep: dict[str, Any] = {}
        fastest_bf16_ms: float | None = None

        for br in band_rows_list:
            if br > n_tok:
                continue
            bkey = f"band_{br}"
            baselines: dict[str, Any] = {}

            for bname, b_backend, b_contr in (
                ("bf16_cublas_triton", "triton", "cublas"),
                ("bf16_triton_contract", "triton", "triton"),
                ("bf16_cute", "cute", "triton"),
            ):
                try:
                    st = TriangleMultiplicationStages(
                        w_out, act_work, contraction=b_contr, fast_variance=True, backend=b_backend
                    )

                    def _run_bf16(_st=st, _br=br, _aw=act_work, _pm=pair_mask) -> torch.Tensor:
                        mask_t = _pm.to(_aw.dtype)
                        b_op = _st.new_operand(n_tok, device)
                        if b_op.is_contiguous():
                            _st.operand(_aw, mask_t, out=b_op.view(128, n_tok * n_tok))
                        else:
                            b_op.copy_(_st.operand(_aw, mask_t).view(128, n_tok, n_tok))
                        for r0 in range(0, n_tok, _br):
                            rb = min(_br, n_tok - r0)
                            rows = _aw[r0 : r0 + rb]
                            _st.update(rows, mask_t[r0 : r0 + rb], b_op, outgoing=True, dest=rows, residual=True)
                        return _aw

                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    t_rec = _time_steady_reset(_run_bf16, act_saved, act_work, warmup=warmup, repeats=repeats)
                    peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 4)
                    peak_res = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 4)
                    baselines[bname] = {
                        "status": "ok",
                        **t_rec,
                        "peak_allocated_gib": peak_alloc,
                        "peak_reserved_gib": peak_res,
                        "saved_input_copy_gib": round(act_saved.nbytes / GIB, 4),
                        "telemetry": _query_gpu_telemetry(pci_bus),
                    }
                    if fastest_bf16_ms is None or t_rec["median_ms"] < fastest_bf16_ms:
                        fastest_bf16_ms = float(t_rec["median_ms"])
                except Exception as exc:
                    baselines[bname] = {"status": "not_runnable", "error": f"{type(exc).__name__}: {exc}"}

            cands: dict[str, Any] = {}
            for dmode in dispatch_modes:
                for cand_key, ex_w1, fus_st in (
                    (dmode, True, False),
                    (f"{dmode}_fused_bulk", False, True),
                ):
                    runner = None
                    try:
                        runner = NVFP4TriMulRunner(
                            w_out,
                            act_saved,
                            dispatch_mode=dmode,
                            band_rows=br,
                            outgoing=True,
                            ext=ext,
                            workspace=workspace,
                            use_out_kwarg=use_out_kwarg,
                            excise_w1=ex_w1,
                            fused_stages=fus_st,
                        )
                        det_ok = _check_determinism_5x(
                            lambda _r=runner, _aw=act_work, _pm=pair_mask: _r.run(_aw, _pm, residual=True),
                            act_saved,
                            act_work,
                        )
                        if not det_ok:
                            cands[cand_key] = {"status": "nondeterministic", "deterministic_5x": False}
                            continue
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                        t_rec = _time_steady_reset(
                            lambda _r=runner, _aw=act_work, _pm=pair_mask: _r.run(_aw, _pm, residual=True),
                            act_saved,
                            act_work,
                            warmup=warmup,
                            repeats=repeats,
                        )
                        peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 4)
                        peak_res = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 4)
                        mode_parity_ok = bool(
                            parity_checks.get("outgoing", {}).get(cand_key, {}).get("parity_ok", False)
                            and parity_checks.get("incoming", {}).get(cand_key, {}).get("parity_ok", False)
                        )
                        b_bytes = runner.b_q.nbytes + runner.b_s.nbytes + (runner.b_band.nbytes if ex_w1 else 0)
                        cands[cand_key] = {
                            "status": "ok",
                            "deterministic_5x": True,
                            "parity_ok": mode_parity_ok,
                            **t_rec,
                            "peak_allocated_gib": peak_alloc,
                            "peak_reserved_gib": peak_res,
                            "persistent_b_nvfp4_gib": round(b_bytes / GIB, 4),
                            "telemetry": _query_gpu_telemetry(pci_bus),
                        }
                    except Exception as exc:
                        cands[cand_key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        if runner is not None:
                            runner.close()
                        gc.collect()
                        torch.cuda.empty_cache()

            band_sweep[bkey] = {"band_rows": int(br), "baselines": baselines, "candidates": cands}

        cases_out[cname] = {
            "tokens": int(n_tok),
            "input_origin": input_origin,
            "fastest_bf16_median_ms": fastest_bf16_ms,
            "parity_checks": parity_checks,
            "band_sweep": band_sweep,
        }
        del act_saved, act_work, pair_mask, w_out, w_in
        gc.collect()
        torch.cuda.empty_cache()

    tel_after = _query_gpu_telemetry(pci_bus)
    report: dict[str, Any] = {
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
        "cublaslt_extension": ext_info,
        "nonuniform_256_verify": nonuniform_verify,
        "batched_per_channel_scale_verify": batched_verify,
        "active_dispatch_modes": dispatch_modes,
        "cases": cases_out,
    }
    report["verdict"] = evaluate_trimul_stage0_verdict(report)
    return report


# ------------------------------------------------------------------ Pure-CPU Self-Check (--stage check)


def run_cpu_self_check() -> dict[str, Any]:
    """Mac-side zero-CUDA self-check resolving symbols, C++ syntax, swizzle bijection, and DiagExcised w=1 identity."""
    cpp_chk = check_gate72_cpp_syntax()

    # 1. Swizzle / unswizzle exact bijection on non-128-multiple dims (e.g. rows=136, k_blk=9).
    gen = torch.Generator(device="cpu").manual_seed(72)
    raw_s = torch.randint(1, 120, (4, 136, 9), generator=gen, dtype=torch.uint8)
    swiz = swizzle_nvfp4_scales(raw_s)
    unswiz = unswizzle_nvfp4_scales(swiz, 136, 9)
    swizzle_ok = bool(torch.equal(raw_s, unswiz) and tuple(swiz.shape) == (4, 256, 12))

    # 2. Exact algebraic w=1 partition identity (outgoing & incoming, non-128-multiple N=136, banded).
    c, n = 4, 136
    a_full = torch.randn((c, n, n), generator=gen, dtype=torch.float32)
    b_full = torch.randn((c, n, n), generator=gen, dtype=torch.float32)
    # Inject strong diagonal spike.
    idx = torch.arange(n)
    a_full[:, idx, idx] *= 25.0
    b_full[:, idx, idx] *= 25.0
    exact_out = torch.bmm(a_full, b_full.transpose(1, 2))
    rec_band = diag_w1_contract_reference(a_full[:, 32:96, :], b_full, row_offset=32, quantize_off=False)
    w1_identity_err = float((rec_band - exact_out[:, 32:96, :]).abs().max().item())
    w1_ok = bool(math.isfinite(w1_identity_err) and w1_identity_err < 1e-3)

    # 3. Pair 4b+4b CPU round-trip + exact diagonal + row/col symmetry check.
    z_cpu = torch.randn((32, 32, 128), generator=gen, dtype=torch.bfloat16)
    z_cpu[torch.arange(32), torch.arange(32)] *= 20.0
    p_nv = pack_de0_t16_nvfp4_4b4b_torch(z_cpu, r0=0, c0=0)
    u_nv = unpack_de0_t16_nvfp4_4b4b_torch(p_nv, r0=0, c0=0)
    nv_diag_ok = bool(torch.equal(u_nv[torch.arange(32), torch.arange(32)], z_cpu[torch.arange(32), torch.arange(32)]))
    p_i4 = pack_de0_t16_i4_i4lo_torch(z_cpu, r0=0, c0=0)
    u_i4 = unpack_de0_t16_i4_i4lo_torch(p_i4, r0=0, c0=0)
    i4_diag_ok = bool(torch.equal(u_i4[torch.arange(32), torch.arange(32)], z_cpu[torch.arange(32), torch.arange(32)]))

    b_nv = compute_exact_bytes_per_pair("de0_t16_nvfp4_4b4b", 8256)
    b_i48 = compute_exact_bytes_per_pair("int4_i8lo", 8256)
    host_cut_pct = 100.0 * (1.0 - b_nv["host_bytes"] / b_i48["host_bytes"])

    # 4. Static Cauchy-Schwarz g_scale zero-clipping + fused pure-bulk CPU reference parity & band invariance.
    act_s, mask_s, w_out_s, w_in_s = make_synthetic_trimul_input(32, torch.device("cpu"), c=128, seed=72)
    g_a_s = compute_static_glu_nvfp4_g_scale(w_out_s.ln_scale, w_out_s.ln_offset, w_out_s.w_projection[:, 0::2])
    g_b_s = compute_static_glu_nvfp4_g_scale(w_out_s.ln_scale, w_out_s.ln_offset, w_out_s.w_projection[:, 1::2])
    x_s = layer_norm(act_s.float(), w_out_s.ln_scale.float(), w_out_s.ln_offset.float(), fast_variance=True)
    glu_s = torch.stack([w_out_s.w_gate.float(), w_out_s.w_projection.float()], dim=1)
    p_s = (gated_linear_unit(x_s, glu_s, "sigmoid").permute(2, 0, 1) * mask_s.float()[None]).reshape(128, 2, 32, 32)
    cs_ok = bool(
        (p_s[:, 0].abs() <= (E2M1_MAX * E4M3_MAX * g_a_s[:, None, None])).all().item()
        and (p_s[:, 1].abs() <= (E2M1_MAX * E4M3_MAX * g_b_s[:, None, None])).all().item()
    )
    ref_o = reference_trimul_fp32(act_s, mask_s, w_out_s, outgoing=True)
    fus_o_full = fused_pure_bulk_trimul_reference_torch(act_s, mask_s, w_out_s, outgoing=True, band_rows=32)
    fus_o_band = fused_pure_bulk_trimul_reference_torch(act_s, mask_s, w_out_s, outgoing=True, band_rows=16)
    ref_i = reference_trimul_fp32(act_s, mask_s, w_in_s, outgoing=False)
    fus_i_full = fused_pure_bulk_trimul_reference_torch(act_s, mask_s, w_in_s, outgoing=False, band_rows=32)
    fus_i_band = fused_pure_bulk_trimul_reference_torch(act_s, mask_s, w_in_s, outgoing=False, band_rows=16)
    rel_o = float((fus_o_full - ref_o).pow(2).mean().sqrt().item() / max(ref_o.pow(2).mean().sqrt().item(), 1e-12))
    rel_i = float((fus_i_full - ref_i).pow(2).mean().sqrt().item() / max(ref_i.pow(2).mean().sqrt().item(), 1e-12))
    fused_bulk_cpu_parity_ok = bool(
        cs_ok
        and torch.equal(fus_o_full, fus_o_band)
        and torch.equal(fus_i_full, fus_i_band)
        and math.isfinite(rel_o)
        and math.isfinite(rel_i)
        and rel_o < 0.05
        and rel_i < 0.05
    )

    passed = bool(
        cpp_chk["passed"]
        and swizzle_ok
        and w1_ok
        and nv_diag_ok
        and i4_diag_ok
        and host_cut_pct >= 45.0
        and fused_bulk_cpu_parity_ok
    )
    return {
        "stage": "check",
        "cpp_syntax_check": cpp_chk,
        "swizzle_bijection_ok": swizzle_ok,
        "w1_algebraic_identity_max_err": w1_identity_err,
        "w1_algebraic_identity_ok": w1_ok,
        "pair_nvfp4_diag_exact_ok": nv_diag_ok,
        "pair_i4_diag_exact_ok": i4_diag_ok,
        "nvfp4_4b4b_8k_host_cut_pct": round(host_cut_pct, 2),
        "cauchy_schwarz_zero_clip_ok": cs_ok,
        "fused_bulk_cpu_rel_rms_out": round(rel_o, 6),
        "fused_bulk_cpu_rel_rms_in": round(rel_i, 6),
        "fused_bulk_cpu_parity_ok": fused_bulk_cpu_parity_ok,
        "passed": passed,
    }


def summarize_trimul_breakdown(
    bf16_stages: dict[str, float],
    diag_stages: dict[str, float] | None,
    bulk_stages: dict[str, float] | None,
    *,
    fused_bulk_stages: dict[str, float] | None = None,
    stage2_only_by_dispatch: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact per-stage speedups, overhead shares, and ideal fused-Stage1/3 ceilings."""
    bf16_total = float(bf16_stages.get("stage_sum_ms", 0.0))
    bf16_s2 = float(bf16_stages.get("stage2_contract_ms", 0.0))
    bf16_non_s2 = (
        float(bf16_stages.get("stage1_b_proj_ms", 0.0))
        + float(bf16_stages.get("stage1_a_proj_ms", 0.0))
        + float(bf16_stages.get("stage3_out_epilogue_ms", 0.0))
    )

    def _ratio(num: float, den: float) -> float | None:
        return round(num / den, 4) if (den > 0.0 and num >= 0.0) else None

    out: dict[str, Any] = {
        "bf16_stage_sum_ms": round(bf16_total, 4),
        "bf16_stage2_ms": round(bf16_s2, 4),
        "bf16_non_stage2_ms": round(bf16_non_s2, 4),
        "bf16_stage2_share_pct": round(100.0 * bf16_s2 / bf16_total, 2) if bf16_total > 0.0 else None,
    }
    if diag_stages is not None:
        d_tot = float(diag_stages.get("stage_sum_ms", 0.0))
        d_s2 = float(diag_stages.get("stage2_contract_ms", 0.0))
        d_pack = float(diag_stages.get("stage1_b_pack_ms", 0.0)) + float(diag_stages.get("stage1_a_pack_ms", 0.0))
        d_post = float(diag_stages.get("stage3_post_contract_ms", 0.0))
        out["diag_w1"] = {
            "stage_sum_ms": round(d_tot, 4),
            "speedup_vs_bf16": _ratio(bf16_total, d_tot),
            "stage2_speedup_vs_bf16": _ratio(bf16_s2, d_s2),
            "pack_ms": round(d_pack, 4),
            "diag_epilogue_ms": round(d_post, 4),
        }
    ideal_fused_ms: float | None = None
    if bulk_stages is not None:
        b_tot = float(bulk_stages.get("stage_sum_ms", 0.0))
        b_s2 = float(bulk_stages.get("stage2_contract_ms", 0.0))
        b_pack = float(bulk_stages.get("stage1_b_pack_ms", 0.0)) + float(bulk_stages.get("stage1_a_pack_ms", 0.0))
        b_post = float(bulk_stages.get("stage3_post_contract_ms", 0.0))
        ideal_fused_ms = bf16_non_s2 + b_s2
        out["pure_bulk"] = {
            "stage_sum_ms": round(b_tot, 4),
            "speedup_vs_bf16": _ratio(bf16_total, b_tot),
            "stage2_speedup_vs_bf16": _ratio(bf16_s2, b_s2),
            "pack_ms": round(b_pack, 4),
            "bulk_rescale_ms": round(b_post, 4),
            "ideal_fused_total_ms": round(ideal_fused_ms, 4),
            "ideal_fused_speedup_vs_bf16": _ratio(bf16_total, ideal_fused_ms),
        }
    if fused_bulk_stages is not None:
        f_tot = float(fused_bulk_stages.get("stage_sum_ms", 0.0))
        f_s2 = float(fused_bulk_stages.get("stage2_contract_ms", 0.0))
        f_non_s2 = (
            float(fused_bulk_stages.get("stage1_b_proj_ms", 0.0))
            + float(fused_bulk_stages.get("stage1_b_pack_ms", 0.0))
            + float(fused_bulk_stages.get("stage1_a_proj_ms", 0.0))
            + float(fused_bulk_stages.get("stage1_a_pack_ms", 0.0))
            + float(fused_bulk_stages.get("stage3_post_contract_ms", 0.0))
            + float(fused_bulk_stages.get("stage3_out_epilogue_ms", 0.0))
        )
        out["fused_bulk"] = {
            "stage_sum_ms": round(f_tot, 4),
            "speedup_vs_bf16": _ratio(bf16_total, f_tot),
            "stage2_speedup_vs_bf16": _ratio(bf16_s2, f_s2),
            "non_stage2_ms": round(f_non_s2, 4),
            "ideal_ceiling_capture_pct": (
                round(100.0 * ideal_fused_ms / f_tot, 2) if (ideal_fused_ms is not None and f_tot > 0.0) else None
            ),
        }
    if stage2_only_by_dispatch:
        s2_cmp: dict[str, Any] = {}
        for dmode, ms in stage2_only_by_dispatch.items():
            ms_f = float(ms)
            ideal_ms = bf16_non_s2 + ms_f
            s2_cmp[dmode] = {
                "stage2_ms": round(ms_f, 4),
                "stage2_speedup_vs_bf16": _ratio(bf16_s2, ms_f),
                "ideal_fused_total_ms": round(ideal_ms, 4),
                "ideal_fused_speedup_vs_bf16": _ratio(bf16_total, ideal_ms),
            }
        out["stage2_by_dispatch"] = s2_cmp
    return out


def _median_stage_dict(samples: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = list(samples[0].keys())
    return {k: round(float(statistics.median(s[k] for s in samples)), 4) for k in keys}


def _bf16_run_timed_stages(
    st: TriangleMultiplicationStages,
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    band_rows: int,
    device: torch.device,
) -> dict[str, float]:
    """Run one outgoing shipping BF16 TriMul pass recording CUDA-event ms per stage."""
    def _mark() -> torch.cuda.Event:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    n_tok = int(act.shape[0])
    c = int(act.shape[2])
    mask_t = pair_mask.to(act.dtype)
    b_op = st.new_operand(n_tok, device)
    events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    e0 = _mark()
    if b_op.is_contiguous():
        st.operand(act, mask_t, out=b_op.view(c, n_tok * n_tok))
    else:
        b_op.copy_(st.operand(act, mask_t).view(c, n_tok, n_tok))
    e1 = _mark()
    events.append(("stage1_b_proj_ms", e0, e1))

    for r0 in range(0, n_tok, band_rows):
        rb = min(band_rows, n_tok - r0)
        rows = act[r0 : r0 + rb]
        m_r = mask_t[r0 : r0 + rb]

        e0 = _mark()
        a = st.operand_a(rows, m_r).view(c, rb, n_tok)
        e1 = _mark()
        events.append(("stage1_a_proj_ms", e0, e1))

        e0 = _mark()
        cij = st.bmm(a, b_op.transpose(1, 2))
        e1 = _mark()
        events.append(("stage2_contract_ms", e0, e1))
        del a

        e0 = _mark()
        st._epilogue(cij, rows, rows, True)
        e1 = _mark()
        events.append(("stage3_out_epilogue_ms", e0, e1))
        del cij

    torch.cuda.synchronize(device)
    totals: dict[str, float] = {
        "stage1_b_proj_ms": 0.0,
        "stage1_a_proj_ms": 0.0,
        "stage2_contract_ms": 0.0,
        "stage3_out_epilogue_ms": 0.0,
    }
    for key, ev0, ev1 in events:
        totals[key] += float(ev0.elapsed_time(ev1))
    totals["stage_sum_ms"] = sum(totals.values())
    return totals


def run_trimul_breakdown(
    device: torch.device,
    *,
    cases: Sequence[str],
    band_rows_list: Sequence[int],
    prepared_dir: Path,
    weights_path: Path | None,
    synthetic: bool,
    warmup: int,
    repeats: int,
    ext_build_dir: Path | None,
) -> dict[str, Any]:
    """Time exact TriMul stage splits (BF16 vs NVFP4 DiagExcised vs NVFP4 Pure-Bulk + Stage-2 dispatchers)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("run_trimul_breakdown requires CUDA")

    from benchmarks.kernels._gate72_cublaslt_nvfp4 import (
        verify_cublaslt_batched_per_channel_scales,
        verify_nvfp4_nonuniform_scales,
    )

    pci_bus = _active_pci_bus_id(device)
    tel_before = _query_gpu_telemetry(pci_bus)
    workspace = torch.empty(4 * 32 * 1024 * 1024, device=device, dtype=torch.uint8)
    ext, ext_info = load_gate72_cublaslt_extension(build_dir=ext_build_dir)
    nonuniform_verify = verify_nvfp4_nonuniform_scales(ext, device, workspace)
    batched_verify = verify_cublaslt_batched_per_channel_scales(ext, device, workspace)
    use_out_kwarg = bool(nonuniform_verify.get("torch_scaled_mm", {}).get("supports_out_kwarg", False))

    dispatch_modes: list[str] = []
    if nonuniform_verify.get("cublaslt", {}).get("status") == "verified":
        if batched_verify.get("status") == "verified":
            dispatch_modes.append("nvfp4_cublaslt_batched")
        dispatch_modes.extend(["nvfp4_cublaslt_cached_loop", "nvfp4_cublaslt_4stream"])
    if nonuniform_verify.get("torch_scaled_mm", {}).get("status") == "verified":
        dispatch_modes.append("nvfp4_torch_scaled_mm_graphed")
    primary_mode = dispatch_modes[0] if dispatch_modes else "nvfp4_cublaslt_batched"

    synth_lens = {"2k_30gd": 2560, "4k_10fd": 4096, "8k_8vb4": 8256}
    cases_out: dict[str, Any] = {}

    for cname in cases:
        if synthetic:
            n_tok = synth_lens.get(cname, int(cname.lstrip("n")) if cname.lstrip("n").isdigit() else 4096)
            act_saved, pair_mask, w_out, w_in = make_synthetic_trimul_input(n_tok, device)
            input_origin = "generated_input"
        else:
            act_saved, pair_mask, w_out, w_in = load_real_af3_block0_input(prepared_dir / cname, weights_path, device)
            n_tok = int(act_saved.shape[0])
            input_origin = "real_af3_block0"
        print(f"[gate72-breakdown] loaded {cname} n={n_tok} origin={input_origin}", flush=True)
        act_work = act_saved.clone()
        band_out: dict[str, Any] = {}

        for br in band_rows_list:
            if br > n_tok:
                continue
            bkey = f"band_{br}"

            # 1. BF16 shipping cublas + triton breakdown + steady wall-clock + peak VRAM + reference output.
            st_bf16 = TriangleMultiplicationStages(
                w_out, act_work, contraction="cublas", fast_variance=True, backend="triton"
            )

            def _run_bf16_bd(_st=st_bf16, _br=br, _aw=act_work, _pm=pair_mask) -> torch.Tensor:
                mask_t = _pm.to(_aw.dtype)
                b_op = _st.new_operand(n_tok, device)
                if b_op.is_contiguous():
                    _st.operand(_aw, mask_t, out=b_op.view(128, n_tok * n_tok))
                else:
                    b_op.copy_(_st.operand(_aw, mask_t).view(128, n_tok, n_tok))
                for r0 in range(0, n_tok, _br):
                    rb = min(_br, n_tok - r0)
                    rows = _aw[r0 : r0 + rb]
                    _st.update(rows, mask_t[r0 : r0 + rb], b_op, outgoing=True, dest=rows, residual=True)
                return _aw

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            bf16_steady = _time_steady_reset(
                _run_bf16_bd, act_saved, act_work, warmup=max(1, warmup), repeats=max(3, repeats)
            )
            bf16_peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 4)
            bf16_peak_res = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 4)

            for _ in range(max(1, warmup)):
                act_work.copy_(act_saved)
                _bf16_run_timed_stages(st_bf16, act_work, pair_mask, band_rows=br, device=device)
            bf16_samples: list[dict[str, float]] = []
            for _ in range(max(3, repeats)):
                act_work.copy_(act_saved)
                bf16_samples.append(_bf16_run_timed_stages(st_bf16, act_work, pair_mask, band_rows=br, device=device))
            bf16_med = _median_stage_dict(bf16_samples)
            ref_bf16_cpu = act_work.detach().cpu()
            del st_bf16
            gc.collect()
            torch.cuda.empty_cache()

            # 2. NVFP4 DiagExcised w=1 vs Pure Bulk on primary_mode.
            diag_med: dict[str, float] | None = None
            bulk_med: dict[str, float] | None = None
            bulk_rel_rms: float | None = None
            diag_rel_rms: float | None = None
            for label, ex_w1 in (("diag_w1", True), ("pure_bulk", False)):
                runner = None
                try:
                    runner = NVFP4TriMulRunner(
                        w_out,
                        act_saved,
                        dispatch_mode=primary_mode,
                        band_rows=br,
                        outgoing=True,
                        ext=ext,
                        workspace=workspace,
                        use_out_kwarg=use_out_kwarg,
                        excise_w1=ex_w1,
                    )
                    for _ in range(max(1, warmup)):
                        act_work.copy_(act_saved)
                        runner.run_timed_stages(act_work, pair_mask, residual=True)
                    samples: list[dict[str, float]] = []
                    for _ in range(max(3, repeats)):
                        act_work.copy_(act_saved)
                        samples.append(runner.run_timed_stages(act_work, pair_mask, residual=True))
                    med = _median_stage_dict(samples)
                    rms_diff, _, ref_rms = _chunked_parity_stats(act_work, ref_bf16_cpu)
                    rel = round(rms_diff / max(ref_rms, 1e-12), 6)
                    if ex_w1:
                        diag_med = med
                        diag_rel_rms = rel
                    else:
                        bulk_med = med
                        bulk_rel_rms = rel
                finally:
                    if runner is not None:
                        runner.close()
                    gc.collect()
                    torch.cuda.empty_cache()

            # 2b. NVFP4 Fused Pure-Bulk (fused Stage-1 + Stage-2 + fused Stage-3) on primary_mode.
            fused_med: dict[str, float] | None = None
            fused_rec: dict[str, Any] = {}
            runner_fused = None
            try:
                runner_fused = NVFP4TriMulRunner(
                    w_out,
                    act_saved,
                    dispatch_mode=primary_mode,
                    band_rows=br,
                    outgoing=True,
                    ext=ext,
                    workspace=workspace,
                    use_out_kwarg=use_out_kwarg,
                    excise_w1=False,
                    fused_stages=True,
                )
                fused_det_ok = _check_determinism_5x(
                    lambda _r=runner_fused, _aw=act_work, _pm=pair_mask: _r.run(_aw, _pm, residual=True),
                    act_saved,
                    act_work,
                )
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                fused_steady = _time_steady_reset(
                    lambda _r=runner_fused, _aw=act_work, _pm=pair_mask: _r.run(_aw, _pm, residual=True),
                    act_saved,
                    act_work,
                    warmup=max(1, warmup),
                    repeats=max(3, repeats),
                )
                fused_peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 4)
                fused_peak_res = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 4)
                fused_b_gib = round((runner_fused.b_q.nbytes + runner_fused.b_s.nbytes) / GIB, 4)

                for _ in range(max(1, warmup)):
                    act_work.copy_(act_saved)
                    runner_fused.run_timed_stages(act_work, pair_mask, residual=True)
                fused_samples: list[dict[str, float]] = []
                for _ in range(max(3, repeats)):
                    act_work.copy_(act_saved)
                    fused_samples.append(runner_fused.run_timed_stages(act_work, pair_mask, residual=True))
                fused_med = _median_stage_dict(fused_samples)
                rms_f_out, _, ref_rms_f_out = _chunked_parity_stats(act_work, ref_bf16_cpu)
                fused_rel_out = round(rms_f_out / max(ref_rms_f_out, 1e-12), 6)
                runner_fused.close()
                runner_fused = None
                gc.collect()
                torch.cuda.empty_cache()

                # Incoming parity check vs BF16 incoming reference.
                act_work.copy_(act_saved)
                st_bf16_in = TriangleMultiplicationStages(
                    w_in, act_work, contraction="cublas", fast_variance=True, backend="triton"
                )
                b_ref_in = st_bf16_in.new_operand(n_tok, device)
                mask_bf16_in = pair_mask.to(torch.bfloat16)
                st_bf16_in.operand(act_work, mask_bf16_in, out=b_ref_in.view(128, n_tok * n_tok))
                for r0 in range(0, n_tok, br):
                    rb = min(br, n_tok - r0)
                    rows_in = act_work[:, r0 : r0 + rb]
                    st_bf16_in.update(rows_in, mask_bf16_in[:, r0 : r0 + rb], b_ref_in, outgoing=False, dest=rows_in, residual=True)
                torch.cuda.synchronize(device)
                ref_bf16_in_cpu = act_work.detach().cpu()
                del b_ref_in, mask_bf16_in, st_bf16_in
                gc.collect()
                torch.cuda.empty_cache()

                runner_fused_in = None
                try:
                    runner_fused_in = NVFP4TriMulRunner(
                        w_in,
                        act_saved,
                        dispatch_mode=primary_mode,
                        band_rows=br,
                        outgoing=False,
                        ext=ext,
                        workspace=workspace,
                        use_out_kwarg=use_out_kwarg,
                        excise_w1=False,
                        fused_stages=True,
                    )
                    act_work.copy_(act_saved)
                    runner_fused_in.run(act_work, pair_mask, residual=True)
                    torch.cuda.synchronize(device)
                    rms_f_in, _, ref_rms_f_in = _chunked_parity_stats(act_work, ref_bf16_in_cpu)
                    fused_rel_in = round(rms_f_in / max(ref_rms_f_in, 1e-12), 6)
                finally:
                    if runner_fused_in is not None:
                        runner_fused_in.close()
                    del ref_bf16_in_cpu
                    gc.collect()
                    torch.cuda.empty_cache()

                bf16_med_ms = float(bf16_steady["median_ms"])
                fused_med_ms = float(fused_steady["median_ms"])
                fused_rec = {
                    "status": "ok",
                    "stages": fused_med,
                    "steady": fused_steady,
                    "steady_speedup_vs_bf16": round(bf16_med_ms / fused_med_ms, 4) if fused_med_ms > 0.0 else None,
                    "deterministic_5x": fused_det_ok,
                    "rel_rms_vs_bf16": fused_rel_out,
                    "outgoing_rel_rms_vs_bf16": fused_rel_out,
                    "incoming_rel_rms_vs_bf16": fused_rel_in,
                    "peak_allocated_gib": fused_peak_alloc,
                    "peak_reserved_gib": fused_peak_res,
                    "persistent_b_nvfp4_gib": fused_b_gib,
                }
            except Exception as exc:
                fused_rec = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            finally:
                if runner_fused is not None:
                    runner_fused.close()
                gc.collect()
                torch.cuda.empty_cache()

            # 3. Pure Stage-2 contraction alone across every verified NVFP4 dispatcher.
            stage2_by_dispatch: dict[str, float] = {}
            for dmode in dispatch_modes:
                runner_s2 = None
                try:
                    runner_s2 = NVFP4TriMulRunner(
                        w_out,
                        act_saved,
                        dispatch_mode=dmode,
                        band_rows=br,
                        outgoing=True,
                        ext=ext,
                        workspace=workspace,
                        use_out_kwarg=use_out_kwarg,
                        excise_w1=False,
                    )
                    # Pack one band of real input once, then time all bands' Stage-2 contraction alone.
                    mask_t = pair_mask.to(act_saved.dtype)
                    b_bf16 = runner_s2.stages.operand(act_saved, mask_t).view(runner_s2.c, n_tok, n_tok)
                    pack_operand_nvfp4_w1_triton(
                        b_bf16,
                        row_offset=0,
                        n_total=n_tok,
                        q_out=runner_s2.b_q,
                        s_swiz_out=runner_s2.b_s,
                        band_out=runner_s2.b_band,
                        row_amax_buf=runner_s2._row_amax_buf,
                        excise_w1=False,
                    )
                    del b_bf16
                    band_slices: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                    packed_rpads: set[int] = set()
                    for r0 in range(0, n_tok, br):
                        rb = min(br, n_tok - r0)
                        a_q, a_s, d_pad, _ = runner_s2._get_buffers(rb)
                        r_pad = int(a_q.shape[1])
                        if r_pad not in packed_rpads:
                            a_bf16 = runner_s2.stages.operand_a(act_saved[r0 : r0 + rb], mask_t[r0 : r0 + rb]).view(
                                runner_s2.c, rb, n_tok
                            )
                            pack_operand_nvfp4_w1_triton(
                                a_bf16,
                                row_offset=r0,
                                n_total=n_tok,
                                q_out=a_q,
                                s_swiz_out=a_s,
                                row_amax_buf=runner_s2._row_amax_buf,
                                excise_w1=False,
                            )
                            del a_bf16
                            packed_rpads.add(r_pad)
                        band_slices.append((rb, a_q, a_s, d_pad))

                    def _run_all_s2(_r=runner_s2, _sl=band_slices) -> None:
                        for _, _aq, _as, _dp in _sl:
                            _r._contract(_aq, _as, _dp)

                    for _ in range(max(1, warmup)):
                        _run_all_s2()
                    torch.cuda.synchronize(device)
                    s2_ms: list[float] = []
                    for _ in range(max(3, repeats)):
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        _run_all_s2()
                        ev1.record()
                        torch.cuda.synchronize(device)
                        s2_ms.append(float(ev0.elapsed_time(ev1)))
                    stage2_by_dispatch[dmode] = round(float(statistics.median(s2_ms)), 4)
                except Exception as exc:
                    print(f"[gate72-breakdown] WARN stage2 {dmode} failed: {exc}", flush=True)
                finally:
                    if runner_s2 is not None:
                        runner_s2.close()
                    gc.collect()
                    torch.cuda.empty_cache()

            summary = summarize_trimul_breakdown(
                bf16_med,
                diag_med,
                bulk_med,
                fused_bulk_stages=fused_med,
                stage2_only_by_dispatch=stage2_by_dispatch,
            )
            band_out[bkey] = {
                "band_rows": int(br),
                "primary_dispatch": primary_mode,
                "bf16_cublas_triton": bf16_med,
                "bf16_cublas_triton_steady": {
                    **bf16_steady,
                    "peak_allocated_gib": bf16_peak_alloc,
                    "peak_reserved_gib": bf16_peak_res,
                },
                "nvfp4_diag_w1": {"stages": diag_med, "rel_rms_vs_bf16": diag_rel_rms},
                "nvfp4_pure_bulk": {"stages": bulk_med, "rel_rms_vs_bf16": bulk_rel_rms},
                "nvfp4_fused_bulk": fused_rec,
                "summary": summary,
                "telemetry": _query_gpu_telemetry(pci_bus),
            }
            pb = summary.get("pure_bulk", {})
            fb = summary.get("fused_bulk", {})
            print(
                f"[gate72-breakdown] {cname}/{bkey}: bf16={summary['bf16_stage_sum_ms']:.2f}ms "
                f"(s2={summary['bf16_stage2_ms']:.2f}ms, steady={bf16_steady['median_ms']}ms, "
                f"peak={bf16_peak_alloc}GiB) | bulk={pb.get('stage_sum_ms')}ms "
                f"({pb.get('speedup_vs_bf16')}x, ideal={pb.get('ideal_fused_total_ms')}ms/"
                f"{pb.get('ideal_fused_speedup_vs_bf16')}x) | fused_bulk={fb.get('stage_sum_ms')}ms "
                f"({fb.get('speedup_vs_bf16')}x, capture={fb.get('ideal_ceiling_capture_pct')}%, "
                f"steady={fused_rec.get('steady', {}).get('median_ms')}ms/"
                f"{fused_rec.get('steady_speedup_vs_bf16')}x, peak={fused_rec.get('peak_allocated_gib')}GiB, "
                f"det5x={fused_rec.get('deterministic_5x')}, "
                f"rel_out={fused_rec.get('outgoing_rel_rms_vs_bf16')}, "
                f"rel_in={fused_rec.get('incoming_rel_rms_vs_bf16')})",
                flush=True,
            )
            del ref_bf16_cpu
            gc.collect()
            torch.cuda.empty_cache()

        cases_out[cname] = {"tokens": int(n_tok), "input_origin": input_origin, "band_sweep": band_out}
        del act_saved, act_work, pair_mask, w_out, w_in
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "telemetry_before": tel_before,
        "telemetry_after": _query_gpu_telemetry(pci_bus),
        "cublaslt_extension": ext_info,
        "active_dispatch_modes": dispatch_modes,
        "cases": cases_out,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 72 Stage 0b Blackwell sm_120 NVFP4 TriMul + 4b+4b Pair Trial")
    p.add_argument("--stage", choices=("check", "trimul", "pair", "all", "breakdown"), default="check")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES))
    p.add_argument("--band-rows", default=",".join(str(x) for x in DEFAULT_BAND_ROWS))
    p.add_argument("--pair-lengths", default="4096,8256")
    p.add_argument("--pair-band-rows", type=int, default=256)
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--ext-build-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out: dict[str, Any] = {
        "schema_version": 1,
        "gate": "gate72_stage0b_nvfp4_trimul_and_pair",
        "stage": args.stage,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "torch": torch.__version__,
    }

    if args.stage == "check":
        out.update(run_cpu_self_check())
    else:
        device = torch.device(args.device)
        out["gpu_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        out["capability"] = list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else []
        cases = [x.strip() for x in args.cases.split(",") if x.strip()]
        bands = [int(x.strip()) for x in args.band_rows.split(",") if x.strip()]
        pair_lens = tuple(int(x.strip()) for x in args.pair_lengths.split(",") if x.strip())

        real_bands: dict[int, torch.Tensor] = {}
        if args.stage == "breakdown":
            out["breakdown"] = run_trimul_breakdown(
                device,
                cases=cases,
                band_rows_list=bands,
                prepared_dir=args.prepared_dir,
                weights_path=args.weights,
                synthetic=bool(args.synthetic),
                warmup=int(args.warmup),
                repeats=int(args.repeats),
                ext_build_dir=args.ext_build_dir,
            )
            out["passed"] = bool(out["breakdown"].get("cases"))
            out["overall_verdict"] = "DIAGNOSTIC"
        else:
            if args.stage in ("trimul", "all"):
                out["trimul"] = run_trimul_trial(
                    device,
                    cases=cases,
                    band_rows_list=bands,
                    prepared_dir=args.prepared_dir,
                    weights_path=args.weights,
                    synthetic=bool(args.synthetic),
                    warmup=int(args.warmup),
                    repeats=int(args.repeats),
                    ext_build_dir=args.ext_build_dir,
                    capture_pair_band_rows=int(args.pair_band_rows),
                    captured_bands_out=real_bands,
                )
            if args.stage in ("pair", "all"):
                if not args.synthetic:
                    len_to_case = {2560: "2k_30gd", 4096: "4k_10fd", 8256: "8k_8vb4"}
                    for plen in pair_lens:
                        if plen not in real_bands and plen in len_to_case:
                            cdir = args.prepared_dir / len_to_case[plen]
                            if cdir.is_dir():
                                act_p, _, _, _ = load_real_af3_block0_input(cdir, args.weights, device)
                                real_bands[int(act_p.shape[0])] = act_p[: min(int(args.pair_band_rows), int(act_p.shape[0]))].detach().cpu()
                                del act_p
                                gc.collect()
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                out["pair"] = run_pair_4b4b_trial(
                    device,
                    lengths=pair_lens,
                    band_rows=int(args.pair_band_rows),
                    warmup=int(args.warmup),
                    repeats=int(args.repeats),
                    real_bands=real_bands if real_bands else None,
                )
            tv = out.get("trimul", {}).get("verdict", {}).get("verdict")
            pv = out.get("pair", {}).get("verdict", {}).get("verdict")
            out["passed"] = True if args.stage != "all" else (tv is not None and pv is not None)
            out["overall_verdict"] = "GO" if (tv in (None, "GO") and pv in (None, "GO")) else "NO-GO"

    text = json.dumps(out, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if out.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
