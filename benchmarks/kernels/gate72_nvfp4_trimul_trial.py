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


# ------------------------------------------------------------------ Fused Triton Stage-1 & Stage-3 Kernels

if _triton_available():
    import triton
    import triton.language as tl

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


# ------------------------------------------------------------------ Full-Op NVFP4 TriMul Runner


class NVFP4TriMulRunner:
    """Full 3-stage DiagExcised w=1 NVFP4 ``TriangleMultiplication`` across all 5 Stage-2 dispatch modes."""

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
    ) -> None:
        self.w = w
        self.dispatch_mode = dispatch_mode
        self.n = int(act_template.shape[0])
        self.c = int(act_template.shape[2])
        self.band_rows = min(int(band_rows), self.n)
        self.outgoing = bool(outgoing)
        self.excise_w1 = bool(excise_w1)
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
        self._row_amax_buf = torch.empty((self.c, self.n), device=self.device, dtype=torch.float32)

    def _get_buffers(self, rb: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r_pad = round_up(rb, 128)
        if r_pad not in self._static_bufs:
            a_q = torch.empty((self.c, r_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
            a_s = torch.empty((self.c, r_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
            d_pad = torch.empty((self.c, r_pad, self.n_pad), device=self.device, dtype=torch.bfloat16)
            self._static_bufs[r_pad] = (a_q, a_s, d_pad)
        a_q, a_s, d_pad = self._static_bufs[r_pad]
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
            ref_g71_cpu = act_work.detach().cpu()
            torch.cuda.empty_cache()

            orient_modes: dict[str, Any] = {}
            for dmode in dispatch_modes:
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
                    )
                    act_work.copy_(act_saved)
                    out_hw = runner_p.run(act_work, pair_mask, residual=True)
                    torch.cuda.synchronize(device)
                    rms_g71, max_g71, _ = _chunked_parity_stats(out_hw, ref_g71_cpu)
                    rms_bf16, _, ref_rms = _chunked_parity_stats(out_hw, ref_bf16_cpu)
                    rel_g71 = rms_g71 / ref_rms
                    orient_modes[dmode] = {
                        "rms_vs_gate71_emul": round(rms_g71, 6),
                        "rel_rms_vs_gate71_emul": round(rel_g71, 6),
                        "max_abs_vs_gate71_emul": round(max_g71, 6),
                        "rel_rms_vs_bf16": round(rms_bf16 / ref_rms, 6),
                        "parity_ok": bool(math.isfinite(rel_g71) and rel_g71 < 0.02),
                    }
                except Exception as exc:
                    orient_modes[dmode] = {"parity_ok": False, "error": f"{type(exc).__name__}: {exc}"}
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
                    )
                    det_ok = _check_determinism_5x(
                        lambda _r=runner, _aw=act_work, _pm=pair_mask: _r.run(_aw, _pm, residual=True),
                        act_saved,
                        act_work,
                    )
                    if not det_ok:
                        cands[dmode] = {"status": "nondeterministic", "deterministic_5x": False}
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
                        parity_checks.get("outgoing", {}).get(dmode, {}).get("parity_ok", False)
                        and parity_checks.get("incoming", {}).get(dmode, {}).get("parity_ok", False)
                    )
                    cands[dmode] = {
                        "status": "ok",
                        "deterministic_5x": True,
                        "parity_ok": mode_parity_ok,
                        **t_rec,
                        "peak_allocated_gib": peak_alloc,
                        "peak_reserved_gib": peak_res,
                        "persistent_b_nvfp4_gib": round((runner.b_q.nbytes + runner.b_s.nbytes + runner.b_band.nbytes) / GIB, 4),
                        "telemetry": _query_gpu_telemetry(pci_bus),
                    }
                except Exception as exc:
                    cands[dmode] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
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

    passed = bool(cpp_chk["passed"] and swizzle_ok and w1_ok and nv_diag_ok and i4_diag_ok and host_cut_pct >= 45.0)
    return {
        "stage": "check",
        "cpp_syntax_check": cpp_chk,
        "swizzle_bijection_ok": swizzle_ok,
        "w1_algebraic_identity_max_err": w1_identity_err,
        "w1_algebraic_identity_ok": w1_ok,
        "pair_nvfp4_diag_exact_ok": nv_diag_ok,
        "pair_i4_diag_exact_ok": i4_diag_ok,
        "nvfp4_4b4b_8k_host_cut_pct": round(host_cut_pct, 2),
        "passed": passed,
    }


def summarize_trimul_breakdown(
    bf16_stages: dict[str, float],
    diag_stages: dict[str, float] | None,
    bulk_stages: dict[str, float] | None,
    *,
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
            act_saved, pair_mask, w_out, _ = make_synthetic_trimul_input(n_tok, device)
            input_origin = "generated_input"
        else:
            act_saved, pair_mask, w_out, _ = load_real_af3_block0_input(prepared_dir / cname, weights_path, device)
            n_tok = int(act_saved.shape[0])
            input_origin = "real_af3_block0"
        print(f"[gate72-breakdown] loaded {cname} n={n_tok} origin={input_origin}", flush=True)
        act_work = act_saved.clone()
        band_out: dict[str, Any] = {}

        for br in band_rows_list:
            if br > n_tok:
                continue
            bkey = f"band_{br}"

            # 1. BF16 shipping cublas + triton breakdown + reference output for parity.
            st_bf16 = TriangleMultiplicationStages(
                w_out, act_work, contraction="cublas", fast_variance=True, backend="triton"
            )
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
                stage2_only_by_dispatch=stage2_by_dispatch,
            )
            band_out[bkey] = {
                "band_rows": int(br),
                "primary_dispatch": primary_mode,
                "bf16_cublas_triton": bf16_med,
                "nvfp4_diag_w1": {"stages": diag_med, "rel_rms_vs_bf16": diag_rel_rms},
                "nvfp4_pure_bulk": {"stages": bulk_med, "rel_rms_vs_bf16": bulk_rel_rms},
                "summary": summary,
                "telemetry": _query_gpu_telemetry(pci_bus),
            }
            pb = summary.get("pure_bulk", {})
            print(
                f"[gate72-breakdown] {cname}/{bkey}: bf16={summary['bf16_stage_sum_ms']:.2f}ms "
                f"(s2={summary['bf16_stage2_ms']:.2f}ms) | bulk={pb.get('stage_sum_ms')}ms "
                f"({pb.get('speedup_vs_bf16')}x, s2_spd={pb.get('stage2_speedup_vs_bf16')}x, "
                f"ideal_fused={pb.get('ideal_fused_total_ms')}ms/{pb.get('ideal_fused_speedup_vs_bf16')}x, "
                f"rel_rms={bulk_rel_rms})",
                flush=True,
            )
            del ref_bf16_cpu
            gc.collect()
            torch.cuda.empty_cache()

        cases_out[cname] = {"tokens": int(n_tok), "input_origin": input_origin, "band_sweep": band_out}
        del act_saved, act_work, pair_mask, w_out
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
