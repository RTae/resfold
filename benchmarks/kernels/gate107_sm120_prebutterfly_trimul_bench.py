"""Gate 107 Check B (J3): Standalone SM120 Native NVFP4 Pre-Butterfly TriMul Microbenchmark.

Standalone Blackwell SM120 operation benchmark strictly outside ``src/`` pairing:
  - ``dense_bf16``: shipping ``src.kernels.triangle_multiplication`` (``backend="cute", contraction="cublas",
    band_rows=256``) where resident dense fits 32 GB RTX 5090 (``4k_10fd``), recorded honestly as
    ``oom_predicted_gt_31.36_gib`` on ``8k_8vb4``, ``8k_dimer``, and ``16k_8wht``.
  - ``bf16_butterfly``: channel-chunked pure-real Group-DFT Butterfly ``TriMul`` (reusing
    ``gate103._contract_orbit_chunk_real`` with channel chunk ``cc=32`` for ``L < 2048`` and ``cc=16``
    for ``L >= 2048``).
  - ``prebutterfly_nvfp4``: Pre-Butterfly Covalent-Split ``W = 16`` (``h = 0, |i - j| <= 16``) native
    SM120 ``cuBLASLt`` ``VEC16_UE4M3`` ``NVFP4`` ``TriMul`` with fused Triton ``4/6`` E2M1 packer +
    direct ``128x4`` scale swizzle (adapted from Gate 86) and fused Triton Tensor-Core ``W = 16`` spatial
    covalent epilogue over all ``M`` cyclic slices (strictly ``<= 101,376`` B SMEM).

CPU-callable memory pre-check helpers (``select_channel_chunk``, ``estimate_sm120_trimul_peak_gib``) and
``--check-only`` run without CUDA. Timed GPU runs require ``SM >= 120`` and verified native ``cuBLASLt``
``NVFP4`` (failing loudly if unavailable; never silently falling back and labeling as ``NVFP4``).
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
import subprocess  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103  # noqa: E402
from benchmarks.accuracy import gate104_symfold_whole_bench as gate104  # noqa: E402
from benchmarks.accuracy import gate105_whole_trunk_bench as gate105  # noqa: E402
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import _active_pci_bus_id  # noqa: E402
from benchmarks.kernels import gate72_nvfp4_trimul_trial as gate72  # noqa: E402
from benchmarks.kernels import gate86_polymer_sm120_l4_bench as gate86  # noqa: E402
from benchmarks.kernels._gate72_cublaslt_nvfp4 import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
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
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels._cute_common import ceil_div  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationWeights,
    triangle_multiplication,
)
from src.models.af3 import OfficialAF3Config  # noqa: E402
from src.models.af3 import load_official_params as load_af3_params  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - macOS CPU without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

GIB: float = float(2**30)
MIB: float = float(2**20)
RTX5090_USABLE_VRAM_GIB: float = 31.36
E2M1_ALT_MAX: float = 4.0
TRIMUL_CHANNELS: int = 128
DENSE_BAND_ROWS: int = 256
DEFAULT_BAND_W: int = 16
COV_BAND_STRIDE: int = 40  # >= 2*16+1=33, 16-byte aligned in bf16 (80 B/row)
COV_BAND_PAD: int = 64  # power-of-2 tl.arange span covering 0..2*16
STAGE_ROW_BAND: int = 512
CUBLASLT_WORKSPACE_BYTES: int = 64 * 1024 * 1024
_INV_SQRT2: float = math.sqrt(0.5)

# Static SMEM audit for _prebutterfly_cov_w16_epilogue_kernel (BM=64, BN=64, BK=32, num_stages=2):
# 2 stages * (da[64,32] + v[64,32]) * 2 B = 16,384 B (bf16) / 32,768 B (fp32), strictly <= 101,376 B.
TRITON_EPILOGUE_BM: int = 64
TRITON_EPILOGUE_BN: int = 64
TRITON_EPILOGUE_BK: int = 32
TRITON_EPILOGUE_K_STEPS: int = 3  # covers [i0 - 16, i0 + 64 + 16) = 96 = 3 * 32
TRITON_EPILOGUE_NUM_STAGES: int = 2
TRITON_EPILOGUE_SMEM_BF16_BYTES: int = (
    TRITON_EPILOGUE_NUM_STAGES * 2 * TRITON_EPILOGUE_BM * TRITON_EPILOGUE_BK * 2
)
TRITON_EPILOGUE_SMEM_FP32_BYTES: int = (
    TRITON_EPILOGUE_NUM_STAGES * 2 * TRITON_EPILOGUE_BM * TRITON_EPILOGUE_BK * 4
)
RTX4090_MAX_SMEM_BYTES: int = 101376

DEFAULT_SHAPES: tuple[str, ...] = ("4k_10fd", "8k_8vb4", "8k_dimer", "16k_8wht")
DEFAULT_DIRECTIONS: tuple[str, ...] = ("outgoing", "incoming")
VALID_MODE_POLICIES: tuple[str, ...] = ("auto", "all_k", "dc_bf16")

SHAPE_SPECS: dict[str, dict[str, Any]] = {
    "4k_10fd": {
        "n_tokens": 3802,
        "m_copies": 2,
        "length_l": 1901,
        "synthetic_input": False,
        "source_case": "4k_10fd",
    },
    "8k_8vb4": {
        "n_tokens": 8256,
        "m_copies": 12,
        "length_l": 688,
        "synthetic_input": False,
        "source_case": "8k_8vb4",
    },
    "8k_dimer": {
        "n_tokens": 8192,
        "m_copies": 2,
        "length_l": 4096,
        "synthetic_input": True,
        "source_case": "4k_10fd",
    },
    "16k_8wht": {
        "n_tokens": 15522,
        "m_copies": 26,
        "length_l": 597,
        "synthetic_input": False,
        "source_case": "16k_8wht",
    },
}


def _log(msg: str) -> None:
    print(f"[gate107-sm120] {msg}", flush=True)


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _ratio(num: float, den: float) -> float | None:
    if den <= 0.0 or not (math.isfinite(num) and math.isfinite(den)):
        return None
    return round(float(num / den), 4)


def resolve_mode_policy(mode_policy: str, m_copies: int) -> str:
    """Resolve ``auto`` -> ``all_k`` for ``M < 4`` and ``dc_bf16`` for ``M >= 4``."""
    pol = str(mode_policy).strip().lower()
    if pol not in VALID_MODE_POLICIES:
        raise ValueError(f"unsupported mode_policy {mode_policy!r}; expected one of {VALID_MODE_POLICIES}")
    if pol == "auto":
        return "all_k" if int(m_copies) < 4 else "dc_bf16"
    return pol


# ------------------------------------------------------------------ Pure-Python CPU Memory Helpers


def select_channel_chunk(length_l: int) -> int:
    """Select channel chunk ``cc`` fitting 32 GB RTX 5090: ``32`` for ``L < 2048``, ``16`` for ``L >= 2048``."""
    l_val = int(length_l)
    if l_val < 1:
        raise ValueError(f"length_l must be positive, got {length_l}")
    return 32 if l_val < 2048 else 16


def estimate_sm120_trimul_peak_gib(
    n_tokens: int,
    m_copies: int,
    length_l: int,
    cc: int | None = None,
) -> dict[str, Any]:
    """Tensor-level peak VRAM estimate on 32 GB RTX 5090 (31.36 GiB usable) matching Gate 107 Section 2.3.

    Tracks exact tensor footprints for:
      - ``dense_bf16_gib``: resident ``act [N, N, C]`` + ``b [C, N, N]`` + ``2 x band [C, 256, N]`` + ``mask [N, N]``
        in BF16.
      - ``bf16_butterfly_gib``: chunked Stage-1 + RealButterfly (``z_orb`` + ``out_orb`` + chunk scratch + 0.20 GiB
        CUDA/weights overhead) when ``cc < 32`` or ``length_l < 2048``; or the unchunked Gate 103 Stage-1 path
        (``z_orb`` + full ``a`` + full ``b`` + ``mask_ones`` + ``cc`` DFT scratch) when unshrunk ``cc >= 32`` is
        requested on ``length_l >= 2048`` (matching Section 2.3's 34.06 to 35.75 GiB OOM audit on ``8k_dimer``).
      - ``prebutterfly_nvfp4_gib``: ``bf16_butterfly_gib`` plus 1-mode cuBLASLt packed ``NVFP4`` buffers
        (``a_q + b_q + a_s + b_s + o_pad``), covalent strip buffer, and 64 MiB cuBLASLt workspace.
      - ``cov_strip_mib``: exact ``D_A + D_B`` full ``C = 128`` BF16 strip ``2 * C * L * (2*W + 1) * 2`` B.
    """
    n = int(n_tokens)
    m = int(m_copies)
    l_val = int(length_l)
    if n < 1 or m < 1 or l_val < 1:
        raise ValueError(f"n_tokens, m_copies, length_l must be positive, got ({n}, {m}, {l_val})")
    eff_cc = select_channel_chunk(l_val) if cc is None else int(cc)
    if not (1 <= eff_cc <= TRIMUL_CHANNELS):
        raise ValueError(f"cc must be in [1, {TRIMUL_CHANNELS}], got {eff_cc}")

    c = TRIMUL_CHANNELS
    band_span = 2 * DEFAULT_BAND_W + 1  # 33

    # Resident dense BF16 TriMul (band_rows = 256): act + b + band_a + band_d + mask (all BF16).
    dense_bytes = 2 * (n * n * c * 2) + 2 * (c * DENSE_BAND_ROWS * n * 2) + (n * n * 2)
    dense_bf16_gib = round(dense_bytes / GIB, 2)

    # Full C=128 exact BF16 covalent strip D_A + D_B on h = 0, |i - j| <= 16.
    cov_full_bytes = 2 * c * l_val * band_span * 2
    cov_strip_mib = round(cov_full_bytes / MIB, 2)

    # Orbit grid and per-chunk scratch in BF16.
    z_orb_gib = (m * l_val * l_val * c * 2) / GIB
    ch_bf16_gib = (eff_cc * m * l_val * l_val * 2) / GIB
    mask_ones_gib = (m * l_val * l_val * 2) / GIB

    # Single-mode cuBLASLt NVFP4 padded buffers (128x4 swizzled scales + packed nibbles + BF16 output).
    l_pad = round_up(l_val, 128)
    k_pad = round_up(l_val, 32)
    kb_pad = round_up(k_pad // 16, 4)
    nv4_1mode_gib = (
        2 * eff_cc * l_pad * (k_pad // 2)
        + 2 * eff_cc * l_pad * kb_pad
        + eff_cc * l_pad * l_pad * 2
    ) / GIB
    cov_chunk_gib = (2 * eff_cc * l_val * band_span * 2) / GIB
    ws_gib = CUBLASLT_WORKSPACE_BYTES / GIB

    # Channel-chunked Stage-1 + Butterfly peak.
    chunked_bf16_raw = 2.0 * z_orb_gib + (5.5 if m == 2 else 6.0) * ch_bf16_gib + 0.20
    chunked_nv4_raw = chunked_bf16_raw + nv4_1mode_gib + cov_chunk_gib + ws_gib

    # Unchunked Gate 103 Stage-1 peak (full a, b [128, M, L, L] + mask_ones + cc DFT scratch).
    unchunked_bf16_raw = 3.0 * z_orb_gib + mask_ones_gib + (5.0 if m == 2 else 6.0) * ch_bf16_gib
    unchunked_nv4_raw = unchunked_bf16_raw + nv4_1mode_gib + (cov_full_bytes / GIB) + ws_gib

    use_unchunked = bool(eff_cc >= 32 and l_val >= 2048)
    bf16_butterfly_gib = round(unchunked_bf16_raw if use_unchunked else chunked_bf16_raw, 2)
    prebutterfly_nvfp4_gib = round(unchunked_nv4_raw if use_unchunked else chunked_nv4_raw, 2)

    fits_32gb_dense = bool(dense_bf16_gib <= RTX5090_USABLE_VRAM_GIB)
    fits_32gb_butterfly = bool(max(bf16_butterfly_gib, prebutterfly_nvfp4_gib) <= RTX5090_USABLE_VRAM_GIB)

    return {
        "n_tokens": n,
        "m_copies": m,
        "length_l": l_val,
        "cc": eff_cc,
        "usable_vram_gib": RTX5090_USABLE_VRAM_GIB,
        "dense_bf16_gib": dense_bf16_gib,
        "bf16_butterfly_gib": bf16_butterfly_gib,
        "prebutterfly_nvfp4_gib": prebutterfly_nvfp4_gib,
        "cov_strip_mib": cov_strip_mib,
        "fits_32gb_butterfly": fits_32gb_butterfly,
        "fits_32gb_dense": fits_32gb_dense,
        "headroom_gib": round(RTX5090_USABLE_VRAM_GIB - prebutterfly_nvfp4_gib, 2),
        "unchunked_stage1_mode": use_unchunked,
        "unchunked_bf16_butterfly_gib": round(unchunked_bf16_raw, 2),
        "unchunked_prebutterfly_nvfp4_gib": round(unchunked_nv4_raw, 2),
    }


# ------------------------------------------------------------------ Exact PyTorch References (CPU & GPU)


@torch.no_grad()
def extract_and_zero_cov_band_torch(
    x_cmll: torch.Tensor,
    *,
    band_w: int = DEFAULT_BAND_W,
    band_stride: int = COV_BAND_STRIDE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract compact ``D [cc, L, band_stride]`` on ``h = 0, |i - j| <= band_w`` and zero it in ``x_bulk``."""
    cc, _m, length_l, _ = x_cmll.shape
    span = 2 * int(band_w) + 1
    if band_stride < span:
        raise ValueError(f"band_stride {band_stride} < 2*band_w+1 ({span})")
    dev = x_cmll.device
    x_bulk = x_cmll.clone()
    d_out = torch.zeros((cc, length_l, band_stride), device=dev, dtype=x_cmll.dtype)
    i_idx = torch.arange(length_l, device=dev, dtype=torch.long)[:, None]
    offs = torch.arange(span, device=dev, dtype=torch.long)[None, :]
    k_idx = i_idx - int(band_w) + offs
    in_bounds = (k_idx >= 0) & (k_idx < length_l)
    k_safe = k_idx.clamp(0, max(length_l - 1, 0))
    x0 = x_cmll[:, 0]  # [cc, L, L]
    gathered = torch.gather(x0, dim=2, index=k_safe.unsqueeze(0).expand(cc, length_l, span))
    d_out[:, :, :span] = torch.where(in_bounds.unsqueeze(0), gathered, torch.zeros_like(gathered))
    band_mask = (i_idx - torch.arange(length_l, device=dev, dtype=torch.long)[None, :]).abs() <= int(band_w)
    x_bulk[:, 0] = torch.where(band_mask.unsqueeze(0), torch.zeros_like(x0), x0)
    return d_out.contiguous(), x_bulk


@torch.no_grad()
def pack_swizzle_46_bulk_torch(
    x_bll: torch.Tensor,
    g_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for ``Four Over Six`` NVFP4 pack + ``128x4`` cuBLASLt scale swizzle on ``[B, L, L]``."""
    batch, length_l, _ = x_bll.shape
    k_pad = round_up(length_l, 32)
    l_pad, kb_pad = nvfp4_scale_shape(length_l, k_pad)

    x_pad = torch.zeros((batch, l_pad, k_pad), device=x_bll.device, dtype=torch.float32)
    x_pad[:, :length_l, :length_l] = x_bll.float()
    grp = x_pad.unflatten(-1, (k_pad // 16, 16))
    b_max = grp.abs().amax(dim=-1)
    gs = g_scale.to(device=x_bll.device, dtype=torch.float32).view(batch, 1, 1)
    alpha_pos = gs > 0.0
    safe_gs = torch.where(alpha_pos, gs, torch.ones_like(gs))

    s6_raw = torch.where(alpha_pos, b_max / (E2M1_MAX * safe_gs), torch.zeros_like(b_max))
    s6_fp8 = s6_raw.clamp(0.0, E4M3_MAX).to(torch.float8_e4m3fn)
    eff6 = gs * s6_fp8.to(torch.float32)
    safe_eff6 = torch.where(eff6 > 0.0, eff6, torch.ones_like(eff6))
    c6 = torch.where(
        (eff6 > 0.0).unsqueeze(-1),
        encode_e2m1_codes(grp / safe_eff6.unsqueeze(-1)),
        torch.zeros_like(grp, dtype=torch.uint8),
    )
    dq6 = dequantize_nvfp4_packed_torch(
        pack_e2m1_nibbles(c6.reshape(batch, l_pad, k_pad)),
        swizzle_nvfp4_scales(s6_fp8.view(torch.uint8)),
        g_scale,
        l_pad,
        k_pad,
    ).unflatten(-1, (k_pad // 16, 16))

    s4_raw = torch.where(alpha_pos, b_max / (E2M1_ALT_MAX * safe_gs), torch.zeros_like(b_max))
    s4_fp8 = s4_raw.clamp(0.0, E4M3_MAX).to(torch.float8_e4m3fn)
    eff4 = gs * s4_fp8.to(torch.float32)
    safe_eff4 = torch.where(eff4 > 0.0, eff4, torch.ones_like(eff4))
    c4 = torch.where(
        (eff4 > 0.0).unsqueeze(-1),
        encode_e2m1_codes(grp / safe_eff4.unsqueeze(-1)),
        torch.zeros_like(grp, dtype=torch.uint8),
    )
    dq4 = dequantize_nvfp4_packed_torch(
        pack_e2m1_nibbles(c4.reshape(batch, l_pad, k_pad)),
        swizzle_nvfp4_scales(s4_fp8.view(torch.uint8)),
        g_scale,
        l_pad,
        k_pad,
    ).unflatten(-1, (k_pad // 16, 16))

    mse6 = (grp - dq6).pow(2).sum(dim=-1)
    mse4 = (grp - dq4).pow(2).sum(dim=-1)
    pick4 = mse4 < mse6

    codes = torch.where(pick4.unsqueeze(-1), c4, c6).reshape(batch, l_pad, k_pad)
    s_chosen = torch.where(pick4, s4_fp8.view(torch.uint8), s6_fp8.view(torch.uint8))
    nz_blk = b_max > 0.0
    s_chosen = torch.where(nz_blk, s_chosen, torch.zeros_like(s_chosen))
    codes = torch.where(
        nz_blk.unsqueeze(-1).expand_as(grp).reshape(batch, l_pad, k_pad),
        codes,
        torch.zeros_like(codes),
    )
    q_u8 = pack_e2m1_nibbles(codes)
    s_swiz_u8 = swizzle_nvfp4_scales(s_chosen)
    assert s_swiz_u8.shape == (batch, l_pad, kb_pad)
    return q_u8.contiguous(), s_swiz_u8.contiguous()


@torch.no_grad()
def prebutterfly_cov_w16_epilogue_torch(
    out_cmll: torch.Tensor,
    u_bulk: torch.Tensor,
    v_bulk: torch.Tensor,
    d_u: torch.Tensor,
    d_v: torch.Tensor,
    *,
    band_w: int = DEFAULT_BAND_W,
) -> torch.Tensor:
    """Exact reference for ``O[h] += D_U @ (V_bulk[-h] + delta_{h,0} D_V)^T + U_bulk[h] @ D_V^T`` over all ``M``."""
    cc, m, length_l, _ = u_bulk.shape
    dev = u_bulk.device
    span = 2 * int(band_w) + 1
    du_dense = torch.zeros((cc, length_l, length_l), device=dev, dtype=torch.float32)
    dv_dense = torch.zeros((cc, length_l, length_l), device=dev, dtype=torch.float32)
    i_idx = torch.arange(length_l, device=dev, dtype=torch.long)[:, None]
    offs = torch.arange(span, device=dev, dtype=torch.long)[None, :]
    k_idx = i_idx - int(band_w) + offs
    in_b = (k_idx >= 0) & (k_idx < length_l)
    ri, ki = torch.broadcast_tensors(i_idx, k_idx)
    ri_v = ri[in_b]
    ki_v = ki[in_b]
    off_v = (ki_v - ri_v + int(band_w)).long()
    du_dense[:, ri_v, ki_v] = d_u[:, ri_v, off_v].float()
    dv_dense[:, ri_v, ki_v] = d_v[:, ri_v, off_v].float()

    res = out_cmll.float().clone()
    for h in range(m):
        nh = (-h) % m
        v_rhs = (v_bulk[:, nh].float() + dv_dense) if h == 0 else v_bulk[:, nh].float()
        res[:, h] += torch.bmm(du_dense, v_rhs.transpose(1, 2)) + torch.bmm(u_bulk[:, h].float(), dv_dense.transpose(1, 2))
    return res.to(dtype=out_cmll.dtype).contiguous()


@torch.no_grad()
def orbit_trimul_reference_fp32(
    w: TriangleMultiplicationWeights,
    z_orb: torch.Tensor,  # [M, L, L, C]
    *,
    outgoing: bool,
    fast_variance: bool = True,
    row_idx: torch.Tensor | None = None,
    channel_chunk: int = 32,
) -> torch.Tensor:
    """Exact float32 orbit ``TriMul`` reference (``residual=False``), full grid or sampled ``row_idx``."""
    m, length_l, _, c = z_orb.shape
    dev = z_orb.device
    ln_s = w.ln_scale.to(device=dev, dtype=torch.float32)
    ln_o = w.ln_offset.to(device=dev, dtype=torch.float32)
    cen_s = w.center_scale.to(device=dev, dtype=torch.float32)
    cen_o = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out_f = w.w_output.to(device=dev, dtype=torch.float32)
    w_gate_f = w.w_gating.to(device=dev, dtype=torch.float32)
    w_ga_all = w.w_gate[:, 0::2].to(device=dev, dtype=torch.float32).contiguous()
    w_pa_all = w.w_projection[:, 0::2].to(device=dev, dtype=torch.float32).contiguous()
    w_gb_all = w.w_gate[:, 1::2].to(device=dev, dtype=torch.float32).contiguous()
    w_pb_all = w.w_projection[:, 1::2].to(device=dev, dtype=torch.float32).contiguous()

    s_rows = length_l if row_idx is None else int(row_idx.numel())
    q_f32, s_inv_f32 = gate103._real_cyclic_dft_matrices(m, dev)
    neg_idx = torch.tensor([(-h) % m for h in range(m)], device=dev, dtype=torch.long)

    raw_out = torch.empty((m, s_rows, length_l, c), device=dev, dtype=torch.float32)
    for c0 in range(0, c, max(1, int(channel_chunk))):
        c1 = min(c0 + max(1, int(channel_chunk)), c)
        cc = c1 - c0
        u_c = torch.empty((cc, m, s_rows, length_l), device=dev, dtype=torch.float32)
        v_c = torch.empty((cc, m, length_l, length_l), device=dev, dtype=torch.float32)
        w_u_g, w_u_p = (w_ga_all[:, c0:c1], w_pa_all[:, c0:c1]) if outgoing else (w_gb_all[:, c0:c1], w_pb_all[:, c0:c1])
        w_v_g, w_v_p = (w_gb_all[:, c0:c1], w_pb_all[:, c0:c1]) if outgoing else (w_ga_all[:, c0:c1], w_pa_all[:, c0:c1])

        for h in range(m):
            z_src = z_orb[h] if outgoing else z_orb[int(neg_idx[h])].transpose(0, 1)
            # Compute v_c (all L rows) in bands to keep memory tiny even at L = 4096.
            for r0 in range(0, length_l, STAGE_ROW_BAND):
                r1 = min(r0 + STAGE_ROW_BAND, length_l)
                xb = layer_norm(z_src[r0:r1].float(), ln_s, ln_o, fast_variance=fast_variance)
                vb = torch.sigmoid(linear(xb, w_v_g)) * linear(xb, w_v_p)
                v_c[:, h, r0:r1, :] = vb.permute(2, 0, 1)
                if row_idx is None:
                    ub = torch.sigmoid(linear(xb, w_u_g)) * linear(xb, w_u_p)
                    u_c[:, h, r0:r1, :] = ub.permute(2, 0, 1)
                del xb, vb
            if row_idx is not None:
                xr = layer_norm(z_src[row_idx].float(), ln_s, ln_o, fast_variance=fast_variance)
                ur = torch.sigmoid(linear(xr, w_u_g)) * linear(xr, w_u_p)
                u_c[:, h] = ur.permute(2, 0, 1)
                del xr, ur

        # Exact real cyclic DFT contraction (unified outgoing form on (u_c, v_c)).
        u_hat = torch.matmul(q_f32, u_c.reshape(cc, m, -1)).view(cc, m, s_rows, length_l)
        v_hat = torch.matmul(q_f32, v_c.reshape(cc, m, -1)).view(cc, m, length_l, length_l)
        del u_c, v_c
        o_hat = torch.empty((cc, m, s_rows, length_l), device=dev, dtype=torch.float32)
        o_hat[:, 0] = torch.bmm(u_hat[:, 0], v_hat[:, 0].transpose(1, 2))
        n_pairs = (m - 1) // 2
        for f in range(1, n_pairs + 1):
            ri, ii = 2 * f - 1, 2 * f
            ur, ui = u_hat[:, ri], u_hat[:, ii]
            vr, vi = v_hat[:, ri], v_hat[:, ii]
            o_hat[:, ri] = torch.bmm(ur, vr.transpose(1, 2)) + torch.bmm(ui, vi.transpose(1, 2))
            o_hat[:, ii] = torch.bmm(ui, vr.transpose(1, 2)) - torch.bmm(ur, vi.transpose(1, 2))
        if m % 2 == 0:
            o_hat[:, m - 1] = torch.bmm(u_hat[:, m - 1], v_hat[:, m - 1].transpose(1, 2))
        del u_hat, v_hat
        out_c = torch.matmul(s_inv_f32, o_hat.reshape(cc, m, -1)).view(cc, m, s_rows, length_l)
        del o_hat
        raw_out[:, :, :, c0:c1] = out_c.permute(1, 2, 3, 0)
        del out_c

    # Stage-3 epilogue on raw_out [M, s_rows, L, C].
    z_rows = z_orb if row_idx is None else z_orb[:, row_idx]
    out_final = torch.empty_like(raw_out)
    for h in range(m):
        for r0 in range(0, s_rows, STAGE_ROW_BAND):
            r1 = min(r0 + STAGE_ROW_BAND, s_rows)
            cn = layer_norm(raw_out[h, r0:r1], cen_s, cen_o, fast_variance=fast_variance)
            xn = layer_norm(z_rows[h, r0:r1].float(), ln_s, ln_o, fast_variance=fast_variance)
            out_final[h, r0:r1] = linear(cn, w_out_f) * torch.sigmoid(linear(xn, w_gate_f))
            del cn, xn
    del raw_out
    return out_final.contiguous()


# ------------------------------------------------------------------ Fused Triton Kernels (SM120 / <=101,376 B SMEM)

if _HAS_TRITON:

    @triton.jit
    def _g107_quant_e2m1_mag(ax):
        """Fused E2M1 magnitude quantize + dequantize (exact tie-to-even parity with Gate 86)."""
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
    def _extract_and_zero_cov_band_kernel(
        X0_ptr,
        D_OUT_ptr,
        L,
        X0_SC,
        X0_SR,
        BAND_W: tl.constexpr,
        BAND_STRIDE: tl.constexpr,
        BAND_PAD: tl.constexpr,
    ):
        """Extract exact BF16 ``h = 0, |i - k| <= BAND_W`` into ``D_OUT`` and zero ``X0`` in place (0 B SMEM)."""
        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        l64 = tl.full((), L, tl.int64)
        if r >= l64:
            return
        d_offs = tl.arange(0, BAND_PAD).to(tl.int64)
        d_in = d_offs <= (2 * BAND_W)
        k_d = r - BAND_W + d_offs
        k_ok = d_in & (k_d >= 0) & (k_d < l64)
        k_safe = tl.where(k_ok, k_d, 0)
        x_ptrs = X0_ptr + c * tl.full((), X0_SC, tl.int64) + r * tl.full((), X0_SR, tl.int64) + k_safe
        vals = tl.load(x_ptrs, mask=k_ok, other=0.0).to(tl.bfloat16)
        tl.store(
            D_OUT_ptr + (c * l64 + r) * BAND_STRIDE + d_offs,
            tl.where(k_ok, vals, 0.0).to(tl.bfloat16),
            mask=d_in,
            eviction_policy="evict_last",
        )
        tl.store(x_ptrs, tl.zeros((BAND_PAD,), dtype=tl.bfloat16), mask=k_ok)

    @triton.jit
    def _prebutterfly_pack_swizzle_46_kernel(
        X_ptr,
        G_SCALE_ptr,
        Q_OUT_ptr,
        S_SWIZ_ptr,
        L,
        L_PAD,
        K_PAD,
        KB_PAD,
        BLOCK_KB: tl.constexpr,
    ):
        """1-CTA-per-row fused ``4/6`` E2M1 packer + direct ``128x4`` cuBLASLt UE4M3 scale swizzle (0 B SMEM)."""
        r = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        l64 = tl.full((), L, tl.int64)
        lp64 = tl.full((), L_PAD, tl.int64)
        kp64 = tl.full((), K_PAD, tl.int64)
        kbp64 = tl.full((), KB_PAD, tl.int64)

        n_cb = kbp64 // 4
        offs8 = tl.arange(0, 8).to(tl.int64)
        row_ok = r < l64
        row_base = (b * l64 + r) * l64

        g_scale = tl.load(G_SCALE_ptr + b).to(tl.float32)
        gs_v = tl.full((BLOCK_KB,), 1.0, tl.float32) * g_scale
        gs_pos = gs_v > 0.0
        safe_gs = tl.where(gs_pos, gs_v, 1.0)
        ones_blk = tl.full((BLOCK_KB,), 1.0, tl.float32)
        inv_6gs = tl.where(gs_pos, tl.div_rn(ones_blk, tl.full((BLOCK_KB,), 6.0, tl.float32) * safe_gs), 0.0)
        inv_4gs = tl.where(gs_pos, tl.div_rn(ones_blk, tl.full((BLOCK_KB,), 4.0, tl.float32) * safe_gs), 0.0)

        q_stride_r = kp64 // 2
        q_row_base = b * lp64 * q_stride_r + r * q_stride_r
        s_b_base = b * lp64 * kbp64
        tile_r = r // 128
        r_in = r % 128
        r_swiz_const = (r_in % 32) * 16 + (r_in // 32) * 4

        for kb0 in range(0, KB_PAD, BLOCK_KB):
            kb_offs = kb0 + tl.arange(0, BLOCK_KB).to(tl.int64)
            kb_valid = kb_offs < kbp64
            ke = kb_offs[:, None] * 16 + offs8[None, :] * 2
            ko = ke + 1

            ve = row_ok & (ke < l64)
            vo = row_ok & (ko < l64)
            xe = tl.load(X_ptr + row_base + ke, mask=ve, other=0.0, eviction_policy="evict_first").to(tl.float32)
            xo = tl.load(X_ptr + row_base + ko, mask=vo, other=0.0, eviction_policy="evict_first").to(tl.float32)

            axe = tl.abs(xe)
            axo = tl.abs(xo)
            sign_e = tl.where(xe < 0.0, 8, 0).to(tl.uint8)
            sign_o = tl.where(xo < 0.0, 8, 0).to(tl.uint8)
            amax = tl.maximum(tl.max(axe, axis=1), tl.max(axo, axis=1))
            nz_blk = row_ok & ((kb_offs * 16) < l64) & (amax > 0.0) & gs_pos

            # Candidate 6 (max = 6.0)
            s6_raw = tl.where(nz_blk, amax * inv_6gs, 0.0)
            s6_fp8 = tl.minimum(tl.maximum(s6_raw, 0.0), 448.0).to(tl.float8e4nv)
            eff6 = gs_v * s6_fp8.to(tl.float32)
            pos6 = eff6 > 0.0
            inv_eff6 = tl.where(pos6, tl.div_rn(ones_blk, tl.where(pos6, eff6, 1.0)), 0.0)
            ce6_m, ve6 = _g107_quant_e2m1_mag(axe * inv_eff6[:, None])
            co6_m, vo6 = _g107_quant_e2m1_mag(axo * inv_eff6[:, None])
            de6 = axe - tl.where(pos6[:, None], ve6 * eff6[:, None], 0.0)
            do6 = axo - tl.where(pos6[:, None], vo6 * eff6[:, None], 0.0)
            mse6 = tl.sum(de6 * de6 + do6 * do6, axis=1)

            # Candidate 4 (max = 4.0)
            s4_raw = tl.where(nz_blk, amax * inv_4gs, 0.0)
            s4_fp8 = tl.minimum(tl.maximum(s4_raw, 0.0), 448.0).to(tl.float8e4nv)
            eff4 = gs_v * s4_fp8.to(tl.float32)
            pos4 = eff4 > 0.0
            inv_eff4 = tl.where(pos4, tl.div_rn(ones_blk, tl.where(pos4, eff4, 1.0)), 0.0)
            ce4_m, ve4 = _g107_quant_e2m1_mag(axe * inv_eff4[:, None])
            co4_m, vo4 = _g107_quant_e2m1_mag(axo * inv_eff4[:, None])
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
            s_clean = tl.where(
                nz_blk,
                tl.where(pick4, s4_fp8.to(tl.float32), s6_fp8.to(tl.float32)),
                0.0,
            ).to(tl.float8e4nv)
            packed = tl.where(
                nz_blk[:, None],
                (ce | (co << 4)).to(tl.uint8),
                tl.zeros([BLOCK_KB, 8], dtype=tl.uint8),
            )

            q_mask = (r < lp64) & ((kb_offs[:, None] * 16) < kp64)
            tl.store(
                Q_OUT_ptr + q_row_base + kb_offs[:, None] * 8 + offs8[None, :],
                packed,
                mask=q_mask,
                eviction_policy="evict_first",
            )

            tile_c = kb_offs // 4
            swiz_off = (tile_r * n_cb + tile_c) * 512 + r_swiz_const + (kb_offs % 4)
            tl.store(
                S_SWIZ_ptr + s_b_base + swiz_off,
                s_clean,
                mask=(r < lp64) & kb_valid,
                eviction_policy="evict_first",
            )

    @triton.jit
    def _prebutterfly_cov_w16_epilogue_kernel(
        OUT_ptr,
        U_BULK_ptr,
        V_BULK_ptr,
        DU_ptr,
        DV_ptr,
        M,
        L,
        BAND_W: tl.constexpr,
        BAND_STRIDE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        K_STEPS: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused Tensor-Core ``W = 16`` spatial covalent epilogue over all ``M`` slices (<= 16 KiB SMEM).

        Adds ``D_U[c] @ (V_bulk[c, (-h)%M] + delta_{h,0} D_V[c])^T + U_bulk[c, h] @ D_V[c]^T``
        in place onto ``OUT[c, h, i, j]`` for unified Outgoing and Incoming operands.
        """
        pid = tl.program_id(0)
        ch_idx = tl.program_id(1)
        c = (ch_idx // M).to(tl.int64)
        h = (ch_idx % M).to(tl.int64)
        m64 = tl.full((), M, tl.int64)
        l64 = tl.full((), L, tl.int64)
        nh = (m64 - h) % m64

        num_ib = tl.cdiv(L, BM)
        num_jb = tl.cdiv(L, BN)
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
        i_in = i_offs < L
        j_in = j_offs < L
        i64 = i_offs.to(tl.int64)
        j64 = j_offs.to(tl.int64)

        ll64 = l64 * l64
        out_base = (c * m64 + h) * ll64
        u_base = (c * m64 + h) * ll64
        v_base = (c * m64 + nh) * ll64
        du_base = c * l64 * BAND_STRIDE
        dv_base = c * l64 * BAND_STRIDE

        out_ptrs = OUT_ptr + out_base + i64[:, None] * l64 + j64[None, :]
        acc = tl.load(out_ptrs, mask=i_in[:, None] & j_in[None, :], other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

        # Term 1: D_U[c, i, k] @ (V_bulk[c, nh, j, k] + delta_{h,0} D_V[c, j, k])^T
        near_diag_h0 = (h == 0) & (tl.abs(ib - jb) <= 1)
        for ks in tl.static_range(K_STEPS):
            k0 = i0 - BAND_W + ks * BK
            k_t = k0 + tl.arange(0, BK)
            k_in = (k_t >= 0) & (k_t < L)
            k_safe = tl.where(k_in, k_t, 0).to(tl.int64)

            off_u = k_t[None, :] - i_offs[:, None] + BAND_W
            in_du = i_in[:, None] & k_in[None, :] & (off_u >= 0) & (off_u <= 2 * BAND_W)
            off_u_s = tl.where(in_du, off_u, 0).to(tl.int64)
            du_tile = tl.load(
                DU_ptr + du_base + i64[:, None] * BAND_STRIDE + off_u_s,
                mask=in_du,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)

            v_tile = tl.load(
                V_BULK_ptr + v_base + j64[:, None] * l64 + k_safe[None, :],
                mask=j_in[:, None] & k_in[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)

            if near_diag_h0:
                off_v = k_t[None, :] - j_offs[:, None] + BAND_W
                in_dv = j_in[:, None] & k_in[None, :] & (off_v >= 0) & (off_v <= 2 * BAND_W)
                off_v_s = tl.where(in_dv, off_v, 0).to(tl.int64)
                dv_t1 = tl.load(
                    DV_ptr + dv_base + j64[:, None] * BAND_STRIDE + off_v_s,
                    mask=in_dv,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.bfloat16)
                # V_bulk[c, 0] is already 0 on |j - k| <= BAND_W, so replacing avoids any double count.
                v_tile = tl.where(in_dv, dv_t1, v_tile)

            acc = tl.dot(du_tile, tl.trans(v_tile), acc)

        # Term 2: U_bulk[c, h, i, k] @ D_V[c, j, k]^T (U_bulk[c, 0] is already 0 on |i - k| <= BAND_W)
        for ks in tl.static_range(K_STEPS):
            k0 = j0 - BAND_W + ks * BK
            k_t = k0 + tl.arange(0, BK)
            k_in = (k_t >= 0) & (k_t < L)
            k_safe = tl.where(k_in, k_t, 0).to(tl.int64)

            off_v = k_t[None, :] - j_offs[:, None] + BAND_W
            in_dv = j_in[:, None] & k_in[None, :] & (off_v >= 0) & (off_v <= 2 * BAND_W)
            off_v_s = tl.where(in_dv, off_v, 0).to(tl.int64)
            dv_tile = tl.load(
                DV_ptr + dv_base + j64[:, None] * BAND_STRIDE + off_v_s,
                mask=in_dv,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.bfloat16)

            u_tile = tl.load(
                U_BULK_ptr + u_base + i64[:, None] * l64 + k_safe[None, :],
                mask=i_in[:, None] & k_in[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)

            acc = tl.dot(u_tile, tl.trans(dv_tile), acc)

        tl.store(out_ptrs, acc.to(tl.bfloat16), mask=i_in[:, None] & j_in[None, :], eviction_policy="evict_first")


# ------------------------------------------------------------------ Shared Stage-1/3 + SM120 Butterfly Runners


class _ChunkedOrbitTriMulBase:
    """Channel-chunked Stage-1 + in-place Stage-3 shared cleanly by BF16 Butterfly and Pre-Butterfly NVFP4."""

    def __init__(
        self,
        w: TriangleMultiplicationWeights,
        m_copies: int,
        length_l: int,
        device: torch.device,
        *,
        outgoing: bool,
        channel_chunk: int,
        fast_variance: bool = True,
        linear_backend: str = "cute",
    ) -> None:
        self.w = w
        self.m = int(m_copies)
        self.length_l = int(length_l)
        self.c = int(w.ln_scale.shape[0])
        self.device = device
        self.outgoing = bool(outgoing)
        self.cc = min(max(1, int(channel_chunk)), self.c)
        self.fast_variance = bool(fast_variance)
        self.linear_backend = linear_backend

        self.ln_s = w.ln_scale.to(device=device, dtype=torch.bfloat16).contiguous()
        self.ln_o = w.ln_offset.to(device=device, dtype=torch.bfloat16).contiguous()
        self.cen_s = w.center_scale.to(device=device, dtype=torch.bfloat16).contiguous()
        self.cen_o = w.center_offset.to(device=device, dtype=torch.bfloat16).contiguous()
        self.w_out = w.w_output.to(device=device, dtype=torch.bfloat16).contiguous()
        self.w_gating = w.w_gating.to(device=device, dtype=torch.bfloat16).contiguous()

        w_ga = w.w_gate[:, 0::2].to(device=device, dtype=torch.bfloat16).contiguous()
        w_pa = w.w_projection[:, 0::2].to(device=device, dtype=torch.bfloat16).contiguous()
        w_gb = w.w_gate[:, 1::2].to(device=device, dtype=torch.bfloat16).contiguous()
        w_pb = w.w_projection[:, 1::2].to(device=device, dtype=torch.bfloat16).contiguous()

        self._chunk_ranges: list[tuple[int, int]] = [
            (c0, min(c0 + self.cc, self.c)) for c0 in range(0, self.c, self.cc)
        ]
        # Unified outgoing layout: outgoing uses (u=a, v=b); incoming uses (u=b[-h]^T, v=a[-h]^T).
        self._w4_chunks: list[torch.Tensor] = []
        for c0, c1 in self._chunk_ranges:
            if self.outgoing:
                w4 = torch.cat([w_ga[:, c0:c1], w_pa[:, c0:c1], w_gb[:, c0:c1], w_pb[:, c0:c1]], dim=1).contiguous()
            else:
                w4 = torch.cat([w_gb[:, c0:c1], w_pb[:, c0:c1], w_ga[:, c0:c1], w_pa[:, c0:c1]], dim=1).contiguous()
            self._w4_chunks.append(w4)
        self._neg_h = [(-h) % self.m for h in range(self.m)]

    @torch.no_grad()
    def _project_chunk_uv(
        self,
        z_orb: torch.Tensor,
        w4: torch.Tensor,
        cc: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Row-banded fused Stage-1 producing ``(u_chunk, v_chunk)`` of shape ``[cc, M, L, L]`` BF16."""
        u_c = torch.empty((cc, self.m, self.length_l, self.length_l), device=self.device, dtype=torch.bfloat16)
        v_c = torch.empty((cc, self.m, self.length_l, self.length_l), device=self.device, dtype=torch.bfloat16)
        rb_step = self.length_l if self.length_l <= 1024 else STAGE_ROW_BAND
        for h in range(self.m):
            z_src = z_orb[h] if self.outgoing else z_orb[self._neg_h[h]].transpose(0, 1)
            for r0 in range(0, self.length_l, rb_step):
                r1 = min(r0 + rb_step, self.length_l)
                p4 = layer_norm_linear(
                    z_src[r0:r1],
                    self.ln_s,
                    self.ln_o,
                    w4,
                    fast_variance=self.fast_variance,
                    backend=self.linear_backend,
                )
                gu, pu, gv, pv = p4.chunk(4, dim=-1)
                u_c[:, h, r0:r1, :] = (torch.sigmoid(gu) * pu).permute(2, 0, 1)
                v_c[:, h, r0:r1, :] = (torch.sigmoid(gv) * pv).permute(2, 0, 1)
                del p4, gu, pu, gv, pv
        return u_c, v_c

    @torch.no_grad()
    def _epilogue_inplace(self, raw_out: torch.Tensor, z_orb: torch.Tensor) -> torch.Tensor:
        """Overwrite ``raw_out [M, L, L, C]`` in place with Stage-3 ``TriMul`` update (zero 3rd full grid)."""
        raw_flat = raw_out.view(self.m * self.length_l, self.length_l, self.c)
        z_flat = z_orb.view(self.m * self.length_l, self.length_l, self.c)
        total_rows = self.m * self.length_l
        rb_step = STAGE_ROW_BAND if self.length_l > 1024 else min(total_rows, 1024)
        for r0 in range(0, total_rows, rb_step):
            r1 = min(r0 + rb_step, total_rows)
            proj = layer_norm_linear(
                raw_flat[r0:r1],
                self.cen_s,
                self.cen_o,
                self.w_out,
                fast_variance=self.fast_variance,
                backend=self.linear_backend,
            )
            gate = layer_norm_linear(
                z_flat[r0:r1],
                self.ln_s,
                self.ln_o,
                self.w_gating,
                fast_variance=self.fast_variance,
                backend=self.linear_backend,
            )
            raw_flat[r0:r1].copy_(proj * torch.sigmoid(gate))
            del proj, gate
        return raw_out


class BF16ButterflyTriMulRunner(_ChunkedOrbitTriMulBase):
    """Channel-chunked ``BF16`` pure-real Butterfly ``TriMul`` runner (exact Gate 103 contraction)."""

    @torch.no_grad()
    def run(self, z_orb: torch.Tensor) -> torch.Tensor:
        raw_out = torch.empty_like(z_orb)
        for (c0, c1), w4 in zip(self._chunk_ranges, self._w4_chunks, strict=True):
            cc = c1 - c0
            u_c, v_c = self._project_chunk_uv(z_orb, w4, cc)
            out_c = gate103._contract_orbit_chunk_real(
                u_c, v_c, outgoing=True, gemm_dt=torch.bfloat16, out_dt=torch.bfloat16
            )
            del u_c, v_c
            raw_out[:, :, :, c0:c1] = out_c.permute(1, 2, 3, 0)
            del out_c
        return self._epilogue_inplace(raw_out, z_orb)

    def close(self) -> None:
        return None


class PreButterflyNVFP4TriMulRunner(_ChunkedOrbitTriMulBase):
    """Native SM120 ``cuBLASLt`` ``NVFP4`` Pre-Butterfly Covalent-Split ``W = 16`` ``TriMul`` runner."""

    def __init__(
        self,
        w: TriangleMultiplicationWeights,
        m_copies: int,
        length_l: int,
        device: torch.device,
        *,
        outgoing: bool,
        channel_chunk: int,
        mode_policy: str,
        dispatch_mode: str,
        ext: Any,
        workspace: torch.Tensor,
        band_w: int = DEFAULT_BAND_W,
        fast_variance: bool = True,
        linear_backend: str = "cute",
    ) -> None:
        if not (0 <= int(band_w) <= DEFAULT_BAND_W):
            raise ValueError(
                f"band_w must be in [0, {DEFAULT_BAND_W}] for Triton COV_BAND_STRIDE={COV_BAND_STRIDE} / "
                f"K_STEPS={TRITON_EPILOGUE_K_STEPS}, got {band_w}"
            )
        if not _HAS_TRITON:
            raise RuntimeError("Triton is required for SM120 Pre-Butterfly NVFP4 TriMul")
        if ext is None or workspace is None:
            raise RuntimeError("Native cuBLASLt NVFP4 extension and workspace are required")
        super().__init__(
            w, m_copies, length_l, device,
            outgoing=outgoing, channel_chunk=channel_chunk,
            fast_variance=fast_variance, linear_backend=linear_backend,
        )
        self.mode_policy = resolve_mode_policy(mode_policy, self.m)
        self.dispatch_mode = dispatch_mode
        self.ext = ext
        self.workspace = workspace
        self.band_w = int(band_w)

        self.k_pad = round_up(self.length_l, 32)
        self.l_pad, self.kb_pad = nvfp4_scale_shape(self.length_l, self.k_pad)
        self.n_pairs = (self.m - 1) // 2 if self.m > 2 else 0

        self._q_f32, self._s_inv_f32 = gate103._real_cyclic_dft_matrices(self.m, device)
        self._q_bf16 = self._q_f32.to(torch.bfloat16).contiguous()

        self._plans: dict[int, int] = {}
        self._n_streams = 4 if self.dispatch_mode == "nvfp4_cublaslt_4stream" else 1
        # Pre-create plans for every batch size needed (chunk sizes and chunk * n_pairs).
        needed_batches: set[int] = set()
        for c0, c1 in self._chunk_ranges:
            cc = c1 - c0
            needed_batches.add(cc)
            if self.n_pairs > 0:
                needed_batches.add(cc * self.n_pairs)
        dummy_s = torch.empty((1, self.l_pad, self.kb_pad), device=device, dtype=torch.uint8)
        ws_per = int(self.workspace.nbytes) // self._n_streams
        for b_cnt in sorted(needed_batches):
            if self.dispatch_mode == "nvfp4_cublaslt_batched":
                pid = int(
                    self.ext.create_batched_plan(
                        b_cnt,
                        self.l_pad,
                        self.l_pad,
                        self.k_pad,
                        "bf16",
                        self.l_pad * self.k_pad,
                        self.l_pad * self.k_pad,
                        self.l_pad * self.l_pad,
                        dummy_s,
                        dummy_s,
                        int(self.workspace.nbytes),
                    )
                )
            elif self.dispatch_mode in ("nvfp4_cublaslt_4stream", "nvfp4_cublaslt_cached_loop"):
                pid = int(
                    self.ext.create_channel_plan(
                        self.l_pad,
                        self.l_pad,
                        self.k_pad,
                        "bf16",
                        self._n_streams,
                        dummy_s[0],
                        dummy_s[0],
                        ws_per,
                    )
                )
            else:
                raise ValueError(f"unsupported dispatch_mode {self.dispatch_mode!r}")
            self._plans[b_cnt] = pid
        del dummy_s

    def close(self) -> None:
        for pid in self._plans.values():
            try:
                self.ext.destroy_plan(pid)
            except Exception:
                pass
        self._plans.clear()

    def _pack_46(self, x_bll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused Triton ``4/6`` E2M1 pack + ``128x4`` scale swizzle on contiguous ``[B, L, L]``."""
        x_c = x_bll.contiguous()
        b_cnt = int(x_c.shape[0])
        amax = x_c.abs().amax(dim=(-2, -1)).float()
        g_scale = (amax / (E2M1_MAX * E4M3_MAX)).contiguous()
        q_out = torch.empty((b_cnt, self.l_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
        s_swiz = torch.empty((b_cnt, self.l_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
        _prebutterfly_pack_swizzle_46_kernel[(self.l_pad, b_cnt)](
            x_c,
            g_scale,
            q_out,
            s_swiz.view(torch.float8_e4m3fn),
            self.length_l,
            self.l_pad,
            self.k_pad,
            self.kb_pad,
            BLOCK_KB=32,
            num_warps=4,
        )
        return q_out, s_swiz, g_scale

    def _gemm_nvfp4(
        self,
        a_q: torch.Tensor,
        a_s: torch.Tensor,
        b_q: torch.Tensor,
        b_s: torch.Tensor,
        o_pad: torch.Tensor,
    ) -> None:
        """Compute ``o_pad[b] = A[b] @ B[b]^T`` via native SM120 ``cuBLASLt`` ``VEC16_UE4M3``."""
        b_cnt = int(a_q.shape[0])
        pid = self._plans[b_cnt]
        # cuBLASLt TN computes D_row[M, N] = A_row @ B_row^T when lt_a = B_row, lt_b = A_row.
        if self.dispatch_mode == "nvfp4_cublaslt_batched":
            self.ext.run_batched_plan(pid, b_q, a_q, b_s, a_s, o_pad, self.workspace)
        else:
            self.ext.run_channel_loop(
                pid,
                b_cnt,
                b_q,
                a_q,
                b_s,
                a_s,
                o_pad,
                self.workspace,
                b_q[0].nbytes,
                a_q[0].nbytes,
                b_s[0].nbytes,
                a_s[0].nbytes,
                o_pad[0].nbytes,
            )

    @torch.no_grad()
    def _nvfp4_bmm_1mode(
        self,
        x_bll: torch.Tensor,
        y_bll: torch.Tensor,
        *,
        pack_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None,
        gemm_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None,
    ) -> torch.Tensor:
        b_cnt = int(x_bll.shape[0])
        e_p0 = _cuda_mark(pack_events is not None)
        xq, xs, gx = self._pack_46(x_bll)
        yq, ys, gy = self._pack_46(y_bll)
        e_p1 = _cuda_mark(pack_events is not None)
        if pack_events is not None:
            pack_events.append((e_p0, e_p1))

        o_pad = torch.empty((b_cnt, self.l_pad, self.l_pad), device=self.device, dtype=torch.bfloat16)
        e_g0 = _cuda_mark(gemm_events is not None)
        self._gemm_nvfp4(xq, xs, yq, ys, o_pad)
        e_g1 = _cuda_mark(gemm_events is not None)
        if gemm_events is not None:
            gemm_events.append((e_g0, e_g1))
        del xq, xs, yq, ys
        out_f = o_pad[:, : self.length_l, : self.length_l].float() * (gx * gy).view(b_cnt, 1, 1)
        del o_pad
        return out_f

    @torch.no_grad()
    def run(
        self,
        z_orb: torch.Tensor,
        *,
        stage_ms_out: dict[str, float] | None = None,
    ) -> torch.Tensor:
        use_ev = stage_ms_out is not None and self.device.type == "cuda"
        ev_map: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
            "stage1_proj_ms": [],
            "stage2_cov_split_ms": [],
            "stage2_dft_ms": [],
            "stage2_nvfp4_pack_ms": [],
            "stage2_nvfp4_gemm_ms": [],
            "stage2_cov_epilogue_ms": [],
            "stage3_out_epilogue_ms": [],
        }

        raw_out = torch.empty_like(z_orb)
        num_tiles = ceil_div(self.length_l, TRITON_EPILOGUE_BM) * ceil_div(self.length_l, TRITON_EPILOGUE_BN)

        for (c0, c1), w4 in zip(self._chunk_ranges, self._w4_chunks, strict=True):
            cc = c1 - c0
            e0 = _cuda_mark(use_ev)
            u_c, v_c = self._project_chunk_uv(z_orb, w4, cc)
            e1 = _cuda_mark(use_ev)
            if use_ev:
                ev_map["stage1_proj_ms"].append((e0, e1))

            # Pre-Butterfly covalent split on h = 0, |i - j| <= 16 (extract D_U, D_V and zero u_c[:,0], v_c[:,0]).
            e0 = _cuda_mark(use_ev)
            d_u = torch.empty((cc, self.length_l, COV_BAND_STRIDE), device=self.device, dtype=torch.bfloat16)
            d_v = torch.empty((cc, self.length_l, COV_BAND_STRIDE), device=self.device, dtype=torch.bfloat16)
            u0 = u_c[:, 0]
            v0 = v_c[:, 0]
            _extract_and_zero_cov_band_kernel[(self.length_l, cc)](
                u0, d_u, self.length_l, u0.stride(0), u0.stride(1),
                BAND_W=self.band_w, BAND_STRIDE=COV_BAND_STRIDE, BAND_PAD=COV_BAND_PAD,
                num_warps=2,
            )
            _extract_and_zero_cov_band_kernel[(self.length_l, cc)](
                v0, d_v, self.length_l, v0.stride(0), v0.stride(1),
                BAND_W=self.band_w, BAND_STRIDE=COV_BAND_STRIDE, BAND_PAD=COV_BAND_PAD,
                num_warps=2,
            )
            e1 = _cuda_mark(use_ev)
            if use_ev:
                ev_map["stage2_cov_split_ms"].append((e0, e1))

            # Frequency-domain bulk contraction.
            if self.m == 2:
                e_d0 = _cuda_mark(use_ev)
                u_p = (u_c[:, 0] + u_c[:, 1]).mul_(_INV_SQRT2)
                v_p = (v_c[:, 0] + v_c[:, 1]).mul_(_INV_SQRT2)
                e_d1 = _cuda_mark(use_ev)
                if use_ev:
                    ev_map["stage2_dft_ms"].append((e_d0, e_d1))

                if self.mode_policy == "dc_bf16":
                    e_g0 = _cuda_mark(use_ev)
                    op_f = torch.bmm(u_p, v_p.transpose(1, 2)).float()
                    e_g1 = _cuda_mark(use_ev)
                    if use_ev:
                        ev_map["stage2_nvfp4_gemm_ms"].append((e_g0, e_g1))
                else:
                    op_f = self._nvfp4_bmm_1mode(
                        u_p, v_p,
                        pack_events=ev_map["stage2_nvfp4_pack_ms"] if use_ev else None,
                        gemm_events=ev_map["stage2_nvfp4_gemm_ms"] if use_ev else None,
                    )
                del u_p, v_p

                e_d0 = _cuda_mark(use_ev)
                u_m = (u_c[:, 0] - u_c[:, 1]).mul_(_INV_SQRT2)
                v_m = (v_c[:, 0] - v_c[:, 1]).mul_(_INV_SQRT2)
                e_d1 = _cuda_mark(use_ev)
                if use_ev:
                    ev_map["stage2_dft_ms"].append((e_d0, e_d1))

                om_f = self._nvfp4_bmm_1mode(
                    u_m, v_m,
                    pack_events=ev_map["stage2_nvfp4_pack_ms"] if use_ev else None,
                    gemm_events=ev_map["stage2_nvfp4_gemm_ms"] if use_ev else None,
                )
                del u_m, v_m

                e_d0 = _cuda_mark(use_ev)
                out_c = torch.empty((cc, 2, self.length_l, self.length_l), device=self.device, dtype=torch.bfloat16)
                out_c[:, 0] = (op_f + om_f).to(torch.bfloat16)
                out_c[:, 1] = (op_f - om_f).to(torch.bfloat16)
                del op_f, om_f
                e_d1 = _cuda_mark(use_ev)
                if use_ev:
                    ev_map["stage2_dft_ms"].append((e_d0, e_d1))
            else:
                e_d0 = _cuda_mark(use_ev)
                u_hat = torch.matmul(self._q_bf16, u_c.reshape(cc, self.m, -1)).view(
                    cc, self.m, self.length_l, self.length_l
                )
                v_hat = torch.matmul(self._q_bf16, v_c.reshape(cc, self.m, -1)).view(
                    cc, self.m, self.length_l, self.length_l
                )
                e_d1 = _cuda_mark(use_ev)
                if use_ev:
                    ev_map["stage2_dft_ms"].append((e_d0, e_d1))

                o_hat = torch.empty((cc, self.m, self.length_l, self.length_l), device=self.device, dtype=torch.float32)

                # DC mode (k = 0)
                if self.mode_policy == "dc_bf16":
                    e_g0 = _cuda_mark(use_ev)
                    o_hat[:, 0] = torch.bmm(u_hat[:, 0], v_hat[:, 0].transpose(1, 2)).float()
                    e_g1 = _cuda_mark(use_ev)
                    if use_ev:
                        ev_map["stage2_nvfp4_gemm_ms"].append((e_g0, e_g1))
                else:
                    o_hat[:, 0] = self._nvfp4_bmm_1mode(
                        u_hat[:, 0], v_hat[:, 0],
                        pack_events=ev_map["stage2_nvfp4_pack_ms"] if use_ev else None,
                        gemm_events=ev_map["stage2_nvfp4_gemm_ms"] if use_ev else None,
                    )

                # Interior conjugate frequency pairs batched across all n_pairs in 4 packs + 4 cuBLASLt calls.
                if self.n_pairs > 0:
                    b_pairs = cc * self.n_pairs
                    r_slice = slice(1, 2 * self.n_pairs, 2)
                    i_slice = slice(2, 2 * self.n_pairs + 1, 2)
                    u_r = u_hat[:, r_slice].reshape(b_pairs, self.length_l, self.length_l).contiguous()
                    u_i = u_hat[:, i_slice].reshape(b_pairs, self.length_l, self.length_l).contiguous()
                    v_r = v_hat[:, r_slice].reshape(b_pairs, self.length_l, self.length_l).contiguous()
                    v_i = v_hat[:, i_slice].reshape(b_pairs, self.length_l, self.length_l).contiguous()

                    e_p0 = _cuda_mark(use_ev)
                    ur_q, ur_s, g_ur = self._pack_46(u_r)
                    ui_q, ui_s, g_ui = self._pack_46(u_i)
                    vr_q, vr_s, g_vr = self._pack_46(v_r)
                    vi_q, vi_s, g_vi = self._pack_46(v_i)
                    e_p1 = _cuda_mark(use_ev)
                    if use_ev:
                        ev_map["stage2_nvfp4_pack_ms"].append((e_p0, e_p1))
                    del u_r, u_i, v_r, v_i

                    o_pad = torch.empty((b_pairs, self.l_pad, self.l_pad), device=self.device, dtype=torch.bfloat16)
                    e_g0 = _cuda_mark(use_ev)
                    self._gemm_nvfp4(ur_q, ur_s, vr_q, vr_s, o_pad)
                    rr = o_pad[:, : self.length_l, : self.length_l].float() * (g_ur * g_vr).view(b_pairs, 1, 1)
                    self._gemm_nvfp4(ui_q, ui_s, vi_q, vi_s, o_pad)
                    ii = o_pad[:, : self.length_l, : self.length_l].float() * (g_ui * g_vi).view(b_pairs, 1, 1)
                    o_hat[:, r_slice] = (rr + ii).view(cc, self.n_pairs, self.length_l, self.length_l)
                    del rr, ii

                    self._gemm_nvfp4(ui_q, ui_s, vr_q, vr_s, o_pad)
                    ir = o_pad[:, : self.length_l, : self.length_l].float() * (g_ui * g_vr).view(b_pairs, 1, 1)
                    self._gemm_nvfp4(ur_q, ur_s, vi_q, vi_s, o_pad)
                    ri = o_pad[:, : self.length_l, : self.length_l].float() * (g_ur * g_vi).view(b_pairs, 1, 1)
                    o_hat[:, i_slice] = (ir - ri).view(cc, self.n_pairs, self.length_l, self.length_l)
                    e_g1 = _cuda_mark(use_ev)
                    if use_ev:
                        ev_map["stage2_nvfp4_gemm_ms"].append((e_g0, e_g1))
                    del ir, ri, o_pad, ur_q, ur_s, ui_q, ui_s, vr_q, vr_s, vi_q, vi_s

                # Even Nyquist mode (k = M - 1)
                if self.m % 2 == 0:
                    o_hat[:, self.m - 1] = self._nvfp4_bmm_1mode(
                        u_hat[:, self.m - 1], v_hat[:, self.m - 1],
                        pack_events=ev_map["stage2_nvfp4_pack_ms"] if use_ev else None,
                        gemm_events=ev_map["stage2_nvfp4_gemm_ms"] if use_ev else None,
                    )
                del u_hat, v_hat

                e_d0 = _cuda_mark(use_ev)
                out_c = torch.matmul(self._s_inv_f32, o_hat.reshape(cc, self.m, -1)).view(
                    cc, self.m, self.length_l, self.length_l
                ).to(torch.bfloat16)
                del o_hat
                e_d1 = _cuda_mark(use_ev)
                if use_ev:
                    ev_map["stage2_dft_ms"].append((e_d0, e_d1))

            # Exact fused Triton W = 16 spatial covalent epilogue over all M slices.
            e_ep0 = _cuda_mark(use_ev)
            _prebutterfly_cov_w16_epilogue_kernel[(num_tiles, cc * self.m)](
                out_c,
                u_c,
                v_c,
                d_u,
                d_v,
                self.m,
                self.length_l,
                BAND_W=self.band_w,
                BAND_STRIDE=COV_BAND_STRIDE,
                BM=TRITON_EPILOGUE_BM,
                BN=TRITON_EPILOGUE_BN,
                BK=TRITON_EPILOGUE_BK,
                K_STEPS=TRITON_EPILOGUE_K_STEPS,
                GROUP_M=4,
                num_warps=4,
                num_stages=TRITON_EPILOGUE_NUM_STAGES,
            )
            e_ep1 = _cuda_mark(use_ev)
            if use_ev:
                ev_map["stage2_cov_epilogue_ms"].append((e_ep0, e_ep1))

            raw_out[:, :, :, c0:c1] = out_c.permute(1, 2, 3, 0)
            del u_c, v_c, d_u, d_v, out_c

        e_s0 = _cuda_mark(use_ev)
        out_final = self._epilogue_inplace(raw_out, z_orb)
        e_s1 = _cuda_mark(use_ev)
        if use_ev:
            ev_map["stage3_out_epilogue_ms"].append((e_s0, e_s1))
            torch.cuda.synchronize(self.device)
            assert stage_ms_out is not None
            total = 0.0
            for k, pairs in ev_map.items():
                val = sum(float(a.elapsed_time(b)) for a, b in pairs)
                stage_ms_out[k] = round(val, 4)
                total += val
            stage_ms_out["stage_sum_ms"] = round(total, 4)
        return out_final


def _cuda_mark(enabled: bool) -> Any:
    if not enabled:
        return None
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


# ------------------------------------------------------------------ GPU Telemetry & Alternating Timing


def _resolve_card_bus_id(device: torch.device) -> str | None:
    """Resolve active GPU PCI bus ID prioritizing ``SF_CARD_BUS`` strictly."""
    sf_bus = os.environ.get("SF_CARD_BUS", "").strip()
    if sf_bus:
        return sf_bus
    req_bus = os.environ.get("SF_REQUIRE_PCI_BUS", "").strip()
    if req_bus and len(re.split(r"[, \t]+", req_bus)) == 1:
        return req_bus
    return _active_pci_bus_id(device)


def _query_nvidia_smi_by_bus(bus_id: str | None) -> dict[str, Any]:
    """Query SM clock, power, and throttle reasons strictly via ``nvidia-smi -i <SF_CARD_BUS>``."""
    cmd = ["nvidia-smi"]
    if bus_id:
        cmd.extend(["-i", bus_id])
    cmd.extend([
        "--query-gpu=pci.bus_id,clocks.current.sm,clocks.max.sm,power.draw,power.limit,clocks_throttle_reasons.active",
        "--format=csv,noheader,nounits",
    ])
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        if not out:
            return {"error": "empty nvidia-smi output", "queried_bus_id": bus_id}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 6:
            return {"raw": out, "queried_bus_id": bus_id}
        return {
            "pci_bus_id": parts[0],
            "sm_clock_mhz": float(parts[1]) if parts[1] not in ("N/A", "[N/A]") else None,
            "sm_clock_max_mhz": float(parts[2]) if parts[2] not in ("N/A", "[N/A]") else None,
            "power_draw_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]") else None,
            "power_limit_w": float(parts[4]) if parts[4] not in ("N/A", "[N/A]") else None,
            "throttle_reasons": parts[5],
            "queried_bus_id": bus_id,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "queried_bus_id": bus_id}


def _measure_arm_peak_memory(
    fn: Callable[[], torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    """Measure primary allocated and secondary reserved peak VRAM for one clean call."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    out = fn()
    torch.cuda.synchronize(device)
    alloc_gib = float(torch.cuda.max_memory_allocated(device)) / GIB
    resv_gib = float(torch.cuda.max_memory_reserved(device)) / GIB
    del out
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "peak_allocated_gib": round(alloc_gib, 4),
        "peak_reserved_gib": round(resv_gib, 4),
    }


def _time_paired_alternating_cuda(
    arms: dict[str, Callable[[], torch.Tensor]],
    *,
    warmup: int,
    repeats: int,
    device: torch.device,
    bus_id: str | None,
) -> dict[str, dict[str, Any]]:
    """Warm every arm in forward and reverse order, then run ``repeats`` alternating CUDA-event rounds."""
    names = list(arms.keys())
    if not names:
        return {}

    # Warm every variant in alternating order before timed rounds (gpu-ab-kernel-timing).
    for w_idx in range(max(1, int(warmup))):
        w_order = names if (w_idx % 2 == 0) else list(reversed(names))
        for nm in w_order:
            out = arms[nm]()
            del out
    torch.cuda.synchronize(device)

    times_ms: dict[str, list[float]] = {nm: [] for nm in names}
    clocks_mhz: dict[str, list[float]] = {nm: [] for nm in names}
    powers_w: dict[str, list[float]] = {nm: [] for nm in names}
    throttles: dict[str, set[str]] = {nm: set() for nm in names}
    power_limits: list[float] = []
    observed_bus: str | None = bus_id

    for r in range(int(repeats)):
        order = names if (r % 2 == 0) else list(reversed(names))
        for nm in order:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            ev0.record()
            out = arms[nm]()
            ev1.record()
            torch.cuda.synchronize(device)
            times_ms[nm].append(float(ev0.elapsed_time(ev1)))
            del out
            tel = _query_nvidia_smi_by_bus(bus_id)
            if tel.get("pci_bus_id"):
                observed_bus = str(tel["pci_bus_id"])
            if tel.get("sm_clock_mhz") is not None:
                clocks_mhz[nm].append(float(tel["sm_clock_mhz"]))
            if tel.get("power_draw_w") is not None:
                powers_w[nm].append(float(tel["power_draw_w"]))
            if tel.get("power_limit_w") is not None:
                power_limits.append(float(tel["power_limit_w"]))
            if tel.get("throttle_reasons"):
                throttles[nm].add(str(tel["throttle_reasons"]))

    summary: dict[str, dict[str, Any]] = {}
    for nm in names:
        t_stats = gate86.summarize_timings_ms(times_ms[nm])
        c_list = clocks_mhz[nm]
        p_list = powers_w[nm]
        summary[nm] = {
            "timing": t_stats,
            "telemetry": {
                "pci_bus_id": observed_bus,
                "sm_clock_mhz_med": round(statistics.median(c_list), 1) if c_list else None,
                "sm_clock_mhz_min": round(min(c_list), 1) if c_list else None,
                "sm_clock_mhz_max": round(max(c_list), 1) if c_list else None,
                "power_draw_w_med": round(statistics.median(p_list), 1) if p_list else None,
                "power_limit_w": round(statistics.median(power_limits), 1) if power_limits else None,
                "throttle_reasons": sorted(throttles[nm]),
                "clock_samples": len(c_list),
            },
        }
    return summary


# ------------------------------------------------------------------ Real & Synthetic Input Builders


@torch.no_grad()
def load_real_af3_block0_orbit_input(
    case_name: str,
    prepared_dir: Path,
    weights_path: Path | None,
    device: torch.device,
    *,
    seed: int = 1,
) -> tuple[
    torch.Tensor,
    gate104.OrbitLayout,
    TriangleMultiplicationWeights,
    TriangleMultiplicationWeights,
]:
    """Capture exact AF3 Pairformer block-0 ``Z_orb [M, L, L, 128]`` via Gate 105 (zero dense ``[N,N,128]``!)."""
    wpath = e2e_driver._resolve_weights_path("af3", weights_path)
    if wpath is None or not wpath.is_file():
        raise FileNotFoundError(f"Missing AF3 weights (set --weights or STREAMFOLD_AF3_WEIGHTS): {wpath}")
    case_spec = bench_driver.discover_cases(prepared_dir=prepared_dir, cases_filter=(case_name,))[0]
    bpath = case_spec.batch_for("af3")
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"Missing af3 batch for {case_name} under {prepared_dir}: {bpath}")

    params = load_af3_params(wpath).to(device=device)
    config = OfficialAF3Config()
    w_out, w_in = gate72._bind_block0_trimul_weights(params, device)
    batch, _, _ = e2e_driver._load_batch_from_path("af3", bpath, device)
    try:
        layout = gate104.build_orbit_layout_from_batch("af3", batch, device=device, use_cyclic_relsym=True)
        if layout is None:
            raise RuntimeError(f"case {case_name} produced no cyclic OrbitLayout")
        cyc_layout = gate105._ensure_cyclic_layout(layout)
        pol = FastPolicy(backend="cute", dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
        model = AF3Model(
            params,
            config,
            AF3PrecisionPolicy("official"),
            fast_policy=pol,
            offload_whole_template=False,
            offload_whole_trunk=False,
            atom_layout="packed",
        )
        gathers = model.atom_gathers(batch)
        with gate105.patch_gate105_whole_trunk_runtime(
            "af3",
            layout=cyc_layout,
            l_orb_dtype=torch.bfloat16,
            use_cyclic_relsym=True,
            policy=pol,
            bmm_dtype=torch.bfloat16,
            channel_chunk=32,
            num_pairformer_layers=0,
        ):
            trunk_out = model.run_trunk(
                batch,
                num_recycles=0,
                generator=torch.Generator("cpu").manual_seed(seed),
                gathers=gathers,
            )
        pair_obj = trunk_out["pair"]
        if not isinstance(pair_obj, gate105.OrbitPair):
            raise RuntimeError(f"expected OrbitPair from Gate 105 trunk hook, got {type(pair_obj).__name__}")
        z_orb = pair_obj.z_orb.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        del trunk_out, pair_obj, model, gathers
    finally:
        del params, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return z_orb, cyc_layout, w_out, w_in


@torch.no_grad()
def build_synthetic_8k_dimer_from_4k(
    z_orb_4k: torch.Tensor,  # [2, 1901, 1901, 128]
    target_l: int = 4096,
    band_w: int = DEFAULT_BAND_W,
) -> torch.Tensor:
    """Tile real ``4k_10fd`` ``z_orb`` smoothly to ``[2, target_l, target_l, 128]`` preserving real covalent spikes."""
    m, src_l, _, c = z_orb_4k.shape
    if m != 2:
        raise ValueError(f"expected M=2 source dimer, got M={m}")
    dev = z_orb_4k.device
    idx = torch.arange(target_l, device=dev, dtype=torch.long) % src_l
    z_syn = torch.empty((2, target_l, target_l, c), device=dev, dtype=z_orb_4k.dtype)
    for h in range(2):
        # Row-banded copy keeps peak temporary tiny (< 0.5 GiB).
        for r0 in range(0, target_l, STAGE_ROW_BAND):
            r1 = min(r0 + STAGE_ROW_BAND, target_l)
            rows_src = z_orb_4k[h].index_select(0, idx[r0:r1])
            z_syn[h, r0:r1].copy_(rows_src.index_select(1, idx))
            del rows_src

    # Overwrite h=0 exact |i - j| <= band_w strip with real diagonal offsets from 4k_10fd so covalent spikes
    # sit strictly on the true diagonal |i - j| <= 16 rather than repeating at modulo boundaries.
    for delta in range(-band_w, band_w + 1):
        i_lo = max(0, -delta)
        i_hi = min(target_l, target_l - delta)
        if i_lo >= i_hi:
            continue
        i_t = torch.arange(i_lo, i_hi, device=dev, dtype=torch.long)
        j_t = i_t + delta
        src_max = src_l - abs(delta)
        src_i = (i_t % src_max) + max(0, -delta)
        src_j = src_i + delta
        z_syn[0, i_t, j_t] = z_orb_4k[0, src_i, src_j]
    return z_syn.contiguous()


# ------------------------------------------------------------------ Pre-checks (CPU & CUDA)


def run_cpu_precheck(shapes: Sequence[str]) -> dict[str, Any]:
    """Run CPU-only 32 GB RTX 5090 VRAM pre-check + exact Pre-Butterfly algebra verification."""
    mem_rows: dict[str, Any] = {}
    all_fit = True
    for name in shapes:
        if name not in SHAPE_SPECS:
            raise ValueError(f"unknown shape {name!r}; expected subset of {tuple(SHAPE_SPECS)}")
        spec = SHAPE_SPECS[name]
        est = estimate_sm120_trimul_peak_gib(spec["n_tokens"], spec["m_copies"], spec["length_l"])
        est["synthetic_input"] = bool(spec["synthetic_input"])
        mem_rows[name] = est
        if not est["fits_32gb_butterfly"]:
            all_fit = False

    # Explicit Section 2.3 contrast on 8k_dimer: cc=16 fits <= 22.55 GiB vs cc=32 > 31.36 GiB OOM.
    dimer_cc16 = estimate_sm120_trimul_peak_gib(8192, 2, 4096, cc=16)
    dimer_cc32 = estimate_sm120_trimul_peak_gib(8192, 2, 4096, cc=32)

    # Exact CPU Pre-Butterfly Outgoing & Incoming identity check across M in {2, 5, 12}.
    gen = torch.Generator(device="cpu").manual_seed(107)
    alg_checks: list[dict[str, Any]] = []
    alg_ok = True
    for m in (2, 5, 12):
        cc, length_l = 4, 48
        a = torch.randn((cc, m, length_l, length_l), generator=gen, dtype=torch.float32)
        b = torch.randn((cc, m, length_l, length_l), generator=gen, dtype=torch.float32)
        idx = torch.arange(length_l)
        band = (idx[:, None] - idx[None, :]).abs() <= DEFAULT_BAND_W
        a[:, 0] = torch.where(band, a[:, 0] * 40.0, a[:, 0])
        b[:, 0] = torch.where(band, b[:, 0] * 40.0, b[:, 0])
        neg_idx = torch.tensor([(-h) % m for h in range(m)], dtype=torch.long)
        for outgoing in (True, False):
            ref = gate103._contract_orbit_chunk_real(a, b, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32)
            if outgoing:
                u, v = a, b
            else:
                u = b[:, neg_idx].transpose(-1, -2).contiguous()
                v = a[:, neg_idx].transpose(-1, -2).contiguous()
            du, u_bulk = extract_and_zero_cov_band_torch(u, band_w=DEFAULT_BAND_W)
            dv, v_bulk = extract_and_zero_cov_band_torch(v, band_w=DEFAULT_BAND_W)
            out = gate103._contract_orbit_chunk_real(
                u_bulk, v_bulk, outgoing=True, gemm_dt=torch.float32, out_dt=torch.float32
            )
            out = prebutterfly_cov_w16_epilogue_torch(out, u_bulk, v_bulk, du, dv, band_w=DEFAULT_BAND_W)
            rel = float((out - ref).norm().item() / max(float(ref.norm().item()), 1e-12))
            ok = rel <= 1e-5
            alg_ok = alg_ok and ok
            alg_checks.append({"m": m, "outgoing": outgoing, "rel_rmse": round(rel, 9), "passed": ok})

    smem_ok = TRITON_EPILOGUE_SMEM_FP32_BYTES <= RTX4090_MAX_SMEM_BYTES
    passed = bool(
        all_fit
        and dimer_cc16["fits_32gb_butterfly"]
        and dimer_cc16["prebutterfly_nvfp4_gib"] <= 22.55
        and (not dimer_cc32["fits_32gb_butterfly"])
        and dimer_cc32["bf16_butterfly_gib"] > RTX5090_USABLE_VRAM_GIB
        and alg_ok
        and smem_ok
    )
    return {
        "gate": "gate107_sm120_check_only",
        "commit": _git_head(),
        "passed": passed,
        "usable_vram_gib": RTX5090_USABLE_VRAM_GIB,
        "triton_epilogue_smem_bf16_bytes": TRITON_EPILOGUE_SMEM_BF16_BYTES,
        "triton_epilogue_smem_fp32_bytes": TRITON_EPILOGUE_SMEM_FP32_BYTES,
        "smem_fits_rtx4090_101376": smem_ok,
        "shapes": mem_rows,
        "dimer_cc16_vs_cc32_contrast": {"cc16": dimer_cc16, "cc32": dimer_cc32},
        "prebutterfly_algebra_checks": alg_checks,
    }


@torch.no_grad()
def check_packer_46_parity(
    x_bll: torch.Tensor,
    g_sc: torch.Tensor,
    q_ref: torch.Tensor,
    s_ref: torch.Tensor,
    q_cand: torch.Tensor,
    s_cand: torch.Tensor,
    *,
    length_l: int,
    l_pad: int,
    k_pad: int,
    max_pack_rel: float = 1e-2,
    max_quant_err_delta: float = 5e-4,
    min_byte_match_frac: float = 0.99,
) -> dict[str, float]:
    """Verify Triton ``4/6`` packer against PyTorch reference across 4 invariants (matches Gate 86).

    Fast reciprocal-multiply in Triton (``tl.div_rn``) can differ by 1 FP32 ULP from IEEE ``/``,
    flipping ``~0.02%`` of borderline ``4/6`` tie-break blocks (``pack_rel ~ 0.005-0.009`` vs
    Gate 86's ``< 1e-2`` bar) while leaving quantization MSE identical to ``< 1e-5`` and padding
    strictly zero. Checking all 4 invariants rejects swizzle, nibble, tail, and padding bugs.
    """
    dq_ref_full = dequantize_nvfp4_packed_torch(q_ref, s_ref, g_sc, l_pad, k_pad)
    dq_cand_full = dequantize_nvfp4_packed_torch(q_cand, s_cand, g_sc, l_pad, k_pad)
    dq_ref = dq_ref_full[:, :length_l, :length_l]
    dq_cand = dq_cand_full[:, :length_l, :length_l]
    x_f = x_bll.float()
    x_norm = max(float(x_f.norm().item()), 1e-12)

    pack_rel = float((dq_cand - dq_ref).norm().item() / max(float(dq_ref.norm().item()), 1e-12))
    quant_err_ref = float((dq_ref - x_f).norm().item() / x_norm)
    quant_err_cand = float((dq_cand - x_f).norm().item() / x_norm)
    quant_err_delta = abs(quant_err_cand - quant_err_ref)
    scale_match = float((s_cand == s_ref).float().mean().item())
    nibble_match = float((q_cand == q_ref).float().mean().item())
    pad_row_max = float(dq_cand_full[:, length_l:, :].abs().max().item()) if l_pad > length_l else 0.0
    pad_col_max = float(dq_cand_full[:, :, length_l:].abs().max().item()) if k_pad > length_l else 0.0
    pad_max_abs = max(pad_row_max, pad_col_max)

    if (
        pack_rel > max_pack_rel
        or quant_err_delta > max_quant_err_delta
        or scale_match < min_byte_match_frac
        or nibble_match < min_byte_match_frac
        or pad_max_abs > 0.0
    ):
        raise RuntimeError(
            f"Triton 4/6 packer parity failed (L={length_l}): "
            f"pack_rel={pack_rel:.6f} (<= {max_pack_rel}), "
            f"quant_err_delta={quant_err_delta:.6f} (<= {max_quant_err_delta}), "
            f"scale_match={scale_match:.6f} (>= {min_byte_match_frac}), "
            f"nibble_match={nibble_match:.6f} (>= {min_byte_match_frac}), "
            f"pad_max_abs={pad_max_abs:.6g} (== 0)"
        )
    return {
        "pack_rel_rmse": round(pack_rel, 7),
        "quant_err_ref": round(quant_err_ref, 7),
        "quant_err_cand": round(quant_err_cand, 7),
        "quant_err_delta": round(quant_err_delta, 7),
        "scale_byte_match_frac": round(scale_match, 6),
        "nibble_byte_match_frac": round(nibble_match, 6),
        "pad_max_abs": pad_max_abs,
    }


@torch.no_grad()
def verify_triton_and_nvfp4_precheck_cuda(
    ext: Any,
    dispatch_mode: str,
    workspace: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Pre-check Triton 4/6 packer, W=16 epilogue, and NVFP4 runner mirroring timed calls (including tails)."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton unavailable on CUDA pre-check")
    gen = torch.Generator(device=device).manual_seed(10701)
    checks: list[dict[str, Any]] = []

    # Cover both M=2 (Hadamard) and M=5 (odd DFT) with non-multiple-of-64/128 tail lengths.
    for m, length_l in ((2, 193), (5, 97)):
        cc = 16
        # 1. Parity of _prebutterfly_pack_swizzle_46_kernel vs pure-Torch reference (Gate 86 4-invariant check).
        x_bll = torch.randn((cc, length_l, length_l), generator=gen, device=device, dtype=torch.bfloat16)
        g_sc = (x_bll.abs().amax(dim=(-2, -1)).float() / (E2M1_MAX * E4M3_MAX)).contiguous()
        q_ref, s_ref = pack_swizzle_46_bulk_torch(x_bll, g_sc)

        k_pad = round_up(length_l, 32)
        l_pad, kb_pad = nvfp4_scale_shape(length_l, k_pad)
        q_tri = torch.empty((cc, l_pad, k_pad // 2), device=device, dtype=torch.uint8)
        s_tri = torch.empty((cc, l_pad, kb_pad), device=device, dtype=torch.uint8)
        _prebutterfly_pack_swizzle_46_kernel[(l_pad, cc)](
            x_bll, g_sc, q_tri, s_tri.view(torch.float8_e4m3fn),
            length_l, l_pad, k_pad, kb_pad, BLOCK_KB=32, num_warps=4,
        )
        torch.cuda.synchronize(device)
        pack_stats = check_packer_46_parity(
            x_bll, g_sc, q_ref, s_ref, q_tri, s_tri,
            length_l=length_l, l_pad=l_pad, k_pad=k_pad,
        )
        pack_rel = pack_stats["pack_rel_rmse"]

        # 2. Exact parity of _prebutterfly_cov_w16_epilogue_kernel vs pure-Torch reference.
        u = torch.randn((cc, m, length_l, length_l), generator=gen, device=device, dtype=torch.bfloat16)
        v = torch.randn((cc, m, length_l, length_l), generator=gen, device=device, dtype=torch.bfloat16)
        idx = torch.arange(length_l, device=device)
        band = (idx[:, None] - idx[None, :]).abs() <= DEFAULT_BAND_W
        u[:, 0] = torch.where(band, u[:, 0] * 30.0, u[:, 0])
        v[:, 0] = torch.where(band, v[:, 0] * 30.0, v[:, 0])

        du_ref, u_bulk_ref = extract_and_zero_cov_band_torch(u, band_w=DEFAULT_BAND_W)
        dv_ref, v_bulk_ref = extract_and_zero_cov_band_torch(v, band_w=DEFAULT_BAND_W)
        base_out = torch.randn((cc, m, length_l, length_l), generator=gen, device=device, dtype=torch.bfloat16)
        epi_ref = prebutterfly_cov_w16_epilogue_torch(base_out, u_bulk_ref, v_bulk_ref, du_ref, dv_ref, band_w=DEFAULT_BAND_W)

        u_tri = u.clone()
        v_tri = v.clone()
        du_tri = torch.empty((cc, length_l, COV_BAND_STRIDE), device=device, dtype=torch.bfloat16)
        dv_tri = torch.empty((cc, length_l, COV_BAND_STRIDE), device=device, dtype=torch.bfloat16)
        _extract_and_zero_cov_band_kernel[(length_l, cc)](
            u_tri[:, 0], du_tri, length_l, u_tri[:, 0].stride(0), u_tri[:, 0].stride(1),
            BAND_W=DEFAULT_BAND_W, BAND_STRIDE=COV_BAND_STRIDE, BAND_PAD=COV_BAND_PAD, num_warps=2,
        )
        _extract_and_zero_cov_band_kernel[(length_l, cc)](
            v_tri[:, 0], dv_tri, length_l, v_tri[:, 0].stride(0), v_tri[:, 0].stride(1),
            BAND_W=DEFAULT_BAND_W, BAND_STRIDE=COV_BAND_STRIDE, BAND_PAD=COV_BAND_PAD, num_warps=2,
        )
        epi_tri = base_out.clone()
        num_tiles = ceil_div(length_l, TRITON_EPILOGUE_BM) * ceil_div(length_l, TRITON_EPILOGUE_BN)
        _prebutterfly_cov_w16_epilogue_kernel[(num_tiles, cc * m)](
            epi_tri, u_tri, v_tri, du_tri, dv_tri, m, length_l,
            BAND_W=DEFAULT_BAND_W, BAND_STRIDE=COV_BAND_STRIDE,
            BM=TRITON_EPILOGUE_BM, BN=TRITON_EPILOGUE_BN, BK=TRITON_EPILOGUE_BK,
            K_STEPS=TRITON_EPILOGUE_K_STEPS, GROUP_M=4, num_warps=4, num_stages=TRITON_EPILOGUE_NUM_STAGES,
        )
        torch.cuda.synchronize(device)
        epi_rel = float((epi_tri.float() - epi_ref.float()).norm().item() / max(float(epi_ref.float().norm().item()), 1e-12))
        if epi_rel > 5e-3:
            raise RuntimeError(f"Triton W=16 epilogue mismatch on (M={m}, L={length_l}): rel_rmse={epi_rel}")

        # 3. End-to-end runner check (2 calls mirroring cached launch path) for outgoing & incoming.
        c_dim = 64
        w_syn = TriangleMultiplicationWeights(
            ln_scale=torch.ones((c_dim,), device=device, dtype=torch.bfloat16),
            ln_offset=torch.zeros((c_dim,), device=device, dtype=torch.bfloat16),
            w_projection=(torch.randn((c_dim, 2 * c_dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.08),
            w_gate=(torch.randn((c_dim, 2 * c_dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.08),
            center_scale=torch.ones((c_dim,), device=device, dtype=torch.bfloat16),
            center_offset=torch.zeros((c_dim,), device=device, dtype=torch.bfloat16),
            w_output=(torch.randn((c_dim, c_dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.08),
            w_gating=(torch.randn((c_dim, c_dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.08),
        )
        z_syn = (torch.randn((m, length_l, length_l, c_dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.5)
        z_syn[0] = torch.where(band.unsqueeze(-1), z_syn[0] * 25.0, z_syn[0])
        for outgoing in (True, False):
            ref_fp32 = orbit_trimul_reference_fp32(w_syn, z_syn, outgoing=outgoing, channel_chunk=32)
            runner = PreButterflyNVFP4TriMulRunner(
                w_syn, m, length_l, device,
                outgoing=outgoing, channel_chunk=32, mode_policy="auto",
                dispatch_mode=dispatch_mode, ext=ext, workspace=workspace,
            )
            try:
                out0 = runner.run(z_syn)
                out1 = runner.run(z_syn)
                torch.cuda.synchronize(device)
                det2x = bool(torch.equal(out0, out1))
                acc = gate86.accuracy_metrics_f64(out0.reshape(-1, c_dim), ref_fp32.reshape(-1, c_dim))
            finally:
                runner.close()
            if not det2x:
                raise RuntimeError(f"PreButterflyNVFP4TriMulRunner non-deterministic on (M={m}, L={length_l}, outgoing={outgoing})")
            if acc["cosine_sim"] < 0.990:
                raise RuntimeError(f"PreButterflyNVFP4TriMulRunner low cosine on (M={m}, L={length_l}, outgoing={outgoing}): {acc}")
            checks.append({
                "m": m,
                "length_l": length_l,
                "outgoing": outgoing,
                "pack_rel_rmse": round(pack_rel, 7),
                "epilogue_rel_rmse": round(epi_rel, 7),
                "runner_rel_rmse": acc["rel_rmse"],
                "runner_cos": acc["cosine_sim"],
                "det2x": det2x,
            })
    return {"passed": True, "cases": checks}


# ------------------------------------------------------------------ Full SM120 Benchmark Driver


def _require_sm120_cuda(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Gate 107 Check B requires a Blackwell SM120 CUDA GPU (use --check-only on CPU)")
    major, minor = torch.cuda.get_device_capability(device)
    if (major * 10 + minor) < 120:
        raise RuntimeError(
            f"Gate 107 Check B requires Blackwell SM >= 120 for native NVFP4; found SM {major}{minor} "
            f"({torch.cuda.get_device_name(device)}). Refusing to fall back."
        )
    return major, minor


def _spread_overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return not (float(a["max_ms"]) < float(b["min_ms"]) or float(b["max_ms"]) < float(a["min_ms"]))


def run_sm120_benchmark(
    *,
    shapes: Sequence[str],
    directions: Sequence[str],
    mode_policy: str,
    warmup: int,
    repeats: int,
    prepared_dir: Path,
    weights_path: Path | None,
    device: torch.device,
) -> dict[str, Any]:
    """Run Check B native SM120 NVFP4 Pre-Butterfly TriMul microbenchmark across requested shapes."""
    major, minor = _require_sm120_cuda(device)
    bus_id = _resolve_card_bus_id(device)
    _log(
        f"device={torch.cuda.get_device_name(device)} (SM{major}{minor}), "
        f"bus={bus_id}, shapes={list(shapes)}, directions={list(directions)}, "
        f"mode_policy={mode_policy}, warmup={warmup}, repeats={repeats}"
    )

    ext, ext_info = load_gate72_cublaslt_extension()
    caps = ext_info.get("capabilities", {})
    if not (caps.get("has_cuda_r_4f_e2m1") and caps.get("has_vec16_ue4m3")):
        raise RuntimeError(f"cuBLASLt lacks native NVFP4 symbols: {ext_info}")
    workspace = torch.empty((CUBLASLT_WORKSPACE_BYTES,), device=device, dtype=torch.uint8)
    nv_chk = verify_nvfp4_nonuniform_scales(ext, device, workspace)
    if nv_chk.get("cublaslt", {}).get("status") != "verified":
        raise RuntimeError(f"cuBLASLt NVFP4 non-uniform scale verification failed: {nv_chk} (ext_info={ext_info})")
    batch_chk = verify_cublaslt_batched_per_channel_scales(ext, device, workspace)
    dispatch_mode = "nvfp4_cublaslt_batched" if batch_chk.get("status") == "verified" else "nvfp4_cublaslt_4stream"
    _log(f"cuBLASLt NVFP4 verified; dispatch_mode={dispatch_mode} (batched_status={batch_chk.get('status')})")

    precheck = verify_triton_and_nvfp4_precheck_cuda(ext, dispatch_mode, workspace, device)
    _log(f"Triton/NVFP4 pre-check passed ({len(precheck['cases'])} cases)")

    # Keep a CPU copy of 4k_10fd z_orb when needed to construct synthetic 8k_dimer without re-running trunk.
    cached_4k_cpu: tuple[torch.Tensor, TriangleMultiplicationWeights, TriangleMultiplicationWeights] | None = None
    need_4k_for_dimer = "8k_dimer" in shapes

    results_by_shape: dict[str, Any] = {}
    for shape_name in shapes:
        if shape_name not in SHAPE_SPECS:
            raise ValueError(f"unknown shape {shape_name!r}; expected subset of {tuple(SHAPE_SPECS)}")
        spec = SHAPE_SPECS[shape_name]
        n_tok = int(spec["n_tokens"])
        m_copies = int(spec["m_copies"])
        length_l = int(spec["length_l"])
        cc = select_channel_chunk(length_l)
        eff_policy = resolve_mode_policy(mode_policy, m_copies)
        mem_est = estimate_sm120_trimul_peak_gib(n_tok, m_copies, length_l, cc=cc)
        synthetic_input = bool(spec["synthetic_input"])

        _log(
            f"[{shape_name}] loading input (N={n_tok}, M={m_copies}, L={length_l}, cc={cc}, "
            f"policy={eff_policy}, synthetic={synthetic_input})..."
        )
        layout: gate104.OrbitLayout | None = None
        if not synthetic_input:
            z_orb, layout, w_out, w_in = load_real_af3_block0_orbit_input(
                spec["source_case"], prepared_dir, weights_path, device, seed=1
            )
            if shape_name == "4k_10fd" and need_4k_for_dimer:
                cached_4k_cpu = (z_orb.cpu(), w_out, w_in)
        else:
            if cached_4k_cpu is None:
                z4k, _, w_out_4k, w_in_4k = load_real_af3_block0_orbit_input(
                    "4k_10fd", prepared_dir, weights_path, device, seed=1
                )
                cached_4k_cpu = (z4k.cpu(), w_out_4k, w_in_4k)
                del z4k
                gc.collect()
                torch.cuda.empty_cache()
            z4k_gpu = cached_4k_cpu[0].to(device=device)
            w_out, w_in = cached_4k_cpu[1], cached_4k_cpu[2]
            z_orb = build_synthetic_8k_dimer_from_4k(z4k_gpu, target_l=length_l, band_w=DEFAULT_BAND_W)
            del z4k_gpu
            gc.collect()
            torch.cuda.empty_cache()

        shape_doc: dict[str, Any] = {
            "shape": shape_name,
            "n_tokens": n_tok,
            "m_copies": m_copies,
            "length_l": length_l,
            "channel_chunk": cc,
            "mode_policy": eff_policy,
            "synthetic_input": synthetic_input,
            "vram_precheck": mem_est,
            "directions": {},
        }

        for direction in directions:
            if direction not in DEFAULT_DIRECTIONS:
                raise ValueError(f"unknown direction {direction!r}; expected 'outgoing' or 'incoming'")
            outgoing = direction == "outgoing"
            w = w_out if outgoing else w_in

            # Compute exact FP32 reference (subset 256 rows for L > 2048 to stay OOM-free on 32 GB RTX 5090).
            sampled_ref = length_l > 2048
            if sampled_ref:
                half = 128
                r_mid = max(half, length_l // 2 - half // 2)
                row_idx = torch.cat([
                    torch.arange(0, half, device=device, dtype=torch.long),
                    torch.arange(r_mid, min(r_mid + half, length_l), device=device, dtype=torch.long),
                ])
                ref_gpu = orbit_trimul_reference_fp32(
                    w, z_orb, outgoing=outgoing, fast_variance=True, row_idx=row_idx, channel_chunk=cc
                )
                ref_cpu = ref_gpu.cpu()
                del ref_gpu
            else:
                row_idx = None
                ref_gpu = orbit_trimul_reference_fp32(
                    w, z_orb, outgoing=outgoing, fast_variance=True, row_idx=None, channel_chunk=cc
                )
                ref_cpu = ref_gpu.cpu()
                del ref_gpu
            gc.collect()
            torch.cuda.empty_cache()

            def _score_orb(out_t: torch.Tensor, _ref=ref_cpu, _ridx=row_idx) -> dict[str, float]:
                cand = out_t if _ridx is None else out_t[:, _ridx]
                ref_dev = _ref.to(device=out_t.device)
                m_res = gate86.accuracy_metrics_f64(
                    cand.reshape(-1, TRIMUL_CHANNELS), ref_dev.reshape(-1, TRIMUL_CHANNELS)
                )
                del ref_dev
                return {"rel_rmse": m_res["rel_rmse"], "cos": m_res["cosine_sim"], "max_abs": m_res["max_abs"]}

            bf16_runner = BF16ButterflyTriMulRunner(
                w, m_copies, length_l, device, outgoing=outgoing, channel_chunk=cc, fast_variance=True
            )
            nv4_runner = PreButterflyNVFP4TriMulRunner(
                w, m_copies, length_l, device,
                outgoing=outgoing, channel_chunk=cc, mode_policy=eff_policy,
                dispatch_mode=dispatch_mode, ext=ext, workspace=workspace,
                band_w=DEFAULT_BAND_W, fast_variance=True,
            )

            try:
                def _run_bf16_butt(_r=bf16_runner, _z=z_orb) -> torch.Tensor:
                    return _r.run(_z)

                def _run_nv4(_r=nv4_runner, _z=z_orb) -> torch.Tensor:
                    return _r.run(_z)

                # 1. Accuracy + det5x + isolated peak memory for bf16_butterfly.
                out_bf16 = _run_bf16_butt()
                acc_bf16 = _score_orb(out_bf16)
                del out_bf16
                det5x_bf16 = gate86._check_det_5x(_run_bf16_butt, device)
                mem_bf16 = _measure_arm_peak_memory(_run_bf16_butt, device)

                # 2. Accuracy + det5x + sub-stage ms + isolated peak memory for prebutterfly_nvfp4.
                out_nv4 = _run_nv4()
                acc_nv4 = _score_orb(out_nv4)
                del out_nv4
                det5x_nv4 = gate86._check_det_5x(_run_nv4, device)
                stage_ms: dict[str, float] = {}
                stage_out = nv4_runner.run(z_orb, stage_ms_out=stage_ms)
                del stage_out
                mem_nv4 = _measure_arm_peak_memory(_run_nv4, device)

                # 3. Optional dense_bf16 arm when it fits 32 GB VRAM (4k_10fd only).
                act_dense: torch.Tensor | None = None
                pair_mask_dense: torch.Tensor | None = None
                mem_dense: dict[str, float] | None = None
                acc_dense: dict[str, float] | None = None
                det5x_dense: bool | None = None

                arms_to_time: dict[str, Callable[[], torch.Tensor]] = {}
                if mem_est["fits_32gb_dense"] and layout is not None:
                    max_tok_idx = int(layout.unit_idx.max().item())
                    if max_tok_idx >= n_tok:
                        raise ValueError(
                            f"layout.unit_idx max ({max_tok_idx}) >= n_tok ({n_tok}) for {shape_name} "
                            f"(layout.n_pad={layout.n_pad})"
                        )
                    act_dense = torch.zeros((n_tok, n_tok, TRIMUL_CHANNELS), device=device, dtype=torch.bfloat16)
                    gate104.expand_orbit_layout_to_pair(z_orb, act_dense, layout)
                    pair_mask_dense = torch.ones((n_tok, n_tok), device=device, dtype=torch.bool)

                    def _run_dense(
                        _a=act_dense, _m=pair_mask_dense, _w=w, _out=outgoing
                    ) -> torch.Tensor:
                        return triangle_multiplication(
                            _a, _m, _w, outgoing=_out, fast_variance=True,
                            backend="cute", residual=False, band_rows=DENSE_BAND_ROWS, contraction="cublas",
                        )

                    out_d = _run_dense()
                    out_d_orb = gate104.project_pair_to_orbit_layout(out_d, layout, device, dtype=torch.bfloat16)
                    acc_dense = _score_orb(out_d_orb)
                    del out_d, out_d_orb
                    det5x_dense = gate86._check_det_5x(_run_dense, device)
                    mem_dense = _measure_arm_peak_memory(_run_dense, device)
                    arms_to_time["dense_bf16"] = _run_dense

                arms_to_time["bf16_butterfly"] = _run_bf16_butt
                arms_to_time["prebutterfly_nvfp4"] = _run_nv4

                paired = _time_paired_alternating_cuda(
                    arms_to_time, warmup=warmup, repeats=repeats, device=device, bus_id=bus_id
                )

                t_bf16 = paired["bf16_butterfly"]["timing"]
                t_nv4 = paired["prebutterfly_nvfp4"]["timing"]
                tel_bf16 = paired["bf16_butterfly"]["telemetry"]
                tel_nv4 = paired["prebutterfly_nvfp4"]["telemetry"]

                sp_nv4_vs_bf16 = _ratio(t_bf16["median_ms"], t_nv4["median_ms"])
                clk_bf16 = tel_bf16.get("sm_clock_mhz_med")
                clk_nv4 = tel_nv4.get("sm_clock_mhz_med")
                clk_ratio = _ratio(clk_nv4, clk_bf16) if (clk_nv4 and clk_bf16) else None
                time_x_clock_proxy = (
                    round(sp_nv4_vs_bf16 * clk_ratio, 4)
                    if (sp_nv4_vs_bf16 is not None and clk_ratio is not None)
                    else None
                )
                overlaps = _spread_overlaps(t_bf16, t_nv4)
                planner_rec = (
                    "prebutterfly_nvfp4"
                    if (sp_nv4_vs_bf16 is not None and sp_nv4_vs_bf16 >= 1.05 and not overlaps)
                    else "bf16_butterfly_preferred"
                )

                if mem_est["fits_32gb_dense"] and "dense_bf16" in paired:
                    t_dense = paired["dense_bf16"]["timing"]
                    dense_entry: dict[str, Any] = {
                        "status": "ok",
                        "timing": t_dense,
                        "memory": mem_dense,
                        "accuracy": acc_dense,
                        "det5x": det5x_dense,
                        "telemetry": paired["dense_bf16"]["telemetry"],
                    }
                    sp_nv4_vs_dense = _ratio(t_dense["median_ms"], t_nv4["median_ms"])
                    sp_bf16_vs_dense = _ratio(t_dense["median_ms"], t_bf16["median_ms"])
                else:
                    dense_entry = {
                        "status": "oom_predicted_gt_31.36_gib",
                        "predicted_peak_gib": mem_est["dense_bf16_gib"],
                        "usable_vram_gib": RTX5090_USABLE_VRAM_GIB,
                    }
                    sp_nv4_vs_dense = None
                    sp_bf16_vs_dense = None

                dir_doc = {
                    "direction": direction,
                    "reference_mode": "subset_256_rows_exact_fp32" if sampled_ref else "full_grid_exact_fp32",
                    "dense_bf16": dense_entry,
                    "bf16_butterfly": {
                        "status": "ok",
                        "timing": t_bf16,
                        "memory": mem_bf16,
                        "accuracy": acc_bf16,
                        "det5x": det5x_bf16,
                        "telemetry": tel_bf16,
                    },
                    "prebutterfly_nvfp4": {
                        "status": "ok",
                        "timing": t_nv4,
                        "memory": mem_nv4,
                        "accuracy": acc_nv4,
                        "det5x": det5x_nv4,
                        "stage_ms": stage_ms,
                        "telemetry": tel_nv4,
                    },
                    "speedup_nvfp4_vs_bf16_butterfly": sp_nv4_vs_bf16,
                    "speedup_nvfp4_vs_dense_bf16": sp_nv4_vs_dense,
                    "speedup_bf16_butterfly_vs_dense_bf16": sp_bf16_vs_dense,
                    "clock_ratio_nvfp4_over_bf16": clk_ratio,
                    "time_times_clock_proxy_not_profiled_cycles": time_x_clock_proxy,
                    "spread_overlaps_nvfp4_vs_bf16": overlaps,
                    "planner_recommendation": planner_rec,
                }
                shape_doc["directions"][direction] = dir_doc
                _log(
                    f"[{shape_name}/{direction}] bf16_butt={t_bf16['median_ms']:.2f}ms "
                    f"(alloc={mem_bf16['peak_allocated_gib']}GiB, rmse={acc_bf16['rel_rmse']}, det5x={det5x_bf16}) "
                    f"nvfp4={t_nv4['median_ms']:.2f}ms ({sp_nv4_vs_bf16}x vs bf16_butt, "
                    f"alloc={mem_nv4['peak_allocated_gib']}GiB, rmse={acc_nv4['rel_rmse']}, "
                    f"cos={acc_nv4['cos']}, det5x={det5x_nv4}, rec={planner_rec}) "
                    f"dense={dense_entry['status']}"
                )
            finally:
                bf16_runner.close()
                nv4_runner.close()
                del bf16_runner, nv4_runner, ref_cpu
                if "act_dense" in locals() and act_dense is not None:
                    del act_dense, pair_mask_dense
                gc.collect()
                torch.cuda.empty_cache()

        results_by_shape[shape_name] = shape_doc
        del z_orb, w_out, w_in
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "gate": "gate107_b_sm120_prebutterfly_trimul",
        "preview_notice": "SM120 RTX 5090 same-family preview (does not replace RTX PRO 6000 record timing)",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "sm_capability": f"SM{major}{minor}",
        "pci_bus_id": bus_id,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated (primary) / max_memory_reserved (secondary)",
        "dispatch_mode": dispatch_mode,
        "cublaslt_capabilities": caps,
        "warmup": int(warmup),
        "repeats": int(repeats),
        "mode_policy_requested": mode_policy,
        "triton_epilogue_smem_bf16_bytes": TRITON_EPILOGUE_SMEM_BF16_BYTES,
        "triton_epilogue_smem_fp32_bytes": TRITON_EPILOGUE_SMEM_FP32_BYTES,
        "precheck": precheck,
        "shapes": results_by_shape,
    }


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shapes", default=",".join(DEFAULT_SHAPES), help="Comma- or '+'-separated shape names")
    p.add_argument("--directions", default=",".join(DEFAULT_DIRECTIONS), help="Comma- or '+'-separated directions")
    p.add_argument("--mode-policy", choices=VALID_MODE_POLICIES, default="auto")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check-only", action="store_true", help="Run CPU VRAM pre-check and algebra verification only")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    shapes = _split_items(args.shapes)
    directions = _split_items(args.directions)
    if not shapes:
        raise ValueError("--shapes must name at least one shape")
    if not directions:
        raise ValueError("--directions must name at least one direction")

    if args.check_only:
        doc = run_cpu_precheck(shapes)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(doc, indent=2, sort_keys=True), flush=True)
        return 0 if doc["passed"] else 1

    device = torch.device(args.device)
    doc = run_sm120_benchmark(
        shapes=shapes,
        directions=directions,
        mode_policy=args.mode_policy,
        warmup=int(args.warmup),
        repeats=int(args.repeats),
        prepared_dir=args.prepared_dir,
        weights_path=args.weights,
        device=device,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _log(f"wrote {args.out_json}")
    else:
        print(json.dumps(doc, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
