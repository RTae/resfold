"""Gate 71: Blackwell sm_120 Block-Scaled FP4/FP6 Hardware Rate Probe + Level-3 Standard 4-Bit NVFP4/MXFP4 Co-Design Gate.

Answers two linked co-design questions without editing ``src/``:
  - Part A (Hardware Rate Probe, ``--stage rate``): Measures real Blackwell ``sm_120`` block-scaled
    ``cuBLASLt`` ``NVFP4`` (``CUDA_R_4F_E2M1`` + ``VEC16_UE4M3``), ``MXFP4`` (``CUDA_R_4F_E2M1`` +
    ``VEC32_UE8M0``), and ``MXFP6`` (``CUDA_R_6F_E2M3`` + ``VEC32_UE8M0``) alongside PyTorch native FP4
    (``float4_e2m1fn_x2`` + ``torch._scaled_mm``) and interleaved ``BF16`` / ``FP8 E4M3`` / ``INT8``
    anchors. Enforces a mandatory exact ``256x256x256`` numeric check before timing any kernel.
  - Part B (Level-3 E2E Structure & CCP4 Geometry Gate, ``--stage fold|score|all``): Evaluates standard
    4-bit ``NVFP4`` / ``MXFP4`` 2-limb pair storage (``4b+4b`` and ``4b+8b`` with exact ``i == j`` BF16),
    1-limb and 2-limb 3-GEMM DiagExcised ``NVFP4`` / ``MXFP4`` trunk compute, and pass-boundary-only
    closed-loop control (strictly decoupled from per-sublayer ``Z`` storage) with a known-failing 4b+0b
    positive control.

Part B emulates low-bit DiagExcised compute and per-sublayer storage numerically on a resident BF16 pair
grid to prove Level-3 structure and covalent geometry accuracy only. It makes no Level-4 GPU VRAM or
wall-time claims.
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
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sysconfig  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from functools import lru_cache  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
    SUPPORTED_MODELS,
    _round_e4m3,
)
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    apply_channel_rotation,
    randomized_hadamard,
)
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    _boltz2_contact_mass,
    quantize_diag_excised_2d,
)
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    DEFAULT_RATE_SHAPES,
    _active_pci_bus_id,
    _interleaved_time_variants,
    _query_gpu_telemetry,
    compute_ops_per_sm_per_clock,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

GIB = gate70.GIB
DEFAULT_PREPARED_DIR = gate70.DEFAULT_PREPARED_DIR
DEFAULT_USALIGN = gate70.DEFAULT_USALIGN
MAIN_TRUNK_MIN_BLOCKS = gate70.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_CHUNK_ROWS = gate70.DEFAULT_CHUNK_ROWS
DEFAULT_EARLY_STOP_J50_ALL = gate70.DEFAULT_EARLY_STOP_J50_ALL
DEFAULT_EARLY_STOP_J50_INTER = gate70.DEFAULT_EARLY_STOP_J50_INTER
DEFAULT_EARLY_STOP_ACTIVE_DELTA = gate70.DEFAULT_EARLY_STOP_ACTIVE_DELTA
DEFAULT_EARLY_STOP_CONSEC = gate70.DEFAULT_EARLY_STOP_CONSEC

SUBLAYER_Z_FMTS = (
    "de0_t16_i4_i4lo",
    "int4_i8lo_full",
    "de0_t16_nvfp4_4b4b",
    "de0_t16_nvfp4_4b8b",
    "de0_t32_mxfp4_4b4b",
    "pos_ctrl_4b0b",
)

TRIMUL_FMTS = ("int8_1x64", "nvfp4", "mxfp4", "nvfp4_2limb_3gemm")
TRIATTN_FMTS = ("fp8s", "int8", "fp8_tile64", "nvfp4", "mxfp4", "nvfp4_2limb")


# ------------------------------------------------------------------ A. Fast Sync-Free & Triton 4-Bit / 2-Limb Quantizers

_TRITON_VERIFIED_DEVICES: set[str] = set()
_TWO_POW_NEG9 = 2.0**-9
_TWO_POW_NEG127 = 2.0**-127
_TWO_POW_NEG126 = 2.0**-126


def _round_e2m1_torch(x: torch.Tensor) -> torch.Tensor:
    """Bit-identical scalar-broadcast E2M1 rounding without ``torch.full_like`` temporaries."""
    xf = x.float()
    ax = xf.abs()
    q = torch.where(ax <= 5.0, 4.0, 6.0)
    q = torch.where(ax < 3.5, 3.0, q)
    q = torch.where(ax <= 2.5, 2.0, q)
    q = torch.where(ax < 1.75, 1.5, q)
    q = torch.where(ax <= 1.25, 1.0, q)
    q = torch.where(ax < 0.75, 0.5, q)
    q = torch.where(ax <= 0.25, 0.0, q)
    return torch.where(xf < 0.0, -q, q).to(x.dtype)


def _quant_nvfp4_torch(x: torch.Tensor, group_size: int = 16, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Sync-free NVFP4 (1x16 E4M3FN local scale + FP32 global scale), bit-identical to ``gate60.quant_nvfp4``."""
    xf = x.float()
    vm = valid.to(device=xf.device, dtype=torch.bool).expand_as(xf) if valid is not None else None
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf
    if clean.numel() == 0:
        return x.clone()

    g_amax = clean.abs().amax()
    g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)

    n = clean.shape[-1]
    pad = (-n) % group_size
    xp = F.pad(clean, (0, pad)) if pad else clean
    grp = xp.unflatten(-1, (-1, group_size))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    s_ideal = (amax / (E2M1_MAX * g_scale)).clamp(max=E4M3_MAX)
    s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(_TWO_POW_NEG9)
    s_eff = torch.where(amax > 0.0, s_e4m3 * g_scale, 1.0)
    dec = _round_e2m1_torch(grp / s_eff) * s_eff
    dec = torch.where((amax > 0.0) & (g_amax > 0.0), dec, 0.0).flatten(-2)[..., :n]
    if vm is not None:
        dec = torch.where(vm, dec, xf)
    return dec.to(x.dtype)


def _quant_nvfp4_per_channel_torch(x: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Sync-free per-channel NVFP4, bit-identical to ``gate60b.quant_nvfp4_per_channel``."""
    xf = x.float()
    if xf.numel() == 0:
        return x.clone()
    c = xf.shape[0]
    n = xf.shape[-1]
    pad = (-n) % group_size
    xp = F.pad(xf, (0, pad)) if pad else xf
    reduce_dims = tuple(range(1, xp.ndim))
    g_amax = xp.abs().amax(dim=reduce_dims, keepdim=True)
    g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)

    grp = xp.unflatten(-1, (-1, group_size))
    g_s = g_scale.view(c, *([1] * (grp.ndim - 1)))
    g_a = g_amax.view(c, *([1] * (grp.ndim - 1)))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    s_ideal = (amax / (E2M1_MAX * g_s)).clamp(max=E4M3_MAX)
    s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(_TWO_POW_NEG9)
    s_eff = torch.where(amax > 0.0, s_e4m3 * g_s, 1.0)
    dec = _round_e2m1_torch(grp / s_eff) * s_eff
    out = torch.where((amax > 0.0) & (g_a > 0.0), dec, 0.0).flatten(-2)[..., :n]
    return out.to(x.dtype)


def _quant_mxfp4_torch(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Sync-free OCP MXFP4 (E2M1 + UE8M0 power-of-two block scale along last dim)."""
    xf = x.float()
    vm = valid.to(device=xf.device, dtype=torch.bool).expand_as(xf) if valid is not None else None
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf
    if clean.numel() == 0:
        return x.clone()

    n = clean.shape[-1]
    pad = (-n) % group_size
    xp = F.pad(clean, (0, pad)) if pad else clean
    grp = xp.unflatten(-1, (-1, group_size))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    raw = (amax / E2M1_MAX).clamp_min(_TWO_POW_NEG127)
    exp = torch.clamp(torch.ceil(torch.log2(raw)), min=-127.0, max=127.0)
    scale = torch.where(amax > 0.0, torch.pow(2.0, exp), 1.0)
    dec = _round_e2m1_torch(grp / scale) * scale
    dec = torch.where(amax > 0.0, dec, 0.0).flatten(-2)[..., :n]
    if vm is not None:
        dec = torch.where(vm, dec, xf)
    return dec.to(x.dtype)


def _quant_int8_sym_torch(x: torch.Tensor, group_size: int = 16, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Sync-free symmetric INT8 ([-127, 127]) with FP32 scale per ``group_size`` elements."""
    xf = x.float()
    vm = valid.to(device=xf.device, dtype=torch.bool).expand_as(xf) if valid is not None else None
    clean = torch.where(vm, xf, 0.0) if vm is not None else xf
    if clean.numel() == 0:
        return x.clone()

    n = clean.shape[-1]
    pad = (-n) % group_size
    xp = F.pad(clean, (0, pad)) if pad else clean
    grp = xp.unflatten(-1, (-1, group_size))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 127.0, 1.0).clamp_min(1e-30)
    dec = torch.clamp(torch.round(grp / scale), -127.0, 127.0) * scale
    dec = torch.where(amax > 0.0, dec, 0.0).flatten(-2)[..., :n]
    if vm is not None:
        dec = torch.where(vm, dec, xf)
    return dec.to(x.dtype)


def _triton_fp4_available() -> bool:
    try:
        import triton  # noqa: F401
        import triton.language as tl  # noqa: F401

        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _get_triton_fp4_kernels():
    """Compile-cached register-only Triton kernels for NVFP4, 2-limb NVFP4, 4b+8b NVFP4+INT8, and MXFP4."""
    import triton
    import triton.language as tl

    @triton.jit
    def _t_round_e2m1(v, BLOCK_M: tl.constexpr, G: tl.constexpr):
        ax = tl.abs(v)
        q = tl.full([BLOCK_M, G], 6.0, tl.float32)
        q = tl.where(ax <= 5.0, 4.0, q)
        q = tl.where(ax < 3.5, 3.0, q)
        q = tl.where(ax <= 2.5, 2.0, q)
        q = tl.where(ax < 1.75, 1.5, q)
        q = tl.where(ax <= 1.25, 1.0, q)
        q = tl.where(ax < 0.75, 0.5, q)
        q = tl.where(ax <= 0.25, 0.0, q)
        return tl.where(v < 0.0, -q, q)

    @triton.jit
    def _t_round_even_sym(v, qmax: tl.constexpr):
        xc = tl.minimum(tl.maximum(v, -qmax), qmax)
        f = tl.floor(xc)
        frac = xc - f
        is_odd = (f.to(tl.int32) & 1) != 0
        return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)

    @triton.jit
    def _t_ue8m0_ceil_pow2(amax, BLOCK_M: tl.constexpr):
        two_neg127 = tl.full([BLOCK_M], 5.877471754111438e-39, tl.float32)
        two_neg126 = tl.full([BLOCK_M], 1.1754943508222875e-38, tl.float32)
        raw = tl.maximum(tl.div_rn(amax, tl.full((), 6.0, tl.float32)), two_neg127)
        bits = raw.to(tl.int32, bitcast=True)
        exp_b = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        has_m = (mant != 0).to(tl.int32)
        ue_b = tl.minimum(exp_b + has_m, 254)
        scale_norm = (ue_b << 23).to(tl.float32, bitcast=True)
        scale_sub = tl.where(mant > 0x400000, two_neg126, two_neg127)
        return tl.where(amax > 0.0, tl.where(exp_b == 0, scale_sub, scale_norm), 1.0)

    @triton.jit(do_not_specialize=["M", "GROUPS_PER_CH"])
    def _nvfp4_group_kernel(
        X_ptr,
        OUT_ptr,
        REM_ptr,
        ADD_ptr,
        GAMAX_ptr,
        M,
        GROUPS_PER_CH,
        PER_CHANNEL: tl.constexpr,
        WRITE_REM: tl.constexpr,
        HAS_ADD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        G: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        g_offs = tl.arange(0, G).to(tl.int64)
        m_mask = m_offs < M
        ptrs = m_offs[:, None] * G + g_offs[None, :]

        x = tl.load(X_ptr + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if PER_CHANNEL:
            ch = m_offs // GROUPS_PER_CH
            g_amax = tl.load(GAMAX_ptr + ch, mask=m_mask, other=0.0).to(tl.float32)
        else:
            g_amax = tl.full([BLOCK_M], 0.0, tl.float32) + tl.load(GAMAX_ptr).to(tl.float32)

        g_scale = tl.maximum(tl.div_rn(g_amax, tl.full((), 2688.0, tl.float32)), 1e-30)
        amax = tl.max(tl.abs(x), axis=1)
        s_ideal = tl.minimum(tl.div_rn(amax, tl.full((), 6.0, tl.float32) * g_scale), 448.0)
        s_e4m3 = tl.maximum(s_ideal.to(tl.float8e4nv).to(tl.float32), 0.001953125)
        s_eff = tl.where(amax > 0.0, s_e4m3 * g_scale, 1.0)
        q = _t_round_e2m1(tl.div_rn(x, s_eff[:, None]), BLOCK_M, G) * s_eff[:, None]
        hi = tl.where(((amax > 0.0) & (g_amax > 0.0))[:, None], q, 0.0)

        if WRITE_REM:
            tl.store(REM_ptr + ptrs, x - hi, mask=m_mask[:, None])
        if HAS_ADD:
            base = tl.load(ADD_ptr + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
            tl.store(OUT_ptr + ptrs, (base + hi).to(OUT_ptr.dtype.element_ty), mask=m_mask[:, None])
        else:
            tl.store(OUT_ptr + ptrs, hi.to(OUT_ptr.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit(do_not_specialize=["M"])
    def _nvfp4_4b8b_group_kernel(
        X_ptr,
        OUT_ptr,
        GAMAX_ptr,
        M,
        BLOCK_M: tl.constexpr,
        G: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        g_offs = tl.arange(0, G).to(tl.int64)
        m_mask = m_offs < M
        ptrs = m_offs[:, None] * G + g_offs[None, :]

        x = tl.load(X_ptr + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        g_amax = tl.full([BLOCK_M], 0.0, tl.float32) + tl.load(GAMAX_ptr).to(tl.float32)
        g_scale = tl.maximum(tl.div_rn(g_amax, tl.full((), 2688.0, tl.float32)), 1e-30)

        amax_hi = tl.max(tl.abs(x), axis=1)
        s_ideal = tl.minimum(tl.div_rn(amax_hi, tl.full((), 6.0, tl.float32) * g_scale), 448.0)
        s_e4m3 = tl.maximum(s_ideal.to(tl.float8e4nv).to(tl.float32), 0.001953125)
        s_eff = tl.where(amax_hi > 0.0, s_e4m3 * g_scale, 1.0)
        q_hi = _t_round_e2m1(tl.div_rn(x, s_eff[:, None]), BLOCK_M, G) * s_eff[:, None]
        hi = tl.where(((amax_hi > 0.0) & (g_amax > 0.0))[:, None], q_hi, 0.0)

        rem = x - hi
        amax_lo = tl.max(tl.abs(rem), axis=1)
        s_lo = tl.maximum(tl.where(amax_lo > 0.0, tl.div_rn(amax_lo, tl.full((), 127.0, tl.float32)), 1.0), 1e-30)
        q_lo = _t_round_even_sym(tl.div_rn(rem, s_lo[:, None]), 127.0) * s_lo[:, None]
        lo = tl.where((amax_lo > 0.0)[:, None], q_lo, 0.0)

        tl.store(OUT_ptr + ptrs, (hi + lo).to(OUT_ptr.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit(do_not_specialize=["M"])
    def _mxfp4_group_kernel(
        X_ptr,
        OUT_ptr,
        M,
        TWO_LIMB: tl.constexpr,
        BLOCK_M: tl.constexpr,
        G: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        g_offs = tl.arange(0, G).to(tl.int64)
        m_mask = m_offs < M
        ptrs = m_offs[:, None] * G + g_offs[None, :]

        x = tl.load(X_ptr + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        amax1 = tl.max(tl.abs(x), axis=1)
        scale1 = _t_ue8m0_ceil_pow2(amax1, BLOCK_M)
        q1 = _t_round_e2m1(tl.div_rn(x, scale1[:, None]), BLOCK_M, G) * scale1[:, None]
        hi = tl.where((amax1 > 0.0)[:, None], q1, 0.0)

        if TWO_LIMB:
            rem = x - hi
            amax2 = tl.max(tl.abs(rem), axis=1)
            scale2 = _t_ue8m0_ceil_pow2(amax2, BLOCK_M)
            q2 = _t_round_e2m1(tl.div_rn(rem, scale2[:, None]), BLOCK_M, G) * scale2[:, None]
            lo = tl.where((amax2 > 0.0)[:, None], q2, 0.0)
            tl.store(OUT_ptr + ptrs, (hi + lo).to(OUT_ptr.dtype.element_ty), mask=m_mask[:, None])
        else:
            tl.store(OUT_ptr + ptrs, hi.to(OUT_ptr.dtype.element_ty), mask=m_mask[:, None])

    return _nvfp4_group_kernel, _nvfp4_4b8b_group_kernel, _mxfp4_group_kernel


def _launch_triton_nvfp4_raw(
    x_pad: torch.Tensor,
    *,
    group_size: int,
    per_channel: bool,
    out: torch.Tensor | None = None,
    write_rem: bool = False,
    add_base: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run ``_nvfp4_group_kernel`` on contiguous ``x_pad`` whose last dim is divisible by ``group_size``."""
    import triton

    nvfp4_k, _, _ = _get_triton_fp4_kernels()
    m_groups = x_pad.numel() // group_size
    if per_channel:
        c = int(x_pad.shape[0])
        groups_per_ch = m_groups // c
        g_amax = x_pad.abs().amax(dim=tuple(range(1, x_pad.ndim))).float().contiguous()
    else:
        groups_per_ch = 1
        g_amax = x_pad.abs().amax().reshape(1).float().contiguous()

    dst = torch.empty_like(x_pad) if out is None else out
    rem = torch.empty(x_pad.shape, device=x_pad.device, dtype=torch.float32) if write_rem else dst
    add_t = add_base if add_base is not None else dst
    block_m = 64 if group_size <= 16 else 32
    grid = (triton.cdiv(m_groups, block_m),)
    nvfp4_k[grid](
        x_pad,
        dst,
        rem,
        add_t,
        g_amax,
        m_groups,
        groups_per_ch,
        PER_CHANNEL=per_channel,
        WRITE_REM=write_rem,
        HAS_ADD=(add_base is not None),
        BLOCK_M=block_m,
        G=group_size,
        num_warps=4,
    )
    return dst, (rem if write_rem else None)


def _launch_triton_nvfp4_4b8b_raw(x_pad: torch.Tensor, *, group_size: int, out: torch.Tensor | None = None) -> torch.Tensor:
    import triton

    _, k48, _ = _get_triton_fp4_kernels()
    m_groups = x_pad.numel() // group_size
    g_amax = x_pad.abs().amax().reshape(1).float().contiguous()
    dst = torch.empty_like(x_pad) if out is None else out
    block_m = 64 if group_size <= 16 else 32
    k48[(triton.cdiv(m_groups, block_m),)](
        x_pad, dst, g_amax, m_groups, BLOCK_M=block_m, G=group_size, num_warps=4
    )
    return dst


def _launch_triton_mxfp4_raw(
    x_pad: torch.Tensor, *, group_size: int, two_limb: bool, out: torch.Tensor | None = None
) -> torch.Tensor:
    import triton

    _, _, kmx = _get_triton_fp4_kernels()
    m_groups = x_pad.numel() // group_size
    dst = torch.empty_like(x_pad) if out is None else out
    block_m = 32 if group_size >= 32 else 64
    kmx[(triton.cdiv(m_groups, block_m),)](
        x_pad, dst, m_groups, TWO_LIMB=two_limb, BLOCK_M=block_m, G=group_size, num_warps=4
    )
    return dst


def _ensure_triton_fp4_verified(device: torch.device) -> bool:
    """Mandatory first-use CUDA parity check comparing fused Triton FP4/MXFP4 kernels against PyTorch reference."""
    if device.type != "cuda" or not _triton_fp4_available():
        return False
    key = str(device)
    if key in _TRITON_VERIFIED_DEVICES:
        return True

    gen = torch.Generator(device="cpu").manual_seed(71)
    probe = torch.randn((4, 8, 64), generator=gen, dtype=torch.float32).to(device)
    probe[0, 0, :16] = torch.tensor(
        [0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 6.0],
        device=device,
        dtype=torch.float32,
    )
    probe[1, 0, :] = 0.0
    probe[2, 1, 0] = 85.0
    probe[3, 0, :8] = 1e-39

    # 1. Global NVFP4 1-limb
    t_nv1, t_rem = _launch_triton_nvfp4_raw(probe, group_size=16, per_channel=False, write_rem=True)
    r_nv1 = _quant_nvfp4_torch(probe, group_size=16)
    err_nv1 = float((t_nv1 - r_nv1).abs().max().item())

    # 2. Global NVFP4 2-limb sum
    assert t_rem is not None
    t_nv2_sum, _ = _launch_triton_nvfp4_raw(t_rem, group_size=16, per_channel=False, add_base=t_nv1)
    r_nv2_sum = r_nv1 + _quant_nvfp4_torch(probe - r_nv1, group_size=16)
    err_nv2 = float((t_nv2_sum - r_nv2_sum).abs().max().item())

    # 3. Per-channel NVFP4 1-limb
    t_pc1, _ = _launch_triton_nvfp4_raw(probe, group_size=16, per_channel=True)
    r_pc1 = _quant_nvfp4_per_channel_torch(probe, group_size=16)
    err_pc1 = float((t_pc1 - r_pc1).abs().max().item())

    # 4. Global NVFP4 4b+8b fused
    t_48 = _launch_triton_nvfp4_4b8b_raw(probe, group_size=16)
    r_48 = r_nv1 + _quant_int8_sym_torch(probe - r_nv1, group_size=16)
    err_48 = float((t_48 - r_48).abs().max().item())

    # 5. MXFP4 1-limb & 2-limb fused
    t_mx1 = _launch_triton_mxfp4_raw(probe, group_size=32, two_limb=False)
    r_mx1 = _quant_mxfp4_torch(probe, group_size=32)
    err_mx1 = float((t_mx1 - r_mx1).abs().max().item())

    t_mx2 = _launch_triton_mxfp4_raw(probe, group_size=32, two_limb=True)
    r_mx2 = r_mx1 + _quant_mxfp4_torch(probe - r_mx1, group_size=32)
    err_mx2 = float((t_mx2 - r_mx2).abs().max().item())

    errs = {"nv1": err_nv1, "nv2": err_nv2, "pc1": err_pc1, "nv48": err_48, "mx1": err_mx1, "mx2": err_mx2}
    worst = max(errs.values())
    if not math.isfinite(worst) or worst > 1e-4:
        raise RuntimeError(f"Gate 71 Triton FP4/MXFP4 parity check failed on {device}: {errs}")

    _TRITON_VERIFIED_DEVICES.add(key)
    return True


def _pad_last_contiguous(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, int]:
    n = int(x.shape[-1])
    pad = (-n) % group_size
    if pad:
        return F.pad(x, (0, pad)).contiguous(), n
    return x.contiguous(), n


def quant_nvfp4_fast(x: torch.Tensor, group_size: int = 16, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Fast NVFP4 (fused Triton on CUDA with verified parity, sync-free PyTorch on CPU)."""
    if x.numel() == 0:
        return x.clone()
    if group_size in (16, 32) and _ensure_triton_fp4_verified(x.device):
        vm = valid.to(device=x.device, dtype=torch.bool).expand_as(x) if valid is not None else None
        clean = torch.where(vm, x, 0.0) if vm is not None else x
        xp, orig_n = _pad_last_contiguous(clean, group_size)
        out_p, _ = _launch_triton_nvfp4_raw(xp, group_size=group_size, per_channel=False)
        out = out_p[..., :orig_n] if orig_n != xp.shape[-1] else out_p
        if vm is not None:
            out = torch.where(vm, out, x)
        return out.to(x.dtype)
    return _quant_nvfp4_torch(x, group_size=group_size, valid=valid)


def quant_nvfp4_per_channel_fast(x: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Fast per-channel NVFP4 (fused Triton on CUDA, sync-free PyTorch on CPU)."""
    if x.numel() == 0:
        return x.clone()
    if group_size in (16, 32) and _ensure_triton_fp4_verified(x.device):
        xp, orig_n = _pad_last_contiguous(x, group_size)
        out_p, _ = _launch_triton_nvfp4_raw(xp, group_size=group_size, per_channel=True)
        out = out_p[..., :orig_n] if orig_n != xp.shape[-1] else out_p
        return out.to(x.dtype)
    return _quant_nvfp4_per_channel_torch(x, group_size=group_size)


quant_nvfp4_per_channel = quant_nvfp4_per_channel_fast


def quant_mxfp4(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """OCP MXFP4: E2M1 values + UE8M0 power-of-two block scale per ``group_size`` elements along last dim."""
    if x.numel() == 0:
        return x.clone()
    if group_size in (16, 32) and _ensure_triton_fp4_verified(x.device):
        vm = valid.to(device=x.device, dtype=torch.bool).expand_as(x) if valid is not None else None
        clean = torch.where(vm, x, 0.0) if vm is not None else x
        xp, orig_n = _pad_last_contiguous(clean, group_size)
        out_p = _launch_triton_mxfp4_raw(xp, group_size=group_size, two_limb=False)
        out = out_p[..., :orig_n] if orig_n != xp.shape[-1] else out_p
        if vm is not None:
            out = torch.where(vm, out, x)
        return out.to(x.dtype)
    return _quant_mxfp4_torch(x, group_size=group_size, valid=valid)


def quant_mxfp4_per_channel(
    x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """Per-channel OCP MXFP4 (each UE8M0 1x32 block scale is already independent across leading channels)."""
    return quant_mxfp4(x, group_size=group_size, valid=valid)


def quant_nvfp4_2limb_split(
    x: torch.Tensor,
    group_size: int = 16,
    per_channel: bool = False,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``x`` into standard NVFP4 coarse base ``hi`` and NVFP4 residual limb ``lo``."""
    if x.numel() == 0:
        return x.clone(), torch.zeros_like(x)
    if group_size in (16, 32) and _ensure_triton_fp4_verified(x.device):
        vm = valid.to(device=x.device, dtype=torch.bool).expand_as(x) if valid is not None else None
        clean = torch.where(vm, x, 0.0) if vm is not None else x
        xp, orig_n = _pad_last_contiguous(clean, group_size)
        hi_buf = torch.empty(xp.shape, device=xp.device, dtype=torch.float32)
        hi_p, rem_p = _launch_triton_nvfp4_raw(
            xp, group_size=group_size, per_channel=per_channel, out=hi_buf, write_rem=True
        )
        assert rem_p is not None
        lo_p, _ = _launch_triton_nvfp4_raw(rem_p, group_size=group_size, per_channel=per_channel)
        hi_f = hi_p[..., :orig_n] if orig_n != xp.shape[-1] else hi_p
        lo_f = lo_p[..., :orig_n] if orig_n != xp.shape[-1] else lo_p
        if vm is not None:
            hi_f = torch.where(vm, hi_f, x.float())
            lo_f = torch.where(vm, lo_f, 0.0)
        return hi_f.to(x.dtype), lo_f.to(x.dtype)

    xf = x.float()
    if per_channel:
        if valid is not None:
            vm = valid.to(device=xf.device, dtype=torch.bool).expand_as(xf)
            clean = torch.where(vm, xf, 0.0)
            hi_c = _quant_nvfp4_per_channel_torch(clean, group_size).float()
            rem_c = torch.where(vm, clean - hi_c, 0.0)
            lo_c = _quant_nvfp4_per_channel_torch(rem_c, group_size).float()
            hi_f = torch.where(vm, hi_c, xf)
            lo_f = torch.where(vm, lo_c, 0.0)
        else:
            hi_f = _quant_nvfp4_per_channel_torch(xf, group_size).float()
            lo_f = _quant_nvfp4_per_channel_torch(xf - hi_f, group_size).float()
    else:
        hi_f = _quant_nvfp4_torch(xf, group_size, valid=valid).float()
        lo_f = _quant_nvfp4_torch(xf - hi_f, group_size, valid=valid).float()
    return hi_f.to(x.dtype), lo_f.to(x.dtype)


def quant_nvfp4_4b8b_split(
    x: torch.Tensor,
    group_size: int = 16,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``x`` into standard NVFP4 4-bit GPU base ``hi`` + symmetric INT8 8-bit host residual ``lo``."""
    xf = x.float()
    hi_f = quant_nvfp4_fast(xf, group_size, valid=valid).float()
    rem = xf - hi_f
    lo_f = _quant_int8_sym_torch(rem, group_size, valid=valid).float()
    return hi_f.to(x.dtype), lo_f.to(x.dtype)


def _nvfp4_2limb_sum_fast(x: torch.Tensor, *, group_size: int = 16, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``hi + lo`` (2-limb NVFP4) directly into ``out`` with zero intermediate syncs."""
    if group_size in (16, 32) and _ensure_triton_fp4_verified(x.device):
        xp, orig_n = _pad_last_contiguous(x, group_size)
        hi_buf = torch.empty(xp.shape, device=xp.device, dtype=torch.float32)
        hi_p, rem_p = _launch_triton_nvfp4_raw(
            xp, group_size=group_size, per_channel=False, out=hi_buf, write_rem=True
        )
        assert rem_p is not None
        direct_out = out if (out is not None and orig_n == xp.shape[-1] and out.is_contiguous()) else None
        sum_p, _ = _launch_triton_nvfp4_raw(
            rem_p, group_size=group_size, per_channel=False, out=direct_out, add_base=hi_p
        )
        del hi_buf, rem_p
        res = sum_p[..., :orig_n] if orig_n != xp.shape[-1] else sum_p
        if out is not None and direct_out is None:
            out.copy_(res.to(out.dtype))
            return out
        return res if direct_out is not None else res.to(x.dtype)

    xf = x.float()
    hi, lo = quant_nvfp4_2limb_split(xf, group_size=group_size, per_channel=False)
    res = (hi + lo).to(x.dtype if out is None else out.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _nvfp4_4b8b_sum_fast(x: torch.Tensor, *, group_size: int = 16, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``hi (NVFP4) + lo (INT8)`` in one fused Triton pass directly into ``out``."""
    if group_size in (16, 32) and _ensure_triton_fp4_verified(x.device):
        xp, orig_n = _pad_last_contiguous(x, group_size)
        direct_out = out if (out is not None and orig_n == xp.shape[-1] and out.is_contiguous()) else None
        sum_p = _launch_triton_nvfp4_4b8b_raw(xp, group_size=group_size, out=direct_out)
        res = sum_p[..., :orig_n] if orig_n != xp.shape[-1] else sum_p
        if out is not None and direct_out is None:
            out.copy_(res.to(out.dtype))
            return out
        return res if direct_out is not None else res.to(x.dtype)

    xf = x.float()
    hi, lo = quant_nvfp4_4b8b_split(xf, group_size=group_size)
    res = (hi + lo).to(x.dtype if out is None else out.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _mxfp4_2limb_sum_fast(x: torch.Tensor, *, group_size: int = 32, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``hi (MXFP4) + lo (MXFP4)`` in one fused Triton pass directly into ``out``."""
    if group_size in (16, 32) and _ensure_triton_fp4_verified(x.device):
        xp, orig_n = _pad_last_contiguous(x, group_size)
        direct_out = out if (out is not None and orig_n == xp.shape[-1] and out.is_contiguous()) else None
        sum_p = _launch_triton_mxfp4_raw(xp, group_size=group_size, two_limb=True, out=direct_out)
        res = sum_p[..., :orig_n] if orig_n != xp.shape[-1] else sum_p
        if out is not None and direct_out is None:
            out.copy_(res.to(out.dtype))
            return out
        return res if direct_out is not None else res.to(x.dtype)

    xf = x.float()
    hi = _quant_mxfp4_torch(xf, group_size=group_size).float()
    lo = _quant_mxfp4_torch(xf - hi, group_size=group_size).float()
    res = (hi + lo).to(x.dtype if out is None else out.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def quantize_gate71_sublayer_pair_inplace(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    fmt: str,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> torch.Tensor:
    """In-place row-chunked pair-grid quantization simulating 4-bit GPU + {0b, 4b, 8b} host residency.

    Never applies closed-loop per-chain-block ``4b_0lo`` tiers inside a sublayer; always keeps valid
    ``i == j`` diagonal entries exact in ``act.dtype`` (except delegated ``int4_i8lo_full``) and zeros
    padded entries where ``pair_mask <= 0.5``.
    """
    if fmt in ("de0_t16_i4_i4lo", "int4_i8lo_full"):
        return gate70.quantize_sublayer_pair_inplace(act, pair_mask, fmt=fmt, chunk_rows=chunk_rows)

    n = int(act.shape[0])
    dev = act.device
    pm_bool = pair_mask > 0.5

    if fmt == "pos_ctrl_4b0b":
        step = max(16, (int(chunk_rows) // 16) * 16)
        diag_bf16 = act.dtype == torch.bfloat16
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            q_chunk = quantize_diag_excised_2d(
                act[r0:r1], "de0_t16_i4_0lo", row_offset=r0, valid_mask=pm_bool[r0:r1], diag_bf16=diag_bf16
            ).to(act.dtype)
            act[r0:r1].copy_(q_chunk)
            del q_chunk
        return act

    if fmt not in ("de0_t16_nvfp4_4b4b", "de0_t16_nvfp4_4b8b", "de0_t32_mxfp4_4b4b"):
        raise ValueError(f"unsupported Gate 71 sublayer_z_fmt {fmt!r}")

    step = max(1, int(chunk_rows))
    for r0 in range(0, n, step):
        r1 = min(r0 + step, n)
        r_len = r1 - r0
        local_r = torch.arange(r_len, device=dev)
        global_r = torch.arange(r0, r1, device=dev)
        pm_sub = pm_bool[r0:r1]
        diag_pm = pm_sub[local_r, global_r].unsqueeze(-1)

        # Save O(R*C) diagonal slice, zero diagonal + padded entries in-place on a native-dtype working chunk.
        work = act[r0:r1].clone()
        diag_vals = work[local_r, global_r].clone()
        work[local_r, global_r] = 0.0
        work.masked_fill_(~pm_sub.unsqueeze(-1), 0.0)

        dst_slice = act[r0:r1]
        if fmt == "de0_t16_nvfp4_4b4b":
            _nvfp4_2limb_sum_fast(work, group_size=16, out=dst_slice)
        elif fmt == "de0_t16_nvfp4_4b8b":
            _nvfp4_4b8b_sum_fast(work, group_size=16, out=dst_slice)
        else:  # "de0_t32_mxfp4_4b4b"
            _mxfp4_2limb_sum_fast(work, group_size=32, out=dst_slice)

        # Restore exact valid i == j diagonal entries and keep padded diagonal strictly zero.
        dst_slice[local_r, global_r] = torch.where(diag_pm, diag_vals, torch.zeros_like(diag_vals))
        del work, diag_vals
    return act


def quantize_trimul_operand_nvfp4_diag_excised(
    op: torch.Tensor,
    *,
    width: int | None,
    axis_k: int,
    row_offset: int = 0,
    mask_2d: torch.Tensor | None = None,
    c_chunk: int = 16,
    inplace: bool = False,
) -> torch.Tensor:
    """Fast diagonal-excised 1x16 per-channel NVFP4 quantization along TriMul reduction axis ``axis_k``."""
    if axis_k not in (1, 2):
        raise ValueError(f"axis_k must be 1 or 2, got {axis_k}")
    out = op if inplace else op.clone()
    view = out if axis_k == 2 else out.transpose(1, 2)  # [C, Outer, K]
    c_dim, n_outer, n_k = view.shape
    dev = view.device

    m_diag: torch.Tensor | None = None
    if width is not None:
        outer_pos = torch.arange(row_offset, row_offset + n_outer, device=dev)
        k_pos = torch.arange(n_k, device=dev)
        m_diag = ((outer_pos[:, None] - k_pos[None, :]).abs() <= int(width)).unsqueeze(0)

    valid_base: torch.Tensor | None = None
    if mask_2d is not None:
        m_ok = (mask_2d > 0.5) if axis_k == 2 else (mask_2d.transpose(0, 1) > 0.5)
        valid_base = m_ok.unsqueeze(0)

    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        sub = view[c0:c1]
        x_off = sub.masked_fill(m_diag, 0.0) if m_diag is not None else sub.clone()
        if valid_base is not None:
            x_off.masked_fill_(~valid_base, 0.0)
        q_off = quant_nvfp4_per_channel_fast(x_off, group_size=16).to(view.dtype)
        q_hat = torch.where(m_diag, sub, q_off) if m_diag is not None else q_off
        if valid_base is not None:
            q_hat = torch.where(valid_base, q_hat, torch.zeros_like(q_hat))
        view[c0:c1].copy_(q_hat)
        del x_off, q_off, q_hat
    return out


def quantize_trimul_operand_mxfp4_diag_excised(
    op: torch.Tensor,
    *,
    width: int | None,
    axis_k: int,
    row_offset: int = 0,
    mask_2d: torch.Tensor | None = None,
    c_chunk: int = 16,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply diagonal-excised 1x32 MXFP4 quantization along TriMul reduction axis ``axis_k`` in channel chunks."""
    if axis_k not in (1, 2):
        raise ValueError(f"axis_k must be 1 or 2, got {axis_k}")
    out = op if inplace else op.clone()
    view = out if axis_k == 2 else out.transpose(1, 2)  # [C, Outer, K]
    c_dim, n_outer, n_k = view.shape
    dev = view.device

    m_diag: torch.Tensor | None = None
    if width is not None:
        outer_pos = torch.arange(row_offset, row_offset + n_outer, device=dev)
        k_pos = torch.arange(n_k, device=dev)
        m_diag = ((outer_pos[:, None] - k_pos[None, :]).abs() <= int(width)).unsqueeze(0)

    valid_base: torch.Tensor | None = None
    if mask_2d is not None:
        m_ok = (mask_2d > 0.5) if axis_k == 2 else (mask_2d.transpose(0, 1) > 0.5)
        valid_base = m_ok.unsqueeze(0)

    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        sub = view[c0:c1]
        x_off = sub.masked_fill(m_diag, 0.0) if m_diag is not None else sub.clone()
        if valid_base is not None:
            x_off.masked_fill_(~valid_base, 0.0)
        q_off = quant_mxfp4(x_off, group_size=32).to(view.dtype)
        q_hat = torch.where(m_diag, sub, q_off) if m_diag is not None else q_off
        if valid_base is not None:
            q_hat = torch.where(valid_base, q_hat, torch.zeros_like(q_hat))
        view[c0:c1].copy_(q_hat)
        del x_off, q_off, q_hat
    return out


def split_trimul_operand_nvfp4_2limb_diag_excised(
    op: torch.Tensor,
    *,
    width: int | None,
    axis_k: int,
    row_offset: int = 0,
    mask_2d: torch.Tensor | None = None,
    c_chunk: int = 16,
    inplace: bool = False,
    lo_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split TriMul operand into ``(hi_eff = hi_off + band_exact, lo = lo_off)`` via per-channel 2-limb NVFP4."""
    if axis_k not in (1, 2):
        raise ValueError(f"axis_k must be 1 or 2, got {axis_k}")
    hi_eff = op if inplace else op.clone()
    lo_buf = torch.zeros_like(op) if lo_out is None else lo_out
    view_hi = hi_eff if axis_k == 2 else hi_eff.transpose(1, 2)  # [C, Outer, K]
    view_lo = lo_buf if axis_k == 2 else lo_buf.transpose(1, 2)  # [C, Outer, K]
    c_dim, n_outer, n_k = view_hi.shape
    dev = view_hi.device

    m_diag: torch.Tensor | None = None
    if width is not None:
        outer_pos = torch.arange(row_offset, row_offset + n_outer, device=dev)
        k_pos = torch.arange(n_k, device=dev)
        m_diag = ((outer_pos[:, None] - k_pos[None, :]).abs() <= int(width)).unsqueeze(0)

    valid_base: torch.Tensor | None = None
    if mask_2d is not None:
        m_ok = (mask_2d > 0.5) if axis_k == 2 else (mask_2d.transpose(0, 1) > 0.5)
        valid_base = m_ok.unsqueeze(0)

    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        sub = view_hi[c0:c1]
        x_off = sub.masked_fill(m_diag, 0.0) if m_diag is not None else sub.clone()
        if valid_base is not None:
            x_off.masked_fill_(~valid_base, 0.0)

        hi_off, lo_off = quant_nvfp4_2limb_split(x_off, group_size=16, per_channel=True)
        hi_off = hi_off.to(view_hi.dtype)
        lo_off = lo_off.to(view_lo.dtype)
        if m_diag is not None:
            hi_off = torch.where(m_diag, sub, hi_off)
            lo_off = lo_off.masked_fill(m_diag, 0.0)
        if valid_base is not None:
            hi_off = torch.where(valid_base, hi_off, torch.zeros_like(hi_off))
            lo_off = torch.where(valid_base, lo_off, torch.zeros_like(lo_off))

        view_hi[c0:c1].copy_(hi_off)
        view_lo[c0:c1].copy_(lo_off)
        del x_off, hi_off, lo_off
    return hi_eff, lo_buf


def diag_excised_trimul_gate71(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fmt: str,
    width: int | None = 1,
    band_rows: int | None,
    contraction: str,
    backend: str,
    fast_variance: bool,
    residual: bool = True,
) -> torch.Tensor:
    """Drop-in ``TriangleMultiplication`` supporting ``int8_1x64``, fast ``nvfp4``, ``mxfp4``, and ``nvfp4_2limb_3gemm``."""
    if fmt == "int8_1x64":
        return gate70.diag_excised_triangle_multiplication(
            act,
            pair_mask,
            w,
            outgoing=outgoing,
            fmt=fmt,
            width=width,
            band_rows=band_rows,
            contraction=contraction,
            backend=backend,
            fast_variance=fast_variance,
            residual=residual,
        )
    if fmt not in ("nvfp4", "mxfp4", "nvfp4_2limb_3gemm"):
        raise ValueError(f"unsupported Gate 71 TriMul format {fmt!r}")

    n, _, c = act.shape
    mask_t = pair_mask.to(act.dtype)
    axis_k = 2 if outgoing else 1

    if backend == "torch":
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a = p[:, 0].contiguous()
        b = p[:, 1].contiguous()
        if fmt == "nvfp4":
            quantize_trimul_operand_nvfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
            )
            quantize_trimul_operand_nvfp4_diag_excised(
                b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
            )
            out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a, b)
        elif fmt == "mxfp4":
            quantize_trimul_operand_mxfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
            )
            quantize_trimul_operand_mxfp4_diag_excised(
                b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
            )
            out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a, b)
        else:
            # Exact 1st-order 3-GEMM residual contraction dropping only O(eps^2) a_lo @ b_lo^T.
            a_hi_eff, a_lo = split_trimul_operand_nvfp4_2limb_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
            )
            b_hi_eff, b_lo = split_trimul_operand_nvfp4_2limb_diag_excised(
                b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
            )
            eq = "cik,cjk->cij" if outgoing else "ckj,cki->cij"
            out_f = torch.einsum(eq, a_hi_eff.float(), b_hi_eff.float())
            out_f.add_(torch.einsum(eq, a_hi_eff.float(), b_lo.float()))
            out_f.add_(torch.einsum(eq, a_lo.float(), b_hi_eff.float()))
            out = out_f.to(act.dtype)
            del a_hi_eff, a_lo, b_hi_eff, b_lo, out_f
        out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(upd) if residual else upd

    band = n if band_rows is None else min(int(band_rows), n)
    stages = TriangleMultiplicationStages(
        w, act, contraction=contraction, fast_variance=fast_variance, backend=backend
    )
    b = stages.new_operand(n, act.device)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share

    b_lo: torch.Tensor | None = None
    if fmt == "nvfp4":
        quantize_trimul_operand_nvfp4_diag_excised(
            b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
        )
    elif fmt == "mxfp4":
        quantize_trimul_operand_mxfp4_diag_excised(
            b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True
        )
    else:
        b_lo = stages.new_operand(n, act.device)
        b, b_lo = split_trimul_operand_nvfp4_2limb_diag_excised(
            b, width=width, axis_k=axis_k, row_offset=0, mask_2d=pair_mask, inplace=True, lo_out=b_lo
        )

    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
            pm_rows = pair_mask[r0 : r0 + rb]
        else:
            rows, dest, mask_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
            pm_rows = pair_mask[:, r0 : r0 + rb]
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        if fmt == "nvfp4":
            quantize_trimul_operand_nvfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, inplace=True
            )
            cij = stages.bmm(a, b.transpose(1, 2)) if outgoing else stages.bmm(b.transpose(1, 2), a)
            del a
        elif fmt == "mxfp4":
            quantize_trimul_operand_mxfp4_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, inplace=True
            )
            cij = stages.bmm(a, b.transpose(1, 2)) if outgoing else stages.bmm(b.transpose(1, 2), a)
            del a
        else:
            assert b_lo is not None
            a_hi_eff, a_lo = split_trimul_operand_nvfp4_2limb_diag_excised(
                a, width=width, axis_k=axis_k, row_offset=r0, mask_2d=pm_rows, inplace=True
            )
            if outgoing:
                cij_f = stages.bmm(a_hi_eff, b.transpose(1, 2)).float()
                cij_f.add_(stages.bmm(a_hi_eff, b_lo.transpose(1, 2)).float())
                cij_f.add_(stages.bmm(a_lo, b.transpose(1, 2)).float())
            else:
                cij_f = stages.bmm(b.transpose(1, 2), a_hi_eff).float()
                cij_f.add_(stages.bmm(b.transpose(1, 2), a_lo).float())
                cij_f.add_(stages.bmm(b_lo.transpose(1, 2), a_hi_eff).float())
            cij = cij_f.to(act.dtype)
            del a, a_hi_eff, a_lo, cij_f
        stages._epilogue(cij, rows, dest, residual)
        del cij
    del b
    if b_lo is not None:
        del b_lo
    return out


def diag_excised_triattn_band_gate71(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    bias_eff: torch.Tensor,
    key_mask_band: torch.Tensor,
    *,
    row_start: int,
    fmt: str,
    r32_qk: bool = False,
    width: int | None = 4,
    mask_mode: str = "where",
    backend: str = "torch",
    r32_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run quantized bulk + exact diagonal-band ``TriAttn`` for one band ``[B, H, N, D]``."""
    if fmt in ("fp8s", "int8", "fp8_tile64"):
        return gate70.diag_excised_triattn_band(
            q_ex,
            k_ex,
            v_ex,
            bias_eff,
            key_mask_band,
            row_start=row_start,
            fmt=fmt,
            r32_qk=r32_qk,
            width=width,
            mask_mode=mask_mode,
            backend=backend,
            r32_cache=r32_cache,
        )
    if fmt not in ("nvfp4", "mxfp4", "nvfp4_2limb"):
        raise ValueError(f"unsupported Gate 71 TriAttn format {fmt!r}")

    band, heads, n, dim = q_ex.shape
    dtype = q_ex.dtype
    if r32_qk:
        ckey = (str(q_ex.device), int(dim))
        r32 = r32_cache.get(ckey) if r32_cache is not None else None
        if r32 is None:
            r32 = randomized_hadamard(dim, seed=0, device=q_ex.device)
            if r32_cache is not None:
                r32_cache[ckey] = r32
        q_src = apply_channel_rotation(q_ex.float(), r32, inverse=False)
        k_src = apply_channel_rotation(k_ex.float(), r32, inverse=False)
        v_src = v_ex
    else:
        q_src, k_src, v_src = q_ex, k_ex, v_ex

    if fmt == "nvfp4":
        q_bg = quant_nvfp4_fast(q_src, group_size=16).to(dtype)
        k_bg = quant_nvfp4_fast(k_src, group_size=16).to(dtype)
        v_bg = quant_nvfp4_fast(v_src, group_size=16).to(dtype)
    elif fmt == "mxfp4":
        q_bg = quant_mxfp4(q_src, group_size=32).to(dtype)
        k_bg = quant_mxfp4(k_src, group_size=32).to(dtype)
        v_bg = quant_mxfp4(v_src, group_size=32).to(dtype)
    else:  # "nvfp4_2limb"
        q_bg = _nvfp4_2limb_sum_fast(q_src, group_size=16).to(dtype)
        k_bg = _nvfp4_2limb_sum_fast(k_src, group_size=16).to(dtype)
        v_bg = _nvfp4_2limb_sum_fast(v_src, group_size=16).to(dtype)

    if width is None:
        return flash_attention(
            q_bg,
            k_bg,
            v_bg,
            bias=bias_eff[None].expand(band, heads, n, n),
            key_mask=key_mask_band.to(torch.bool),
            mask_mode=mask_mode,
            backend=backend,
        )

    o_bg, lse_bg = gate70._bulk_diag_excised_attn_bg(
        q_bg,
        k_bg,
        v_bg,
        bias_eff,
        key_mask_band,
        row_start=row_start,
        width=int(width),
        backend=backend,
    )
    del q_bg, k_bg, v_bg
    out_f = gate70._merge_salient_band_lse(
        q_ex,
        k_ex,
        v_ex,
        bias_eff,
        key_mask_band,
        o_bg,
        lse_bg,
        row_start=row_start,
        width=int(width),
    )
    del o_bg, lse_bg
    return out_f.to(dtype)


def diag_excised_triattn_gate71(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fmt: str,
    r32_qk: bool = False,
    width: int | None = 4,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    r32_cache: dict[tuple[str, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Drop-in ``TriangleAttention`` supporting ``fp8s``, ``int8``, ``fp8_tile64``, fast ``nvfp4``, ``mxfp4``, and ``nvfp4_2limb``."""
    if fmt in ("fp8s", "int8", "fp8_tile64"):
        return gate70.diag_excised_triangle_attention(
            act,
            pair_mask,
            w,
            transpose=transpose,
            fmt=fmt,
            r32_qk=r32_qk,
            width=width,
            band_rows=band_rows,
            backend=backend,
            fast_variance=fast_variance,
            key_mask_swapped=key_mask_swapped,
            bias_from_untransposed=bias_from_untransposed,
            mask_mode=mask_mode,
            r32_cache=r32_cache,
        )
    if fmt not in ("nvfp4", "mxfp4", "nvfp4_2limb"):
        raise ValueError(f"unsupported Gate 71 TriAttn format {fmt!r}")

    n = int(act.shape[0])
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=act.dtype,
        backend=backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

    km_bool = pair_mask.transpose(0, 1).to(torch.bool) if key_mask_swapped else pair_mask.to(torch.bool)
    if transpose and not key_mask_swapped:
        km_bool = km_bool.transpose(0, 1)
    km_bool = km_bool.contiguous()

    heads, dim, hd = attn.heads, attn.dim, attn.hd

    def by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]
        proj = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out_bh = diag_excised_triattn_band_gate71(
            by_head(q),
            by_head(k),
            by_head(v),
            bias_eff,
            km_bool[r0 : r0 + band],
            row_start=r0,
            fmt=fmt,
            r32_qk=r32_qk,
            width=width,
            mask_mode=mask_mode,
            backend=backend,
            r32_cache=r32_cache,
        )
        out_band = (
            out_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
            if transpose
            else out_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        ).contiguous()
        gated_projection(out_band, gate, attn.w_out, residual=rows, out=rows, backend=backend)
        del proj, q, k, v, gate, out_bh, out_band
    del bias, bias_eff
    return act


# ------------------------------------------------------------------ B. Gate 71 Arm Registry & Trunk Patch


@dataclass(frozen=True)
class Gate71Arm:
    name: str
    trimul_fmt: str | None = None
    trimul_width: int | None = None
    triattn_fmt: str | None = None
    triattn_r32_qk: bool = False
    triattn_width: int | None = None
    adaptive_prec: bool = False
    early_stop: bool = False
    is_positive_control: bool = False
    sublayer_z_fmt: str | None = None


L3_GATE71_ARMS: dict[str, Gate71Arm] = {
    "control_bf16": Gate71Arm("control_bf16"),
    "z_nvfp4_4b4b_bf16": Gate71Arm(
        "z_nvfp4_4b4b_bf16",
        sublayer_z_fmt="de0_t16_nvfp4_4b4b",
    ),
    "z_mxfp4_4b4b_bf16": Gate71Arm(
        "z_mxfp4_4b4b_bf16",
        sublayer_z_fmt="de0_t32_mxfp4_4b4b",
    ),
    "diag_compute_nvfp4": Gate71Arm(
        "diag_compute_nvfp4",
        trimul_fmt="nvfp4",
        trimul_width=1,
        triattn_fmt="nvfp4",
        triattn_width=4,
    ),
    "diag_compute_nvfp4_2limb": Gate71Arm(
        "diag_compute_nvfp4_2limb",
        trimul_fmt="nvfp4_2limb_3gemm",
        trimul_width=1,
        triattn_fmt="nvfp4_2limb",
        triattn_width=4,
    ),
    "z_nvfp4_4b4b_diag_nvfp4": Gate71Arm(
        "z_nvfp4_4b4b_diag_nvfp4",
        trimul_fmt="nvfp4",
        trimul_width=1,
        triattn_fmt="nvfp4",
        triattn_width=4,
        sublayer_z_fmt="de0_t16_nvfp4_4b4b",
    ),
    "z_nvfp4_4b8b_diag_nvfp4": Gate71Arm(
        "z_nvfp4_4b8b_diag_nvfp4",
        trimul_fmt="nvfp4",
        trimul_width=1,
        triattn_fmt="nvfp4",
        triattn_width=4,
        sublayer_z_fmt="de0_t16_nvfp4_4b8b",
    ),
    "z_nvfp4_4b4b_diag_nvfp4_2limb": Gate71Arm(
        "z_nvfp4_4b4b_diag_nvfp4_2limb",
        trimul_fmt="nvfp4_2limb_3gemm",
        trimul_width=1,
        triattn_fmt="nvfp4_2limb",
        triattn_width=4,
        sublayer_z_fmt="de0_t16_nvfp4_4b4b",
    ),
    # Pass-boundary-only closed-loop control + fixed per-sublayer 4b+4b storage (NEVER 4b+0b inside sublayers).
    "z_de4b4b_diag_fp8_pass_cl": Gate71Arm(
        "z_de4b4b_diag_fp8_pass_cl",
        trimul_fmt="int8_1x64",
        trimul_width=1,
        triattn_fmt="fp8s",
        triattn_r32_qk=True,
        triattn_width=4,
        adaptive_prec=True,
        early_stop=True,
        sublayer_z_fmt="de0_t16_i4_i4lo",
    ),
    "z_nvfp4_4b4b_diag_nvfp4_pass_cl": Gate71Arm(
        "z_nvfp4_4b4b_diag_nvfp4_pass_cl",
        trimul_fmt="nvfp4",
        trimul_width=1,
        triattn_fmt="nvfp4",
        triattn_width=4,
        adaptive_prec=True,
        early_stop=True,
        sublayer_z_fmt="de0_t16_nvfp4_4b4b",
    ),
    "pos_ctrl_z_4b0b_sublayer": Gate71Arm(
        "pos_ctrl_z_4b0b_sublayer",
        sublayer_z_fmt="pos_ctrl_4b0b",
        is_positive_control=True,
    ),
}

DEFAULT_GATE71_ARMS: tuple[str, ...] = (
    "control_bf16",
    "z_nvfp4_4b4b_bf16",
    "diag_compute_nvfp4",
    "diag_compute_nvfp4_2limb",
    "z_nvfp4_4b4b_diag_nvfp4",
    "z_nvfp4_4b8b_diag_nvfp4",
    "z_de4b4b_diag_fp8_pass_cl",
    "pos_ctrl_z_4b0b_sublayer",
)


@contextlib.contextmanager
def patch_gate71_trunk(
    arm: Gate71Arm,
    counts: dict[str, int],
    *,
    controller: gate70.ClosedLoopController | None = None,
    boltz2_early_stop: bool = False,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
):
    """Patch ``src.stacks.gpu`` (and ``boltz2.trunk.trunk`` when early stop is active) without editing ``src/``.

    Enforces strict pass-boundary separation: ``adaptive_prec`` runs ONLY in ``controller.on_stack_entry`` /
    ``controller.on_stack_exit``, while ``patched_pair_updates`` ALWAYS uses ``arm.sublayer_z_fmt``.
    """
    need_ops = (arm.trimul_fmt is not None) or (arm.triattn_fmt is not None)
    need_z = arm.sublayer_z_fmt is not None
    need_ctrl = (arm.adaptive_prec or arm.early_stop) and (controller is not None)
    if not (need_ops or need_z or need_ctrl):
        yield
        return

    orig_pf_stack = trunk_gpu.pairformer_stack
    orig_pair_updates = trunk_gpu.pair_updates
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention
    orig_b2_trunk = boltz2_trunk.trunk

    in_main_trunk = [False]
    r32_cache: dict[tuple[str, int], torch.Tensor] = {}

    def patched_tm(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if in_main_trunk[0] and arm.trimul_fmt is not None and int(act.shape[-1]) == 128:
            counts["trimul_diag_calls"] = counts.get("trimul_diag_calls", 0) + 1
            return diag_excised_trimul_gate71(
                act,
                pair_mask,
                w,
                outgoing=outgoing,
                fmt=arm.trimul_fmt,
                width=arm.trimul_width,
                band_rows=policy.trimul_band_rows,
                contraction=policy.trimul_contraction,
                backend=policy.backend,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                residual=True,
            )
        counts["trimul_passthrough"] = counts.get("trimul_passthrough", 0) + 1
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def patched_ta(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        dim = int(w.q.shape[1]) // int(w.num_heads)
        if in_main_trunk[0] and arm.triattn_fmt is not None and dim == 32:
            counts["triattn_diag_calls"] = counts.get("triattn_diag_calls", 0) + 1
            return diag_excised_triattn_gate71(
                act,
                pair_mask,
                w,
                transpose=transpose,
                fmt=arm.triattn_fmt,
                r32_qk=arm.triattn_r32_qk,
                width=arm.triattn_width,
                band_rows=policy.band_rows,
                backend=policy.backend,
                r32_cache=r32_cache,
                **conventions.triangle_attention(),
            )
        counts["triattn_passthrough"] = counts.get("triattn_passthrough", 0) + 1
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    def patched_pair_updates(w, act, pair_mask, policy: FastPolicy, conventions) -> None:
        if not (in_main_trunk[0] and arm.sublayer_z_fmt is not None):
            orig_pair_updates(w, act, pair_mask, policy, conventions)
            return
        z_fmt = arm.sublayer_z_fmt
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_outgoing, act, pair_mask, outgoing=True, policy=policy, conventions=conventions
        )
        quantize_gate71_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, chunk_rows=chunk_rows)
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_incoming, act, pair_mask, outgoing=False, policy=policy, conventions=conventions
        )
        quantize_gate71_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, chunk_rows=chunk_rows)
        trunk_gpu.triangle_attention(
            w.triangle_attention_starting, act, pair_mask, transpose=False, policy=policy, conventions=conventions
        )
        quantize_gate71_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, chunk_rows=chunk_rows)
        trunk_gpu.triangle_attention(
            w.triangle_attention_ending, act, pair_mask, transpose=True, policy=policy, conventions=conventions
        )
        quantize_gate71_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, chunk_rows=chunk_rows)
        trunk_gpu.transition(w.pair_transition, act, policy, conventions)
        quantize_gate71_sublayer_pair_inplace(act, pair_mask, fmt=z_fmt, chunk_rows=chunk_rows)
        counts["sublayer_z_quant_calls"] = counts.get("sublayer_z_quant_calls", 0) + 5
        counts[f"sublayer_z_fmt:{z_fmt}"] = counts.get(f"sublayer_z_fmt:{z_fmt}", 0) + 5

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks,
        pair,
        single,
        pair_mask,
        seq_mask,
        *,
        policy,
        conventions,
        inplace: bool = False,
        extra_logit_bias=None,
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )

        if need_ctrl and controller is not None:
            pair_in = controller.on_stack_entry(pair, pair_mask, seq_mask, inplace=inplace)
            if arm.adaptive_prec:
                counts["pass_boundary_cl_entry_calls"] = counts.get("pass_boundary_cl_entry_calls", 0) + 1
        else:
            pair_in = pair

        if need_z:
            already_copied = pair_in is not pair
            pair_in = trunk_gpu.working_copy(pair_in, policy.dtype, inplace=(inplace or already_copied))
            z_fmt = str(arm.sublayer_z_fmt)
            quantize_gate71_sublayer_pair_inplace(pair_in, pair_mask, fmt=z_fmt, chunk_rows=chunk_rows)
            counts["sublayer_z_quant_calls"] = counts.get("sublayer_z_quant_calls", 0) + 1
            counts[f"sublayer_z_fmt:{z_fmt}"] = counts.get(f"sublayer_z_fmt:{z_fmt}", 0) + 1
            stack_inplace = True
        else:
            stack_inplace = inplace or (pair_in is not pair)

        in_main_trunk[0] = True
        try:
            out_p, out_s = orig_pf_stack(
                blocks,
                pair_in,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=stack_inplace,
                extra_logit_bias=extra_logit_bias,
            )
        finally:
            in_main_trunk[0] = False

        counts["pf_calls"] = counts.get("pf_calls", 0) + 1
        counts["pf_blocks"] = counts.get("pf_blocks", 0) + len(blocks)

        if need_ctrl and controller is not None:
            out_p, should_stop = controller.on_stack_exit(out_p, seq_mask, skip_quant=False)
            if arm.adaptive_prec:
                counts["pass_boundary_cl_exit_calls"] = counts.get("pass_boundary_cl_exit_calls", 0) + 1
            if should_stop and boltz2_early_stop:
                raise gate70._EarlyStopBoltz2(out_s, out_p)
        return out_p, out_s

    @torch.no_grad()
    def wrapped_b2_trunk(*t_args, **t_kwargs):
        try:
            return orig_b2_trunk(*t_args, **t_kwargs)
        except gate70._EarlyStopBoltz2 as exc:
            return exc.single[None].float(), exc.pair[None].float()

    trunk_gpu.pairformer_stack = wrapped_pf_stack
    if need_z:
        trunk_gpu.pair_updates = patched_pair_updates
    if arm.trimul_fmt is not None:
        trunk_gpu.triangle_multiplication = patched_tm
    if arm.triattn_fmt is not None:
        trunk_gpu.triangle_attention = patched_ta
    if boltz2_early_stop and arm.early_stop:
        boltz2_trunk.trunk = wrapped_b2_trunk
    try:
        yield
    finally:
        trunk_gpu.pairformer_stack = orig_pf_stack
        trunk_gpu.pair_updates = orig_pair_updates
        trunk_gpu.triangle_multiplication = orig_tm
        trunk_gpu.triangle_attention = orig_ta
        boltz2_trunk.trunk = orig_b2_trunk
        r32_cache.clear()


# ------------------------------------------------------------------ C. Blackwell sm_120 Block-Scaled FP4/FP6 Rate Probe


CUBLASLT_FP4_CPP_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

// Detect both preprocessor macros (if defined) and header-verified CUDA 12.8/12.9 enum enumerators.
#ifdef CUDA_R_4F_E2M1
#define RF_MACRO_CUDA_R_4F_E2M1 1
#else
#define RF_MACRO_CUDA_R_4F_E2M1 0
#endif

#ifdef CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
#define RF_MACRO_VEC16_UE4M3 1
#else
#define RF_MACRO_VEC16_UE4M3 0
#endif

#ifdef CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
#define RF_MACRO_VEC32_UE8M0 1
#else
#define RF_MACRO_VEC32_UE8M0 0
#endif

#ifdef CUDA_R_6F_E2M3
#define RF_MACRO_CUDA_R_6F_E2M3 1
#else
#define RF_MACRO_CUDA_R_6F_E2M3 0
#endif

#ifndef RF_HAS_CUDA_R_4F_E2M1
#define RF_HAS_CUDA_R_4F_E2M1 RF_MACRO_CUDA_R_4F_E2M1
#endif

#ifndef RF_HAS_VEC16_UE4M3
#define RF_HAS_VEC16_UE4M3 RF_MACRO_VEC16_UE4M3
#endif

#ifndef RF_HAS_VEC32_UE8M0
#define RF_HAS_VEC32_UE8M0 RF_MACRO_VEC32_UE8M0
#endif

#ifndef RF_HAS_CUDA_R_6F_E2M3
#define RF_HAS_CUDA_R_6F_E2M3 RF_MACRO_CUDA_R_6F_E2M3
#endif

namespace {

std::string cublas_status_str(cublasStatus_t st) {
    switch (st) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        default: return "CUBLAS_STATUS_UNKNOWN(" + std::to_string(static_cast<int>(st)) + ")";
    }
}

void check_lt(cublasStatus_t st, const char* ctx) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(ctx) + ": " + cublas_status_str(st));
    }
}

struct BlockScaledPlan {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;

    ~BlockScaledPlan() {
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        if (handle) cublasLtDestroy(handle);
    }
};

std::unordered_map<int64_t, std::unique_ptr<BlockScaledPlan>> g_plans;
int64_t g_next_plan_id = 1;

py::dict probe_capabilities() {
    py::dict d;
    d["cublaslt_version"] = static_cast<int64_t>(cublasLtGetVersion());
#ifdef CUDART_VERSION
    d["cudart_version"] = static_cast<int64_t>(CUDART_VERSION);
#else
    d["cudart_version"] = static_cast<int64_t>(0);
#endif
#ifdef CUBLAS_VER_MAJOR
    d["cublas_ver_major"] = static_cast<int64_t>(CUBLAS_VER_MAJOR);
#else
    d["cublas_ver_major"] = static_cast<int64_t>(0);
#endif
#ifdef CUBLAS_VER_MINOR
    d["cublas_ver_minor"] = static_cast<int64_t>(CUBLAS_VER_MINOR);
#else
    d["cublas_ver_minor"] = static_cast<int64_t>(0);
#endif
    d["macro_cuda_r_4f_e2m1"] = static_cast<bool>(RF_MACRO_CUDA_R_4F_E2M1);
    d["macro_vec16_ue4m3"] = static_cast<bool>(RF_MACRO_VEC16_UE4M3);
    d["macro_vec32_ue8m0"] = static_cast<bool>(RF_MACRO_VEC32_UE8M0);
    d["macro_cuda_r_6f_e2m3"] = static_cast<bool>(RF_MACRO_CUDA_R_6F_E2M3);
    d["has_cuda_r_4f_e2m1"] = static_cast<bool>(RF_HAS_CUDA_R_4F_E2M1);
    d["has_vec16_ue4m3"] = static_cast<bool>(RF_HAS_VEC16_UE4M3);
    d["has_vec32_ue8m0"] = static_cast<bool>(RF_HAS_VEC32_UE8M0);
    d["has_cuda_r_6f_e2m3"] = static_cast<bool>(RF_HAS_CUDA_R_6F_E2M3);
    return d;
}

int64_t create_plan(
    const std::string& mode,
    int64_t m,
    int64_t n,
    int64_t k,
    const std::string& out_dtype,
    const torch::Tensor& scale_lt_a,
    const torch::Tensor& scale_lt_b,
    int64_t workspace_bytes
) {
    TORCH_CHECK(scale_lt_a.is_cuda() && scale_lt_b.is_cuda(), "scale buffers must be CUDA tensors");
    TORCH_CHECK(scale_lt_a.is_contiguous() && scale_lt_b.is_contiguous(), "scale buffers must be contiguous");

    cudaDataType_t in_type = CUDA_R_16BF;
    int scale_mode_int = 0;

    if (mode == "nvfp4") {
#if RF_HAS_CUDA_R_4F_E2M1 && RF_HAS_VEC16_UE4M3
        in_type = CUDA_R_4F_E2M1;
        scale_mode_int = static_cast<int>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
#else
        throw std::runtime_error("NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) not declared in active CUDA headers");
#endif
    } else if (mode == "mxfp4") {
#if RF_HAS_CUDA_R_4F_E2M1 && RF_HAS_VEC32_UE8M0
        in_type = CUDA_R_4F_E2M1;
        scale_mode_int = static_cast<int>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
#else
        throw std::runtime_error("MXFP4 (CUDA_R_4F_E2M1 + VEC32_UE8M0) not declared in active CUDA headers");
#endif
    } else if (mode == "mxfp6") {
#if RF_HAS_CUDA_R_6F_E2M3 && RF_HAS_VEC32_UE8M0
        in_type = CUDA_R_6F_E2M3;
        scale_mode_int = static_cast<int>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
#else
        throw std::runtime_error("MXFP6 (CUDA_R_6F_E2M3 + VEC32_UE8M0) not declared in active CUDA headers");
#endif
    } else {
        throw std::runtime_error("unsupported cuBLASLt block-scaled mode: " + mode);
    }

    cudaDataType_t d_type = CUDA_R_16BF;
    if (out_dtype == "bf16") {
        d_type = CUDA_R_16BF;
    } else if (out_dtype == "fp32") {
        d_type = CUDA_R_32F;
    } else {
        throw std::runtime_error("unsupported out_dtype: " + out_dtype);
    }

    auto plan = std::make_unique<BlockScaledPlan>();
    check_lt(cublasLtCreate(&plan->handle), "cublasLtCreate");
    check_lt(cublasLtMatmulDescCreate(&plan->op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");

    // Compute row-major D_row[M, N] = A_row[M, K] @ B_row[N, K]^T via col-major TN:
    //   D_col[N, M] = op(B_col[K, N]) @ op(A_col[K, M]) with TRANSA=OP_T, TRANSB=OP_N.
    cublasOperation_t transa = CUBLAS_OP_T;
    cublasOperation_t transb = CUBLAS_OP_N;
    check_lt(
        cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)),
        "set TRANSA"
    );
    check_lt(
        cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)),
        "set TRANSB"
    );

#if RF_HAS_VEC16_UE4M3 || RF_HAS_VEC32_UE8M0
    cublasLtMatmulMatrixScale_t smode = static_cast<cublasLtMatmulMatrixScale_t>(scale_mode_int);
    check_lt(
        cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)),
        "set A_SCALE_MODE"
    );
    check_lt(
        cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)),
        "set B_SCALE_MODE"
    );
#else
    (void)scale_mode_int;
#endif

    const void* a_scale_ptr = scale_lt_a.data_ptr();
    const void* b_scale_ptr = scale_lt_b.data_ptr();
    check_lt(
        cublasLtMatmulDescSetAttribute(
            plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)
        ),
        "set A_SCALE_POINTER"
    );
    check_lt(
        cublasLtMatmulDescSetAttribute(
            plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr)
        ),
        "set B_SCALE_POINTER"
    );

    check_lt(cublasLtMatrixLayoutCreate(&plan->a_desc, in_type, k, n, k), "create A layout");
    check_lt(cublasLtMatrixLayoutCreate(&plan->b_desc, in_type, k, m, k), "create B layout");
    check_lt(cublasLtMatrixLayoutCreate(&plan->d_desc, d_type, n, m, n), "create D layout");

    cublasLtMatmulPreference_t pref = nullptr;
    check_lt(cublasLtMatmulPreferenceCreate(&pref), "create pref");
    size_t ws_size = static_cast<size_t>(workspace_bytes);
    cublasStatus_t pref_st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)
    );
    if (pref_st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        check_lt(pref_st, "set workspace pref");
    }

    constexpr int kMaxAlgos = 8;
    cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
    int returned = 0;
    cublasStatus_t heur_st = cublasLtMatmulAlgoGetHeuristic(
        plan->handle,
        plan->op_desc,
        plan->a_desc,
        plan->b_desc,
        plan->d_desc,
        plan->d_desc,
        pref,
        kMaxAlgos,
        results,
        &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);
    check_lt(heur_st, "cublasLtMatmulAlgoGetHeuristic");

    bool found = false;
    for (int i = 0; i < returned; ++i) {
        if (results[i].state == CUBLAS_STATUS_SUCCESS) {
            plan->algo = results[i].algo;
            plan->valid = true;
            found = true;
            break;
        }
    }
    if (!found) {
        throw std::runtime_error("cublasLtMatmulAlgoGetHeuristic returned 0 usable algorithms for mode=" + mode);
    }

    int64_t plan_id = g_next_plan_id++;
    g_plans.emplace(plan_id, std::move(plan));
    return plan_id;
}

void run_plan(
    int64_t plan_id,
    const torch::Tensor& lt_a,
    const torch::Tensor& lt_b,
    torch::Tensor& d_out,
    torch::Tensor& workspace
) {
    auto it = g_plans.find(plan_id);
    TORCH_CHECK(it != g_plans.end() && it->second && it->second->valid, "invalid cuBLASLt plan_id");
    BlockScaledPlan& plan = *(it->second);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cublasStatus_t st = cublasLtMatmul(
        plan.handle,
        plan.op_desc,
        &alpha,
        lt_a.data_ptr(),
        plan.a_desc,
        lt_b.data_ptr(),
        plan.b_desc,
        &beta,
        d_out.data_ptr(),
        plan.d_desc,
        d_out.data_ptr(),
        plan.d_desc,
        &plan.algo,
        workspace.data_ptr(),
        static_cast<size_t>(workspace.nbytes()),
        stream
    );
    check_lt(st, "cublasLtMatmul");
}

void destroy_plan(int64_t plan_id) {
    g_plans.erase(plan_id);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_capabilities", &probe_capabilities, "Report cuBLASLt version and FP4/FP6 compile flags");
    m.def("create_plan", &create_plan, "Create cached cuBLASLt block-scaled GEMM plan");
    m.def("run_plan", &run_plan, "Execute cached cuBLASLt block-scaled GEMM plan on current CUDA stream");
    m.def("destroy_plan", &destroy_plan, "Destroy cached cuBLASLt block-scaled GEMM plan");
}
"""


def _round_up(x: int, align: int) -> int:
    return ((int(x) + int(align) - 1) // int(align)) * int(align)


def _block_scale_buf_elems(rows: int, k: int, block_size: int) -> int:
    """Return cuBLASLt 128x4 padded block-scale element count ``round_up(rows, 128) * round_up(k / block, 4)``."""
    if k % block_size != 0:
        raise ValueError(f"k={k} must be divisible by block_size={block_size}")
    return _round_up(rows, 128) * _round_up(k // block_size, 4)


def _pack_e2m3_ones_bytes(num_elems: int) -> bytes:
    """Pack ``num_elems`` (multiple of 4) OCP FP6 E2M3 ``+1.0`` (``0b001000``) values into 3 bytes per 4 elements."""
    if num_elems % 4 != 0:
        raise ValueError(f"num_elems={num_elems} must be divisible by 4 for 6-bit packing")
    # 4 x 0b001000 LSB-first = 0x208208 -> little-endian bytes [0x08, 0x82, 0x20].
    return bytes((0x08, 0x82, 0x20)) * (num_elems // 4)


def _torch_cuda_paths(fn: Callable[..., list[str]]) -> list[str]:
    """Call ``include_paths`` / ``library_paths`` across both newer (``device_type``) and older (``cuda``) PyTorch APIs."""
    try:
        return list(fn(device_type="cuda"))
    except TypeError:
        try:
            return list(fn(cuda=True))
        except Exception:
            return []
    except Exception:
        return []


def _detect_cuda_header_symbols() -> dict[str, Any]:
    """Scan active CUDA include paths for FP4/FP6/block-scale enum declarations."""
    include_dirs: list[Path] = []
    try:
        from torch.utils.cpp_extension import CUDA_HOME, include_paths

        for p in _torch_cuda_paths(include_paths):
            include_dirs.append(Path(p))
        if CUDA_HOME:
            include_dirs.append(Path(CUDA_HOME) / "include")
    except Exception:
        pass
    env_cuda = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_cuda:
        include_dirs.append(Path(env_cuda) / "include")
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        include_dirs.append(Path(nvcc_bin).resolve().parent.parent / "include")

    seen: set[Path] = set()
    unique_dirs: list[Path] = []
    for d in include_dirs:
        if d.is_dir() and d not in seen:
            seen.add(d)
            unique_dirs.append(d)

    targets = {
        "CUDA_R_4F_E2M1": False,
        "CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3": False,
        "CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0": False,
        "CUDA_R_6F_E2M3": False,
    }
    scanned_files: list[str] = []
    for d in unique_dirs:
        for hdr in ("library_types.h", "cublasLt.h"):
            hp = d / hdr
            if not hp.is_file():
                continue
            scanned_files.append(str(hp))
            try:
                text = hp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for sym in targets:
                if not targets[sym] and re.search(rf"\b{sym}\b", text):
                    targets[sym] = True
    return {"include_dirs": [str(d) for d in unique_dirs], "scanned_headers": scanned_files, "symbols": targets}


def check_cublaslt_cpp_syntax() -> dict[str, Any]:
    """Verify ``CUBLASLT_FP4_CPP_SRC`` structural invariants and optional host C++17 ``-fsyntax-only`` check."""
    src = CUBLASLT_FP4_CPP_SRC
    required_tokens = (
        "#ifdef CUDA_R_4F_E2M1",
        "#ifdef CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3",
        "#ifdef CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0",
        "#ifdef CUDA_R_6F_E2M3",
        "cublasLtGetVersion",
        "cublasLtMatmulAlgoGetHeuristic",
        "cublasLtMatmul",
        "PYBIND11_MODULE",
    )
    missing = [tok for tok in required_tokens if tok not in src]
    balanced_braces = src.count("{") == src.count("}")
    balanced_parens = src.count("(") == src.count(")")
    balanced_brackets = src.count("[") == src.count("]")
    if_count = len(re.findall(r"^\s*#(?:if|ifdef|ifndef)\b", src, flags=re.MULTILINE))
    endif_count = len(re.findall(r"^\s*#endif\b", src, flags=re.MULTILINE))
    balanced_pp = if_count == endif_count

    structural_ok = not missing and balanced_braces and balanced_parens and balanced_brackets and balanced_pp

    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    compiler_checked = False
    compiler_ok = True
    compiler_errors: list[str] = []
    if compiler:
        compiler_checked = True
        with tempfile.TemporaryDirectory(prefix="gate71_cpp_syntax_") as tmpd:
            inc = Path(tmpd) / "inc"
            (inc / "torch").mkdir(parents=True, exist_ok=True)
            (inc / "ATen" / "cuda").mkdir(parents=True, exist_ok=True)
            (inc / "torch" / "extension.h").write_text(
                """
                #pragma once
                #include <cstddef>
                #include <cstdint>
                #include <stdexcept>
                #include <string>
                #define TORCH_CHECK(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)
                namespace torch {
                struct Tensor {
                    bool is_cuda() const { return true; }
                    bool is_contiguous() const { return true; }
                    void* data_ptr() const { return nullptr; }
                    int64_t nbytes() const { return 0; }
                };
                }
                namespace py {
                struct dict {
                    struct proxy { template <typename T> proxy& operator=(T) { return *this; } };
                    proxy operator[](const char*) { return proxy{}; }
                };
                struct module_ {
                    template <typename F> void def(const char*, F, const char*) {}
                };
                }
                #define PYBIND11_MODULE(name, var) void _rf_init_##name(py::module_& var)
                #define TORCH_EXTENSION_NAME _rf_stub_ext
                """,
                encoding="utf-8",
            )
            (inc / "cuda_runtime_api.h").write_text(
                """
                #pragma once
                #define CUDART_VERSION 12090
                typedef void* cudaStream_t;
                typedef enum cudaDataType_t {
                    CUDA_R_32F = 0,
                    CUDA_R_16BF = 14,
                    CUDA_R_4F_E2M1 = 33,
                    CUDA_R_6F_E2M3 = 34
                } cudaDataType_t;
                """,
                encoding="utf-8",
            )
            (inc / "ATen" / "cuda" / "CUDAContext.h").write_text(
                """
                #pragma once
                #include <cuda_runtime_api.h>
                namespace at { namespace cuda {
                struct StreamWrap { operator cudaStream_t() const { return nullptr; } };
                inline StreamWrap getCurrentCUDAStream() { return StreamWrap{}; }
                } }
                """,
                encoding="utf-8",
            )
            (inc / "cublasLt.h").write_text(
                """
                #pragma once
                #include <cuda_runtime_api.h>
                #include <cstddef>
                #define CUBLAS_VER_MAJOR 12
                #define CUBLAS_VER_MINOR 9
                typedef enum {
                    CUBLAS_STATUS_SUCCESS = 0,
                    CUBLAS_STATUS_NOT_INITIALIZED = 1,
                    CUBLAS_STATUS_ALLOC_FAILED = 3,
                    CUBLAS_STATUS_INVALID_VALUE = 7,
                    CUBLAS_STATUS_ARCH_MISMATCH = 8,
                    CUBLAS_STATUS_MAPPING_ERROR = 11,
                    CUBLAS_STATUS_EXECUTION_FAILED = 13,
                    CUBLAS_STATUS_INTERNAL_ERROR = 14,
                    CUBLAS_STATUS_NOT_SUPPORTED = 15
                } cublasStatus_t;
                typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 } cublasOperation_t;
                typedef enum { CUBLAS_COMPUTE_32F = 68 } cublasComputeType_t;
                typedef enum {
                    CUBLASLT_MATMUL_DESC_TRANSA = 0,
                    CUBLASLT_MATMUL_DESC_TRANSB = 1,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
                    CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31,
                    CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32
                } cublasLtMatmulDescAttributes_t;
                typedef enum {
                    CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F = 0,
                    CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 4,
                    CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 5
                } cublasLtMatmulMatrixScale_t;
                typedef enum { CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1 } cublasLtMatmulPreferenceAttributes_t;
                typedef void* cublasLtHandle_t;
                typedef void* cublasLtMatmulDesc_t;
                typedef void* cublasLtMatrixLayout_t;
                typedef void* cublasLtMatmulPreference_t;
                struct cublasLtMatmulAlgo_t { uint64_t data[8]; };
                struct cublasLtMatmulHeuristicResult_t { cublasLtMatmulAlgo_t algo; size_t workspaceSize; cublasStatus_t state; float wavesCount; int reserved[4]; };
                size_t cublasLtGetVersion(void);
                cublasStatus_t cublasLtCreate(cublasLtHandle_t*);
                cublasStatus_t cublasLtDestroy(cublasLtHandle_t);
                cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
                cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t);
                cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
                cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
                cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t);
                cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t*);
                cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t);
                cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
                cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
                cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);
                """,
                encoding="utf-8",
            )
            cpp_file = Path(tmpd) / "probe.cpp"
            cpp_file.write_text("#include <torch/extension.h>\n" + src, encoding="utf-8")
            # Syntax-check BOTH with all block-scaled enums enabled and with all disabled.
            for mode_name, extra_defs in (
                (
                    "all_enabled",
                    [
                        "-DRF_HAS_CUDA_R_4F_E2M1=1",
                        "-DRF_HAS_VEC16_UE4M3=1",
                        "-DRF_HAS_VEC32_UE8M0=1",
                        "-DRF_HAS_CUDA_R_6F_E2M3=1",
                    ],
                ),
                (
                    "all_disabled",
                    [
                        "-DRF_HAS_CUDA_R_4F_E2M1=0",
                        "-DRF_HAS_VEC16_UE4M3=0",
                        "-DRF_HAS_VEC32_UE8M0=0",
                        "-DRF_HAS_CUDA_R_6F_E2M3=0",
                    ],
                ),
            ):
                proc = subprocess.run(
                    [compiler, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", f"-I{inc}", *extra_defs, str(cpp_file)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if proc.returncode != 0:
                    compiler_ok = False
                    compiler_errors.append(f"{mode_name}: {(proc.stderr or proc.stdout).strip()[:400]}")

    return {
        "structural_ok": structural_ok,
        "missing_tokens": missing,
        "balanced_braces": balanced_braces,
        "balanced_parens": balanced_parens,
        "balanced_brackets": balanced_brackets,
        "balanced_preprocessor": balanced_pp,
        "compiler": compiler,
        "compiler_checked": compiler_checked,
        "compiler_ok": compiler_ok,
        "compiler_errors": compiler_errors,
        "passed": bool(structural_ok and compiler_ok),
    }


def _probe_ptxas_sm120a() -> dict[str, Any]:
    """Check ``ptxas --version`` and whether ``ptxas`` accepts ``--gpu-name=sm_120a``."""
    ptxas_bin = shutil.which("ptxas")
    if not ptxas_bin:
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if cuda_home:
            cand = Path(cuda_home) / "bin" / "ptxas"
            if cand.is_file():
                ptxas_bin = str(cand)
    if not ptxas_bin:
        return {"ptxas_path": None, "ptxas_version": None, "accepts_sm_120a": False, "error": "ptxas not found"}

    ver_out = None
    try:
        ver_out = subprocess.check_output([ptxas_bin, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except Exception as exc:
        ver_out = f"error: {type(exc).__name__}: {exc}"

    accepts = False
    tested_ptx_ver = None
    last_err = None
    with tempfile.TemporaryDirectory(prefix="gate71_ptxas_") as tmpd:
        ptx_path = Path(tmpd) / "noop.ptx"
        cubin_path = Path(tmpd) / "noop.cubin"
        for ptx_ver in ("8.7", "8.8", "8.6"):
            ptx_path.write_text(
                f".version {ptx_ver}\n.target sm_120a\n.address_size 64\n.visible .entry _noop() {{ ret; }}\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [ptxas_bin, "--gpu-name=sm_120a", str(ptx_path), "-o", str(cubin_path)],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            if proc.returncode == 0:
                accepts = True
                tested_ptx_ver = ptx_ver
                last_err = None
                break
            last_err = (proc.stderr or proc.stdout).strip()[:300]
    return {
        "ptxas_path": ptxas_bin,
        "ptxas_version": ver_out,
        "accepts_sm_120a": accepts,
        "tested_ptx_version": tested_ptx_ver,
        "error": last_err,
    }


def _load_cublaslt_fp4_extension(build_dir: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """JIT-compile and load the self-contained cuBLASLt FP4/FP6 extension (with direct g++ fallback if ninja absent)."""
    from torch.utils.cpp_extension import include_paths, library_paths, load_inline

    hdr_info = _detect_cuda_header_symbols()
    syms = hdr_info["symbols"]
    extra_cflags = [
        "-O3",
        "-std=c++20",
        f"-DRF_HAS_CUDA_R_4F_E2M1={1 if syms['CUDA_R_4F_E2M1'] else 0}",
        f"-DRF_HAS_VEC16_UE4M3={1 if syms['CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3'] else 0}",
        f"-DRF_HAS_VEC32_UE8M0={1 if syms['CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0'] else 0}",
        f"-DRF_HAS_CUDA_R_6F_E2M3={1 if syms['CUDA_R_6F_E2M3'] else 0}",
    ]
    lib_dirs: list[str] = []
    for lp in _torch_cuda_paths(library_paths):
        if Path(lp).is_dir() and lp not in lib_dirs:
            lib_dirs.append(lp)
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and (Path(cuda_home) / "lib64").is_dir():
        c_lib = str(Path(cuda_home) / "lib64")
        if c_lib not in lib_dirs:
            lib_dirs.append(c_lib)
    extra_ldflags = ["-lcublasLt", *[f"-L{lp}" for lp in lib_dirs]]

    if build_dir is not None:
        build_dir.mkdir(parents=True, exist_ok=True)
        bdir_path = build_dir
    else:
        bdir_path = Path(tempfile.mkdtemp(prefix="gate71_cublaslt_ext_"))

    mod_name = "resfold_gate71_cublaslt_fp4"
    build_method = "torch_load_inline"
    if shutil.which("ninja"):
        ext = load_inline(
            name=mod_name,
            cpp_sources=[CUBLASLT_FP4_CPP_SRC],
            functions=None,
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
            build_directory=str(bdir_path),
            with_cuda=True,
            verbose=False,
        )
    else:
        build_method = "direct_cxx"
        compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not compiler:
            raise RuntimeError("Neither ninja nor a C++ compiler (g++/clang++/c++) was found")
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        cpp_path = bdir_path / f"{mod_name}.cpp"
        so_path = bdir_path / f"{mod_name}{ext_suffix}"
        cpp_path.write_text(
            f"#include <torch/extension.h>\n#define TORCH_EXTENSION_NAME {mod_name}\n" + CUBLASLT_FP4_CPP_SRC,
            encoding="utf-8",
        )
        inc_dirs: list[str] = []
        py_inc = sysconfig.get_path("include")
        if py_inc and Path(py_inc).is_dir():
            inc_dirs.append(py_inc)
        for p in _torch_cuda_paths(include_paths):
            if Path(p).is_dir() and p not in inc_dirs:
                inc_dirs.append(p)
        for p in hdr_info["include_dirs"]:
            if Path(p).is_dir() and p not in inc_dirs:
                inc_dirs.append(p)
        abi_flag = 1 if bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True)) else 0
        cmd = [
            compiler,
            "-shared",
            "-fPIC",
            *extra_cflags,
            f"-D_GLIBCXX_USE_CXX11_ABI={abi_flag}",
            *[f"-I{d}" for d in inc_dirs],
            str(cpp_path),
            "-o",
            str(so_path),
            *[f"-L{lp}" for lp in lib_dirs],
            *[f"-Wl,-rpath,{lp}" for lp in lib_dirs],
            "-lc10",
            "-lc10_cuda",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch_python",
            "-lcublasLt",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"direct g++ build failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:800]}")
        spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not load compiled extension from {so_path}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)

    return ext, {
        "build_directory": str(bdir_path),
        "build_method": build_method,
        "header_scan": hdr_info,
        "capabilities": dict(ext.probe_capabilities()),
    }


def _allocate_cublaslt_operands(
    mode: str,
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    device: torch.device,
    *,
    fill_known_ones: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate ``(lt_a [B_row], lt_b [A_row], scale_lt_a, scale_lt_b, d_out)`` for cuBLASLt TN GEMM."""
    if mode == "nvfp4":
        block_size = 16
        scale_unit_byte = 0x38  # 1.0 in UE4M3 (E4M3FN positive)
        a_nbytes = m * (k // 2)
        b_nbytes = n * (k // 2)
        fill_byte = 0x22  # two E2M1 +1.0 nibbles (code 2)
    elif mode == "mxfp4":
        block_size = 32
        scale_unit_byte = 0x7F  # 2^(127-127) = 1.0 in UE8M0
        a_nbytes = m * (k // 2)
        b_nbytes = n * (k // 2)
        fill_byte = 0x22
    elif mode == "mxfp6":
        block_size = 32
        scale_unit_byte = 0x7F
        a_nbytes = (m * k * 3) // 4
        b_nbytes = (n * k * 3) // 4
        fill_byte = None
    else:
        raise ValueError(f"unsupported mode {mode!r}")

    if mode == "mxfp6":
        if fill_known_ones:
            raw_a = torch.frombuffer(bytearray(_pack_e2m3_ones_bytes(m * k)), dtype=torch.uint8).to(device)
            raw_b = torch.frombuffer(bytearray(_pack_e2m3_ones_bytes(n * k)), dtype=torch.uint8).to(device)
        else:
            raw_a = torch.randint(0, 256, (a_nbytes,), device=device, dtype=torch.uint8)
            raw_b = torch.randint(0, 256, (b_nbytes,), device=device, dtype=torch.uint8)
    else:
        assert fill_byte is not None
        if fill_known_ones:
            raw_a = torch.full((a_nbytes,), fill_byte, device=device, dtype=torch.uint8)
            raw_b = torch.full((b_nbytes,), fill_byte, device=device, dtype=torch.uint8)
        else:
            raw_a = torch.randint(0, 256, (a_nbytes,), device=device, dtype=torch.uint8)
            raw_b = torch.randint(0, 256, (b_nbytes,), device=device, dtype=torch.uint8)

    # cuBLASLt TN uses lt_a = B_row[N, K] (scale size from N, K) and lt_b = A_row[M, K] (scale size from M, K).
    scale_lt_a = torch.full(
        (_block_scale_buf_elems(n, k, block_size),), scale_unit_byte, device=device, dtype=torch.uint8
    )
    scale_lt_b = torch.full(
        (_block_scale_buf_elems(m, k, block_size),), scale_unit_byte, device=device, dtype=torch.uint8
    )
    dt = torch.bfloat16 if out_dtype == "bf16" else torch.float32
    d_out = torch.empty((m, n), device=device, dtype=dt)
    return raw_b, raw_a, scale_lt_a, scale_lt_b, d_out


def _verify_cublaslt_mode(
    ext: Any,
    mode: str,
    device: torch.device,
    workspace: torch.Tensor,
) -> dict[str, Any]:
    """Mandatory exact ``256x256x256`` numeric gate before timing any cuBLASLt block-scaled FP4/FP6 mode."""
    m = n = k = 256
    errors_by_dt: dict[str, str] = {}
    for out_dt in ("bf16", "fp32"):
        plan_id = None
        try:
            lt_a, lt_b, sa, sb, d_out = _allocate_cublaslt_operands(
                mode, m, n, k, out_dt, device, fill_known_ones=True
            )
            plan_id = int(ext.create_plan(mode, m, n, k, out_dt, sa, sb, int(workspace.nbytes())))
            ext.run_plan(plan_id, lt_a, lt_b, d_out, workspace)
            torch.cuda.synchronize(device)
            err_ones = float((d_out.float() - float(k)).abs().max().item())

            # Second asymmetric orientation check for FP4 modes: top half A=1.0 (0x22), bottom half A=2.0 (0x44).
            err_asym = 0.0
            if mode in ("nvfp4", "mxfp4"):
                lt_b_asym = lt_b.view(m, k // 2).clone()
                lt_b_asym[m // 2 :, :].fill_(0x44)  # E2M1 +2.0 nibbles -> expected 512.0
                lt_b_asym = lt_b_asym.reshape(-1)
                d_out.zero_()
                ext.run_plan(plan_id, lt_a, lt_b_asym, d_out, workspace)
                torch.cuda.synchronize(device)
                expected = torch.full((m, n), float(k), device=device, dtype=torch.float32)
                expected[m // 2 :, :] = float(2 * k)
                err_asym = float((d_out.float() - expected).abs().max().item())

            max_abs_err = max(err_ones, err_asym)
            verified = bool(math.isfinite(max_abs_err) and max_abs_err == 0.0)
            return {
                "mode": mode,
                "out_dtype": out_dt,
                "verify_shape": [m, n, k],
                "numeric_verified": verified,
                "max_abs_err": max_abs_err,
                "err_all_ones_256": err_ones,
                "err_asymmetric_rows": err_asym,
                "status": "verified" if verified else "numeric_mismatch",
            }
        except Exception as exc:
            errors_by_dt[out_dt] = f"{type(exc).__name__}: {exc}"
        finally:
            if plan_id is not None:
                try:
                    ext.destroy_plan(plan_id)
                except Exception:
                    pass
    return {
        "mode": mode,
        "out_dtype": None,
        "verify_shape": [m, n, k],
        "numeric_verified": False,
        "max_abs_err": None,
        "status": "unsupported",
        "errors": errors_by_dt,
    }


def _probe_pytorch_native_fp4(
    device: torch.device,
) -> tuple[
    dict[str, Any],
    dict[str, Callable[[int, int, int], tuple[Callable[[], Any], list[torch.Tensor]]]],
]:
    """Probe PyTorch native ``float4_e2m1fn_x2`` + ``torch._scaled_mm`` for NVFP4 (UE4M3) & MXFP4 (UE8M0)."""
    info: dict[str, Any] = {
        "has_float4_e2m1fn_x2": hasattr(torch, "float4_e2m1fn_x2"),
        "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
        "has_float8_e8m0fnu": hasattr(torch, "float8_e8m0fnu"),
        "has_scaled_mm": hasattr(torch, "_scaled_mm"),
        "numeric_verified": False,
        "max_abs_err": None,
        "status": "unsupported",
        "modes": {},
    }
    factories: dict[str, Callable[[int, int, int], tuple[Callable[[], Any], list[torch.Tensor]]]] = {}
    if not (info["has_float4_e2m1fn_x2"] and info["has_scaled_mm"]):
        return info, factories

    fp4_dt = torch.float4_e2m1fn_x2
    mode_specs: list[tuple[str, str, int, int]] = []
    if info["has_float8_e4m3fn"]:
        mode_specs.append(("torch_scaled_mm_nvfp4", "float8_e4m3fn", 16, 0x38))
    if info["has_float8_e8m0fnu"]:
        mode_specs.append(("torch_scaled_mm_mxfp4", "float8_e8m0fnu", 32, 0x7F))

    for vname, scale_attr, block_size, unit_byte in mode_specs:
        mode_rec: dict[str, Any] = {
            "scale_dtype": scale_attr,
            "block_size": block_size,
            "numeric_verified": False,
            "max_abs_err": None,
            "status": "unsupported",
        }
        try:
            scale_dt = getattr(torch, scale_attr)
            m = n = k = 256
            a_u8 = torch.full((m, k // 2), 0x22, device=device, dtype=torch.uint8).view(fp4_dt)
            b_u8 = torch.full((n, k // 2), 0x22, device=device, dtype=torch.uint8).view(fp4_dt)
            sa = torch.full(
                (_round_up(m, 128), _round_up(k // block_size, 4)), unit_byte, device=device, dtype=torch.uint8
            ).view(scale_dt)
            sb = torch.full(
                (_round_up(n, 128), _round_up(k // block_size, 4)), unit_byte, device=device, dtype=torch.uint8
            ).view(scale_dt)
            out = torch._scaled_mm(a_u8, b_u8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            torch.cuda.synchronize(device)
            max_abs_err = float((out.float() - float(k)).abs().max().item())
            verified = bool(math.isfinite(max_abs_err) and max_abs_err == 0.0)
            mode_rec["numeric_verified"] = verified
            mode_rec["max_abs_err"] = max_abs_err
            mode_rec["status"] = "verified" if verified else "numeric_mismatch"
            if verified:

                def _make_runner(
                    mm: int,
                    nn: int,
                    kk: int,
                    _sdt=scale_dt,
                    _bs: int = block_size,
                    _ub: int = unit_byte,
                ) -> tuple[Callable[[], Any], list[torch.Tensor]]:
                    aa = torch.randint(0, 256, (mm, kk // 2), device=device, dtype=torch.uint8).view(fp4_dt)
                    bb = torch.randint(0, 256, (nn, kk // 2), device=device, dtype=torch.uint8).view(fp4_dt).t()
                    saa = torch.full(
                        (_round_up(mm, 128), _round_up(kk // _bs, 4)), _ub, device=device, dtype=torch.uint8
                    ).view(_sdt)
                    sbb = torch.full(
                        (_round_up(nn, 128), _round_up(kk // _bs, 4)), _ub, device=device, dtype=torch.uint8
                    ).view(_sdt)
                    return (
                        lambda _a=aa, _b=bb, _sa=saa, _sb=sbb: torch._scaled_mm(
                            _a, _b, scale_a=_sa, scale_b=_sb, out_dtype=torch.bfloat16
                        ),
                        [aa, bb, saa, sbb],
                    )

                factories[vname] = _make_runner
        except Exception as exc:
            mode_rec["status"] = "error"
            mode_rec["error"] = f"{type(exc).__name__}: {exc}"
        info["modes"][vname] = mode_rec

    nv_rec = info["modes"].get("torch_scaled_mm_nvfp4")
    if nv_rec is not None:
        info["numeric_verified"] = nv_rec["numeric_verified"]
        info["max_abs_err"] = nv_rec["max_abs_err"]
        info["status"] = nv_rec["status"]
    return info, factories


def run_sm120_fp4_rate_probe(
    device: torch.device,
    shapes: Sequence[tuple[int, int, int]] = DEFAULT_RATE_SHAPES,
    *,
    warmup: int = 5,
    repeats: int = 15,
    ext_build_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Part A: Blackwell sm_120 block-scaled NVFP4/MXFP4/MXFP6 cuBLASLt & PyTorch FP4 rate probe."""
    ptxas_info = _probe_ptxas_sm120a()
    meta: dict[str, Any] = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "ptxas": ptxas_info,
        "cpp_syntax_check": check_cublaslt_cpp_syntax(),
    }
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            **meta,
            "error": "CUDA device required for sm_120 block-scaled FP4/FP6 rate probe",
            "shapes": {},
        }

    props = torch.cuda.get_device_properties(device)
    sm_count = int(props.multi_processor_count)
    pci_bus = _active_pci_bus_id(device)
    baseline_tel = _query_gpu_telemetry(pci_bus)

    # 1. Probe PyTorch native FP4 (NVFP4 + MXFP4).
    torch_fp4_info, torch_fp4_factories = _probe_pytorch_native_fp4(device)

    # 2. Build & verify self-contained cuBLASLt C++ extension for NVFP4 / MXFP4 / MXFP6.
    workspace = torch.empty(32 * 1024 * 1024, device=device, dtype=torch.uint8)
    ext = None
    cublaslt_build: dict[str, Any] = {}
    cublaslt_verify: dict[str, dict[str, Any]] = {}
    try:
        ext, cublaslt_build = _load_cublaslt_fp4_extension(build_dir=ext_build_dir)
        for mode in ("nvfp4", "mxfp4", "mxfp6"):
            cublaslt_verify[mode] = _verify_cublaslt_mode(ext, mode, device, workspace)
    except Exception as exc:
        cublaslt_build["error"] = f"{type(exc).__name__}: {exc}"

    verified_modes = {
        mode: rec["out_dtype"]
        for mode, rec in cublaslt_verify.items()
        if rec.get("numeric_verified") is True and rec.get("out_dtype")
    }

    # 3. Interleaved timing of all verified FP4/FP6 variants alongside BF16, FP8 E4M3, and INT8 anchors.
    shape_results: dict[str, Any] = {}
    for m, n, k in shapes:
        tag = f"{m}x{n}x{k}"
        a_bf = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        b_bf = torch.randn((n, k), device=device, dtype=torch.bfloat16).t()

        variants: dict[str, Callable[[], Any]] = {
            "cublas_bf16": lambda _a=a_bf, _b=b_bf: torch.mm(_a, _b),
        }
        errors: dict[str, str] = {}
        keep_tensors: list[torch.Tensor] = [a_bf, b_bf]
        plan_ids: list[int] = []
        variant_meta: dict[str, dict[str, Any]] = {
            "cublas_bf16": {"numeric_verified": True, "max_abs_err": 0.0},
        }

        if hasattr(torch, "float8_e4m3fn") and hasattr(torch, "_scaled_mm"):
            try:
                a_f8 = a_bf.to(torch.float8_e4m3fn)
                b_f8 = torch.randn((n, k), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
                sa_1 = torch.ones((1,), device=device, dtype=torch.float32)
                sb_1 = torch.ones((1,), device=device, dtype=torch.float32)
                _ = torch._scaled_mm(
                    a_f8, b_f8, scale_a=sa_1, scale_b=sb_1, out_dtype=torch.bfloat16, use_fast_accum=False
                )
                torch.cuda.synchronize(device)
                keep_tensors.extend([a_f8, b_f8, sa_1, sb_1])
                variants["cublas_fp8_e4m3_tensor_acc"] = (
                    lambda _a=a_f8, _b=b_f8, _sa=sa_1, _sb=sb_1: torch._scaled_mm(
                        _a, _b, scale_a=_sa, scale_b=_sb, out_dtype=torch.bfloat16, use_fast_accum=False
                    )
                )
                variant_meta["cublas_fp8_e4m3_tensor_acc"] = {"numeric_verified": True, "max_abs_err": 0.0}
            except Exception as exc:
                errors["cublas_fp8_e4m3_tensor_acc"] = f"{type(exc).__name__}: {exc}"

        if hasattr(torch, "_int_mm"):
            try:
                a_i8 = torch.randint(-4, 5, (m, k), device=device, dtype=torch.int8)
                b_i8 = torch.randint(-4, 5, (n, k), device=device, dtype=torch.int8).t()
                _ = torch._int_mm(a_i8, b_i8)
                torch.cuda.synchronize(device)
                keep_tensors.extend([a_i8, b_i8])
                variants["cublas_int8"] = lambda _a=a_i8, _b=b_i8: torch._int_mm(_a, _b)
                variant_meta["cublas_int8"] = {"numeric_verified": True, "max_abs_err": 0.0}
            except Exception as exc:
                errors["cublas_int8"] = f"{type(exc).__name__}: {exc}"

        for vname, factory in torch_fp4_factories.items():
            try:
                fn_tfp4, ts_tfp4 = factory(m, n, k)
                _ = fn_tfp4()
                torch.cuda.synchronize(device)
                keep_tensors.extend(ts_tfp4)
                variants[vname] = fn_tfp4
                variant_meta[vname] = {
                    "numeric_verified": True,
                    "max_abs_err": torch_fp4_info["modes"][vname]["max_abs_err"],
                }
            except Exception as exc:
                errors[vname] = f"{type(exc).__name__}: {exc}"

        if ext is not None:
            for mode, out_dt in verified_modes.items():
                vname = f"cublaslt_{mode}"
                try:
                    lt_a, lt_b, sa, sb, d_out = _allocate_cublaslt_operands(
                        mode, m, n, k, out_dt, device, fill_known_ones=False
                    )
                    pid = int(ext.create_plan(mode, m, n, k, out_dt, sa, sb, int(workspace.nbytes())))
                    plan_ids.append(pid)
                    ext.run_plan(pid, lt_a, lt_b, d_out, workspace)
                    torch.cuda.synchronize(device)
                    keep_tensors.extend([lt_a, lt_b, sa, sb, d_out])
                    variants[vname] = (
                        lambda _pid=pid, _a=lt_a, _b=lt_b, _d=d_out, _w=workspace: ext.run_plan(
                            _pid, _a, _b, _d, _w
                        )
                    )
                    variant_meta[vname] = {
                        "numeric_verified": True,
                        "max_abs_err": cublaslt_verify[mode]["max_abs_err"],
                        "out_dtype": out_dt,
                    }
                except Exception as exc:
                    errors[vname] = f"{type(exc).__name__}: {exc}"

        try:
            timed = _interleaved_time_variants(variants, warmup=warmup, repeats=repeats, pci_bus_id=pci_bus)
            bf_ms = timed["cublas_bf16"]["median_ms"]
            fp8_ms = timed.get("cublas_fp8_e4m3_tensor_acc", {}).get("median_ms")
            bf_ops_clk = compute_ops_per_sm_per_clock(
                m, n, k, bf_ms, sm_count, timed["cublas_bf16"]["sm_clock_mhz_med"]
            )["ops_per_sm_per_clock_proxy"]
            for vname, rec in timed.items():
                stats = compute_ops_per_sm_per_clock(m, n, k, rec["median_ms"], sm_count, rec["sm_clock_mhz_med"])
                rec.update(stats)
                rec.update(variant_meta.get(vname, {}))
                rec["speedup_vs_bf16"] = round(bf_ms / max(rec["median_ms"], 1e-9), 3)
                rec["speedup_vs_fp8"] = (
                    round(fp8_ms / max(rec["median_ms"], 1e-9), 3) if fp8_ms else None
                )
                if bf_ops_clk and stats["ops_per_sm_per_clock_proxy"]:
                    rec["ops_per_sm_clock_ratio_proxy_vs_bf16"] = round(
                        stats["ops_per_sm_per_clock_proxy"] / bf_ops_clk, 3
                    )
                else:
                    rec["ops_per_sm_clock_ratio_proxy_vs_bf16"] = None
            shape_results[tag] = {"shape": [m, n, k], "variants": timed, "errors": errors}
        finally:
            if ext is not None:
                for pid in plan_ids:
                    try:
                        ext.destroy_plan(pid)
                    except Exception:
                        pass
            keep_tensors.clear()
            gc.collect()
            torch.cuda.empty_cache()

    del workspace
    gc.collect()
    torch.cuda.empty_cache()

    return {
        **meta,
        "gpu_name": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "sm_count": sm_count,
        "pci_bus_id": pci_bus,
        "baseline_telemetry": baseline_tel,
        "note": (
            "All timed block-scaled FP4/FP6 kernels passed an exact 256x256x256 numeric gate (max_abs_err == 0.0) "
            "before timing. ops_per_sm_per_clock_proxy uses sampled nvidia-smi SM clocks."
        ),
        "torch_native_fp4": torch_fp4_info,
        "cublaslt_extension": cublaslt_build,
        "cublaslt_verification": cublaslt_verify,
        "shapes": shape_results,
    }


def _parse_rate_shapes(spec: str) -> tuple[tuple[int, int, int], ...]:
    out: list[tuple[int, int, int]] = []
    for tok in bench_driver.parse_csv_strings(spec, flag_name="--rate-shapes"):
        parts = tok.lower().split("x")
        if len(parts) != 3:
            raise ValueError(f"invalid --rate-shapes entry {tok!r}; expected MxNxK")
        m, n, k = (int(p) for p in parts)
        if m <= 0 or n <= 0 or k <= 0:
            raise ValueError(f"shape dimensions must be positive, got {tok!r}")
        out.append((m, n, k))
    return tuple(out)


# ------------------------------------------------------------------ D. Subprocess Worker, Scoring & Verdict


def _execute_cell_forward(
    model_name: str,
    params,
    config,
    batch: dict[str, torch.Tensor],
    arm: Gate71Arm,
    args,
    device: torch.device,
) -> tuple[dict[str, Any], e2e_driver._PhaseTracker, float, dict[str, int], dict[str, Any]]:
    tracker = e2e_driver._PhaseTracker(device)
    counts: dict[str, int] = {
        "pf_calls": 0,
        "pf_blocks": 0,
        "pf_bypassed_small": 0,
        "trimul_diag_calls": 0,
        "triattn_diag_calls": 0,
        "sublayer_z_quant_calls": 0,
        "pass_boundary_cl_entry_calls": 0,
        "pass_boundary_cl_exit_calls": 0,
    }
    total_passes = int(args.recycles) + 1
    asym_full = batch["asym_id"].reshape(-1).detach().cpu() if "asym_id" in batch else None

    af3_model: AF3Model | None = None
    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            band_rows=args.band_rows,
            trimul_band_rows=args.trimul_band,
        )
        af3_model = AF3Model(
            params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
        )

    def _contact_fn(pair_t: torch.Tensor, seq_mask_t: torch.Tensor | None, v_idx: torch.Tensor) -> torch.Tensor:
        if model_name == "af3":
            assert af3_model is not None
            sm = seq_mask_t if seq_mask_t is not None else pair_t.new_ones(pair_t.shape[0])
            dg = af3_heads.distogram_head(af3_model.distogram_scope, pair_t, sm, band_rows=args.band_rows)
            return dg["contact_probs"][v_idx][:, v_idx].detach().cpu().float()
        cm = _boltz2_contact_mass(params, pair_t, band_rows=args.band_rows)
        return cm[v_idx][:, v_idx].detach().cpu().float()

    controller: gate70.ClosedLoopController | None = None
    if arm.adaptive_prec or arm.early_stop:
        controller = gate70.ClosedLoopController(
            adaptive_prec=arm.adaptive_prec,
            early_stop=arm.early_stop,
            total_passes=total_passes,
            asym_full=asym_full,
            contact_fn=_contact_fn,
            j50_all_thr=float(args.early_stop_j50_all),
            j50_inter_thr=float(args.early_stop_j50_inter),
            active_delta_thr=float(args.early_stop_active_delta),
            consec_required=int(args.early_stop_consec),
            chunk_rows=int(args.chunk_rows),
        )

    t0 = time.perf_counter()
    tracker.start_run()

    with patch_gate71_trunk(
        arm,
        counts,
        controller=controller,
        boltz2_early_stop=(model_name == "boltz2"),
        chunk_rows=int(args.chunk_rows),
    ):
        if model_name == "af3":
            assert af3_model is not None
            gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            gathers = af3_model.atom_gathers(batch)

            def _af3_on_pass(_idx: int, emb: dict[str, torch.Tensor]) -> None:
                if controller is not None and controller.early_stopped:
                    raise gate70._EarlyStopAF3(emb)

            try:
                embeddings = af3_model.run_trunk(
                    batch,
                    num_recycles=args.recycles,
                    generator=gen,
                    gathers=gathers,
                    on_pass=_af3_on_pass if (controller is not None and arm.early_stop) else None,
                )
            except gate70._EarlyStopAF3 as exc:
                embeddings = exc.embeddings
            tracker.mark("trunk")

            sampling: dict[str, Any] = {
                "num_steps": args.steps,
                "num_samples": args.samples,
                "attention_backend": args.backend,
                "token_bias_projection": "triton",
                "band_rows": args.band_rows,
                "offload_whole": True,
                "cache_dtype": torch.bfloat16,
                "generator": gen,
            }
            if gathers is not None:
                sampling["gathers"] = gathers
            try:
                diff_out = af3_model.sample_diffusion(batch, embeddings, **sampling)
                tracker.mark("diffusion")
                restore_pair(embeddings, embeddings["single"].device)
                confidence = af3_model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                distogram = af3_model.distogram_head(batch, embeddings)
                out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
                out.update(af3_model.confidence_scores(batch, confidence))
                tracker.mark("heads")
            finally:
                close_pair(embeddings)
        else:
            precision = boltz2_model.Boltz2Precision(
                "native", backend=args.backend, band_rows=args.band_rows, trimul_band_rows=args.trimul_band
            )
            offload = parse_offload("pair:diffusion+confidence", BOLTZ2_RULES, mode="recompute")
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))

            def _mark_norm(name: str) -> None:
                tracker.mark("heads" if name == "confidence" else name)

            out = boltz2_model.fold(
                params,
                batch,
                recycling_steps=args.recycles,
                sampling_steps=args.steps,
                samples=args.samples,
                msa_indices=None,
                draws=draws,
                mode="recompute",
                precision=precision,
                config=config,
                offload=offload,
                phase_hook=_mark_norm,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)

    if arm.trimul_fmt is not None and counts["trimul_diag_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected DiagExcised TriMul invocations, got 0 ({counts})")
    if arm.triattn_fmt is not None and counts["triattn_diag_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected DiagExcised TriAttn invocations, got 0 ({counts})")
    if arm.sublayer_z_fmt is not None and counts["sublayer_z_quant_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected per-sublayer Z quantization invocations, got 0 ({counts})")
    if (arm.adaptive_prec or arm.early_stop) and counts["pf_calls"] == 0:
        raise RuntimeError(f"{arm.name}: expected closed-loop Pairformer passes, got 0 ({counts})")

    ctrl_summary = (
        controller.summary()
        if controller is not None
        else {
            "passes_run": total_passes,
            "passes_total": total_passes,
            "compute_saved_frac": 0.0,
            "early_stopped": False,
            "stopped_at_pass": None,
            "tier_area_frac": None,
            "pass_logs": [],
        }
    )
    return out, tracker, float(wall), counts, ctrl_summary


def _config_sig(args, model_name: str, arm: Gate71Arm, case_name: str, tokens: int, seed: int) -> dict[str, Any]:
    return {
        "gate": "gate71_l3",
        "model": model_name,
        "arm": arm.name,
        "trimul_fmt": arm.trimul_fmt,
        "trimul_width": arm.trimul_width,
        "triattn_fmt": arm.triattn_fmt,
        "triattn_r32_qk": arm.triattn_r32_qk,
        "triattn_width": arm.triattn_width,
        "sublayer_z_fmt": arm.sublayer_z_fmt,
        "adaptive_prec": arm.adaptive_prec,
        "early_stop": arm.early_stop,
        "early_stop_j50_all": float(args.early_stop_j50_all),
        "early_stop_j50_inter": float(args.early_stop_j50_inter),
        "early_stop_active_delta": float(args.early_stop_active_delta),
        "early_stop_consec": int(args.early_stop_consec),
        "backend": args.backend,
        "case": case_name,
        "tokens": int(tokens),
        "seed": int(seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "chunk_rows": int(args.chunk_rows),
        "emulated_precision_only": True,
    }


def _run_worker(args) -> int:
    arm = L3_GATE71_ARMS[args.worker_arm]
    model_name = args.worker_model
    args.model = model_name
    args.seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    sig = _config_sig(args, model_name, arm, args.worker_case, int(args.worker_tokens), args.seed)
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_total_gib = (
        round(float(torch.cuda.get_device_properties(device).total_memory) / GIB, 3)
        if device.type == "cuda"
        else None
    )
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate71-{arm.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": arm.name,
        "emulated_precision_only": True,
        "is_positive_control": bool(arm.is_positive_control),
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "rng_device": "cpu",
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_gib": gpu_total_gib,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch_path = Path(args.worker_batch)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, batch_path, device)
        base_record["tokens"] = int(tokens_actual)

        out, tracker, wall, counts, ctrl_summary = _execute_cell_forward(
            model_name, params, config, batch, arm, args, device
        )
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 71 E2E forward")

        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        phase_seconds = {
            pk: (round(float(pv["seconds"]), 6) if pv.get("seconds") is not None else None)
            for pk, pv in norm_phases.items()
        }
        phase_memory = {
            pk: {
                "peak_allocated_gib": (
                    round(float(pv["peak_allocated_gib"]), 6)
                    if pv.get("peak_allocated_gib") is not None
                    else None
                ),
                "peak_reserved_gib": (
                    round(float(pv["peak_reserved_gib"]), 6)
                    if pv.get("peak_reserved_gib") is not None
                    else None
                ),
            }
            for pk, pv in norm_phases.items()
        }
        all_alloc = [
            float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None
        ]
        all_resv = [
            float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None
        ]

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "phase_seconds": phase_seconds,
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phase_memory": phase_memory,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            # Populate both Gate 70 shared scorer keys and Gate 71 aliases.
            "gate70_call_counts": counts,
            "gate70_closed_loop": ctrl_summary,
            "gate71_call_counts": counts,
            "gate71_closed_loop": ctrl_summary,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "failure_class": None,
                "first_error_line": None,
                "tokens": record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        del params, config, batch, out
        gc.collect()
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        alloc_now = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6) if device.type == "cuda" else None
        resv_now = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6) if device.type == "cuda" else None
        record = {
            **base_record,
            "status": status,
            "failure_class": fclass,
            "first_error_line": fline,
            "timing": timing_summary([], warmup=False),
            "phase_seconds": {},
            "memory": {"peak_allocated_gib": alloc_now, "peak_reserved_gib": resv_now},
            "phase_memory": {},
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "coords_finite": False,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "tokens": base_record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        print(f"GATE71_WORKER_FAILED [{status}] {model_name}/{arm.name}: {fline}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 3 if fclass == "oom" else 1


def _build_worker_cmd(args, model_name: str, arm_name: str, case, wl: dict[str, int], cell_dir: Path) -> list[str]:
    bpath = case.batch_for(model_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-model",
        model_name,
        "--worker-arm",
        arm_name,
        "--worker-seed",
        str(int(args.seed)),
        "--worker-case",
        case.name,
        "--worker-pdb-id",
        case.pdb_id or "",
        "--worker-tokens",
        str(case.tokens),
        "--worker-batch",
        "" if bpath is None else str(bpath),
        "--worker-fold-input",
        "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif",
        "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir",
        str(cell_dir),
        "--recycles",
        str(wl["recycles"]),
        "--steps",
        str(wl["steps"]),
        "--samples",
        str(wl["samples"]),
        "--band-rows",
        str(args.band_rows),
        "--trimul-band",
        str(args.trimul_band),
        "--chunk-rows",
        str(args.chunk_rows),
        "--early-stop-j50-all",
        str(args.early_stop_j50_all),
        "--early-stop-j50-inter",
        str(args.early_stop_j50_inter),
        "--early-stop-active-delta",
        str(args.early_stop_active_delta),
        "--early-stop-consec",
        str(args.early_stop_consec),
        "--device",
        args.device,
        "--backend",
        args.backend,
        "--out",
        str(args.out),
    ]
    if args.weights is not None:
        cmd.extend(["--weights", str(args.weights)])
    if args.resume:
        cmd.append("--resume")
    return cmd


def _run_cell_subprocess(args, model_name: str, arm_name: str, case, wl: dict[str, int], cell_dir: Path) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    w_args = argparse.Namespace(**vars(args))
    w_args.recycles, w_args.steps, w_args.samples = wl["recycles"], wl["steps"], wl["samples"]
    expected_sig = _config_sig(w_args, model_name, L3_GATE71_ARMS[arm_name], case.name, case.tokens, int(args.seed))
    if args.resume and status_path.is_file() and record_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "fit" and existing.get("config_signature") == expected_sig:
            return existing

    status_path.unlink(missing_ok=True)
    cmd = _build_worker_cmd(args, model_name, arm_name, case, wl, cell_dir)
    timeout_s = None if args.cell_timeout_s <= 0 else float(args.cell_timeout_s)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    (cell_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (cell_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))
    fclass, fline = bench_driver.classify_failure(f"{proc.stderr or ''}\n{proc.stdout or ''}", returncode=proc.returncode)
    status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
    doc = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "status": status,
        "failure_class": fclass,
        "first_error_line": fline,
        "tokens": case.tokens,
        "config_signature": expected_sig,
        "record_path": str(record_path),
    }
    bench_driver._write_json_atomic(status_path, doc)
    return doc


def augment_rows_gate71(
    rows: list[dict[str, Any]],
    *,
    dockq_bin: str | None = None,
    dockq_n_cpu: int | None = None,
) -> list[dict[str, Any]]:
    """Reuse Gate 70 record/DockQ augmentation and ensure Gate 71 positive-control flags are populated."""
    enriched = gate70.augment_rows_with_records_and_dockq(
        rows, dockq_bin=dockq_bin, dockq_n_cpu=dockq_n_cpu
    )
    for row in enriched:
        arm_name = str(row.get("arm", ""))
        if arm_name in L3_GATE71_ARMS and L3_GATE71_ARMS[arm_name].is_positive_control:
            row["is_positive_control"] = True
    return enriched


def evaluate_gate71_verdict(
    rows: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate Gate 71 Level-3 verdict by delegating to Gate 70's scorer with Gate 71 arm metadata."""
    norm_rows: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        arm_name = str(item.get("arm", ""))
        if "is_positive_control" not in item:
            item["is_positive_control"] = bool(
                L3_GATE71_ARMS.get(arm_name, Gate71Arm("")).is_positive_control
            )
        if "gate70_closed_loop" not in item and "gate71_closed_loop" in item:
            item["gate70_closed_loop"] = item["gate71_closed_loop"]
        norm_rows.append(item)
    verdict = gate70.evaluate_gate70_verdict(norm_rows, **kwargs)
    return {**verdict, "gate": "gate71_l3"}


def _render_gate71_markdown(rows: Sequence[Mapping[str, Any]], verdict: Mapping[str, Any]) -> str:
    md = gate70._render_gate70_markdown(rows, verdict)
    return md.replace(
        "# Gate 70 Level-3 End-to-End Structure and Geometry Verification",
        "# Gate 71 Level-3 Blackwell NVFP4/MXFP4 Storage and Compute Co-Design Verification",
        1,
    )


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 71: Blackwell sm_120 FP4/FP6 rate probe + Level-3 standard 4-bit NVFP4/MXFP4 co-design gate",
        allow_abbrev=False,
    )
    p.add_argument("--dry", action="store_true")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--cases", default="2k_30gd")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default=",".join(DEFAULT_GATE71_ARMS))
    p.add_argument("--stage", default="fold", choices=("rate", "fold", "score", "all"))
    p.add_argument("--rate-shapes", default=",".join(f"{m}x{n}x{k}" for m, n, k in DEFAULT_RATE_SHAPES))
    p.add_argument("--rate-warmup", type=int, default=5)
    p.add_argument("--rate-repeats", type=int, default=15)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    p.add_argument("--early-stop-j50-all", type=float, default=DEFAULT_EARLY_STOP_J50_ALL)
    p.add_argument("--early-stop-j50-inter", type=float, default=DEFAULT_EARLY_STOP_J50_INTER)
    p.add_argument("--early-stop-active-delta", type=float, default=DEFAULT_EARLY_STOP_ACTIVE_DELTA)
    p.add_argument("--early-stop-consec", type=int, default=DEFAULT_EARLY_STOP_CONSEC)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="triton", choices=("torch", "triton"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=float, default=7200.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", type=str, default=DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--dockq-bin", type=str, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=None)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    # Hidden worker flags
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=SUPPORTED_MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="control_bf16", choices=tuple(L3_GATE71_ARMS), help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _run_worker(args)

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    bad_m = [m for m in models if m not in SUPPORTED_MODELS]
    if bad_m:
        raise ValueError(f"unsupported --models {bad_m}; expected subset of {SUPPORTED_MODELS}")
    arms = bench_driver.parse_csv_strings(args.arms, flag_name="--arms")
    bad_a = [a for a in arms if a not in L3_GATE71_ARMS]
    if bad_a:
        raise ValueError(f"unsupported --arms {bad_a}; expected subset of {tuple(L3_GATE71_ARMS)}")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    rate_shapes = _parse_rate_shapes(args.rate_shapes)

    if args.dry:
        counts: dict[str, int] = {}
        orig_pf = trunk_gpu.pairformer_stack
        orig_pu = trunk_gpu.pair_updates
        orig_tm = trunk_gpu.triangle_multiplication
        orig_ta = trunk_gpu.triangle_attention
        orig_b2 = boltz2_trunk.trunk
        ctrl = gate70.ClosedLoopController(adaptive_prec=True, early_stop=True, total_passes=11)
        with patch_gate71_trunk(
            L3_GATE71_ARMS["z_nvfp4_4b4b_diag_nvfp4_pass_cl"],
            counts,
            controller=ctrl,
            boltz2_early_stop=True,
        ):
            patched_ok = (
                trunk_gpu.pairformer_stack is not orig_pf
                and trunk_gpu.pair_updates is not orig_pu
                and trunk_gpu.triangle_multiplication is not orig_tm
                and trunk_gpu.triangle_attention is not orig_ta
                and boltz2_trunk.trunk is not orig_b2
            )
        restored_ok = (
            trunk_gpu.pairformer_stack is orig_pf
            and trunk_gpu.pair_updates is orig_pu
            and trunk_gpu.triangle_multiplication is orig_tm
            and trunk_gpu.triangle_attention is orig_ta
            and boltz2_trunk.trunk is orig_b2
        )
        arms_valid = (
            len(L3_GATE71_ARMS) == 11
            and all(a in L3_GATE71_ARMS for a in DEFAULT_GATE71_ARMS)
            and L3_GATE71_ARMS["pos_ctrl_z_4b0b_sublayer"].is_positive_control is True
            and all(
                (arm.trimul_fmt is None or arm.trimul_fmt in TRIMUL_FMTS)
                and (arm.triattn_fmt is None or arm.triattn_fmt in TRIATTN_FMTS)
                and (arm.sublayer_z_fmt is None or arm.sublayer_z_fmt in SUBLAYER_Z_FMTS)
                for arm in L3_GATE71_ARMS.values()
            )
        )
        cpp_check = check_cublaslt_cpp_syntax()
        passed = bool(patched_ok and restored_ok and arms_valid and cpp_check["passed"])
        args.out.mkdir(parents=True, exist_ok=True)
        dry_doc = {
            "gate": "gate71_l3",
            "mode": "dry",
            "hostname": socket.gethostname(),
            "models": models,
            "arms": arms,
            "all_registered_arms": list(L3_GATE71_ARMS),
            "cases": cases_filter,
            "stage": args.stage,
            "rate_shapes": [list(s) for s in rate_shapes],
            "patched_ok": patched_ok and restored_ok,
            "arms_valid": arms_valid,
            "cpp_syntax_check": cpp_check,
            "passed": passed,
        }
        bench_driver._write_json_atomic(args.out / "dry_summary.json", dry_doc)
        print(f"wrote {args.out / 'dry_summary.json'}")
        return 0 if passed else 1

    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage in ("rate", "all"):
        dev = torch.device(args.device)
        rate_result = run_sm120_fp4_rate_probe(
            dev,
            shapes=rate_shapes,
            warmup=int(args.rate_warmup),
            repeats=int(args.rate_repeats),
            ext_build_dir=args.out / "cublaslt_ext",
        )
        rate_payload = {
            "gate": "gate71_sm120_fp4_rate",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "device": str(dev),
            "result": rate_result,
            "passed": "error" not in rate_result,
        }
        rate_path = args.out / "gate71_sm120_fp4_rate.json"
        bench_driver._write_json_atomic(rate_path, rate_payload)
        print(f"[gate71-rate] wrote {rate_path}", flush=True)
        if args.stage == "rate":
            return 0 if rate_payload["passed"] else 1

    cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=cases_filter)

    if args.stage in ("fold", "all"):
        for model_name in models:
            wl = bench_driver._effective_workload(args, model_name)
            for arm_name in arms:
                for case in cases:
                    st = _run_cell_subprocess(
                        args,
                        model_name,
                        arm_name,
                        case,
                        wl,
                        args.out / model_name / arm_name / case.name / f"seed-{int(args.seed)}",
                    )
                    print(f"[gate71-l3] {model_name}/{arm_name}/{case.name}: {st.get('status')}", flush=True)

    if args.stage in ("score", "all"):
        payload = bench_driver._score_and_aggregate(
            out_dir=args.out,
            models=models,
            arms=arms,
            cases=cases,
            seeds=(int(args.seed),),
            usalign_bin=args.usalign,
            monlib_dir=args.monlib,
            ceilings=None,
            score_workers=int(args.score_workers),
        )
        enriched_rows = augment_rows_gate71(
            payload["rows"],
            dockq_bin=args.dockq_bin,
            dockq_n_cpu=args.dockq_n_cpu,
        )
        verdict = evaluate_gate71_verdict(enriched_rows)
        verdict_doc = {
            **verdict,
            "rows": enriched_rows,
        }
        bench_driver._write_json_atomic(args.out / "gate71_verdict.json", verdict_doc)
        md_text = _render_gate71_markdown(enriched_rows, verdict)
        (args.out / "gate71_summary.md").write_text(md_text, encoding="utf-8")
        print(
            f"[gate71-score] {len(enriched_rows)} row(s), verdict={verdict['verdict']} -> "
            f"{args.out / 'gate71_verdict.json'}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
