"""Gate 96: True Unified Level-4 E2E Benchmark (P1 Split-Precision Memory + P2 Bias-LSE Multipole + P3 Shared GPU hi->LSE).

Runs strictly outside ``src/`` and combines ALL THREE pillars simultaneously in one live end-to-end fold
on both AlphaFold 3 and Boltz-2 (zero dense ``Z`` in VRAM, zero dense ``L`` in VRAM, zero ``[H, N, N]``
dequant scratch buffer):

  1. **P1 (Split-Precision Pair Memory — shipping ``ResFoldConfig``):**
     - Trunk ``Z``: ``ResidualPairStream(fmt="mxfp8_i4lo", read_only_hi_bypass=True)`` keeps ``MXFP8 Z_hi``
       on GPU and streams ``INT4 Z_lo`` bands asynchronously from pinned CPU RAM.
     - Diffusion ``L``: ``PackedLogitCache(fmt="u2max-3d-tiered")`` keeps ``85% UINT2 + 15% INT4`` heads
       + ``O(N)`` GPU ``INT4 LocalBandResidual`` on GPU and streams ``<= 12 A`` 3D ``INT4`` residual tiles
       from pinned CPU RAM only below ``t_hat <= 16 A``.
  2. **P3 (Shared GPU ``hi -> LSE``):**
     - Trunk: reuses the exact ``bias`` projected from GPU ``MXFP8 Z_hi`` (zero PCIe) to build ``LSE_B``
       and shared routing once per layer.
     - Diffusion: computes ``LSE_L [1, H, N, N/16]`` directly from packed GPU ``PackedTieredBias`` /
       ``PackedU2MaxBias`` + ``LocalBandResidual`` via fused Triton ``_packed_block_lse_fwd`` (zero dense
       ``[H, N, N]`` tensor ever materialized), and reuses ``PackedLogitSession``'s exact ``slot_map >= 0``
       3D contact tiles at low noise (zero duplicate ``cdist``).
  3. **P2 (Fast Fused Bias-LSE Multipole Attention):**
     - Trunk: hooks ``src.runtime.pair_stream.triangle_attention`` to run ``fast_multipole_flash_attention``
       over ``ResidualPairStream`` bands while preserving chained ``after_band`` callbacks.
     - Diffusion: hooks ``packed_bias_attention`` with fused register-unpack Triton kernel
       ``_fast_multipole_packed_bias_fwd`` decoding ``UINT2`` / ``INT4`` + ``LocalBandResidual`` +
       ``SparseResidualTiles`` on fine ``32x16`` tiles and merging ``LSE_L`` cold super-tokens in one
       online softmax pass.

Supports ``--stage check`` (CPU/GPU exact parity against dense unpack + reference multipole),
``--stage microbench`` (paired packed-bias dense vs. packed-bias multipole GPU timing), and
``--stage l4_pair`` (isolated paired E2E ``ctrl_bf16`` vs. ``unified_p1_p2_p3`` timing, peak VRAM,
PCIe telemetry, and predicted structures for L3 scoring).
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
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

try:
    import triton  # noqa: E402
    import triton.language as tl  # noqa: E402
except ImportError:  # macOS / CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.accuracy import gate94_multipole_attention_l3_gate as gate94  # noqa: E402
from benchmarks.accuracy import gate95_fast_multipole_gate as gate95  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import packed_bias_attention as pba_mod  # noqa: E402
from src.kernels.constants import PACKED_BIAS_TILE  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.packed_bias_attention import (  # noqa: E402
    PackedBlockBias,
    PackedInt4Bias,
    PackedTieredBias,
    PackedU2MaxBias,
    SparseResidualTiles,
    _unwrap_packed_bias,
    unpack_int4_bias,
    unpack_tiered_bias,
    unpack_u2max_bias,
)
from src.models.af3 import model as af3_model  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime import packed_logits as packed_logits_mod  # noqa: E402
from src.runtime import pair_stream as stream_ops  # noqa: E402
from src.runtime.constants import GIB  # noqa: E402
from src.runtime.packed_logits import PackedLogitCache, PackedLogitWriter  # noqa: E402
from src.runtime.resfold import ResFoldConfig  # noqa: E402
from src.stacks import host as host_stacks  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "microbench", "l4_pair", "l3_unified", "score")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
LOG2_E: float = 1.4426950408889634


@dataclass(frozen=True)
class Gate96Config:
    """Unified P1 + P2 + P3 configuration for Gate 96."""

    name: str
    residual_pair_format: str = "mxfp8_i4lo"
    packed_cache: str = "u2max-3d-tiered"
    tier_int4_frac: float = 0.15
    tier_u2_3d_frac: float = 0.15
    triattn_q_blk: int = 64
    triattn_k_blk: int = 32
    triattn_fine_frac: float = 0.15
    triattn_min_fine_blocks: int = 0
    triattn_anchor_w: int = 16
    diff_q_blk: int = 32
    diff_k_blk: int = 16
    diff_static_frac: float = 0.15
    diff_min_fine_blocks: int = 0
    diff_local_band_tiles: int = 1
    diff_r_cut: float = 12.0
    diff_sigma_cut: float = 16.0
    diff_dtype: str = "bf16"  # "bf16" | "fp32"
    lse_dtype: str = "bf16"  # "bf16" | "fp32"
    enable_triattn_multipole: bool = True
    enable_diff_multipole: bool = True


GATE96_PRESETS: dict[str, Gate96Config] = {
    "unified_15_12_bf16": Gate96Config(
        "unified_15_12_bf16",
        triattn_fine_frac=0.15,
        diff_static_frac=0.12,
        diff_dtype="bf16",
    ),
    "unified_15_20_bf16": Gate96Config(
        "unified_15_20_bf16",
        triattn_fine_frac=0.15,
        diff_static_frac=0.20,
        diff_dtype="bf16",
    ),
    "unified_20_20_bf16": Gate96Config(
        "unified_20_20_bf16",
        triattn_fine_frac=0.20,
        diff_static_frac=0.20,
        diff_dtype="bf16",
    ),
    "unified_q32_15_20_bf16": Gate96Config(
        "unified_q32_15_20_bf16",
        triattn_q_blk=32,
        triattn_k_blk=32,
        triattn_fine_frac=0.15,
        diff_static_frac=0.20,
        diff_dtype="bf16",
    ),
    "unified_20_20_fp32": Gate96Config(
        "unified_20_20_fp32",
        triattn_fine_frac=0.20,
        diff_static_frac=0.20,
        diff_dtype="fp32",
    ),
    "unified_20_20_full3d_bf16": Gate96Config(
        "unified_20_20_full3d_bf16",
        packed_cache="u2max-3d-tiered",
        tier_int4_frac=0.15,
        tier_u2_3d_frac=0.85,
        triattn_fine_frac=0.20,
        diff_static_frac=0.20,
        diff_dtype="bf16",
        lse_dtype="fp32",
    ),
    "diag_tri_only_full3d_bf16": Gate96Config(
        "diag_tri_only_full3d_bf16",
        packed_cache="u2max-3d-tiered",
        tier_int4_frac=0.15,
        tier_u2_3d_frac=0.85,
        triattn_fine_frac=0.20,
        diff_static_frac=0.20,
        diff_dtype="bf16",
        lse_dtype="fp32",
        enable_triattn_multipole=True,
        enable_diff_multipole=False,
    ),
    "diag_diff_only_full3d_bf16": Gate96Config(
        "diag_diff_only_full3d_bf16",
        packed_cache="u2max-3d-tiered",
        tier_int4_frac=0.15,
        tier_u2_3d_frac=0.85,
        triattn_fine_frac=0.20,
        diff_static_frac=0.20,
        diff_dtype="bf16",
        lse_dtype="fp32",
        enable_triattn_multipole=False,
        enable_diff_multipole=True,
    ),
    "unified_mink24_full3d_bf16": Gate96Config(
        "unified_mink24_full3d_bf16",
        packed_cache="u2max-3d-tiered",
        tier_int4_frac=0.15,
        tier_u2_3d_frac=0.85,
        triattn_q_blk=32,
        triattn_k_blk=32,
        triattn_fine_frac=0.20,
        triattn_min_fine_blocks=24,
        diff_static_frac=0.20,
        diff_min_fine_blocks=48,
        diff_dtype="bf16",
        lse_dtype="fp32",
    ),
    "unified_mink24_full3d_fp32": Gate96Config(
        "unified_mink24_full3d_fp32",
        packed_cache="u2max-3d-tiered",
        tier_int4_frac=0.15,
        tier_u2_3d_frac=0.85,
        triattn_q_blk=32,
        triattn_k_blk=32,
        triattn_fine_frac=0.20,
        triattn_min_fine_blocks=24,
        diff_static_frac=0.20,
        diff_min_fine_blocks=48,
        diff_dtype="fp32",
        lse_dtype="fp32",
    ),
}


# ------------------------------------------------------------------ Packed Bias Descriptor


@dataclass(frozen=True)
class _PackedBiasView:
    """Normalized tensor pointers and flags for Triton packed-bias kernels."""

    base_mode: int  # 0=u2_only, 1=int4_only, 2=tiered
    num_heads: int
    n: int
    nt: int
    u2_codes: torch.Tensor
    u2_hi: torch.Tensor
    u2_step: torch.Tensor
    i4_codes: torch.Tensor
    i4_scale: torch.Tensor
    head_tier: torch.Tensor
    head_slot: torch.Tensor
    has_local_res: bool
    local_band: int
    local_all_heads: bool
    loc_codes: torch.Tensor
    loc_scales: torch.Tensor
    has_res: bool
    has_head_res_map: bool
    res_codes: torch.Tensor
    res_scales: torch.Tensor
    slot_map: torch.Tensor
    head_res_slot: torch.Tensor


def _build_packed_view(
    base: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias,
    sparse_res: SparseResidualTiles | None,
) -> _PackedBiasView:
    if isinstance(base, PackedU2MaxBias):
        dev = base.codes.device
        base_mode = 0
        h, n = base.num_heads, base.n
        u2_codes, u2_hi, u2_step = base.codes, base.hi, base.step
        i4_codes = torch.empty((1, 1, 1), dtype=torch.uint8, device=dev)
        i4_scale = torch.empty((1, 1, 1), dtype=torch.float16, device=dev)
        head_tier = torch.empty((1,), dtype=torch.uint8, device=dev)
        head_slot = torch.empty((1,), dtype=torch.int32, device=dev)
        loc = base.local_res
        local_all_heads = True
    elif isinstance(base, PackedInt4Bias):
        dev = base.codes.device
        base_mode = 1
        h, n = base.num_heads, base.n
        u2_codes = torch.empty((1, 1, 1), dtype=torch.uint8, device=dev)
        u2_hi = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=dev)
        u2_step = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=dev)
        i4_codes, i4_scale = base.codes, base.scale
        head_tier = torch.empty((1,), dtype=torch.uint8, device=dev)
        head_slot = torch.empty((1,), dtype=torch.int32, device=dev)
        loc = base.local_res
        local_all_heads = True
    elif isinstance(base, PackedTieredBias):
        dev = base.head_tier.device
        base_mode = 2
        h, n = base.num_heads, base.n
        if base.u2_base is not None:
            u2_codes, u2_hi, u2_step = base.u2_base.codes, base.u2_base.hi, base.u2_base.step
        else:
            u2_codes = torch.empty((1, 1, 1), dtype=torch.uint8, device=dev)
            u2_hi = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=dev)
            u2_step = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=dev)
        if base.int4_base is not None:
            i4_codes, i4_scale = base.int4_base.codes, base.int4_base.scale
        else:
            i4_codes = torch.empty((1, 1, 1), dtype=torch.uint8, device=dev)
            i4_scale = torch.empty((1, 1, 1), dtype=torch.float16, device=dev)
        head_tier, head_slot = base.head_tier, base.head_slot
        if base.local_res is not None:
            loc = base.local_res
            local_all_heads = True
        elif base.u2_base is not None and base.u2_base.local_res is not None:
            loc = base.u2_base.local_res
            local_all_heads = False
        else:
            loc = None
            local_all_heads = False
    else:
        raise TypeError(f"unsupported packed bias base {type(base).__name__}")

    nt = math.ceil(n / PACKED_BIAS_TILE)
    if loc is not None:
        has_local_res = True
        local_band = int(loc.band_tiles)
        loc_codes, loc_scales = loc.codes, loc.scales
    else:
        has_local_res = False
        local_band = 0
        loc_codes = torch.empty((1, 1, 1, 1, 1), dtype=torch.uint8, device=dev)
        loc_scales = torch.empty((1, 1, 1, 1), dtype=torch.float16, device=dev)

    if sparse_res is not None and sparse_res.k_active > 0:
        has_res = True
        res_codes, res_scales, slot_map = sparse_res.codes, sparse_res.scales, sparse_res.slot_map
        if sparse_res.head_to_res_slot is not None:
            has_head_res_map = True
            head_res_slot = sparse_res.head_to_res_slot
        else:
            has_head_res_map = False
            head_res_slot = torch.empty((1,), dtype=torch.int32, device=dev)
    else:
        has_res = False
        has_head_res_map = False
        res_codes = torch.empty((1, 1, 1, 1), dtype=torch.uint8, device=dev)
        res_scales = torch.empty((1, 1, 1), dtype=torch.float16, device=dev)
        slot_map = torch.empty((1, 1), dtype=torch.int32, device=dev)
        head_res_slot = torch.empty((1,), dtype=torch.int32, device=dev)

    return _PackedBiasView(
        base_mode=base_mode,
        num_heads=h,
        n=n,
        nt=nt,
        u2_codes=u2_codes,
        u2_hi=u2_hi,
        u2_step=u2_step,
        i4_codes=i4_codes,
        i4_scale=i4_scale,
        head_tier=head_tier,
        head_slot=head_slot,
        has_local_res=has_local_res,
        local_band=local_band,
        local_all_heads=local_all_heads,
        loc_codes=loc_codes,
        loc_scales=loc_scales,
        has_res=has_res,
        has_head_res_map=has_head_res_map,
        res_codes=res_codes,
        res_scales=res_scales,
        slot_map=slot_map,
        head_res_slot=head_res_slot,
    )


# ------------------------------------------------------------------ Fused Triton Packed-Bias Kernels


if triton is not None:

    @triton.jit
    def _unpack_u2_16_nat(
        U2_CODES,
        U2_HI,
        U2_STEP,
        slot_h,
        m_idx,
        offs_q64,
        q_valid,
        su2c_h,
        su2c_q,
        su2s_h,
        su2s_q,
        N,
    ):
        """Unpack one ``[BLOCK_Q, 16]`` ``u2_max (1x32)`` tile into natural-log FP32 bias."""
        start = m_idx << 4
        grp = (start >> 5).to(tl.int64)
        offs_b4 = (start >> 2) + tl.arange(0, 4)
        b4_valid = (offs_b4 << 2) < N
        p = tl.load(
            U2_CODES + slot_h * su2c_h + offs_q64[:, None] * su2c_q + offs_b4.to(tl.int64)[None, :],
            mask=q_valid[:, None] & b4_valid[None, :],
            other=0,
        ).to(tl.int32)
        hi = tl.load(U2_HI + slot_h * su2s_h + offs_q64 * su2s_q + grp, mask=q_valid, other=0.0).to(tl.float32)[:, None]
        st = tl.load(U2_STEP + slot_h * su2s_h + offs_q64 * su2s_q + grp, mask=q_valid, other=0.0).to(tl.float32)[
            :, None
        ]
        b0 = hi - (p & 3).to(tl.float32) * st
        b1 = hi - ((p >> 2) & 3).to(tl.float32) * st
        b2 = hi - ((p >> 4) & 3).to(tl.float32) * st
        b3 = hi - ((p >> 6) & 3).to(tl.float32) * st
        return tl.interleave(tl.interleave(b0, b2), tl.interleave(b1, b3))

    @triton.jit
    def _unpack_i4_16_nat(
        I4_CODES,
        I4_SCALE,
        slot_h,
        m_idx,
        offs_q64,
        q_valid,
        si4c_h,
        si4c_q,
        si4s_h,
        si4s_q,
        N,
    ):
        """Unpack one ``[BLOCK_Q, 16]`` signed symmetric ``INT4 (1x32)`` tile into natural-log FP32 bias."""
        start = m_idx << 4
        grp = (start >> 5).to(tl.int64)
        offs_b8 = (start >> 1) + tl.arange(0, 8)
        b8_valid = (offs_b8 << 1) < N
        p = tl.load(
            I4_CODES + slot_h * si4c_h + offs_q64[:, None] * si4c_q + offs_b8.to(tl.int64)[None, :],
            mask=q_valid[:, None] & b8_valid[None, :],
            other=0,
        ).to(tl.int32)
        sc = tl.load(I4_SCALE + slot_h * si4s_h + offs_q64 * si4s_q + grp, mask=q_valid, other=0.0).to(tl.float32)[
            :, None
        ]
        b0 = ((p & 15).to(tl.float32) - 7.0) * sc
        b1 = (((p >> 4) & 15).to(tl.float32) - 7.0) * sc
        return tl.interleave(b0, b1)

    @triton.jit
    def _add_local_res_16_nat(
        b_nat,
        LOC_CODES,
        LOC_SCALES,
        loc_h,
        m_idx,
        offs_q,
        q_valid,
        slc_h,
        slc_t,
        slc_d,
        sls_h,
        sls_t,
        sls_d,
        LOCAL_BAND: tl.constexpr,
    ):
        """Add GPU-resident ``O(N)`` ``16x16`` INT4 ``LocalBandResidual`` onto ``b_nat [BLOCK_Q, 16]``."""
        tq = offs_q >> 4
        diff = m_idx - tq + LOCAL_BAND
        in_band = (diff >= 0) & (diff < (2 * LOCAL_BAND + 1)) & q_valid
        safe_tq = tl.where(in_band, tq, 0).to(tl.int64)
        safe_diff = tl.where(in_band, diff, 0).to(tl.int64)
        rq64 = (offs_q & 15).to(tl.int64)
        rb8 = tl.arange(0, 8).to(tl.int64)
        rp = tl.load(
            LOC_CODES
            + loc_h * slc_h
            + safe_tq[:, None] * slc_t
            + safe_diff[:, None] * slc_d
            + rq64[:, None] * 8
            + rb8[None, :],
            mask=in_band[:, None],
            other=0,
        ).to(tl.int32)
        rsc = tl.load(
            LOC_SCALES + loc_h * sls_h + safe_tq * sls_t + safe_diff * sls_d + rq64,
            mask=in_band,
            other=0.0,
        ).to(tl.float32)
        rsc = tl.where(in_band, rsc, 0.0)[:, None]
        r0 = ((rp & 15).to(tl.float32) - 7.0) * rsc
        r1 = (((rp >> 4) & 15).to(tl.float32) - 7.0) * rsc
        return b_nat + tl.interleave(r0, r1)

    @triton.jit
    def _decode_packed_tile_16_nat(
        U2_CODES,
        U2_HI,
        U2_STEP,
        I4_CODES,
        I4_SCALE,
        LOC_CODES,
        LOC_SCALES,
        RES_CODES,
        RES_SCALES,
        SLOT_MAP,
        slot_h,
        loc_h,
        res_h,
        use_int4,
        pid_q,
        m_idx,
        offs_q,
        offs_q64,
        q_valid,
        su2c_h,
        su2c_q,
        su2s_h,
        su2s_q,
        si4c_h,
        si4c_q,
        si4s_h,
        si4s_q,
        slc_h,
        slc_t,
        slc_d,
        sls_h,
        sls_t,
        sls_d,
        srs_s,
        srs_h,
        srsc_s,
        srsc_h,
        N,
        NT,
        BLOCK_Q: tl.constexpr,
        BASE_MODE: tl.constexpr,
        HAS_LOCAL_RES: tl.constexpr,
        LOCAL_BAND: tl.constexpr,
        LOCAL_ALL_HEADS: tl.constexpr,
        HAS_RES: tl.constexpr,
    ):
        """Decode exact ``[BLOCK_Q, 16]`` natural-log bias from packed GPU base + local + sparse INT4 residuals."""
        if BASE_MODE == 0:
            b_nat = _unpack_u2_16_nat(
                U2_CODES, U2_HI, U2_STEP, slot_h, m_idx, offs_q64, q_valid, su2c_h, su2c_q, su2s_h, su2s_q, N
            )
        elif BASE_MODE == 1:
            b_nat = _unpack_i4_16_nat(
                I4_CODES, I4_SCALE, slot_h, m_idx, offs_q64, q_valid, si4c_h, si4c_q, si4s_h, si4s_q, N
            )
        else:
            if use_int4:
                b_nat = _unpack_i4_16_nat(
                    I4_CODES, I4_SCALE, slot_h, m_idx, offs_q64, q_valid, si4c_h, si4c_q, si4s_h, si4s_q, N
                )
            else:
                b_nat = _unpack_u2_16_nat(
                    U2_CODES, U2_HI, U2_STEP, slot_h, m_idx, offs_q64, q_valid, su2c_h, su2c_q, su2s_h, su2s_q, N
                )

        if HAS_LOCAL_RES:
            tq_lo = pid_q * (BLOCK_Q // 16)
            tq_hi = tq_lo + (BLOCK_Q // 16) - 1
            if (m_idx >= (tq_lo - LOCAL_BAND)) & (m_idx <= (tq_hi + LOCAL_BAND)):
                if LOCAL_ALL_HEADS:
                    b_nat = _add_local_res_16_nat(
                        b_nat, LOC_CODES, LOC_SCALES, loc_h, m_idx, offs_q, q_valid,
                        slc_h, slc_t, slc_d, sls_h, sls_t, sls_d, LOCAL_BAND,
                    )
                elif not use_int4:
                    b_nat = _add_local_res_16_nat(
                        b_nat, LOC_CODES, LOC_SCALES, loc_h, m_idx, offs_q, q_valid,
                        slc_h, slc_t, slc_d, sls_h, sls_t, sls_d, LOCAL_BAND,
                    )

        if HAS_RES:
            if res_h >= 0:
                tq = offs_q >> 4
                slot = tl.load(SLOT_MAP + tq.to(tl.int64) * NT + m_idx.to(tl.int64), mask=q_valid, other=-1)
                has_slot = (slot >= 0) & q_valid
                if HAS_LOCAL_RES:
                    if LOCAL_ALL_HEADS:
                        diff_s = m_idx - tq
                        has_slot = has_slot & ((diff_s < -LOCAL_BAND) | (diff_s > LOCAL_BAND))
                    elif not use_int4:
                        diff_s = m_idx - tq
                        has_slot = has_slot & ((diff_s < -LOCAL_BAND) | (diff_s > LOCAL_BAND))
                safe_slot = tl.where(has_slot, slot, 0).to(tl.int64)
                rq64 = (offs_q & 15).to(tl.int64)
                rb8 = tl.arange(0, 8).to(tl.int64)
                rp = tl.load(
                    RES_CODES + safe_slot[:, None] * srs_s + res_h * srs_h + rq64[:, None] * 8 + rb8[None, :],
                    mask=has_slot[:, None],
                    other=0,
                ).to(tl.int32)
                rsc = tl.load(
                    RES_SCALES + safe_slot * srsc_s + res_h * srsc_h + rq64,
                    mask=has_slot,
                    other=0.0,
                ).to(tl.float32)
                rsc = tl.where(has_slot, rsc, 0.0)[:, None]
                r0 = ((rp & 15).to(tl.float32) - 7.0) * rsc
                r1 = (((rp >> 4) & 15).to(tl.float32) - 7.0) * rsc
                b_nat = b_nat + tl.interleave(r0, r1)

        return b_nat

    @triton.jit
    def _packed_block_lse_fwd(
        U2_CODES,
        U2_HI,
        U2_STEP,
        I4_CODES,
        I4_SCALE,
        HEAD_TIER,
        HEAD_SLOT,
        LOC_CODES,
        LOC_SCALES,
        VALID_K,
        OUT,
        su2c_h,
        su2c_q,
        su2s_h,
        su2s_q,
        si4c_h,
        si4c_q,
        si4s_h,
        si4s_q,
        slc_h,
        slc_t,
        slc_d,
        sls_h,
        sls_t,
        sls_d,
        svk,
        soh,
        soq,
        som,
        N,
        NT,
        BASE_MODE: tl.constexpr,
        HAS_LOCAL_RES: tl.constexpr,
        LOCAL_BAND: tl.constexpr,
        LOCAL_ALL_HEADS: tl.constexpr,
        HAS_VALID_K: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        """Compute exact masked ``LSE_L [H, N, NT]`` directly from packed GPU bias (zero dense ``[H, N, N]``)."""
        pid_q = tl.program_id(0)
        m_idx = tl.program_id(1)
        h = tl.program_id(2).to(tl.int64)

        if BASE_MODE == 2:
            tier_h = tl.load(HEAD_TIER + h).to(tl.int32)
            slot_h = tl.load(HEAD_SLOT + h).to(tl.int64)
            use_int4 = tier_h == 2
        else:
            slot_h = h
            use_int4 = False
        loc_h = h if LOCAL_ALL_HEADS else slot_h

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_q64 = offs_q.to(tl.int64)
        q_valid = offs_q < N
        offs_k = m_idx * 16 + tl.arange(0, 16)
        k_valid = offs_k < N
        if HAS_VALID_K:
            vk = tl.load(VALID_K + offs_k.to(tl.int64) * svk, mask=k_valid, other=0) != 0
            k_valid = k_valid & vk

        b_nat = _decode_packed_tile_16_nat(
            U2_CODES, U2_HI, U2_STEP, I4_CODES, I4_SCALE, LOC_CODES, LOC_SCALES,
            U2_CODES, U2_HI, HEAD_SLOT,  # unused sparse pointers
            slot_h, loc_h, tl.cast(-1, tl.int64), use_int4,
            pid_q, m_idx, offs_q, offs_q64, q_valid,
            su2c_h, su2c_q, su2s_h, su2s_q,
            si4c_h, si4c_q, si4s_h, si4s_q,
            slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
            0, 0, 0, 0,
            N, NT,
            BLOCK_Q=BLOCK_Q,
            BASE_MODE=BASE_MODE,
            HAS_LOCAL_RES=HAS_LOCAL_RES,
            LOCAL_BAND=LOCAL_BAND,
            LOCAL_ALL_HEADS=LOCAL_ALL_HEADS,
            HAS_RES=False,
        )
        b_nat = tl.where(k_valid[None, :], b_nat, float("-inf"))
        b_max = tl.max(b_nat, axis=1)
        has_any = b_max > float("-1e30")
        b_safe = tl.where(has_any, b_max, 0.0)
        s_exp = tl.sum(tl.where(k_valid[None, :], tl.exp(b_nat - b_safe[:, None]), 0.0), axis=1)
        lse = tl.where(has_any & (s_exp > 0.0), b_safe + tl.log(tl.maximum(s_exp, 1e-38)), float("-inf"))
        tl.store(OUT + h * soh + offs_q64 * soq + m_idx.to(tl.int64) * som, lse, mask=q_valid)

    @triton.jit
    def _fast_multipole_packed_bias_fwd(
        Q,
        K,
        V,
        U2_CODES,
        U2_HI,
        U2_STEP,
        I4_CODES,
        I4_SCALE,
        HEAD_TIER,
        HEAD_SLOT,
        LOC_CODES,
        LOC_SCALES,
        RES_CODES,
        RES_SCALES,
        SLOT_MAP,
        HEAD_RES_SLOT,
        K_BAR,
        V_BAR,
        LSE_L,
        FINE_IDX,
        FINE_CNT,
        COLD_MASK,
        KEY_MASK,
        OUT,
        sqb,
        sqh,
        sqq,
        sqd,
        skb,
        skh,
        skk,
        skd,
        svb,
        svh,
        svk,
        svd,
        su2c_h,
        su2c_q,
        su2s_h,
        su2s_q,
        si4c_h,
        si4c_q,
        si4s_h,
        si4s_q,
        slc_h,
        slc_t,
        slc_d,
        sls_h,
        sls_t,
        sls_d,
        srs_s,
        srs_h,
        srsc_s,
        srsc_h,
        skbb,
        skbh,
        skbm,
        skbd,
        svbb,
        svbh,
        svbm,
        svbd,
        slb,
        slh,
        slq,
        slm,
        sfib,
        sfih,
        sfiq,
        sfik,
        sfcb,
        sfch,
        sfcq,
        scmb,
        scmh,
        scmq,
        scmm,
        smb,
        smk,
        sob,
        soh,
        soq,
        sod,
        scale_log2,
        B,
        H,
        N,
        NT,
        M_CNT,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BASE_MODE: tl.constexpr,
        HAS_LOCAL_RES: tl.constexpr,
        LOCAL_BAND: tl.constexpr,
        LOCAL_ALL_HEADS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_HEAD_RES_MAP: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        """Fused register-unpack packed-bias Bias-LSE Multipole FlashAttention (zero ``[H, N, N]`` buffer)."""
        pid_q = tl.program_id(0)
        bh = tl.program_id(1)
        b_i = bh // H
        h_i = bh % H
        b = b_i.to(tl.int64)
        h = h_i.to(tl.int64)

        if BASE_MODE == 2:
            tier_h = tl.load(HEAD_TIER + h).to(tl.int32)
            slot_h = tl.load(HEAD_SLOT + h).to(tl.int64)
            use_int4 = tier_h == 2
        else:
            slot_h = h
            use_int4 = False
        loc_h = h if LOCAL_ALL_HEADS else slot_h

        if HAS_RES:
            if HAS_HEAD_RES_MAP:
                res_h = tl.load(HEAD_RES_SLOT + h).to(tl.int64)
            else:
                res_h = h
        else:
            res_h = tl.cast(-1, tl.int64)

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_q64 = offs_q.to(tl.int64)
        offs_d = tl.arange(0, D_PAD)
        q_valid = offs_q < N
        d_valid = offs_d < D

        q_tile = tl.load(
            Q + b * sqb + h * sqh + offs_q64[:, None] * sqq + offs_d.to(tl.int64)[None, :] * sqd,
            mask=q_valid[:, None] & d_valid[None, :],
            other=0.0,
        )

        m_i = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
        acc = tl.zeros([BLOCK_Q, D_PAD], dtype=tl.float32)
        n_fine = tl.load(FINE_CNT + b * sfcb + h * sfch + pid_q.to(tl.int64) * sfcq)
        fi_base = FINE_IDX + b * sfib + h * sfih + pid_q.to(tl.int64) * sfiq

        # ---- Loop 1: Exact fine 32x16 tiles with fused register unpack of packed UINT2/INT4 + residuals ----
        for j_idx in range(0, n_fine):
            m_idx = tl.load(fi_base + j_idx.to(tl.int64) * sfik)
            offs_k = m_idx * 16 + tl.arange(0, 16)
            offs_k64 = offs_k.to(tl.int64)
            k_valid = offs_k < N
            if HAS_KEY_MASK:
                km = tl.load(KEY_MASK + b * smb + offs_k64 * smk, mask=k_valid, other=0) != 0
                k_valid = k_valid & km

            k_tile = tl.load(
                K + b * skb + h * skh + offs_k64[:, None] * skk + offs_d.to(tl.int64)[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if ALLOW_TF32:
                qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32, input_precision="ieee")

            b_nat = _decode_packed_tile_16_nat(
                U2_CODES, U2_HI, U2_STEP, I4_CODES, I4_SCALE, LOC_CODES, LOC_SCALES,
                RES_CODES, RES_SCALES, SLOT_MAP,
                slot_h, loc_h, res_h, use_int4,
                pid_q, m_idx, offs_q, offs_q64, q_valid,
                su2c_h, su2c_q, su2s_h, su2s_q,
                si4c_h, si4c_q, si4s_h, si4s_q,
                slc_h, slc_t, slc_d, sls_h, sls_t, sls_d,
                srs_s, srs_h, srsc_s, srsc_h,
                N, NT,
                BLOCK_Q=BLOCK_Q,
                BASE_MODE=BASE_MODE,
                HAS_LOCAL_RES=HAS_LOCAL_RES,
                LOCAL_BAND=LOCAL_BAND,
                LOCAL_ALL_HEADS=LOCAL_ALL_HEADS,
                HAS_RES=HAS_RES,
            )
            s = qk * scale_log2 + b_nat * 1.4426950408889634
            s = tl.where(k_valid[None, :], s, float("-inf"))

            row_max = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, row_max)
            has_any = m_new > float("-1e30")
            m_safe = tl.where(has_any, m_new, 0.0)
            alpha = tl.where(m_i > float("-1e30"), tl.exp2(m_i - m_safe), 0.0)
            p = tl.where(k_valid[None, :] & has_any[:, None], tl.exp2(s - m_safe[:, None]), 0.0)

            v_tile = tl.load(
                V + b * svb + h * svh + offs_k64[:, None] * svk + offs_d.to(tl.int64)[None, :] * svd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if ALLOW_TF32:
                pv = tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
            else:
                pv = tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32, input_precision="ieee")
            acc = acc * alpha[:, None] + pv
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # ---- Loop 2: Cold Bias-LSE super-tokens (zero PCIe, exact mass conservation) ----
        cm_base = COLD_MASK + b * scmb + h * scmh + pid_q.to(tl.int64) * scmq
        for m0 in range(0, M_CNT, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            offs_m64 = offs_m.to(tl.int64)
            m_valid = offs_m < M_CNT
            is_cold = tl.load(cm_base + offs_m64 * scmm, mask=m_valid, other=0) != 0
            c_valid = m_valid & is_cold

            kb_tile = tl.load(
                K_BAR + b * skbb + h * skbh + offs_m64[:, None] * skbm + offs_d.to(tl.int64)[None, :] * skbd,
                mask=c_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if ALLOW_TF32:
                qk_c = tl.dot(q_tile, tl.trans(kb_tile), out_dtype=tl.float32)
            else:
                qk_c = tl.dot(q_tile, tl.trans(kb_tile), out_dtype=tl.float32, input_precision="ieee")

            lse_tile = tl.load(
                LSE_L + b * slb + h * slh + offs_q64[:, None] * slq + offs_m64[None, :] * slm,
                mask=q_valid[:, None] & c_valid[None, :],
                other=float("-inf"),
            ).to(tl.float32)
            c_ok = c_valid[None, :] & (lse_tile > float("-1e30"))
            s_c = tl.where(c_ok, qk_c * scale_log2 + lse_tile * 1.4426950408889634, float("-inf"))

            row_max = tl.max(s_c, axis=1)
            m_new = tl.maximum(m_i, row_max)
            has_any = m_new > float("-1e30")
            m_safe = tl.where(has_any, m_new, 0.0)
            alpha = tl.where(m_i > float("-1e30"), tl.exp2(m_i - m_safe), 0.0)
            p_c = tl.where(c_ok & has_any[:, None], tl.exp2(s_c - m_safe[:, None]), 0.0)

            vb_tile = tl.load(
                V_BAR + b * svbb + h * svbh + offs_m64[:, None] * svbm + offs_d.to(tl.int64)[None, :] * svbd,
                mask=c_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if ALLOW_TF32:
                pv_c = tl.dot(p_c.to(vb_tile.dtype), vb_tile, out_dtype=tl.float32)
            else:
                pv_c = tl.dot(p_c.to(vb_tile.dtype), vb_tile, out_dtype=tl.float32, input_precision="ieee")
            acc = acc * alpha[:, None] + pv_c
            l_i = l_i * alpha + tl.sum(p_c, axis=1)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / tl.maximum(l_i, 1e-38), 0.0)
        out_tile = acc * inv_l[:, None]
        tl.store(
            OUT + b * sob + h * soh + offs_q64[:, None] * soq + offs_d.to(tl.int64)[None, :] * sod,
            out_tile.to(OUT.dtype.element_ty),
            mask=q_valid[:, None] & d_valid[None, :],
        )


# ------------------------------------------------------------------ Python Wrappers (CUDA Triton + CPU Reference)


def _unpack_base_ref(base: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias, sparse_res: SparseResidualTiles | None = None) -> torch.Tensor:
    if isinstance(base, PackedU2MaxBias):
        return unpack_u2max_bias(base, sparse_res)
    if isinstance(base, PackedInt4Bias):
        return unpack_int4_bias(base, sparse_res)
    if isinstance(base, PackedTieredBias):
        return unpack_tiered_bias(base, sparse_res)
    raise TypeError(f"unsupported packed base {type(base).__name__}")


@torch.no_grad()
def compute_packed_block_lse(
    base: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias,
    valid_k: torch.Tensor | None,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute exact masked ``LSE_L [1, H, N, NT]`` directly from packed GPU base (zero dense ``[H, N, N]`` on CUDA)."""
    view = _build_packed_view(base, None)
    dev = view.u2_codes.device if view.base_mode == 0 else (view.i4_codes.device if view.base_mode == 1 else view.head_tier.device)
    if (not dev.type == "cuda") or (triton is None):
        dense = _unpack_base_ref(base, None)
        lse = gate94.compute_block_lse_fp32(dense, valid_k=valid_k, block_size=PACKED_BIAS_TILE)
        return lse.to(out_dtype).contiguous()

    out = torch.empty((1, view.num_heads, view.n, view.nt), device=dev, dtype=out_dtype)
    out3 = out[0]
    if valid_k is None:
        has_vk = False
        vk_t = torch.empty((1,), device=dev, dtype=torch.uint8)
        svk = 0
    else:
        vk_1d = valid_k.reshape(-1).to(device=dev)
        has_vk = True
        vk_t = vk_1d if vk_1d.dtype == torch.uint8 else (vk_1d != 0).to(torch.uint8)
        svk = int(vk_t.stride(0))

    block_q = 32
    grid = (triton.cdiv(view.n, block_q), view.nt, view.num_heads)
    _packed_block_lse_fwd[grid](
        view.u2_codes, view.u2_hi, view.u2_step,
        view.i4_codes, view.i4_scale,
        view.head_tier, view.head_slot,
        view.loc_codes, view.loc_scales,
        vk_t, out3,
        int(view.u2_codes.stride(0)), int(view.u2_codes.stride(1)),
        int(view.u2_hi.stride(0)), int(view.u2_hi.stride(1)),
        int(view.i4_codes.stride(0)), int(view.i4_codes.stride(1)),
        int(view.i4_scale.stride(0)), int(view.i4_scale.stride(1)),
        int(view.loc_codes.stride(0)), int(view.loc_codes.stride(1)), int(view.loc_codes.stride(2)),
        int(view.loc_scales.stride(0)), int(view.loc_scales.stride(1)), int(view.loc_scales.stride(2)),
        svk,
        int(out3.stride(0)), int(out3.stride(1)), int(out3.stride(2)),
        view.n, view.nt,
        BASE_MODE=view.base_mode,
        HAS_LOCAL_RES=view.has_local_res,
        LOCAL_BAND=view.local_band,
        LOCAL_ALL_HEADS=view.local_all_heads,
        HAS_VALID_K=has_vk,
        BLOCK_Q=block_q,
        num_warps=4,
    )
    return out


@torch.no_grad()
def fast_multipole_packed_bias_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    packed_bias: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias | PackedBlockBias,
    k_bar: torch.Tensor,
    v_bar: torch.Tensor,
    lse_l: torch.Tensor,
    fine_indices: torch.Tensor,
    fine_counts: torch.Tensor,
    cold_mask: torch.Tensor,
    key_mask: torch.Tensor | None,
    *,
    scale: float,
    q_block_size: int = 32,
    allow_tf32: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run fused packed-bias Bias-LSE Multipole attention (Triton on CUDA, exact reference on CPU)."""
    base, sparse_res = _unwrap_packed_bias(packed_bias)
    if (not q.is_cuda) or (triton is None):
        dense = _unpack_base_ref(base, sparse_res)
        return gate95.fast_multipole_flash_attention_ref(
            q, k, v, dense, k_bar, v_bar, lse_l.float(), fine_indices, fine_counts, cold_mask, key_mask,
            scale=scale, q_block_size=q_block_size, k_block_size=PACKED_BIAS_TILE, drop_cold=False, out=out,
        )

    view = _build_packed_view(base, sparse_res)
    b_cnt, heads, q_len, dim = (int(s) for s in q.shape)
    qb = int(q_block_size)
    if qb not in (16, 32):
        raise ValueError(f"packed-bias multipole requires q_block_size in (16, 32), got {qb}")
    m_q = math.ceil(q_len / qb)
    m_cnt = view.nt
    d_pad = gate94._next_pow2_ge16(dim)
    block_m = 64 if (q.dtype == torch.bfloat16 and d_pad <= 64) else 32

    fi = fine_indices if fine_indices.dtype == torch.int32 else fine_indices.to(torch.int32)
    fc = fine_counts if fine_counts.dtype == torch.int32 else fine_counts.to(torch.int32)
    k_max = int(fi.shape[-1])
    if k_max < 1:
        fi = torch.zeros((*fi.shape[:-1], 1), device=q.device, dtype=torch.int32)
        k_max = 1
    sfib, sfih, sfiq, sfik = gate94._normalize_broadcast_4d_strides(fi, b_cnt, heads, m_q, k_max, "fine_indices")
    sfcb, sfch, sfcq = gate94._normalize_broadcast_3d_strides(fc, b_cnt, heads, m_q, "fine_counts")
    cm = cold_mask if cold_mask.dtype == torch.uint8 else cold_mask.to(torch.uint8)
    scmb, scmh, scmq, scmm = gate94._normalize_broadcast_4d_strides(cm, b_cnt, heads, m_q, m_cnt, "cold_mask")

    kb_t = k_bar if k_bar.dtype == q.dtype else k_bar.to(q.dtype)
    vb_t = v_bar if v_bar.dtype == v.dtype else v_bar.to(v.dtype)
    skbb, skbh, skbm, skbd = gate94._normalize_broadcast_4d_strides(kb_t, b_cnt, heads, m_cnt, dim, "k_bar")
    svbb, svbh, svbm, svbd = gate94._normalize_broadcast_4d_strides(vb_t, b_cnt, heads, m_cnt, dim, "v_bar")
    slb, slh, slq, slm = gate94._normalize_broadcast_4d_strides(lse_l, b_cnt, heads, q_len, m_cnt, "lse_l")

    if key_mask is None:
        has_km = False
        km_t = torch.empty((1, 1), device=q.device, dtype=torch.uint8)
        smb = smk = 0
    else:
        has_km = True
        km_t = key_mask if key_mask.dtype == torch.uint8 else (key_mask != 0).to(torch.uint8)
        if km_t.ndim == 1:
            smb, smk = 0, int(km_t.stride(0))
        elif km_t.ndim == 2:
            smb = 0 if km_t.shape[0] == 1 else int(km_t.stride(0))
            smk = int(km_t.stride(1))
        else:
            raise ValueError(f"key_mask must be 1D or 2D, got {tuple(km_t.shape)}")

    out_t = torch.empty_like(q) if out is None else out
    grid = (m_q, b_cnt * heads)
    _fast_multipole_packed_bias_fwd[grid](
        q, k, v,
        view.u2_codes, view.u2_hi, view.u2_step,
        view.i4_codes, view.i4_scale,
        view.head_tier, view.head_slot,
        view.loc_codes, view.loc_scales,
        view.res_codes, view.res_scales, view.slot_map, view.head_res_slot,
        kb_t, vb_t, lse_l,
        fi, fc, cm, km_t, out_t,
        int(q.stride(0)), int(q.stride(1)), int(q.stride(2)), int(q.stride(3)),
        int(k.stride(0)), int(k.stride(1)), int(k.stride(2)), int(k.stride(3)),
        int(v.stride(0)), int(v.stride(1)), int(v.stride(2)), int(v.stride(3)),
        int(view.u2_codes.stride(0)), int(view.u2_codes.stride(1)),
        int(view.u2_hi.stride(0)), int(view.u2_hi.stride(1)),
        int(view.i4_codes.stride(0)), int(view.i4_codes.stride(1)),
        int(view.i4_scale.stride(0)), int(view.i4_scale.stride(1)),
        int(view.loc_codes.stride(0)), int(view.loc_codes.stride(1)), int(view.loc_codes.stride(2)),
        int(view.loc_scales.stride(0)), int(view.loc_scales.stride(1)), int(view.loc_scales.stride(2)),
        int(view.res_codes.stride(0)), int(view.res_codes.stride(1)),
        int(view.res_scales.stride(0)), int(view.res_scales.stride(1)),
        skbb, skbh, skbm, skbd,
        svbb, svbh, svbm, svbd,
        slb, slh, slq, slm,
        sfib, sfih, sfiq, sfik,
        sfcb, sfch, sfcq,
        scmb, scmh, scmq, scmm,
        smb, smk,
        int(out_t.stride(0)), int(out_t.stride(1)), int(out_t.stride(2)), int(out_t.stride(3)),
        float(scale) * LOG2_E,
        b_cnt, heads, q_len, view.nt, m_cnt,
        D=dim,
        D_PAD=d_pad,
        BLOCK_Q=qb,
        BLOCK_M=block_m,
        BASE_MODE=view.base_mode,
        HAS_LOCAL_RES=view.has_local_res,
        LOCAL_BAND=view.local_band,
        LOCAL_ALL_HEADS=view.local_all_heads,
        HAS_RES=view.has_res,
        HAS_HEAD_RES_MAP=view.has_head_res_map,
        HAS_KEY_MASK=has_km,
        ALLOW_TF32=bool(allow_tf32),
        num_warps=4,
        num_stages=2,
    )
    return out_t


# ------------------------------------------------------------------ Unified Packed Diffusion LSE Cache


class PackedLseStaticTable:
    """Zero-dense-L ``LSE_L`` and static routing table built directly from a shipping ``PackedLogitCache``."""

    def __init__(self, cfg: Gate96Config) -> None:
        self.cfg = cfg
        self.lse_l: dict[int, torch.Tensor] = {}
        self.static_fine_mask: dict[int, torch.Tensor] = {}
        self.static_fine_idx: dict[int, torch.Tensor] = {}
        self.static_fine_cnt: dict[int, torch.Tensor] = {}
        self.static_cold_mask: dict[int, torch.Tensor] = {}
        self.static_fine_frac: dict[int, float] = {}
        self.valid_m: torch.Tensor | None = None
        self.precompute_s: float = 0.0
        self.lse_gpu_nbytes: int = 0
        self.base_id_to_block: dict[int, int] = {}

    def clear(self) -> None:
        self.lse_l.clear()
        self.static_fine_mask.clear()
        self.static_fine_idx.clear()
        self.static_fine_cnt.clear()
        self.static_cold_mask.clear()
        self.static_fine_frac.clear()
        self.base_id_to_block.clear()
        self.valid_m = None
        self.precompute_s = 0.0
        self.lse_gpu_nbytes = 0

    @torch.no_grad()
    def populate_from_cache(self, cache: PackedLogitCache, valid_k: torch.Tensor | None = None) -> None:
        self.clear()
        dev = cache.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        n = cache.n
        nt = cache.nt
        qb = self.cfg.diff_q_blk
        kb = PACKED_BIAS_TILE
        lse_dt = torch.bfloat16 if self.cfg.lse_dtype == "bf16" else torch.float32

        if valid_k is None:
            vm_m = torch.ones((nt,), device=dev, dtype=torch.bool)
        else:
            vk_b = valid_k.to(device=dev, dtype=torch.bool).reshape(n)
            pad_k = nt * kb - n
            vk_p = F.pad(vk_b, (0, pad_k), value=False) if pad_k else vk_b
            vm_m = vk_p.reshape(nt, kb).any(dim=-1)
        self.valid_m = vm_m

        qb_idx = torch.arange(math.ceil(n / qb), device=dev, dtype=torch.long)
        kb_idx = torch.arange(nt, device=dev, dtype=torch.long)
        margin = self.cfg.diff_local_band_tiles * kb
        q_lo = torch.clamp(qb_idx * qb - margin, min=0)
        q_hi = torch.clamp((qb_idx + 1) * qb - 1 + margin, max=max(0, n - 1))
        k_lo = kb_idx * kb
        k_hi = torch.clamp((kb_idx + 1) * kb - 1, max=max(0, n - 1))
        band_pin = (q_lo[:, None] <= k_hi[None, :]) & (k_lo[None, :] <= q_hi[:, None]) & vm_m[None, :]

        total_lse_bytes = 0
        n_valid_m = max(1, int(vm_m.sum().item()))
        min_diff_frac = float(self.cfg.diff_min_fine_blocks) / n_valid_m if self.cfg.diff_min_fine_blocks > 0 else 0.0
        eff_diff_frac = min(1.0, max(self.cfg.diff_static_frac, min_diff_frac, 1.0 / n_valid_m))
        for blk_idx, base in enumerate(cache.bases):
            self.base_id_to_block[id(base)] = blk_idx
            lse_blk = compute_packed_block_lse(base, valid_k=valid_k, out_dtype=lse_dt)
            lse_qblk = gate95.compute_qblk_lse_fast(lse_blk.float(), q_block_size=qb)
            s_fi, s_fc, s_cm, s_fm, s_ff = gate95.route_lse_only_shared(
                lse_qblk,
                vm_m,
                q_len=n,
                k_len=n,
                q_block_size=qb,
                k_block_size=kb,
                fine_frac=eff_diff_frac,
                anchor_w=0,
            )
            if not bool((s_fm | ~band_pin[None, :, :]).all().item()):
                s_fm = (s_fm | band_pin[None, :, :]) & vm_m[None, None, :]
                s_cm = ((~s_fm) & vm_m[None, None, :]).unsqueeze(0).to(torch.uint8).contiguous()
                s_fi, s_fc, _ = gate94.compact_fine_mask(s_fm.unsqueeze(0))
                s_ff = float(s_fc.float().mean().item() / max(1, int(vm_m.sum().item())))

            self.lse_l[blk_idx] = lse_blk
            self.static_fine_mask[blk_idx] = s_fm.contiguous()
            self.static_fine_idx[blk_idx] = s_fi
            self.static_fine_cnt[blk_idx] = s_fc
            self.static_cold_mask[blk_idx] = s_cm
            self.static_fine_frac[blk_idx] = s_ff
            total_lse_bytes += int(lse_blk.nbytes)
            del lse_qblk

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.precompute_s = time.perf_counter() - t0
        self.lse_gpu_nbytes = total_lse_bytes

    @torch.no_grad()
    def routing_for_step(
        self,
        blk_idx: int,
        sparse_res: SparseResidualTiles | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if sparse_res is None or sparse_res.k_active == 0:
            return (
                self.static_fine_idx[blk_idx],
                self.static_fine_cnt[blk_idx],
                self.static_cold_mask[blk_idx],
                self.static_fine_frac[blk_idx],
            )
        # Reuse P1's exact 3D contact tile table (slot_map >= 0) — ZERO duplicate cdist!
        c_kk = sparse_res.slot_map >= 0  # [NT, NT]
        nt = int(c_kk.shape[0])
        ratio = self.cfg.diff_q_blk // PACKED_BIAS_TILE
        if ratio > 1:
            m_q = math.ceil(nt / ratio)
            pad_q = m_q * ratio - nt
            cp = F.pad(c_kk, (0, 0, 0, pad_q), value=False) if pad_q else c_kk
            c_qk = cp.reshape(m_q, ratio, nt).any(dim=1)  # [M_q, NT]
        else:
            c_qk = c_kk
        s_fm = self.static_fine_mask[blk_idx]  # [H, M_q, NT]
        vm = self.valid_m
        assert vm is not None
        union_fm = (s_fm | c_qk[None, :, :]) & vm[None, None, :]
        cm = ((~union_fm) & vm[None, None, :]).unsqueeze(0).to(torch.uint8).contiguous()
        fi, fc, _ = gate94.compact_fine_mask(union_fm.unsqueeze(0))
        ff = float(fc.float().mean().item() / max(1, int(vm.sum().item())))
        return fi, fc, cm, ff


# ------------------------------------------------------------------ Unified P1 + P2 + P3 Context Patcher


def new_gate96_telemetry() -> dict[str, Any]:
    return {
        "triattn_stream_multipole_calls": 0,
        "triattn_stream_exact_calls": 0,
        "diff_packed_multipole_calls": 0,
        "diff_high_noise_calls": 0,
        "diff_low_noise_calls": 0,
        "lse_l_precompute_s": 0.0,
        "lse_l_gpu_gib": 0.0,
        "packed_cache_gpu_gib": 0.0,
        "triattn_mean_fine_frac": 0.0,
        "diff_mean_fine_frac": 0.0,
        "_tri_ff_sum": 0.0,
        "_tri_ff_cnt": 0,
        "_diff_ff_sum": 0.0,
        "_diff_ff_cnt": 0,
    }


def finalize_gate96_telemetry(tel: dict[str, Any]) -> dict[str, Any]:
    tc = int(tel.get("_tri_ff_cnt", 0))
    dc = int(tel.get("_diff_ff_cnt", 0))
    tel["triattn_mean_fine_frac"] = round(float(tel.get("_tri_ff_sum", 0.0)) / tc, 6) if tc > 0 else 0.0
    tel["diff_mean_fine_frac"] = round(float(tel.get("_diff_ff_sum", 0.0)) / dc, 6) if dc > 0 else 0.0
    tel["lse_l_precompute_s"] = round(float(tel.get("lse_l_precompute_s", 0.0)), 4)
    tel["lse_l_gpu_gib"] = round(float(tel.get("lse_l_gpu_gib", 0.0)), 6)
    tel["packed_cache_gpu_gib"] = round(float(tel.get("packed_cache_gpu_gib", 0.0)), 6)
    return {k: v for k, v in tel.items() if not str(k).startswith("_")}


@contextlib.contextmanager
def patch_gate96_unified(
    cfg: Gate96Config,
    *,
    telemetry: dict[str, Any],
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Hook shipping ResFold P1 (``ResidualPairStream`` + ``PackedLogitCache``) with P2 + P3 Fast Multipole."""
    state: dict[str, Any] = {
        "in_main_pf": False,
        "step_blk_cursor": 0,
        "num_blocks": 0,
    }
    lse_table = PackedLseStaticTable(cfg)
    diff_use_bf16 = cfg.diff_dtype == "bf16"

    orig_host_pf_stack = host_stacks.pairformer_stack
    orig_stream_triattn = stream_ops.triangle_attention
    orig_writer_finish = PackedLogitWriter.finish
    orig_pba = pba_mod.packed_bias_attention

    @torch.no_grad()
    def w_host_pf_stack(blocks, stream, single, pair_mask, seq_mask, *, policy, conventions, **kwargs):
        if len(blocks) < int(min_blocks):
            return orig_host_pf_stack(blocks, stream, single, pair_mask, seq_mask, policy=policy, conventions=conventions, **kwargs)
        prev = state["in_main_pf"]
        state["in_main_pf"] = True
        try:
            return orig_host_pf_stack(blocks, stream, single, pair_mask, seq_mask, policy=policy, conventions=conventions, **kwargs)
        finally:
            state["in_main_pf"] = prev

    @torch.no_grad()
    def w_stream_triattn(
        stream,
        pair_mask,
        w,
        *,
        transpose: bool,
        band_rows: int,
        backend: str,
        fast_variance: bool,
        key_mask_swapped: bool,
        bias_from_untransposed: bool,
        mask_mode: str,
        bias=None,
        after_band=None,
        cute_fp16=None,
    ):
        if not state["in_main_pf"]:
            telemetry["triattn_stream_exact_calls"] += 1
            return orig_stream_triattn(
                stream, pair_mask, w, transpose=transpose, band_rows=band_rows, backend=backend,
                fast_variance=fast_variance, key_mask_swapped=key_mask_swapped,
                bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode,
                bias=bias, after_band=after_band, cute_fp16=cute_fp16,
            )

        n = int(stream.n)
        dev = stream.device
        dtype = stream.dtype
        eff_backend = backend if dev.type == "cuda" else "torch"

        attn = TriangleAttentionBands(
            pair_mask, w, dtype=dtype, backend=eff_backend, fast_variance=fast_variance,
            key_mask_swapped=key_mask_swapped, bias_from_untransposed=bias_from_untransposed,
            mask_mode=mask_mode, cute_fp16=cute_fp16,
        )
        if bias is None:
            bias = attn.new_bias(n, dev)
            # On ResidualPairStream(read_only_hi_bypass=True), stream.read() unpacks GPU MXFP8 Z_hi with ZERO PCIe!
            for start, _, band in stream.read():
                attn.bias_rows(band, bias, start)
        bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

        pm_bool = pair_mask.to(device=dev)
        pm_bool = pm_bool if pm_bool.dtype == torch.bool else (pm_bool > 0.5)
        if key_mask_swapped:
            km_full = pm_bool.transpose(0, 1).contiguous()
        else:
            km_full = (pm_bool.transpose(0, 1) if transpose else pm_bool).contiguous()

        qb, kb = int(cfg.triattn_q_blk), int(cfg.triattn_k_blk)
        m_cnt = math.ceil(n / kb)
        anchor_w = int(cfg.triattn_anchor_w)

        row_has_any = km_full.any(dim=-1)
        if not bool(row_has_any.any().item()):
            del bias, bias_eff, attn
            return stream

        first_valid = int(torch.nonzero(row_has_any, as_tuple=False)[0].item())
        km_ref = km_full[first_valid]
        uniform_mask = bool((km_full[row_has_any] == km_ref[None, :]).all().item())
        valid_k_for_lse = km_ref if uniform_mask else km_full.any(dim=0)

        lse_b_shared = gate95.compute_block_lse_fast(bias_eff, valid_k=valid_k_for_lse, block_size=kb)
        lse_qblk_shared = gate95.compute_qblk_lse_fast(lse_b_shared, q_block_size=qb)
        pad_k = m_cnt * kb - n
        vk_pad = F.pad(valid_k_for_lse, (0, pad_k), value=False) if pad_k else valid_k_for_lse
        valid_m = vk_pad.reshape(m_cnt, kb).any(dim=-1)

        n_valid_m = max(1, int(valid_m.sum().item()))
        min_tri_frac = float(cfg.triattn_min_fine_blocks) / n_valid_m if cfg.triattn_min_fine_blocks > 0 else 0.0
        eff_tri_frac = min(1.0, max(cfg.triattn_fine_frac, min_tri_frac))
        fine_idx, fine_cnt, cold_mask, _, base_ff = gate95.route_lse_only_shared(
            lse_qblk_shared, valid_m, q_len=n, k_len=n,
            q_block_size=qb, k_block_size=kb, fine_frac=eff_tri_frac, anchor_w=anchor_w,
        )

        heads, dim, hd = attn.heads, attn.dim, attn.hd
        scale = dim**-0.5

        def _by_head(t: torch.Tensor) -> torch.Tensor:
            u = t.unflatten(-1, (heads, dim))
            return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

        km_u8_full = km_full.to(torch.uint8)
        axis = "columns" if transpose else "rows"
        try:
            for start, stop, band in stream.update(axis, band_rows):
                proj = layer_norm_linear(
                    band, w.norm_scale, w.norm_offset, attn.w_qkvg,
                    fast_variance=fast_variance, backend=eff_backend,
                )
                q, k, v, gate = proj.split(hd, dim=-1)
                qh, kh, vh = _by_head(q), _by_head(k), _by_head(v)
                km_band = km_u8_full[start:stop]
                k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(kh, vh, km_band, block_size=kb)

                if anchor_w > 0:
                    r_idx = torch.arange(start, stop, device=dev, dtype=torch.int32)
                    a_lo = torch.clamp((r_idx - anchor_w) // kb, min=0)
                    a_hi = torch.clamp((r_idx + anchor_w) // kb, max=m_cnt - 1)
                else:
                    a_lo = a_hi = None

                out = torch.empty((*band.shape[:2], hd), device=dev, dtype=dtype)
                gate95.fast_multipole_flash_attention(
                    qh, kh, vh, bias_eff, k_bar, v_bar, lse_b_shared,
                    fine_idx, fine_cnt, cold_mask, km_band,
                    scale=scale, q_block_size=qb, k_block_size=kb, drop_cold=False,
                    row_anchor_lo=a_lo, row_anchor_hi=a_hi,
                    batch_group=gate95.DEFAULT_BATCH_GROUP,
                    out=_by_head(out),
                )
                gated_projection(out, gate, attn.w_out, residual=band, out=band, backend=eff_backend)
                del proj, q, k, v, gate, qh, kh, vh, k_bar, v_bar, out
                if after_band is not None:
                    after_band(start, stop, band, axis)
        finally:
            attn.finish()
        del bias, bias_eff, lse_b_shared, lse_qblk_shared, fine_idx, fine_cnt, cold_mask
        telemetry["triattn_stream_multipole_calls"] += 1
        telemetry["_tri_ff_sum"] += base_ff
        telemetry["_tri_ff_cnt"] += 1
        return stream

    def w_writer_finish(self_writer: PackedLogitWriter) -> PackedLogitCache:
        valid_k = self_writer._valid_k[0] if getattr(self_writer, "_valid_k", None) else None
        cache = orig_writer_finish(self_writer)
        lse_table.populate_from_cache(cache, valid_k=valid_k)
        state["num_blocks"] = int(cache.num_blocks)
        state["step_blk_cursor"] = 0
        telemetry["lse_l_precompute_s"] = lse_table.precompute_s
        telemetry["lse_l_gpu_gib"] = lse_table.lse_gpu_nbytes / GIB
        telemetry["packed_cache_gpu_gib"] = cache.gpu_nbytes / GIB
        return cache

    @torch.no_grad()
    def w_packed_bias_attention(
        q,
        k,
        v,
        packed_bias,
        key_mask=None,
        *,
        mask_mode: str,
        scale: float | None = None,
        mask_value: float = pba_mod.ADDITIVE_MASK_VALUE,
        allow_tf32: bool = False,
        rows: int = 1,
        backend: str = "torch",
        out=None,
    ):
        base, sparse_res = _unwrap_packed_bias(packed_bias)
        blk_idx = lse_table.base_id_to_block.get(id(base))
        if blk_idx is None:
            # Fallback if a block was staged on-the-fly from host bases: round-robin cursor across cache blocks.
            n_blks = int(state["num_blocks"])
            if n_blks <= 0 or not lse_table.lse_l:
                return orig_pba(
                    q, k, v, packed_bias, key_mask=key_mask, mask_mode=mask_mode, scale=scale,
                    mask_value=mask_value, allow_tf32=allow_tf32, rows=rows, backend=backend, out=out,
                )
            blk_idx = int(state["step_blk_cursor"]) % n_blks
            state["step_blk_cursor"] = blk_idx + 1

        orig_dtype = v.dtype
        work_dt = torch.bfloat16 if diff_use_bf16 else torch.float32
        qw = q if q.dtype == work_dt else q.to(work_dt)
        kw = k if k.dtype == work_dt else k.to(work_dt)
        vw = v if v.dtype == work_dt else v.to(work_dt)
        eff_scale = (float(q.shape[-1]) ** -0.5) if scale is None else float(scale)

        k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(kw, vw, key_mask, block_size=PACKED_BIAS_TILE)
        fi, fc, cm, ff = lse_table.routing_for_step(blk_idx, sparse_res)
        lse_l = lse_table.lse_l[blk_idx]
        res_out = fast_multipole_packed_bias_attention(
            qw, kw, vw, packed_bias, k_bar, v_bar, lse_l, fi, fc, cm, key_mask,
            scale=eff_scale, q_block_size=cfg.diff_q_blk, allow_tf32=allow_tf32,
            out=(out if (out is not None and out.dtype == work_dt) else None),
        )
        if out is not None and res_out is not out:
            out.copy_(res_out.to(out.dtype))
            res_out = out
        elif out is None and res_out.dtype != orig_dtype:
            res_out = res_out.to(orig_dtype)

        telemetry["diff_packed_multipole_calls"] += 1
        if sparse_res is None or sparse_res.k_active == 0:
            telemetry["diff_high_noise_calls"] += 1
        else:
            telemetry["diff_low_noise_calls"] += 1
        telemetry["_diff_ff_sum"] += ff
        telemetry["_diff_ff_cnt"] += 1
        return res_out

    patches: list[tuple[Any, str, Any]] = []
    if cfg.enable_triattn_multipole:
        patches.extend([
            (host_stacks, "pairformer_stack", w_host_pf_stack),
            (stream_ops, "triangle_attention", w_stream_triattn),
        ])
    if cfg.enable_diff_multipole:
        patches.extend([
            (PackedLogitWriter, "finish", w_writer_finish),
            (pba_mod, "packed_bias_attention", w_packed_bias_attention),
            (attention_ops, "packed_bias_attention", w_packed_bias_attention),
            (boltz2_atom, "packed_bias_attention", w_packed_bias_attention),
        ])
    try:
        with _patched_attrs(patches):
            yield
    finally:
        lse_table.clear()
        finalize_gate96_telemetry(telemetry)


# ------------------------------------------------------------------ Stage 1: Exact Parity Check


def _make_synthetic_tiered_bias(
    heads: int, n: int, *, device: torch.device, seed: int, include_sparse: bool
) -> tuple[PackedBlockBias, torch.Tensor]:
    """Build an authentic shipping ``PackedTieredBias`` + ``LocalBandResidual`` + optional ``SparseResidualTiles``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bias = (torch.randn((heads, n, n), generator=gen, dtype=torch.float32) * 2.0).to(device)
    bias[0] *= 4.0  # force head 0 into INT4 tier
    for i in range(n - 1):
        bias[:, i, i + 1] += 6.0
        bias[:, i + 1, i] += 6.0
    vk = torch.ones((n,), device=device, dtype=torch.bool)
    if n > 8:
        vk[-3:] = False

    band = min(n, 64)
    writer = PackedLogitWriter(
        num_blocks=1,
        num_heads=heads,
        n=n,
        fmt="u2max-3d-tiered",
        device=device,
        band_rows=band,
        local_band_tiles=1,
        tier_int4_frac=0.25,
        tier_u2_3d_frac=0.25,
    )
    p_backend = "triton" if device.type == "cuda" else "torch"
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        writer.write_band(0, r0, bias[:, r0:r1, :], valid_k=vk, backend=p_backend)
    cache = writer.finish()
    base = cache.bases[0]
    sparse_res = None
    if include_sparse:
        nt = math.ceil(n / PACKED_BIAS_TILE)
        active = torch.tensor([0, 2, nt + 1, min(nt * nt - 1, 2 * nt + 3)], dtype=torch.long)
        hrc = cache.host_res_codes[0]
        hrs = cache.host_res_scales[0]
        hmap = cache.head_to_res_slot[0]
        if hrc is not None and hrs is not None:
            k_act = int(active.numel())
            codes = hrc.index_select(0, active).to(device).contiguous()
            scales = hrs.index_select(0, active).to(device).contiguous()
            slot_map, blk_has = packed_logits_mod.build_sparse_tile_tables(active, nt=nt)
            slot_map = slot_map.to(device)
            blk_has = blk_has.to(device)
            sparse_res = SparseResidualTiles(
                codes=codes,
                scales=scales,
                slot_map=slot_map,
                blk_has_res=blk_has,
                k_active=k_act,
                nt=nt,
                head_to_res_slot=None if hmap is None else hmap.to(device),
            )
    return PackedBlockBias(base=base, sparse_res=sparse_res), vk


@torch.no_grad()
def run_stage_check(*, device_str: str, out_dir: Path | None = None) -> dict[str, Any]:
    device = torch.device(device_str)
    cases: list[dict[str, Any]] = []
    all_ok = True

    test_grid = [
        (4, 4, 77, 48, torch.float32, False),
        (4, 4, 77, 48, torch.float32, True),
        (5, 8, 128, 48, torch.bfloat16, True),
        (5, 8, 141, 48, torch.bfloat16, True),
    ]
    for idx, (b_cnt, h_cnt, n_len, dim, dt, with_sparse) in enumerate(test_grid):
        pbb, vk = _make_synthetic_tiered_bias(h_cnt, n_len, device=device, seed=9600 + idx, include_sparse=with_sparse)
        dense_base = _unpack_base_ref(pbb.base, None)
        dense_full = _unpack_base_ref(pbb.base, pbb.sparse_res)

        lse_fast = compute_packed_block_lse(pbb.base, valid_k=vk, out_dtype=torch.float32)
        lse_ref = gate94.compute_block_lse_fp32(dense_base, valid_k=vk, block_size=PACKED_BIAS_TILE)
        fin = torch.isfinite(lse_ref)
        lse_err = float((lse_fast[fin] - lse_ref[fin]).abs().max().item()) if bool(fin.any()) else 0.0

        gen = torch.Generator(device="cpu").manual_seed(9700 + idx)
        q = (torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.4).to(device=device, dtype=dt)
        k = (torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.4).to(device=device, dtype=dt)
        v = (torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.5).to(device=device, dtype=dt)
        km = vk.unsqueeze(0).expand(b_cnt, n_len).contiguous()

        k_bar, v_bar, _ = gate95.compute_block_kv_means_fast(k, v, km, block_size=PACKED_BIAS_TILE)
        nt = math.ceil(n_len / PACKED_BIAS_TILE)
        pad_k = nt * PACKED_BIAS_TILE - n_len
        vm_m = (F.pad(vk, (0, pad_k), value=False) if pad_k else vk).reshape(nt, PACKED_BIAS_TILE).any(dim=-1)
        lse_qblk = gate95.compute_qblk_lse_fast(lse_fast, q_block_size=32)
        fi, fc, cm, _, _ = gate95.route_lse_only_shared(
            lse_qblk, vm_m, q_len=n_len, k_len=n_len, q_block_size=32, k_block_size=PACKED_BIAS_TILE, fine_frac=0.25, anchor_w=16
        )

        out_fast = fast_multipole_packed_bias_attention(
            q, k, v, pbb, k_bar, v_bar, lse_fast, fi, fc, cm, km,
            scale=dim**-0.5, q_block_size=32, allow_tf32=False,
        )
        out_ref = gate95.fast_multipole_flash_attention_ref(
            q, k, v, dense_full, k_bar, v_bar, lse_ref, fi, fc, cm, km,
            scale=dim**-0.5, q_block_size=32, k_block_size=PACKED_BIAS_TILE, drop_cold=False,
        )
        rel_rmse = float((out_fast.float() - out_ref.float()).norm().item() / max(float(out_ref.float().norm().item()), 1e-12))
        tol = 1e-4 if dt == torch.float32 else 4e-3
        ok = (lse_err < 1e-5) and (rel_rmse < tol) and bool(out_fast.isfinite().all().item())
        all_ok = all_ok and ok
        cases.append(
            {
                "shape": f"B{b_cnt}_H{h_cnt}_N{n_len}_D{dim}",
                "dtype": str(dt).replace("torch.", ""),
                "sparse_res": with_sparse,
                "lse_max_err": round(lse_err, 7),
                "rel_rmse": round(rel_rmse, 7),
                "passed": ok,
            }
        )

    summary = {"gate": "gate96_check", "device": str(device), "passed": all_ok, "cases": cases}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate96_check_summary.json", summary)
    return summary


# ------------------------------------------------------------------ Stage 2: Packed-Bias Microbench


@torch.no_grad()
def _bench_packed_diff_n(
    n: int, *, device: torch.device, warmup: int, repeats: int
) -> list[dict[str, Any]]:
    b_cnt, h_cnt, dim = 5, 16, 48
    pbb, vk = _make_synthetic_tiered_bias(h_cnt, n, device=device, seed=9610 + n, include_sparse=True)
    lse_bf16 = compute_packed_block_lse(pbb.base, valid_k=vk, out_dtype=torch.bfloat16)
    nt = math.ceil(n / PACKED_BIAS_TILE)
    pad_k = nt * PACKED_BIAS_TILE - n
    vm_m = (F.pad(vk, (0, pad_k), value=False) if pad_k else vk).reshape(nt, PACKED_BIAS_TILE).any(dim=-1)
    lse_qblk = gate95.compute_qblk_lse_fast(lse_bf16.float(), q_block_size=32)

    q_f32 = torch.randn((b_cnt, h_cnt, n, dim), device=device, dtype=torch.float32) * 0.25
    k_f32 = torch.randn((b_cnt, h_cnt, n, dim), device=device, dtype=torch.float32) * 0.25
    v_f32 = torch.randn((b_cnt, h_cnt, n, dim), device=device, dtype=torch.float32) * 0.25
    q_bf16, k_bf16, v_bf16 = q_f32.bfloat16(), k_f32.bfloat16(), v_f32.bfloat16()
    km = vk.unsqueeze(0).expand(b_cnt, n).contiguous()
    scale = dim**-0.5

    def _time_ms(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        ts: list[float] = []
        for _ in range(repeats):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize(device)
            ts.append(float(s.elapsed_time(e)))
        return float(statistics.median(ts))

    t_dense_packed_f32 = _time_ms(
        lambda: pba_mod.packed_bias_attention(
            q_f32, k_f32, v_f32, pbb, key_mask=km, mask_mode="additive", scale=scale, backend="triton", allow_tf32=True
        )
    )
    t_dense_packed_bf16 = _time_ms(
        lambda: pba_mod.packed_bias_attention(
            q_bf16, k_bf16, v_bf16, pbb, key_mask=km, mask_mode="additive", scale=scale, backend="triton", allow_tf32=True
        )
    )
    out_rows: list[dict[str, Any]] = []
    for frac in (0.12, 0.20):
        fi, fc, cm, _, eff_ff = gate95.route_lse_only_shared(
            lse_qblk, vm_m, q_len=n, k_len=n, q_block_size=32, k_block_size=PACKED_BIAS_TILE, fine_frac=frac, anchor_w=16
        )

        def _run_mp_bf16(fi_=fi, fc_=fc, cm_=cm):
            kb, vb, _ = gate95.compute_block_kv_means_fast(k_bf16, v_bf16, km, block_size=PACKED_BIAS_TILE)
            return fast_multipole_packed_bias_attention(
                q_bf16, k_bf16, v_bf16, pbb, kb, vb, lse_bf16, fi_, fc_, cm_, km,
                scale=scale, q_block_size=32, allow_tf32=True,
            )

        t_mp_bf16 = _time_ms(_run_mp_bf16)
        out_rows.append(
            {
                "n": int(n),
                "fine_frac": frac,
                "eff_fine_frac": round(eff_ff, 4),
                "dense_packed_fp32_ms": round(t_dense_packed_f32, 3),
                "dense_packed_bf16_ms": round(t_dense_packed_bf16, 3),
                "multipole_packed_bf16_ms": round(t_mp_bf16, 3),
                "vs_dense_packed_fp32": round(t_dense_packed_f32 / t_mp_bf16, 2),
                "vs_dense_packed_bf16": round(t_dense_packed_bf16 / t_mp_bf16, 2),
            }
        )
    return out_rows


@torch.no_grad()
def run_stage_microbench(
    *,
    device_str: str,
    lengths: Sequence[int],
    out_dir: Path,
    warmup: int = 4,
    repeats: int = 12,
) -> dict[str, Any]:
    device = torch.device(device_str)
    if device.type != "cuda":
        raise RuntimeError("Gate 96 microbench requires CUDA")

    rows: list[dict[str, Any]] = []
    for n in lengths:
        rows.extend(_bench_packed_diff_n(int(n), device=device, warmup=warmup, repeats=repeats))
        gc.collect()
        torch.cuda.empty_cache()

    doc = {
        "gate": "gate96_microbench",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device),
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_driver._write_json_atomic(out_dir / "gate96_microbench.json", doc)
    md = [
        "# Gate 96 Paired Packed-Bias Diffusion Microbench (Zero Dense L in VRAM)",
        "",
        f"- Commit: `{doc['commit']}` | Host: `{doc['hostname']}` | GPU: `{doc['gpu']}`",
        "",
        "| N | Target Fine | Eff Fine | Dense Packed FP32 (ms) | Dense Packed BF16 (ms) | Multipole Packed BF16 (ms) | vs Packed FP32 | vs Packed BF16 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['n']} | {r['fine_frac']:.2f} | {r['eff_fine_frac']:.3f} | {r['dense_packed_fp32_ms']:.3f} | "
            f"{r['dense_packed_bf16_ms']:.3f} | {r['multipole_packed_bf16_ms']:.3f} | "
            f"**{r['vs_dense_packed_fp32']:.2f}x** | **{r['vs_dense_packed_bf16']:.2f}x** |"
        )
    (out_dir / "gate96_microbench.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage 3: Isolated Paired Level-4 E2E


@torch.no_grad()
def _run_one_l4_fold(
    *,
    mode: str,  # "ctrl_bf16" | "unified_p1_p2_p3"
    model_name: str,
    case: bench_driver.CaseSpec,
    preset: Gate96Config,
    args: argparse.Namespace,
    params: Any,
    config: Any,
    batch_path: Path,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, batch_path, device)
    wl = bench_driver._effective_workload(args, model_name)
    tracker = e2e_driver._PhaseTracker(device)
    packed_tel: dict[str, Any] = {}
    g96_tel = new_gate96_telemetry()

    t0 = time.perf_counter()
    tracker.start_run()
    if mode == "ctrl_bf16":
        out = gate92._run_fold_forward(
            model_name,
            params,
            config,
            batch,
            args,
            recycles=int(wl["recycles"]),
            steps=int(wl["steps"]),
            samples=int(wl["samples"]),
            tracker=tracker,
        )
    elif mode == "unified_p1_p2_p3":
        rf_cfg = ResFoldConfig(
            residual_pair_format=preset.residual_pair_format,
            packed_cache=preset.packed_cache,
            r_cut=preset.diff_r_cut,
            sigma_cut=preset.diff_sigma_cut,
            tier_int4_frac=preset.tier_int4_frac,
            tier_u2_3d_frac=preset.tier_u2_3d_frac,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
            backend=str(args.backend),
        )
        with patch_gate96_unified(preset, telemetry=g96_tel):
            if model_name == "af3":
                gen = e2e_driver._cpu_generator(int(args.seed))
                out = af3_model.resfold_fold(
                    params,
                    batch,
                    rf_cfg,
                    config=config,
                    num_recycles=int(wl["recycles"]),
                    num_samples=int(wl["samples"]),
                    steps=int(wl["steps"]),
                    generator=gen,
                    on_phase=tracker.mark,
                    packed_telemetry_out=packed_tel,
                )
            elif model_name == "boltz2":
                draws = boltz2_dm.SamplerDraws(generator=e2e_driver._cpu_generator(int(args.seed) + 1))
                out = boltz2_model.resfold_fold(
                    params,
                    batch,
                    rf_cfg,
                    recycling_steps=int(wl["recycles"]),
                    sampling_steps=int(wl["steps"]),
                    samples=int(wl["samples"]),
                    msa_indices=None,
                    draws=draws,
                    config=config,
                    phase_hook=tracker.mark,
                    packed_telemetry_out=packed_tel,
                )
            else:
                raise ValueError(f"unsupported model_name {model_name!r}")
    else:
        raise ValueError(f"unsupported mode {mode!r}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
    coords = e2e_driver._extract_coords(model_name, out)
    if not bool(coords.isfinite().all().item()):
        raise ValueError(f"nonfinite coordinates in Gate 96 {mode}/{model_name}/{case.name}")

    arm_name = "ctrl_bf16" if mode == "ctrl_bf16" else f"g96_{preset.name}"
    dir_arm = "control_bf16" if mode == "ctrl_bf16" else arm_name
    cell_dir = out_dir / "l3_folds" / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    struct_info = bench_driver.write_predicted_structures(
        model_name=model_name,
        case_name=case.name,
        seed=int(args.seed),
        batch=batch,
        out=out,
        structures_dir=cell_dir / "structures",
        fold_input_path=case.fold_input,
        top_coords_path=cell_dir / "top_coords.npz",
    )
    norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
    all_alloc = [float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None]
    all_resv = [float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None]

    record = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate96-{arm_name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": "control_bf16" if mode == "ctrl_bf16" else arm_name,
        "gate79_arm": arm_name,
        "mode": mode,
        "preset": preset.__dict__ if mode != "ctrl_bf16" else None,
        "case": case.name,
        "tokens": int(tokens_actual),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(wl["recycles"]),
            "trunk_passes": int(wl["recycles"]) + 1,
            "steps": int(wl["steps"]),
            "samples": int(wl["samples"]),
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
            "backend": str(args.backend),
        },
        "status": "fit",
        "atoms": struct_info.get("real_atoms"),
        "timing": timing_summary([wall], warmup=False),
        "wall_s": round(wall, 3),
        "trunk_s": round(float(norm_phases.get("trunk", {}).get("seconds") or 0.0), 3),
        "diffusion_s": round(float(norm_phases.get("diffusion", {}).get("seconds") or 0.0), 3),
        "heads_s": round(float(norm_phases.get("heads", {}).get("seconds") or 0.0), 3),
        "memory": {
            "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
            "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
        },
        "phases": norm_phases,
        "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
        "packed_telemetry": packed_tel,
        "gate96_telemetry": finalize_gate96_telemetry(g96_tel),
        "coords_finite": True,
        "structures": struct_info,
        "reference_cif": None if case.reference_cif is None else str(case.reference_cif),
        "fold_input": None if case.fold_input is None else str(case.fold_input),
    }
    bench_driver._write_json_atomic(cell_dir / "record.json", record)
    bench_driver._write_json_atomic(
        cell_dir / "status.json",
        {"schema_version": bench_driver.SCHEMA_VERSION, "status": "fit", "record_path": str(cell_dir / "record.json")},
    )
    del out, batch, coords
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


@torch.no_grad()
def run_stage_l4_pair(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    preset = GATE96_PRESETS[args.preset]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    extra_dirs = [Path(p) for p in args.extra_prepared_dirs.split(",") if p.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names, extra_prepared_dirs=extra_dirs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[dict[str, Any]] = []
    for model_name in models:
        args.model = model_name
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        for case in cases:
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                raise FileNotFoundError(f"missing prepared batch for {model_name}/{case.name}/seed-{args.seed}")
            # Run paired ctrl_bf16 and unified_p1_p2_p3 back-to-back on the SAME isolated card.
            rec_ctrl = _run_one_l4_fold(
                mode="ctrl_bf16",
                model_name=model_name,
                case=case,
                preset=preset,
                args=args,
                params=params,
                config=config,
                batch_path=bpath,
                device=device,
                out_dir=out_dir,
            )
            rec_uni = _run_one_l4_fold(
                mode="unified_p1_p2_p3",
                model_name=model_name,
                case=case,
                preset=preset,
                args=args,
                params=params,
                config=config,
                batch_path=bpath,
                device=device,
                out_dir=out_dir,
            )
            e2e_sp = rec_ctrl["wall_s"] / max(rec_uni["wall_s"], 1e-6)
            trunk_sp = rec_ctrl["trunk_s"] / max(rec_uni["trunk_s"], 1e-6)
            diff_sp = rec_ctrl["diffusion_s"] / max(rec_uni["diffusion_s"], 1e-6)
            c_alloc = rec_ctrl["memory"]["peak_allocated_gib"] or 0.0
            u_alloc = rec_uni["memory"]["peak_allocated_gib"] or 0.0
            vram_ratio = c_alloc / max(u_alloc, 1e-6)
            pairs.append(
                {
                    "model": model_name,
                    "case": case.name,
                    "tokens": rec_uni["tokens"],
                    "seed": int(args.seed),
                    "preset": preset.name,
                    "ctrl_wall_s": rec_ctrl["wall_s"],
                    "uni_wall_s": rec_uni["wall_s"],
                    "e2e_speedup": round(e2e_sp, 3),
                    "ctrl_trunk_s": rec_ctrl["trunk_s"],
                    "uni_trunk_s": rec_uni["trunk_s"],
                    "trunk_speedup": round(trunk_sp, 3),
                    "ctrl_diff_s": rec_ctrl["diffusion_s"],
                    "uni_diff_s": rec_uni["diffusion_s"],
                    "diff_speedup": round(diff_sp, 3),
                    "ctrl_alloc_gib": round(c_alloc, 3),
                    "uni_alloc_gib": round(u_alloc, 3),
                    "ctrl_resv_gib": round(rec_ctrl["memory"]["peak_reserved_gib"] or 0.0, 3),
                    "uni_resv_gib": round(rec_uni["memory"]["peak_reserved_gib"] or 0.0, 3),
                    "vram_reduction": round(vram_ratio, 2),
                    "gate96_telemetry": rec_uni["gate96_telemetry"],
                    "packed_telemetry": rec_uni["packed_telemetry"],
                }
            )
            print(
                f"[gate96-l4] {model_name}/{case.name}: E2E {rec_ctrl['wall_s']:.1f}s -> {rec_uni['wall_s']:.1f}s "
                f"({e2e_sp:.2f}x) | Trunk {trunk_sp:.2f}x | Diff {diff_sp:.2f}x | "
                f"Alloc {c_alloc:.2f} -> {u_alloc:.2f} GiB ({vram_ratio:.2f}x)",
                flush=True,
            )
        del params, config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    doc = {
        "gate": "gate96_l4_pair",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "allocator": allocator_in_effect(),
        "preset": preset.name,
        "pairs": pairs,
    }
    bench_driver._write_json_atomic(out_dir / "gate96_l4_summary.json", doc)
    md = [
        f"# Gate 96 Isolated Paired Level-4 E2E Report (`{preset.name}`)",
        "",
        f"- Commit: `{doc['commit']}` | Host: `{doc['hostname']}` | GPU: `{doc['gpu']}` | Allocator: `{doc['allocator']}`",
        "",
        "| Cell | Tokens | Ctrl E2E (s) | Unified E2E (s) | **E2E Speedup** | Trunk Sp | Diff Sp | Ctrl Alloc (GiB) | Unified Alloc (GiB) | **VRAM Cut** | Unified Resv (GiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in pairs:
        md.append(
            f"| `{p['model']}/{p['case']}` | {p['tokens']} | {p['ctrl_wall_s']:.1f} | {p['uni_wall_s']:.1f} | "
            f"**{p['e2e_speedup']:.2f}x** | {p['trunk_speedup']:.2f}x | {p['diff_speedup']:.2f}x | "
            f"{p['ctrl_alloc_gib']:.2f} | {p['uni_alloc_gib']:.2f} | **{p['vram_reduction']:.2f}x** | {p['uni_resv_gib']:.2f} |"
        )
    (out_dir / "gate96_l4_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def _parse_presets(args: argparse.Namespace) -> list[Gate96Config]:
    raw = [x.strip() for x in str(getattr(args, "presets", "") or "").split(",") if x.strip()]
    names = raw if raw else [str(args.preset)]
    unknown = [n for n in names if n not in GATE96_PRESETS]
    if unknown:
        raise ValueError(f"unknown Gate 96 presets {unknown!r}; expected subset of {sorted(GATE96_PRESETS)}")
    return [GATE96_PRESETS[n] for n in names]


def _parse_seeds(args: argparse.Namespace) -> list[int]:
    raw = [x.strip() for x in str(getattr(args, "seeds", "") or "").split(",") if x.strip()]
    return [int(x) for x in raw] if raw else [int(args.seed)]


@torch.no_grad()
def run_stage_l3_unified(args: argparse.Namespace) -> dict[str, Any]:
    """Run unified P1+P2+P3 folds across multiple seeds and/or presets without re-running ctrl_bf16."""
    device = torch.device(args.device)
    presets = _parse_presets(args)
    seeds = _parse_seeds(args)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    extra_dirs = [Path(p) for p in args.extra_prepared_dirs.split(",") if p.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names, extra_prepared_dirs=extra_dirs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for model_name in models:
        args.model = model_name
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        for case in cases:
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                raise FileNotFoundError(f"missing prepared batch for {model_name}/{case.name}")
            for preset in presets:
                for seed in seeds:
                    args.seed = int(seed)
                    arm_name = f"g96_{preset.name}"
                    rec_path = out_dir / "l3_folds" / model_name / arm_name / case.name / f"seed-{seed}" / "record.json"
                    if getattr(args, "resume", False) and rec_path.is_file():
                        rec = json.loads(rec_path.read_text(encoding="utf-8"))
                        print(
                            f"[gate96-l3] resume {model_name}/{case.name}/s{seed}/{preset.name}: "
                            f"{rec['wall_s']:.1f}s | Alloc {rec['memory']['peak_allocated_gib']:.2f} GiB",
                            flush=True,
                        )
                    else:
                        rec = _run_one_l4_fold(
                            mode="unified_p1_p2_p3",
                            model_name=model_name,
                            case=case,
                            preset=preset,
                            args=args,
                            params=params,
                            config=config,
                            batch_path=bpath,
                            device=device,
                            out_dir=out_dir,
                        )
                        print(
                            f"[gate96-l3] {model_name}/{case.name}/s{seed}/{preset.name}: "
                            f"E2E {rec['wall_s']:.1f}s (Trunk {rec['trunk_s']:.1f}s, Diff {rec['diffusion_s']:.1f}s) | "
                            f"Alloc {rec['memory']['peak_allocated_gib']:.2f} GiB",
                            flush=True,
                        )
                    runs.append(
                        {
                            "model": model_name,
                            "case": case.name,
                            "tokens": rec["tokens"],
                            "seed": int(seed),
                            "preset": preset.name,
                            "wall_s": rec["wall_s"],
                            "trunk_s": rec["trunk_s"],
                            "diffusion_s": rec["diffusion_s"],
                            "heads_s": rec["heads_s"],
                            "alloc_gib": rec["memory"]["peak_allocated_gib"],
                            "resv_gib": rec["memory"]["peak_reserved_gib"],
                            "gate96_telemetry": rec["gate96_telemetry"],
                            "packed_telemetry": rec["packed_telemetry"],
                        }
                    )
        del params, config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    doc = {
        "gate": "gate96_l3_unified",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "allocator": allocator_in_effect(),
        "presets": [p.name for p in presets],
        "seeds": seeds,
        "runs": runs,
    }
    bench_driver._write_json_atomic(out_dir / "gate96_l3_unified_summary.json", doc)
    return doc


def _stage_multi_root_folds(
    *,
    folds_roots: Sequence[Path],
    ctrl_folds_dir: Path | None,
    stage_root: Path,
    models: Sequence[str],
    dir_arms: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    seeds: Sequence[int],
) -> None:
    """Symlink folds from one or more source ``l3_folds`` directories into ``stage_root/folds``."""
    dst_folds = stage_root / "folds"
    dst_folds.mkdir(parents=True, exist_ok=True)
    for model_name in models:
        for arm in dir_arms:
            roots = ([ctrl_folds_dir] if (arm == "control_bf16" and ctrl_folds_dir is not None) else []) + list(folds_roots)
            for case in cases:
                for seed in seeds:
                    dst = dst_folds / model_name / arm / case.name / f"seed-{int(seed)}"
                    if dst.exists() or dst.is_symlink():
                        if dst.is_symlink() or dst.is_file():
                            dst.unlink()
                        else:
                            continue
                    for root in roots:
                        src = root / model_name / arm / case.name / f"seed-{int(seed)}"
                        if src.is_dir():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.symlink_to(src)
                            break


def run_stage_score(args: argparse.Namespace) -> dict[str, Any]:
    """Score Gate 96 unified P1+P2+P3 predicted structures against paired ctrl_bf16."""
    presets = _parse_presets(args)
    seeds = tuple(_parse_seeds(args))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    extra_dirs = [Path(p) for p in args.extra_prepared_dirs.split(",") if p.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names, extra_prepared_dirs=extra_dirs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_root = out_dir / "l3_folds"
    extra_folds = [Path(p) for p in str(getattr(args, "extra_folds_dirs", "") or "").split(",") if p.strip()]
    all_roots = ([folds_root] if folds_root.is_dir() else []) + [p for p in extra_folds if p.is_dir()]
    if not all_roots:
        raise FileNotFoundError(f"missing l3_folds directory under {out_dir} and no --extra-folds-dirs found")
    ctrl_dir_raw = str(getattr(args, "ctrl_dir", "") or "").strip()
    ctrl_dir = Path(ctrl_dir_raw) if ctrl_dir_raw else None

    dir_arms = ["control_bf16"] + [f"g96_{p.name}" for p in presets]
    stage_root = out_dir / "_score_stage"
    _stage_multi_root_folds(
        folds_roots=all_roots,
        ctrl_folds_dir=ctrl_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=models,
        arms=dir_arms,
        cases=cases,
        seeds=seeds,
        usalign_bin=str(args.usalign),
        monlib_dir=None if not args.monlib else Path(args.monlib),
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(payload["rows"], dockq_bin=None, dockq_n_cpu=1)
    kept_rows: list[dict[str, Any]] = []
    for row in enriched:
        rec_p = stage_root / "folds" / str(row["model"]) / str(row["arm"]) / str(row["case"]) / f"seed-{int(row['seed'])}" / "record.json"
        if rec_p.is_file():
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            row["record_path"] = str(rec_p.resolve())
            row["gate79_arm"] = rec.get("gate79_arm", row.get("arm"))
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=list(seeds))
    doc = {
        **agg,
        "gate": "gate96_l3_score",
        "presets": [p.name for p in presets],
        "preset": presets[0].name,
        "seeds": list(seeds),
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(out_dir / "gate96_l3_summary.json", doc)
    (out_dir / "gate96_l3_report.md").write_text(gate80.render_multiseed_report(doc), encoding="utf-8")
    return doc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Gate 96 Unified P1+P2+P3 Level-4 E2E Benchmark")
    ap.add_argument("--stage", choices=VALID_STAGES, default="check")
    ap.add_argument("--preset", choices=sorted(GATE96_PRESETS), default="unified_20_20_bf16")
    ap.add_argument("--presets", default="")
    ap.add_argument("--models", default="af3,boltz2")
    ap.add_argument("--cases", default="2k_30gd,4k_10fd")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ctrl-dir", default="")
    ap.add_argument("--extra-folds-dirs", default="")
    ap.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    ap.add_argument("--extra-prepared-dirs", default="")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--backend", default="cute")
    ap.add_argument("--band-rows", type=int, default=64)
    ap.add_argument("--trimul-band", type=int, default=256)
    ap.add_argument("--recycles", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--microbench-lengths", default="2048,4096")
    ap.add_argument("--usalign", default="USalign")
    ap.add_argument("--monlib", default="")
    ap.add_argument("--score-workers", type=int, default=4)
    ap.add_argument("--out-dir", default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = None if args.out_dir is None else Path(args.out_dir)
    if args.stage == "check":
        res = run_stage_check(device_str=args.device, out_dir=out_dir)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["passed"] else 1
    if args.stage == "microbench":
        if out_dir is None:
            raise ValueError("--out-dir is required for --stage microbench")
        lens = [int(x) for x in args.microbench_lengths.split(",") if x.strip()]
        res = run_stage_microbench(device_str=args.device, lengths=lens, out_dir=out_dir)
        print(json.dumps(res, indent=2), flush=True)
        return 0
    if args.stage == "l4_pair":
        if out_dir is None:
            raise ValueError("--out-dir is required for --stage l4_pair")
        run_stage_l4_pair(args)
        return 0
    if args.stage == "l3_unified":
        if out_dir is None:
            raise ValueError("--out-dir is required for --stage l3_unified")
        run_stage_l3_unified(args)
        return 0
    if args.stage == "score":
        if out_dir is None:
            raise ValueError("--out-dir is required for --stage score")
        run_stage_score(args)
        return 0
    raise ValueError(f"unknown stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
