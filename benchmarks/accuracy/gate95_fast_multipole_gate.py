"""Gate 95: Fast Fused Bias-LSE Multipole Attention, MXFP8 Z_hi Unification (P3), and Hybrid Diffusion Gate.

Standalone benchmark and Level-3/Level-4 operator gate strictly outside ``src/``:
  1. Eliminates Gate 94 prototype bottlenecks via three self-contained fused Triton kernels:
     - ``_block_lse_fwd``: reads strided ``bias [H, Q, K]`` (zero transposed copy) into FP32 ``LSE_B``.
     - ``_kv_block_mean_fwd``: reads strided ``K, V [B, H, K, D]`` in native dtype (zero FP32 copy).
     - ``_fast_multipole_flash_fwd``: L2-swizzled ``batch_group=8``, decoupled ``BLOCK_Q``/``BLOCK_K``
       (``64x32`` for BF16 Trunk ``TriAttn``, ``32x16`` for Diffusion ``TokenAttn``), and zero-overhead
       per-row anchor pinning (``HAS_ROW_ANCHOR``) with zero double-counting.
  2. Replaces per-band Trunk ``q_bar @ k_bar^T + topk/sort`` with pure ``LSE_B``-only routing computed
     ONCE per layer (``O(N^2 / b_c)`` shared across all ``N`` rows ``i``), and builds ``Bias B`` and
     ``LSE_B`` directly from shipping GPU ``MXFP8 Z_hi`` (``src.kernels.residual_pair``) to prove ``P3``.
  3. Upgrades Diffusion ``TokenAttn`` to Hybrid Static ``LSE_L`` + Low-Noise ``<= 12 A`` 3D routing:
     at high noise (``t_hat > 16 A``), uses precomputed static top-``p`` blocks from ``UINT2 LSE_L``
     (zero per-step ``cdist``/routing, preserving inter-chain contacts); at low noise (``t_hat <= 16 A``),
     unions static top-``p`` blocks with causal ``<= 12 A`` 3D contact blocks.
  4. Provides paired GPU ``--stage microbench`` comparing Dense CuTe/PyTorch baselines against Fast
     Multipole (including ALL ``LSE``, routing, and ``kv_mean`` overhead) before full folds.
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
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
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
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate90_bf16_dynamics_and_sr_probe as gate90  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93  # noqa: E402
from benchmarks.accuracy import gate94_multipole_attention_l3_gate as gate94  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.residual_pair import (  # noqa: E402
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_band,
    unpack_residual_pair_hi_band,
)
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants & Arms

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "microbench", "fold", "worker", "score")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_CTRL_FOLDS_DIR: Path = gate92.DEFAULT_CTRL_FOLDS_DIR
RTX_4090_SMEM_BYTES: int = gate94.RTX_4090_SMEM_BYTES
DEFAULT_BATCH_GROUP: int = 8
_USE_CACHED_U2_BIAS = object()


@dataclass(frozen=True)
class Gate95Arm:
    """Configuration of one Gate 95 Fast Multipole arm (pure BF16/FP32 compute, zero NVFP4)."""

    name: str
    triattn_mode: str = "exact"  # "exact" | "drop" | "multipole"
    triattn_q_blk: int = 64
    triattn_k_blk: int = 32
    triattn_fine_frac: float = 0.15
    triattn_anchor_w: int = 16
    triattn_z_hi_mxfp8: bool = False
    diff_mode: str = "exact"  # "exact" | "drop_hybrid_u2" | "multipole_hybrid_u2"
    diff_q_blk: int = 32
    diff_k_blk: int = 16
    diff_static_frac: float = 0.12
    diff_r_cut: float = 12.0
    diff_noise_cutoff: float = 16.0
    diff_dtype: str = "fp32"  # "fp32" | "bf16"
    diff_local_band_tiles: int = 0  # >=1 pins |tk-tq|<=b & protects covalent band with GPU O(N) INT4 LocalBandResidual
    diff_tier_int4_frac: float = 0.0  # e.g. 0.15 upgrades top 15% high-residual heads from UINT2 to INT4 (P1 u2max-3d-tiered)

    def __post_init__(self) -> None:
        if self.triattn_mode not in ("exact", "drop", "multipole"):
            raise ValueError(f"unsupported triattn_mode {self.triattn_mode!r}")
        if self.triattn_q_blk not in (16, 32, 64) or self.triattn_k_blk not in (16, 32):
            raise ValueError(f"invalid triattn blocks ({self.triattn_q_blk}, {self.triattn_k_blk})")
        if not (0.0 < self.triattn_fine_frac <= 1.0):
            raise ValueError(f"invalid triattn_fine_frac {self.triattn_fine_frac}")
        if self.triattn_anchor_w < 0:
            raise ValueError(f"invalid triattn_anchor_w {self.triattn_anchor_w}")
        if self.diff_mode not in ("exact", "drop_hybrid_u2", "multipole_hybrid_u2"):
            raise ValueError(f"unsupported diff_mode {self.diff_mode!r}")
        if self.diff_q_blk not in (16, 32) or self.diff_k_blk not in (16, 32):
            raise ValueError(f"invalid diff blocks ({self.diff_q_blk}, {self.diff_k_blk})")
        if not (0.0 <= self.diff_static_frac <= 1.0):
            raise ValueError(f"invalid diff_static_frac {self.diff_static_frac}")
        if self.diff_r_cut <= 0.0 or self.diff_noise_cutoff < 0.0:
            raise ValueError(f"invalid diff thresholds r_cut={self.diff_r_cut}, noise={self.diff_noise_cutoff}")
        if self.diff_dtype not in ("fp32", "bf16"):
            raise ValueError(f"unsupported diff_dtype {self.diff_dtype!r}")
        if self.diff_local_band_tiles < 0:
            raise ValueError(f"invalid diff_local_band_tiles {self.diff_local_band_tiles}")
        if not (0.0 <= self.diff_tier_int4_frac <= 1.0):
            raise ValueError(f"invalid diff_tier_int4_frac {self.diff_tier_int4_frac}")

    @property
    def is_ctrl(self) -> bool:
        return self.triattn_mode == "exact" and self.diff_mode == "exact"


GATE95_ARMS: tuple[Gate95Arm, ...] = (
    Gate95Arm("ctrl_bf16"),
    Gate95Arm(
        "drop_triattn_lse10",
        triattn_mode="drop",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.10,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=False,
    ),
    Gate95Arm(
        "multipole_triattn_lse10_mxfp8",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.10,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
    ),
    Gate95Arm(
        "multipole_triattn_lse15_mxfp8",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.15,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
    ),
    Gate95Arm(
        "multipole_triattn_lse20_mxfp8",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.20,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
    ),
    Gate95Arm(
        "drop_diff_lse12_3d",
        diff_mode="drop_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="fp32",
    ),
    Gate95Arm(
        "multipole_diff_lse12_3d_u2",
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="fp32",
    ),
    Gate95Arm(
        "multipole_diff_lse12_3d_bf16",
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="bf16",
    ),
    Gate95Arm(
        "multipole_e2e_unified_15",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.15,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="fp32",
    ),
    Gate95Arm(
        "multipole_e2e_unified_10",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.10,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="fp32",
    ),
    Gate95Arm(
        "multipole_e2e_unified_15_bf16",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.15,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="bf16",
    ),
    Gate95Arm(
        "multipole_triattn_lse15_q32_mxfp8",
        triattn_mode="multipole",
        triattn_q_blk=32,
        triattn_k_blk=32,
        triattn_fine_frac=0.15,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
    ),
    Gate95Arm(
        "multipole_diff_tiered_lse12_3d_bf16",
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="bf16",
        diff_local_band_tiles=1,
        diff_tier_int4_frac=0.15,
    ),
    Gate95Arm(
        "multipole_diff_tiered_lse20_3d_bf16",
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.20,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="bf16",
        diff_local_band_tiles=1,
        diff_tier_int4_frac=0.15,
    ),
    Gate95Arm(
        "multipole_e2e_tiered_15_bf16",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.15,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.12,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="bf16",
        diff_local_band_tiles=1,
        diff_tier_int4_frac=0.15,
    ),
    Gate95Arm(
        "multipole_e2e_tiered_20_bf16",
        triattn_mode="multipole",
        triattn_q_blk=64,
        triattn_k_blk=32,
        triattn_fine_frac=0.20,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.20,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="bf16",
        diff_local_band_tiles=1,
        diff_tier_int4_frac=0.15,
    ),
    Gate95Arm(
        "multipole_e2e_tiered_q32_15_bf16",
        triattn_mode="multipole",
        triattn_q_blk=32,
        triattn_k_blk=32,
        triattn_fine_frac=0.15,
        triattn_anchor_w=16,
        triattn_z_hi_mxfp8=True,
        diff_mode="multipole_hybrid_u2",
        diff_q_blk=32,
        diff_k_blk=16,
        diff_static_frac=0.20,
        diff_r_cut=12.0,
        diff_noise_cutoff=16.0,
        diff_dtype="bf16",
        diff_local_band_tiles=1,
        diff_tier_int4_frac=0.15,
    ),
)
GATE95_ARM_MAP: dict[str, Gate95Arm] = {a.name: a for a in GATE95_ARMS}
DEFAULT_ARMS: tuple[str, ...] = (
    "drop_triattn_lse10",
    "multipole_triattn_lse10_mxfp8",
    "multipole_triattn_lse15_mxfp8",
    "drop_diff_lse12_3d",
    "multipole_diff_lse12_3d_u2",
    "multipole_e2e_unified_15",
)


def validate_arms(arms: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in arms:
        a = "ctrl_bf16" if raw in ("ctrl_bf16", "control_bf16") else str(raw)
        if a not in GATE95_ARM_MAP:
            raise ValueError(f"unsupported arm {raw!r}; expected subset of {tuple(GATE95_ARM_MAP)}")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError("--arms must specify at least one arm")
    return out


def _fast_launch_config(
    q_block: int,
    k_block: int,
    dtype: torch.dtype,
    head_dim: int,
) -> tuple[int, int, int, int, int]:
    """Return ``(BLOCK_Q, BLOCK_K, BLOCK_M, D_PAD, num_stages)`` guaranteed within RTX 4090 SMEM."""
    if q_block not in (16, 32, 64) or k_block not in (16, 32):
        raise ValueError(f"unsupported blocks q_block={q_block}, k_block={k_block}")
    d_pad = gate94._next_pow2_ge16(head_dim)
    if d_pad > 128:
        raise ValueError(f"unsupported head_dim {head_dim}")
    is_f32 = dtype == torch.float32
    if is_f32:
        block_m = 32 if (q_block >= 32 or d_pad >= 64) else 64
        num_stages = 2 if (q_block <= 32 and d_pad <= 64 and block_m <= 32) else 1
    else:
        block_m = 64
        num_stages = 2
    return int(q_block), int(k_block), int(block_m), int(d_pad), int(num_stages)


def estimate_fast_multipole_smem_bytes(
    *,
    q_block: int,
    k_block: int,
    head_dim: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
) -> int:
    """Conservative upper bound on per-CTA SMEM bytes for ``_fast_multipole_flash_fwd``."""
    bq, bk, bm, d_pad, num_stages = _fast_launch_config(q_block, k_block, dtype, head_dim)
    elem_b = 4 if dtype == torch.float32 else 2
    b_dt = dtype if bias_dtype is None else bias_dtype
    bias_b = 4 if b_dt == torch.float32 else 2
    q_bytes = bq * d_pad * elem_b
    loop1 = 2 * bk * d_pad * elem_b + bq * bk * bias_b
    loop2 = 2 * bm * d_pad * elem_b + bq * bm * 4
    return int(q_bytes + num_stages * max(loop1, loop2))


# ------------------------------------------------------------------ Three Fused Self-Contained Triton Kernels


if triton is not None:
    _LOG2_E = tl.constexpr(kconst.LOG2_E)

    @triton.jit
    def _block_lse_fwd(
        BIAS,
        VALID_K,
        LSE_OUT,
        sbh,
        sbq,
        sbk,
        svk,
        slh,
        slq,
        slm,
        Q_LEN,
        K_LEN,
        HAS_VALID_K: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused strided block log-sum-exp: ``BIAS [H, Q, K] -> LSE_OUT [H, Q, M]`` (FP32)."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_h = tl.program_id(2).to(tl.int64)

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        offs_k = pid_m * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        q_ok = offs_q < Q_LEN
        k_in = offs_k < K_LEN

        if HAS_VALID_K:
            vk = tl.load(VALID_K + offs_k * svk, mask=k_in, other=0) != 0
            k_ok = k_in & vk
        else:
            k_ok = k_in

        vals = tl.load(
            BIAS + pid_h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
            mask=q_ok[:, None] & k_ok[None, :],
            other=float("-inf"),
        ).to(tl.float32)
        vals = tl.where(k_ok[None, :], vals, float("-inf"))
        m_max = tl.max(vals, 1)
        has_any = m_max > float("-inf")
        m_safe = tl.where(has_any, m_max, 0.0)
        exps = tl.where(k_ok[None, :], tl.exp(vals - m_safe[:, None]), 0.0)
        sum_e = tl.sum(exps, 1)
        lse = tl.where(has_any & (sum_e > 0.0), m_safe + tl.log(tl.maximum(sum_e, 1e-38)), float("-inf"))
        tl.store(LSE_OUT + pid_h * slh + offs_q * slq + pid_m * slm, lse, mask=q_ok)

    @triton.jit(do_not_specialize=["B"])
    def _kv_block_mean_fwd(
        K,
        V,
        KEY_MASK,
        K_BAR,
        V_BAR,
        BLK_CNT,
        skb,
        skh,
        skt,
        skd,
        svb,
        svh,
        svt,
        svd,
        smb,
        smk,
        skbb,
        skbh,
        skbm,
        skbd,
        svbb,
        svbh,
        svbm,
        svbd,
        scb,
        scm,
        H,
        K_LEN,
        B,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr,
    ):
        """Fused strided block-mean reduction for ``K, V [B, H, K_LEN, D]`` in native dtype (zero FP32 copy)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)

        offs_k = pid_m * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        offs_d = tl.arange(0, D_PAD).to(tl.int64)
        k_in = offs_k < K_LEN
        d_ok = (offs_d < D) | (D == D_PAD)

        if HAS_KEY_MASK:
            km = tl.load(KEY_MASK + b * smb + offs_k * smk, mask=k_in, other=0) != 0
            k_ok = k_in & km
        else:
            k_ok = k_in

        cnt_i = tl.sum(k_ok.to(tl.int32), 0)
        denom = tl.maximum(cnt_i, 1).to(tl.float32)

        kv_mask = k_ok[:, None] & d_ok[None, :]
        k_tile = tl.load(
            K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)
        v_tile = tl.load(
            V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)

        k_mean = tl.sum(k_tile, 0) / denom
        v_mean = tl.sum(v_tile, 0) / denom

        tl.store(
            K_BAR + b * skbb + h * skbh + pid_m * skbm + offs_d * skbd,
            k_mean.to(K_BAR.dtype.element_ty),
            mask=d_ok,
        )
        tl.store(
            V_BAR + b * svbb + h * svbh + pid_m * svbm + offs_d * svbd,
            v_mean.to(V_BAR.dtype.element_ty),
            mask=d_ok,
        )
        if h == 0:
            tl.store(BLK_CNT + b * scb + pid_m * scm, cnt_i)

    @triton.jit
    def _fast_program_tile(H, B, G, M_Q, GROUPED: tl.constexpr):
        """L2-swizzled program order grouping ``G`` batch entries on shared ``B_FINE``/``LSE_B`` tiles."""
        if GROUPED:
            pid = tl.program_id(0)
            per_head = B * M_Q
            h = pid // per_head
            r = pid - h * per_head
            per_group = G * M_Q
            gi = r // per_group
            g0 = gi * G
            gs = tl.minimum(B - g0, G)
            r = r - gi * per_group
            pid_q = r // gs
            b = (g0 + r % gs).to(tl.int64)
            h = h.to(tl.int64)
        else:
            pid_q = tl.program_id(0)
            pid_bh = tl.program_id(1)
            b = (pid_bh // H).to(tl.int64)
            h = (pid_bh % H).to(tl.int64)
        return pid_q, b, h

    @triton.jit(do_not_specialize=["B", "G"])
    def _fast_multipole_flash_fwd(
        Q,
        K,
        V,
        B_FINE,
        K_BAR,
        V_BAR,
        LSE_B,
        FINE_IDX,
        FINE_CNT,
        COLD_MASK,
        KEY_MASK,
        ROW_ANCHOR_LO,
        ROW_ANCHOR_HI,
        OUT,
        sqb,
        sqh,
        sqt,
        sqd,
        skb,
        skh,
        skt,
        skd,
        svb,
        svh,
        svt,
        svd,
        sbb,
        sbh,
        sbq,
        sbk,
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
        sot,
        sod,
        H,
        Q_LEN,
        K_LEN,
        M_Q,
        M_CNT,
        scale,
        B,
        G,
        D: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        DROP_COLD: tl.constexpr,
        HAS_KEY_MASK: tl.constexpr,
        HAS_ROW_ANCHOR: tl.constexpr,
        GROUPED: tl.constexpr,
        IEEE: tl.constexpr,
    ):
        """L2-grouped online-softmax Multipole FlashAttention with decoupled ``BLOCK_Q``/``BLOCK_K`` & row anchors."""
        pid_q, b, h = _fast_program_tile(H, B, G, M_Q, GROUPED)
        pid_q64 = pid_q.to(tl.int64)

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, D_PAD).to(tl.int64)
        q_valid = offs_q < Q_LEN
        d_valid = (offs_d < D) | (D == D_PAD)

        q = tl.load(
            Q + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
            mask=q_valid[:, None] & d_valid[None, :],
            other=0.0,
        )

        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, D_PAD], tl.float32)
        qk_scale = scale * _LOG2_E

        # Single unified Loop 1 (zero duplicate tl.dot codegen -> lower register pressure, zero spills).
        n_fine = tl.load(FINE_CNT + b * sfcb + h * sfch + pid_q64 * sfcq)
        fi_base = b * sfib + h * sfih + pid_q64 * sfiq
        cm_base = b * scmb + h * scmh + pid_q64 * scmq
        a_lo = 0
        a_hi = -1
        n_anc = 0
        if HAS_ROW_ANCHOR:
            a_lo = tl.load(ROW_ANCHOR_LO + b)
            a_hi = tl.load(ROW_ANCHOR_HI + b)
            n_anc = tl.maximum(a_hi - a_lo + 1, 0)

        for step in range(0, n_fine + n_anc):
            if step < n_fine:
                kb = tl.load(FINE_IDX + fi_base + step * sfik).to(tl.int64)
                do_blk = True
            else:
                m_a = a_lo + (step - n_fine)
                in_m = (m_a >= 0) & (m_a < M_CNT)
                kb = m_a.to(tl.int64)
                do_blk = tl.load(COLD_MASK + cm_base + kb * scmm, mask=in_m, other=0) != 0
            if do_blk:
                offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
                k_valid = offs_k < K_LEN
                k = tl.load(
                    K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                    mask=k_valid[:, None] & d_valid[None, :],
                    other=0.0,
                )
                s = tl.dot(q, tl.trans(k), input_precision="ieee") if IEEE else tl.dot(q, tl.trans(k))
                s = s * qk_scale
                b_tile = tl.load(
                    B_FINE + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                    mask=q_valid[:, None] & k_valid[None, :],
                    other=0.0,
                ).to(tl.float32)
                s = s + b_tile * _LOG2_E
                if HAS_KEY_MASK:
                    km = tl.load(KEY_MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
                    valid_col = k_valid & km
                else:
                    valid_col = k_valid
                s = tl.where(valid_col[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_new_safe = tl.where(m_new > float("-inf"), m_new, 0.0)
                p = tl.where(valid_col[None, :], tl.exp2(s - m_new_safe[:, None]), 0.0)
                alpha = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_new_safe), 0.0)
                l_i = l_i * alpha + tl.sum(p, 1)
                v = tl.load(
                    V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                    mask=k_valid[:, None] & d_valid[None, :],
                    other=0.0,
                )
                pv = tl.dot(p.to(v.dtype), v, input_precision="ieee") if IEEE else tl.dot(p.to(v.dtype), v)
                acc = acc * alpha[:, None] + pv
                m_i = m_new

        # Loop 2: Cold super-tokens weighted by exact FP32 LSE_B (compiled out when DROP_COLD=True).
        if not DROP_COLD:
            for m0 in range(0, M_CNT, BLOCK_M):
                offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
                m_in = offs_m < M_CNT
                cold_flag = tl.load(COLD_MASK + cm_base + offs_m * scmm, mask=m_in, other=0) != 0
                if HAS_ROW_ANCHOR:
                    not_anc = (offs_m < a_lo) | (offs_m > a_hi)
                    cold_valid = m_in & cold_flag & not_anc
                else:
                    cold_valid = m_in & cold_flag
                k_b = tl.load(
                    K_BAR + b * skbb + h * skbh + offs_m[:, None] * skbm + offs_d[None, :] * skbd,
                    mask=cold_valid[:, None] & d_valid[None, :],
                    other=0.0,
                )
                sc = tl.dot(q, tl.trans(k_b), input_precision="ieee") if IEEE else tl.dot(q, tl.trans(k_b))
                sc = sc * qk_scale
                lse_tile = tl.load(
                    LSE_B + b * slb + h * slh + offs_q[:, None] * slq + offs_m[None, :] * slm,
                    mask=q_valid[:, None] & cold_valid[None, :],
                    other=float("-inf"),
                ).to(tl.float32)
                c_valid_2d = cold_valid[None, :] & (lse_tile > float("-inf"))
                sc = tl.where(c_valid_2d, sc + lse_tile * _LOG2_E, float("-inf"))
                m_new_c = tl.maximum(m_i, tl.max(sc, 1))
                m_new_c_safe = tl.where(m_new_c > float("-inf"), m_new_c, 0.0)
                pc = tl.where(c_valid_2d, tl.exp2(sc - m_new_c_safe[:, None]), 0.0)
                alpha_c = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_new_c_safe), 0.0)
                l_i = l_i * alpha_c + tl.sum(pc, 1)
                v_b = tl.load(
                    V_BAR + b * svbb + h * svbh + offs_m[:, None] * svbm + offs_d[None, :] * svbd,
                    mask=cold_valid[:, None] & d_valid[None, :],
                    other=0.0,
                )
                pvc = tl.dot(pc.to(v_b.dtype), v_b, input_precision="ieee") if IEEE else tl.dot(pc.to(v_b.dtype), v_b)
                acc = acc * alpha_c[:, None] + pvc
                m_i = m_new_c

        has_mass = l_i > 0.0
        denom = tl.where(has_mass, l_i, 1.0)
        out = tl.where(has_mass[:, None], acc / denom[:, None], 0.0)
        tl.store(
            OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
            out.to(OUT.dtype.element_ty),
            mask=q_valid[:, None] & d_valid[None, :],
        )


# ------------------------------------------------------------------ Python Launchers & References


@torch.no_grad()
def compute_block_lse_fast(
    bias: torch.Tensor,
    valid_k: torch.Tensor | None,
    *,
    block_size: int,
) -> torch.Tensor:
    """Compute exact masked ``LSE_B [1, H, Q, M]`` (FP32) via fused strided Triton on CUDA or PyTorch on CPU."""
    b3 = bias[0] if (bias.ndim == 4 and bias.shape[0] == 1) else bias
    if b3.ndim != 3:
        return gate94.compute_block_lse_fp32(bias, valid_k=valid_k, block_size=block_size)
    heads, q_len, k_len = (int(s) for s in b3.shape)
    bc = int(block_size)
    m_cnt = math.ceil(k_len / bc)
    if (not b3.is_cuda) or (triton is None) or (bc not in (16, 32)):
        return gate94.compute_block_lse_fp32(b3, valid_k=valid_k, block_size=bc)

    out = torch.empty((1, heads, q_len, m_cnt), device=b3.device, dtype=torch.float32)
    out3 = out[0]
    if valid_k is None:
        has_vk = False
        vk_t = torch.empty((1,), device=b3.device, dtype=torch.uint8)
        svk = 0
    else:
        vk_1d = valid_k.reshape(-1)
        if vk_1d.shape[0] != k_len:
            return gate94.compute_block_lse_fp32(b3, valid_k=valid_k, block_size=bc)
        has_vk = True
        vk_t = vk_1d if vk_1d.dtype == torch.uint8 else (vk_1d != 0).to(torch.uint8)
        svk = int(vk_t.stride(0))

    block_q = 64 if q_len >= 64 else 32
    grid = (triton.cdiv(q_len, block_q), m_cnt, heads)
    _block_lse_fwd[grid](
        b3,
        vk_t,
        out3,
        int(b3.stride(0)),
        int(b3.stride(1)),
        int(b3.stride(2)),
        svk,
        int(out3.stride(0)),
        int(out3.stride(1)),
        int(out3.stride(2)),
        q_len,
        k_len,
        HAS_VALID_K=has_vk,
        BLOCK_Q=block_q,
        BLOCK_K=bc,
        num_warps=4,
    )
    return out


@torch.no_grad()
def compute_qblk_lse_fast(lse_b: torch.Tensor, *, q_block_size: int) -> torch.Tensor:
    """Aggregate ``lse_b [B_b, H, Q, M]`` into query-block ``[B_b, H, M_q, M]`` (exact 2D tile LSE)."""
    return gate94.compute_qblk_lse_fp32(lse_b, block_size=int(q_block_size))


@torch.no_grad()
def compute_block_kv_means_fast(
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor | None,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(k_bar, v_bar, blk_cnt)`` via fused strided Triton on CUDA (zero FP32 copy) or PyTorch on CPU."""
    bc = int(block_size)
    if (not k.is_cuda) or (triton is None) or (bc not in (16, 32)):
        return gate94.compute_block_kv_means(k, v, key_mask, block_size=bc)

    b_cnt, heads, k_len, dim = (int(s) for s in k.shape)
    m_cnt = math.ceil(k_len / bc)
    d_pad = gate94._next_pow2_ge16(dim)
    k_bar = torch.empty((b_cnt, heads, m_cnt, dim), device=k.device, dtype=k.dtype)
    v_bar = torch.empty((b_cnt, heads, m_cnt, dim), device=v.device, dtype=v.dtype)
    blk_cnt = torch.empty((b_cnt, m_cnt), device=k.device, dtype=torch.int32)

    if key_mask is None:
        has_km = False
        km_t = torch.empty((1, 1), device=k.device, dtype=torch.uint8)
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

    grid = (m_cnt, b_cnt * heads)
    _kv_block_mean_fwd[grid](
        k,
        v,
        km_t,
        k_bar,
        v_bar,
        blk_cnt,
        int(k.stride(0)),
        int(k.stride(1)),
        int(k.stride(2)),
        int(k.stride(3)),
        int(v.stride(0)),
        int(v.stride(1)),
        int(v.stride(2)),
        int(v.stride(3)),
        smb,
        smk,
        int(k_bar.stride(0)),
        int(k_bar.stride(1)),
        int(k_bar.stride(2)),
        int(k_bar.stride(3)),
        int(v_bar.stride(0)),
        int(v_bar.stride(1)),
        int(v_bar.stride(2)),
        int(v_bar.stride(3)),
        int(blk_cnt.stride(0)),
        int(blk_cnt.stride(1)),
        heads,
        k_len,
        b_cnt,
        D=dim,
        D_PAD=d_pad,
        BLOCK_K=bc,
        HAS_KEY_MASK=has_km,
        num_warps=4 if d_pad >= 64 else 2,
    )
    return k_bar, v_bar, blk_cnt


@torch.no_grad()
def fast_multipole_flash_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_fine: torch.Tensor,
    k_bar: torch.Tensor | None,
    v_bar: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor,
    fine_counts: torch.Tensor,
    cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    *,
    scale: float,
    q_block_size: int,
    k_block_size: int,
    drop_cold: bool = False,
    row_anchor_lo: torch.Tensor | None = None,
    row_anchor_hi: torch.Tensor | None = None,
    batch_group: int | None = DEFAULT_BATCH_GROUP,
    allow_tf32: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch L2-grouped ``_fast_multipole_flash_fwd`` Triton kernel on CUDA (fails loudly without CUDA/Triton)."""
    if not q.is_cuda:
        raise ValueError("fast_multipole_flash_attention_triton requires CUDA tensors")
    if triton is None:
        raise RuntimeError("Triton is required for Gate 95 fast multipole attention on CUDA")

    b_cnt, heads, q_len, dim = (int(s) for s in q.shape)
    k_len = int(k.shape[2])
    qb = int(q_block_size)
    kb = int(k_block_size)
    m_q = math.ceil(q_len / qb)
    m_cnt = math.ceil(k_len / kb)

    block_q, block_k, block_m, d_pad, num_stages = _fast_launch_config(qb, kb, q.dtype, dim)
    smem_est = estimate_fast_multipole_smem_bytes(
        q_block=qb, k_block=kb, head_dim=dim, dtype=q.dtype, bias_dtype=b_fine.dtype
    )
    if smem_est > RTX_4090_SMEM_BYTES:
        raise RuntimeError(f"estimated SMEM {smem_est} B > RTX 4090 limit {RTX_4090_SMEM_BYTES} B")

    b_ref, (sbb, sbh, sbq, sbk) = gate94._normalize_4d_bias_and_strides(b_fine, b_cnt, heads, q_len, k_len)

    if fine_indices.dtype != torch.int32:
        fine_indices = fine_indices.to(torch.int32)
    if fine_counts.dtype != torch.int32:
        fine_counts = fine_counts.to(torch.int32)
    k_max = int(fine_indices.shape[-1])
    if k_max < 1:
        fine_indices = torch.zeros((*fine_indices.shape[:-1], 1), device=q.device, dtype=torch.int32)
        k_max = 1
    sfib, sfih, sfiq, sfik = gate94._normalize_broadcast_4d_strides(
        fine_indices, b_cnt, heads, m_q, k_max, "fine_indices"
    )
    sfcb, sfch, sfcq = gate94._normalize_broadcast_3d_strides(fine_counts, b_cnt, heads, m_q, "fine_counts")

    has_anchor = row_anchor_lo is not None and row_anchor_hi is not None
    if has_anchor:
        alo_t = row_anchor_lo.to(device=q.device, dtype=torch.int32).contiguous()
        ahi_t = row_anchor_hi.to(device=q.device, dtype=torch.int32).contiguous()
        if tuple(alo_t.shape) != (b_cnt,) or tuple(ahi_t.shape) != (b_cnt,):
            raise ValueError(f"row_anchor_lo/hi must be ({b_cnt},), got {tuple(alo_t.shape)} / {tuple(ahi_t.shape)}")
    else:
        alo_t = torch.empty((1,), device=q.device, dtype=torch.int32)
        ahi_t = torch.empty((1,), device=q.device, dtype=torch.int32)

    need_cm = (not drop_cold) or has_anchor
    if need_cm:
        if cold_mask is None:
            raise ValueError("cold_mask is required when drop_cold=False or row_anchor is set")
        cm_t = cold_mask if cold_mask.dtype == torch.uint8 else cold_mask.to(torch.uint8)
        scmb, scmh, scmq, scmm = gate94._normalize_broadcast_4d_strides(cm_t, b_cnt, heads, m_q, m_cnt, "cold_mask")
    else:
        cm_t = torch.zeros((1, 1, 1, 1), device=q.device, dtype=torch.uint8)
        scmb = scmh = scmq = scmm = 0

    if drop_cold:
        k_bar_t = v_bar_t = k[:, :, :1, :]
        lse_t = torch.empty((1, 1, 1, 1), device=q.device, dtype=torch.float32)
        skbb = skbh = skbm = skbd = 0
        svbb = svbh = svbm = svbd = 0
        slb = slh = slq = slm = 0
    else:
        if k_bar is None or v_bar is None or lse_b is None:
            raise ValueError("k_bar, v_bar, and lse_b are required when drop_cold=False")
        k_bar_t = k_bar if k_bar.dtype == q.dtype else k_bar.to(q.dtype)
        v_bar_t = v_bar if v_bar.dtype == v.dtype else v_bar.to(v.dtype)
        lse_t = lse_b if lse_b.dtype == torch.float32 else lse_b.to(torch.float32)
        skbb, skbh, skbm, skbd = (int(k_bar_t.stride(i)) for i in range(4))
        svbb, svbh, svbm, svbd = (int(v_bar_t.stride(i)) for i in range(4))
        slb, slh, slq, slm = gate94._normalize_broadcast_4d_strides(lse_t, b_cnt, heads, q_len, m_cnt, "lse_b")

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

    if out is None:
        out = torch.empty((b_cnt, heads, q_len, dim), device=q.device, dtype=q.dtype)

    use_grouped = bool(batch_group is not None and int(batch_group) > 1 and b_cnt > 1)
    g_val = int(batch_group) if use_grouped else 1
    grid = (heads * b_cnt * m_q,) if use_grouped else (m_q, b_cnt * heads)
    ieee = bool((q.dtype == torch.float32) and (not allow_tf32))

    _fast_multipole_flash_fwd[grid](
        q,
        k,
        v,
        b_ref,
        k_bar_t,
        v_bar_t,
        lse_t,
        fine_indices,
        fine_counts,
        cm_t,
        km_t,
        alo_t,
        ahi_t,
        out,
        int(q.stride(0)),
        int(q.stride(1)),
        int(q.stride(2)),
        int(q.stride(3)),
        int(k.stride(0)),
        int(k.stride(1)),
        int(k.stride(2)),
        int(k.stride(3)),
        int(v.stride(0)),
        int(v.stride(1)),
        int(v.stride(2)),
        int(v.stride(3)),
        sbb,
        sbh,
        sbq,
        sbk,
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
        int(out.stride(0)),
        int(out.stride(1)),
        int(out.stride(2)),
        int(out.stride(3)),
        heads,
        q_len,
        k_len,
        m_q,
        m_cnt,
        float(scale),
        b_cnt,
        g_val,
        D=dim,
        D_PAD=d_pad,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        BLOCK_M=block_m,
        DROP_COLD=bool(drop_cold),
        HAS_KEY_MASK=has_km,
        HAS_ROW_ANCHOR=has_anchor,
        GROUPED=use_grouped,
        IEEE=ieee,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


@torch.no_grad()
def fast_multipole_flash_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_fine: torch.Tensor,
    k_bar: torch.Tensor | None,
    v_bar: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor,
    fine_counts: torch.Tensor,
    cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    *,
    scale: float,
    q_block_size: int,
    k_block_size: int,
    drop_cold: bool = False,
    row_anchor_lo: torch.Tensor | None = None,
    row_anchor_hi: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference matching ``_fast_multipole_flash_fwd`` (decoupled Q/K + row anchors)."""
    b_cnt, heads, q_len, dim = (int(s) for s in q.shape)
    k_len = int(k.shape[2])
    qb, kb = int(q_block_size), int(k_block_size)
    m_q, m_cnt = math.ceil(q_len / qb), math.ceil(k_len / kb)
    dev = q.device

    qf, kf, vf = q.float(), k.float(), v.float()
    bf = (b_fine.unsqueeze(0) if b_fine.ndim == 3 else b_fine).float().expand(b_cnt, heads, q_len, k_len)

    if key_mask is None:
        vm = torch.ones((b_cnt, k_len), device=dev, dtype=torch.bool)
    else:
        km = key_mask.to(device=dev)
        km_b = km if km.dtype == torch.bool else (km != 0)
        vm = km_b.unsqueeze(0).expand(b_cnt, k_len) if km_b.ndim == 1 else km_b.expand(b_cnt, k_len)

    fi_exp = fine_indices.to(device=dev, dtype=torch.long).expand(b_cnt, heads, m_q, -1)
    fc_exp = fine_counts.to(device=dev, dtype=torch.long).expand(b_cnt, heads, m_q)
    k_max = int(fi_exp.shape[-1])
    fine_cnt_blk = torch.zeros((b_cnt, heads, m_q, m_cnt), device=dev, dtype=torch.int32)
    if k_max > 0:
        slot = torch.arange(k_max, device=dev, dtype=torch.long)
        valid_slot = slot < fc_exp.unsqueeze(-1)
        safe_idx = torch.where(valid_slot, fi_exp.clamp(0, max(0, m_cnt - 1)), torch.zeros_like(fi_exp))
        fine_cnt_blk.scatter_add_(-1, safe_idx, valid_slot.to(torch.int32))
    fine_blk = fine_cnt_blk > 0

    cm_b: torch.Tensor | None = None
    if cold_mask is not None:
        cm_b = ((cold_mask.to(device=dev) != 0) if cold_mask.dtype != torch.bool else cold_mask.to(device=dev)).expand(
            b_cnt, heads, m_q, m_cnt
        )

    anchor_blk: torch.Tensor | None = None
    if row_anchor_lo is not None and row_anchor_hi is not None:
        m_arange = torch.arange(m_cnt, device=dev, dtype=torch.long)
        alo = row_anchor_lo.to(device=dev, dtype=torch.long)[:, None]
        ahi = row_anchor_hi.to(device=dev, dtype=torch.long)[:, None]
        anchor_blk = ((m_arange[None, :] >= alo) & (m_arange[None, :] <= ahi))[:, None, None, :]  # [B, 1, 1, M]
        if cm_b is None:
            raise ValueError("cold_mask required with row_anchor_lo/hi")
        fine_blk = fine_blk | (anchor_blk & cm_b)

    fine_q_blk = fine_blk.repeat_interleave(qb, dim=2)[:, :, :q_len, :]
    fine_tok = fine_q_blk.repeat_interleave(kb, dim=3)[:, :, :, :k_len] & vm[:, None, None, :]

    s_f = (torch.einsum("bhqd,bhkd->bhqk", qf, kf) * float(scale) + bf).masked_fill(~fine_tok, float("-inf"))
    has_f = fine_tok.any(dim=-1)
    m_f = s_f.amax(dim=-1)
    m_f_safe = torch.where(has_f, m_f, torch.zeros_like(m_f))
    w_f = torch.where(fine_tok, torch.exp(s_f - m_f_safe.unsqueeze(-1)), torch.zeros_like(s_f))
    l_f = w_f.sum(dim=-1)
    acc_f = torch.einsum("bhqk,bhkd->bhqd", w_f, vf)
    m_f_eff = torch.where(has_f, m_f, torch.full_like(m_f, float("-inf")))

    if drop_cold:
        res_f32 = torch.where(
            (l_f > 0.0).unsqueeze(-1), acc_f / l_f.clamp_min(1e-38).unsqueeze(-1), torch.zeros_like(acc_f)
        )
    else:
        if k_bar is None or v_bar is None or lse_b is None or cm_b is None:
            raise ValueError("k_bar, v_bar, lse_b, and cold_mask required when drop_cold=False")
        eff_cold = cm_b & (~anchor_blk) if anchor_blk is not None else cm_b
        cold_q_blk = eff_cold.repeat_interleave(qb, dim=2)[:, :, :q_len, :]
        lse_exp = (lse_b.unsqueeze(0) if lse_b.ndim == 3 else lse_b).float().expand(b_cnt, heads, q_len, m_cnt)
        cold_valid = cold_q_blk & torch.isfinite(lse_exp)

        s_c = (torch.einsum("bhqd,bhmd->bhqm", qf, k_bar.float()) * float(scale) + lse_exp).masked_fill(
            ~cold_valid, float("-inf")
        )
        has_c = cold_valid.any(dim=-1)
        m_c = s_c.amax(dim=-1)
        m_c_safe = torch.where(has_c, m_c, torch.zeros_like(m_c))
        w_c = torch.where(cold_valid, torch.exp(s_c - m_c_safe.unsqueeze(-1)), torch.zeros_like(s_c))
        l_c = w_c.sum(dim=-1)
        acc_c = torch.einsum("bhqm,bhmd->bhqd", w_c, v_bar.float())
        m_c_eff = torch.where(has_c, m_c, torch.full_like(m_c, float("-inf")))
        res_f32 = gate93.online_softmax_merge(m_f_eff, l_f, acc_f, m_c_eff, l_c, acc_c)

    if out is not None:
        out.copy_(res_f32.to(out.dtype))
        return out
    return res_f32.to(q.dtype)


@torch.no_grad()
def fast_multipole_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_fine: torch.Tensor,
    k_bar: torch.Tensor | None,
    v_bar: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    fine_indices: torch.Tensor,
    fine_counts: torch.Tensor,
    cold_mask: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    *,
    scale: float,
    q_block_size: int,
    k_block_size: int,
    drop_cold: bool = False,
    row_anchor_lo: torch.Tensor | None = None,
    row_anchor_hi: torch.Tensor | None = None,
    batch_group: int | None = DEFAULT_BATCH_GROUP,
    allow_tf32: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch fast Multipole Attention: Triton on CUDA (strict, no fallback), FP32 reference on CPU."""
    if q.is_cuda:
        return fast_multipole_flash_attention_triton(
            q,
            k,
            v,
            b_fine,
            k_bar,
            v_bar,
            lse_b,
            fine_indices,
            fine_counts,
            cold_mask,
            key_mask,
            scale=scale,
            q_block_size=q_block_size,
            k_block_size=k_block_size,
            drop_cold=drop_cold,
            row_anchor_lo=row_anchor_lo,
            row_anchor_hi=row_anchor_hi,
            batch_group=batch_group,
            allow_tf32=allow_tf32,
            out=out,
        )
    return fast_multipole_flash_attention_ref(
        q,
        k,
        v,
        b_fine,
        k_bar,
        v_bar,
        lse_b,
        fine_indices,
        fine_counts,
        cold_mask,
        key_mask,
        scale=scale,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
        drop_cold=drop_cold,
        row_anchor_lo=row_anchor_lo,
        row_anchor_hi=row_anchor_hi,
        out=out,
    )


# ------------------------------------------------------------------ Pure LSE_B Trunk Router & MXFP8 Z_hi (P3)


@torch.no_grad()
def route_lse_only_shared(
    lse_qblk: torch.Tensor,
    valid_m: torch.Tensor,
    *,
    q_len: int,
    k_len: int,
    q_block_size: int,
    k_block_size: int,
    fine_frac: float,
    anchor_w: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Select shared fine blocks ONCE per layer strictly from ``lse_qblk [1, H, M_q, M]`` + local ``|k - j| <= w``.

    Returns ``(fine_idx [1, H, M_q, K_max], fine_cnt [1, H, M_q], cold_mask [1, H, M_q, M] uint8,
    fine_mask [H, M_q, M] bool, mean_fine_frac)``.
    """
    if lse_qblk.ndim == 3:
        lq = lse_qblk.unsqueeze(0)
    else:
        lq = lse_qblk
    _, heads, m_q, m_cnt = (int(s) for s in lq.shape)
    dev = lq.device
    vm = valid_m.to(device=dev, dtype=torch.bool).reshape(m_cnt)
    n_valid = int(vm.sum().item())
    if n_valid == 0:
        fi = torch.zeros((1, heads, m_q, 1), device=dev, dtype=torch.int32)
        fc = torch.zeros((1, heads, m_q), device=dev, dtype=torch.int32)
        cm = torch.zeros((1, heads, m_q, m_cnt), device=dev, dtype=torch.uint8)
        fm = torch.zeros((heads, m_q, m_cnt), device=dev, dtype=torch.bool)
        return fi, fc, cm, fm, 0.0

    k_target = max(1, min(n_valid, int(math.ceil(float(fine_frac) * m_cnt))))
    scores = lq[0].float().clamp(-1e8, 1e8).masked_fill(~vm[None, None, :], float("-inf"))

    # Pin local |k - j| <= anchor_w blocks (for j in query block qb).
    qb_idx = torch.arange(m_q, device=dev, dtype=torch.long)
    kb_idx = torch.arange(m_cnt, device=dev, dtype=torch.long)
    j_lo = qb_idx * int(q_block_size)
    j_hi = torch.clamp((qb_idx + 1) * int(q_block_size) - 1, max=max(0, q_len - 1))
    w = max(0, int(anchor_w))
    kb_lo = torch.clamp((j_lo - w) // int(k_block_size), min=0)
    kb_hi = torch.clamp((j_hi + w) // int(k_block_size), max=m_cnt - 1)
    local_j = (kb_idx[None, :] >= kb_lo[:, None]) & (kb_idx[None, :] <= kb_hi[:, None])  # [M_q, M]

    if w > 0:
        scores_sel = torch.where(local_j[None, :, :] & vm[None, None, :], torch.full_like(scores, 1e9), scores)
    else:
        scores_sel = scores

    topk_idx = torch.topk(scores_sel, k=k_target, dim=-1, largest=True, sorted=False).indices  # [H, M_q, k_target]
    fine_mask = torch.zeros((heads, m_q, m_cnt), device=dev, dtype=torch.bool)
    fine_mask.scatter_(-1, topk_idx, True)
    if w > 0:
        fine_mask |= local_j[None, :, :]
    fine_mask &= vm[None, None, :]

    cold_mask = ((~fine_mask) & vm[None, None, :]).unsqueeze(0).to(torch.uint8).contiguous()
    fine_idx, fine_cnt, _ = gate94.compact_fine_mask(fine_mask.unsqueeze(0))
    mean_ff = float(fine_cnt.float().mean().item() / max(1, n_valid))
    return fine_idx, fine_cnt, cold_mask, fine_mask, mean_ff


@torch.no_grad()
def _quantize_mxfp8_hi_generic(strip: torch.Tensor) -> torch.Tensor:
    """Exact MXFP8 E4M3 (1x32) quantization matching ``src/kernels/residual_pair.py`` for arbitrary ``C % 32 == 0``."""
    d0, d1, c = strip.shape
    g = kconst.RESIDUAL_PAIR_GROUP
    groups = strip.float().view(d0, d1, c // g, g)
    amax = groups.abs().amax(dim=-1)
    ratio = torch.div(
        amax.clamp_min(kconst.RESIDUAL_PAIR_AMAX_FLOOR_MXFP8),
        torch.full((1,), kconst.RESIDUAL_PAIR_E4M3_MAX, device=strip.device, dtype=torch.float32),
    )
    bits = ratio.view(torch.int32)
    exp_f = (bits >> 23) & 0xFF
    has_mant = ((bits & 0x7FFFFF) != 0).to(torch.int32)
    ue = (exp_f + has_mant).clamp(kconst.RESIDUAL_PAIR_UE8M0_MIN, kconst.RESIDUAL_PAIR_UE8M0_MAX)
    scale_hi = (ue << 23).view(torch.float32)
    q_fp8 = torch.div(groups, scale_hi.unsqueeze(-1)).clamp(
        -kconst.RESIDUAL_PAIR_E4M3_MAX, kconst.RESIDUAL_PAIR_E4M3_MAX
    ).to(torch.float8_e4m3fn)
    return (q_fp8.to(torch.float32) * scale_hi.unsqueeze(-1)).reshape(d0, d1, c).to(strip.dtype)


@torch.no_grad()
def build_triattn_bias_from_mxfp8_z_hi(
    attn: TriangleAttentionBands,
    act: torch.Tensor,
    bias: torch.Tensor,
    *,
    backend: str,
    strip_rows: int = 256,
) -> None:
    """Project ``bias [H, N, N]`` strictly from GPU ``MXFP8 Z_hi`` (shipping ``residual_pair`` kernels)."""
    n, _, c = act.shape
    dev = act.device
    use_shipping = (c == kconst.RESIDUAL_PAIR_CHANNELS) and (act.dtype == torch.bfloat16)
    if use_shipping:
        hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
        step = min(int(strip_rows), n)
        z_hi_buf = torch.empty((step, n, hi_bytes), device=dev, dtype=torch.uint8)
        z_lo_buf = torch.empty((step, n, lo_bytes), device=dev, dtype=torch.uint8)
        hi_bf16 = torch.empty((step, n, c), device=dev, dtype=torch.bfloat16)
        for r0 in range(0, n, step):
            r1 = min(r0 + step, n)
            rc = r1 - r0
            strip = act[r0:r1].contiguous()
            pack_residual_pair_band(
                strip, z_hi_buf[:rc], z_lo_buf[:rc], fmt="mxfp8_i4lo", backend=backend
            )
            unpack_residual_pair_hi_band(
                z_hi_buf[:rc], fmt="mxfp8_i4lo", backend=backend, out=hi_bf16[:rc]
            )
            attn.bias_rows(hi_bf16[:rc], bias, r0)
        del z_hi_buf, z_lo_buf, hi_bf16
    else:
        for r0 in range(0, n, int(strip_rows)):
            r1 = min(r0 + int(strip_rows), n)
            strip_hi = _quantize_mxfp8_hi_generic(act[r0:r1].contiguous())
            attn.bias_rows(strip_hi, bias, r0)


# ------------------------------------------------------------------ Hybrid Static LSE_L + 3D Diffusion Cache


@torch.no_grad()
def _quantize_sym_int4_1x32(bias_htt: torch.Tensor, valid_k: torch.Tensor | None) -> torch.Tensor:
    """Exact signed symmetric ``INT4 (1x32)`` quantization matching ``src/kernels/packed_bias_attention.py``."""
    heads, q_len, k_len = (int(s) for s in bias_htt.shape)
    grp = 32
    pad_k = (grp - (k_len % grp)) % grp
    xf = bias_htt.float()
    if pad_k:
        xf = F.pad(xf, (0, pad_k), value=0.0)
    if valid_k is not None:
        vk = valid_k.to(device=bias_htt.device, dtype=torch.bool).reshape(k_len)
        if pad_k:
            vk = F.pad(vk, (0, pad_k), value=False)
        xf = xf.masked_fill(~vk.view(1, 1, -1), 0.0)
    g = xf.reshape(heads, q_len, (k_len + pad_k) // grp, grp)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp_min(kconst.PACKED_BIAS_SCALE_FLOOR).to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
    rec = (q * scale).reshape(heads, q_len, k_len + pad_k)[:, :, :k_len]
    return rec


@torch.no_grad()
def _apply_local_band_int4_residual(
    l_hi: torch.Tensor,
    exact_f32: torch.Tensor,
    valid_k: torch.Tensor | None,
    *,
    band_tiles: int,
    tile: int = 16,
) -> torch.Tensor:
    """Apply GPU-resident ``O(N)`` ``16x16`` INT4 ``LocalBandResidual`` on ``|tk - tq| <= band_tiles`` in place."""
    heads, q_len, k_len = (int(s) for s in l_hi.shape)
    b = int(band_tiles)
    if b <= 0:
        return l_hi
    nt_q = math.ceil(q_len / tile)
    nt_k = math.ceil(k_len / tile)
    nt_full = min(q_len, k_len) // tile
    vk = None if valid_k is None else valid_k.to(device=l_hi.device, dtype=torch.bool).reshape(k_len)

    # Vectorized O(N) pass over full interior 16x16 band tiles (2*b + 1 batched GPU ops instead of O(N) Python loops).
    if nt_full > 0:
        l_full = l_hi[:, : nt_full * tile, : nt_full * tile].view(heads, nt_full, tile, nt_full, tile)
        e_full = exact_f32[:, : nt_full * tile, : nt_full * tile].view(heads, nt_full, tile, nt_full, tile)
        vk_full = None if vk is None else vk[: nt_full * tile].view(nt_full, tile)
        for d in range(-b, b + 1):
            tq0 = max(0, -d)
            tq1 = min(nt_full, nt_full - d)
            if tq0 >= tq1:
                continue
            tq_idx = torch.arange(tq0, tq1, device=l_hi.device, dtype=torch.long)
            tk_idx = tq_idx + d
            rem = e_full[:, tq_idx, :, tk_idx, :] - l_full[:, tq_idx, :, tk_idx, :]  # [M_d, H, 16, 16]
            if vk_full is not None:
                rem = rem.masked_fill(~vk_full[tk_idx][:, None, None, :], 0.0)
            amax = rem.abs().amax(dim=-1, keepdim=True)
            scale = (amax / 7.0).clamp_min(kconst.PACKED_BIAS_SCALE_FLOOR).to(torch.float16).to(torch.float32)
            q_rem = torch.clamp(torch.round(rem / scale), -7.0, 7.0)
            l_full[:, tq_idx, :, tk_idx, :] = l_full[:, tq_idx, :, tk_idx, :] + q_rem * scale

    # Exact tail handling for any partial boundary tiles (tq >= nt_full or tk >= nt_full).
    for tq in range(nt_q):
        q0 = tq * tile
        q1 = min(q0 + tile, q_len)
        tk0 = max(0, tq - b)
        tk1 = min(nt_k - 1, tq + b)
        for tk in range(tk0, tk1 + 1):
            if tq < nt_full and tk < nt_full:
                continue
            k0 = tk * tile
            k1 = min(k0 + tile, k_len)
            rem = exact_f32[:, q0:q1, k0:k1] - l_hi[:, q0:q1, k0:k1]
            if vk is not None:
                rem = rem.masked_fill(~vk[None, None, k0:k1], 0.0)
            amax = rem.abs().amax(dim=-1, keepdim=True)
            scale = (amax / 7.0).clamp_min(kconst.PACKED_BIAS_SCALE_FLOOR).to(torch.float16).to(torch.float32)
            q_rem = torch.clamp(torch.round(rem / scale), -7.0, 7.0)
            l_hi[:, q0:q1, k0:k1].add_(q_rem * scale)
    return l_hi


class DiffusionHybridU2LseCache:
    """Precomputed static diffusion cache: tiered ``P1`` GPU ``L_hi`` (``UINT2`` + optional ``15% INT4`` heads +
    ``O(N) INT4 LocalBandResidual``), exact FP32 ``LSE_L`` from ``L_hi``, and static fine mask.

    High-noise steps (``t_hat > 16 A``) execute directly from ``static_fine_idx/cnt/cold_mask`` with ZERO
    per-step ``cdist`` and ZERO per-step routing; low-noise steps union static fine blocks with causal ``<= 12 A``
    3D contact blocks.
    """

    def __init__(
        self,
        *,
        q_block_size: int,
        k_block_size: int,
        static_frac: float,
        local_band_tiles: int = 0,
        tier_int4_frac: float = 0.0,
    ) -> None:
        self.q_block_size: int = int(q_block_size)
        self.k_block_size: int = int(k_block_size)
        self.static_frac: float = float(static_frac)
        self.local_band_tiles: int = int(local_band_tiles)
        self.tier_int4_frac: float = float(tier_int4_frac)
        self.lse_l: dict[int, torch.Tensor] = {}  # blk -> [1, H, N, M] float32
        self.l_u2: dict[int, torch.Tensor] = {}  # blk -> [H, N, N] bfloat16
        self.static_fine_mask: dict[int, torch.Tensor] = {}  # blk -> [H, M_q, M] bool
        self.static_fine_idx: dict[int, torch.Tensor] = {}  # blk -> [1, H, M_q, K_max] int32
        self.static_fine_cnt: dict[int, torch.Tensor] = {}  # blk -> [1, H, M_q] int32
        self.static_cold_mask: dict[int, torch.Tensor] = {}  # blk -> [1, H, M_q, M] uint8
        self.static_fine_frac: dict[int, float] = {}
        self.valid_m: torch.Tensor | None = None
        self.precompute_s: float = 0.0

    def clear(self) -> None:
        self.lse_l.clear()
        self.l_u2.clear()
        self.static_fine_mask.clear()
        self.static_fine_idx.clear()
        self.static_fine_cnt.clear()
        self.static_cold_mask.clear()
        self.static_fine_frac.clear()
        self.valid_m = None
        self.precompute_s = 0.0

    @torch.no_grad()
    def _populate_block(self, block_idx: int, bias_htt: torch.Tensor, valid_k: torch.Tensor | None) -> None:
        heads, q_len, k_len = (int(s) for s in bias_htt.shape)
        m_cnt = math.ceil(k_len / self.k_block_size)
        if valid_k is None:
            vm_m = torch.ones((m_cnt,), device=bias_htt.device, dtype=torch.bool)
        else:
            vk_b = valid_k.to(device=bias_htt.device, dtype=torch.bool).reshape(k_len)
            pad_k = m_cnt * self.k_block_size - k_len
            vk_p = F.pad(vk_b, (0, pad_k), value=False) if pad_k else vk_b
            vm_m = vk_p.reshape(m_cnt, self.k_block_size).any(dim=-1)
        self.valid_m = vm_m

        l_hi_f32 = gate93.quantize_u2max_1x32(bias_htt, valid_k=valid_k)
        if self.tier_int4_frac > 0.0 or self.local_band_tiles > 0:
            exact_f32 = bias_htt.float()
            if self.tier_int4_frac > 0.0:
                # Score off-band u2_max residual magnitude per head (matches shipping rank_head_tiers).
                rem_abs = (exact_f32 - l_hi_f32).abs()
                if valid_k is not None:
                    vk_row = valid_k.to(device=bias_htt.device, dtype=torch.bool).reshape(1, 1, k_len)
                    rem_abs = rem_abs.masked_fill(~vk_row, 0.0)
                head_scores = rem_abs.mean(dim=(1, 2))
                k_i4 = max(1, min(heads, int(math.ceil(self.tier_int4_frac * heads))))
                i4_heads = torch.topk(head_scores, k=k_i4, largest=True).indices
                l_hi_f32[i4_heads] = _quantize_sym_int4_1x32(bias_htt[i4_heads], valid_k=valid_k)
                del rem_abs
            if self.local_band_tiles > 0:
                _apply_local_band_int4_residual(
                    l_hi_f32, exact_f32, valid_k, band_tiles=self.local_band_tiles, tile=16
                )
            del exact_f32

        lse_blk = compute_block_lse_fast(l_hi_f32, valid_k=valid_k, block_size=self.k_block_size)
        lse_qblk = compute_qblk_lse_fast(lse_blk, q_block_size=self.q_block_size)
        s_fi, s_fc, s_cm, s_fm, s_ff = route_lse_only_shared(
            lse_qblk,
            vm_m,
            q_len=q_len,
            k_len=k_len,
            q_block_size=self.q_block_size,
            k_block_size=self.k_block_size,
            fine_frac=max(self.static_frac, 1.0 / max(1, m_cnt)),
            anchor_w=0,  # pin self-diagonal (+ local covalent band when configured) directly below
        )
        # Always pin self-diagonal blocks overlapping qb with m, plus +-local_band_tiles adjacent covalent blocks.
        qb_idx = torch.arange(s_fm.shape[1], device=bias_htt.device, dtype=torch.long)
        kb_idx = torch.arange(m_cnt, device=bias_htt.device, dtype=torch.long)
        margin = self.local_band_tiles * self.k_block_size
        q_lo = torch.clamp(qb_idx * self.q_block_size - margin, min=0)
        q_hi = torch.clamp((qb_idx + 1) * self.q_block_size - 1 + margin, max=max(0, q_len - 1))
        k_lo = kb_idx * self.k_block_size
        k_hi = torch.clamp((kb_idx + 1) * self.k_block_size - 1, max=max(0, k_len - 1))
        self_ov = (q_lo[:, None] <= k_hi[None, :]) & (k_lo[None, :] <= q_hi[:, None]) & vm_m[None, :]
        if not bool((s_fm | ~self_ov[None, :, :]).all().item()):
            s_fm = (s_fm | self_ov[None, :, :]) & vm_m[None, None, :]
            s_cm = ((~s_fm) & vm_m[None, None, :]).unsqueeze(0).to(torch.uint8).contiguous()
            s_fi, s_fc, _ = gate94.compact_fine_mask(s_fm.unsqueeze(0))
            s_ff = float(s_fc.float().mean().item() / max(1, int(vm_m.sum().item())))

        self.lse_l[int(block_idx)] = lse_blk
        self.l_u2[int(block_idx)] = l_hi_f32.to(torch.bfloat16).contiguous()
        self.static_fine_mask[int(block_idx)] = s_fm.contiguous()
        self.static_fine_idx[int(block_idx)] = s_fi
        self.static_fine_cnt[int(block_idx)] = s_fc
        self.static_cold_mask[int(block_idx)] = s_cm
        self.static_fine_frac[int(block_idx)] = s_ff
        del l_hi_f32, lse_qblk

    @torch.no_grad()
    def add_block(self, block_idx: int, bias_htt: torch.Tensor, valid_k: torch.Tensor | None) -> None:
        t0 = time.perf_counter()
        self._populate_block(block_idx, bias_htt, valid_k)
        self.precompute_s += time.perf_counter() - t0

    @torch.no_grad()
    def precompute_from_af3_static(self, static: Any, valid_k: torch.Tensor | None) -> None:
        if static is None or getattr(static, "token_pair_logits", None) is None:
            return
        self.clear()
        dev = static.token_pair_logits[0].device
        gate94._sync(dev)
        t0 = time.perf_counter()
        blk_idx = 0
        for sb_tensor in static.token_pair_logits:
            for b_in in range(int(sb_tensor.shape[0])):
                self._populate_block(blk_idx, sb_tensor[b_in], valid_k)
                blk_idx += 1
        gate94._sync(dev)
        self.precompute_s = time.perf_counter() - t0

    @torch.no_grad()
    def precompute_from_boltz2_cond(self, cond: Any, valid_k: torch.Tensor | None) -> None:
        if cond is None or getattr(cond, "token_logits_packed", None) is not None:
            return
        self.clear()
        num_layers = int(cond.fold.num_layers)
        dev = cond.q.device
        gate94._sync(dev)
        t0 = time.perf_counter()
        for layer in range(num_layers):
            b_nh = cond.layer_bias(layer)  # [1, N, N, H]
            bias_htt = b_nh[0].permute(2, 0, 1).contiguous()
            self._populate_block(layer, bias_htt, valid_k)
            del b_nh, bias_htt
        gate94._sync(dev)
        self.precompute_s = time.perf_counter() - t0


@torch.no_grad()
def compute_3d_contact_qblk_mask(
    centroids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    q_block_size: int = 32,
    k_block_size: int = 16,
    r_cut: float = 12.0,
) -> torch.Tensor:
    """Compute per-sample ``[B, M_q, M_k]`` boolean 3D-contact mask by coalescing ``k_block_size`` rows into ``q_block_size``."""
    c_kk = gate94.compute_3d_contact_block_mask(
        centroids, valid_mask, block_size=int(k_block_size), r_cut=float(r_cut), include_self_diag=True
    )  # [B, M_k, M_k]
    if int(q_block_size) == int(k_block_size):
        return c_kk
    if int(q_block_size) % int(k_block_size) != 0:
        raise ValueError(f"q_block_size={q_block_size} must be a multiple of k_block_size={k_block_size}")
    ratio = int(q_block_size) // int(k_block_size)
    b_cnt, m_k, _ = c_kk.shape
    m_q = math.ceil(m_k / ratio)
    pad_q = m_q * ratio - m_k
    cp = F.pad(c_kk, (0, 0, 0, pad_q), value=False) if pad_q else c_kk
    return cp.reshape(b_cnt, m_q, ratio, m_k).any(dim=2).contiguous()


# ------------------------------------------------------------------ Telemetry


def new_gate95_telemetry() -> dict[str, Any]:
    return {
        "triattn_multipole_calls": 0,
        "triattn_drop_calls": 0,
        "triattn_exact_calls": 0,
        "triattn_mxfp8_z_hi_calls": 0,
        "diff_multipole_calls": 0,
        "diff_drop_calls": 0,
        "diff_high_noise_calls": 0,
        "diff_low_noise_calls": 0,
        "diff_high_noise_cdist_skipped": 0,
        "triattn_mean_fine_frac": 0.0,
        "diff_mean_fine_frac": 0.0,
        "diff_lse_precompute_s": 0.0,
        "_triattn_fine_frac_sum": 0.0,
        "_triattn_fine_frac_count": 0,
        "_diff_fine_frac_sum": 0.0,
        "_diff_fine_frac_count": 0,
    }


def finalize_gate95_telemetry(telemetry: dict[str, Any]) -> dict[str, Any]:
    t_cnt = int(telemetry.get("_triattn_fine_frac_count", 0))
    d_cnt = int(telemetry.get("_diff_fine_frac_count", 0))
    telemetry["triattn_mean_fine_frac"] = round(
        (float(telemetry.get("_triattn_fine_frac_sum", 0.0)) / t_cnt) if t_cnt > 0 else 0.0, 6
    )
    telemetry["diff_mean_fine_frac"] = round(
        (float(telemetry.get("_diff_fine_frac_sum", 0.0)) / d_cnt) if d_cnt > 0 else 0.0, 6
    )
    telemetry["diff_lse_precompute_s"] = round(float(telemetry.get("diff_lse_precompute_s", 0.0)), 4)
    return {k: v for k, v in telemetry.items() if not str(k).startswith("_")}


def verify_gate95_telemetry(
    arm: Gate95Arm | str,
    telemetry: Mapping[str, Any],
    *,
    require_both_noise_regimes: bool = False,
) -> None:
    arm_obj = GATE95_ARM_MAP[arm] if isinstance(arm, str) else arm
    t_mp = int(telemetry.get("triattn_multipole_calls", 0))
    t_dr = int(telemetry.get("triattn_drop_calls", 0))
    t_mx = int(telemetry.get("triattn_mxfp8_z_hi_calls", 0))
    d_mp = int(telemetry.get("diff_multipole_calls", 0))
    d_dr = int(telemetry.get("diff_drop_calls", 0))

    if arm_obj.triattn_mode == "exact":
        if t_mp != 0 or t_dr != 0 or t_mx != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} unexpectedly fired TriAttn hooks: {dict(telemetry)}")
    elif arm_obj.triattn_mode == "drop":
        if t_dr <= 0 or t_mp != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} expected triattn_drop_calls>0: {dict(telemetry)}")
    elif arm_obj.triattn_mode == "multipole":
        if t_mp <= 0 or t_dr != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} expected triattn_multipole_calls>0: {dict(telemetry)}")
    if arm_obj.triattn_mode != "exact":
        if arm_obj.triattn_z_hi_mxfp8 and t_mx <= 0:
            raise RuntimeError(f"arm {arm_obj.name!r} expected triattn_mxfp8_z_hi_calls>0: {dict(telemetry)}")
        if (not arm_obj.triattn_z_hi_mxfp8) and t_mx != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} unexpectedly fired mxfp8_z_hi: {dict(telemetry)}")

    if arm_obj.diff_mode == "exact":
        if d_mp != 0 or d_dr != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} unexpectedly fired diff hooks: {dict(telemetry)}")
    elif arm_obj.diff_mode == "drop_hybrid_u2":
        if d_dr <= 0 or d_mp != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} expected diff_drop_calls>0: {dict(telemetry)}")
    elif arm_obj.diff_mode == "multipole_hybrid_u2":
        if d_mp <= 0 or d_dr != 0:
            raise RuntimeError(f"arm {arm_obj.name!r} expected diff_multipole_calls>0: {dict(telemetry)}")
    if arm_obj.diff_mode != "exact" and require_both_noise_regimes:
        if int(telemetry.get("diff_high_noise_calls", 0)) <= 0 or int(telemetry.get("diff_low_noise_calls", 0)) <= 0:
            raise RuntimeError(f"arm {arm_obj.name!r} missing high/low noise calls: {dict(telemetry)}")
        if int(telemetry.get("diff_high_noise_cdist_skipped", 0)) <= 0:
            raise RuntimeError(f"arm {arm_obj.name!r} did not skip high-noise cdist: {dict(telemetry)}")


# ------------------------------------------------------------------ Fast Trunk TriAttn Operator


@torch.no_grad()
def fast_multipole_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    transpose: bool,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    arm: Gate95Arm,
    telemetry: dict[str, Any],
) -> torch.Tensor:
    """In-place ``act += TriAttn(act)`` using fused LSE_B-only shared routing + optional ``MXFP8 Z_hi`` (P3)."""
    n = int(act.shape[0])
    dev = act.device
    dtype = act.dtype
    eff_backend = backend if act.is_cuda else "torch"

    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=dtype,
        backend=eff_backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, dev)
    if arm.triattn_z_hi_mxfp8:
        build_triattn_bias_from_mxfp8_z_hi(attn, act, bias, backend=eff_backend)
        telemetry["triattn_mxfp8_z_hi_calls"] += 1
    else:
        attn.bias_rows(act, bias, 0)
    # Coalesce transposed bias ONCE per layer (mirrors src/ops/triangle.py:256 CuTe staging) for stride-1 loads across all N bands.
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias

    pm_bool = pair_mask.to(device=dev)
    pm_bool = pm_bool if pm_bool.dtype == torch.bool else (pm_bool > 0.5)
    if key_mask_swapped:
        km_full = pm_bool.transpose(0, 1).contiguous()
    else:
        km_full = (pm_bool.transpose(0, 1) if transpose else pm_bool).contiguous()

    qb, kb = int(arm.triattn_q_blk), int(arm.triattn_k_blk)
    m_cnt = math.ceil(n / kb)
    drop_cold = arm.triattn_mode == "drop"
    anchor_w = int(arm.triattn_anchor_w)

    # Precompute shared LSE_B and ONE shared routing table ONCE per layer!
    row_has_any = km_full.any(dim=-1)
    if not bool(row_has_any.any().item()):
        del bias, bias_eff, attn
        return act

    first_valid = int(torch.nonzero(row_has_any, as_tuple=False)[0].item())
    km_ref = km_full[first_valid]
    uniform_mask = bool((km_full[row_has_any] == km_ref[None, :]).all().item())
    valid_k_for_lse = km_ref if uniform_mask else km_full.any(dim=0)

    lse_b_shared = compute_block_lse_fast(bias_eff, valid_k=valid_k_for_lse, block_size=kb)
    lse_qblk_shared = compute_qblk_lse_fast(lse_b_shared, q_block_size=qb)
    pad_k = m_cnt * kb - n
    vk_pad = F.pad(valid_k_for_lse, (0, pad_k), value=False) if pad_k else valid_k_for_lse
    valid_m = vk_pad.reshape(m_cnt, kb).any(dim=-1)

    fine_idx, fine_cnt, cold_mask, _, base_ff = route_lse_only_shared(
        lse_qblk_shared,
        valid_m,
        q_len=n,
        k_len=n,
        q_block_size=qb,
        k_block_size=kb,
        fine_frac=arm.triattn_fine_frac,
        anchor_w=anchor_w,
    )

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    scale = dim**-0.5

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    km_u8_full = km_full.to(torch.uint8)
    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        r1 = r0 + band
        rows = act[:, r0:r1] if transpose else act[r0:r1]
        proj = layer_norm_linear(
            rows,
            w.norm_scale,
            w.norm_offset,
            attn.w_qkvg,
            fast_variance=fast_variance,
            backend=eff_backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        qh, kh, vh = _by_head(q), _by_head(k), _by_head(v)
        km_band = km_u8_full[r0:r1]

        if drop_cold:
            k_bar = v_bar = None
        else:
            k_bar, v_bar, _ = compute_block_kv_means_fast(kh, vh, km_band, block_size=kb)

        if anchor_w > 0:
            r_idx = torch.arange(r0, r1, device=dev, dtype=torch.int32)
            a_lo = torch.clamp((r_idx - anchor_w) // kb, min=0)
            a_hi = torch.clamp((r_idx + anchor_w) // kb, max=m_cnt - 1)
        else:
            a_lo = a_hi = None

        out = torch.empty((*rows.shape[:2], hd), device=dev, dtype=dtype)
        fast_multipole_flash_attention(
            qh,
            kh,
            vh,
            bias_eff,
            k_bar,
            v_bar,
            None if drop_cold else lse_b_shared,
            fine_idx,
            fine_cnt,
            cold_mask,
            km_band,
            scale=scale,
            q_block_size=qb,
            k_block_size=kb,
            drop_cold=drop_cold,
            row_anchor_lo=a_lo,
            row_anchor_hi=a_hi,
            batch_group=DEFAULT_BATCH_GROUP,
            out=_by_head(out),
        )
        gated_projection(out, gate, attn.w_out, residual=rows, out=rows, backend=eff_backend)
        del proj, q, k, v, gate, qh, kh, vh, k_bar, v_bar, out

    del bias, bias_eff, lse_b_shared, lse_qblk_shared, fine_idx, fine_cnt, cold_mask, attn
    if drop_cold:
        telemetry["triattn_drop_calls"] += 1
    else:
        telemetry["triattn_multipole_calls"] += 1
    telemetry["_triattn_fine_frac_sum"] += base_ff
    telemetry["_triattn_fine_frac_count"] += 1
    return act


# ------------------------------------------------------------------ Unified Gate 95 Patcher


@contextlib.contextmanager
def patch_gate95_fast_multipole(
    arm: Gate95Arm | str,
    *,
    model_name: str,
    telemetry: dict[str, Any],
    samples_expected: int = 1,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Install Gate 95 Fast Trunk ``TriAttn`` and/or Hybrid Static+3D Diffusion hooks for AF3 or Boltz-2."""
    arm_obj = GATE95_ARM_MAP[arm] if isinstance(arm, str) else arm
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"unsupported model_name {model_name!r}")

    patches: list[tuple[Any, str, Any]] = []
    diff_cache = DiffusionHybridU2LseCache(
        q_block_size=arm_obj.diff_q_blk,
        k_block_size=arm_obj.diff_k_blk,
        static_frac=arm_obj.diff_static_frac,
        local_band_tiles=arm_obj.diff_local_band_tiles,
        tier_int4_frac=arm_obj.diff_tier_int4_frac,
    )
    diff_drop = arm_obj.diff_mode == "drop_hybrid_u2"
    diff_use_bf16 = arm_obj.diff_dtype == "bf16"

    state: dict[str, Any] = {
        "in_main_pf": False,
        "diff_call_idx": 0,
        "in_diff_transformer": False,
        "cur_diff_block": 0,
        "cur_diff_t_hat": 0.0,
        "prev_centroids_by_slot": {},
        "step_3d_qmask": None,  # [B, M_q, M_k] bool ONLY when t_hat <= cutoff; None at high noise!
    }

    # ---- 1. Trunk TriAttn Hooks ----
    if arm_obj.triattn_mode != "exact":
        orig_pf_stack = trunk_gpu.pairformer_stack
        orig_triattn = trunk_gpu.triangle_attention

        @torch.no_grad()
        def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
            if len(blocks) < int(min_blocks):
                return orig_pf_stack(
                    blocks, pair, single, pair_mask, seq_mask,
                    policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                )
            prev_in = state["in_main_pf"]
            state["in_main_pf"] = True
            try:
                return orig_pf_stack(
                    blocks, pair, single, pair_mask, seq_mask,
                    policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                )
            finally:
                state["in_main_pf"] = prev_in

        @torch.no_grad()
        def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
            if not state["in_main_pf"]:
                telemetry["triattn_exact_calls"] += 1
                return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)
            return fast_multipole_triangle_attention(
                act,
                pair_mask,
                w,
                transpose=transpose,
                band_rows=int(policy.band_rows),
                backend=str(policy.backend),
                arm=arm_obj,
                telemetry=telemetry,
                **conventions.triangle_attention(),
            )

        patches.extend(
            [
                (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
                (trunk_gpu, "triangle_attention", wrapped_triattn),
            ]
        )

    # ---- 2. Hybrid Static LSE_L + Low-Noise 3D Diffusion Hooks ----
    def _step_routing_for_block(
        blk_idx: int, b_cnt: int, high_noise: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if high_noise or state["step_3d_qmask"] is None:
            return (
                diff_cache.static_fine_idx[blk_idx],
                diff_cache.static_fine_cnt[blk_idx],
                diff_cache.static_cold_mask[blk_idx],
                diff_cache.static_fine_frac[blk_idx],
            )
        c3d = state["step_3d_qmask"]  # [B, M_q, M_k]
        s_fm = diff_cache.static_fine_mask[blk_idx]  # [H, M_q, M_k]
        vm = diff_cache.valid_m  # [M_k]
        union_fm = (s_fm[None, :, :, :] | c3d[:, None, :, :]) & vm[None, None, None, :]
        cm = ((~union_fm) & vm[None, None, None, :]).to(torch.uint8).contiguous()
        fi, fc, _ = gate94.compact_fine_mask(union_fm)
        n_val = max(1, int(vm.sum().item()))
        ff = float(fc.float().mean().item() / n_val)
        return fi, fc, cm, ff

    if arm_obj.diff_mode != "exact":
        if model_name == "af3":
            orig_af3_static = af3_diff.diffusion_static
            orig_af3_dh = af3_diff.diffusion_head
            orig_af3_dt = af3_diff.diffusion_transformer
            orig_flash_sa = attention_ops.flash_self_attention

            @torch.no_grad()
            def w_af3_static(p, batch, embeddings, *args, **kwargs):
                static = orig_af3_static(p, batch, embeddings, *args, **kwargs)
                valid_k = batch["seq_mask"].to(device=batch["pred_dense_atom_mask"].device, dtype=torch.bool)
                diff_cache.precompute_from_af3_static(static, valid_k=valid_k)
                telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s
                return static

            @torch.no_grad()
            def w_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
                call_i = int(state["diff_call_idx"])
                state["diff_call_idx"] = call_i + 1
                batched = positions_noisy.ndim == 4
                slot = 0 if batched else (call_i % max(1, int(samples_expected)))
                t_hat = gate92.extract_noise_level(noise_level)
                state["cur_diff_t_hat"] = t_hat

                if t_hat > float(arm_obj.diff_noise_cutoff):
                    state["step_3d_qmask"] = None
                    telemetry["diff_high_noise_cdist_skipped"] += 1
                else:
                    prev_c = state["prev_centroids_by_slot"].get(slot)
                    if prev_c is not None:
                        c_cur, tv_cur = prev_c
                    else:
                        c_cur, tv_cur = af3_diff._token_centroids_3d(
                            positions_noisy.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                        )
                    state["step_3d_qmask"] = compute_3d_contact_qblk_mask(
                        c_cur,
                        tv_cur,
                        q_block_size=arm_obj.diff_q_blk,
                        k_block_size=arm_obj.diff_k_blk,
                        r_cut=arm_obj.diff_r_cut,
                    )

                denoised = orig_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)
                c_next, tv_next = af3_diff._token_centroids_3d(
                    denoised.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                )
                state["prev_centroids_by_slot"][slot] = (c_next, tv_next)
                return denoised

            @torch.no_grad()
            def w_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs):
                prev_in, prev_blk = state["in_diff_transformer"], state["cur_diff_block"]
                state["in_diff_transformer"] = True
                state["cur_diff_block"] = 0
                try:
                    return orig_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs)
                finally:
                    state["in_diff_transformer"], state["cur_diff_block"] = prev_in, prev_blk

            @torch.no_grad()
            def w_flash_sa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
                if not state["in_diff_transformer"]:
                    return orig_flash_sa(
                        q, k, v, mask, pair_logits, backend,
                        mask_mode=mask_mode, bias_rows=bias_rows, query_band_rows=query_band_rows,
                    )
                blk_idx = int(state["cur_diff_block"])
                state["cur_diff_block"] = blk_idx + 1
                lead, tokens, heads = q.shape[:-3], int(q.shape[-3]), int(q.shape[-2])
                orig_dtype = v.dtype
                work_dt = torch.bfloat16 if diff_use_bf16 else torch.float32
                to_bhtd = lambda t: t.reshape(-1, tokens, heads, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
                qh = to_bhtd(q.to(work_dt)).contiguous()
                kh = to_bhtd(k.to(work_dt)).contiguous()
                vh = to_bhtd(v.to(work_dt)).contiguous()
                b_cnt = int(qh.shape[0])
                km_bt = (mask != 0).reshape(-1, tokens).expand(b_cnt, tokens)

                if isinstance(pair_logits, torch.Tensor):
                    exact_bias = pair_logits
                elif bias_rows is not None:
                    q_band = int(query_band_rows or 64)
                    exact_bias = torch.empty((heads, tokens, tokens), device=q.device, dtype=torch.bfloat16)
                    for r0 in range(0, tokens, q_band):
                        r1 = min(r0 + q_band, tokens)
                        exact_bias[:, r0:r1, :].copy_(bias_rows(slice(r0, r1)).to(torch.bfloat16))
                else:
                    raise RuntimeError("Gate 95 AF3 diffusion hook requires pair_logits or bias_rows")

                if blk_idx not in diff_cache.lse_l:
                    diff_cache.add_block(blk_idx, exact_bias, valid_k=km_bt[0])
                    telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s

                high_noise = float(state["cur_diff_t_hat"]) > float(arm_obj.diff_noise_cutoff)
                b_fine = diff_cache.l_u2[blk_idx] if high_noise else exact_bias
                lse_l = None if diff_drop else diff_cache.lse_l[blk_idx]
                step_fi, step_fc, step_cm, step_ff = _step_routing_for_block(blk_idx, b_cnt, high_noise)
                if diff_drop:
                    k_bar = v_bar = None
                else:
                    k_bar, v_bar, _ = compute_block_kv_means_fast(kh, vh, km_bt, block_size=arm_obj.diff_k_blk)

                out_bh = fast_multipole_flash_attention(
                    qh,
                    kh,
                    vh,
                    b_fine,
                    k_bar,
                    v_bar,
                    lse_l,
                    step_fi,
                    step_fc,
                    None if diff_drop else step_cm,
                    km_bt,
                    scale=1.0,  # AF3 self_attention pre-scales q by head_dim**-0.5
                    q_block_size=arm_obj.diff_q_blk,
                    k_block_size=arm_obj.diff_k_blk,
                    drop_cold=diff_drop,
                    batch_group=None,
                    allow_tf32=attention_ops._tf32_allowed(),
                )
                if diff_drop:
                    telemetry["diff_drop_calls"] += 1
                else:
                    telemetry["diff_multipole_calls"] += 1
                telemetry["diff_high_noise_calls" if high_noise else "diff_low_noise_calls"] += 1
                telemetry["_diff_fine_frac_sum"] += step_ff
                telemetry["_diff_fine_frac_count"] += 1
                return out_bh.permute(0, 2, 1, 3).reshape(*lead, tokens, heads * vh.shape[-1]).to(orig_dtype)

            patches.extend(
                [
                    (af3_diff, "diffusion_static", w_af3_static),
                    (af3_diff, "diffusion_head", w_af3_dh),
                    (af3_diff, "diffusion_transformer", w_af3_dt),
                    (attention_ops, "flash_self_attention", w_flash_sa),
                ]
            )
        else:
            orig_b2_dcond = boltz2_dm.diffusion_conditioning
            orig_b2_denoise = boltz2_dm.denoise
            orig_b2_tt = boltz2_dm.token_transformer
            orig_b2_apb = boltz2_atom.attention_pair_bias

            @torch.no_grad()
            def w_b2_dcond(params, s_trunk, z_trunk, relative_position_encoding, feats, *args, **kwargs):
                cond = orig_b2_dcond(params, s_trunk, z_trunk, relative_position_encoding, feats, *args, **kwargs)
                valid_k = feats["token_pad_mask"][0].to(device=cond.q.device, dtype=torch.bool)
                diff_cache.precompute_from_boltz2_cond(cond, valid_k=valid_k)
                telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s
                return cond

            @torch.no_grad()
            def w_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs):
                state["diff_call_idx"] = int(state["diff_call_idx"]) + 1
                t_hat = gate92.extract_noise_level(sigma)
                state["cur_diff_t_hat"] = t_hat

                if t_hat > float(arm_obj.diff_noise_cutoff):
                    state["step_3d_qmask"] = None
                    telemetry["diff_high_noise_cdist_skipped"] += 1
                else:
                    prev_c = state["prev_centroids_by_slot"].get(0)
                    if prev_c is not None:
                        c_cur, tv_cur = prev_c
                    else:
                        c_cur, tv_cur = boltz2_dm.token_centroids_3d(noised.detach(), feats)
                    state["step_3d_qmask"] = compute_3d_contact_qblk_mask(
                        c_cur,
                        tv_cur,
                        q_block_size=arm_obj.diff_q_blk,
                        k_block_size=arm_obj.diff_k_blk,
                        r_cut=arm_obj.diff_r_cut,
                    )

                denoised = orig_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs)
                c_next, tv_next = boltz2_dm.token_centroids_3d(denoised.detach(), feats)
                state["prev_centroids_by_slot"][0] = (c_next, tv_next)
                return denoised

            @torch.no_grad()
            def w_b2_tt(p, a, s, cond, mask, *, multiplicity: int, packed_logit_blocks=None):
                if packed_logit_blocks is not None:
                    return orig_b2_tt(p, a, s, cond, mask, multiplicity=multiplicity, packed_logit_blocks=packed_logit_blocks)
                prev_in, prev_blk = state["in_diff_transformer"], state["cur_diff_block"]
                state["in_diff_transformer"] = True
                high_noise = float(state["cur_diff_t_hat"]) > float(arm_obj.diff_noise_cutoff)
                try:
                    for layer in range(int(cond.fold.num_layers)):
                        state["cur_diff_block"] = layer
                        bias = _USE_CACHED_U2_BIAS if (high_noise and layer in diff_cache.l_u2) else cond.layer_bias(layer)
                        a = boltz2_dm.diffusion_transformer_layer(
                            p.child(f"layers.{layer}"), a, s, bias, mask,
                            num_heads=cond.num_heads, multiplicity=multiplicity, attention_backend=cond.backend,
                        )
                    return a
                finally:
                    state["in_diff_transformer"], state["cur_diff_block"] = prev_in, prev_blk

            @torch.no_grad()
            def w_b2_apb(p, s, bias, key_mask, k_in, *, num_heads: int, multiplicity: int = 1, attention_backend: str = "torch"):
                if not state["in_diff_transformer"]:
                    return orig_b2_apb(
                        p, s, bias, key_mask, k_in,
                        num_heads=num_heads, multiplicity=multiplicity, attention_backend=attention_backend,
                    )
                blk_idx = int(state["cur_diff_block"])
                batch_sz, width = int(s.shape[0]), int(s.shape[-1])
                head_dim = width // int(num_heads)
                work_dt = torch.bfloat16 if diff_use_bf16 else torch.float32
                q_bhtd = (
                    boltz2_atom._linear(p, "proj_q", s, bias=True)
                    .view(batch_sz, -1, num_heads, head_dim)
                    .permute(0, 2, 1, 3)
                    .to(work_dt)
                    .contiguous()
                )
                k_bhtd = (
                    boltz2_atom._linear(p, "proj_k", k_in)
                    .view(batch_sz, -1, num_heads, head_dim)
                    .permute(0, 2, 1, 3)
                    .to(work_dt)
                    .contiguous()
                )
                v_raw = boltz2_atom._linear(p, "proj_v", k_in)
                v_dtype = v_raw.dtype
                v_bhtd = v_raw.view(batch_sz, -1, num_heads, head_dim).permute(0, 2, 1, 3).to(work_dt).contiguous()
                g = torch.sigmoid(boltz2_atom._linear(p, "proj_g", s))

                tokens = int(q_bhtd.shape[2])
                km_bt = (key_mask != 0).reshape(batch_sz, tokens)
                if blk_idx not in diff_cache.lse_l:
                    if not isinstance(bias, torch.Tensor):
                        raise RuntimeError(f"Boltz-2 layer {blk_idx} missing precomputed cache")
                    diff_cache.add_block(blk_idx, bias[0].permute(2, 0, 1).contiguous(), valid_k=km_bt[0])
                    telemetry["diff_lse_precompute_s"] = diff_cache.precompute_s

                high_noise = float(state["cur_diff_t_hat"]) > float(arm_obj.diff_noise_cutoff)
                if high_noise or bias is _USE_CACHED_U2_BIAS:
                    b_fine = diff_cache.l_u2[blk_idx]
                else:
                    b_fine = bias[0].permute(2, 0, 1) if bias.shape[0] == 1 else bias.permute(0, 3, 1, 2)
                lse_l = None if diff_drop else diff_cache.lse_l[blk_idx]
                step_fi, step_fc, step_cm, step_ff = _step_routing_for_block(blk_idx, batch_sz, high_noise)
                if diff_drop:
                    k_bar = v_bar = None
                else:
                    k_bar, v_bar, _ = compute_block_kv_means_fast(k_bhtd, v_bhtd, km_bt, block_size=arm_obj.diff_k_blk)

                out_bh = fast_multipole_flash_attention(
                    q_bhtd,
                    k_bhtd,
                    v_bhtd,
                    b_fine,
                    k_bar,
                    v_bar,
                    lse_l,
                    step_fi,
                    step_fc,
                    None if diff_drop else step_cm,
                    km_bt,
                    scale=head_dim**-0.5,
                    q_block_size=arm_obj.diff_q_blk,
                    k_block_size=arm_obj.diff_k_blk,
                    drop_cold=diff_drop,
                    batch_group=None,
                    allow_tf32=boltz2_atom._tf32_allowed(),
                )
                o = out_bh.permute(0, 2, 1, 3).to(v_dtype).reshape(batch_sz, tokens, width)
                if diff_drop:
                    telemetry["diff_drop_calls"] += 1
                else:
                    telemetry["diff_multipole_calls"] += 1
                telemetry["diff_high_noise_calls" if high_noise else "diff_low_noise_calls"] += 1
                telemetry["_diff_fine_frac_sum"] += step_ff
                telemetry["_diff_fine_frac_count"] += 1
                return boltz2_atom._linear(p, "proj_o", g * o)

            patches.extend(
                [
                    (boltz2_dm, "diffusion_conditioning", w_b2_dcond),
                    (boltz2_dm, "denoise", w_b2_denoise),
                    (boltz2_dm, "token_transformer", w_b2_tt),
                    (boltz2_atom, "attention_pair_bias", w_b2_apb),
                ]
            )

    try:
        with _patched_attrs(patches):
            yield
    finally:
        diff_cache.clear()
        state["prev_centroids_by_slot"].clear()
        finalize_gate95_telemetry(telemetry)


# ------------------------------------------------------------------ Stage: microbench (Paired GPU Operator Timing)


def _time_cuda_fn(fn, *, warmup: int = 5, repeats: int = 15) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(repeats):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        fn()
        e_ev.record()
        torch.cuda.synchronize()
        times_ms.append(float(s_ev.elapsed_time(e_ev)))
    med = float(statistics.median(times_ms))
    lo, hi = min(times_ms), max(times_ms)
    spread_pct = ((hi - lo) / med * 100.0) if med > 0 else 0.0
    return {
        "median_ms": round(med, 4),
        "min_ms": round(lo, 4),
        "max_ms": round(hi, 4),
        "spread_pct": round(spread_pct, 2),
        "repeats": repeats,
    }


@torch.no_grad()
def _bench_triattn_n(n: int, device: torch.device, gen: torch.Generator) -> dict[str, Any]:
    b_band, heads, dim = 64, 4, 32
    n_bands = max(1, math.ceil(n / b_band))
    q = (torch.randn((b_band, heads, n, dim), generator=gen) * 0.4).to(device=device, dtype=torch.bfloat16)
    k = (torch.randn((b_band, heads, n, dim), generator=gen) * 0.4).to(device=device, dtype=torch.bfloat16)
    v = (torch.randn((b_band, heads, n, dim), generator=gen) * 0.8).to(device=device, dtype=torch.bfloat16)
    bias = (torch.randn((heads, n, n), generator=gen) * 1.5).to(device=device, dtype=torch.bfloat16)
    bias_t = bias.transpose(-1, -2)
    km = torch.ones((b_band, n), device=device, dtype=torch.bool)
    km_u8 = km.to(torch.uint8)
    out = torch.empty_like(q)
    scale = dim**-0.5

    t_cute = _time_cuda_fn(
        lambda: flash_attention(
            q, k, v, bias=bias[None].expand(b_band, heads, n, n), key_mask=km,
            mask_mode="where", backend="cute", out=out, batch_group=DEFAULT_BATCH_GROUP,
        )
    )
    t_triton_dense = _time_cuda_fn(
        lambda: flash_attention(
            q, k, v, bias=bias[None].expand(b_band, heads, n, n), key_mask=km,
            mask_mode="where", backend="triton", out=out, batch_group=DEFAULT_BATCH_GROUP,
        )
    )
    valid_m = torch.ones((math.ceil(n / 32),), device=device, dtype=torch.bool)

    def _layer_prep():
        b_c = bias_t.contiguous()
        lse = compute_block_lse_fast(b_c, valid_k=km[0], block_size=32)
        lq_tmp = compute_qblk_lse_fast(lse, q_block_size=64)
        return route_lse_only_shared(lq_tmp, valid_m, q_len=n, k_len=n, q_block_size=64, k_block_size=32, fine_frac=0.15)

    t_prep = _time_cuda_fn(_layer_prep)
    bias_c = bias_t.contiguous()
    lse_b = compute_block_lse_fast(bias_c, valid_k=km[0], block_size=32)
    lq = compute_qblk_lse_fast(lse_b, q_block_size=64)
    a_lo = torch.clamp((torch.arange(b_band, device=device, dtype=torch.int32) - 16) // 32, min=0)
    a_hi = torch.clamp((torch.arange(b_band, device=device, dtype=torch.int32) + 16) // 32, max=math.ceil(n / 32) - 1)

    row_entry: dict[str, Any] = {
        "n": int(n),
        "band_rows": b_band,
        "n_bands_per_layer": n_bands,
        "dense_cute_ms": t_cute["median_ms"],
        "dense_cute_spread_pct": t_cute["spread_pct"],
        "dense_triton_ms": t_triton_dense["median_ms"],
        "layer_lse_route_ms": t_prep["median_ms"],
        "amortized_prep_ms": round(t_prep["median_ms"] / n_bands, 4),
        "variants": {},
    }
    for frac in (0.10, 0.15, 0.20):
        fi, fc, cm, _, eff_ff = route_lse_only_shared(
            lq, valid_m, q_len=n, k_len=n, q_block_size=64, k_block_size=32, fine_frac=frac, anchor_w=16
        )

        def _run_mp(fi_=fi, fc_=fc, cm_=cm):
            kb_t, vb_t, _ = compute_block_kv_means_fast(k, v, km_u8, block_size=32)
            fast_multipole_flash_attention_triton(
                q, k, v, bias_c, kb_t, vb_t, lse_b, fi_, fc_, cm_, km_u8,
                scale=scale, q_block_size=64, k_block_size=32, drop_cold=False,
                row_anchor_lo=a_lo, row_anchor_hi=a_hi, batch_group=DEFAULT_BATCH_GROUP, out=out,
            )

        t_mp = _time_cuda_fn(_run_mp)
        tot_ms = t_mp["median_ms"] + t_prep["median_ms"] / n_bands
        row_entry["variants"][f"multipole_{int(frac * 100)}"] = {
            "eff_fine_frac": round(eff_ff, 4),
            "band_ms": t_mp["median_ms"],
            "total_amortized_ms": round(tot_ms, 4),
            "spread_pct": t_mp["spread_pct"],
            "speedup_vs_cute": round(t_cute["median_ms"] / tot_ms, 3),
            "speedup_vs_triton_dense": round(t_triton_dense["median_ms"] / tot_ms, 3),
        }
    return row_entry


@torch.no_grad()
def _bench_diff_n(n: int, device: torch.device, gen: torch.Generator) -> dict[str, Any]:
    bd, hd_cnt, dd = 5, 16, 48
    qf = (torch.randn((bd, hd_cnt, n, dd), generator=gen) * 0.4).to(device=device, dtype=torch.float32)
    kf = (torch.randn((bd, hd_cnt, n, dd), generator=gen) * 0.4).to(device=device, dtype=torch.float32)
    vf = (torch.randn((bd, hd_cnt, n, dd), generator=gen) * 0.8).to(device=device, dtype=torch.float32)
    qb_t, kb_t, vb_t = qf.to(torch.bfloat16), kf.to(torch.bfloat16), vf.to(torch.bfloat16)
    bd_bias = (torch.randn((hd_cnt, n, n), generator=gen) * 1.5).to(device=device, dtype=torch.bfloat16)
    kmd = torch.ones((bd, n), device=device, dtype=torch.bool)
    kmd_u8 = kmd.to(torch.uint8)
    out_f = torch.empty_like(qf)
    out_b = torch.empty_like(qb_t)
    d_scale = dd**-0.5

    t_diff_cute = _time_cuda_fn(
        lambda: flash_attention(
            qf, kf, vf, bias=bd_bias[None].expand(bd, hd_cnt, n, n), key_mask=kmd,
            mask_mode="additive", scale=d_scale, backend="cute", out=out_f, allow_tf32=True,
        )
    )
    t_diff_triton = _time_cuda_fn(
        lambda: flash_attention(
            qf, kf, vf, bias=bd_bias[None].expand(bd, hd_cnt, n, n), key_mask=kmd,
            mask_mode="additive", scale=d_scale, backend="triton", out=out_f, allow_tf32=True,
        )
    )
    lse_d = compute_block_lse_fast(bd_bias, valid_k=kmd[0], block_size=16)
    lq_d = compute_qblk_lse_fast(lse_d, q_block_size=32)
    vm_d = torch.ones((math.ceil(n / 16),), device=device, dtype=torch.bool)

    d_entry: dict[str, Any] = {
        "n": int(n),
        "batch": bd,
        "heads": hd_cnt,
        "head_dim": dd,
        "dense_cute_fp32_ms": t_diff_cute["median_ms"],
        "dense_triton_fp32_ms": t_diff_triton["median_ms"],
        "variants": {},
    }
    for frac in (0.12, 0.16):
        fi_d, fc_d, cm_d, _, eff_ff_d = route_lse_only_shared(
            lq_d, vm_d, q_len=n, k_len=n, q_block_size=32, k_block_size=16, fine_frac=frac, anchor_w=0
        )
        for tag, q_in, k_in, v_in, o_in in (
            (f"multipole_{int(frac * 100)}_fp32", qf, kf, vf, out_f),
            (f"multipole_{int(frac * 100)}_bf16", qb_t, kb_t, vb_t, out_b),
        ):

            def _run_d(qi=q_in, ki=k_in, vi=v_in, oi=o_in, fi_=fi_d, fc_=fc_d, cm_=cm_d):
                kb_m, vb_m, _ = compute_block_kv_means_fast(ki, vi, kmd_u8, block_size=16)
                fast_multipole_flash_attention_triton(
                    qi, ki, vi, bd_bias, kb_m, vb_m, lse_d, fi_, fc_, cm_, kmd_u8,
                    scale=d_scale, q_block_size=32, k_block_size=16, drop_cold=False,
                    batch_group=None, allow_tf32=True, out=oi,
                )

            td = _time_cuda_fn(_run_d)
            d_entry["variants"][tag] = {
                "eff_fine_frac": round(eff_ff_d, 4),
                "median_ms": td["median_ms"],
                "spread_pct": td["spread_pct"],
                "speedup_vs_cute_fp32": round(t_diff_cute["median_ms"] / td["median_ms"], 3),
                "speedup_vs_triton_fp32": round(t_diff_triton["median_ms"] / td["median_ms"], 3),
            }
    return d_entry


@torch.no_grad()
def run_stage_microbench(
    device_str: str = "cuda:0",
    *,
    lengths: Sequence[int] = (2048, 4096),
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Paired GPU operator timing comparing Dense CuTe/PyTorch baselines vs. Fast Multipole (all overhead included)."""
    device = torch.device(device_str)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("--stage microbench requires a CUDA GPU")

    gen = torch.Generator(device="cpu").manual_seed(9501)
    triattn_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []

    for n in lengths:
        triattn_rows.append(_bench_triattn_n(int(n), device, gen))
        torch.cuda.empty_cache()
        diff_rows.append(_bench_diff_n(int(n), device, gen))
        torch.cuda.empty_cache()

    res = {
        "gate": "gate95_microbench",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "triattn": triattn_rows,
        "diffusion_token_attn": diff_rows,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate95_microbench.json", res)
        md = _render_microbench_md(res)
        (out_dir / "gate95_microbench.md").write_text(md, encoding="utf-8")
    return res


def _render_microbench_md(res: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 95 Paired GPU Operator Microbench (Dense CuTe vs. Fast Bias-LSE Multipole)",
        "",
        f"- Commit: `{res['commit']}` | Host: `{res['hostname']}` | GPU: `{res['gpu_name']}`",
        "",
        "## Trunk `TriAttn` (`B=64` band, `H=4`, `D=32`, `BF16`, `64x32` tile, `batch_group=8`, amortized `LSE_B` + routing)",
        "",
        "| N | Dense CuTe (ms) | Dense Triton (ms) | Layer Prep (ms / amort ms) | Variant | Eff Fine | Total Amort (ms) | vs CuTe | vs Dense Triton |",
        "| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in res["triattn"]:
        for vname, vd in r["variants"].items():
            lines.append(
                f"| {r['n']} | {r['dense_cute_ms']:.3f} | {r['dense_triton_ms']:.3f} | "
                f"{r['layer_lse_route_ms']:.3f} / {r['amortized_prep_ms']:.4f} | `{vname}` | "
                f"{vd['eff_fine_frac']:.3f} | {vd['total_amortized_ms']:.3f} | **{vd['speedup_vs_cute']:.2f}x** | "
                f"{vd['speedup_vs_triton_dense']:.2f}x |"
            )
    lines.extend(
        [
            "",
            "## Diffusion `TokenAttn` (`B=5`, `H=16`, `D=48`, `32x16` tile, includes `kv_mean`)",
            "",
            "| N | Dense CuTe FP32 (ms) | Dense Triton FP32 (ms) | Variant | Eff Fine | Median (ms) | vs CuTe FP32 | vs Dense Triton |",
            "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in res["diffusion_token_attn"]:
        for vname, vd in r["variants"].items():
            lines.append(
                f"| {r['n']} | {r['dense_cute_fp32_ms']:.3f} | {r['dense_triton_fp32_ms']:.3f} | "
                f"`{vname}` | {vd['eff_fine_frac']:.3f} | {vd['median_ms']:.3f} | **{vd['speedup_vs_cute_fp32']:.2f}x** | "
                f"{vd['speedup_vs_triton_fp32']:.2f}x |"
            )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Stage: worker, fold & score


def run_worker_fold(args: argparse.Namespace) -> int:
    arm_obj = GATE95_ARM_MAP[args.worker_arm]
    model_name = args.worker_model
    gate80.validate_models((model_name,))
    dir_arm = gate94._dir_arm_label(arm_obj.name)
    args.model = model_name
    args.release = getattr(args, "release", "preview2")
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    sig: dict[str, Any] = {
        "gate": "gate95_fast_multipole",
        "model": model_name,
        "arm": arm_obj.name,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
    }
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate95-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate95_arm": arm_obj.name,
        "gate95_config": arm_obj.__dict__,
        "pure_bf16_compute": True,
        "nvfp4_enabled": False,
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": gpu_name,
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
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_record["tokens"] = int(tokens_actual)

        tracker = e2e_driver._PhaseTracker(device)
        telemetry = new_gate95_telemetry()
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate95_fast_multipole(
            arm_obj, model_name=model_name, telemetry=telemetry, samples_expected=int(args.samples)
        ):
            out = gate92._run_fold_forward(
                model_name,
                params,
                config,
                batch,
                args,
                recycles=int(args.recycles),
                steps=int(args.steps),
                samples=int(args.samples),
                tracker=tracker,
            )

        gate94._sync(device)
        clean_tel = finalize_gate95_telemetry(telemetry)
        verify_gate95_telemetry(arm_obj, clean_tel, require_both_noise_regimes=(int(args.steps) >= 20))

        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 95 Fast Multipole forward")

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
        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        all_alloc = [float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None]
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phases": norm_phases,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate95_telemetry": clean_tel,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "fit", "config_signature": sig, "record_path": str(record_path)},
        )
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        bench_driver._write_json_atomic(
            record_path,
            {**base_record, "status": status, "failure_class": fclass, "first_error_line": fline, "coords_finite": False},
        )
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": status, "failure_class": fclass, "first_error_line": fline, "config_signature": sig},
        )
        print(f"GATE95_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage fold")
    folds_dir = args.out_dir / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir = gate94.resolve_ctrl_dir(args.ctrl_dir)
    ran: list[dict[str, Any]] = []
    skipped: list[str] = []

    for seed in seeds:
        for model_name in models:
            wl = bench_driver._effective_workload(args, model_name)
            for case in cases:
                bpath = case.batch_for(model_name)
                if bpath is None or not bpath.is_file():
                    skipped.append(f"{model_name}/{case.name}")
                    continue
                cell_arms = list(arms)
                if "ctrl_bf16" not in cell_arms:
                    rel_ctrl = Path(model_name) / "control_bf16" / case.name / f"seed-{int(seed)}" / "record.json"
                    if not ((folds_dir / rel_ctrl).is_file() or (ctrl_dir is not None and (ctrl_dir / rel_ctrl).is_file())):
                        cell_arms = ["ctrl_bf16", *cell_arms]

                for arm_name in cell_arms:
                    dir_arm = gate94._dir_arm_label(arm_name)
                    cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(seed)}"
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--stage", "worker",
                        "--worker-model", model_name,
                        "--worker-arm", arm_name,
                        "--seed", str(int(seed)),
                        "--worker-case", case.name,
                        "--worker-pdb-id", case.pdb_id or "",
                        "--worker-tokens", str(case.tokens),
                        "--worker-batch", str(bpath),
                        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                        "--worker-cell-dir", str(cell_dir),
                        "--recycles", str(wl["recycles"]),
                        "--steps", str(wl["steps"]),
                        "--samples", str(wl["samples"]),
                        "--band-rows", str(args.band_rows),
                        "--trimul-band", str(args.trimul_band),
                        "--device", str(args.device),
                        "--backend", str(args.backend),
                        "--out-dir", str(args.out_dir),
                    ]
                    if args.weights is not None:
                        cmd.extend(["--weights", str(args.weights)])
                    if args.resume:
                        cmd.append("--resume")
                    timeout_s = None if int(args.cell_timeout_s) <= 0 else float(args.cell_timeout_s)
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
                        rc, out_txt, err_txt = int(proc.returncode), proc.stdout or "", proc.stderr or ""
                    except subprocess.TimeoutExpired as exc:
                        rc = 124
                        out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                        err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    (cell_dir / "stdout.log").write_text(out_txt, encoding="utf-8")
                    (cell_dir / "stderr.log").write_text(err_txt, encoding="utf-8")
                    print(f"[gate95-fold] {model_name}/{arm_name}/{case.name}/seed-{seed}: rc={rc}", flush=True)
                    ran.append({"model": model_name, "arm": arm_name, "case": case.name, "seed": int(seed), "returncode": rc})

    manifest = {
        "gate": "gate95",
        "stage": "fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "ctrl_dir": None if ctrl_dir is None else str(ctrl_dir),
        "models": list(models),
        "arms": list(arms),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "ran": ran,
        "skipped_missing_batch": skipped,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate95_fold_manifest.json", manifest)
    return manifest


def render_gate95_report(doc: Mapping[str, Any]) -> str:
    """Render Gate 95 L3 + Phase Runtime + Telemetry Markdown report."""
    report = gate80.render_multiseed_report(doc)
    rows = doc.get("rows") or []
    report += "\n## Gate 95 Wall Time, Phase Breakdown & Peak VRAM (Per Cell/Seed)\n\n"
    report += "| Cell | Seed | Arm | Cold (s) | E2E vs Ctrl | Trunk (s) | Diff (s) | Heads (s) | Alloc (GiB) | Resv (GiB) | TM | lDDT | Bonds |\n"
    report += "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    for r in rows:
        arm_lbl = r.get("gate79_arm") or r.get("arm")
        report += (
            f"| `{r['model']}/{r['case']}` | {r['seed']} | `{arm_lbl}` | "
            f"{gate94._fmt_opt(r.get('cold_s'), 1)} | {gate94._fmt_opt(r.get('speedup_vs_control'), 2)}x | "
            f"{gate94._fmt_opt(r.get('trunk_s'), 1)} | {gate94._fmt_opt(r.get('diffusion_s'), 1)} | "
            f"{gate94._fmt_opt(r.get('heads_s'), 1)} | {gate94._fmt_opt(r.get('peak_allocated_gib'), 2)} | "
            f"{gate94._fmt_opt(r.get('peak_reserved_gib'), 2)} | {gate94._fmt_opt(r.get('tm_score'), 4)} | "
            f"{gate94._fmt_opt(r.get('lddt'), 4)} | {r.get('bond_outliers_top')} |\n"
        )

    tel_rows = doc.get("gate95_telemetry") or []
    if tel_rows:
        report += "\n## Gate 95 Hook Telemetry (MXFP8 Z_hi P3 & Hybrid Diffusion)\n\n"
        report += (
            "| Cell | Seed | Arm | Tri Drop/MP | MXFP8 Z_hi | Tri Fine | Diff Drop/MP | High/Low | "
            "High cdist Skipped | Diff Fine | Diff LSE Prep (s) |\n"
        )
        report += "| --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |\n"
        for t in tel_rows:
            report += (
                f"| `{t['model']}/{t['case']}` | {t['seed']} | `{t['arm']}` | "
                f"{t.get('triattn_drop_calls', 0)}/{t.get('triattn_multipole_calls', 0)} | "
                f"{t.get('triattn_mxfp8_z_hi_calls', 0)} | {gate94._fmt_opt(t.get('triattn_mean_fine_frac'), 4)} | "
                f"{t.get('diff_drop_calls', 0)}/{t.get('diff_multipole_calls', 0)} | "
                f"{t.get('diff_high_noise_calls', 0)}/{t.get('diff_low_noise_calls', 0)} | "
                f"{t.get('diff_high_noise_cdist_skipped', 0)} | {gate94._fmt_opt(t.get('diff_mean_fine_frac'), 4)} | "
                f"{gate94._fmt_opt(t.get('diff_lse_precompute_s'), 2)} |\n"
            )
    return report


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage score")
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (args.out_dir / "l3_folds")
    ctrl_dir = gate94.resolve_ctrl_dir(args.ctrl_dir)
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"--folds-dir does not exist: {folds_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(gate94._dir_arm_label(a) for a in score_arms))
    stage_root = args.out_dir / "_score_stage"
    src_map = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=list(models),
        arms=dir_arms,
        cases=cases,
        seeds=tuple(int(s) for s in seeds),
        usalign_bin=str(args.usalign),
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )
    kept_rows: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            arm_label = rec.get("gate95_arm", rec.get("gate94_arm", rec.get("gate79_arm", row.get("arm"))))
            row["gate79_arm"] = arm_label
            phases = rec.get("phases") or {}
            for pkey, rkey in (("trunk", "trunk_s"), ("diffusion", "diffusion_s"), ("heads", "heads_s")):
                pv = phases.get(pkey)
                if isinstance(pv, Mapping) and pv.get("seconds") is not None:
                    row[rkey] = float(pv["seconds"])
            tel = rec.get("gate95_telemetry")
            if isinstance(tel, Mapping) and tel:
                row["gate95_telemetry"] = dict(tel)
                telemetry_rows.append({"model": row["model"], "case": row["case"], "seed": row["seed"], "arm": arm_label, **tel})
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    doc = {
        **agg,
        "gate95_telemetry": telemetry_rows,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "ctrl_dir": None if ctrl_dir is None else str(ctrl_dir),
        "models": list(models),
        "arms": list(score_arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate95_l3_summary.json", doc)
    (args.out_dir / "gate95_l3_report.md").write_text(render_gate95_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (CPU Self-Check + CUDA Parity)


@torch.no_grad()
def _run_cuda_parity_suite(device: torch.device) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(9599)
    cases: list[dict[str, Any]] = []
    all_ok = True

    configs = [
        # (B, H, N, D, q_blk, k_blk, dtype, drop_cold, use_anchor, grouped, transpose_b)
        (10, 4, 77, 32, 64, 32, torch.bfloat16, False, True, True, True),
        (10, 4, 77, 32, 64, 32, torch.bfloat16, True, True, True, False),
        (12, 4, 256, 32, 64, 32, torch.bfloat16, False, True, True, True),
        (5, 4, 77, 48, 32, 16, torch.bfloat16, False, False, False, False),
        (5, 4, 77, 48, 32, 16, torch.float32, False, False, False, False),
        (5, 4, 256, 48, 32, 16, torch.float32, False, False, False, False),
        (5, 4, 77, 48, 16, 16, torch.float32, True, False, False, False),
    ]
    for b_cnt, h_cnt, n_len, dim, qb, kb, dtype, drop_c, use_anc, grouped, trans_b in configs:
        q = (torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.4).to(device=device, dtype=dtype)
        k = (torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.4).to(device=device, dtype=dtype)
        v = (torch.randn((b_cnt, h_cnt, n_len, dim), generator=gen) * 0.8).to(device=device, dtype=dtype)
        b_raw = (torch.randn((h_cnt, n_len, n_len), generator=gen) * 1.5).to(device=device, dtype=dtype)
        b_fine = b_raw.transpose(-1, -2) if trans_b else b_raw

        km = torch.ones((b_cnt, n_len), device=device, dtype=torch.bool)
        km[:, max(1, n_len - 5) :] = False
        km[b_cnt - 1, :] = False  # fully masked row

        # 1. Verify fused _block_lse_fwd vs PyTorch reference.
        lse_tri = compute_block_lse_fast(b_fine, valid_k=km[0], block_size=kb)
        lse_ref = gate94.compute_block_lse_fp32(b_fine, valid_k=km[0], block_size=kb)
        lse_fin = torch.isfinite(lse_ref)
        lse_err = float((lse_tri[lse_fin] - lse_ref[lse_fin]).abs().max().item()) if bool(lse_fin.any()) else 0.0

        # 2. Verify fused _kv_block_mean_fwd vs PyTorch reference.
        kb_tri, vb_tri, cnt_tri = compute_block_kv_means_fast(k, v, km, block_size=kb)
        kb_ref, vb_ref, cnt_ref = gate94.compute_block_kv_means(k, v, km, block_size=kb)
        kv_err = float(
            max(
                (kb_tri.float() - kb_ref.float()).abs().max().item(),
                (vb_tri.float() - vb_ref.float()).abs().max().item(),
            )
        )
        cnt_ok = bool(torch.equal(cnt_tri, cnt_ref))

        # 3. Verify _fast_multipole_flash_fwd (twice!) vs FP32 reference.
        lq = compute_qblk_lse_fast(lse_tri, q_block_size=qb)
        m_cnt = math.ceil(n_len / kb)
        vk_p = F.pad(km[0], (0, m_cnt * kb - n_len), value=False) if (m_cnt * kb > n_len) else km[0]
        vm = vk_p.reshape(m_cnt, kb).any(dim=-1)
        fi, fc, cm, _, _ = route_lse_only_shared(
            lq, vm, q_len=n_len, k_len=n_len, q_block_size=qb, k_block_size=kb, fine_frac=0.20, anchor_w=8 if use_anc else 0
        )
        if use_anc:
            r_idx = torch.linspace(0, n_len - 1, b_cnt, device=device).to(torch.int32)
            alo = torch.clamp((r_idx - 8) // kb, min=0)
            ahi = torch.clamp((r_idx + 8) // kb, max=m_cnt - 1)
        else:
            alo = ahi = None

        allow_tf32 = dtype != torch.float32
        bg = DEFAULT_BATCH_GROUP if grouped else None
        o1 = fast_multipole_flash_attention_triton(
            q, k, v, b_fine, None if drop_c else kb_tri, None if drop_c else vb_tri, None if drop_c else lse_tri,
            fi, fc, cm, km, scale=dim**-0.5, q_block_size=qb, k_block_size=kb, drop_cold=drop_c,
            row_anchor_lo=alo, row_anchor_hi=ahi, batch_group=bg, allow_tf32=allow_tf32,
        )
        o2 = fast_multipole_flash_attention_triton(
            q, k, v, b_fine, None if drop_c else kb_tri, None if drop_c else vb_tri, None if drop_c else lse_tri,
            fi, fc, cm, km, scale=dim**-0.5, q_block_size=qb, k_block_size=kb, drop_cold=drop_c,
            row_anchor_lo=alo, row_anchor_hi=ahi, batch_group=bg, allow_tf32=allow_tf32,
        )
        o_ref = fast_multipole_flash_attention_ref(
            q, k, v, b_fine, None if drop_c else kb_ref, None if drop_c else vb_ref, None if drop_c else lse_ref,
            fi, fc, cm, km, scale=dim**-0.5, q_block_size=qb, k_block_size=kb, drop_cold=drop_c,
            row_anchor_lo=alo, row_anchor_hi=ahi,
        )
        gate94._sync(device)

        rel_rmse = float((o2.float() - o_ref.float()).norm().item() / max(float(o_ref.float().norm().item()), 1e-12))
        tol = 2.5e-3 if dtype == torch.bfloat16 else 1.5e-4
        kv_tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        ok = bool(
            o2.isfinite().all().item()
            and torch.equal(o1, o2)
            and bool(torch.all(o2[b_cnt - 1] == 0.0).item())
            and cnt_ok
            and lse_err < 1e-4
            and kv_err < kv_tol
            and rel_rmse < tol
        )
        all_ok = all_ok and ok
        cases.append(
            {
                "shape": f"B{b_cnt}_H{h_cnt}_N{n_len}_D{dim}",
                "tiles": f"{qb}x{kb}",
                "dtype": str(dtype).replace("torch.", ""),
                "drop": drop_c,
                "anchor": use_anc,
                "grouped": grouped,
                "trans_b": trans_b,
                "lse_err": round(lse_err, 7),
                "kv_err": round(kv_err, 6),
                "rel_rmse": round(rel_rmse, 7),
                "passed": ok,
            }
        )
    return {"passed": all_ok, "num_cases": len(cases), "cases": cases}


@torch.no_grad()
def run_stage_check(device_str: str = "cpu", out_dir: Path | None = None) -> dict[str, Any]:
    device = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(9501)

    smem_checks: dict[str, int] = {}
    smem_ok = True
    for qb, kb, dim, dt in (
        (64, 32, 32, torch.bfloat16),
        (32, 32, 32, torch.bfloat16),
        (32, 16, 48, torch.bfloat16),
        (32, 16, 48, torch.float32),
        (16, 16, 48, torch.float32),
        (32, 16, 64, torch.bfloat16),
        (32, 16, 64, torch.float32),
    ):
        est = estimate_fast_multipole_smem_bytes(q_block=qb, k_block=kb, head_dim=dim, dtype=dt)
        smem_checks[f"q{qb}_k{kb}_d{dim}_{str(dt).replace('torch.', '')}"] = est
        if est > RTX_4090_SMEM_BYTES:
            smem_ok = False

    # Piecewise-constant exactness + row-anchor zero double-counting.
    b_c, h_c, n_c, d_c, qb_c, kb_c = 3, 3, 128, 32, 64, 32
    m_c = n_c // kb_c
    q_pc = torch.randn((b_c, h_c, n_c, d_c), generator=gen) * 0.4
    k_pc = (torch.randn((b_c, h_c, m_c, d_c), generator=gen) * 0.4).repeat_interleave(kb_c, dim=2)
    v_pc = (torch.randn((b_c, h_c, m_c, d_c), generator=gen) * 0.8).repeat_interleave(kb_c, dim=2)
    # Inject massive spike on row 1's anchor block (block 2: k=64..95) that is NOT in shared fine set!
    k_pc[1, :, 64:96, :] = torch.randn((h_c, 32, d_c), generator=gen) * 6.0
    v_pc[1, :, 64:96, :] = torch.randn((h_c, 32, d_c), generator=gen) * 12.0
    b_pc = torch.randn((h_c, n_c, n_c), generator=gen) * 2.0
    km_pc = torch.ones((b_c, n_c), dtype=torch.bool)
    k_bar, v_bar, _ = compute_block_kv_means_fast(k_pc, v_pc, km_pc, block_size=kb_c)
    lse_pc = compute_block_lse_fast(b_pc, valid_k=km_pc[0], block_size=kb_c)
    lq_pc = compute_qblk_lse_fast(lse_pc, q_block_size=qb_c)
    fi_pc, fc_pc, cm_pc, _, _ = route_lse_only_shared(
        lq_pc, torch.ones((m_c,), dtype=torch.bool), q_len=n_c, k_len=n_c,
        q_block_size=qb_c, k_block_size=kb_c, fine_frac=0.25, anchor_w=0,
    )
    alo_pc = torch.tensor([0, 2, 3], dtype=torch.int32)
    ahi_pc = torch.tensor([0, 2, 3], dtype=torch.int32)
    o_mp = fast_multipole_flash_attention_ref(
        q_pc, k_pc, v_pc, b_pc, k_bar, v_bar, lse_pc, fi_pc, fc_pc, cm_pc, km_pc,
        scale=d_c**-0.5, q_block_size=qb_c, k_block_size=kb_c, drop_cold=False,
        row_anchor_lo=alo_pc, row_anchor_hi=ahi_pc,
    )
    s_ex = torch.einsum("bhqd,bhkd->bhqk", q_pc, k_pc) * (d_c**-0.5) + b_pc[None]
    o_ex = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s_ex, dim=-1), v_pc)
    pc_rmse = float((o_mp - o_ex).norm().item() / max(float(o_ex.norm().item()), 1e-12))
    pc_ok = bool(pc_rmse < 1e-5)

    # Synthetic Trunk hook + MXFP8 Z_hi check (AF3 & Boltz-2, C=128 exercises exact shipping MXFP8 path!).
    n_pf, c_p, c_s = 32, 128, 32
    pair0 = (torch.randn((n_pf, n_pf, c_p), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    single0 = (torch.randn((n_pf, c_s), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    m1d_pf = torch.zeros(n_pf, dtype=torch.float32, device=device)
    m1d_pf[:28] = 1.0
    pm_pf = m1d_pf[:, None] * m1d_pf[None, :]
    pair0 = pair0 * pm_pf.unsqueeze(-1).to(torch.bfloat16)
    blocks_pf = [gate80._make_synthetic_pf_block(c_pair=c_p, c_single=c_s, heads=4, seed=9510 + i) for i in range(4)]
    if device.type == "cuda":
        blocks_pf = [gate90._move_tree_to_device(b, device) for b in blocks_pf]
    policy = FastPolicy(
        dtype=torch.bfloat16, backend="triton" if device.type == "cuda" else "torch", band_rows=16, trimul_band_rows=16
    )

    trunk_hooks: dict[str, bool] = {}
    for m_tag, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)):
        for arm_name in ("ctrl_bf16", "drop_triattn_lse10", "multipole_triattn_lse15_mxfp8"):
            tel = new_gate95_telemetry()
            with patch_gate95_fast_multipole(arm_name, model_name=m_tag, telemetry=tel, min_blocks=4):
                gp, gs = trunk_gpu.pairformer_stack(
                    blocks_pf, pair0.clone(), single0.clone(), pm_pf, m1d_pf, policy=policy, conventions=conv, inplace=False
                )
            clean_t = finalize_gate95_telemetry(tel)
            verify_gate95_telemetry(arm_name, clean_t)
            trunk_hooks[f"{m_tag}/{arm_name}"] = bool(gp.isfinite().all().item() and gs.isfinite().all().item())

    cuda_parity = _run_cuda_parity_suite(device) if device.type == "cuda" else None
    cuda_ok = True if cuda_parity is None else bool(cuda_parity["passed"])

    passed = bool(smem_ok and pc_ok and all(trunk_hooks.values()) and cuda_ok)
    res = {
        "gate": "gate95_check",
        "device": str(device),
        "passed": passed,
        "smem_budget": {"limit_bytes": RTX_4090_SMEM_BYTES, "configs": smem_checks, "passed": smem_ok},
        "piecewise_constant_anchor_exactness": {"rel_rmse": round(pc_rmse, 8), "passed": pc_ok},
        "trunk_hooks_c128_mxfp8": trunk_hooks,
        "cuda_triton_parity": cuda_parity,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate95_check_summary.json", res)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--seeds", default="1")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--backend", default="cute")
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-dir", type=Path, default=DEFAULT_CTRL_FOLDS_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/data/ccp4_monlib"))
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--microbench-lengths", default="2048,4096")
    p.add_argument("--out-dir", "--out", dest="out_dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")

    p.add_argument("--worker-model", default=None)
    p.add_argument("--worker-arm", default=None)
    p.add_argument("--worker-case", default=None)
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", default=None)
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-cell-dir", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        dev_str = args.device if (not str(args.device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(device_str=dev_str, out_dir=args.out_dir)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    if args.stage == "microbench":
        lengths = [int(x) for x in bench_driver.parse_csv_strings(args.microbench_lengths, flag_name="--microbench-lengths")]
        res = run_stage_microbench(device_str=args.device, lengths=lengths, out_dir=args.out_dir)
        print(_render_microbench_md(res), flush=True)
        return 0

    if args.stage == "worker":
        return run_worker_fold(args)

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    arms = validate_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))
    seeds = [int(s) for s in bench_driver.parse_csv_strings(args.seeds, flag_name="--seeds")]
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)

    if args.stage == "fold":
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested without available CUDA GPU")
        manifest = run_stage_fold(args, models, case_specs, arms, seeds)
        bad = [r for r in manifest["ran"] if int(r["returncode"]) != 0]
        print(f"[gate95-fold] complete (ran={len(manifest['ran'])}, failed={len(bad)})", flush=True)
        return 0 if not bad else 1

    run_stage_score(args, models, case_specs, arms, seeds)
    print(f"[gate95-score] complete -> {args.out_dir / 'gate95_l3_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
