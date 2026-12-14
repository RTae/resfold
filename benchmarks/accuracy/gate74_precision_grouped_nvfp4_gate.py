"""Gate 74: Precision-Grouped NVFP4 Compute, Recycle-Axis Progression, and Tiered Pair Storage Gate.

Standalone accuracy proof harness without editing ``src/`` or any existing tracked file.
Executes three linked tests across AlphaFold 3 (48 blocks, 11 passes) and Boltz-2 (64 blocks, 4 passes):

  - Test 1 (``--stage t1``): Precision-Grouped ``TriAttn`` L2 Unlock (30 canonical cells x 18 arms).
    Tests ``DiagTile`` parity (``BQ=64/128, BK=64``) and whether expanding ``Group H`` to diagonal plus
    top-k% high-score K-tiles (``FP8`` or ``BF16``) lets ``Group L`` (80-95% bulk K-tiles) run in
    1-limb ``NVFP4`` ``QKVP`` and clear 30/30 Rule 7 using a cheap non-oracle predictor.
  - Test 3 (``--stage t3``): ``DiagTile`` ``TriMul`` L2 Parity (8 arms) + Pairmixer 2D 64x64
    Frobenius-norm tile sparsity (6 arms + Lorenz/Gini audit) across all 30 canonical cells.
  - Test 2 (``--stage t2`` / ``--stage l3``): Unified 4-bit Storage + 4-bit Compute Emulated L3 Folds
    (2k_30gd AF3 + Boltz-2, 5x200, seed=1, bioir-0.2.2 CPU scoring) covering uniform ``de0_i4_t16_c1``,
    Tiered Split-Precision ``Z`` (``8b+4b`` Group H / ``4b+4b`` Group L), Recycle-Axis Progressive
    ``NVFP4`` (r <= R-3 in 1-limb NVFP4 -> r >= R-2 in FP8/INT8), and mandatory ``4b+0b`` guard.

All Level-3 accuracy folds emulate quantized compute and sublayer storage on a resident BF16 pair grid
to establish Level-2 and emulated Level-3 accuracy only (no Level-4 wall-time/VRAM deployment claim).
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
import fcntl  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate68_diag_compute_and_chain_probe as gate68  # noqa: E402
from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate71_blackwell_nvfp4_co_design as gate71  # noqa: E402
from benchmarks.accuracy import gate73_nvfp4_codesign_proof as gate73  # noqa: E402
from benchmarks.accuracy.attention_input_error import RULE_7_BAR  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    _bf16_ulp_noise,
    _fp32_attn,
    _null_mean,
    _patched_attrs,
    _project_trimul_slices,
    _ratio_record,
    _sampled_blocks,
    _trimul_epilogue,
    error_summary,
    per_vector_errors,
    quant_int8_sym,
)
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload  # noqa: E402
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    apply_channel_rotation,
    randomized_hadamard,
)
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    DEFAULT_AF3_RECYCLES,
    DEFAULT_BOLTZ2_RECYCLES,
    _StopAfterTrunkRecycles,
)
from benchmarks.accuracy.gate68_diag_compute_and_chain_probe import (  # noqa: E402
    diag_excised_triattn_lse,
    diag_excised_trimul_contraction,
)
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    quant_fp8_fp32scale_last,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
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
DEFAULT_SAMPLE_ROWS = 24
DEFAULT_CHUNK_ROWS = 128
C_PAIR = 128
TILE_SPATIAL = 16
INT4_QMAX = 7.0
INT8_QMAX = 127.0
SCALE_FLOOR = 1e-7

# Measured Gate 71A 8192^3 Blackwell sm_120 PRO 6000 Tensor Core GEMM rates vs BF16 (desk ceiling inputs).
SM120_RATE_BF16 = 1.0
SM120_RATE_FP8 = 1.916
SM120_RATE_NVFP4 = 3.422

# Canonical arm registries matching 74-precision-grouped-nvfp4-unlock-gate.md verbatim.
T1_ARMS: tuple[str, ...] = (
    "ctrl_qkv_fp8s_r32qk_w4",
    "ctrl_diagtile_fp8_bq64",
    "ctrl_diagtile_fp8_bq128",
    "ctrl_diagtile_fp8_strict_eq",
    "pos_ctrl_nvfp4_diag_only_w4",
    "pg_nvfp4_bf16_oracle_k05",
    "pg_nvfp4_bf16_oracle_k10",
    "pg_nvfp4_bf16_oracle_k15",
    "pg_nvfp4_bf16_oracle_k20",
    "pg_nvfp4_fp8_oracle_k15",
    "pg_nvfp4_fp8_oracle_k20",
    "pg_nvfp4_bf16_bias_k15",
    "pg_nvfp4_bf16_bias_k20",
    "pg_nvfp4_bf16_coarse_k10",
    "pg_nvfp4_bf16_coarse_k15",
    "pg_nvfp4_bf16_coarse_k20",
    "pg_nvfp4_fp8_coarse_k15",
    "pg_nvfp4_bf16_random_k20",
)

T1_NON_ORACLE_CANDIDATES: tuple[str, ...] = (
    "pg_nvfp4_bf16_bias_k15",
    "pg_nvfp4_bf16_bias_k20",
    "pg_nvfp4_bf16_coarse_k10",
    "pg_nvfp4_bf16_coarse_k15",
    "pg_nvfp4_bf16_coarse_k20",
    "pg_nvfp4_fp8_coarse_k15",
)

T3A_ARMS: tuple[str, ...] = (
    "ctrl_int8_1x64_w1",
    "diagtile_int8_1x64_64x64",
    "diagtile_int8_1x64_128x32",
    "diagtile_fp8_64x64",
    "diagtile_nvfp4_1limb_64x64",
    "diagtile_nvfp4_1limb_128x32",
    "diagtile_nvfp4_2limb_64x64",
    "pos_ctrl_raw_nvfp4_1limb",
)

T3B_ARMS: tuple[str, ...] = (
    "norm_sparse_bf16_g25",
    "norm_sparse_bf16_g50",
    "norm_sparse_bf16_g60",
    "norm_sparse_bf16_g75",
    "norm_sparse_nvfp4_g50",
    "norm_sparse_nvfp4_g75",
)

T2_ARMS: tuple[str, ...] = (
    "control_bf16",
    "pg_nvfp4_unified_de0_i4c1",
    "pg_nvfp4_unified_tiered_z",
    "recycle_prog_nvfp4_de0_i4c1",
    "pos_ctrl_z_4b0b_sublayer",
)

# Gate 75 active L3 arms (explicitly excludes retired pg_nvfp4_unified_tiered_z).
GATE75_ACTIVE_T2_ARMS: tuple[str, ...] = (
    "control_bf16",
    "recycle_prog_nvfp4_de0_i4c1",
    "pg_nvfp4_unified_de0_i4c1",
    "pos_ctrl_z_4b0b_sublayer",
)


@dataclass(frozen=True)
class T1ArmSpec:
    name: str
    bq: int = 64
    bk: int = 64
    width: int = 4
    strict_tile_eq: bool = False
    group_l_mode: str = "nvfp4_1limb"  # "nvfp4_1limb", "fp8", "exact"
    group_h_prec: str = "bf16"  # "bf16", "fp8", "exact"
    selector: str = "none"  # "none", "oracle_mass", "bias_max", "coarse_qk_plus_b", "random_tiles"
    top_k_frac: float = 0.0
    is_scalar_ctrl: bool = False


T1_ARM_SPECS: dict[str, T1ArmSpec] = {
    "ctrl_qkv_fp8s_r32qk_w4": T1ArmSpec("ctrl_qkv_fp8s_r32qk_w4", group_l_mode="fp8", is_scalar_ctrl=True),
    "ctrl_diagtile_fp8_bq64": T1ArmSpec("ctrl_diagtile_fp8_bq64", bq=64, bk=64, group_l_mode="fp8"),
    "ctrl_diagtile_fp8_bq128": T1ArmSpec("ctrl_diagtile_fp8_bq128", bq=128, bk=64, group_l_mode="fp8"),
    "ctrl_diagtile_fp8_strict_eq": T1ArmSpec(
        "ctrl_diagtile_fp8_strict_eq", bq=64, bk=64, strict_tile_eq=True, group_l_mode="fp8"
    ),
    "pos_ctrl_nvfp4_diag_only_w4": T1ArmSpec("pos_ctrl_nvfp4_diag_only_w4", is_scalar_ctrl=True),
    "pg_nvfp4_bf16_oracle_k05": T1ArmSpec("pg_nvfp4_bf16_oracle_k05", selector="oracle_mass", top_k_frac=0.05),
    "pg_nvfp4_bf16_oracle_k10": T1ArmSpec("pg_nvfp4_bf16_oracle_k10", selector="oracle_mass", top_k_frac=0.10),
    "pg_nvfp4_bf16_oracle_k15": T1ArmSpec("pg_nvfp4_bf16_oracle_k15", selector="oracle_mass", top_k_frac=0.15),
    "pg_nvfp4_bf16_oracle_k20": T1ArmSpec("pg_nvfp4_bf16_oracle_k20", selector="oracle_mass", top_k_frac=0.20),
    "pg_nvfp4_fp8_oracle_k15": T1ArmSpec(
        "pg_nvfp4_fp8_oracle_k15", group_h_prec="fp8", selector="oracle_mass", top_k_frac=0.15
    ),
    "pg_nvfp4_fp8_oracle_k20": T1ArmSpec(
        "pg_nvfp4_fp8_oracle_k20", group_h_prec="fp8", selector="oracle_mass", top_k_frac=0.20
    ),
    "pg_nvfp4_bf16_bias_k15": T1ArmSpec("pg_nvfp4_bf16_bias_k15", selector="bias_max", top_k_frac=0.15),
    "pg_nvfp4_bf16_bias_k20": T1ArmSpec("pg_nvfp4_bf16_bias_k20", selector="bias_max", top_k_frac=0.20),
    "pg_nvfp4_bf16_coarse_k10": T1ArmSpec("pg_nvfp4_bf16_coarse_k10", selector="coarse_qk_plus_b", top_k_frac=0.10),
    "pg_nvfp4_bf16_coarse_k15": T1ArmSpec("pg_nvfp4_bf16_coarse_k15", selector="coarse_qk_plus_b", top_k_frac=0.15),
    "pg_nvfp4_bf16_coarse_k20": T1ArmSpec("pg_nvfp4_bf16_coarse_k20", selector="coarse_qk_plus_b", top_k_frac=0.20),
    "pg_nvfp4_fp8_coarse_k15": T1ArmSpec(
        "pg_nvfp4_fp8_coarse_k15", group_h_prec="fp8", selector="coarse_qk_plus_b", top_k_frac=0.15
    ),
    "pg_nvfp4_bf16_random_k20": T1ArmSpec("pg_nvfp4_bf16_random_k20", selector="random_tiles", top_k_frac=0.20),
}

# Dedicated L3 DiagTile 1-limb NVFP4 spec (distinct from T1 scalar positive control pos_ctrl_nvfp4_diag_only_w4).
_L3_EXTRA_TRIATTN_SPECS: dict[str, T1ArmSpec] = {
    "diagtile_nvfp4_1limb_bq64": T1ArmSpec(
        "diagtile_nvfp4_1limb_bq64",
        bq=64,
        bk=64,
        width=4,
        strict_tile_eq=False,
        group_l_mode="nvfp4_1limb",
        group_h_prec="bf16",
        selector="none",
        top_k_frac=0.0,
        is_scalar_ctrl=False,
    ),
}


# ------------------------------------------------------------------ 1. Test 1: Precision-Grouped TriAttn


def build_triattn_diagtile_mask(
    n: int,
    row_pos: torch.Tensor,
    *,
    bq: int = 64,
    bk: int = 64,
    width: int = 4,
    strict_tile_eq: bool = False,
) -> torch.Tensor:
    """Return ``[R, n_qt, n_kt]`` bool mask of ``DiagTile`` tiles (q-k band, row-i self-key, and row-i self-query)."""
    dev = row_pos.device
    n_qt = math.ceil(n / bq)
    n_kt = math.ceil(n / bk)
    q0 = torch.arange(n_qt, device=dev) * bq
    q1 = (q0 + bq).clamp_max(n)
    k0 = torch.arange(n_kt, device=dev) * bk
    k1 = (k0 + bk).clamp_max(n)

    w = 0 if strict_tile_eq else int(width)
    q_lo = (q0 - w).clamp_min(0)
    q_hi = (q1 + w).clamp_max(n)
    qk_diag = (k0[None, :] < q_hi[:, None]) & (k1[None, :] > q_lo[:, None])  # [n_qt, n_kt]

    rp = row_pos.to(device=dev, dtype=torch.long)
    if strict_tile_eq:
        r_diag = (rp[:, None] // bk) == torch.arange(n_kt, device=dev)[None, :]  # [R, n_kt]
        q_self_diag = (rp[:, None] // bq) == torch.arange(n_qt, device=dev)[None, :]  # [R, n_qt]
    else:
        r_lo = (rp - w).clamp_min(0)
        r_hi = (rp + w + 1).clamp_max(n)
        r_diag = (k0[None, :] < r_hi[:, None]) & (k1[None, :] > r_lo[:, None])  # [R, n_kt]
        q_self_diag = (q0[None, :] < r_hi[:, None]) & (q1[None, :] > r_lo[:, None])  # [R, n_qt]

    return qk_diag[None, :, :] | r_diag[:, None, :] | q_self_diag[:, :, None]


def _valid_ktiles(key_mask_sub: torch.Tensor, n: int, bk: int) -> torch.Tensor:
    """Return ``[R, n_kt]`` bool mask indicating K-tiles with at least one valid unmasked key."""
    n_kt = math.ceil(n / bk)
    pad = n_kt * bk - n
    km = key_mask_sub.bool()
    if pad:
        km = F.pad(km, (0, pad), value=False)
    return km.view(km.shape[0], n_kt, bk).any(dim=-1)


def _pad_last2_neg_inf(x: torch.Tensor, n_qt: int, bq: int, n_kt: int, bk: int) -> torch.Tensor:
    pad_q = n_qt * bq - x.shape[-2]
    pad_k = n_kt * bk - x.shape[-1]
    if pad_q or pad_k:
        x = F.pad(x, (0, pad_k, 0, pad_q), value=float("-inf"))
    return x


def _select_topk_tiles(
    scores: torch.Tensor,
    rem_valid: torch.Tensor,
    n_valid_kt: torch.Tensor,
    top_k_frac: float,
) -> torch.Tensor:
    """Select top-``max(1, round(top_k_frac * n_valid_kt))`` tiles per ``(r, h, tq)`` strictly from ``rem_valid``."""
    r_cnt, heads, n_qt, n_kt = scores.shape
    selected = torch.zeros((r_cnt, heads, n_qt, n_kt), device=scores.device, dtype=torch.bool)
    if top_k_frac <= 0.0:
        return selected
    rem_h = rem_valid[:, None, :, :].expand(r_cnt, heads, n_qt, n_kt)
    masked = torch.where(rem_h, scores.float(), torch.full_like(scores, float("-inf"), dtype=torch.float32))
    rem_counts = rem_valid.sum(dim=-1)  # [R, n_qt]
    k_target = torch.round(n_valid_kt.float() * float(top_k_frac)).long().clamp_min(1)  # [R]
    k_eff = torch.minimum(k_target[:, None], rem_counts)  # [R, n_qt]
    k_max = int(k_eff.max().item()) if k_eff.numel() else 0
    if k_max <= 0:
        return selected
    top_idx = torch.topk(masked, k=k_max, dim=-1, largest=True, sorted=True).indices  # [R, H, n_qt, k_max]
    rank_pos = torch.arange(k_max, device=scores.device)[None, None, None, :]
    keep = (rank_pos < k_eff[:, None, :, None]).expand_as(top_idx)
    selected.scatter_(-1, top_idx, keep)
    return selected & rem_h


def _compute_selector_tile_scores(
    selector: str,
    *,
    qf: torch.Tensor,
    kf: torch.Tensor,
    bf: torch.Tensor,
    km_sub: torch.Tensor,
    q_l: torch.Tensor | None,
    k_l: torch.Tensor | None,
    smoothk_c_j: torch.Tensor | None,
    bq: int,
    bk: int,
    seed: int,
    row_chunk: int,
) -> torch.Tensor:
    """Compute ``[R, H, n_qt, n_kt]`` tile scores for ``bias_max``, ``coarse_qk_plus_b``, ``oracle_mass``, ``random_tiles``."""
    r_cnt, heads, n, dim = qf.shape
    dev = qf.device
    n_qt = math.ceil(n / bq)
    n_kt = math.ceil(n / bk)
    scale = dim**-0.5

    if selector == "random_tiles":
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 9973 + 17)
        return torch.rand((r_cnt, heads, n_qt, n_kt), generator=gen, dtype=torch.float32).to(dev)

    if selector == "bias_max":
        scores = torch.empty((r_cnt, heads, n_qt, n_kt), device=dev, dtype=torch.float32)
        for r0 in range(0, r_cnt, row_chunk):
            r1 = min(r0 + row_chunk, r_cnt)
            km_r = km_sub[r0:r1, None, None, :]  # [rc, 1, 1, N]
            b_r = torch.where(km_r, bf[None, :, :, :].expand(r1 - r0, -1, -1, -1), float("-inf"))
            b_p = _pad_last2_neg_inf(b_r, n_qt, bq, n_kt, bk)
            scores[r0:r1] = b_p.view(r1 - r0, heads, n_qt, bq, n_kt, bk).amax(dim=(3, 5))
        return scores

    scores = torch.empty((r_cnt, heads, n_qt, n_kt), device=dev, dtype=torch.float32)
    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        km_r = km_sub[r0:r1, None, None, :]  # [rc, 1, 1, N]
        if selector == "coarse_qk_plus_b":
            assert q_l is not None and k_l is not None
            lg = torch.matmul(q_l[r0:r1].float(), k_l[r0:r1].float().transpose(-1, -2)) * scale
            if smoothk_c_j is not None:
                lg = lg + smoothk_c_j[r0:r1].float()
            lg = lg + bf[None, :, :, :]
            lg = torch.where(km_r, lg, float("-inf"))
            lg_p = _pad_last2_neg_inf(lg, n_qt, bq, n_kt, bk)
            scores[r0:r1] = lg_p.view(r1 - r0, heads, n_qt, bq, n_kt, bk).amax(dim=(3, 5))
            del lg, lg_p
        elif selector == "oracle_mass":
            lg = torch.matmul(qf[r0:r1], kf[r0:r1].transpose(-1, -2)) * scale + bf[None, :, :, :]
            lg = torch.where(km_r, lg, float("-inf"))
            has_any = km_r.any(dim=-1, keepdim=True)
            m = lg.amax(dim=-1, keepdim=True)
            m_safe = torch.where(has_any, m, torch.zeros_like(m))
            w_exp = torch.where(km_r, torch.exp(lg - m_safe), torch.zeros_like(lg))
            p_ex = w_exp / w_exp.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            pad_q = n_qt * bq - n
            pad_k = n_kt * bk - n
            if pad_q or pad_k:
                p_ex = F.pad(p_ex, (0, pad_k, 0, pad_q), value=0.0)
            tile_mass = p_ex.view(r1 - r0, heads, n_qt, bq, n_kt, bk).sum(dim=-1)  # [rc, H, n_qt, bq, n_kt]
            scores[r0:r1] = tile_mass.amax(dim=3)
            del lg, w_exp, p_ex, tile_mass
        else:
            raise ValueError(f"unsupported TriAttn tile selector {selector!r}")
    return scores


def _tile_mask_to_qk(tile_mask: torch.Tensor, n: int, bq: int, bk: int) -> torch.Tensor:
    """Expand ``[rc, H, n_qt, n_kt]`` bool tile mask to ``[rc, H, N, N]``."""
    return (
        tile_mask.repeat_interleave(bq, dim=-2)[..., :n, :]
        .repeat_interleave(bk, dim=-1)[..., :n]
    )


def _masked_softmax_lse_and_out(
    logits: torch.Tensor,
    v_tensor: torch.Tensor,
    part_mask: torch.Tensor,
    *,
    p_nvfp4: bool = False,
    smoothv_mu_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(O_part, LSE_part)`` on ``part_mask`` with optional 1-limb NVFP4 P quantization."""
    masked = torch.where(part_mask, logits, float("-inf"))
    has_any = part_mask.any(dim=-1, keepdim=True)
    m = masked.amax(dim=-1, keepdim=True)
    m_safe = torch.where(has_any, m, torch.zeros_like(m))
    w_exp = torch.where(part_mask, torch.exp(masked - m_safe), torch.zeros_like(masked))
    denom = w_exp.sum(dim=-1, keepdim=True)
    lse = torch.where(has_any, m_safe + torch.log(denom.clamp_min(1e-30)), float("-inf"))
    p = torch.where(has_any, w_exp / denom.clamp_min(1e-30), torch.zeros_like(w_exp))
    if p_nvfp4:
        p = gate73.quant_p_sage3_nvfp4(p, two_limb=False).float()
    out = torch.matmul(p, v_tensor.float())
    if smoothv_mu_v is not None:
        out = out + torch.where(has_any, smoothv_mu_v.float(), torch.zeros_like(out))
    return out, lse


@torch.no_grad()
def precision_grouped_triattn_lse(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    b_ex: torch.Tensor,
    row_pos: torch.Tensor,
    key_mask_sub: torch.Tensor,
    *,
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    q_l: torch.Tensor,
    k_l: torch.Tensor,
    v_l: torch.Tensor,
    bq: int = 64,
    bk: int = 64,
    width: int = 4,
    strict_tile_eq: bool = False,
    group_h_prec: str = "bf16",
    group_l_mode: str = "nvfp4_1limb",
    selector: str = "none",
    top_k_frac: float = 0.0,
    smoothk_c_j: torch.Tensor | None = None,
    smoothv_mu_v: torch.Tensor | None = None,
    seed: int = 1,
    row_chunk: int = 4,
    precomputed_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Hardware-faithful disjoint ``Group H`` + ``Group L`` tiled TriAttn with exact online LSE merge."""
    del v_ex
    qf, kf, bf = q_ex.float(), k_ex.float(), b_ex.float()
    r_cnt, heads, n, dim = qf.shape
    dev = qf.device
    km_sub = key_mask_sub.bool()
    n_qt = math.ceil(n / bq)
    n_kt = math.ceil(n / bk)
    scale = dim**-0.5

    diag_tiles = build_triattn_diagtile_mask(n, row_pos, bq=bq, bk=bk, width=width, strict_tile_eq=strict_tile_eq)
    valid_kt = _valid_ktiles(km_sub, n, bk)  # [R, n_kt]
    diag_valid = diag_tiles & valid_kt[:, None, :]  # [R, n_qt, n_kt]
    rem_valid = (~diag_tiles) & valid_kt[:, None, :]
    n_valid_kt = valid_kt.sum(dim=-1)  # [R]

    if selector != "none" and top_k_frac > 0.0:
        tile_scores = (
            precomputed_scores
            if precomputed_scores is not None
            else _compute_selector_tile_scores(
                selector,
                qf=qf,
                kf=kf,
                bf=bf,
                km_sub=km_sub,
                q_l=q_l,
                k_l=k_l,
                smoothk_c_j=smoothk_c_j,
                bq=bq,
                bk=bk,
                seed=seed,
                row_chunk=row_chunk,
            )
        )
        sel_tiles = _select_topk_tiles(tile_scores, rem_valid, n_valid_kt, top_k_frac)
    else:
        sel_tiles = torch.zeros((r_cnt, heads, n_qt, n_kt), device=dev, dtype=torch.bool)

    group_h_tiles = diag_valid[:, None, :, :] | sel_tiles  # [R, H, n_qt, n_kt]
    valid_total = valid_kt[:, None, None, :].expand(r_cnt, heads, n_qt, n_kt)
    group_l_tiles = valid_total & (~group_h_tiles)

    tot_valid = max(float(valid_total.sum().item()), 1.0)
    diag_frac = float(diag_valid[:, None, :, :].expand_as(valid_total).sum().item()) / tot_valid
    sel_frac = float(sel_tiles.sum().item()) / tot_valid
    gh_frac = float(group_h_tiles.sum().item()) / tot_valid
    gl_frac = float(group_l_tiles.sum().item()) / tot_valid

    rate_l = SM120_RATE_NVFP4 if group_l_mode == "nvfp4_1limb" else (SM120_RATE_FP8 if group_l_mode == "fp8" else 1.0)
    rate_h = SM120_RATE_FP8 if group_h_prec == "fp8" else SM120_RATE_BF16
    desk_mma = 1.0 / max(gl_frac / rate_l + gh_frac / rate_h, 1e-12)

    out = torch.empty((r_cnt, heads, n, dim), device=dev, dtype=torch.float32)
    p_l_nvfp4 = group_l_mode == "nvfp4_1limb"
    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        km_r = km_sub[r0:r1, None, None, :]  # [rc, 1, 1, N]
        mask_h = _tile_mask_to_qk(group_h_tiles[r0:r1], n, bq, bk) & km_r
        mask_l = km_r & (~mask_h)

        lg_h = torch.matmul(q_h[r0:r1].float(), k_h[r0:r1].float().transpose(-1, -2)) * scale + bf[None, :, :, :]
        o_h, lse_h = _masked_softmax_lse_and_out(lg_h, v_h[r0:r1], mask_h, p_nvfp4=False)
        del lg_h

        lg_l = torch.matmul(q_l[r0:r1].float(), k_l[r0:r1].float().transpose(-1, -2)) * scale
        if smoothk_c_j is not None:
            lg_l = lg_l + smoothk_c_j[r0:r1].float()
        lg_l = lg_l + bf[None, :, :, :]
        mu_v_sub = smoothv_mu_v[r0:r1] if smoothv_mu_v is not None else None
        o_l, lse_l = _masked_softmax_lse_and_out(lg_l, v_l[r0:r1], mask_l, p_nvfp4=p_l_nvfp4, smoothv_mu_v=mu_v_sub)
        del lg_l

        m = torch.maximum(lse_h, lse_l)
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        w_h = torch.where(torch.isfinite(lse_h), torch.exp(lse_h - m_safe), torch.zeros_like(lse_h))
        w_l = torch.where(torch.isfinite(lse_l), torch.exp(lse_l - m_safe), torch.zeros_like(lse_l))
        denom = w_h + w_l
        out[r0:r1] = torch.where(
            denom > 0.0,
            (w_h * o_h + w_l * o_l) / denom.clamp_min(1e-30),
            torch.zeros_like(o_h),
        )
        del mask_h, mask_l, o_h, lse_h, o_l, lse_l

    stats = {
        "diag_tile_frac": round(diag_frac, 6),
        "selected_tile_frac": round(sel_frac, 6),
        "group_h_tile_frac": round(gh_frac, 6),
        "group_l_tile_frac": round(gl_frac, 6),
        "desk_blended_mma_rate_sm120": round(desk_mma, 4),
    }
    return out, stats


_G74_TRITON_CACHE: dict[str, Any] = {}


def _get_gate74_triton_triattn_kernels() -> tuple[Any, Any, Any]:
    """Lazily compile fused Triton kernels for L3 Precision-Grouped TriAttn (zero N x N HBM)."""
    if "kernels" in _G74_TRITON_CACHE:
        return _G74_TRITON_CACHE["kernels"]
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError(
            "Gate 74 Triton L3 TriAttn requires Triton on CUDA; pass --backend torch to use PyTorch reference"
        ) from exc

    @triton.jit(do_not_specialize=["n_rows", "n_q", "n_k", "n_kt"])
    def _pg_coarse_tile_scores_kernel(
        Q_l, K_l, B, CJ, KM, OUT,
        sq_r, sq_h, sq_n, sq_d,
        sk_r, sk_h, sk_n, sk_d,
        sb_h, sb_q, sb_k,
        sc_r, sc_h, sc_n,
        sm_r, sm_n,
        so_r, so_h, so_q, so_k,
        n_rows, H, n_q, n_k, n_kt, scale,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_CJ: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_rh = tl.program_id(1).to(tl.int64)
        r = pid_rh // H
        h = pid_rh % H
        if r >= n_rows:
            return
        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        q_valid = offs_q < n_q

        ql = tl.load(
            Q_l + r * sq_r + h * sq_h + offs_q[:, None] * sq_n + offs_d[None, :] * sq_d,
            mask=q_valid[:, None],
            other=0.0,
        )
        if HAS_CJ:
            cj = tl.load(CJ + r * sc_r + h * sc_h + offs_q * sc_n, mask=q_valid, other=0.0).to(tl.float32)

        for tk in range(0, n_kt):
            offs_k = tk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            k_valid = offs_k < n_k
            km_k = tl.load(KM + r * sm_r + offs_k * sm_n, mask=k_valid, other=0) != 0
            kl = tl.load(
                K_l + r * sk_r + h * sk_h + offs_k[:, None] * sk_n + offs_d[None, :] * sk_d,
                mask=k_valid[:, None],
                other=0.0,
            )
            s = tl.dot(ql, tl.trans(kl)) * scale
            if HAS_CJ:
                s = s + cj[:, None]
            b_tile = tl.load(
                B + h * sb_h + offs_q[:, None] * sb_q + offs_k[None, :] * sb_k,
                mask=q_valid[:, None] & k_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            s = s + b_tile
            s = tl.where(q_valid[:, None] & km_k[None, :], s, float("-inf"))
            t_max = tl.max(tl.max(s, axis=1), axis=0)
            tl.store(OUT + r * so_r + h * so_h + pid_q * so_q + tk * so_k, t_max)

    @triton.jit(do_not_specialize=["n_rows", "n_q", "n_k", "n_kt"])
    def _pg_triattn_flash_lse_kernel(
        Q_h, K_h, V_h, Q_l, K_l, V_l, B, CJ, MUV, KM, GH, OUT,
        sqh_r, sqh_h, sqh_n, sqh_d,
        skh_r, skh_h, skh_n, skh_d,
        svh_r, svh_h, svh_n, svh_d,
        sql_r, sql_h, sql_n, sql_d,
        skl_r, skl_h, skl_n, skl_d,
        svl_r, svl_h, svl_n, svl_d,
        sb_h, sb_q, sb_k,
        sc_r, sc_h, sc_n,
        su_r, su_h, su_d,
        sm_r, sm_n,
        sg_r, sg_h, sg_q, sg_k,
        so_r, so_h, so_n, so_d,
        n_rows, H, n_q, n_k, n_kt, scale,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        M_P_GROUPS: tl.constexpr,
        HAS_CJ: tl.constexpr,
        HAS_MUV: tl.constexpr,
        P_NVFP4: tl.constexpr,
    ):
        pid_q = tl.program_id(0).to(tl.int64)
        pid_rh = tl.program_id(1).to(tl.int64)
        r = pid_rh // H
        h = pid_rh % H
        if r >= n_rows:
            return
        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        q_valid = offs_q < n_q

        qh = tl.load(
            Q_h + r * sqh_r + h * sqh_h + offs_q[:, None] * sqh_n + offs_d[None, :] * sqh_d,
            mask=q_valid[:, None],
            other=0.0,
        )
        ql = tl.load(
            Q_l + r * sql_r + h * sql_h + offs_q[:, None] * sql_n + offs_d[None, :] * sql_d,
            mask=q_valid[:, None],
            other=0.0,
        )
        log2_e = 1.4426950408889634
        ln2_c = 0.6931471805599453
        qk_scale2 = scale * log2_e

        m_h = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_h = tl.zeros([BLOCK_Q], tl.float32)
        o_h = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        m_l = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_l = tl.zeros([BLOCK_Q], tl.float32)
        o_l = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        gh_base = r * sg_r + h * sg_h + pid_q * sg_q
        # Subpass A: finish Group H completely; for Group L find exact global m_l (or finish directly if not P_NVFP4).
        for tk in range(0, n_kt):
            is_h = tl.load(GH + gh_base + tk * sg_k) != 0
            offs_k = tk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
            k_valid = offs_k < n_k
            km_k = tl.load(KM + r * sm_r + offs_k * sm_n, mask=k_valid, other=0) != 0
            b_tile = (
                tl.load(
                    B + h * sb_h + offs_q[:, None] * sb_q + offs_k[None, :] * sb_k,
                    mask=q_valid[:, None] & k_valid[None, :],
                    other=0.0,
                ).to(tl.float32)
                * log2_e
            )
            if is_h:
                kh = tl.load(
                    K_h + r * skh_r + h * skh_h + offs_k[:, None] * skh_n + offs_d[None, :] * skh_d,
                    mask=k_valid[:, None],
                    other=0.0,
                )
                s = tl.dot(qh, tl.trans(kh)) * qk_scale2 + b_tile
                s = tl.where(km_k[None, :], s, float("-inf"))
                m_new = tl.maximum(m_h, tl.max(s, axis=1))
                m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
                alpha = tl.where(m_h > -1.0e30, tl.exp2(m_h - m_safe), 0.0)
                p = tl.where(km_k[None, :] & (m_new[:, None] > -1.0e30), tl.exp2(s - m_safe[:, None]), 0.0)
                l_h = l_h * alpha + tl.sum(p, axis=1)
                vh = tl.load(
                    V_h + r * svh_r + h * svh_h + offs_k[:, None] * svh_n + offs_d[None, :] * svh_d,
                    mask=k_valid[:, None],
                    other=0.0,
                )
                o_h = o_h * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vh)
                m_h = m_new
            else:
                kl = tl.load(
                    K_l + r * skl_r + h * skl_h + offs_k[:, None] * skl_n + offs_d[None, :] * skl_d,
                    mask=k_valid[:, None],
                    other=0.0,
                )
                s = tl.dot(ql, tl.trans(kl)) * qk_scale2 + b_tile
                s = tl.where(km_k[None, :], s, float("-inf"))
                if P_NVFP4:
                    m_l = tl.maximum(m_l, tl.max(s, axis=1))
                else:
                    m_new = tl.maximum(m_l, tl.max(s, axis=1))
                    m_safe = tl.where(m_new > -1.0e30, m_new, 0.0)
                    alpha = tl.where(m_l > -1.0e30, tl.exp2(m_l - m_safe), 0.0)
                    p = tl.where(km_k[None, :] & (m_new[:, None] > -1.0e30), tl.exp2(s - m_safe[:, None]), 0.0)
                    l_l = l_l * alpha + tl.sum(p, axis=1)
                    vl = tl.load(
                        V_l + r * svl_r + h * svl_h + offs_k[:, None] * svl_n + offs_d[None, :] * svl_d,
                        mask=k_valid[:, None],
                        other=0.0,
                    )
                    o_l = o_l * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vl)
                    m_l = m_new

        # Subpass B (P_NVFP4 only): exact full-row Sage3 1x16 NVFP4 P quantization using global m_l.
        if P_NVFP4:
            m_l_ok = m_l > -1.0e30
            m_l_safe = tl.where(m_l_ok, m_l, 0.0)
            for tk in range(0, n_kt):
                if tl.load(GH + gh_base + tk * sg_k) == 0:
                    offs_k = tk * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
                    k_valid = offs_k < n_k
                    km_k = tl.load(KM + r * sm_r + offs_k * sm_n, mask=k_valid, other=0) != 0
                    b_tile = (
                        tl.load(
                            B + h * sb_h + offs_q[:, None] * sb_q + offs_k[None, :] * sb_k,
                            mask=q_valid[:, None] & k_valid[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * log2_e
                    )
                    kl = tl.load(
                        K_l + r * skl_r + h * skl_h + offs_k[:, None] * skl_n + offs_d[None, :] * skl_d,
                        mask=k_valid[:, None],
                        other=0.0,
                    )
                    s = tl.dot(ql, tl.trans(kl)) * qk_scale2 + b_tile
                    s_shift = tl.where(km_k[None, :] & m_l_ok[:, None], s - m_l_safe[:, None], float("-inf"))
                    u = tl.where(km_k[None, :] & m_l_ok[:, None], tl.exp2(s_shift), 0.0)
                    l_l = l_l + tl.sum(u, axis=1)

                    # Exact 1x16 NVFP4 quantization of u in [0, 1] (denom_l cancels in g_scale).
                    u_2d = tl.reshape(u, (M_P_GROUPS, 16))
                    amax_g = tl.max(u_2d, axis=1)
                    s_id = tl.minimum(amax_g * 448.0, 448.0)
                    s_e4 = tl.maximum(s_id.to(tl.float8e4nv).to(tl.float32), 0.001953125)
                    s_eff = tl.where(amax_g > 0.0, s_e4 * (1.0 / 2688.0), 1.0)
                    pn = tl.div_rn(u_2d, s_eff[:, None])
                    pq = tl.full([M_P_GROUPS, 16], 6.0, tl.float32)
                    pq = tl.where(pn <= 5.0, 4.0, pq)
                    pq = tl.where(pn < 3.5, 3.0, pq)
                    pq = tl.where(pn <= 2.5, 2.0, pq)
                    pq = tl.where(pn < 1.75, 1.5, pq)
                    pq = tl.where(pn <= 1.25, 1.0, pq)
                    pq = tl.where(pn < 0.75, 0.5, pq)
                    pq = tl.where(pn <= 0.25, 0.0, pq)
                    # Store exact 4-bit-mantissa product pq * s_e4 in BF16; divide by 2688 * l_l in epilogue.
                    uq_2d = tl.where((amax_g > 0.0)[:, None], pq * s_e4[:, None], 0.0)
                    uq = tl.reshape(uq_2d, (BLOCK_Q, BLOCK_K)).to(tl.bfloat16)
                    vl = tl.load(
                        V_l + r * svl_r + h * svl_h + offs_k[:, None] * svl_n + offs_d[None, :] * svl_d,
                        mask=k_valid[:, None],
                        other=0.0,
                    )
                    o_l = o_l + tl.dot(uq, vl)

        has_h = (l_h > 0.0) & (m_h > -1.0e30)
        has_l = (l_l > 0.0) & (m_l > -1.0e30)
        lse_h = tl.where(has_h, m_h * ln2_c + tl.log(tl.maximum(l_h, 1.0e-30)), -1.0e38)
        lse_l = tl.where(has_l, m_l * ln2_c + tl.log(tl.maximum(l_l, 1.0e-30)), -1.0e38)
        if HAS_CJ:
            cj = tl.load(CJ + r * sc_r + h * sc_h + offs_q * sc_n, mask=q_valid, other=0.0).to(tl.float32)
            lse_l = tl.where(has_l, lse_l + cj, -1.0e38)

        m_both = tl.maximum(lse_h, lse_l)
        w_h = tl.where(has_h, tl.exp(lse_h - m_both), 0.0)
        w_l = tl.where(has_l, tl.exp(lse_l - m_both), 0.0)
        denom = w_h + w_l

        o_h_norm = tl.where(has_h[:, None], o_h / tl.maximum(l_h[:, None], 1.0e-30), 0.0)
        l_div = l_l * 2688.0 if P_NVFP4 else l_l
        o_l_norm = tl.where(has_l[:, None], o_l / tl.maximum(l_div[:, None], 1.0e-30), 0.0)
        if HAS_MUV:
            muv = tl.load(MUV + r * su_r + h * su_h + offs_d * su_d).to(tl.float32)
            o_l_norm = tl.where(has_l[:, None], o_l_norm + muv[None, :], 0.0)

        out = tl.where(
            (denom > 0.0)[:, None],
            (w_h[:, None] * o_h_norm + w_l[:, None] * o_l_norm) / tl.maximum(denom[:, None], 1.0e-30),
            0.0,
        )
        tl.store(
            OUT + r * so_r + h * so_h + offs_q[:, None] * so_n + offs_d[None, :] * so_d,
            out,
            mask=q_valid[:, None],
        )

    _G74_TRITON_CACHE["kernels"] = (triton, _pg_coarse_tile_scores_kernel, _pg_triattn_flash_lse_kernel)
    return _G74_TRITON_CACHE["kernels"]


@torch.no_grad()
def precision_grouped_triattn_lse_triton(
    b_ex: torch.Tensor,
    row_pos: torch.Tensor,
    key_mask_sub: torch.Tensor,
    *,
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    q_l: torch.Tensor,
    k_l: torch.Tensor,
    v_l: torch.Tensor,
    bq: int = 64,
    bk: int = 64,
    width: int = 4,
    strict_tile_eq: bool = False,
    group_l_mode: str = "nvfp4_1limb",
    selector: str = "none",
    top_k_frac: float = 0.0,
    smoothk_c_j: torch.Tensor | None = None,
    smoothv_mu_v: torch.Tensor | None = None,
    n_k_eff: int | None = None,
) -> torch.Tensor:
    """Fused Triton Flash implementation of Precision-Grouped ``TriAttn`` (zero N x N HBM allocation)."""
    _, score_kernel, flash_kernel = _get_gate74_triton_triattn_kernels()
    r_cnt, heads, n_q, dim = q_h.shape
    dev = q_h.device
    km_sub = key_mask_sub.bool()
    n_k = int(n_k_eff) if n_k_eff is not None else int(n_q)
    n_qt = math.ceil(n_q / bq)
    n_kt = math.ceil(n_k / bk)
    scale = float(dim**-0.5)

    diag_tiles_full = build_triattn_diagtile_mask(n_q, row_pos, bq=bq, bk=bk, width=width, strict_tile_eq=strict_tile_eq)
    diag_tiles = diag_tiles_full[:, :, :n_kt]
    km_eff = km_sub[:, :n_k]
    valid_kt = _valid_ktiles(km_eff, n_k, bk)
    diag_valid = diag_tiles & valid_kt[:, None, :]
    rem_valid = (~diag_tiles) & valid_kt[:, None, :]
    n_valid_kt = valid_kt.sum(dim=-1)

    qh_b = q_h.to(torch.bfloat16).contiguous()
    kh_b = k_h[:, :, :n_k, :].to(torch.bfloat16).contiguous()
    vh_b = v_h[:, :, :n_k, :].to(torch.bfloat16).contiguous()
    ql_b = q_l.to(torch.bfloat16).contiguous()
    kl_b = k_l[:, :, :n_k, :].to(torch.bfloat16).contiguous()
    vl_b = v_l[:, :, :n_k, :].to(torch.bfloat16).contiguous()
    b_b = b_ex[:, :, :n_k] if b_ex.dtype == torch.bfloat16 else b_ex[:, :, :n_k].to(torch.bfloat16)
    km_u8 = km_eff.to(torch.uint8).contiguous()

    has_cj = smoothk_c_j is not None
    cj_t = (
        smoothk_c_j.squeeze(-1).float().contiguous()
        if smoothk_c_j is not None
        else torch.empty((1, 1, 1), device=dev, dtype=torch.float32)
    )
    has_muv = smoothv_mu_v is not None
    muv_t = (
        smoothv_mu_v.squeeze(-2).float().contiguous()
        if smoothv_mu_v is not None
        else torch.empty((1, 1, 1), device=dev, dtype=torch.float32)
    )

    if selector != "none" and top_k_frac > 0.0:
        if selector == "coarse_qk_plus_b":
            scores = torch.empty((r_cnt, heads, n_qt, n_kt), device=dev, dtype=torch.float32)
            score_kernel[(n_qt, r_cnt * heads)](
                ql_b, kl_b, b_b, cj_t, km_u8, scores,
                ql_b.stride(0), ql_b.stride(1), ql_b.stride(2), ql_b.stride(3),
                kl_b.stride(0), kl_b.stride(1), kl_b.stride(2), kl_b.stride(3),
                b_b.stride(0), b_b.stride(1), b_b.stride(2),
                cj_t.stride(0), cj_t.stride(1), cj_t.stride(2),
                km_u8.stride(0), km_u8.stride(1),
                scores.stride(0), scores.stride(1), scores.stride(2), scores.stride(3),
                r_cnt, heads, n_q, n_k, n_kt, scale,
                BLOCK_Q=bq, BLOCK_K=bk, BLOCK_D=dim, HAS_CJ=has_cj,
                num_warps=4, num_stages=2,
            )
        elif selector == "bias_max":
            b_f = b_ex[:, :, :n_k].float()
            scores = torch.empty((r_cnt, heads, n_qt, n_kt), device=dev, dtype=torch.float32)
            for r0 in range(0, r_cnt, 16):
                r1 = min(r0 + 16, r_cnt)
                km_r = km_eff[r0:r1, None, None, :]
                b_r = torch.where(km_r, b_f[None, :, :, :].expand(r1 - r0, -1, -1, -1), float("-inf"))
                b_p = _pad_last2_neg_inf(b_r, n_qt, bq, n_kt, bk)
                scores[r0:r1] = b_p.view(r1 - r0, heads, n_qt, bq, n_kt, bk).amax(dim=(3, 5))
        else:
            raise ValueError(f"unsupported Triton L3 selector {selector!r}")
        sel_tiles = _select_topk_tiles(scores, rem_valid, n_valid_kt, top_k_frac)
        del scores
    else:
        sel_tiles = torch.zeros((r_cnt, heads, n_qt, n_kt), device=dev, dtype=torch.bool)

    gh_u8 = (diag_valid[:, None, :, :] | sel_tiles).to(torch.uint8).contiguous()
    out = torch.empty((r_cnt, heads, n_q, dim), device=dev, dtype=torch.float32)
    p_nvfp4 = group_l_mode == "nvfp4_1limb"
    flash_kernel[(n_qt, r_cnt * heads)](
        qh_b, kh_b, vh_b, ql_b, kl_b, vl_b, b_b, cj_t, muv_t, km_u8, gh_u8, out,
        qh_b.stride(0), qh_b.stride(1), qh_b.stride(2), qh_b.stride(3),
        kh_b.stride(0), kh_b.stride(1), kh_b.stride(2), kh_b.stride(3),
        vh_b.stride(0), vh_b.stride(1), vh_b.stride(2), vh_b.stride(3),
        ql_b.stride(0), ql_b.stride(1), ql_b.stride(2), ql_b.stride(3),
        kl_b.stride(0), kl_b.stride(1), kl_b.stride(2), kl_b.stride(3),
        vl_b.stride(0), vl_b.stride(1), vl_b.stride(2), vl_b.stride(3),
        b_b.stride(0), b_b.stride(1), b_b.stride(2),
        cj_t.stride(0), cj_t.stride(1), cj_t.stride(2),
        muv_t.stride(0), muv_t.stride(1), muv_t.stride(2),
        km_u8.stride(0), km_u8.stride(1),
        gh_u8.stride(0), gh_u8.stride(1), gh_u8.stride(2), gh_u8.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        r_cnt, heads, n_q, n_k, n_kt, scale,
        BLOCK_Q=bq, BLOCK_K=bk, BLOCK_D=dim, M_P_GROUPS=bq * (bk // 16),
        HAS_CJ=has_cj, HAS_MUV=has_muv, P_NVFP4=p_nvfp4,
        num_warps=4, num_stages=2,
    )
    return out


@torch.no_grad()
def evaluate_t1_arms_on_tensors(
    q_ex: torch.Tensor,
    k_ex: torch.Tensor,
    v_ex: torch.Tensor,
    b_ex: torch.Tensor,
    km_sub: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    mask_mode: str = "where",
    seed: int = 1,
    width: int = 4,
    arms: Sequence[str] = T1_ARMS,
) -> dict[str, Any]:
    """Evaluate all 18 Gate 74 Test 1 arms against both shared ``q+k+v+bias`` and arm-matched ``q+k+v`` BF16 nulls."""
    r_cnt, heads, n_v, dim = q_ex.shape
    hd = heads * dim
    dev = q_ex.device
    rc_step = 4 if n_v > 3000 else 8

    ref_out = _fp32_attn(q_ex, k_ex, v_ex, b_ex, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=dev, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    null_all_list: list[dict[str, float]] = []
    null_qkv_list: list[dict[str, float]] = []
    for s_idx in range(3):
        g_q = torch.Generator(device=dev).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=dev).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=dev).manual_seed(seed * 2011 + 300 + s_idx)
        g_b = torch.Generator(device=dev).manual_seed(seed * 2011 + 400 + s_idx)
        qn, kn, vn = _bf16_ulp_noise(q_ex, g_q), _bf16_ulp_noise(k_ex, g_k), _bf16_ulp_noise(v_ex, g_v)
        bn = _bf16_ulp_noise(b_ex, g_b)
        na_all = _fp32_attn(qn, kn, vn, bn, km_sub, mask_mode=mask_mode)
        na_qkv = _fp32_attn(qn, kn, vn, b_ex, km_sub, mask_mode=mask_mode)
        null_all_list.append(error_summary(per_vector_errors(na_all.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
        null_qkv_list.append(error_summary(per_vector_errors(na_qkv.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
    null_all = _null_mean(null_all_list)
    null_qkv = _null_mean(null_qkv_list)

    def _score(ao: torch.Tensor, stats: Mapping[str, float]) -> dict[str, Any]:
        err = per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
        rec = _ratio_record(err, null_all)
        rec_qkv = _ratio_record(err, null_qkv)
        rec["vs_null_qkv_median"] = rec_qkv["median_ratio"]
        rec["vs_null_qkv_worst"] = rec_qkv["worst_ratio"]
        rec["vs_null_qkv_rule7"] = rec_qkv["worst_ratio"] <= RULE_7_BAR
        rec["needs_qkv_null_audit"] = bool(rec["worst_ratio"] > 8.0)
        rec.update(stats)
        return rec

    qf, kf, vf, bf = q_ex.float(), k_ex.float(), v_ex.float(), b_ex.float()
    q_bf16, k_bf16, v_bf16 = q_ex.to(torch.bfloat16).float(), k_ex.to(torch.bfloat16).float(), v_ex.to(torch.bfloat16).float()
    col_idx = torch.arange(n_v, device=dev)
    ik_off = (row_pos[:, None] - col_idx[None, :]).abs() > int(width)
    valid_kv = (ik_off & km_sub)[:, None, :, None]
    # Exclude both |row_pos - q| <= w (covered by q_self_diag in DiagTile) and padded keys from Q scale amax.
    valid_q = valid_kv

    r32 = randomized_hadamard(dim, seed=0, device=dev)
    qr = apply_channel_rotation(qf, r32, inverse=False)
    kr = apply_channel_rotation(kf, r32, inverse=False)

    q_fp8_r = quant_fp8_fp32scale_last(qr)
    k_fp8_r = quant_fp8_fp32scale_last(kr)
    v_fp8 = quant_fp8_fp32scale_last(vf)

    mu_k_de, mu_v_de = gate73.compute_smooth_kv_stats(kf, vf, valid_kv)
    c_j_de = gate73.compute_smoothk_logit_shift(qf, mu_k_de)
    kr_sm_de = apply_channel_rotation(kf - mu_k_de, r32, inverse=False)
    v_sm_de = vf - mu_v_de

    q_nv4 = gate73.quant_nvfp4_per_rh(qr, valid=valid_q, four_over_six=True)
    k_nv4 = gate73.quant_nvfp4_per_rh(kr_sm_de, valid=valid_kv, four_over_six=True)
    v_nv4 = gate73.quant_nvfp4_per_rh(v_sm_de, valid=valid_kv, four_over_six=True)

    # Precompute tile scores once per distinct selector for BQ=64, BK=64.
    arm_specs = [T1_ARM_SPECS[a] for a in arms]
    needed_selectors = {sp.selector for sp in arm_specs if sp.selector != "none" and not sp.is_scalar_ctrl}
    cached_scores: dict[str, torch.Tensor] = {}
    for sel in sorted(needed_selectors):
        cached_scores[sel] = _compute_selector_tile_scores(
            sel,
            qf=qf,
            kf=kf,
            bf=bf,
            km_sub=km_sub,
            q_l=q_nv4,
            k_l=k_nv4,
            smoothk_c_j=c_j_de,
            bq=64,
            bk=64,
            seed=seed,
            row_chunk=rc_step,
        )

    pre_sal = None
    if any(sp.name == "pos_ctrl_nvfp4_diag_only_w4" for sp in arm_specs):
        pre_sal = gate73._compute_exact_salient_and_qself(
            qf, kf, vf, bf, row_pos, width=int(width), key_mask_sub=km_sub, row_chunk=rc_step
        )

    arms_out: dict[str, Any] = {}
    for sp in arm_specs:
        if sp.name == "ctrl_qkv_fp8s_r32qk_w4":
            ao = diag_excised_triattn_lse(
                qf, kf, vf, bf, q_fp8_r, k_fp8_r, v_fp8, bf, row_pos, width=int(width), key_mask_sub=km_sub, row_chunk=rc_step
            )
            band_f = min(1.0, float(2 * int(width) + 1) / max(n_v, 1))
            arms_out[sp.name] = _score(
                ao,
                {
                    "diag_tile_frac": round(band_f, 6),
                    "selected_tile_frac": 0.0,
                    "group_h_tile_frac": round(band_f, 6),
                    "group_l_tile_frac": round(1.0 - band_f, 6),
                    "desk_blended_mma_rate_sm120": round(1.0 / ((1.0 - band_f) / SM120_RATE_FP8 + band_f), 4),
                },
            )
            continue

        if sp.name == "pos_ctrl_nvfp4_diag_only_w4":
            ao = gate73.diag_excised_triattn_p2_lse(
                qf, kf, vf, bf, q_hi=q_nv4, k_hi=k_nv4, v_hi=v_nv4, row_pos=row_pos,
                width=int(width), key_mask_sub=km_sub, p_mode="nvfp4_1limb", excise_q_self=True,
                smoothk_c_j=c_j_de, smoothv_mu_v=mu_v_de, row_chunk=rc_step, precomputed_sal=pre_sal,
            )
            band_f = min(1.0, float(2 * int(width) + 1) / max(n_v, 1))
            arms_out[sp.name] = _score(
                ao,
                {
                    "diag_tile_frac": round(band_f, 6),
                    "selected_tile_frac": 0.0,
                    "group_h_tile_frac": round(band_f, 6),
                    "group_l_tile_frac": round(1.0 - band_f, 6),
                    "desk_blended_mma_rate_sm120": round(1.0 / ((1.0 - band_f) / SM120_RATE_NVFP4 + band_f), 4),
                },
            )
            continue

        qh, kh, vh = (q_fp8_r, k_fp8_r, v_fp8) if sp.group_h_prec == "fp8" else (q_bf16, k_bf16, v_bf16)
        if sp.group_l_mode == "fp8":
            ql, kl, vl, cj, mv = q_fp8_r, k_fp8_r, v_fp8, None, None
        else:
            ql, kl, vl, cj, mv = q_nv4, k_nv4, v_nv4, c_j_de, mu_v_de

        pre_sc = cached_scores.get(sp.selector) if (sp.bq == 64 and sp.bk == 64) else None
        ao, st = precision_grouped_triattn_lse(
            q_ex, k_ex, v_ex, b_ex, row_pos, km_sub,
            q_h=qh, k_h=kh, v_h=vh, q_l=ql, k_l=kl, v_l=vl,
            bq=sp.bq, bk=sp.bk, width=sp.width, strict_tile_eq=sp.strict_tile_eq,
            group_h_prec=sp.group_h_prec, group_l_mode=sp.group_l_mode,
            selector=sp.selector, top_k_frac=sp.top_k_frac,
            smoothk_c_j=cj, smoothv_mu_v=mv, seed=seed, row_chunk=rc_step,
            precomputed_scores=pre_sc,
        )
        arms_out[sp.name] = _score(ao, st)
        del ao

    cached_scores.clear()
    del q_fp8_r, k_fp8_r, v_fp8, q_nv4, k_nv4, v_nv4, qr, kr, kr_sm_de, v_sm_de
    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "heads": heads,
        "head_dim": dim,
        "null_bf16_ulp": null_all,
        "null_bf16_ulp_qkv": null_qkv,
        "arms": arms_out,
    }


@torch.no_grad()
def evaluate_t1_cell(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    seed: int = 1,
    arms: Sequence[str] = T1_ARMS,
) -> dict[str, Any]:
    """Project real Q, K, V, B from Pairformer ``act`` and evaluate Gate 74 Test 1 arms."""
    n = int(act.shape[0])
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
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

    res = evaluate_t1_arms_on_tensors(
        q_ex, k_ex, v_ex, b_ex, km_sub, row_pos, mask_mode=mask_mode, seed=seed, arms=arms
    )
    res["transpose"] = bool(transpose)
    del q_ex, k_ex, v_ex, b_ex, km_sub
    return res


def _aggregate_t1_cells(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Rule 7, Rule B, qkv-null, tile fractions, and blended MMA rate across Test 1 cells."""
    base = gate68._aggregate_triattn(list(cells))
    for arm_name, rec in base.items():
        gh_vals = [float(c["arms"][arm_name]["group_h_tile_frac"]) for c in cells if arm_name in c.get("arms", {})]
        gl_vals = [float(c["arms"][arm_name]["group_l_tile_frac"]) for c in cells if arm_name in c.get("arms", {})]
        sel_vals = [float(c["arms"][arm_name]["selected_tile_frac"]) for c in cells if arm_name in c.get("arms", {})]
        mma_vals = [float(c["arms"][arm_name]["desk_blended_mma_rate_sm120"]) for c in cells if arm_name in c.get("arms", {})]
        qkv_r7 = sum(1 for c in cells if arm_name in c.get("arms", {}) and c["arms"][arm_name].get("vs_null_qkv_rule7"))
        qkv_max = max(
            (float(c["arms"][arm_name]["vs_null_qkv_worst"]) for c in cells if arm_name in c.get("arms", {})),
            default=float("inf"),
        )
        sel_med = statistics.median(sel_vals) if sel_vals else 0.0
        # Asymptotic 8k_8vb4 (129 K-tiles of 64) Group L NVFP4 share projection: 1 - diag_8k(~3.9%) - selected_frac.
        diag_8k_proj = 5.0 / 129.0
        rec["group_h_tile_frac_med"] = round(statistics.median(gh_vals), 4) if gh_vals else None
        rec["group_l_tile_frac_med"] = round(statistics.median(gl_vals), 4) if gl_vals else None
        rec["selected_tile_frac_med"] = round(sel_med, 4) if sel_vals else None
        rec["group_l_tile_frac_8k_proj"] = round(max(0.0, 1.0 - diag_8k_proj - sel_med), 4)
        rec["desk_blended_mma_rate_sm120_med"] = round(statistics.median(mma_vals), 3) if mma_vals else None
        rec["vs_null_qkv_rule7_pass"] = int(qkv_r7)
        rec["vs_null_qkv_max_worst"] = round(qkv_max, 4) if math.isfinite(qkv_max) else None
        rec["unresolved_near_bar"] = bool(
            (rec["rule7_pass"] == rec["total"] and rec["worst_ratio_max"] > 8.0)
            or (rec["total"] - 2 <= rec["rule7_pass"] < rec["total"])
        )
    return base


def evaluate_t1_verdict(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate Test 1 GO/NO-GO bar, positive-control guard, and winning non-oracle TriAttn arm."""
    if not cells:
        return {
            "total_cells": 0,
            "summary": {},
            "by_target": {},
            "ctrl_fp8_all_pass": False,
            "diagtile_bq64_all_pass": False,
            "diagtile_bq128_all_pass": False,
            "pos_ctrl_guard_ok": False,
            "oracle_k20_all_pass": False,
            "t1_unlock_go": False,
            "best_non_oracle_arm": "pg_nvfp4_bf16_coarse_k15",
        }
    summary = _aggregate_t1_cells(cells)
    by_target_cells: dict[str, list[Mapping[str, Any]]] = {}
    for c in cells:
        by_target_cells.setdefault(f"{c.get('case', 'unknown')}/{c.get('model', 'unknown')}", []).append(c)
    by_target = {tk: _aggregate_t1_cells(cs) for tk, cs in sorted(by_target_cells.items())}

    n_tot = len(cells)
    ctrl_ok = summary.get("ctrl_qkv_fp8s_r32qk_w4", {}).get("rule7_pass", 0) == n_tot
    dt64_ok = summary.get("ctrl_diagtile_fp8_bq64", {}).get("rule7_pass", 0) == n_tot
    dt128_ok = summary.get("ctrl_diagtile_fp8_bq128", {}).get("rule7_pass", 0) == n_tot
    pos_pass = summary.get("pos_ctrl_nvfp4_diag_only_w4", {}).get("rule7_pass", n_tot)
    pos_ok = pos_pass < max(1, math.ceil(n_tot / 3.0))  # < 10/30 for 30 cells
    oracle_ok = summary.get("pg_nvfp4_bf16_oracle_k20", {}).get("rule7_pass", 0) == n_tot

    rand_rec = summary.get("pg_nvfp4_bf16_random_k20", {})
    rand_pass = int(rand_rec.get("rule7_pass", 0))
    rand_max = float(rand_rec.get("worst_ratio_max", float("inf")))

    passing_cands: list[tuple[float, float, float, str]] = []
    fallback_cands: list[tuple[int, float, str]] = []
    for cname in T1_NON_ORACLE_CANDIDATES:
        rec = summary.get(cname)
        if rec is None:
            continue
        sel_med = float(rec.get("selected_tile_frac_med") if rec.get("selected_tile_frac_med") is not None else 1.0)
        gl_med = float(rec.get("group_l_tile_frac_med") or 0.0)
        wmax = float(rec["worst_ratio_max"])
        beats_rand = int(rec["rule7_pass"]) > rand_pass and wmax < rand_max
        # Off-diagonal Group H budget bar: <= 20% extra tiles selected (giving >= 76%-86% 1-limb NVFP4 at 8k).
        if int(rec["rule7_pass"]) == n_tot and sel_med <= 0.205 and beats_rand:
            passing_cands.append((sel_med, -gl_med, wmax, cname))
        fallback_cands.append((-int(rec["rule7_pass"]), float(rec["median_ratio_med"]), cname))

    passing_cands.sort()
    fallback_cands.sort()
    t1_go = bool(ctrl_ok and pos_ok and len(passing_cands) > 0)
    best_arm = (
        passing_cands[0][3]
        if passing_cands
        else (fallback_cands[0][2] if fallback_cands else "pg_nvfp4_bf16_coarse_k15")
    )

    return {
        "total_cells": n_tot,
        "summary": summary,
        "by_target": by_target,
        "ctrl_fp8_all_pass": bool(ctrl_ok),
        "diagtile_bq64_all_pass": bool(dt64_ok),
        "diagtile_bq128_all_pass": bool(dt128_ok),
        "pos_ctrl_rule7_pass": int(pos_pass),
        "pos_ctrl_guard_ok": bool(pos_ok),
        "oracle_k20_all_pass": bool(oracle_ok),
        "t1_unlock_go": bool(t1_go),
        "best_non_oracle_arm": best_arm,
    }


# ------------------------------------------------------------------ 2. Test 3: DiagTile TriMul & 64x64 Norm Sparsity


def _quant_trimul_operand_offdiag(
    x: torch.Tensor,
    off_mask: torch.Tensor,
    fmt: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Quantize ``x [C, M, K]`` strictly on ``off_mask [1, M, K]``; returns ``(x_hi, x_lo_or_None)``."""
    xf = x.float()
    if fmt == "exact":
        return xf, None
    clean = torch.where(off_mask, xf, torch.zeros_like(xf))
    if fmt == "int8_1x64":
        q = quant_int8_sym(clean, 64, valid=off_mask).float()
        return torch.where(off_mask, q, xf), None
    if fmt == "fp8":
        q = quant_fp8_fp32scale_last(clean).float()
        return torch.where(off_mask, q, xf), None
    if fmt == "nvfp4":
        q = gate71.quant_nvfp4_per_channel_fast(clean, 16).float()
        return torch.where(off_mask, q, xf), None
    if fmt == "nvfp4_2limb":
        hi, lo = gate71.quant_nvfp4_2limb_split(clean, group_size=16, per_channel=True)
        hi_f = torch.where(off_mask, hi.float(), xf)
        lo_f = torch.where(off_mask, lo.float(), torch.zeros_like(xf))
        return hi_f, lo_f
    raise ValueError(f"unsupported Gate 74 TriMul format {fmt!r}")


@torch.no_grad()
def diagtile_trimul_contraction(
    l_blk: torch.Tensor,
    r_blk: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
    width: int = 1,
    fmt: str = "nvfp4",
    use_bf16_exact: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact tiled ``DiagTile`` TriMul contraction: ``BF16`` on ``tk`` overlapping ``ti`` or ``tj``, quantized elsewhere."""
    c_dim, r_cnt, n = l_blk.shape
    dev = l_blk.device
    lf = l_blk.to(torch.bfloat16).float() if use_bf16_exact else l_blk.float()
    rf = r_blk.to(torch.bfloat16).float() if use_bf16_exact else r_blk.float()

    rp = row_pos.to(device=dev, dtype=torch.long)
    k_idx = torch.arange(n, device=dev)
    off_l = ((rp[:, None] - k_idx[None, :]).abs() > int(width)).unsqueeze(0)  # [1, R, N]
    off_r = ((k_idx[:, None] - k_idx[None, :]).abs() > int(width)).unsqueeze(0)  # [1, N, N]

    l_hi, l_lo = _quant_trimul_operand_offdiag(l_blk, off_l, fmt)
    r_hi, r_lo = _quant_trimul_operand_offdiag(r_blk, off_r, fmt)

    out = torch.bmm(l_hi, r_hi.transpose(1, 2))
    if l_lo is not None and r_lo is not None:
        out.add_(torch.bmm(l_hi, r_lo.transpose(1, 2)))
        out.add_(torch.bmm(l_lo, r_hi.transpose(1, 2)))

    n_kt = math.ceil(n / bk)
    ti_r = rp // bm
    i_lo = (ti_r * bm - int(width)).clamp_min(0)
    i_hi = ((ti_r + 1) * bm + int(width)).clamp_max(n)

    tj_j = k_idx // bn
    j_lo = (tj_j * bn - int(width)).clamp_min(0)
    j_hi = ((tj_j + 1) * bn + int(width)).clamp_max(n)

    diag_tile_pairs = 0
    total_tile_pairs = r_cnt * n * n_kt

    for tk in range(n_kt):
        k0 = tk * bk
        k1 = min(k0 + bk, n)
        m_l = (k0 < i_hi) & (k1 > i_lo)  # [R]
        m_r = (k0 < j_hi) & (k1 > j_lo)  # [N]
        cnt_l = int(m_l.sum().item())
        cnt_r = int(m_r.sum().item())
        diag_tile_pairs += cnt_l * n + (r_cnt - cnt_l) * cnt_r
        if cnt_l == 0 and cnt_r == 0:
            continue

        if cnt_l > 0:
            li = m_l.nonzero(as_tuple=False).squeeze(-1)
            ex_sub = torch.bmm(lf[:, li, k0:k1], rf[:, :, k0:k1].transpose(1, 2))
            q_sub = torch.bmm(l_hi[:, li, k0:k1], r_hi[:, :, k0:k1].transpose(1, 2))
            if l_lo is not None and r_lo is not None:
                q_sub.add_(torch.bmm(l_hi[:, li, k0:k1], r_lo[:, :, k0:k1].transpose(1, 2)))
                q_sub.add_(torch.bmm(l_lo[:, li, k0:k1], r_hi[:, :, k0:k1].transpose(1, 2)))
            out[:, li, :] += ex_sub - q_sub

        if cnt_r > 0 and cnt_l < r_cnt:
            nli = (~m_l).nonzero(as_tuple=False).squeeze(-1)
            rj = m_r.nonzero(as_tuple=False).squeeze(-1)
            ex_sub = torch.bmm(lf[:, nli, k0:k1], rf[:, rj, k0:k1].transpose(1, 2))
            q_sub = torch.bmm(l_hi[:, nli, k0:k1], r_hi[:, rj, k0:k1].transpose(1, 2))
            if l_lo is not None and r_lo is not None:
                q_sub.add_(torch.bmm(l_hi[:, nli, k0:k1], r_lo[:, rj, k0:k1].transpose(1, 2)))
                q_sub.add_(torch.bmm(l_lo[:, nli, k0:k1], r_hi[:, rj, k0:k1].transpose(1, 2)))
            out[:, nli[:, None], rj[None, :]] += ex_sub - q_sub

    gh_frac = float(diag_tile_pairs) / max(float(total_tile_pairs), 1.0)
    return out, {
        "group_h_tile_frac": round(gh_frac, 6),
        "group_l_tile_frac": round(1.0 - gh_frac, 6),
    }


def _gini_nonneg(vals: torch.Tensor) -> float:
    """Compute exact Gini coefficient over a 1D non-negative tensor."""
    v = vals.float().reshape(-1)
    n = int(v.numel())
    if n == 0:
        return 0.0
    tot = float(v.sum().item())
    if tot <= 1e-30:
        return 0.0
    sv, _ = torch.sort(v)
    idx = torch.arange(1, n + 1, device=v.device, dtype=torch.float32)
    return float(((2.0 * idx - n - 1.0) * sv).sum().item() / (n * tot))


@torch.no_grad()
def compute_trimul_tile_norm_stats(
    r_ex: torch.Tensor,
    *,
    bk: int = 64,
    gammas: Sequence[float] = (0.25, 0.50, 0.60, 0.75),
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute ``64x64`` off-diagonal tile Frobenius norms, Gini, and energy retention across ``gammas``."""
    c_dim, n, _ = r_ex.shape
    dev = r_ex.device
    nt = math.ceil(n / bk)
    pad = nt * bk - n

    sq_map = torch.zeros((n, n), device=dev, dtype=torch.float32)
    for c0 in range(0, c_dim, 16):
        c1 = min(c0 + 16, c_dim)
        sq_map.add_(r_ex[c0:c1].float().square().sum(dim=0))
    if pad:
        sq_map = F.pad(sq_map, (0, pad, 0, pad), value=0.0)
    tile_sq = sq_map.view(nt, bk, nt, bk).sum(dim=(1, 3))  # [nt, nt]
    tile_norm = tile_sq.clamp_min(0.0).sqrt()

    t_idx = torch.arange(nt, device=dev)
    diag_t = (t_idx[:, None] - t_idx[None, :]).abs() <= 1  # DiagTile 64x64 protected
    off_t = ~diag_t

    off_norms = tile_norm[off_t]
    off_sq = tile_sq[off_t]
    tot_off_e = max(float(off_sq.sum().item()), 1e-30)
    sorted_sq, _ = torch.sort(off_sq)
    n_off = int(sorted_sq.numel())

    energy_kept: dict[str, float] = {}
    for g in gammas:
        n_drop = min(n_off, int(math.floor(float(g) * n_off)))
        kept_e = float(sorted_sq[n_drop:].sum().item()) / tot_off_e if n_off > 0 else 1.0
        energy_kept[f"g{int(round(g * 100)):02d}"] = round(kept_e, 6)

    stats = {
        "n_tiles": nt,
        "offdiag_tile_count": n_off,
        "tile_norm_gini": round(_gini_nonneg(off_norms), 6),
        "tile_energy_gini": round(_gini_nonneg(off_sq), 6),
        "offdiag_energy_kept": energy_kept,
    }
    return tile_norm, diag_t, stats


@torch.no_grad()
def compute_trimul_left_tile_norms(
    l_ex: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    bk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-row ``1 x bk`` Frobenius tile norms ``[R, nt]`` and ``DiagTile`` mask ``[R, nt]`` for ``l_ex``."""
    c_dim, r_cnt, n = l_ex.shape
    dev = l_ex.device
    nt = math.ceil(n / bk)
    pad = nt * bk - n
    sq = torch.zeros((r_cnt, n), device=dev, dtype=torch.float32)
    for c0 in range(0, c_dim, 16):
        c1 = min(c0 + 16, c_dim)
        sq.add_(l_ex[c0:c1].float().square().sum(dim=0))
    if pad:
        sq = F.pad(sq, (0, pad), value=0.0)
    l_norm = sq.view(r_cnt, nt, bk).sum(dim=-1).clamp_min(0.0).sqrt()  # [R, nt]
    ti_r = row_pos.to(device=dev, dtype=torch.long) // bk
    tk_idx = torch.arange(nt, device=dev)
    l_diag = (ti_r[:, None] - tk_idx[None, :]).abs() <= 1
    return l_norm, l_diag


@torch.no_grad()
def trimul_norm_sparse_contraction(
    l_blk: torch.Tensor,
    r_blk: torch.Tensor,
    row_pos: torch.Tensor,
    tile_norm_r: torch.Tensor,
    diag_t_r: torch.Tensor,
    *,
    gamma: float,
    bk: int = 64,
    width: int = 1,
    fmt: str = "exact",
    use_bf16_exact: bool = True,
    tile_norm_l: torch.Tensor | None = None,
    diag_t_l: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Drop lowest-norm ``gamma`` fraction of off-diagonal ``64x64`` tiles per operand while preserving ``DiagTile``."""
    _, r_cnt, n = l_blk.shape
    dev = l_blk.device
    nt = tile_norm_r.shape[0]
    off_r = ~diag_t_r
    n_off_r = int(off_r.sum().item())
    n_drop_r = min(n_off_r, int(math.floor(float(gamma) * n_off_r))) if gamma > 0.0 else 0

    keep_r_tiles = torch.ones((nt, nt), device=dev, dtype=torch.bool)
    if n_drop_r > 0 and n_off_r > 0:
        scores_r = torch.where(off_r, tile_norm_r, torch.full_like(tile_norm_r, float("inf")))
        flat_drop_r = torch.topk(scores_r.reshape(-1), k=n_drop_r, largest=False, sorted=False).indices
        keep_flat_r = keep_r_tiles.reshape(-1)
        keep_flat_r[flat_drop_r] = False
        keep_r_tiles = keep_flat_r.view(nt, nt) | diag_t_r

    if tile_norm_l is None or diag_t_l is None:
        tile_norm_l, diag_t_l = compute_trimul_left_tile_norms(l_blk, row_pos, bk=bk)
    off_l = ~diag_t_l
    keep_l_tiles = torch.ones((r_cnt, nt), device=dev, dtype=torch.bool)
    if gamma > 0.0:
        for ri in range(r_cnt):
            n_off_ri = int(off_l[ri].sum().item())
            n_drop_ri = min(n_off_ri, int(math.floor(float(gamma) * n_off_ri)))
            if n_drop_ri > 0:
                sc_ri = torch.where(off_l[ri], tile_norm_l[ri], torch.full_like(tile_norm_l[ri], float("inf")))
                drop_ri = torch.topk(sc_ri, k=n_drop_ri, largest=False, sorted=False).indices
                keep_l_tiles[ri, drop_ri] = False
        keep_l_tiles = keep_l_tiles | diag_t_l

    keep_l = keep_l_tiles.repeat_interleave(bk, dim=1)[:, :n]  # [R, N]
    keep_r = keep_r_tiles.repeat_interleave(bk, dim=0)[:n, :].repeat_interleave(bk, dim=1)[:, :n]  # [N, N]

    l_pruned = l_blk * keep_l[None, :, :].to(l_blk.dtype)
    r_pruned = r_blk * keep_r[None, :, :].to(r_blk.dtype)
    out, dt_stats = diagtile_trimul_contraction(
        l_pruned, r_pruned, row_pos, bm=bk, bn=bk, bk=bk, width=width, fmt=fmt, use_bf16_exact=use_bf16_exact
    )
    actual_dropped_r = float((~keep_r_tiles & off_r).sum().item()) / max(float(n_off_r), 1.0)
    actual_dropped_l = float((~keep_l_tiles & off_l).sum().item()) / max(float(off_l.sum().item()), 1.0)
    return out, {
        **dt_stats,
        "dropped_offdiag_tile_frac": round(actual_dropped_r, 6),
        "dropped_offdiag_left_tile_frac": round(actual_dropped_l, 6),
    }


@torch.no_grad()
def evaluate_t3_cell(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    c_chunk: int = 16,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate Gate 74 Test 3A (DiagTile TriMul) and Test 3B (64x64 Frobenius-norm sparsity) on one real cell."""
    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    l_ex, r_ex, x_rows_ex, _ = _project_trimul_slices(
        act, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance
    )
    c_dim = l_ex.shape[0]
    dev = act.device

    raw_ref = torch.empty((c_dim, r_cnt, n_v), device=dev, dtype=torch.float32)
    for c0 in range(0, c_dim, c_chunk):
        c1 = min(c0 + c_chunk, c_dim)
        raw_ref[c0:c1] = torch.bmm(l_ex[c0:c1].float(), r_ex[c0:c1].float().transpose(1, 2))

    raw_nulls = [torch.empty_like(raw_ref) for _ in range(3)]
    for s_idx in range(3):
        g_l = torch.Generator(device=dev).manual_seed(seed * 1009 + s_idx * 17)
        g_r = torch.Generator(device=dev).manual_seed(seed * 1009 + s_idx * 17 + 7)
        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            raw_nulls[s_idx][c0:c1] = torch.bmm(
                _bf16_ulp_noise(l_ex[c0:c1], g_l), _bf16_ulp_noise(r_ex[c0:c1], g_r).transpose(1, 2)
            )

    valid_vec = torch.ones((r_cnt, n_v), device=dev, dtype=torch.bool)
    raw_ref_rnc = raw_ref.movedim(0, -1).contiguous()
    blk_ref = _trimul_epilogue(raw_ref, x_rows_ex, w, fast_variance=fast_variance)
    null_raw = _null_mean([error_summary(per_vector_errors(rn.movedim(0, -1), raw_ref_rnc, valid_vec)) for rn in raw_nulls])
    null_blk = _null_mean([
        error_summary(per_vector_errors(_trimul_epilogue(rn, x_rows_ex, w, fast_variance=fast_variance), blk_ref, valid_vec))
        for rn in raw_nulls
    ])
    del raw_nulls

    def _score_arm(raw_arm: torch.Tensor, extra: Mapping[str, float]) -> dict[str, Any]:
        r_err = per_vector_errors(raw_arm.movedim(0, -1), raw_ref_rnc, valid_vec)
        b_err = per_vector_errors(_trimul_epilogue(raw_arm, x_rows_ex, w, fast_variance=fast_variance), blk_ref, valid_vec)
        return {
            "raw_vs_null": _ratio_record(r_err, null_raw),
            "block_vs_null": _ratio_record(b_err, null_blk),
            **extra,
        }

    # Part 3A: DiagTile TriMul parity arms.
    t3a_specs: tuple[tuple[str, str, int, int, int], ...] = (
        ("ctrl_int8_1x64_w1", "scalar_int8_1x64", 1, 1, 1),
        ("diagtile_int8_1x64_64x64", "int8_1x64", 64, 64, 64),
        ("diagtile_int8_1x64_128x32", "int8_1x64", 128, 128, 32),
        ("diagtile_fp8_64x64", "fp8", 64, 64, 64),
        ("diagtile_nvfp4_1limb_64x64", "nvfp4", 64, 64, 64),
        ("diagtile_nvfp4_1limb_128x32", "nvfp4", 128, 128, 32),
        ("diagtile_nvfp4_2limb_64x64", "nvfp4_2limb", 64, 64, 64),
        ("pos_ctrl_raw_nvfp4_1limb", "raw_nvfp4", 1, 1, 1),
    )
    arms_out: dict[str, Any] = {}
    for arm_name, mode, bm, bn, bk in t3a_specs:
        raw_arm = torch.empty_like(raw_ref)
        st: dict[str, float] = {}
        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            if mode == "scalar_int8_1x64":
                raw_arm[c0:c1] = diag_excised_trimul_contraction(
                    l_ex[c0:c1], r_ex[c0:c1], row_pos, width=1, fmt="int8_1x64", use_r64=False
                )
            elif mode == "raw_nvfp4":
                raw_arm[c0:c1] = diag_excised_trimul_contraction(
                    l_ex[c0:c1], r_ex[c0:c1], row_pos, width=None, fmt="nvfp4", use_r64=False
                )
            else:
                raw_arm[c0:c1], st = diagtile_trimul_contraction(
                    l_ex[c0:c1], r_ex[c0:c1], row_pos, bm=bm, bn=bn, bk=bk, width=1, fmt=mode
                )
        arms_out[arm_name] = _score_arm(raw_arm, st)
        del raw_arm

    # Part 3B: Pairmixer 2D 64x64 Frobenius-norm tile sparsity (per-operand tile norms).
    tile_norm, diag_t, norm_stats = compute_trimul_tile_norm_stats(r_ex, bk=64)
    tile_norm_l, diag_t_l = compute_trimul_left_tile_norms(l_ex, row_pos, bk=64)
    t3b_specs: tuple[tuple[str, float, str], ...] = (
        ("norm_sparse_bf16_g25", 0.25, "exact"),
        ("norm_sparse_bf16_g50", 0.50, "exact"),
        ("norm_sparse_bf16_g60", 0.60, "exact"),
        ("norm_sparse_bf16_g75", 0.75, "exact"),
        ("norm_sparse_nvfp4_g50", 0.50, "nvfp4"),
        ("norm_sparse_nvfp4_g75", 0.75, "nvfp4"),
    )
    for arm_name, gamma, fmt in t3b_specs:
        raw_arm = torch.empty_like(raw_ref)
        st = {}
        for c0 in range(0, c_dim, c_chunk):
            c1 = min(c0 + c_chunk, c_dim)
            raw_arm[c0:c1], st = trimul_norm_sparse_contraction(
                l_ex[c0:c1], r_ex[c0:c1], row_pos, tile_norm, diag_t,
                gamma=gamma, bk=64, width=1, fmt=fmt,
                tile_norm_l=tile_norm_l, diag_t_l=diag_t_l,
            )
        arms_out[arm_name] = _score_arm(raw_arm, st)
        del raw_arm

    del l_ex, r_ex, raw_ref, tile_norm, diag_t, tile_norm_l, diag_t_l
    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "outgoing": bool(outgoing),
        "null_raw": null_raw,
        "null_block": null_blk,
        "tile_norm_stats": norm_stats,
        "arms": arms_out,
    }


def evaluate_t3_verdict(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Test 3A DiagTile TriMul and Test 3B Pairmixer sparsity across all 30 canonical cells."""
    if not cells:
        return {
            "total_cells": 0,
            "summary": {},
            "by_target": {},
            "t3a_diagtile_go": False,
            "t3b_pairmixer_g50_go": False,
            "tile_norm_gini_med": None,
        }
    summary = gate68._aggregate_trimul(list(cells))
    by_target_cells: dict[str, list[Mapping[str, Any]]] = {}
    for c in cells:
        by_target_cells.setdefault(f"{c.get('case', 'unknown')}/{c.get('model', 'unknown')}", []).append(c)
    by_target = {tk: gate68._aggregate_trimul(cs) for tk, cs in sorted(by_target_cells.items())}

    n_tot = len(cells)
    ctrl_ok = summary.get("ctrl_int8_1x64_w1", {}).get("rule7_pass", 0) == n_tot
    pos_ok = summary.get("pos_ctrl_raw_nvfp4_1limb", {}).get("rule7_pass", n_tot) < n_tot
    dt_nv4_ok = (
        summary.get("diagtile_nvfp4_1limb_64x64", {}).get("rule7_pass", 0) == n_tot
        or summary.get("diagtile_nvfp4_1limb_128x32", {}).get("rule7_pass", 0) == n_tot
    )
    dt_i8_ok = (
        summary.get("diagtile_int8_1x64_64x64", {}).get("rule7_pass", 0) == n_tot
        and summary.get("diagtile_int8_1x64_128x32", {}).get("rule7_pass", 0) == n_tot
    )
    pm_g50_ok = any(
        summary.get(a, {}).get("rule7_pass", 0) == n_tot
        for a in (
            "norm_sparse_bf16_g50",
            "norm_sparse_bf16_g60",
            "norm_sparse_bf16_g75",
            "norm_sparse_nvfp4_g50",
            "norm_sparse_nvfp4_g75",
        )
    )
    ginis = [float(c["tile_norm_stats"]["tile_norm_gini"]) for c in cells if "tile_norm_stats" in c]
    e_g50 = [float(c["tile_norm_stats"]["offdiag_energy_kept"]["g50"]) for c in cells if "tile_norm_stats" in c]
    e_g75 = [float(c["tile_norm_stats"]["offdiag_energy_kept"]["g75"]) for c in cells if "tile_norm_stats" in c]

    return {
        "total_cells": n_tot,
        "summary": summary,
        "by_target": by_target,
        "ctrl_int8_all_pass": bool(ctrl_ok),
        "diagtile_int8_all_pass": bool(dt_i8_ok),
        "diagtile_nvfp4_1limb_all_pass": bool(dt_nv4_ok),
        "pos_ctrl_raw_nvfp4_fails": bool(pos_ok),
        "t3a_diagtile_go": bool(ctrl_ok and pos_ok and dt_nv4_ok),
        "t3b_pairmixer_g50_go": bool(pm_g50_ok),
        "tile_norm_gini_med": round(statistics.median(ginis), 4) if ginis else None,
        "offdiag_energy_kept_g50_med": round(statistics.median(e_g50), 4) if e_g50 else None,
        "offdiag_energy_kept_g75_med": round(statistics.median(e_g75), 4) if e_g75 else None,
    }


@torch.no_grad()
def _run_l2_target(
    stage_kind: str,
    model_name: str,
    case_spec: Any,
    *,
    device: torch.device,
    backend: str,
    weights_path: Path | None,
    seed: int = 1,
    probe_recycle: int = 1,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
) -> dict[str, Any]:
    """Run all 10 sampled cells (5 blocks x 2 dirs) for ``t1`` (TriAttn) or ``t3`` (TriMul) on one target."""
    t0 = time.perf_counter()
    params, config, batch, n_tokens, af3_model, af3_gathers, b2_prec = gate73._load_target_model_and_batch(
        model_name, case_spec, device=device, backend=backend, weights_path=weights_path, seed=seed
    )
    recycles = DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES
    target_pass = min(max(0, int(probe_recycle)), recycles)
    b2_msa_idx = (
        boltz2_model.msa_indices_for_passes(batch, recycles + 1, generator=torch.Generator("cpu").manual_seed(seed))
        if model_name == "boltz2"
        else None
    )

    orig_pf = trunk_gpu.pairformer_stack
    cells: list[dict[str, Any]] = []
    state = {"pass_idx": -1}

    @torch.no_grad()
    def _pf_wrapper(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        state["pass_idx"] += 1
        if int(state["pass_idx"]) != target_pass:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        sampled = _sampled_blocks(len(blocks))
        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        for b_idx, blk in enumerate(blocks):
            if b_idx in sampled:
                if stage_kind == "t1":
                    for tr_flag, ta_w in (
                        (False, blk.pair.triangle_attention_starting),
                        (True, blk.pair.triangle_attention_ending),
                    ):
                        cell = evaluate_t1_cell(
                            act, pair_mask, ta_w, transpose=tr_flag,
                            fast_variance=conventions.triangle_attention_fast_variance,
                            bias_from_untransposed=conventions.bias_from_untransposed,
                            key_mask_swapped=conventions.key_mask_swapped,
                            mask_mode=conventions.triangle_mask_mode,
                            sample_rows=sample_rows,
                            seed=seed + b_idx * 47 + (1 if tr_flag else 0),
                        )
                        cell.update({"case": case_spec.name, "model": model_name, "block": int(b_idx)})
                        cells.append(cell)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                else:
                    for out_flag, tm_w in (
                        (True, blk.pair.triangle_multiplication_outgoing),
                        (False, blk.pair.triangle_multiplication_incoming),
                    ):
                        cell = evaluate_t3_cell(
                            act, pair_mask, tm_w, outgoing=out_flag,
                            fast_variance=conventions.triangle_multiplication_fast_variance,
                            sample_rows=sample_rows,
                            seed=seed + b_idx * 53 + (0 if out_flag else 1),
                        )
                        cell.update({"case": case_spec.name, "model": model_name, "block": int(b_idx)})
                        cells.append(cell)
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
            act, s_act = trunk_gpu._pairformer_iteration(
                blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
            )
        raise _StopAfterTrunkRecycles()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", _pf_wrapper)]), contextlib.suppress(_StopAfterTrunkRecycles):
        if model_name == "af3":
            assert af3_model is not None
            af3_model.run_trunk(
                batch, num_recycles=recycles, generator=torch.Generator("cpu").manual_seed(seed), gathers=af3_gathers
            )
        else:
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=recycles, sampling_steps=2, samples=1,
                msa_indices=b2_msa_idx, draws=draws, mode="recompute", precision=b2_prec,
                config=config, offload=_boltz2_probe_offload(),
            )

    del params, config, batch, af3_model, af3_gathers, b2_prec
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    agg = _aggregate_t1_cells(cells) if stage_kind == "t1" else gate68._aggregate_trimul(cells)
    return {
        "case": case_spec.name,
        "model": model_name,
        "tokens": n_tokens,
        "probe_recycle": target_pass,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": agg,
        "cells": cells,
    }


def _run_l2_stage(args: argparse.Namespace, stage_kind: str) -> dict[str, Any]:
    out_path = args.out / f"gate74_{stage_kind}.json"
    if args.resume and out_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if cached.get("stage") == stage_kind and cached.get("completed") is True:
            print(f"[gate74-{stage_kind}] resumed completed {out_path}", flush=True)
            return cached

    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    targets = gate73._select_probe_targets(cases_filter, models)
    discovered = {
        c.name: c
        for c in bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=list({t[0] for t in targets}))
    }
    dev = torch.device(args.device)
    cache_dir = args.out / f"{stage_kind}_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_cells: list[dict[str, Any]] = []
    target_results: dict[str, Any] = {}
    for cname, mname in targets:
        tkey = f"{cname}/{mname}"
        tfile = cache_dir / f"{cname}_{mname}.json"
        if args.resume and tfile.is_file():
            res = json.loads(tfile.read_text(encoding="utf-8"))
            print(f"[gate74-{stage_kind}] resumed target {tkey}", flush=True)
        else:
            if cname not in discovered:
                raise FileNotFoundError(f"case {cname!r} not found under {args.prepared_dir}")
            print(f"[gate74-{stage_kind}] running {tkey} ...", flush=True)
            res = _run_l2_target(
                stage_kind, mname, discovered[cname], device=dev, backend=args.backend,
                weights_path=args.weights, seed=int(args.seed), probe_recycle=int(args.probe_recycle),
                sample_rows=int(args.sample_rows),
            )
            bench_driver._write_json_atomic(tfile, res)
            print(f"[gate74-{stage_kind}] done {tkey} ({res['elapsed_s']}s)", flush=True)
        target_results[tkey] = {k: v for k, v in res.items() if k != "cells"}
        all_cells.extend(res["cells"])

    verdict = evaluate_t1_verdict(all_cells) if stage_kind == "t1" else evaluate_t3_verdict(all_cells)
    payload = {
        "gate": "gate74",
        "stage": stage_kind,
        "completed": True,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "probe_recycle": int(args.probe_recycle),
        "targets": target_results,
        "verdict": verdict,
        "cells": all_cells,
    }
    bench_driver._write_json_atomic(out_path, payload)
    print(f"[gate74-{stage_kind}] wrote {out_path}", flush=True)
    return payload


def run_stage_t1(args: argparse.Namespace) -> dict[str, Any]:
    return _run_l2_stage(args, "t1")


def run_stage_t3(args: argparse.Namespace) -> dict[str, Any]:
    return _run_l2_stage(args, "t3")


def run_stage_l2(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage A (Test 1 + Test 3) and write ``gate74_l2_summary.json``."""
    t1 = run_stage_t1(args)
    t3 = run_stage_t3(args)
    doc = {
        "gate": "gate74",
        "stage": "l2",
        "completed": True,
        "commit": _git_head(),
        "t1_verdict": t1["verdict"],
        "t3_verdict": t3["verdict"],
    }
    bench_driver._write_json_atomic(args.out / "gate74_l2_summary.json", doc)
    return doc


# ------------------------------------------------------------------ 3. Tiered Z Storage & L3 Full-Grid Operators


def compute_gate74_tiered_z_bytes_per_pair(
    n: int,
    *,
    group_h_frac: float = 0.10,
    union_diag_tiles: bool = True,
) -> dict[str, Any]:
    """Compute exact GPU, Host, 1D-diagonal, and total bytes/pair for Tiered Split-Precision Z storage."""
    n_int = int(n)
    if n_int <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0.0 <= group_h_frac <= 1.0):
        raise ValueError(f"group_h_frac must lie in [0, 1], got {group_h_frac}")
    pairs = n_int * n_int
    nt = math.ceil(n_int / TILE_SPATIAL)
    total_tiles = nt * nt
    n_diag_tiles = nt
    n_off_tiles = total_tiles - n_diag_tiles

    if union_diag_tiles:
        n_h_off = min(n_off_tiles, int(math.ceil(float(group_h_frac) * n_off_tiles)))
        n_h_tiles = n_diag_tiles + n_h_off
    else:
        n_h_tiles = min(total_tiles, max(n_diag_tiles, int(math.ceil(float(group_h_frac) * total_tiles))))
    n_l_tiles = total_tiles - n_h_tiles
    f_h = float(n_h_tiles) / max(float(total_tiles), 1.0)
    f_l = 1.0 - f_h

    # Per-channel 16x16x1 FP16 scales = 256 B per 16x16 tile (1.0 B/pair when divisible by 16).
    scale_bytes = total_tiles * C_PAIR * 2
    # Payload bytes: Group H GPU = 128 B/pair (INT8), Group L GPU = 64 B/pair (INT4); Host = 64 B/pair (INT4) everywhere.
    gpu_payload_exact = pairs * (f_h * 128.0 + f_l * 64.0)
    host_payload_exact = pairs * 64.0
    diag_1d_bytes = n_int * C_PAIR * 2

    gpu_off_bp = (gpu_payload_exact + scale_bytes) / pairs
    host_off_bp = (host_payload_exact + scale_bytes) / pairs
    gpu_tot_bp = (gpu_payload_exact + scale_bytes + diag_1d_bytes) / pairs
    ctrl_host_bp = 136.0
    return {
        "n": n_int,
        "nt": nt,
        "group_h_frac_cfg": float(group_h_frac),
        "union_diag_tiles": bool(union_diag_tiles),
        "group_h_tile_count": int(n_h_tiles),
        "group_l_tile_count": int(n_l_tiles),
        "actual_group_h_tile_frac": round(f_h, 6),
        "gpu_offdiag_bytes_per_pair": round(gpu_off_bp, 6),
        "host_offdiag_bytes_per_pair": round(host_off_bp, 6),
        "diag_1d_bytes": int(diag_1d_bytes),
        "gpu_total_bytes_per_pair": round(gpu_tot_bp, 6),
        "host_total_bytes_per_pair": round(host_off_bp, 6),
        "total_bytes_per_pair": round(gpu_tot_bp + host_off_bp, 6),
        "host_reduction_vs_int4_i8lo_pct": round(100.0 * (1.0 - host_off_bp / ctrl_host_bp), 4),
    }


def _quant_sym_tile16_c1(
    xf: torch.Tensor, vm: torch.Tensor, qmax: float | torch.Tensor
) -> torch.Tensor:
    """Symmetric per-channel ``16x16x1`` quantization with FP16 scales on padded ``[R, N, C]`` tensor."""
    r_cnt, n_cols, c_dim = xf.shape
    n_tr = math.ceil(r_cnt / TILE_SPATIAL)
    n_tc = math.ceil(n_cols / TILE_SPATIAL)
    pad_r = n_tr * TILE_SPATIAL - r_cnt
    pad_c = n_tc * TILE_SPATIAL - n_cols

    clean = torch.where(vm, xf, torch.zeros_like(xf))
    if pad_r or pad_c:
        clean = F.pad(clean, (0, 0, 0, pad_c, 0, pad_r))
    t = clean.view(n_tr, TILE_SPATIAL, n_tc, TILE_SPATIAL, c_dim)
    amax = t.abs().amax(dim=(1, 3), keepdim=True)  # [n_tr, 1, n_tc, 1, C]
    if isinstance(qmax, torch.Tensor):
        qm = qmax.to(device=xf.device, dtype=torch.float32)
        s = (amax / qm).clamp_min(SCALE_FLOOR).to(torch.float16).float()
        q = torch.round(t / s).clamp(-qm, qm)
    else:
        qf = float(qmax)
        s = (amax / qf).clamp_min(SCALE_FLOOR).to(torch.float16).float()
        q = torch.round(t / s).clamp(-qf, qf)
    dec = (q * s).reshape(n_tr * TILE_SPATIAL, n_tc * TILE_SPATIAL, c_dim)[:r_cnt, :n_cols, :]
    return torch.where(vm, dec, xf)


@torch.no_grad()
def quantize_tiered_z_inplace(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    group_h_frac: float = 0.10,
    union_diag_tiles: bool = True,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict[str, Any]:
    """In-place Tiered Split-Precision Z: ``i==j`` BF16, ``Group H`` ``8b+4b`` (12b), ``Group L`` ``4b+4b`` (8b).

    Symmetric across ``(ti, tj)`` and ``(tj, ti)`` so symmetric inputs stay bit-exact transpose-symmetric.
    """
    n, _, c_dim = act.shape
    dev = act.device
    nt = math.ceil(n / TILE_SPATIAL)
    pm_bool = pair_mask > 0.5
    chunk = max(TILE_SPATIAL, (int(chunk_rows) // TILE_SPATIAL) * TILE_SPATIAL)

    # Pass 1: symmetric off-diagonal 16x16 tile amax for deterministic precision-group routing.
    t_amax = torch.zeros((nt, nt), device=dev, dtype=torch.float32)
    t_valid = torch.zeros((nt, nt), device=dev, dtype=torch.bool)
    col_idx = torch.arange(n, device=dev)
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        tr0 = r0 // TILE_SPATIAL
        n_tr = math.ceil((r1 - r0) / TILE_SPATIAL)
        row_idx = torch.arange(r0, r1, device=dev)
        off_m = (row_idx[:, None] != col_idx[None, :]) & pm_bool[r0:r1]  # [rc, N]
        sub = act[r0:r1].float().abs().amax(dim=-1)  # [rc, N]
        sub = torch.where(off_m, sub, torch.zeros_like(sub))
        pad_r = n_tr * TILE_SPATIAL - (r1 - r0)
        pad_c = nt * TILE_SPATIAL - n
        if pad_r or pad_c:
            sub = F.pad(sub, (0, pad_c, 0, pad_r), value=0.0)
            off_m = F.pad(off_m, (0, pad_c, 0, pad_r), value=False)
        t_amax[tr0 : tr0 + n_tr] = sub.view(n_tr, TILE_SPATIAL, nt, TILE_SPATIAL).amax(dim=(1, 3))
        t_valid[tr0 : tr0 + n_tr] = off_m.view(n_tr, TILE_SPATIAL, nt, TILE_SPATIAL).any(dim=(1, 3))

    t_amax_sym = torch.maximum(t_amax, t_amax.t())
    t_valid_sym = t_valid | t_valid.t()
    t_idx = torch.arange(nt, device=dev)
    diag_tiles = t_idx[:, None] == t_idx[None, :]
    upper_off = (t_idx[:, None] < t_idx[None, :]) & t_valid_sym

    n_valid_diag = int((diag_tiles & t_valid_sym).sum().item())
    n_valid_off_pairs = int(upper_off.sum().item())
    if union_diag_tiles:
        n_sel_pairs = min(n_valid_off_pairs, int(math.ceil(float(group_h_frac) * n_valid_off_pairs)))
    else:
        n_valid_tot = n_valid_diag + 2 * n_valid_off_pairs
        target_tot = int(math.ceil(float(group_h_frac) * n_valid_tot))
        n_sel_pairs = min(n_valid_off_pairs, max(0, (target_tot - n_valid_diag + 1) // 2))

    group_h_tiles = diag_tiles & t_valid_sym
    if n_sel_pairs > 0 and n_valid_off_pairs > 0:
        upper_scores = torch.where(upper_off, t_amax_sym, torch.full_like(t_amax_sym, float("-inf")))
        flat_top = torch.topk(upper_scores.reshape(-1), k=n_sel_pairs, largest=True, sorted=False).indices
        sel_upper = torch.zeros_like(group_h_tiles).reshape(-1)
        sel_upper[flat_top] = True
        sel_u2 = sel_upper.view(nt, nt)
        group_h_tiles = group_h_tiles | sel_u2 | sel_u2.t()

    # Pass 2: single-pass per-tile qmax (Group H = INT8, Group L = INT4) for hi, then INT4 lo everywhere.
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        tr0 = r0 // TILE_SPATIAL
        n_tr = math.ceil((r1 - r0) / TILE_SPATIAL)
        row_idx = torch.arange(r0, r1, device=dev)
        off_m = (row_idx[:, None] != col_idx[None, :]) & pm_bool[r0:r1]  # [rc, N]
        vm = off_m.unsqueeze(-1).expand(-1, -1, c_dim)
        gh_tiles_sub = group_h_tiles[tr0 : tr0 + n_tr]  # [n_tr, nt]
        qmax_hi = torch.where(gh_tiles_sub, INT8_QMAX, INT4_QMAX)[:, None, :, None, None]

        xf = act[r0:r1].float()
        hi = _quant_sym_tile16_c1(xf, vm, qmax_hi)
        lo = _quant_sym_tile16_c1(xf - hi, vm, INT4_QMAX)
        out_f = torch.where(vm, hi + torch.where(vm, lo, torch.zeros_like(lo)), xf)
        act[r0:r1].copy_(out_f.to(act.dtype))
        del xf, hi, lo, out_f

    n_valid_tot = max(int(t_valid_sym.sum().item()), 1)
    return {
        "n": n,
        "actual_group_h_tile_frac": round(float(group_h_tiles.sum().item()) / float(n_valid_tot), 6),
        "bytes_info": compute_gate74_tiered_z_bytes_per_pair(
            n, group_h_frac=group_h_frac, union_diag_tiles=union_diag_tiles
        ),
    }


@torch.no_grad()
def diagtile_trimul_l3(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fmt: str = "nvfp4",
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
    width: int = 1,
    band_rows: int | None = 64,
    contraction: str = "triton",
    backend: str = "triton",
    fast_variance: bool = True,
    residual: bool = True,
) -> torch.Tensor:
    """Full-grid ``DiagTile`` TriMul for L3 folds supporting ``nvfp4``, ``int8_1x64``, ``fp8``, and ``exact``."""
    n, _, c = act.shape
    dev = act.device
    mask_t = pair_mask.to(act.dtype)
    idx = torch.arange(n, device=dev)
    off_full = ((idx[:, None] - idx[None, :]).abs() > int(width)).unsqueeze(0)  # [1, N, N]
    valid_2d = (pair_mask > 0.5) if outgoing else (pair_mask.transpose(0, 1) > 0.5)
    off_b_mask = off_full & valid_2d.unsqueeze(0)

    def _quant_b_k_last(b_k: torch.Tensor) -> torch.Tensor:
        """Quantize ``b_k [C, N, N]`` (k on last axis) strictly on ``off_b_mask``."""
        if fmt == "exact":
            return b_k.clone()
        out_q = torch.empty_like(b_k)
        for c0 in range(0, c, 32):
            c1 = min(c0 + 32, c)
            q_hi, _ = _quant_trimul_operand_offdiag(b_k[c0:c1], off_b_mask, fmt)
            out_q[c0:c1] = q_hi.to(b_k.dtype)
        return out_q

    def _diagtile_band_contract(
        a_exact_k: torch.Tensor,
        a_q_k: torch.Tensor,
        b_exact_k: torch.Tensor,
        b_q_k: torch.Tensor,
        r0: int,
        r1: int,
        n_k: int,
    ) -> torch.Tensor:
        """Zero-sync contiguous-slice ``DiagTile`` ``[C, rb, N]`` = ``a_k @ b_k^T`` using native Tensor Core dtype."""
        # Use native act.dtype (BF16 Tensor Cores on GPU, FP32 on FP32 CPU tests) and restrict K to active prefix n_k.
        a_q_eff = a_q_k[:, :, :n_k]
        b_q_eff = b_q_k[:, :, :n_k]
        out = torch.bmm(a_q_eff, b_q_eff.transpose(1, 2))
        if fmt == "exact":
            return out
        rb = r1 - r0
        w_int = int(width)
        n_kt = math.ceil(n_k / bk)
        for tk in range(n_kt):
            k0 = tk * bk
            k1 = min(k0 + bk, n_k)
            r_lo = max(r0, max(0, (k0 - w_int) // bm) * bm)
            r_hi = min(r1, ((k1 + w_int - 1) // bm + 1) * bm)
            li_lo = max(0, r_lo - r0)
            li_hi = max(li_lo, r_hi - r0)

            rj_lo = max(0, max(0, (k0 - w_int) // bn) * bn)
            rj_hi = min(n, ((k1 + w_int - 1) // bn + 1) * bn)
            has_l = li_hi > li_lo
            has_r = rj_hi > rj_lo
            if not has_l and not has_r:
                continue

            if li_lo == 0 and li_hi == rb:
                ex_s = torch.bmm(a_exact_k[:, :, k0:k1], b_exact_k[:, :, k0:k1].transpose(1, 2))
                q_s = torch.bmm(a_q_k[:, :, k0:k1], b_q_k[:, :, k0:k1].transpose(1, 2))
                out.add_(ex_s - q_s)
            else:
                if has_l:
                    ex_s = torch.bmm(a_exact_k[:, li_lo:li_hi, k0:k1], b_exact_k[:, :, k0:k1].transpose(1, 2))
                    q_s = torch.bmm(a_q_k[:, li_lo:li_hi, k0:k1], b_q_k[:, :, k0:k1].transpose(1, 2))
                    out[:, li_lo:li_hi, :].add_(ex_s - q_s)
                if has_r:
                    b_ex_r = b_exact_k[:, rj_lo:rj_hi, k0:k1].transpose(1, 2)
                    b_q_r = b_q_k[:, rj_lo:rj_hi, k0:k1].transpose(1, 2)
                    if li_lo > 0:
                        ex_s = torch.bmm(a_exact_k[:, :li_lo, k0:k1], b_ex_r)
                        q_s = torch.bmm(a_q_k[:, :li_lo, k0:k1], b_q_r)
                        out[:, :li_lo, rj_lo:rj_hi].add_(ex_s - q_s)
                    if li_hi < rb:
                        ex_s = torch.bmm(a_exact_k[:, li_hi:, k0:k1], b_ex_r)
                        q_s = torch.bmm(a_q_k[:, li_hi:, k0:k1], b_q_r)
                        out[:, li_hi:, rj_lo:rj_hi].add_(ex_s - q_s)
        return out

    # Trailing k >= n_k_eff have pair_mask == 0 so a_k[:, :, k] == b_k[:, :, k] == 0 identically.
    k_any = valid_2d.any(dim=0)
    n_k_eff = int(torch.nonzero(k_any, as_tuple=False)[-1].item()) + 1 if bool(k_any.any().item()) else n

    if backend == "torch":
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a_full = p[:, 0].contiguous()
        b_full = p[:, 1].contiguous()
        a_k = a_full if outgoing else a_full.transpose(1, 2).contiguous()
        b_k = b_full if outgoing else b_full.transpose(1, 2).contiguous()
        b_q = _quant_b_k_last(b_k)
        band = n if band_rows is None else min(int(band_rows), n)
        cij_k = torch.empty((c, n, n), device=dev, dtype=act.dtype)
        for r0 in range(0, n, band):
            r1 = min(r0 + band, n)
            r_rows = torch.arange(r0, r1, device=dev)
            pm_r = valid_2d[r0:r1]
            off_a = (((r_rows[:, None] - idx[None, :]).abs() > int(width)) & pm_r).unsqueeze(0)
            a_sub = a_k[:, r0:r1, :]
            a_sub_q = a_sub.clone() if fmt == "exact" else torch.empty_like(a_sub)
            if fmt != "exact":
                for c0 in range(0, c, 32):
                    c1 = min(c0 + 32, c)
                    q_hi, _ = _quant_trimul_operand_offdiag(a_sub[c0:c1], off_a, fmt)
                    a_sub_q[c0:c1] = q_hi.to(act.dtype)
            cij_k[:, r0:r1, :] = _diagtile_band_contract(a_sub, a_sub_q, b_k, b_q, r0, r1, n_k_eff)
        cij = cij_k if outgoing else cij_k.transpose(1, 2).contiguous()
        out = layer_norm(cij.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(upd) if residual else upd

    band = max(bm, int(band_rows or bm))
    stages = TriangleMultiplicationStages(w, act, contraction=contraction, fast_variance=fast_variance, backend=backend)
    b = stages.new_operand(n, dev)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share
    b_k = b if outgoing else b.transpose(1, 2).contiguous()
    b_q = _quant_b_k_last(b_k)

    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        if outgoing:
            rows, dest, mask_rows = act[r0:r1], out[r0:r1], mask_t[r0:r1]
        else:
            rows, dest, mask_rows = act[:, r0:r1], out[:, r0:r1], mask_t[:, r0:r1]
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        a_k = a if outgoing else a.transpose(1, 2).contiguous()
        r_rows = torch.arange(r0, r1, device=dev)
        pm_r = valid_2d[r0:r1]
        off_a = (((r_rows[:, None] - idx[None, :]).abs() > int(width)) & pm_r).unsqueeze(0)
        a_q = a_k.clone() if fmt == "exact" else torch.empty_like(a_k)
        if fmt != "exact":
            for c0 in range(0, c, 32):
                c1 = min(c0 + 32, c)
                q_hi, _ = _quant_trimul_operand_offdiag(a_k[c0:c1], off_a, fmt)
                a_q[c0:c1] = q_hi.to(act.dtype)
        cij_k = _diagtile_band_contract(a_k, a_q, b_k, b_q, r0, r1, n_k_eff)
        cij = cij_k if outgoing else cij_k.transpose(1, 2).contiguous()
        stages._epilogue(cij, rows, dest, residual)
        del a, a_k, a_q, cij_k, cij
    del b, b_k, b_q
    return out


@torch.no_grad()
def precision_grouped_triattn_l3(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    arm_name: str,
    band_rows: int = 64,
    backend: str = "triton",
    r32_cache: dict[tuple[str, int], torch.Tensor] | None = None,
    fast_variance: bool = True,
    bias_from_untransposed: bool = True,
    key_mask_swapped: bool = False,
    mask_mode: str = "where",
    seed: int = 1,
) -> torch.Tensor:
    """Full-grid row-banded Precision-Grouped ``TriAttn`` for L3 folds (matching ``T1ArmSpec`` exact math)."""
    del mask_mode
    sp = _L3_EXTRA_TRIATTN_SPECS.get(arm_name) or T1_ARM_SPECS[arm_name]
    if sp.is_scalar_ctrl:
        raise ValueError(
            f"precision_grouped_triattn_l3 expects a tiled DiagTile/PG arm, got scalar control {arm_name!r}"
        )
    n = int(act.shape[0])
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads
    dev = act.device
    eff_backend = "torch" if backend == "torch" else "triton"

    b_full = torch.empty((heads, n, n), device=dev, dtype=act.dtype)
    layer_norm_linear(
        act, w.norm_scale, w.norm_offset, w.pair_bias,
        out=b_full.permute(1, 2, 0), fast_variance=fast_variance, backend=eff_backend,
    )
    b_eff = b_full.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else b_full
    del b_full

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_bool = km_raw > 0.5

    r32_key = (str(dev), dim)
    if r32_cache is not None and r32_key in r32_cache:
        r32 = r32_cache[r32_key]
    else:
        r32 = randomized_hadamard(dim, seed=0, device=dev)
        if r32_cache is not None:
            r32_cache[r32_key] = r32

    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    w_gate = w.gate.to(act.dtype).contiguous()
    w_out = w.output.to(act.dtype).contiguous()

    col_idx = torch.arange(n, device=dev)
    k_any = km_bool.any(dim=0)
    n_k_eff = int(torch.nonzero(k_any, as_tuple=False)[-1].item()) + 1 if bool(k_any.any().item()) else n
    r_any = km_bool.any(dim=1)
    n_r_eff = int(torch.nonzero(r_any, as_tuple=False)[-1].item()) + 1 if bool(r_any.any().item()) else 0

    use_triton_flash = (
        dev.type == "cuda"
        and eff_backend != "torch"
        and dim in (16, 32, 64)
        and sp.bq in (32, 64, 128)
        and sp.bk in (32, 64)
        and sp.selector in ("none", "coarse_qk_plus_b", "bias_max")
    )
    rc_step = 16 if n <= 2600 else (4 if n <= 4200 else 2)
    step = max(1, int(band_rows))
    for r0 in range(0, n_r_eff, step):
        r1 = min(r0 + step, n_r_eff)
        km_sub = km_bool[r0:r1]
        if not bool(km_sub.any().item()):
            continue
        row_pos = torch.arange(r0, r1, device=dev, dtype=torch.long)
        rows = act.transpose(0, 1)[r0:r1].contiguous() if transpose else act[r0:r1]
        x_ln = layer_norm(rows, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        proj = linear(x_ln, w_qkv)
        q_b, k_b, v_b = proj.split(hd, dim=-1)
        q_b = q_b.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        k_b = k_b.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        v_b = v_b.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()

        qf, kf, vf = q_b.float(), k_b.float(), v_b.float()
        ik_off = (row_pos[:, None] - col_idx[None, :]).abs() > int(sp.width)
        valid_kv = (ik_off & km_sub)[:, None, :, None]
        # Exclude both |row_pos - q| <= w (covered by q_self_diag in DiagTile) and padded keys from Q scale amax.
        valid_q = valid_kv
        qr = apply_channel_rotation(qf, r32, inverse=False)
        kr = apply_channel_rotation(kf, r32, inverse=False)

        if sp.group_h_prec == "fp8" or sp.group_l_mode == "fp8":
            q_fp8_r = quant_fp8_fp32scale_last(qr)
            k_fp8_r = quant_fp8_fp32scale_last(kr)
            v_fp8 = quant_fp8_fp32scale_last(vf)
        else:
            q_fp8_r = k_fp8_r = v_fp8 = None

        qh, kh, vh = (q_fp8_r, k_fp8_r, v_fp8) if sp.group_h_prec == "fp8" else (q_b, k_b, v_b)
        assert qh is not None and kh is not None and vh is not None

        if sp.group_l_mode == "fp8":
            assert q_fp8_r is not None and k_fp8_r is not None and v_fp8 is not None
            ql, kl, vl, cj, mv = q_fp8_r, k_fp8_r, v_fp8, None, None
        else:
            mu_k, mu_v = gate73.compute_smooth_kv_stats(kf, vf, valid_kv)
            cj = gate73.compute_smoothk_logit_shift(qf, mu_k)
            kr_sm = apply_channel_rotation(kf - mu_k, r32, inverse=False)
            v_sm = vf - mu_v
            ql = gate73.quant_nvfp4_per_rh(qr, valid=valid_q, four_over_six=True)
            kl = gate73.quant_nvfp4_per_rh(kr_sm, valid=valid_kv, four_over_six=True)
            vl = gate73.quant_nvfp4_per_rh(v_sm, valid=valid_kv, four_over_six=True)
            mv = mu_v

        if use_triton_flash:
            ao = precision_grouped_triattn_lse_triton(
                b_eff, row_pos, km_sub,
                q_h=qh, k_h=kh, v_h=vh, q_l=ql, k_l=kl, v_l=vl,
                bq=sp.bq, bk=sp.bk, width=sp.width, strict_tile_eq=sp.strict_tile_eq,
                group_l_mode=sp.group_l_mode, selector=sp.selector, top_k_frac=sp.top_k_frac,
                smoothk_c_j=cj, smoothv_mu_v=mv, n_k_eff=n_k_eff,
            )
        else:
            ao, _ = precision_grouped_triattn_lse(
                q_b, k_b, v_b, b_eff, row_pos, km_sub,
                q_h=qh, k_h=kh, v_h=vh, q_l=ql, k_l=kl, v_l=vl,
                bq=sp.bq, bk=sp.bk, width=sp.width, strict_tile_eq=sp.strict_tile_eq,
                group_h_prec=sp.group_h_prec, group_l_mode=sp.group_l_mode,
                selector=sp.selector, top_k_frac=sp.top_k_frac,
                smoothk_c_j=cj, smoothv_mu_v=mv, seed=seed + r0, row_chunk=rc_step,
            )
        o_flat = ao.permute(0, 2, 1, 3).reshape(r1 - r0, n, hd).to(act.dtype)
        gate = torch.sigmoid(linear(x_ln, w_gate))
        upd = linear(o_flat * gate, w_out)
        if transpose:
            act[:, r0:r1].add_(upd.transpose(0, 1))
        else:
            act[r0:r1].add_(upd)
        del rows, x_ln, proj, q_b, k_b, v_b, ao, o_flat, gate, upd
    del b_eff
    return act


@dataclass(frozen=True)
class Gate74T2Arm:
    name: str
    mode: str  # "control_bf16", "pg_unified", "recycle_progressive", "pos_ctrl_4b0b"
    triattn_arm: str = "pg_nvfp4_bf16_coarse_k15"
    z_storage: str | None = None  # None, "de0_i4_t16_c1", "tiered_z_h10", "pos_ctrl_de0_nvfp4_4b0b"
    tiered_group_h_frac: float = 0.10
    tiered_union_diag: bool = True
    seed: int = 1
    is_positive_control: bool = False


def build_t2_arm(
    arm_name: str,
    *,
    triattn_arm: str = "pg_nvfp4_bf16_coarse_k15",
    tiered_group_h_frac: float = 0.10,
    tiered_union_diag: bool = True,
    seed: int = 1,
) -> Gate74T2Arm:
    """Construct typed ``Gate74T2Arm`` configuration for all 5 Test 2 L3 arms."""
    if arm_name == "control_bf16":
        return Gate74T2Arm("control_bf16", mode="control_bf16", seed=int(seed))
    if arm_name == "pg_nvfp4_unified_de0_i4c1":
        return Gate74T2Arm(
            "pg_nvfp4_unified_de0_i4c1",
            mode="pg_unified",
            triattn_arm=str(triattn_arm),
            z_storage="de0_i4_t16_c1",
            seed=int(seed),
        )
    if arm_name == "pg_nvfp4_unified_tiered_z":
        return Gate74T2Arm(
            "pg_nvfp4_unified_tiered_z",
            mode="pg_unified",
            triattn_arm=str(triattn_arm),
            z_storage="tiered_z_h10",
            tiered_group_h_frac=float(tiered_group_h_frac),
            tiered_union_diag=bool(tiered_union_diag),
            seed=int(seed),
        )
    if arm_name == "recycle_prog_nvfp4_de0_i4c1":
        return Gate74T2Arm(
            "recycle_prog_nvfp4_de0_i4c1",
            mode="recycle_progressive",
            triattn_arm="diagtile_nvfp4_1limb_bq64",
            z_storage="de0_i4_t16_c1",
            seed=int(seed),
        )
    if arm_name == "pos_ctrl_z_4b0b_sublayer":
        return Gate74T2Arm(
            "pos_ctrl_z_4b0b_sublayer",
            mode="pos_ctrl_4b0b",
            z_storage="pos_ctrl_de0_nvfp4_4b0b",
            seed=int(seed),
            is_positive_control=True,
        )
    raise ValueError(f"unsupported Gate 74 Test 2 arm {arm_name!r}; expected one of {T2_ARMS}")


@contextlib.contextmanager
def patch_gate74_trunk(
    arm: Gate74T2Arm,
    counts: dict[str, int],
    *,
    total_passes: int = 11,
    telemetry: dict[str, Any] | None = None,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
):
    """Patch ``src.stacks.gpu`` for Gate 74 Test 2 arms with guaranteed hook restoration on exit."""
    if arm.mode == "control_bf16":
        yield
        return

    orig_pf = trunk_gpu.pairformer_stack
    orig_pu = trunk_gpu.pair_updates
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention

    state: dict[str, Any] = {
        "in_main": False,
        "pass_idx": -1,
        "passes_lowbit": [],
        "passes_highbit": [],
    }
    r32_cache: dict[tuple[str, int], torch.Tensor] = {}

    def _quant_z(act: torch.Tensor, pair_mask: torch.Tensor, use_triton: bool) -> None:
        if arm.z_storage is None:
            return
        if arm.z_storage == "tiered_z_h10":
            quantize_tiered_z_inplace(
                act,
                pair_mask,
                group_h_frac=arm.tiered_group_h_frac,
                union_diag_tiles=arm.tiered_union_diag,
                chunk_rows=chunk_rows,
            )
        else:
            gate73.quantize_storage_arm_inplace(
                act, pair_mask, arm_name=arm.z_storage, chunk_rows=chunk_rows, use_triton=use_triton
            )
        counts["sublayer_z_quant_calls"] = counts.get("sublayer_z_quant_calls", 0) + 1

    def _is_final_refine_pass() -> bool:
        return arm.mode == "recycle_progressive" and int(state["pass_idx"]) >= max(0, int(total_passes) - 2)

    def patched_tm(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if state["in_main"] and int(act.shape[-1]) == C_PAIR and arm.mode != "pos_ctrl_4b0b":
            if _is_final_refine_pass():
                tm_fmt = "int8_1x64"
                counts["trimul_refine_int8_calls"] = counts.get("trimul_refine_int8_calls", 0) + 1
            else:
                tm_fmt = "nvfp4"
                counts["trimul_diagtile_nvfp4_calls"] = counts.get("trimul_diagtile_nvfp4_calls", 0) + 1
            return diagtile_trimul_l3(
                act, pair_mask, w, outgoing=outgoing, fmt=tm_fmt, bm=64, bn=64, bk=64, width=1,
                band_rows=policy.trimul_band_rows, contraction=policy.trimul_contraction,
                backend=policy.backend, fast_variance=conventions.triangle_multiplication_fast_variance,
                residual=True,
            )
        counts["trimul_passthrough"] = counts.get("trimul_passthrough", 0) + 1
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def patched_ta(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        dim = int(w.q.shape[1]) // int(w.num_heads)
        if state["in_main"] and dim == 32 and arm.mode != "pos_ctrl_4b0b":
            if _is_final_refine_pass():
                ta_arm = "ctrl_diagtile_fp8_bq64"
                counts["triattn_refine_fp8_calls"] = counts.get("triattn_refine_fp8_calls", 0) + 1
            elif arm.mode == "recycle_progressive":
                ta_arm = "diagtile_nvfp4_1limb_bq64"
                counts["triattn_early_nvfp4_calls"] = counts.get("triattn_early_nvfp4_calls", 0) + 1
            else:
                ta_arm = arm.triattn_arm
                counts["triattn_pg_nvfp4_calls"] = counts.get("triattn_pg_nvfp4_calls", 0) + 1
            return precision_grouped_triattn_l3(
                act, pair_mask, w, transpose=transpose, arm_name=ta_arm,
                band_rows=policy.band_rows, backend=policy.backend, r32_cache=r32_cache,
                seed=arm.seed, **conventions.triangle_attention(),
            )
        counts["triattn_passthrough"] = counts.get("triattn_passthrough", 0) + 1
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    def patched_pu(w, act, pair_mask, policy: FastPolicy, conventions) -> None:
        if not (state["in_main"] and arm.z_storage is not None):
            orig_pu(w, act, pair_mask, policy, conventions)
            return
        use_tr = policy.backend == "triton"
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_outgoing, act, pair_mask, outgoing=True, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, use_tr)
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_incoming, act, pair_mask, outgoing=False, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, use_tr)
        trunk_gpu.triangle_attention(
            w.triangle_attention_starting, act, pair_mask, transpose=False, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, use_tr)
        trunk_gpu.triangle_attention(
            w.triangle_attention_ending, act, pair_mask, transpose=True, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, use_tr)
        trunk_gpu.transition(w.pair_transition, act, policy, conventions)
        _quant_z(act, pair_mask, use_tr)

    @torch.no_grad()
    def wrapped_pf(
        blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace: bool = False, extra_logit_bias=None
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        state["pass_idx"] += 1
        if _is_final_refine_pass():
            state["passes_highbit"].append(int(state["pass_idx"]))
        else:
            state["passes_lowbit"].append(int(state["pass_idx"]))

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        t_pass0 = time.perf_counter()
        state["in_main"] = True
        try:
            if arm.z_storage is not None:
                _quant_z(act, pair_mask, policy.backend == "triton")
            for blk in blocks:
                act, s_act = trunk_gpu._pairformer_iteration(
                    blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
                )
        finally:
            state["in_main"] = False
        if act.is_cuda:
            torch.cuda.synchronize(act.device)
        counts["pf_calls"] = counts.get("pf_calls", 0) + 1
        counts["pf_blocks"] = counts.get("pf_blocks", 0) + len(blocks)
        print(
            f"[gate74-t2] {arm.name} pass {state['pass_idx'] + 1}/{total_passes} "
            f"({'hi' if _is_final_refine_pass() else 'lo'}) wall={time.perf_counter() - t_pass0:.1f}s",
            flush=True,
        )
        return act, s_act

    trunk_gpu.pairformer_stack = wrapped_pf
    if arm.z_storage is not None:
        trunk_gpu.pair_updates = patched_pu
    if arm.mode != "pos_ctrl_4b0b":
        trunk_gpu.triangle_multiplication = patched_tm
        trunk_gpu.triangle_attention = patched_ta
    try:
        yield
    finally:
        trunk_gpu.pairformer_stack = orig_pf
        trunk_gpu.pair_updates = orig_pu
        trunk_gpu.triangle_multiplication = orig_tm
        trunk_gpu.triangle_attention = orig_ta
        r32_cache.clear()
        if telemetry is not None:
            telemetry.update({
                "arm": arm.name,
                "mode": arm.mode,
                "triattn_arm": arm.triattn_arm,
                "z_storage": arm.z_storage,
                "total_passes_cfg": int(total_passes),
                "passes_lowbit": list(state["passes_lowbit"]),
                "passes_highbit": list(state["passes_highbit"]),
                "is_positive_control": bool(arm.is_positive_control),
            })


# ------------------------------------------------------------------ 4. Stage T2 / L3 Subprocess Worker, Scoring & CLI


def parse_seed_list(
    seeds_arg: str | None,
    fallback_seed: int,
    *,
    flag_name: str = "--seeds",
) -> tuple[int, ...]:
    """Parse unique positive integer seeds preserving order, falling back to ``(fallback_seed,)``."""
    if seeds_arg is None:
        if isinstance(fallback_seed, bool) or int(fallback_seed) <= 0:
            raise ValueError(f"fallback seed must be a positive integer, got {fallback_seed!r}")
        return (int(fallback_seed),)
    raw = str(seeds_arg).strip()
    if not raw:
        raise ValueError(f"{flag_name} cannot be empty")
    seeds: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"{flag_name} contains an empty seed entry: {seeds_arg!r}")
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"{flag_name} contains non-integer seed {tok!r}") from exc
        if val <= 0:
            raise ValueError(f"{flag_name} requires positive integer seeds, got {val}")
        if val in seen:
            raise ValueError(f"{flag_name} contains duplicate seed {val}")
        seen.add(val)
        seeds.append(val)
    return tuple(seeds)


def parse_t2_arms(arms_arg: str | None) -> tuple[str, ...]:
    """Parse optional comma-separated subset of ``T2_ARMS`` preserving order (default: all ``T2_ARMS``)."""
    if arms_arg is None:
        return T2_ARMS
    raw = str(arms_arg).strip()
    if not raw:
        raise ValueError("--arms cannot be empty")
    arms: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"--arms contains an empty arm entry: {arms_arg!r}")
        if tok not in T2_ARMS:
            raise ValueError(f"unsupported arm {tok!r} in --arms; expected subset of {T2_ARMS}")
        if tok in seen:
            raise ValueError(f"duplicate arm {tok!r} in --arms")
        seen.add(tok)
        arms.append(tok)
    return tuple(arms)


def build_t2_fold_schedule(
    models: Sequence[str],
    arms: Sequence[str],
    case_name: str,
    seeds: Sequence[int],
    pos_ctrl_seeds: Sequence[int] | None = None,
) -> list[tuple[str, str, str, int]]:
    """Build deterministic ``(model, arm, case, seed)`` fold schedule with optional ``pos_ctrl`` seed filter."""
    if not models:
        raise ValueError("models must be non-empty")
    if not arms:
        raise ValueError("arms must be non-empty")
    if not seeds:
        raise ValueError("seeds must be non-empty")
    if not str(case_name).strip():
        raise ValueError("case_name must be non-empty")

    norm_models: list[str] = []
    for m in models:
        ms = str(m).strip()
        if not ms or ms in norm_models:
            raise ValueError(f"invalid or duplicate model {m!r} in schedule")
        norm_models.append(ms)

    norm_arms: list[str] = []
    for a in arms:
        as_ = str(a).strip()
        if as_ not in T2_ARMS:
            raise ValueError(f"unsupported arm {a!r}; expected subset of {T2_ARMS}")
        if as_ in norm_arms:
            raise ValueError(f"duplicate arm {a!r} in schedule")
        norm_arms.append(as_)

    norm_seeds: list[int] = []
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
            raise ValueError(f"schedule seeds must be positive integers, got {s!r}")
        if s in norm_seeds:
            raise ValueError(f"duplicate seed {s} in schedule")
        norm_seeds.append(int(s))

    pos_set: set[int] | None = None
    if pos_ctrl_seeds is not None:
        pos_set = set()
        for s in pos_ctrl_seeds:
            if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
                raise ValueError(f"pos_ctrl_seeds must be positive integers, got {s!r}")
            if s in pos_set:
                raise ValueError(f"duplicate seed {s} in pos_ctrl_seeds")
            pos_set.add(int(s))

    schedule: list[tuple[str, str, str, int]] = []
    cname = str(case_name)
    for mname in norm_models:
        for arm_name in norm_arms:
            for seed in norm_seeds:
                if arm_name == "pos_ctrl_z_4b0b_sublayer" and pos_set is not None and seed not in pos_set:
                    continue
                schedule.append((mname, arm_name, cname, seed))
    return schedule


def _batch_valid_and_padded_tokens(model_name: str, batch: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    """Return ``(valid_tokens, padded_tokens)`` directly from the loaded batch mask."""
    if model_name == "af3" and "seq_mask" in batch:
        mask = batch["seq_mask"]
        return int((mask > 0.5).sum().item()), int(mask.shape[0])
    if model_name == "boltz2" and "token_pad_mask" in batch:
        mask = batch["token_pad_mask"]
        m1 = mask[0] if mask.ndim >= 2 else mask
        return int((m1 > 0.5).sum().item()), int(m1.shape[0])
    if "token_mask" in batch:
        mask = batch["token_mask"]
        return int((mask > 0.5).sum().item()), int(mask.shape[0])
    n = int(e2e_driver._batch_tokens(model_name, dict(batch)))
    return n, n


def _shard_slug(
    models: Sequence[str],
    arms: Sequence[str],
    case_name: str,
    seeds: Sequence[int],
    pos_ctrl_seeds: Sequence[int] | None,
) -> str:
    payload = json.dumps(
        {
            "models": list(models),
            "arms": list(arms),
            "case": str(case_name),
            "seeds": [int(s) for s in seeds],
            "pos_ctrl_seeds": None if pos_ctrl_seeds is None else [int(s) for s in pos_ctrl_seeds],
        },
        sort_keys=True,
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
    m_tag = "-".join(models)
    s_tag = "-".join(str(int(s)) for s in seeds)
    return f"{case_name}_{m_tag}_s{s_tag}_{digest}"


def _merge_t2_shard_status(
    out_dir: Path,
    shard_doc: Mapping[str, Any],
    *,
    is_sharded: bool,
) -> dict[str, Any]:
    """Persist per-shard status JSON (when sharded) and merge into ``gate74_t2.json`` without clobbering."""
    out_path = out_dir / "gate74_t2.json"
    if not is_sharded:
        doc = dict(shard_doc)
        bench_driver._write_json_atomic(out_path, doc)
        return doc

    slug = str(shard_doc["shard_slug"])
    shard_path = out_dir / f"gate74_t2_shard_{slug}.json"
    bench_driver._write_json_atomic(shard_path, dict(shard_doc))

    lock_path = out_dir / ".gate74_t2.lock"
    with lock_path.open("a+", encoding="utf-8") as lfh:
        locked = False
        try:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            locked = True
        except OSError:
            locked = False
        try:
            existing: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
            merged_statuses: dict[str, Any] = dict(existing.get("t2_statuses") or {})
            merged_models: list[str] = list(existing.get("models") or [])
            merged_arms: list[str] = list(existing.get("arms") or [])
            merged_seeds: list[int] = [int(s) for s in (existing.get("seeds") or [])]
            merged_shards: list[str] = list(existing.get("shards") or [])

            for sp in sorted(out_dir.glob("gate74_t2_shard_*.json")):
                try:
                    sdoc = json.loads(sp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                merged_statuses.update(sdoc.get("t2_statuses") or {})
                for m in sdoc.get("models") or ():
                    if m not in merged_models:
                        merged_models.append(str(m))
                for a in sdoc.get("arms") or ():
                    if a not in merged_arms:
                        merged_arms.append(str(a))
                for s in sdoc.get("seeds") or ():
                    if int(s) not in merged_seeds:
                        merged_seeds.append(int(s))
                sslug = sdoc.get("shard_slug")
                if sslug and str(sslug) not in merged_shards:
                    merged_shards.append(str(sslug))

            merged_statuses.update(shard_doc.get("t2_statuses") or {})
            for m in shard_doc.get("models") or ():
                if m not in merged_models:
                    merged_models.append(str(m))
            for a in shard_doc.get("arms") or ():
                if a not in merged_arms:
                    merged_arms.append(str(a))
            for s in shard_doc.get("seeds") or ():
                if int(s) not in merged_seeds:
                    merged_seeds.append(int(s))
            if slug not in merged_shards:
                merged_shards.append(slug)

            merged = {
                **existing,
                "gate": shard_doc.get("gate", "gate74"),
                "stage": "t2",
                "completed": False,
                "commit": shard_doc.get("commit") or existing.get("commit") or _git_head(),
                "hostname": shard_doc.get("hostname") or existing.get("hostname") or socket.gethostname(),
                "device": shard_doc.get("device") or existing.get("device"),
                "backend": shard_doc.get("backend") or existing.get("backend"),
                "seed": int(merged_seeds[0]) if merged_seeds else int(shard_doc.get("seed", 1)),
                "seeds": sorted(merged_seeds),
                "case": shard_doc.get("case") or existing.get("case"),
                "models": merged_models,
                "arms": merged_arms,
                "t1_triattn_arm": shard_doc.get("t1_triattn_arm") or existing.get("t1_triattn_arm"),
                "shards": sorted(merged_shards),
                "t2_statuses": merged_statuses,
            }
            bench_driver._write_json_atomic(out_path, merged)
            return merged
        finally:
            if locked:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _t2_config_sig(
    args: argparse.Namespace,
    model_name: str,
    arm: Gate74T2Arm,
    case_name: str,
    tokens: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "gate": "gate74_t2",
        "model": model_name,
        "arm": arm.name,
        "mode": arm.mode,
        "triattn_arm": arm.triattn_arm,
        "z_storage": arm.z_storage,
        "tiered_group_h_frac": arm.tiered_group_h_frac,
        "tiered_union_diag": arm.tiered_union_diag,
        "case": case_name,
        "tokens": int(tokens),
        "seed": int(seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "chunk_rows": int(args.chunk_rows),
        "backend": str(args.backend),
        "device": str(args.device),
    }


def _execute_t2_cell_forward(
    model_name: str,
    params: Any,
    config: Any,
    batch: dict[str, torch.Tensor],
    arm: Gate74T2Arm,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], e2e_driver._PhaseTracker, float, dict[str, int], dict[str, Any]]:
    """Run one isolated Level-3 fold under ``patch_gate74_trunk`` (mirroring Gate 73 production AF3/Boltz-2 calls)."""
    tracker = e2e_driver._PhaseTracker(device)
    counts: dict[str, int] = {
        "pf_calls": 0,
        "pf_blocks": 0,
        "pf_bypassed_small": 0,
        "sublayer_z_quant_calls": 0,
    }
    tel: dict[str, Any] = {}
    total_passes = int(args.recycles) + 1

    af3_model: AF3Model | None = None
    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
        )
        af3_model = AF3Model(
            params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
        )

    t0 = time.perf_counter()
    tracker.start_run()

    with patch_gate74_trunk(arm, counts, total_passes=total_passes, telemetry=tel, chunk_rows=int(args.chunk_rows)):
        if model_name == "af3":
            assert af3_model is not None
            gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            gathers = af3_model.atom_gathers(batch)
            embeddings = af3_model.run_trunk(batch, num_recycles=int(args.recycles), generator=gen, gathers=gathers)
            tracker.mark("trunk")
            sampling: dict[str, Any] = {
                "num_steps": int(args.steps),
                "num_samples": int(args.samples),
                "attention_backend": args.backend,
                "token_bias_projection": "triton",
                "band_rows": int(args.band_rows),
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
                "native", backend=args.backend, band_rows=int(args.band_rows), trimul_band_rows=int(args.trimul_band)
            )
            offload = parse_offload("pair:diffusion+confidence", gate71.BOLTZ2_RULES, mode="recompute")
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))

            def _mark_norm(name: str) -> None:
                tracker.mark("heads" if name == "confidence" else name)

            out = boltz2_model.fold(
                params,
                batch,
                recycling_steps=int(args.recycles),
                sampling_steps=int(args.steps),
                samples=int(args.samples),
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

    if arm.mode in ("pg_unified", "recycle_progressive"):
        tm_calls = counts.get("trimul_diagtile_nvfp4_calls", 0) + counts.get("trimul_refine_int8_calls", 0)
        ta_calls = (
            counts.get("triattn_pg_nvfp4_calls", 0)
            + counts.get("triattn_early_nvfp4_calls", 0)
            + counts.get("triattn_refine_fp8_calls", 0)
        )
        if tm_calls == 0 or ta_calls == 0:
            raise RuntimeError(f"{arm.name}: expected Gate 74 TriMul & TriAttn calls, got {counts}")
    if arm.z_storage is not None and counts.get("sublayer_z_quant_calls", 0) == 0:
        raise RuntimeError(f"{arm.name}: expected per-sublayer Z quantization calls, got 0 ({counts})")

    return out, tracker, float(wall), counts, tel


def _run_t2_worker(args: argparse.Namespace) -> int:
    """Isolated subprocess worker for one Gate 74 Test 2 ``(model, arm, case, seed)`` fold."""
    model_name = str(args.worker_model)
    args.model = model_name
    args.seed = int(args.worker_seed)
    arm = build_t2_arm(
        str(args.worker_arm),
        triattn_arm=str(args.worker_t2_triattn_arm),
        tiered_group_h_frac=float(args.worker_tiered_h_frac),
        tiered_union_diag=bool(args.worker_tiered_union_diag),
        seed=int(args.worker_seed),
    )
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    gpu_total = round(float(torch.cuda.get_device_properties(dev).total_memory) / GIB, 3) if dev.type == "cuda" else None
    sig = _t2_config_sig(args, model_name, arm, args.worker_case, int(args.worker_tokens), int(args.worker_seed))
    if args.resume and status_path.is_file() and record_path.is_file():
        st_old = json.loads(status_path.read_text(encoding="utf-8"))
        if st_old.get("status") == "fit" and st_old.get("config_signature") == sig:
            return 0

    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate74-{arm.name}",
        "gate": "gate74_t2",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": arm.name,
        "emulated_precision_only": True,
        "is_positive_control": bool(arm.is_positive_control),
        "backend": str(args.backend),
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.worker_seed),
        "rng_device": "cpu",
        "device": str(dev),
        "gpu_name": gpu_name,
        "gpu_total_gib": gpu_total,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if dev.type == "cuda" else "cpu",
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
        params, config = e2e_driver._load_model_params(args, dev, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), dev)
        valid_tokens, padded_tokens = _batch_valid_and_padded_tokens(model_name, batch)
        base_record["tokens"] = int(tokens_actual)
        base_record["valid_tokens"] = int(valid_tokens)
        base_record["padded_tokens"] = int(padded_tokens)

        out, tracker, wall, counts, tel = _execute_t2_cell_forward(
            model_name, params, config, batch, arm, args, dev
        )
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 74 Test 2 E2E forward")

        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        phase_s = {
            pk: (round(float(pv["seconds"]), 6) if pv.get("seconds") is not None else None)
            for pk, pv in norm_phases.items()
        }
        phase_m = {
            pk: {
                "peak_allocated_gib": (
                    round(float(pv["peak_allocated_gib"]), 6) if pv.get("peak_allocated_gib") is not None else None
                ),
                "peak_reserved_gib": (
                    round(float(pv["peak_reserved_gib"]), 6) if pv.get("peak_reserved_gib") is not None else None
                ),
            }
            for pk, pv in norm_phases.items()
        }
        all_alloc = [float(v["peak_allocated_gib"]) for v in phase_m.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in phase_m.values() if v.get("peak_reserved_gib") is not None]
        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.worker_seed),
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
            "phase_seconds": phase_s,
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phase_memory": phase_m,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate74_call_counts": counts,
            "gate74_t2_meta": tel,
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
        alloc_now = round(float(torch.cuda.max_memory_allocated(dev)) / GIB, 6) if dev.type == "cuda" else None
        resv_now = round(float(torch.cuda.max_memory_reserved(dev)) / GIB, 6) if dev.type == "cuda" else None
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
        print(f"GATE74_WORKER_FAILED [{status}] {model_name}/{arm.name}: {fline}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 3 if fclass == "oom" else 1


def _run_t2_cell_subprocess(
    args: argparse.Namespace,
    model_name: str,
    arm: Gate74T2Arm,
    case: Any,
    wl: dict[str, int],
    cell_dir: Path,
    seed: int | None = None,
) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    eff_seed = int(args.seed if seed is None else seed)
    w_args = argparse.Namespace(**vars(args))
    w_args.recycles, w_args.steps, w_args.samples = wl["recycles"], wl["steps"], wl["samples"]
    expected_sig = _t2_config_sig(w_args, model_name, arm, case.name, case.tokens, eff_seed)
    if args.resume and status_path.is_file() and record_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "fit" and existing.get("config_signature") == expected_sig:
            return existing

    status_path.unlink(missing_ok=True)
    bpath = case.batch_for(model_name)
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--worker",
        "--worker-model", model_name,
        "--worker-arm", arm.name,
        "--worker-t2-triattn-arm", arm.triattn_arm,
        "--worker-tiered-h-frac", str(arm.tiered_group_h_frac),
        "--worker-seed", str(eff_seed),
        "--worker-case", case.name,
        "--worker-pdb-id", case.pdb_id or "",
        "--worker-tokens", str(case.tokens),
        "--worker-batch", "" if bpath is None else str(bpath),
        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir", str(cell_dir),
        "--recycles", str(wl["recycles"]),
        "--steps", str(wl["steps"]),
        "--samples", str(wl["samples"]),
        "--band-rows", str(args.band_rows),
        "--trimul-band", str(args.trimul_band),
        "--chunk-rows", str(args.chunk_rows),
        "--device", args.device,
        "--backend", args.backend,
        "--out", str(args.out),
    ]
    if not arm.tiered_union_diag:
        cmd.append("--no-worker-tiered-union-diag")
    if args.weights is not None:
        cmd.extend(["--weights", str(args.weights)])
    if args.resume:
        cmd.append("--resume")

    timeout_s = None if args.cell_timeout_s <= 0 else float(args.cell_timeout_s)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        (cell_dir / "stdout.log").write_text(gate73._decode_stream(exc.stdout), encoding="utf-8")
        (cell_dir / "stderr.log").write_text(gate73._decode_stream(exc.stderr), encoding="utf-8")
        doc = {
            "schema_version": bench_driver.SCHEMA_VERSION,
            "status": "timeout",
            "failure_class": "timeout",
            "first_error_line": f"TimeoutExpired after {timeout_s}s",
            "tokens": case.tokens,
            "config_signature": expected_sig,
            "record_path": str(record_path),
        }
        bench_driver._write_json_atomic(status_path, doc)
        return doc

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


def evaluate_gate74_t2_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    t1_triattn_arm: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate Gate 74 Test 2 L3 verdict with mandatory positive-control guard and direct contrasts."""
    norm_rows = []
    for r in rows:
        rr = dict(r)
        if str(rr.get("arm")) == "pos_ctrl_z_4b0b_sublayer":
            rr["is_positive_control"] = True
        norm_rows.append(rr)

    base = gate70.evaluate_gate70_verdict(norm_rows, **kwargs)
    cells = base.get("cells") or {}
    row_idx = {(str(r.get("model")), str(r.get("case")), str(r.get("arm"))): r for r in norm_rows}

    cand_arms = ("pg_nvfp4_unified_de0_i4c1", "pg_nvfp4_unified_tiered_z", "recycle_prog_nvfp4_de0_i4c1")
    all_mc_keys = sorted({(str(r.get("model")), str(r.get("case"))) for r in norm_rows})
    n_expected = len(all_mc_keys)
    arm_pass_all: dict[str, bool] = {}
    for aname in cand_arms:
        flags = [bool(cdoc["arms"][aname]["pass"]) for cdoc in cells.values() if aname in (cdoc.get("arms") or {})]
        arm_pass_all[aname] = n_expected > 0 and len(flags) == n_expected and all(flags)

    pos_rows = [r for r in norm_rows if str(r.get("arm")) == "pos_ctrl_z_4b0b_sublayer"]
    pos_present = n_expected > 0 and len(pos_rows) >= n_expected
    pos_guard_ok = bool(pos_present and base.get("positive_control_guard_ok", False))
    ctrl_geom_ok = n_expected > 0 and all(
        (ctrl_r := row_idx.get((m, c, "control_bf16"))) is not None
        and ctrl_r.get("status") == "fit"
        and ctrl_r.get("geometry_status") == "ok"
        for m, c in all_mc_keys
    )
    any_cand_pass = any(arm_pass_all.values())

    # Direct contrast: tiered_z vs uniform de0_i4c1 per cell.
    tiered_contrast: dict[str, Any] = {}
    for ckey in sorted(cells):
        parts = ckey.split("/")
        if len(parts) < 2:
            continue
        mname, cname = parts[0], parts[1]
        ru = row_idx.get((mname, cname, "pg_nvfp4_unified_de0_i4c1"))
        rt = row_idx.get((mname, cname, "pg_nvfp4_unified_tiered_z"))
        if ru is not None and rt is not None:
            tiered_contrast[ckey] = {
                "clash_delta_tiered_minus_uniform": (
                    (rt.get("clashes_top") - ru.get("clashes_top"))
                    if (rt.get("clashes_top") is not None and ru.get("clashes_top") is not None)
                    else None
                ),
                "rmsd_delta_tiered_minus_uniform": (
                    round(float(rt["coord_rmsd_vs_control"]) - float(ru["coord_rmsd_vs_control"]), 4)
                    if (rt.get("coord_rmsd_vs_control") is not None and ru.get("coord_rmsd_vs_control") is not None)
                    else None
                ),
            }

    overall_go = bool(ctrl_geom_ok and pos_guard_ok and any_cand_pass)
    return {
        **base,
        "gate": "gate74_t2",
        "go": bool(overall_go),
        "t1_triattn_arm": t1_triattn_arm,
        "margin_origin": "gate_chosen_not_measured_floor",
        "positive_control_present": bool(pos_present),
        "positive_control_guard_ok": bool(pos_guard_ok),
        "control_geometry_ok": bool(ctrl_geom_ok),
        "candidate_all_pass": arm_pass_all,
        "any_candidate_all_pass": bool(any_cand_pass),
        "tiered_vs_uniform_contrast": tiered_contrast,
        "verdict": "GO" if overall_go else "NO-GO",
    }


_GATE75_METRICS: tuple[str, ...] = (
    "tm_score_top",
    "lddt_top",
    "dockq_top",
    "clashes_top",
    "bond_outliers_top",
    "angle_outliers_top",
)

_GATE75_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "tm_score_top": ("tm_score_top", "tm_score"),
    "lddt_top": ("lddt_top", "lddt"),
    "dockq_top": ("dockq_top", "dockq_global"),
    "clashes_top": ("clashes_top", "clashes"),
    "bond_outliers_top": ("bond_outliers_top", "bond_outliers"),
    "angle_outliers_top": ("angle_outliers_top", "angle_outliers"),
}

_GATE75_EPS = 1e-12


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _as_exact_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return int(val)


def _row_metric_float(row: Mapping[str, Any] | None, metric: str) -> float | None:
    if row is None:
        return None
    if metric == "dockq_top" and row.get("dockq_status") in ("error", "not_requested", "not_applicable"):
        return None
    for key in _GATE75_METRIC_ALIASES[metric]:
        if key in row and row[key] is not None:
            return _as_finite_float(row[key])
    return None


def _row_metric_int(row: Mapping[str, Any] | None, metric: str) -> int | None:
    if row is None:
        return None
    for key in _GATE75_METRIC_ALIASES[metric]:
        if key in row and row[key] is not None:
            return _as_exact_int(row[key])
    return None


def _row_top_sample_index(row: Mapping[str, Any] | None) -> int | None:
    if row is None:
        return None
    for key in ("top_sample_index", "best_sample_index", "selected_sample_index", "top_sample"):
        val = _as_exact_int(row.get(key))
        if val is not None:
            return val
    structures = row.get("structures")
    if isinstance(structures, Mapping):
        return _as_exact_int(structures.get("top_sample"))
    return None


def _row_geometry_status_ok(row: Mapping[str, Any] | None) -> bool:
    if row is None or row.get("geometry_status") != "ok":
        return False
    for broken_key in ("missing_covalent_bonds", "broken_covalent_bonds"):
        if broken_key in row and row[broken_key] is not None:
            bval = _as_exact_int(row[broken_key])
            if bval is None or bval > 0:
                return False
    return True


def _row_fit_and_finite(row: Mapping[str, Any] | None) -> bool:
    if row is None or row.get("status") != "fit":
        return False
    return bool(row.get("coords_finite", True))


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = float(q) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _summarize_metric_by_seed(
    values_by_seed: Mapping[int, float | None],
    ordered_seeds: Sequence[int],
) -> tuple[dict[str, Any], dict[str, float | None]]:
    """Return ``(rounded_summary_dict, raw_unrounded_stats)`` for one metric across ``ordered_seeds``."""
    vals = [float(values_by_seed[int(s)]) for s in ordered_seeds if values_by_seed.get(int(s)) is not None]
    v_map = {
        str(int(s)): (None if values_by_seed.get(int(s)) is None else round(float(values_by_seed[int(s)]), 6))
        for s in ordered_seeds
    }
    if not vals:
        empty_raw: dict[str, float | None] = {
            "median": None, "mean": None, "q25": None, "q75": None,
            "iqr": None, "min": None, "max": None, "spread": None, "half_spread": None,
        }
        return {"values_by_seed": v_map, "n_seeds": 0, **empty_raw}, empty_raw
    svals = sorted(vals)
    q25 = _linear_quantile(svals, 0.25)
    med = _linear_quantile(svals, 0.50)
    q75 = _linear_quantile(svals, 0.75)
    mean = math.fsum(vals) / len(vals)
    vmin = svals[0]
    vmax = svals[-1]
    spread = vmax - vmin
    raw = {
        "median": med,
        "mean": mean,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
        "min": vmin,
        "max": vmax,
        "spread": spread,
        "half_spread": spread / 2.0,
    }
    summary = {
        "values_by_seed": v_map,
        "n_seeds": len(svals),
        "median": round(med, 6),
        "mean": round(mean, 6),
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(q75 - q25, 6),
        "min": round(vmin, 6),
        "max": round(vmax, 6),
        "spread": round(spread, 6),
        "half_spread": round(spread / 2.0, 6),
    }
    return summary, raw


_DOCKQ_NON_APPLICABLE_STATUSES: frozenset[str | None] = frozenset(
    {None, "not_requested", "no_interface", "not_applicable"}
)


def _dockq_non_applicable_ok(rows: Sequence[Mapping[str, Any] | None]) -> bool:
    """Return True only when every control row legitimately lacks an interface (never on DockQ errors)."""
    if not rows:
        return False
    for row in rows:
        if row is None:
            return False
        raw_status = row.get("dockq_status")
        norm = str(raw_status).strip().lower() if raw_status is not None else None
        if norm not in _DOCKQ_NON_APPLICABLE_STATUSES:
            return False
    return True


def _eval_pos_ctrl_against_ctrl(
    pc_row: Mapping[str, Any],
    ctrl_row: Mapping[str, Any] | None,
    *,
    tm_tol: float,
    lddt_tol: float,
    dockq_tol: float,
    clash_ratio: float,
    clash_margin: int,
    bond_margin: int,
    angle_margin: int,
) -> dict[str, Any]:
    """Check whether ``pos_ctrl_z_4b0b_sublayer`` collapsed (Gate 70 positive-control bar)."""
    fit_ok = _row_fit_and_finite(pc_row) and _row_geometry_status_ok(pc_row)
    pc_tm = _row_metric_float(pc_row, "tm_score_top")
    pc_lddt = _row_metric_float(pc_row, "lddt_top")
    pc_dq = _row_metric_float(pc_row, "dockq_top")
    pc_clashes = _row_metric_int(pc_row, "clashes_top")
    pc_bonds = _row_metric_int(pc_row, "bond_outliers_top")
    pc_angles = _row_metric_int(pc_row, "angle_outliers_top")

    if ctrl_row is None or not _row_fit_and_finite(ctrl_row) or not _row_geometry_status_ok(ctrl_row):
        guard_triggered = not fit_ok
        return {
            "guard_triggered": guard_triggered,
            "pass": guard_triggered,
            "fit_ok": fit_ok,
            "tm_ok": None,
            "lddt_ok": None,
            "dockq_ok": None,
            "geom_ok": None,
            "tm_score_top": pc_tm,
            "lddt_top": pc_lddt,
            "dockq_top": pc_dq,
            "clashes_top": pc_clashes,
            "bond_outliers_top": pc_bonds,
            "angle_outliers_top": pc_angles,
            "top_sample_index": _row_top_sample_index(pc_row),
        }

    ctrl_tm = _row_metric_float(ctrl_row, "tm_score_top")
    ctrl_lddt = _row_metric_float(ctrl_row, "lddt_top")
    ctrl_dq = _row_metric_float(ctrl_row, "dockq_top")
    ctrl_clashes = _row_metric_int(ctrl_row, "clashes_top")
    ctrl_bonds = _row_metric_int(ctrl_row, "bond_outliers_top")
    ctrl_angles = _row_metric_int(ctrl_row, "angle_outliers_top")

    tm_ok = bool(fit_ok and ctrl_tm is not None and pc_tm is not None and pc_tm >= ctrl_tm - tm_tol - _GATE75_EPS)
    lddt_ok = bool(
        fit_ok and ctrl_lddt is not None and pc_lddt is not None and pc_lddt >= ctrl_lddt - lddt_tol - _GATE75_EPS
    )
    geom_ok = False
    if (
        fit_ok
        and None not in (ctrl_clashes, ctrl_bonds, ctrl_angles)
        and None not in (pc_clashes, pc_bonds, pc_angles)
    ):
        assert ctrl_clashes is not None and ctrl_bonds is not None and ctrl_angles is not None
        assert pc_clashes is not None and pc_bonds is not None and pc_angles is not None
        geom_ok = (
            float(pc_clashes) <= float(ctrl_clashes) * clash_ratio + clash_margin + _GATE75_EPS
            and pc_bonds <= ctrl_bonds + bond_margin
            and pc_angles <= ctrl_angles + angle_margin
        )

    dockq_ok: bool | None = None
    if ctrl_dq is not None:
        if pc_dq is not None:
            dockq_ok = bool(fit_ok and pc_dq >= ctrl_dq - dockq_tol - _GATE75_EPS)
        elif pc_row.get("dockq_status") == "error":
            dockq_ok = False

    passes_bar = bool(fit_ok and tm_ok and lddt_ok and geom_ok and (dockq_ok is not False))
    guard_triggered = not passes_bar
    return {
        "guard_triggered": guard_triggered,
        "pass": guard_triggered,
        "fit_ok": fit_ok,
        "tm_ok": tm_ok,
        "lddt_ok": lddt_ok,
        "dockq_ok": dockq_ok,
        "geom_ok": geom_ok,
        "tm_score_top": pc_tm,
        "lddt_top": pc_lddt,
        "dockq_top": pc_dq,
        "clashes_top": pc_clashes,
        "bond_outliers_top": pc_bonds,
        "angle_outliers_top": pc_angles,
        "top_sample_index": _row_top_sample_index(pc_row),
    }


def _discover_candidate_arms(
    rows: Sequence[Mapping[str, Any]],
    candidate_arms: Sequence[str] | None,
) -> tuple[str, ...]:
    if candidate_arms is not None:
        return tuple(str(a) for a in candidate_arms if str(a) not in ("control_bf16", "pos_ctrl_z_4b0b_sublayer"))
    present = {
        str(r.get("arm"))
        for r in rows
        if r.get("arm") is not None and str(r.get("arm")) not in ("control_bf16", "pos_ctrl_z_4b0b_sublayer")
    }
    ordered = [a for a in GATE75_ACTIVE_T2_ARMS if a in present]
    for a in T2_ARMS:
        if a in present and a not in ordered:
            ordered.append(a)
    for a in sorted(present):
        if a not in ordered:
            ordered.append(a)
    return tuple(ordered)


def evaluate_gate75_a1_multiseed_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_seeds: Sequence[int] = (1, 2, 3, 4, 5),
    pos_ctrl_seeds: Sequence[int] = (1,),
    expected_models: Sequence[str] = ("af3", "boltz2"),
    candidate_arms: Sequence[str] | None = None,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
    max_clash_misses_per_model: int = 1,
    bond_margin: int = 5,
    angle_margin: int = 10,
    pos_ctrl_tm_tol: float = 0.015,
    pos_ctrl_lddt_tol: float = 0.015,
    pos_ctrl_dockq_tol: float = 0.030,
) -> dict[str, Any]:
    """Evaluate Gate 75 Stage A1 multi-seed resolution floor and candidate eligibility."""
    exp_seeds = tuple(int(s) for s in expected_seeds)
    pc_seeds = tuple(int(s) for s in pos_ctrl_seeds)
    exp_models = tuple(str(m) for m in expected_models)

    if not rows:
        return {
            "gate": "gate75_a1",
            "margin_origin": "measured_multiseed_floor",
            "verdict": "NO-GO",
            "go": False,
            "control_geometry_ok": False,
            "positive_control_present": False,
            "positive_control_guard_ok": False,
            "control_floors": {},
            "candidate_all_pass": {},
            "stage_a2_eligible_arms": [],
            "any_candidate_all_pass": False,
            "per_model": {},
            "reasons": ["no rows found"],
        }

    reasons: list[str] = []
    row_map: dict[tuple[str, str, str, int], Mapping[str, Any]] = {}
    duplicate_keys: list[str] = []
    gpu_names: set[str] = set()
    cases_seen: list[str] = []

    for r in rows:
        m = str(r.get("model") or "")
        c = str(r.get("case") or "")
        a = str(r.get("arm") or "")
        s_val = _as_exact_int(r.get("seed"))
        if s_val is None or s_val <= 0:
            reasons.append(f"invalid or missing integer seed in row {m}/{a}/{c}: {r.get('seed')!r}")
            continue
        if c and c not in cases_seen:
            cases_seen.append(c)
        gname = r.get("gpu_name")
        if gname:
            gpu_names.add(str(gname))
        key = (m, c, a, s_val)
        if key in row_map:
            dup_label = f"{m}/{a}/{c}/seed-{s_val}"
            duplicate_keys.append(dup_label)
            reasons.append(f"duplicate row for {dup_label}")
        else:
            row_map[key] = r

    gpu_homogeneous = len(gpu_names) <= 1
    if not gpu_homogeneous:
        reasons.append(f"mixed GPU types cannot be pooled in multi-seed floor: {sorted(gpu_names)}")

    cases_sorted = sorted(cases_seen)
    mc_pairs = [(m, c) for m in exp_models for c in cases_sorted]
    use_model_key = len(cases_sorted) == 1
    cand_arms = _discover_candidate_arms(rows, candidate_arms)
    if not cand_arms:
        reasons.append("no candidate arms present in rows")

    control_floors: dict[str, Any] = {}
    per_model: dict[str, Any] = {}
    control_geometry_ok = bool(mc_pairs)
    positive_control_present = bool(mc_pairs and pc_seeds)
    positive_control_guard_ok = bool(mc_pairs and pc_seeds)
    arm_pass_by_mc: dict[str, list[bool]] = {a: [] for a in cand_arms}

    for model_name, case_name in mc_pairs:
        mkey = model_name if use_model_key else f"{model_name}/{case_name}"
        ctrl_by_seed = {s: row_map.get((model_name, case_name, "control_bf16", s)) for s in exp_seeds}

        ctrl_missing_seeds: list[int] = []
        ctrl_bad_geom_seeds: list[int] = []
        ctrl_ok_count = 0
        for s in exp_seeds:
            cr = ctrl_by_seed[s]
            if cr is None:
                ctrl_missing_seeds.append(s)
                continue
            c_fit = _row_fit_and_finite(cr)
            c_geom = _row_geometry_status_ok(cr)
            c_tm = _row_metric_float(cr, "tm_score_top")
            c_lddt = _row_metric_float(cr, "lddt_top")
            c_cl = _row_metric_int(cr, "clashes_top")
            c_bo = _row_metric_int(cr, "bond_outliers_top")
            c_an = _row_metric_int(cr, "angle_outliers_top")
            if c_fit and c_geom and None not in (c_tm, c_lddt, c_cl, c_bo, c_an):
                ctrl_ok_count += 1
            else:
                ctrl_bad_geom_seeds.append(s)

        model_ctrl_ok = ctrl_ok_count == len(exp_seeds)
        if not model_ctrl_ok:
            control_geometry_ok = False
            if ctrl_missing_seeds:
                reasons.append(f"{mkey} control_bf16 missing seeds {ctrl_missing_seeds}")
            if ctrl_bad_geom_seeds:
                reasons.append(f"{mkey} control_bf16 failed fit/geometry on seeds {ctrl_bad_geom_seeds}")

        ctrl_metric_summaries: dict[str, Any] = {}
        ctrl_metric_raw: dict[str, dict[str, float | None]] = {}
        ctrl_metric_by_seed: dict[str, dict[int, float | None]] = {}
        for metric in _GATE75_METRICS:
            vals_s = {s: _row_metric_float(ctrl_by_seed[s], metric) for s in exp_seeds}
            ctrl_metric_by_seed[metric] = vals_s
            summ, raw = _summarize_metric_by_seed(vals_s, exp_seeds)
            ctrl_metric_summaries[metric] = summ
            ctrl_metric_raw[metric] = raw

        ctrl_dockq_non_applicable = _dockq_non_applicable_ok([ctrl_by_seed[s] for s in exp_seeds])
        if int(ctrl_metric_summaries["dockq_top"]["n_seeds"]) == 0 and not ctrl_dockq_non_applicable:
            reasons.append(f"{mkey} control_bf16 dockq_status error or missing value")

        ctrl_floor_entry = {
            "model": model_name,
            "case": case_name,
            "expected_seeds": list(exp_seeds),
            "n_fit_ok": ctrl_ok_count,
            "all_seeds_ok": model_ctrl_ok,
            "top_sample_index_by_seed": {str(s): _row_top_sample_index(ctrl_by_seed[s]) for s in exp_seeds},
            **ctrl_metric_summaries,
        }
        control_floors[mkey] = ctrl_floor_entry

        # Positive control guard across pos_ctrl_seeds
        pos_ctrl_by_seed: dict[str, Any] = {}
        model_pos_present = True
        model_pos_guard_ok = True
        for s in pc_seeds:
            pcr = row_map.get((model_name, case_name, "pos_ctrl_z_4b0b_sublayer", s))
            if pcr is None:
                model_pos_present = False
                model_pos_guard_ok = False
                positive_control_present = False
                positive_control_guard_ok = False
                pos_ctrl_by_seed[str(s)] = {"present": False, "guard_triggered": False, "pass": False}
                reasons.append(f"{mkey} pos_ctrl_z_4b0b_sublayer missing seed {s}")
                continue
            pc_eval = _eval_pos_ctrl_against_ctrl(
                pcr,
                ctrl_by_seed.get(s),
                tm_tol=pos_ctrl_tm_tol,
                lddt_tol=pos_ctrl_lddt_tol,
                dockq_tol=pos_ctrl_dockq_tol,
                clash_ratio=clash_ratio,
                clash_margin=clash_margin,
                bond_margin=bond_margin,
                angle_margin=angle_margin,
            )
            pos_ctrl_by_seed[str(s)] = {"present": True, **pc_eval}
            if not pc_eval["guard_triggered"]:
                model_pos_guard_ok = False
                positive_control_guard_ok = False
                reasons.append(f"{mkey} pos_ctrl_z_4b0b_sublayer survived on seed {s}")

        # Candidate arm evaluations
        cand_results: dict[str, Any] = {}
        for arm_name in cand_arms:
            cand_by_seed = {s: row_map.get((model_name, case_name, arm_name, s)) for s in exp_seeds}
            missing_seeds = [s for s in exp_seeds if cand_by_seed[s] is None]
            nonfit_seeds = [s for s in exp_seeds if cand_by_seed[s] is not None and not _row_fit_and_finite(cand_by_seed[s])]
            bad_geom_status_seeds = [
                s for s in exp_seeds if cand_by_seed[s] is not None and not _row_geometry_status_ok(cand_by_seed[s])
            ]
            all_seeds_present = not missing_seeds
            all_seeds_fit = all_seeds_present and not nonfit_seeds
            all_seeds_geom_status_ok = all_seeds_present and not bad_geom_status_seeds

            cand_metric_summaries: dict[str, Any] = {}
            cand_metric_raw: dict[str, dict[str, float | None]] = {}
            paired_deltas: dict[str, Any] = {}
            for metric in _GATE75_METRICS:
                c_vals = {s: _row_metric_float(cand_by_seed[s], metric) for s in exp_seeds}
                summ, raw = _summarize_metric_by_seed(c_vals, exp_seeds)
                cand_metric_summaries[metric] = summ
                cand_metric_raw[metric] = raw

                d_vals: dict[int, float | None] = {}
                for s in exp_seeds:
                    cv = c_vals[s]
                    rv = ctrl_metric_by_seed[metric][s]
                    d_vals[s] = (cv - rv) if (cv is not None and rv is not None) else None
                d_summ, _ = _summarize_metric_by_seed(d_vals, exp_seeds)
                non_null_d = [(s, abs(v)) for s, v in d_vals.items() if v is not None]
                max_abs_seed = max(non_null_d, key=lambda kv: kv[1])[0] if non_null_d else None
                paired_deltas[metric] = {
                    **d_summ,
                    "max_abs_delta_seed": max_abs_seed,
                }

            # Floor checks for accuracy metrics (TM, lDDT, DockQ)
            accuracy_checks: dict[str, Any] = {}
            for acc_metric in ("tm_score_top", "lddt_top", "dockq_top"):
                ctrl_n = int(ctrl_metric_summaries[acc_metric]["n_seeds"])
                cand_n = int(cand_metric_summaries[acc_metric]["n_seeds"])
                if acc_metric == "dockq_top" and ctrl_n == 0 and ctrl_dockq_non_applicable:
                    accuracy_checks[acc_metric] = {
                        "applicable": False,
                        "ctrl_median": None,
                        "ctrl_spread": None,
                        "cand_median": None,
                        "median_delta": None,
                        "median_drop": None,
                        "unresolved_within_control_spread": None,
                        "pass": True,
                    }
                    continue
                if ctrl_n < len(exp_seeds) or cand_n < len(exp_seeds):
                    accuracy_checks[acc_metric] = {
                        "applicable": True,
                        "ctrl_median": ctrl_metric_summaries[acc_metric]["median"],
                        "ctrl_spread": ctrl_metric_summaries[acc_metric]["spread"],
                        "cand_median": cand_metric_summaries[acc_metric]["median"],
                        "median_delta": None,
                        "median_drop": None,
                        "unresolved_within_control_spread": None,
                        "pass": False,
                    }
                    continue
                c_med = ctrl_metric_raw[acc_metric]["median"]
                c_spr = ctrl_metric_raw[acc_metric]["spread"]
                a_med = cand_metric_raw[acc_metric]["median"]
                assert c_med is not None and c_spr is not None and a_med is not None
                med_delta = a_med - c_med
                med_drop = c_med - a_med
                unresolved = abs(med_delta) <= c_spr + _GATE75_EPS
                passes_floor = med_drop <= c_spr + _GATE75_EPS
                accuracy_checks[acc_metric] = {
                    "applicable": True,
                    "ctrl_median": round(c_med, 6),
                    "ctrl_spread": round(c_spr, 6),
                    "cand_median": round(a_med, 6),
                    "median_delta": round(med_delta, 6),
                    "median_drop": round(med_drop, 6),
                    "unresolved_within_control_spread": bool(unresolved),
                    "pass": bool(passes_floor),
                }

            # Per-seed paired CCP4 geometry caps
            clash_miss_seeds: list[int] = []
            bond_miss_seeds: list[int] = []
            angle_miss_seeds: list[int] = []
            for s in exp_seeds:
                cr = ctrl_by_seed[s]
                ar = cand_by_seed[s]
                c_cl = _row_metric_int(cr, "clashes_top")
                a_cl = _row_metric_int(ar, "clashes_top")
                if c_cl is None or a_cl is None or float(a_cl) > float(c_cl) * clash_ratio + clash_margin + _GATE75_EPS:
                    clash_miss_seeds.append(s)

                c_bo = _row_metric_int(cr, "bond_outliers_top")
                a_bo = _row_metric_int(ar, "bond_outliers_top")
                if c_bo is None or a_bo is None or a_bo > c_bo + bond_margin:
                    bond_miss_seeds.append(s)

                c_an = _row_metric_int(cr, "angle_outliers_top")
                a_an = _row_metric_int(ar, "angle_outliers_top")
                if c_an is None or a_an is None or a_an > c_an + angle_margin:
                    angle_miss_seeds.append(s)

            clash_ok = len(clash_miss_seeds) <= int(max_clash_misses_per_model)
            bond_ok = len(bond_miss_seeds) == 0
            angle_cap_pass = len(angle_miss_seeds) == 0

            model_pass = bool(
                model_ctrl_ok
                and all_seeds_present
                and all_seeds_fit
                and all_seeds_geom_status_ok
                and accuracy_checks["tm_score_top"]["pass"]
                and accuracy_checks["lddt_top"]["pass"]
                and accuracy_checks["dockq_top"]["pass"]
                and clash_ok
                and bond_ok
            )
            arm_pass_by_mc[arm_name].append(model_pass)

            arm_fail_reasons: list[str] = []
            if missing_seeds:
                arm_fail_reasons.append(f"missing seeds {missing_seeds}")
            if nonfit_seeds:
                arm_fail_reasons.append(f"non-fit/non-finite seeds {nonfit_seeds}")
            if bad_geom_status_seeds:
                arm_fail_reasons.append(f"geometry_status!=ok on seeds {bad_geom_status_seeds}")
            for m_acc in ("tm_score_top", "lddt_top", "dockq_top"):
                if not accuracy_checks[m_acc]["pass"]:
                    arm_fail_reasons.append(
                        f"{m_acc} drop {accuracy_checks[m_acc]['median_drop']} > ctrl_spread {accuracy_checks[m_acc]['ctrl_spread']}"
                    )
            if not clash_ok:
                arm_fail_reasons.append(
                    f"clash misses {len(clash_miss_seeds)}/{len(exp_seeds)} > {max_clash_misses_per_model} (seeds {clash_miss_seeds})"
                )
            if not bond_ok:
                arm_fail_reasons.append(f"bond-cap failures on seeds {bond_miss_seeds}")

            cand_results[arm_name] = {
                "model_pass": model_pass,
                "all_seeds_present": all_seeds_present,
                "all_seeds_fit": all_seeds_fit,
                "all_seeds_geometry_ok": all_seeds_geom_status_ok,
                "missing_seeds": missing_seeds,
                "top_sample_index_by_seed": {str(s): _row_top_sample_index(cand_by_seed[s]) for s in exp_seeds},
                "metrics": cand_metric_summaries,
                "paired_deltas": paired_deltas,
                "accuracy_checks": accuracy_checks,
                "geometry_checks": {
                    "geometry_status_ok_all_seeds": all_seeds_geom_status_ok,
                    "clash_misses": len(clash_miss_seeds),
                    "clash_miss_seeds": clash_miss_seeds,
                    "clash_cap_pass": clash_ok,
                    "bond_misses": len(bond_miss_seeds),
                    "bond_miss_seeds": bond_miss_seeds,
                    "bond_cap_pass": bond_ok,
                    "angle_misses": len(angle_miss_seeds),
                    "angle_miss_seeds": angle_miss_seeds,
                    "angle_cap_pass": angle_cap_pass,
                },
                "fail_reasons": arm_fail_reasons,
            }

        per_model[mkey] = {
            "model": model_name,
            "case": case_name,
            "control_geometry_ok": model_ctrl_ok,
            "control_floor": ctrl_floor_entry,
            "positive_control_present": model_pos_present,
            "positive_control_guard_ok": model_pos_guard_ok,
            "positive_control": pos_ctrl_by_seed,
            "candidates": cand_results,
        }

    candidate_all_pass: dict[str, bool] = {}
    for arm_name in cand_arms:
        flags = arm_pass_by_mc[arm_name]
        all_ok = bool(mc_pairs and len(flags) == len(mc_pairs) and all(flags))
        candidate_all_pass[arm_name] = all_ok
        for mkey, mdoc in per_model.items():
            mdoc["candidates"][arm_name]["all_models_pass"] = all_ok
            mdoc["candidates"][arm_name]["stage_a2_eligible"] = all_ok
        if not all_ok:
            failed_models = [mk for mk, md in per_model.items() if not md["candidates"][arm_name]["model_pass"]]
            reasons.append(f"candidate {arm_name} failed Stage A1 on {failed_models}")

    stage_a2_eligible_arms = [a for a in cand_arms if candidate_all_pass.get(a, False)]
    any_candidate_all_pass = bool(stage_a2_eligible_arms)
    overall_go = bool(
        control_geometry_ok
        and positive_control_present
        and positive_control_guard_ok
        and any_candidate_all_pass
        and gpu_homogeneous
        and not duplicate_keys
    )
    return {
        "gate": "gate75_a1",
        "margin_origin": "measured_multiseed_floor",
        "verdict": "GO" if overall_go else "NO-GO",
        "go": overall_go,
        "expected_models": list(exp_models),
        "expected_seeds": list(exp_seeds),
        "pos_ctrl_seeds": list(pc_seeds),
        "control_geometry_ok": bool(control_geometry_ok),
        "positive_control_present": bool(positive_control_present),
        "positive_control_guard_ok": bool(positive_control_guard_ok),
        "gpu_homogeneous": bool(gpu_homogeneous),
        "control_floors": control_floors,
        "candidate_all_pass": candidate_all_pass,
        "stage_a2_eligible_arms": stage_a2_eligible_arms,
        "any_candidate_all_pass": any_candidate_all_pass,
        "per_model": per_model,
        "reasons": reasons,
    }


def _extract_model_floor(floor_doc: Mapping[str, Any], model_name: str) -> Mapping[str, Any] | None:
    floors = floor_doc.get("control_floors")
    if not isinstance(floors, Mapping):
        return None
    direct = floors.get(model_name)
    if isinstance(direct, Mapping):
        return direct
    matches = [v for k, v in floors.items() if str(k).startswith(f"{model_name}/") and isinstance(v, Mapping)]
    if len(matches) == 1:
        return matches[0]
    return None


def evaluate_gate75_a2_verdict(
    rows: Sequence[Mapping[str, Any]],
    floor_doc: Mapping[str, Any],
    *,
    expected_models: Sequence[str] = ("af3", "boltz2"),
    expected_seed: int = 1,
    candidate_arms: Sequence[str] | None = None,
    floor_source: str | None = None,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
    bond_margin: int = 5,
    angle_margin: int = 10,
    pos_ctrl_tm_tol: float = 0.015,
    pos_ctrl_lddt_tol: float = 0.015,
    pos_ctrl_dockq_tol: float = 0.030,
) -> dict[str, Any]:
    """Evaluate Gate 75 Stage A2 (``4k_10fd`` single-seed) against Stage A1's measured multi-seed floor."""
    exp_models = tuple(str(m) for m in expected_models)
    exp_seed = int(expected_seed)
    fsrc = floor_source or str(floor_doc.get("floor_source") or floor_doc.get("gate") or "gate75_a1")

    if not rows:
        return {
            "gate": "gate75_a2",
            "margin_origin": "measured_multiseed_floor",
            "floor_source": fsrc,
            "floor_valid": False,
            "verdict": "NO-GO",
            "go": False,
            "control_geometry_ok": False,
            "positive_control_present": False,
            "positive_control_guard_ok": False,
            "applied_floors": {},
            "candidate_all_pass": {},
            "any_candidate_all_pass": False,
            "per_model": {},
            "reasons": ["no rows found"],
        }

    reasons: list[str] = []
    row_map: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    duplicate_keys: list[str] = []
    gpu_names: set[str] = set()
    cases_seen: list[str] = []

    for r in rows:
        m = str(r.get("model") or "")
        c = str(r.get("case") or "")
        a = str(r.get("arm") or "")
        s_raw = r.get("seed")
        if s_raw is not None:
            s_val = _as_exact_int(s_raw)
            if s_val is None or s_val != exp_seed:
                continue
        if c and c not in cases_seen:
            cases_seen.append(c)
        gname = r.get("gpu_name")
        if gname:
            gpu_names.add(str(gname))
        key = (m, c, a)
        if key in row_map:
            dup_label = f"{m}/{a}/{c}/seed-{exp_seed}"
            duplicate_keys.append(dup_label)
            reasons.append(f"duplicate row for {dup_label}")
        else:
            row_map[key] = r

    gpu_homogeneous = len(gpu_names) <= 1
    if not gpu_homogeneous:
        reasons.append(f"mixed GPU types cannot be pooled in Stage A2 verdict: {sorted(gpu_names)}")

    cases_sorted = sorted(cases_seen)
    mc_pairs = [(m, c) for m in exp_models for c in cases_sorted]
    use_model_key = len(cases_sorted) == 1
    cand_arms = _discover_candidate_arms(rows, candidate_arms)
    if not cand_arms:
        reasons.append("no candidate arms present in rows")

    applied_floors: dict[str, Any] = {}
    per_model: dict[str, Any] = {}
    floor_valid = bool(mc_pairs)
    control_geometry_ok = bool(mc_pairs)
    positive_control_present = bool(mc_pairs)
    positive_control_guard_ok = bool(mc_pairs)
    arm_pass_by_mc: dict[str, list[bool]] = {a: [] for a in cand_arms}

    for model_name, case_name in mc_pairs:
        mkey = model_name if use_model_key else f"{model_name}/{case_name}"
        m_floor = _extract_model_floor(floor_doc, model_name)
        spreads: dict[str, float | None] = {}
        model_floor_ok = m_floor is not None
        for acc_metric in ("tm_score_top", "lddt_top", "dockq_top"):
            metric_entry = m_floor.get(acc_metric) if isinstance(m_floor, Mapping) else None
            sp = _as_finite_float(metric_entry.get("spread")) if isinstance(metric_entry, Mapping) else None
            if sp is not None and sp < 0.0:
                sp = None
            spreads[acc_metric] = sp
        if spreads["tm_score_top"] is None or spreads["lddt_top"] is None:
            model_floor_ok = False
            floor_valid = False
            reasons.append(f"{mkey} missing measured Stage A1 floor for tm_score_top/lddt_top")
        applied_floors[mkey] = {
            "model": model_name,
            "source_case": m_floor.get("case") if isinstance(m_floor, Mapping) else None,
            "tm_score_top_spread": spreads["tm_score_top"],
            "lddt_top_spread": spreads["lddt_top"],
            "dockq_top_spread": spreads["dockq_top"],
            "valid": model_floor_ok,
        }

        ctrl_row = row_map.get((model_name, case_name, "control_bf16"))
        ctrl_tm = _row_metric_float(ctrl_row, "tm_score_top")
        ctrl_lddt = _row_metric_float(ctrl_row, "lddt_top")
        ctrl_dq = _row_metric_float(ctrl_row, "dockq_top")
        ctrl_cl = _row_metric_int(ctrl_row, "clashes_top")
        ctrl_bo = _row_metric_int(ctrl_row, "bond_outliers_top")
        ctrl_an = _row_metric_int(ctrl_row, "angle_outliers_top")
        model_ctrl_ok = bool(
            ctrl_row is not None
            and _row_fit_and_finite(ctrl_row)
            and _row_geometry_status_ok(ctrl_row)
            and None not in (ctrl_tm, ctrl_lddt, ctrl_cl, ctrl_bo, ctrl_an)
        )
        if not model_ctrl_ok:
            control_geometry_ok = False
            reasons.append(f"{mkey} control_bf16 missing or failed fit/geometry")
        ctrl_dockq_non_applicable = _dockq_non_applicable_ok([ctrl_row])
        if ctrl_dq is None and not ctrl_dockq_non_applicable:
            reasons.append(f"{mkey} control_bf16 dockq_status error or missing value")

        # Positive control guard
        pc_row = row_map.get((model_name, case_name, "pos_ctrl_z_4b0b_sublayer"))
        if pc_row is None:
            positive_control_present = False
            positive_control_guard_ok = False
            pc_doc: dict[str, Any] = {"present": False, "guard_triggered": False, "pass": False}
            reasons.append(f"{mkey} pos_ctrl_z_4b0b_sublayer missing")
        else:
            pc_eval = _eval_pos_ctrl_against_ctrl(
                pc_row,
                ctrl_row,
                tm_tol=pos_ctrl_tm_tol,
                lddt_tol=pos_ctrl_lddt_tol,
                dockq_tol=pos_ctrl_dockq_tol,
                clash_ratio=clash_ratio,
                clash_margin=clash_margin,
                bond_margin=bond_margin,
                angle_margin=angle_margin,
            )
            pc_doc = {"present": True, **pc_eval}
            if not pc_eval["guard_triggered"]:
                positive_control_guard_ok = False
                reasons.append(f"{mkey} pos_ctrl_z_4b0b_sublayer survived")

        cand_results: dict[str, Any] = {}
        for arm_name in cand_arms:
            ar = row_map.get((model_name, case_name, arm_name))
            fit_ok = _row_fit_and_finite(ar)
            geom_status_ok = _row_geometry_status_ok(ar)

            acc_checks: dict[str, Any] = {}
            for acc_metric, ctrl_val in (
                ("tm_score_top", ctrl_tm),
                ("lddt_top", ctrl_lddt),
                ("dockq_top", ctrl_dq),
            ):
                cand_val = _row_metric_float(ar, acc_metric)
                sp = spreads[acc_metric]
                if acc_metric == "dockq_top" and ctrl_val is None and ctrl_dockq_non_applicable:
                    acc_checks[acc_metric] = {
                        "applicable": False,
                        "ctrl_value": None,
                        "cand_value": cand_val,
                        "measured_spread": sp,
                        "delta": None,
                        "drop": None,
                        "unresolved_within_floor": None,
                        "pass": True,
                    }
                    continue
                if sp is None or ctrl_val is None or cand_val is None:
                    acc_checks[acc_metric] = {
                        "applicable": True,
                        "ctrl_value": ctrl_val,
                        "cand_value": cand_val,
                        "measured_spread": sp,
                        "delta": None,
                        "drop": None,
                        "unresolved_within_floor": None,
                        "pass": False,
                    }
                    continue
                delta = cand_val - ctrl_val
                drop = ctrl_val - cand_val
                unresolved = abs(delta) <= sp + _GATE75_EPS
                passes_floor = drop <= sp + _GATE75_EPS
                acc_checks[acc_metric] = {
                    "applicable": True,
                    "ctrl_value": round(ctrl_val, 6),
                    "cand_value": round(cand_val, 6),
                    "measured_spread": round(sp, 6),
                    "delta": round(delta, 6),
                    "drop": round(drop, 6),
                    "unresolved_within_floor": bool(unresolved),
                    "pass": bool(passes_floor),
                }

            a_cl = _row_metric_int(ar, "clashes_top")
            a_bo = _row_metric_int(ar, "bond_outliers_top")
            a_an = _row_metric_int(ar, "angle_outliers_top")
            clash_ok = bool(
                ctrl_cl is not None
                and a_cl is not None
                and float(a_cl) <= float(ctrl_cl) * clash_ratio + clash_margin + _GATE75_EPS
            )
            bond_ok = bool(ctrl_bo is not None and a_bo is not None and a_bo <= ctrl_bo + bond_margin)
            angle_ok = bool(ctrl_an is not None and a_an is not None and a_an <= ctrl_an + angle_margin)
            geom_ok = bool(geom_status_ok and clash_ok and bond_ok and angle_ok)

            model_pass = bool(
                model_floor_ok
                and model_ctrl_ok
                and fit_ok
                and geom_ok
                and acc_checks["tm_score_top"]["pass"]
                and acc_checks["lddt_top"]["pass"]
                and acc_checks["dockq_top"]["pass"]
            )
            arm_pass_by_mc[arm_name].append(model_pass)

            fail_reasons: list[str] = []
            if ar is None:
                fail_reasons.append("missing row")
            elif not fit_ok:
                fail_reasons.append(f"status={ar.get('status')} coords_finite={ar.get('coords_finite')}")
            if not geom_status_ok:
                fail_reasons.append(f"geometry_status={None if ar is None else ar.get('geometry_status')}")
            for m_acc in ("tm_score_top", "lddt_top", "dockq_top"):
                if not acc_checks[m_acc]["pass"]:
                    fail_reasons.append(
                        f"{m_acc} drop {acc_checks[m_acc]['drop']} > measured_spread {acc_checks[m_acc]['measured_spread']}"
                    )
            if not clash_ok:
                fail_reasons.append(f"clashes {a_cl} > cap")
            if not bond_ok:
                fail_reasons.append(f"bonds {a_bo} > cap")
            if not angle_ok:
                fail_reasons.append(f"angles {a_an} > cap")

            cand_results[arm_name] = {
                "model_pass": model_pass,
                "fit_ok": fit_ok,
                "top_sample_index": _row_top_sample_index(ar),
                "accuracy_checks": acc_checks,
                "geometry_checks": {
                    "geometry_status_ok": geom_status_ok,
                    "clashes_top": a_cl,
                    "bond_outliers_top": a_bo,
                    "angle_outliers_top": a_an,
                    "clash_cap_pass": clash_ok,
                    "bond_cap_pass": bond_ok,
                    "angle_cap_pass": angle_ok,
                    "geom_ok": geom_ok,
                },
                "fail_reasons": fail_reasons,
            }

        per_model[mkey] = {
            "model": model_name,
            "case": case_name,
            "control_geometry_ok": model_ctrl_ok,
            "control": {
                "tm_score_top": ctrl_tm,
                "lddt_top": ctrl_lddt,
                "dockq_top": ctrl_dq,
                "clashes_top": ctrl_cl,
                "bond_outliers_top": ctrl_bo,
                "angle_outliers_top": ctrl_an,
                "top_sample_index": _row_top_sample_index(ctrl_row),
            },
            "applied_floor": applied_floors[mkey],
            "positive_control": pc_doc,
            "candidates": cand_results,
        }

    candidate_all_pass = {
        arm_name: bool(mc_pairs and len(arm_pass_by_mc[arm_name]) == len(mc_pairs) and all(arm_pass_by_mc[arm_name]))
        for arm_name in cand_arms
    }
    for arm_name, all_ok in candidate_all_pass.items():
        if not all_ok:
            failed_models = [mk for mk, md in per_model.items() if not md["candidates"][arm_name]["model_pass"]]
            reasons.append(f"candidate {arm_name} failed Stage A2 on {failed_models}")
    any_candidate_all_pass = any(candidate_all_pass.values())
    overall_go = bool(
        floor_valid
        and control_geometry_ok
        and positive_control_present
        and positive_control_guard_ok
        and any_candidate_all_pass
        and gpu_homogeneous
        and not duplicate_keys
    )
    return {
        "gate": "gate75_a2",
        "margin_origin": "measured_multiseed_floor",
        "floor_source": fsrc,
        "floor_valid": bool(floor_valid),
        "verdict": "GO" if overall_go else "NO-GO",
        "go": overall_go,
        "expected_models": list(exp_models),
        "expected_seed": exp_seed,
        "control_geometry_ok": bool(control_geometry_ok),
        "positive_control_present": bool(positive_control_present),
        "positive_control_guard_ok": bool(positive_control_guard_ok),
        "gpu_homogeneous": bool(gpu_homogeneous),
        "applied_floors": applied_floors,
        "candidate_all_pass": candidate_all_pass,
        "any_candidate_all_pass": bool(any_candidate_all_pass),
        "per_model": per_model,
        "reasons": reasons,
    }


def _attach_gate75_row_metadata(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Attach ``top_sample_index``, ``valid_tokens``, and ``padded_tokens`` from ``record.json`` when present."""
    out: list[dict[str, Any]] = []
    for row in rows:
        enriched = dict(row)
        rec_path_str = str(enriched.get("record_path") or "")
        rec: dict[str, Any] = {}
        if rec_path_str and Path(rec_path_str).is_file():
            try:
                rec = json.loads(Path(rec_path_str).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                rec = {}
        if _row_top_sample_index(enriched) is None:
            top_idx = _as_exact_int((rec.get("structures") or {}).get("top_sample"))
            if top_idx is not None:
                enriched["top_sample_index"] = top_idx
        if enriched.get("valid_tokens") is None:
            vt = _as_exact_int(rec.get("valid_tokens"))
            if vt is None:
                vt = _as_exact_int((rec.get("structures") or {}).get("real_tokens"))
            if vt is not None:
                enriched["valid_tokens"] = vt
        if enriched.get("padded_tokens") is None:
            pt = _as_exact_int(rec.get("padded_tokens"))
            if pt is None:
                pt = _as_exact_int(rec.get("tokens"))
            if pt is not None:
                enriched["padded_tokens"] = pt
        out.append(enriched)
    return out


def _print_gate75_a1_report(verdict: Mapping[str, Any]) -> None:
    print(
        f"[gate75-a1] verdict={verdict['verdict']} margin_origin={verdict['margin_origin']} "
        f"stage_a2_eligible={verdict['stage_a2_eligible_arms']}",
        flush=True,
    )
    for mkey, mdoc in sorted((verdict.get("per_model") or {}).items()):
        cf = mdoc["control_floor"]
        tm_c = cf["tm_score_top"]
        ld_c = cf["lddt_top"]
        cl_c = cf["clashes_top"]
        print(
            f"[gate75-a1] {mkey} control_bf16: TM med={tm_c['median']} mean={tm_c['mean']} "
            f"iqr={tm_c['iqr']} spread={tm_c['spread']} | lDDT med={ld_c['median']} spread={ld_c['spread']} | "
            f"clashes med={cl_c['median']} spread={cl_c['spread']} | top_samples={cf['top_sample_index_by_seed']}",
            flush=True,
        )
        for aname, adoc in (mdoc.get("candidates") or {}).items():
            d_tm = adoc["paired_deltas"]["tm_score_top"]["values_by_seed"]
            d_cl = adoc["paired_deltas"]["clashes_top"]["values_by_seed"]
            m_tm = adoc["metrics"]["tm_score_top"]
            print(
                f"[gate75-a1] {mkey} {aname} pass={adoc['model_pass']} eligible={adoc.get('stage_a2_eligible')}: "
                f"TM med={m_tm['median']} mean={m_tm['mean']} spread={m_tm['spread']} dTM={d_tm} "
                f"dClashes={d_cl} top_samples={adoc['top_sample_index_by_seed']}",
                flush=True,
            )


def _run_score_subprocess(args: argparse.Namespace) -> None:
    assert args.score_python is not None
    cmd = [
        str(args.score_python), str(Path(__file__).resolve()),
        "--stage", "score",
        "--prepared-dir", str(args.prepared_dir),
        "--cases", args.cases,
        "--models", args.models,
        "--seed", str(int(args.seed)),
        "--usalign", str(args.usalign),
        "--score-workers", str(int(args.score_workers)),
        "--device", "cpu",
        "--out", str(args.out),
    ]
    if getattr(args, "seeds", None) is not None:
        cmd.extend(["--seeds", str(args.seeds)])
    if getattr(args, "arms", None) is not None:
        cmd.extend(["--arms", str(args.arms)])
    if getattr(args, "pos_ctrl_seeds", None) is not None:
        cmd.extend(["--pos-ctrl-seeds", str(args.pos_ctrl_seeds)])
    if getattr(args, "floor_json", None) is not None:
        cmd.extend(["--floor-json", str(args.floor_json)])
    if getattr(args, "gate75_stage", "auto") != "auto":
        cmd.extend(["--gate75-stage", str(args.gate75_stage)])
    if args.monlib is not None:
        cmd.extend(["--monlib", str(args.monlib)])
    if args.dockq_bin is not None:
        cmd.extend(["--dockq-bin", str(args.dockq_bin)])
    if args.dockq_n_cpu is not None:
        cmd.extend(["--dockq-n-cpu", str(int(args.dockq_n_cpu))])
    py_path = f"{REPO_ROOT}:{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else str(REPO_ROOT)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": py_path,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    print(f"[gate74-score] delegating CPU scoring to {args.score_python}", flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=False, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Gate 74 --stage score subprocess failed (rc={proc.returncode})")


def run_stage_score(args: argparse.Namespace) -> dict[str, Any]:
    out_path = args.out / "gate74_t2.json"
    verdict_path = args.out / "gate74_t2_verdict.json"
    existing: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    seeds = parse_seed_list(getattr(args, "seeds", None), int(args.seed))
    arms = parse_t2_arms(getattr(args, "arms", None))
    pos_ctrl_seeds_arg = getattr(args, "pos_ctrl_seeds", None)
    pos_ctrl_seeds = (
        parse_seed_list(pos_ctrl_seeds_arg, int(args.seed), flag_name="--pos-ctrl-seeds")
        if pos_ctrl_seeds_arg is not None
        else None
    )
    floor_json = getattr(args, "floor_json", None)
    gate75_stage_raw = str(getattr(args, "gate75_stage", "auto") or "auto")
    if gate75_stage_raw == "auto":
        if len(seeds) > 1:
            eff_stage = "a1"
        elif floor_json is not None:
            eff_stage = "a2"
        else:
            eff_stage = "gate74"
    else:
        eff_stage = gate75_stage_raw

    if eff_stage == "a2" and floor_json is None:
        raise ValueError("--gate75-stage a2 requires --floor-json")

    if len(cases_filter) == 1:
        t2_case = cases_filter[0]
    else:
        t2_case = str(existing.get("case") or ("2k_30gd" if "2k_30gd" in cases_filter else cases_filter[0]))
    t2_cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=(t2_case,))
    folds_dir = args.out / "t2_folds"
    schedule = build_t2_fold_schedule(models, arms, t2_case, seeds, pos_ctrl_seeds=pos_ctrl_seeds)
    allowed_cells = set(schedule)

    score_payload = bench_driver._score_and_aggregate(
        out_dir=folds_dir,
        models=models,
        arms=list(arms),
        cases=t2_cases,
        seeds=seeds,
        usalign_bin=args.usalign,
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
    )
    filtered_rows = [
        r
        for r in score_payload["rows"]
        if (str(r.get("model")), str(r.get("arm")), str(r.get("case")), int(r.get("seed", 0))) in allowed_cells
    ]
    enriched_rows = _attach_gate75_row_metadata(
        gate70.augment_rows_with_records_and_dockq(
            filtered_rows, dockq_bin=args.dockq_bin, dockq_n_cpu=args.dockq_n_cpu
        )
    )
    present_cells = {
        (str(r.get("model")), str(r.get("arm")), str(r.get("case")), int(r.get("seed", 0))) for r in enriched_rows
    }
    missing_scheduled = [cell for cell in schedule if cell not in present_cells]
    monlib_ok = gate73._control_monlib_geometry_ok(enriched_rows, args.monlib)

    if eff_stage == "a1":
        eff_pc_seeds = pos_ctrl_seeds if pos_ctrl_seeds is not None else seeds
        verdict = evaluate_gate75_a1_multiseed_verdict(
            enriched_rows,
            expected_seeds=seeds,
            pos_ctrl_seeds=eff_pc_seeds,
            expected_models=models,
        )
        a1_verdict_path = args.out / "gate75_a1_verdict.json"
        a1_summary_path = args.out / "gate75_a1_multiseed_summary.json"
        bench_driver._write_json_atomic(a1_verdict_path, {**verdict, "rows": enriched_rows})
        summary_doc = {
            "gate": "gate75_a1",
            "stage": "a1",
            "margin_origin": verdict["margin_origin"],
            "completed": bool(monlib_ok and not missing_scheduled),
            "commit": existing.get("commit") or _git_head(),
            "hostname": existing.get("hostname") or socket.gethostname(),
            "device": existing.get("device") or str(args.device),
            "backend": existing.get("backend") or args.backend,
            "case": t2_case,
            "models": list(models),
            "arms": list(arms),
            "seeds": list(seeds),
            "pos_ctrl_seeds": list(eff_pc_seeds),
            "scheduled_folds": len(schedule),
            "scored_folds": len(enriched_rows),
            "missing_scheduled_folds": [f"{m}/{a}/{c}/seed-{s}" for m, a, c, s in missing_scheduled],
            "scoring_python": sys.executable,
            "verdict": verdict["verdict"],
            "go": verdict["go"],
            "control_floors": verdict["control_floors"],
            "candidate_all_pass": verdict["candidate_all_pass"],
            "stage_a2_eligible_arms": verdict["stage_a2_eligible_arms"],
            "per_model": verdict["per_model"],
            "reasons": verdict["reasons"],
            "a1_verdict": verdict,
            "rows": enriched_rows,
        }
        bench_driver._write_json_atomic(a1_summary_path, summary_doc)
        _print_gate75_a1_report(verdict)
        print(
            f"[gate75-score] wrote {a1_summary_path} and {a1_verdict_path} "
            f"verdict={verdict['verdict']} completed={summary_doc['completed']}",
            flush=True,
        )
        return summary_doc

    if eff_stage == "a2":
        assert floor_json is not None
        floor_path = Path(floor_json)
        floor_doc = json.loads(floor_path.read_text(encoding="utf-8"))
        verdict = evaluate_gate75_a2_verdict(
            enriched_rows,
            floor_doc,
            expected_models=models,
            expected_seed=int(seeds[0]),
            floor_source=str(floor_path),
        )
        a2_verdict_path = args.out / "gate75_a2_verdict.json"
        a2_summary_path = args.out / "gate75_a2_summary.json"
        bench_driver._write_json_atomic(a2_verdict_path, {**verdict, "rows": enriched_rows})
        summary_doc = {
            "gate": "gate75_a2",
            "stage": "a2",
            "margin_origin": verdict["margin_origin"],
            "floor_source": str(floor_path),
            "completed": bool(monlib_ok and not missing_scheduled),
            "commit": existing.get("commit") or _git_head(),
            "hostname": existing.get("hostname") or socket.gethostname(),
            "device": existing.get("device") or str(args.device),
            "backend": existing.get("backend") or args.backend,
            "case": t2_case,
            "models": list(models),
            "arms": list(arms),
            "seeds": list(seeds),
            "scheduled_folds": len(schedule),
            "scored_folds": len(enriched_rows),
            "missing_scheduled_folds": [f"{m}/{a}/{c}/seed-{s}" for m, a, c, s in missing_scheduled],
            "scoring_python": sys.executable,
            "verdict": verdict["verdict"],
            "go": verdict["go"],
            "applied_floors": verdict["applied_floors"],
            "candidate_all_pass": verdict["candidate_all_pass"],
            "per_model": verdict["per_model"],
            "reasons": verdict["reasons"],
            "a2_verdict": verdict,
            "rows": enriched_rows,
        }
        bench_driver._write_json_atomic(a2_summary_path, summary_doc)
        print(
            f"[gate75-score] wrote {a2_summary_path} and {a2_verdict_path} "
            f"verdict={verdict['verdict']} margin_origin={verdict['margin_origin']} completed={summary_doc['completed']}",
            flush=True,
        )
        return summary_doc

    # Default Gate 74 single-seed verdict path (100% backwards compatible)
    verdict = evaluate_gate74_t2_verdict(enriched_rows, t1_triattn_arm=existing.get("t1_triattn_arm"))
    bench_driver._write_json_atomic(verdict_path, {**verdict, "rows": enriched_rows})
    payload = {
        **existing,
        "gate": "gate74",
        "stage": "t2",
        "completed": bool(monlib_ok and existing.get("t2_statuses") is not None),
        "commit": existing.get("commit") or _git_head(),
        "hostname": existing.get("hostname") or socket.gethostname(),
        "device": existing.get("device") or str(args.device),
        "backend": existing.get("backend") or args.backend,
        "seed": int(seeds[0]),
        "case": t2_case,
        "models": models,
        "scoring_python": sys.executable,
        "t2_verdict": verdict,
        "t2_rows": enriched_rows,
    }
    bench_driver._write_json_atomic(out_path, payload)
    print(f"[gate74-score] wrote {verdict_path} verdict={verdict['verdict']} completed={payload['completed']}", flush=True)
    return payload


def run_stage_t2(args: argparse.Namespace, *, run_score: bool = True) -> dict[str, Any]:
    out_path = args.out / "gate74_t2.json"
    verdict_path = args.out / "gate74_t2_verdict.json"
    seeds_arg = getattr(args, "seeds", None)
    arms_arg = getattr(args, "arms", None)
    pos_ctrl_seeds_arg = getattr(args, "pos_ctrl_seeds", None)
    no_score = bool(getattr(args, "no_score", False))
    effective_run_score = bool(run_score) and not no_score

    seeds = parse_seed_list(seeds_arg, int(args.seed))
    arms = parse_t2_arms(arms_arg)
    pos_ctrl_seeds = (
        parse_seed_list(pos_ctrl_seeds_arg, int(args.seed), flag_name="--pos-ctrl-seeds")
        if pos_ctrl_seeds_arg is not None
        else None
    )
    is_sharded = (
        seeds_arg is not None
        or arms_arg is not None
        or pos_ctrl_seeds_arg is not None
        or no_score
        or not effective_run_score
    )

    if (not is_sharded) and args.resume and out_path.is_file() and verdict_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if cached.get("completed") is True and gate73._control_monlib_geometry_ok(cached.get("t2_rows") or [], args.monlib):
            print(f"[gate74-t2] resumed completed {out_path}", flush=True)
            return cached

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    t2_case = "2k_30gd" if "2k_30gd" in cases_filter else cases_filter[0]
    case_spec = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=(t2_case,))[0]
    schedule = build_t2_fold_schedule(models, arms, case_spec.name, seeds, pos_ctrl_seeds=pos_ctrl_seeds)

    triattn_arm = args.t2_triattn_arm
    if triattn_arm is None and (args.out / "gate74_t1.json").is_file():
        t1_doc = json.loads((args.out / "gate74_t1.json").read_text(encoding="utf-8"))
        triattn_arm = str(t1_doc.get("verdict", {}).get("best_non_oracle_arm", "pg_nvfp4_bf16_coarse_k15"))
    triattn_arm = triattn_arm or "pg_nvfp4_bf16_coarse_k15"
    print(
        f"[gate74-t2] using triattn_arm={triattn_arm} case={case_spec.name} models={models} "
        f"arms={list(arms)} seeds={list(seeds)} pos_ctrl_seeds={pos_ctrl_seeds} folds={len(schedule)}",
        flush=True,
    )

    if str(args.device).startswith("cuda") and str(args.backend) != "torch":
        parity = _check_triton_l3_parity(torch.device(args.device))
        print(f"[gate74-t2] triton L3 parity pre-check passed: {parity}", flush=True)

    folds_dir = args.out / "t2_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    wl_by_model = {mname: bench_driver._effective_workload(args, mname) for mname in models}
    use_seed_keys = is_sharded or len(seeds) > 1
    statuses: dict[str, Any] = {}
    for mname, arm_name, cname, seed in schedule:
        arm_obj = build_t2_arm(
            arm_name,
            triattn_arm=triattn_arm,
            tiered_group_h_frac=float(args.tiered_group_h_frac),
            tiered_union_diag=not bool(args.tiered_strict_cap),
            seed=int(seed),
        )
        cell_dir = folds_dir / mname / arm_name / cname / f"seed-{int(seed)}"
        st = _run_t2_cell_subprocess(args, mname, arm_obj, case_spec, wl_by_model[mname], cell_dir, seed=int(seed))
        skey = f"{mname}/{arm_name}/{cname}/seed-{int(seed)}" if use_seed_keys else f"{mname}/{arm_name}/{cname}"
        statuses[skey] = st.get("status")
        print(f"[gate74-t2] {skey}: {st.get('status')}", flush=True)

    slug = _shard_slug(models, arms, case_spec.name, seeds, pos_ctrl_seeds)
    pre: dict[str, Any] = {
        "gate": "gate74",
        "stage": "t2",
        "completed": False,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(args.device),
        "backend": args.backend,
        "seed": int(seeds[0]),
        "seeds": list(seeds),
        "pos_ctrl_seeds": None if pos_ctrl_seeds is None else list(pos_ctrl_seeds),
        "case": case_spec.name,
        "models": models,
        "arms": list(arms),
        "t1_triattn_arm": triattn_arm,
        "t2_statuses": statuses,
    }
    if is_sharded:
        pre["shard_slug"] = slug
        pre["scheduled_folds"] = len(schedule)
    merged = _merge_t2_shard_status(args.out, pre, is_sharded=is_sharded)

    if not effective_run_score:
        return merged
    if args.score_python is not None and Path(args.score_python).is_file() and os.access(args.score_python, os.X_OK):
        _run_score_subprocess(args)
        stage_tag = str(getattr(args, "gate75_stage", "auto") or "auto")
        if stage_tag == "a1" or (stage_tag == "auto" and len(seeds) > 1):
            return json.loads((args.out / "gate75_a1_multiseed_summary.json").read_text(encoding="utf-8"))
        if stage_tag == "a2" or (stage_tag == "auto" and getattr(args, "floor_json", None) is not None):
            return json.loads((args.out / "gate75_a2_summary.json").read_text(encoding="utf-8"))
        return json.loads(out_path.read_text(encoding="utf-8"))
    return run_stage_score(args)


@torch.no_grad()
def _check_triton_l3_parity(device: torch.device) -> dict[str, Any]:
    """Verify fused Triton L3 TriAttn matches reference ``precision_grouped_triattn_lse`` across all 3 L3 modes.

    Uses ``n = 519, n_k_eff = 507`` (``8`` key tiles) so ``Group L`` holds substantial multi-tile mass for both
    ``selector="none"`` and ``coarse_k20``, plus a second tail-band call (``r_cnt = 2``) mirroring real L3 bands.
    """
    torch.manual_seed(7401)
    n, n_k_eff, r_cnt, heads, dim = 519, 507, 4, 2, 32
    q_h = torch.randn(r_cnt, heads, n, dim, device=device, dtype=torch.bfloat16)
    k_h = torch.randn(r_cnt, heads, n, dim, device=device, dtype=torch.bfloat16)
    v_h = torch.randn(r_cnt, heads, n, dim, device=device, dtype=torch.bfloat16)
    b = torch.randn(heads, n, n, device=device, dtype=torch.bfloat16) * 0.5
    km = torch.zeros(r_cnt, n, device=device, dtype=torch.bool)
    km[:3, :n_k_eff] = True  # row 3 is fully masked (dead-row NaN guard)
    rp = torch.tensor([0, 130, 380, 510], device=device, dtype=torch.long)

    col_idx = torch.arange(n, device=device)
    ik_off = (rp[:, None] - col_idx[None, :]).abs() > 4
    valid_kv = (ik_off & km)[:, None, :, None]
    r32 = randomized_hadamard(dim, seed=0, device=device)
    qf, kf, vf = q_h.float(), k_h.float(), v_h.float()
    qr = apply_channel_rotation(qf, r32, inverse=False)
    mu_k, mu_v = gate73.compute_smooth_kv_stats(kf, vf, valid_kv)
    cj = gate73.compute_smoothk_logit_shift(qf, mu_k)
    kr_sm = apply_channel_rotation(kf - mu_k, r32, inverse=False)
    v_sm = vf - mu_v
    # Match Triton kernel BF16 operand inputs so parity isolates kernel math without FP32->BF16 E2M1 step flips.
    q_l = gate73.quant_nvfp4_per_rh(qr, valid=valid_kv, four_over_six=True).to(torch.bfloat16)
    k_l = gate73.quant_nvfp4_per_rh(kr_sm, valid=valid_kv, four_over_six=True).to(torch.bfloat16)
    v_l = gate73.quant_nvfp4_per_rh(v_sm, valid=valid_kv, four_over_six=True).to(torch.bfloat16)
    q_fp8 = quant_fp8_fp32scale_last(qr).to(torch.bfloat16)
    k_fp8 = quant_fp8_fp32scale_last(apply_channel_rotation(kf, r32, inverse=False)).to(torch.bfloat16)
    v_fp8 = quant_fp8_fp32scale_last(vf).to(torch.bfloat16)

    modes = (
        ("ctrl_diagtile_fp8_bq64", q_h, k_h, v_h, q_fp8, k_fp8, v_fp8, "fp8", "none", 0.0, None, None),
        ("diagtile_nvfp4_1limb_bq64", q_h, k_h, v_h, q_l, k_l, v_l, "nvfp4_1limb", "none", 0.0, cj, mu_v),
        ("pg_nvfp4_bf16_coarse_k20", q_h, k_h, v_h, q_l, k_l, v_l, "nvfp4_1limb", "coarse_qk_plus_b", 0.20, cj, mu_v),
    )
    res: dict[str, Any] = {}
    for name, qh_m, kh_m, vh_m, ql_m, kl_m, vl_m, gl_m, sel_m, topk_m, cj_m, mv_m in modes:
        ref, ref_st = precision_grouped_triattn_lse(
            q_h, k_h, v_h, b, rp, km,
            q_h=qh_m, k_h=kh_m, v_h=vh_m, q_l=ql_m, k_l=kl_m, v_l=vl_m,
            bq=64, bk=64, width=4, strict_tile_eq=False, group_h_prec="bf16",
            group_l_mode=gl_m, selector=sel_m, top_k_frac=topk_m,
            smoothk_c_j=cj_m, smoothv_mu_v=mv_m, row_chunk=4,
        )
        if float(ref_st["group_l_tile_frac"]) <= 0.10:
            raise RuntimeError(f"Triton L3 parity check vacuous for {name}: group_l_tile_frac={ref_st['group_l_tile_frac']}")
        tri = precision_grouped_triattn_lse_triton(
            b, rp, km,
            q_h=qh_m, k_h=kh_m, v_h=vh_m, q_l=ql_m, k_l=kl_m, v_l=vl_m,
            bq=64, bk=64, width=4, strict_tile_eq=False,
            group_l_mode=gl_m, selector=sel_m, top_k_frac=topk_m,
            smoothk_c_j=cj_m, smoothv_mu_v=mv_m, n_k_eff=n_k_eff,
        )
        # Second call with a smaller tail-band row count (r_cnt=2) mirrors L3 final band & do_not_specialize dispatch.
        tri_tail = precision_grouped_triattn_lse_triton(
            b, rp[:2], km[:2],
            q_h=qh_m[:2], k_h=kh_m[:2], v_h=vh_m[:2], q_l=ql_m[:2], k_l=kl_m[:2], v_l=vl_m[:2],
            bq=64, bk=64, width=4, strict_tile_eq=False,
            group_l_mode=gl_m, selector=sel_m, top_k_frac=topk_m,
            smoothk_c_j=cj_m[:2] if cj_m is not None else None,
            smoothv_mu_v=mv_m[:2] if mv_m is not None else None,
            n_k_eff=n_k_eff,
        )
        if not bool(tri.isfinite().all().item()) or not bool(tri_tail.isfinite().all().item()):
            raise RuntimeError(f"Triton L3 parity check produced non-finite values in {name}")
        tail_diff = float((tri_tail - tri[:2]).abs().max().item())
        dead_max = float(tri[3].abs().max().item())
        diff = (tri - ref).abs()
        max_abs = float(diff.max().item())
        rel_rmse = float((tri - ref).square().sum().sqrt().item() / max(float(ref.square().sum().sqrt().item()), 1e-12))
        res[name] = {
            "group_l_frac": ref_st["group_l_tile_frac"],
            "max_abs": round(max_abs, 6),
            "rel_rmse": round(rel_rmse, 6),
            "tail_band_diff": round(tail_diff, 6),
            "dead_row_max": dead_max,
        }
        bar = 0.02 if sel_m == "none" else 0.05
        if dead_max != 0.0 or tail_diff > 1e-5 or rel_rmse > bar or (sel_m == "none" and max_abs > 0.05):
            raise RuntimeError(f"Triton L3 parity check failed for {name}: {res[name]}")
    return res


@torch.no_grad()
def run_stage_check(device: torch.device, out_dir: Path) -> dict[str, Any]:
    """Fast CPU/GPU self-check verifying precision-grouped LSE identity, DiagTile TriMul, and Tiered Z bytes."""
    torch.manual_seed(74)
    n, r_cnt, heads, dim = 96, 4, 2, 32
    q = torch.randn(r_cnt, heads, n, dim, device=device)
    k = torch.randn(r_cnt, heads, n, dim, device=device)
    v = torch.randn(r_cnt, heads, n, dim, device=device)
    b = torch.randn(heads, n, n, device=device)
    km = torch.ones(r_cnt, n, device=device, dtype=torch.bool)
    km[:, -5:] = False
    rp = torch.tensor([0, 31, 63, 90], device=device, dtype=torch.long)

    ref = _fp32_attn(q, k, v, b, km, mask_mode="where")
    pg_exact, pg_st = precision_grouped_triattn_lse(
        q, k, v, b, rp, km, q_h=q, k_h=k, v_h=v, q_l=q, k_l=k, v_l=v,
        bq=32, bk=32, width=4, group_h_prec="exact", group_l_mode="exact",
        selector="bias_max", top_k_frac=0.20, row_chunk=4,
    )
    triattn_err = float((pg_exact - ref).abs().max().item())

    l_t = torch.randn(8, r_cnt, n, device=device)
    r_t = torch.randn(8, n, n, device=device)
    ref_tm = torch.bmm(l_t, r_t.transpose(1, 2))
    dt_tm, _ = diagtile_trimul_contraction(l_t, r_t, rp, bm=32, bn=32, bk=32, width=1, fmt="exact", use_bf16_exact=False)
    trimul_err = float((dt_tm - ref_tm).abs().max().item())

    z = torch.randn(37, 37, C_PAIR, device=device, dtype=torch.bfloat16)
    z = 0.5 * (z + z.transpose(0, 1))
    pm = torch.ones(37, 37, device=device, dtype=torch.bool)
    pm[-3:, :] = False
    pm[:, -3:] = False
    quantize_tiered_z_inplace(z, pm, group_h_frac=0.10, chunk_rows=32)
    sym_err = float((z - z.transpose(0, 1)).abs().max().item())
    b8k = compute_gate74_tiered_z_bytes_per_pair(8256, group_h_frac=0.10, union_diag_tiles=True)
    triton_parity = _check_triton_l3_parity(device) if device.type == "cuda" else None

    passed = triattn_err < 1e-4 and trimul_err < 1e-4 and sym_err == 0.0 and b8k["gpu_offdiag_bytes_per_pair"] < 72.0
    doc = {
        "gate": "gate74",
        "stage": "check",
        "passed": bool(passed),
        "device": str(device),
        "triattn_exact_max_abs": triattn_err,
        "trimul_exact_max_abs": trimul_err,
        "tiered_z_sym_max_abs": sym_err,
        "tiered_z_8k_gpu_bp": b8k["gpu_offdiag_bytes_per_pair"],
        "tiered_z_8k_host_bp": b8k["host_offdiag_bytes_per_pair"],
        "pg_stats": pg_st,
        "triton_l3_parity": triton_parity,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_driver._write_json_atomic(out_dir / "gate74_check.json", doc)
    print(f"[gate74-check] passed={passed} triattn_err={triattn_err:.2e} trimul_err={trimul_err:.2e} sym={sym_err}", flush=True)
    if not passed:
        raise RuntimeError(f"Gate 74 self-check failed: {doc}")
    return doc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 74/75: Precision-Grouped NVFP4 Compute, Multi-Seed Sharding & 4k L3 Gate",
        allow_abbrev=False,
    )
    p.add_argument("--stage", choices=("check", "t1", "t3", "l2", "t2", "l3", "score", "all"), default="l2")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--cases", type=str, default="2k_30gd,4k_10fd")
    p.add_argument("--models", type=str, default="af3,boltz2")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seeds", type=str, default=None)
    p.add_argument("--arms", type=str, default=None)
    p.add_argument("--pos-ctrl-seeds", type=str, default=None)
    p.add_argument("--no-score", action="store_true")
    p.add_argument("--floor-json", type=Path, default=None)
    p.add_argument("--gate75-stage", choices=("auto", "a1", "a2"), default="auto")
    p.add_argument("--probe-recycle", type=int, default=1)
    p.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    p.add_argument("--backend", type=str, default="triton")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--usalign", type=Path, default=DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--score-python", type=Path, default=None)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--t2-triattn-arm", type=str, default=None)
    p.add_argument("--tiered-group-h-frac", type=float, default=0.10)
    p.add_argument("--tiered-strict-cap", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    # Subprocess worker flags
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-model", type=str, default="af3")
    p.add_argument("--worker-arm", type=str, default="control_bf16")
    p.add_argument("--worker-t2-triattn-arm", type=str, default="pg_nvfp4_bf16_coarse_k15")
    p.add_argument("--worker-tiered-h-frac", type=float, default=0.10)
    p.add_argument("--no-worker-tiered-union-diag", dest="worker_tiered_union_diag", action="store_false")
    p.set_defaults(worker_tiered_union_diag=True)
    p.add_argument("--worker-seed", type=int, default=1)
    p.add_argument("--worker-case", type=str, default="")
    p.add_argument("--worker-pdb-id", type=str, default="")
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", type=str, default="")
    p.add_argument("--worker-fold-input", type=str, default="")
    p.add_argument("--worker-ref-cif", type=str, default="")
    p.add_argument("--worker-cell-dir", type=str, default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _run_t2_worker(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "check":
        run_stage_check(torch.device(args.device), args.out)
        return 0
    if args.stage == "t1":
        run_stage_t1(args)
        return 0
    if args.stage == "t3":
        run_stage_t3(args)
        return 0
    if args.stage == "l2":
        run_stage_l2(args)
        return 0
    if args.stage == "t2":
        run_stage_t2(args, run_score=False)
        return 0
    if args.stage == "l3":
        run_stage_t2(args, run_score=not bool(args.no_score))
        return 0
    if args.stage == "score":
        run_stage_score(args)
        return 0
    # "all": Stage A (t1 -> t3) then Stage B (t2 -> score)
    l2 = run_stage_l2(args)
    t2 = run_stage_t2(args, run_score=not bool(args.no_score))
    bench_driver._write_json_atomic(
        args.out / "gate74_all.json",
        {"gate": "gate74", "stage": "all", "completed": bool(t2.get("completed")), "l2": l2, "t2": t2},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
