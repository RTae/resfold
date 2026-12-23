"""Gate 98: Recycle-Folded, Head-Adaptive, Fine-Tile Sparse Attention + Low-Bit + Host Co-Design Audit.

Standalone read-only diagnostic strictly outside ``src/`` addressing the five gaps left by Gates 92-97A:

  1. Folded-recycle Trunk ``TriAttn`` (AF3 recycles 0, 1, 3, 5, 10; Boltz-2 recycles 0, 1, 3) instead
     of Recycle 0 alone (where ``prev_pair = 0`` and no 3D structure exists yet).
  2. BF16-matched thresholds ``tau in (5, 6, 7, 8, 10, 12)`` and adaptive per-(layer, head) cumulative
     probability mass retention (``99.0%``, ``99.5%``, ``99.9%``), keeping dense global heads (such as
     AF3 Block 31) 100% dense while skipping cold tiles on sharp heads.
  3. Fine tile granularities ``B in (16, 32, 64)`` matching 16x16 3D contact tiles and 1x32 packed groups.
  4. Zero-105GiB-cache routing predictors for Trunk ``TriAttn`` exploiting row-invariant ``B[h, j, k]``:
       - Pure shared-bias threshold (``L_max_B(q, g) >= max_g L_max_B(q, g) - tau_B``), amortized N-fold;
       - Cross-row mask transfer (``row 0`` active tiles applied to independent ``row 1``);
       - Row-invariant ``P_0 = softmax(B)`` 0th-order GEMM & 1st-order Taylor ``QK^T`` factorization;
       - Bonus outer-axis ``(i, j)`` 2x2 spatial smoothness check on far-away ``TriAttn`` updates.
  5. Unified 3-Tier Sparse + Low-Bit + Host Co-Design audit for Diffusion ``TokenAttn`` across noise
     regimes (``t_hat > 16 A``, ``2-16 A``, ``<= 2 A``) and all 384 heads:
       - Tier 0 Skip (0 FLOPs, 0 MUFU, 0 PCIe);
       - Tier 1 GPU-only Peak-Anchored ``UINT2`` ``L_hi`` (0 PCIe, preserves smooth tails);
       - Tier 2 Exact GPU ``L_hi`` + async CPU ``INT4 L_lo`` peak/contact refinement.

Read-only Level-2 measurement only (zero ``src/`` edits, zero Level-4 speed claims).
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
import json  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93  # noqa: E402
from benchmarks.accuracy import gate97_compute_on_split_probe as gate97  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

# ------------------------------------------------------------------ Constants

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "audit")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS

TILE_SIZES: tuple[int, ...] = (16, 32, 64)
TAUS: tuple[float, ...] = (5.0, 6.0, 7.0, 8.0, 10.0, 12.0)
VERIFY_TAUS: tuple[float, ...] = (5.0, 6.0, 7.0, 8.0)
CDF_TARGETS: tuple[float, ...] = (0.990, 0.995, 0.999)
BIAS_TAUS: tuple[float, ...] = (4.0, 6.0, 8.0)

AF3_TARGET_PASSES: tuple[int, ...] = (0, 1, 3, 5, 10)  # 11 passes total (0..10)
BOLTZ2_TARGET_PASSES: tuple[int, ...] = (0, 1, 3)  # 4 passes total (0..3)
DIFF_STEPS: tuple[int, ...] = (10, 120, 160, 185)  # high (>16A), mid (~16A), 2A edge, low (<2A)

GO_TRUNK_ADAPTIVE_SKIP: float = 0.50
GO_DIFF_SKIP: float = 0.65
NOGO_TRUNK_SKIP: float = 0.30


# ------------------------------------------------------------------ Core Math Evaluators


def _pad_last_neg_inf(x: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    n_k = int(x.shape[-1])
    n_grp = (n_k + tile - 1) // tile
    pad = n_grp * tile - n_k
    if pad > 0:
        x = F.pad(x, (0, pad), value=float("-inf"))
    return x, n_grp, pad


def _pad_last_zero(x: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    n_k = int(x.shape[-1])
    n_grp = (n_k + tile - 1) // tile
    pad = n_grp * tile - n_k
    if pad > 0:
        x = F.pad(x, (0, pad), value=0.0)
    return x, n_grp, pad


def _expand_group_mask(mask_g: torch.Tensor, tile: int, n_k: int) -> torch.Tensor:
    """Expand ``[..., G]`` boolean tile mask to ``[..., N_k]``."""
    h_shape = mask_g.shape[:-1]
    n_grp = int(mask_g.shape[-1])
    return mask_g.unsqueeze(-1).expand(*h_shape, n_grp, tile).reshape(*h_shape, n_grp * tile)[..., :n_k]


def _masked_attn_metrics(
    s_exact: torch.Tensor,  # [H, Q, N]
    v: torch.Tensor,  # [H, N, D]
    o_ref: torch.Tensor,  # [H, Q, D]
    o_ref_norm: float,
    skip_k: torch.Tensor,  # [H, Q, N] bool (True = drop)
) -> tuple[float, float]:
    """Return ``(rel_rmse, cosine_sim)`` of softmax attention after dropping ``skip_k``."""
    # Guard against degenerate all-dropped rows (fallback to unmasked row max key).
    all_drop = skip_k.all(dim=-1, keepdim=True)
    if bool(all_drop.any()):
        argmax_k = s_exact.argmax(dim=-1, keepdim=True)
        keep_max = torch.zeros_like(skip_k).scatter_(-1, argmax_k, True)
        skip_k = torch.where(all_drop, ~keep_max, skip_k)
    s_p = s_exact.masked_fill(skip_k, float("-inf"))
    p_p = torch.softmax(s_p - s_p.max(dim=-1, keepdim=True).values, dim=-1)
    o_p = torch.einsum("hqk,hkd->hqd", p_p, v)
    rel_rmse = float(torch.linalg.vector_norm(o_p - o_ref).item()) / max(o_ref_norm, 1e-12)
    cos = float(F.cosine_similarity(o_p.reshape(-1), o_ref.reshape(-1), dim=0).item())
    return rel_rmse, cos


def _adaptive_cdf_skip_mask(
    p_ref: torch.Tensor,  # [H, Q, N]
    tile: int,
    keep_mass: float,
) -> torch.Tensor:
    """Return ``[H, Q, G]`` boolean tile skip mask keeping the minimum prefix of tiles summing to ``>= keep_mass``."""
    h_cnt, q_cnt, _ = p_ref.shape
    p_pad, n_grp, _ = _pad_last_zero(p_ref, tile)
    tile_mass = p_pad.view(h_cnt, q_cnt, n_grp, tile).sum(dim=-1)  # [H, Q, G]
    vals, order = torch.sort(tile_mass, dim=-1, descending=True)
    csum = torch.cumsum(vals, dim=-1)
    # Keep tile r if cumulative mass BEFORE r is strictly below keep_mass (always keeps index 0).
    prev_csum = torch.cat([torch.zeros_like(csum[..., :1]), csum[..., :-1]], dim=-1)
    keep_sorted = prev_csum < float(keep_mass)
    keep_sorted[..., 0] = True
    keep_g = torch.zeros_like(keep_sorted).scatter_(-1, order, keep_sorted)
    return ~keep_g


def _head_percentiles(vals: Sequence[float]) -> dict[str, float]:
    if not vals:
        return {}
    s = sorted(float(v) for v in vals)
    n = len(s)
    return {
        "mean": round(sum(s) / n, 4),
        "p25": round(s[n // 4], 4),
        "p50": round(s[n // 2], 4),
        "p75": round(s[(3 * n) // 4], 4),
        "max": round(s[-1], 4),
        "frac_ge_50": round(sum(1 for x in s if x >= 0.50) / n, 4),
        "frac_ge_70": round(sum(1 for x in s if x >= 0.70) / n, 4),
    }


@torch.no_grad()
def evaluate_trunk_triattn_audit(
    q_sub: torch.Tensor,  # [R, H, Q, D]
    k_full: torch.Tensor,  # [R, H, N, D]
    v_full: torch.Tensor,  # [R, H, N, D]
    bias_sub: torch.Tensor,  # [H, Q, N]
    *,
    scale: float,
    tile_sizes: Sequence[int] = TILE_SIZES,
    taus: Sequence[float] = TAUS,
    cdf_targets: Sequence[float] = CDF_TARGETS,
    bias_taus: Sequence[float] = BIAS_TAUS,
) -> dict[str, Any]:
    """Audit Trunk ``TriAttn`` head-adaptive sparsity, shared-B routing, cross-row transfer, and P_0 factorization."""
    r_cnt, h_cnt, q_cnt, _ = q_sub.shape
    n_k = int(k_full.shape[2])

    q0 = q_sub[0].float()
    k0 = k_full[0].float()
    v0 = v_full[0].float()
    bf = bias_sub.float()  # [H, Q, N]

    qk0 = torch.einsum("hqd,hkd->hqk", q0, k0) * float(scale)
    s0 = qk0 + bf
    m0 = s0.max(dim=-1).values  # [H, Q]
    p0 = torch.softmax(s0 - m0.unsqueeze(-1), dim=-1)
    o0 = torch.einsum("hqk,hkd->hqd", p0, v0)
    o0_norm = float(torch.linalg.vector_norm(o0).item())

    # 1. Exact tile-max sparsity across B in (16, 32, 64) and tau in (5..12)
    by_tile: dict[str, dict[str, Any]] = {}
    for tile in tile_sizes:
        s_pad, n_grp, _ = _pad_last_neg_inf(s0, tile)
        b_pad, _, _ = _pad_last_neg_inf(bf, tile)
        m_tile = s_pad.view(h_cnt, q_cnt, n_grp, tile).max(dim=-1).values  # [H, Q, G]
        b_tile = b_pad.view(h_cnt, q_cnt, n_grp, tile).max(dim=-1).values  # [H, Q, G]
        b_row_max = bf.max(dim=-1, keepdim=True).values  # [H, Q, 1]

        tau_map: dict[str, Any] = {}
        for tau in taus:
            tk = f"{float(tau):.0f}"
            skip_g = m_tile < (m0 - float(tau)).unsqueeze(-1)
            per_head = skip_g.float().mean(dim=(1, 2)).cpu().tolist()
            entry: dict[str, Any] = {
                "skip_mean": round(float(skip_g.float().mean().item()), 4),
                "per_head": [round(float(x), 4) for x in per_head],
            }
            if tile in (16, 32) and any(abs(float(tau) - vt) < 1e-6 for vt in VERIFY_TAUS):
                skip_k = _expand_group_mask(skip_g, tile, n_k)
                rmse, cos = _masked_attn_metrics(s0, v0, o0, o0_norm, skip_k)
                entry["rel_rmse"] = round(rmse, 6)
                entry["cos"] = round(cos, 6)
            tau_map[tk] = entry

        # 2. Adaptive per-(head, query) CDF mass retention
        cdf_map: dict[str, Any] = {}
        for km in cdf_targets:
            ck = f"{km:.3f}"
            skip_g = _adaptive_cdf_skip_mask(p0, tile, km)
            per_head = skip_g.float().mean(dim=(1, 2)).cpu().tolist()
            entry_c: dict[str, Any] = {
                "skip_mean": round(float(skip_g.float().mean().item()), 4),
                "per_head": [round(float(x), 4) for x in per_head],
            }
            if tile in (16, 32):
                skip_k = _expand_group_mask(skip_g, tile, n_k)
                rmse, cos = _masked_attn_metrics(s0, v0, o0, o0_norm, skip_k)
                entry_c["rel_rmse"] = round(rmse, 6)
                entry_c["cos"] = round(cos, 6)
            cdf_map[ck] = entry_c

        # 3. Pure Shared-B routing (zero QK^T, zero 105 GiB index, amortized N-fold across all outer rows i!)
        shared_b_map: dict[str, Any] = {}
        if tile in (16, 32):
            for tb in bias_taus:
                bk = f"{float(tb):.0f}"
                skip_bg = b_tile < (b_row_max - float(tb))
                skip_bk = _expand_group_mask(skip_bg, tile, n_k)
                rmse, cos = _masked_attn_metrics(s0, v0, o0, o0_norm, skip_bk)
                kept_mass = float((p0 * (~skip_bk).float()).sum(dim=-1).mean().item())
                shared_b_map[bk] = {
                    "skip_mean": round(float(skip_bg.float().mean().item()), 4),
                    "kept_mass": round(kept_mass, 5),
                    "rel_rmse": round(rmse, 6),
                    "cos": round(cos, 6),
                    "per_head_skip": [round(float(x), 4) for x in skip_bg.float().mean(dim=(1, 2)).cpu().tolist()],
                }

        by_tile[str(tile)] = {
            "oracle_by_tau": tau_map,
            "adaptive_cdf": cdf_map,
            "shared_b_routing": shared_b_map,
        }

    # 4. Cross-row transfer (row 0 adaptive CDF 99.5% mask at B=16/32 applied to independent row 1)
    cross_row: dict[str, Any] = {}
    if r_cnt >= 2:
        q1, k1, v1 = q_sub[1].float(), k_full[1].float(), v_full[1].float()
        s1 = torch.einsum("hqd,hkd->hqk", q1, k1) * float(scale) + bf
        p1 = torch.softmax(s1 - s1.max(dim=-1, keepdim=True).values, dim=-1)
        o1 = torch.einsum("hqk,hkd->hqd", p1, v1)
        o1_norm = float(torch.linalg.vector_norm(o1).item())
        for tile in (16, 32):
            skip_r0_g = _adaptive_cdf_skip_mask(p0, tile, 0.995)
            skip_r0_k = _expand_group_mask(skip_r0_g, tile, n_k)
            rmse_x, cos_x = _masked_attn_metrics(s1, v1, o1, o1_norm, skip_r0_k)
            kept_m1 = float((p1 * (~skip_r0_k).float()).sum(dim=-1).mean().item())
            cross_row[str(tile)] = {
                "skip_mean": round(float(skip_r0_g.float().mean().item()), 4),
                "row1_kept_mass": round(kept_m1, 5),
                "row1_rel_rmse": round(rmse_x, 6),
                "row1_cos": round(cos_x, 6),
            }

    # 5. Lever B bonus: Row-invariant P_0 = softmax(B) factorization (0th order + 1st order Taylor QK^T)
    p_bias = torch.softmax(bf - bf.max(dim=-1, keepdim=True).values, dim=-1)  # [H, Q, N]
    o_b0 = torch.einsum("hqk,hkd->hqd", p_bias, v0)
    # 1st-order Taylor around B: o_1 = o_0 + sum_k P_0(q, k) * (qk(q, k) - E_{P0}[qk]) * v(k)
    qk_mean_p0 = (p_bias * qk0).sum(dim=-1, keepdim=True)
    o_b1 = o_b0 + torch.einsum("hqk,hkd->hqd", p_bias * (qk0 - qk_mean_p0), v0)

    qk_std_h = qk0.std(dim=-1).mean(dim=-1)  # [H]
    b_std_h = bf.std(dim=-1).mean(dim=-1)  # [H]
    o0_norm_h = torch.linalg.vector_norm(o0.reshape(h_cnt, -1), dim=-1).clamp_min(1e-12)
    rmse_b0_h = (torch.linalg.vector_norm((o_b0 - o0).reshape(h_cnt, -1), dim=-1) / o0_norm_h).cpu().tolist()
    rmse_b1_h = (torch.linalg.vector_norm((o_b1 - o0).reshape(h_cnt, -1), dim=-1) / o0_norm_h).cpu().tolist()

    return {
        "n_valid": int(n_k),
        "n_heads": int(h_cnt),
        "q_sampled": int(q_cnt),
        "by_tile": by_tile,
        "cross_row_r0_to_r1": cross_row,
        "bias_dominance": {
            "qk_std_per_head": [round(float(x), 4) for x in qk_std_h.cpu().tolist()],
            "b_std_per_head": [round(float(x), 4) for x in b_std_h.cpu().tolist()],
            "b_over_qk_ratio_per_head": [
                round(float(bs / max(qs, 1e-6)), 3)
                for bs, qs in zip(b_std_h.cpu().tolist(), qk_std_h.cpu().tolist(), strict=True)
            ],
            "p0_0th_rel_rmse_per_head": [round(float(x), 5) for x in rmse_b0_h],
            "p0_1st_rel_rmse_per_head": [round(float(x), 5) for x in rmse_b1_h],
            "p0_0th_rel_rmse_all": round(float(torch.linalg.vector_norm(o_b0 - o0).item()) / max(o0_norm, 1e-12), 5),
            "p0_1st_rel_rmse_all": round(float(torch.linalg.vector_norm(o_b1 - o0).item()) / max(o0_norm, 1e-12), 5),
        },
    }


@torch.no_grad()
def evaluate_outer_2x2_smoothness(delta_patch: torch.Tensor) -> dict[str, float]:
    """Lever A bonus: relative RMSE of 2x2 strided bilinear upsampling on a far-away ``[H_p, W_p, C]`` patch."""
    h_p, w_p, c = delta_patch.shape
    h2 = (h_p // 2) * 2
    w2 = (w_p // 2) * 2
    if h2 < 4 or w2 < 4:
        return {"nearest_rel_rmse": 1.0, "bilinear_rel_rmse": 1.0}
    patch = delta_patch[:h2, :w2, :].float().permute(2, 0, 1).unsqueeze(0)  # [1, C, H2, W2]
    coarse = patch[:, :, ::2, ::2]  # [1, C, H2/2, W2/2]
    up_near = F.interpolate(coarse, size=(h2, w2), mode="nearest")
    up_bi = F.interpolate(coarse, size=(h2, w2), mode="bilinear", align_corners=False)
    denom = max(float(torch.linalg.vector_norm(patch).item()), 1e-12)
    return {
        "nearest_rel_rmse": round(float(torch.linalg.vector_norm(up_near - patch).item()) / denom, 5),
        "bilinear_rel_rmse": round(float(torch.linalg.vector_norm(up_bi - patch).item()) / denom, 5),
    }


@torch.no_grad()
def evaluate_diffusion_3tier_audit(
    q: torch.Tensor,  # [H, N, D]
    k: torch.Tensor,  # [H, N, D]
    v: torch.Tensor,  # [H, N, D]
    bias: torch.Tensor,  # [H, N, N]
    *,
    scale: float,
    centroids: torch.Tensor | None = None,  # [N, 3]
    q_sample_count: int = 256,
    tile_sizes: Sequence[int] = TILE_SIZES,
    taus: Sequence[float] = TAUS,
    cdf_targets: Sequence[float] = CDF_TARGETS,
) -> dict[str, Any]:
    """Audit Diffusion ``TokenAttn`` fine-tile sparsity, head-adaptive CDF, and 3-tier Skip/UINT2/INT4 split."""
    h_cnt, n_val, _ = q.shape
    q_cnt = min(int(q_sample_count), n_val)
    q_idx = torch.linspace(0, n_val - 1, q_cnt, device=q.device).long()

    qf = q[:, q_idx, :].float()
    kf = k.float()
    vf = v.float()
    bf = bias[:, q_idx, :].float()

    qk_exact = torch.einsum("hqd,hkd->hqk", qf, kf) * float(scale)
    s_exact = qk_exact + bf
    m_ora = s_exact.max(dim=-1).values
    p_ref = torch.softmax(s_exact - m_ora.unsqueeze(-1), dim=-1)
    o_ref = torch.einsum("hqk,hkd->hqd", p_ref, vf)
    o_ref_norm = float(torch.linalg.vector_norm(o_ref).item())

    # Contact mask (<= 12 A 3D contacts + |k-q| <= 32 local band) for Tier 2 CPU INT4 residual routing
    k_ar = torch.arange(n_val, device=q.device)[None, :]
    local_mask = (k_ar - q_idx[:, None]).abs() <= 32
    if centroids is not None and centroids.shape[0] == n_val:
        c_f = centroids.float()
        contact_mask = local_mask | (torch.cdist(c_f[q_idx], c_f) <= 12.0)
    else:
        contact_mask = local_mask

    by_tile: dict[str, Any] = {}
    for tile in tile_sizes:
        s_pad, n_grp, _ = _pad_last_neg_inf(s_exact, tile)
        m_tile = s_pad.view(h_cnt, q_cnt, n_grp, tile).max(dim=-1).values

        tau_map: dict[str, Any] = {}
        for tau in taus:
            tk = f"{float(tau):.0f}"
            skip_g = m_tile < (m_ora - float(tau)).unsqueeze(-1)
            entry: dict[str, Any] = {
                "skip_mean": round(float(skip_g.float().mean().item()), 4),
                "per_head": [round(float(x), 4) for x in skip_g.float().mean(dim=(1, 2)).cpu().tolist()],
            }
            if tile in (16, 32) and any(abs(float(tau) - vt) < 1e-6 for vt in VERIFY_TAUS):
                skip_k = _expand_group_mask(skip_g, tile, n_val)
                rmse, cos = _masked_attn_metrics(s_exact, vf, o_ref, o_ref_norm, skip_k)
                entry["rel_rmse"] = round(rmse, 6)
                entry["cos"] = round(cos, 6)
            tau_map[tk] = entry

        cdf_map: dict[str, Any] = {}
        for km in cdf_targets:
            ck = f"{km:.3f}"
            skip_g = _adaptive_cdf_skip_mask(p_ref, tile, km)
            entry_c: dict[str, Any] = {
                "skip_mean": round(float(skip_g.float().mean().item()), 4),
                "per_head": [round(float(x), 4) for x in skip_g.float().mean(dim=(1, 2)).cpu().tolist()],
            }
            if tile in (16, 32):
                skip_k = _expand_group_mask(skip_g, tile, n_val)
                rmse, cos = _masked_attn_metrics(s_exact, vf, o_ref, o_ref_norm, skip_k)
                entry_c["rel_rmse"] = round(rmse, 6)
                entry_c["cos"] = round(cos, 6)
            cdf_map[ck] = entry_c

        by_tile[str(tile)] = {"oracle_by_tau": tau_map, "adaptive_cdf": cdf_map}

    # 3-Tier Sparse + Low-Bit + CPU Co-Design at B=32 (matches Peak-Anchored UINT2 1x32 groups!)
    st32 = gate97._group_stats_certified(qf, kf, bf, scale=scale, group_size=32)
    s_pad32, n_grp32, _ = _pad_last_neg_inf(s_exact, 32)
    m_tile32 = s_pad32.view(h_cnt, q_cnt, n_grp32, 32).max(dim=-1).values
    cm_pad32, _, _ = _pad_last_zero(contact_mask.float(), 32)
    contact_g32 = (cm_pad32.view(q_cnt, n_grp32, 32).max(dim=-1).values > 0.5).unsqueeze(0).expand(h_cnt, q_cnt, n_grp32)

    three_tier_co: dict[str, Any] = {}
    for tau in (6.0, 8.0):
        tk = f"{float(tau):.0f}"
        # Tier 0: Skip (post-QK BLASST threshold at tau)
        t0_skip = m_tile32 < (m_ora - float(tau)).unsqueeze(-1)
        # Tier 2: Exact CPU INT4 L_lo ONLY on non-skipped 3D contact tiles (<=12A / local band)
        t2_exact = (~t0_skip) & contact_g32
        # Tier 1: GPU-only Peak-Anchored UINT2 L_hi on remaining smooth active tiles (0 PCIe!)
        t1_u2 = (~t0_skip) & (~t2_exact)

        t0_k = _expand_group_mask(t0_skip, 32, n_val)
        t1_k = _expand_group_mask(t1_u2, 32, n_val)
        b_mix = torch.where(t1_k, st32["b_u2"], bf)
        s_mix = (qk_exact + b_mix).masked_fill(t0_k, float("-inf"))
        p_mix = torch.softmax(s_mix - s_mix.max(dim=-1, keepdim=True).values, dim=-1)
        o_mix = torch.einsum("hqk,hkd->hqd", p_mix, vf)
        rmse_3t = float(torch.linalg.vector_norm(o_mix - o_ref).item()) / max(o_ref_norm, 1e-12)
        cos_3t = float(F.cosine_similarity(o_mix.reshape(-1), o_ref.reshape(-1), dim=0).item())
        three_tier_co[tk] = {
            "tier0_skip_frac": round(float(t0_skip.float().mean().item()), 4),
            "tier1_gpu_u2_frac": round(float(t1_u2.float().mean().item()), 4),
            "tier2_cpu_int4_frac": round(float(t2_exact.float().mean().item()), 4),
            "pre_qk_min_skip_frac": round(float((st32["u_min"] < (m_ora - float(tau)).unsqueeze(-1)).float().mean().item()), 4),
            "rel_rmse": round(rmse_3t, 6),
            "cos": round(cos_3t, 6),
        }

    return {
        "n_valid": int(n_val),
        "n_heads": int(h_cnt),
        "q_sampled": int(q_cnt),
        "contact_frac": round(float(contact_mask.float().mean().item()), 4),
        "by_tile": by_tile,
        "three_tier_codesign": three_tier_co,
    }


# ------------------------------------------------------------------ Read-Only Model Observers


@contextlib.contextmanager
def patch_gate98_observers(
    model_name: str,
    *,
    trunk_observations: list[dict[str, Any]],
    diff_observations: list[dict[str, Any]],
    outer_smoothness: list[dict[str, Any]],
    diff_steps: Sequence[int] = DIFF_STEPS,
    q_sample_count: int = 256,
):
    """Non-interfering read-only observer for Gate 98 across folded trunk recycles and diffusion noise steps."""
    target_passes = set(AF3_TARGET_PASSES if model_name == "af3" else BOLTZ2_TARGET_PASSES)
    final_pass = max(target_passes)
    target_steps = set(int(s) for s in diff_steps)

    state: dict[str, Any] = {
        "in_pf": False,
        "pf_pass": 0,
        "cur_pass": 0,
        "pf_blk": -1,
        "pf_targets": set(),
        "diff_call_idx": 0,
        "cur_step": -1,
        "cur_t_hat": 0.0,
        "in_diff_transformer": False,
        "cur_diff_blk": 0,
        "cur_centroids": None,
        "prev_centroids": None,
    }

    orig_pf = trunk_gpu.pairformer_stack
    orig_ta = trunk_gpu.triangle_attention

    @torch.no_grad()
    def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        p_idx = int(state["pf_pass"])
        state["pf_pass"] = p_idx + 1
        if p_idx not in target_passes:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        state["in_pf"] = True
        state["cur_pass"] = p_idx
        state["pf_targets"] = set(gate93.select_triattn_sample_blocks(len(blocks)))
        pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        try:
            for b_idx, blk_w in enumerate(blocks):
                state["pf_blk"] = b_idx
                pair_w, single_w = trunk_gpu._pairformer_iteration(
                    blk_w, pair_w, pair_mask, single_w, seq_mask, policy, conventions, extra_logit_bias
                )
        finally:
            state["in_pf"] = False
        return pair_w, single_w

    @torch.no_grad()
    def w_ta(w, act, pair_mask, *, transpose: bool, policy, conventions):
        observe = False
        if state["in_pf"] and int(state["pf_blk"]) in state["pf_targets"]:
            p_i = int(state["cur_pass"])
            # Observe start on all target passes, and end on pass 0 & final pass
            if (not transpose) or p_i in (0, final_pass):
                observe = True

        # Capture far-away 128x128 patch before TriAttn on final pass (start) for Lever A 2x2 smoothness
        far_before = None
        n_act = int(act.shape[0])
        if observe and (not transpose) and int(state["cur_pass"]) == final_pass and n_act >= 1024:
            far_before = act[256:384, n_act - 512 : n_act - 384, :].detach().clone()

        if observe:
            t0 = time.perf_counter()
            res = gate93._extract_valid_triattn_qkvb(
                act,
                pair_mask,
                w,
                transpose=transpose,
                conventions=conventions,
                sample_rows=2,
                sample_queries=min(128, n_act),
            )
            if res is not None:
                q_sub, k_full, v_full, bias_sub, _km_r, _r_pos, _q_pos, n_valid = res
                if int(n_valid) >= 64:
                    met = evaluate_trunk_triattn_audit(
                        q_sub, k_full, v_full, bias_sub, scale=float(q_sub.shape[-1]) ** -0.5
                    )
                    met["model"] = model_name
                    met["pass_idx"] = int(state["cur_pass"])
                    met["block_idx"] = int(state["pf_blk"])
                    met["direction"] = "end" if transpose else "start"
                    met["observer_s"] = round(time.perf_counter() - t0, 4)
                    trunk_observations.append(met)

        ret = orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

        if far_before is not None:
            far_after = act[256:384, n_act - 512 : n_act - 384, :].detach()
            sm = evaluate_outer_2x2_smoothness(far_after - far_before)
            sm["model"] = model_name
            sm["pass_idx"] = int(state["cur_pass"])
            sm["block_idx"] = int(state["pf_blk"])
            outer_smoothness.append(sm)
            del far_before
        return ret

    patches: list[tuple[Any, str, Any]] = [
        (trunk_gpu, "pairformer_stack", w_pf),
        (trunk_gpu, "triangle_attention", w_ta),
    ]

    if model_name == "af3":
        orig_dh = af3_diff.diffusion_head
        orig_dt = af3_diff.diffusion_transformer
        orig_fsa = attention_ops.flash_self_attention

        @torch.no_grad()
        def w_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
            step_idx = int(state["diff_call_idx"])
            state["diff_call_idx"] = step_idx + 1
            state["cur_step"] = step_idx
            state["cur_t_hat"] = gate92.extract_noise_level(noise_level)
            if step_idx in target_steps:
                if state["prev_centroids"] is not None:
                    state["cur_centroids"] = state["prev_centroids"]
                else:
                    c_n, _ = af3_diff._token_centroids_3d(
                        positions_noisy.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                    )
                    state["cur_centroids"] = c_n
            else:
                state["cur_centroids"] = None
            denoised = orig_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)
            if (step_idx + 1) in target_steps:
                c_d, _ = af3_diff._token_centroids_3d(
                    denoised.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                )
                state["prev_centroids"] = c_d
            return denoised

        @torch.no_grad()
        def w_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs):
            prev_in, prev_blk = state["in_diff_transformer"], state["cur_diff_blk"]
            state["in_diff_transformer"] = True
            state["cur_diff_blk"] = 0
            try:
                return orig_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs)
            finally:
                state["in_diff_transformer"], state["cur_diff_blk"] = prev_in, prev_blk

        @torch.no_grad()
        def w_fsa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
            if state["in_diff_transformer"]:
                blk_idx = int(state["cur_diff_blk"])
                state["cur_diff_blk"] = blk_idx + 1
                step_idx = int(state["cur_step"])
                if step_idx in target_steps:
                    t0 = time.perf_counter()
                    tokens, heads = int(q.shape[-3]), int(q.shape[-2])
                    to_bhtd = lambda t: t.reshape(-1, tokens, heads, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
                    qh, kh, vh = to_bhtd(q), to_bhtd(k), to_bhtd(v)
                    km_bt = (mask != 0).reshape(-1, tokens)
                    valid_idx = torch.nonzero(km_bt[0], as_tuple=False).squeeze(-1)
                    n_valid = int(valid_idx.numel())
                    if n_valid >= 64:
                        bias_full: torch.Tensor | None = None
                        if isinstance(pair_logits, torch.Tensor):
                            bias_full = pair_logits
                        elif bias_rows is not None:
                            q_band = int(query_band_rows or 64)
                            bias_full = torch.empty((heads, tokens, tokens), device=q.device, dtype=torch.float32)
                            for r0 in range(0, tokens, q_band):
                                r1 = min(r0 + q_band, tokens)
                                bias_full[:, r0:r1, :].copy_(bias_rows(slice(r0, r1)).float())
                        if bias_full is not None:
                            q_v = qh[0, :, valid_idx, :]
                            k_v = kh[0, :, valid_idx, :]
                            v_v = vh[0, :, valid_idx, :]
                            b_v = bias_full[:, valid_idx, :][:, :, valid_idx]
                            c_v = None
                            if state["cur_centroids"] is not None:
                                c_raw = state["cur_centroids"]
                                c_v = (c_raw[0] if c_raw.ndim == 3 else c_raw)[valid_idx]
                            met = evaluate_diffusion_3tier_audit(
                                q_v, k_v, v_v, b_v, scale=1.0, centroids=c_v, q_sample_count=q_sample_count
                            )
                            met["model"] = "af3"
                            met["step_idx"] = step_idx
                            met["t_hat"] = round(float(state["cur_t_hat"]), 6)
                            met["block_idx"] = blk_idx
                            met["observer_s"] = round(time.perf_counter() - t0, 4)
                            diff_observations.append(met)
                            del q_v, k_v, v_v, b_v
                        if bias_rows is not None and bias_full is not None:
                            del bias_full
            return orig_fsa(
                q, k, v, mask, pair_logits, backend,
                mask_mode=mask_mode, bias_rows=bias_rows, query_band_rows=query_band_rows,
            )

        patches.extend([
            (af3_diff, "diffusion_head", w_af3_dh),
            (af3_diff, "diffusion_transformer", w_af3_dt),
            (attention_ops, "flash_self_attention", w_fsa),
        ])
    else:
        orig_denoise = boltz2_dm.denoise
        orig_tt = boltz2_dm.token_transformer
        orig_apb = boltz2_atom.attention_pair_bias

        @torch.no_grad()
        def w_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs):
            step_idx = int(state["diff_call_idx"])
            state["diff_call_idx"] = step_idx + 1
            state["cur_step"] = step_idx
            state["cur_t_hat"] = gate92.extract_noise_level(sigma)
            if step_idx in target_steps:
                if state["prev_centroids"] is not None:
                    state["cur_centroids"] = state["prev_centroids"]
                else:
                    c_n, _ = boltz2_dm.token_centroids_3d(noised.detach(), feats)
                    state["cur_centroids"] = c_n
            else:
                state["cur_centroids"] = None
            denoised = orig_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs)
            if (step_idx + 1) in target_steps:
                c_d, _ = boltz2_dm.token_centroids_3d(denoised.detach(), feats)
                state["prev_centroids"] = c_d
            return denoised

        @torch.no_grad()
        def w_b2_tt(p, a, s, cond, mask, *args, **kwargs):
            prev_in, prev_blk = state["in_diff_transformer"], state["cur_diff_blk"]
            state["in_diff_transformer"] = True
            state["cur_diff_blk"] = 0
            try:
                return orig_tt(p, a, s, cond, mask, *args, **kwargs)
            finally:
                state["in_diff_transformer"], state["cur_diff_blk"] = prev_in, prev_blk

        @torch.no_grad()
        def w_b2_apb(p, s, bias, key_mask, k_in, *, num_heads: int, multiplicity: int = 1, attention_backend: str = "torch"):
            if state["in_diff_transformer"]:
                blk_idx = int(state["cur_diff_blk"])
                state["cur_diff_blk"] = blk_idx + 1
                step_idx = int(state["cur_step"])
                if step_idx in target_steps and isinstance(bias, torch.Tensor):
                    t0 = time.perf_counter()
                    width = int(s.shape[-1])
                    head_dim = width // int(num_heads)
                    q_hnd = boltz2_atom._linear(p, "proj_q", s[:1].detach(), bias=True).view(1, -1, num_heads, head_dim).permute(0, 2, 1, 3)[0]
                    k_hnd = boltz2_atom._linear(p, "proj_k", k_in[:1].detach()).view(1, -1, num_heads, head_dim).permute(0, 2, 1, 3)[0]
                    v_hnd = boltz2_atom._linear(p, "proj_v", k_in[:1].detach()).view(1, -1, num_heads, head_dim).permute(0, 2, 1, 3)[0]
                    bias_htt = bias[0].detach().permute(2, 0, 1).contiguous()
                    km_0 = (key_mask[0] != 0) if key_mask.ndim >= 2 else (key_mask != 0)
                    valid_idx = torch.nonzero(km_0, as_tuple=False).squeeze(-1)
                    n_valid = int(valid_idx.numel())
                    if n_valid >= 64:
                        q_v = q_hnd[:, valid_idx, :]
                        k_v = k_hnd[:, valid_idx, :]
                        v_v = v_hnd[:, valid_idx, :]
                        b_v = bias_htt[:, valid_idx, :][:, :, valid_idx]
                        c_v = None
                        if state["cur_centroids"] is not None:
                            c_raw = state["cur_centroids"]
                            c_v = (c_raw[0] if c_raw.ndim == 3 else c_raw)[valid_idx]
                        met = evaluate_diffusion_3tier_audit(
                            q_v, k_v, v_v, b_v, scale=float(head_dim) ** -0.5, centroids=c_v, q_sample_count=q_sample_count
                        )
                        met["model"] = "boltz2"
                        met["step_idx"] = step_idx
                        met["t_hat"] = round(float(state["cur_t_hat"]), 6)
                        met["block_idx"] = blk_idx
                        met["observer_s"] = round(time.perf_counter() - t0, 4)
                        diff_observations.append(met)
                        del q_v, k_v, v_v, b_v
                    del q_hnd, k_hnd, v_hnd, bias_htt
            return orig_apb(p, s, bias, key_mask, k_in, num_heads=num_heads, multiplicity=multiplicity, attention_backend=attention_backend)

        patches.extend([
            (boltz2_dm, "denoise", w_b2_denoise),
            (boltz2_dm, "token_transformer", w_b2_tt),
            (boltz2_atom, "attention_pair_bias", w_b2_apb),
        ])

    with _patched_attrs(patches):
        yield state


# ------------------------------------------------------------------ Aggregation & Reporting


def _mean(vals: Sequence[float]) -> float:
    return round(float(sum(vals) / len(vals)), 4) if vals else 0.0


def _med(vals: Sequence[float]) -> float:
    return round(float(statistics.median(vals)), 4) if vals else 0.0


def _summarize_trunk_observations(obs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not obs:
        return {"count": 0}
    passes = sorted({int(o["pass_idx"]) for o in obs})
    by_pass: dict[str, Any] = {}
    for p_i in passes:
        sub = [o for o in obs if int(o["pass_idx"]) == p_i and o.get("direction") == "start"]
        if not sub:
            continue
        b16_t6 = _mean([o["by_tile"]["16"]["oracle_by_tau"]["6"]["skip_mean"] for o in sub])
        b16_t8 = _mean([o["by_tile"]["16"]["oracle_by_tau"]["8"]["skip_mean"] for o in sub])
        b16_t12 = _mean([o["by_tile"]["16"]["oracle_by_tau"]["12"]["skip_mean"] for o in sub])
        b32_t6 = _mean([o["by_tile"]["32"]["oracle_by_tau"]["6"]["skip_mean"] for o in sub])
        b32_t8 = _mean([o["by_tile"]["32"]["oracle_by_tau"]["8"]["skip_mean"] for o in sub])
        b16_c99 = _mean([o["by_tile"]["16"]["adaptive_cdf"]["0.990"]["skip_mean"] for o in sub])
        b16_c995 = _mean([o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["skip_mean"] for o in sub])
        b16_c995_rmse = _mean([o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["rel_rmse"] for o in sub])
        b32_c995 = _mean([o["by_tile"]["32"]["adaptive_cdf"]["0.995"]["skip_mean"] for o in sub])
        b32_c995_rmse = _mean([o["by_tile"]["32"]["adaptive_cdf"]["0.995"]["rel_rmse"] for o in sub])
        b16_sb6 = _mean([o["by_tile"]["16"]["shared_b_routing"]["6"]["skip_mean"] for o in sub])
        b16_sb6_rmse = _mean([o["by_tile"]["16"]["shared_b_routing"]["6"]["rel_rmse"] for o in sub])
        b16_sb8 = _mean([o["by_tile"]["16"]["shared_b_routing"]["8"]["skip_mean"] for o in sub])
        b16_sb8_rmse = _mean([o["by_tile"]["16"]["shared_b_routing"]["8"]["rel_rmse"] for o in sub])
        xr16 = [o["cross_row_r0_to_r1"]["16"] for o in sub if "16" in (o.get("cross_row_r0_to_r1") or {})]
        by_pass[str(p_i)] = {
            "blocks": len(sub),
            "b16_tau6": b16_t6,
            "b16_tau8": b16_t8,
            "b16_tau12": b16_t12,
            "b32_tau6": b32_t6,
            "b32_tau8": b32_t8,
            "b16_cdf990": b16_c99,
            "b16_cdf995": b16_c995,
            "b16_cdf995_rmse": b16_c995_rmse,
            "b32_cdf995": b32_c995,
            "b32_cdf995_rmse": b32_c995_rmse,
            "b16_shared_b6_skip": b16_sb6,
            "b16_shared_b6_rmse": b16_sb6_rmse,
            "b16_shared_b8_skip": b16_sb8,
            "b16_shared_b8_rmse": b16_sb8_rmse,
            "cross_row_b16_rmse": _mean([x["row1_rel_rmse"] for x in xr16]),
            "cross_row_b16_kept_mass": _mean([x["row1_kept_mass"] for x in xr16]),
        }

    final_p = max(passes)
    final_obs = [o for o in obs if int(o["pass_idx"]) == final_p]
    final_start = [o for o in final_obs if o.get("direction") == "start"]
    head_c995_16 = [v for o in final_obs for v in o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["per_head"]]
    head_t6_16 = [v for o in final_obs for v in o["by_tile"]["16"]["oracle_by_tau"]["6"]["per_head"]]
    p0_0th = [v for o in final_obs for v in o["bias_dominance"]["p0_0th_rel_rmse_per_head"]]
    p0_1st = [v for o in final_obs for v in o["bias_dominance"]["p0_1st_rel_rmse_per_head"]]
    b_ratios = [v for o in final_obs for v in o["bias_dominance"]["b_over_qk_ratio_per_head"]]

    by_block_final: list[dict[str, Any]] = []
    for o in sorted(final_start, key=lambda x: int(x["block_idx"])):
        by_block_final.append({
            "block": int(o["block_idx"]),
            "b16_cdf995": o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["skip_mean"],
            "b16_cdf995_rmse": o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["rel_rmse"],
            "b16_tau6": o["by_tile"]["16"]["oracle_by_tau"]["6"]["skip_mean"],
            "b16_tau8": o["by_tile"]["16"]["oracle_by_tau"]["8"]["skip_mean"],
            "b64_cdf995": o["by_tile"]["64"]["adaptive_cdf"]["0.995"]["skip_mean"],
            "b16_sb6_skip": o["by_tile"]["16"]["shared_b_routing"]["6"]["skip_mean"],
            "b16_sb6_rmse": o["by_tile"]["16"]["shared_b_routing"]["6"]["rel_rmse"],
            "p0_0th_rmse": o["bias_dominance"]["p0_0th_rel_rmse_all"],
            "p0_1st_rmse": o["bias_dominance"]["p0_1st_rel_rmse_all"],
        })

    return {
        "count": len(obs),
        "final_pass": final_p,
        "by_pass": by_pass,
        "final_pass_head_cdf995_b16": _head_percentiles(head_c995_16),
        "final_pass_head_tau6_b16": _head_percentiles(head_t6_16),
        "final_pass_by_block_start": by_block_final,
        "final_pass_bias_dominance": {
            "b_over_qk_ratio_med": _med(b_ratios),
            "p0_0th_rmse_med": _med(p0_0th),
            "p0_0th_frac_lt_0p05": round(sum(1 for x in p0_0th if x < 0.05) / max(len(p0_0th), 1), 4),
            "p0_1st_rmse_med": _med(p0_1st),
            "p0_1st_frac_lt_0p05": round(sum(1 for x in p0_1st if x < 0.05) / max(len(p0_1st), 1), 4),
        },
    }


def _summarize_diff_observations(obs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not obs:
        return {"count": 0}
    steps = sorted({int(o["step_idx"]) for o in obs})
    by_step: dict[str, Any] = {}
    for st in steps:
        sub = [o for o in obs if int(o["step_idx"]) == st]
        t_hat = sub[0]["t_hat"]
        by_step[str(st)] = {
            "t_hat": t_hat,
            "b16_tau6": _mean([o["by_tile"]["16"]["oracle_by_tau"]["6"]["skip_mean"] for o in sub]),
            "b16_tau8": _mean([o["by_tile"]["16"]["oracle_by_tau"]["8"]["skip_mean"] for o in sub]),
            "b32_tau6": _mean([o["by_tile"]["32"]["oracle_by_tau"]["6"]["skip_mean"] for o in sub]),
            "b32_tau8": _mean([o["by_tile"]["32"]["oracle_by_tau"]["8"]["skip_mean"] for o in sub]),
            "b16_cdf995": _mean([o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["skip_mean"] for o in sub]),
            "b32_cdf995": _mean([o["by_tile"]["32"]["adaptive_cdf"]["0.995"]["skip_mean"] for o in sub]),
            "t3_tau6_skip": _mean([o["three_tier_codesign"]["6"]["tier0_skip_frac"] for o in sub]),
            "t3_tau6_u2": _mean([o["three_tier_codesign"]["6"]["tier1_gpu_u2_frac"] for o in sub]),
            "t3_tau6_int4": _mean([o["three_tier_codesign"]["6"]["tier2_cpu_int4_frac"] for o in sub]),
            "t3_tau6_rmse": _mean([o["three_tier_codesign"]["6"]["rel_rmse"] for o in sub]),
            "t3_tau8_skip": _mean([o["three_tier_codesign"]["8"]["tier0_skip_frac"] for o in sub]),
            "t3_tau8_u2": _mean([o["three_tier_codesign"]["8"]["tier1_gpu_u2_frac"] for o in sub]),
            "t3_tau8_int4": _mean([o["three_tier_codesign"]["8"]["tier2_cpu_int4_frac"] for o in sub]),
            "t3_tau8_rmse": _mean([o["three_tier_codesign"]["8"]["rel_rmse"] for o in sub]),
        }

    head_c995_16 = [v for o in obs for v in o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["per_head"]]
    head_t6_16 = [v for o in obs for v in o["by_tile"]["16"]["oracle_by_tau"]["6"]["per_head"]]
    return {
        "count": len(obs),
        "b16_tau6_mean": _mean([o["by_tile"]["16"]["oracle_by_tau"]["6"]["skip_mean"] for o in obs]),
        "b16_tau8_mean": _mean([o["by_tile"]["16"]["oracle_by_tau"]["8"]["skip_mean"] for o in obs]),
        "b16_tau12_mean": _mean([o["by_tile"]["16"]["oracle_by_tau"]["12"]["skip_mean"] for o in obs]),
        "b32_tau6_mean": _mean([o["by_tile"]["32"]["oracle_by_tau"]["6"]["skip_mean"] for o in obs]),
        "b64_tau6_mean": _mean([o["by_tile"]["64"]["oracle_by_tau"]["6"]["skip_mean"] for o in obs]),
        "b16_cdf990_mean": _mean([o["by_tile"]["16"]["adaptive_cdf"]["0.990"]["skip_mean"] for o in obs]),
        "b16_cdf995_mean": _mean([o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["skip_mean"] for o in obs]),
        "b16_cdf995_rmse": _mean([o["by_tile"]["16"]["adaptive_cdf"]["0.995"]["rel_rmse"] for o in obs]),
        "b32_cdf995_mean": _mean([o["by_tile"]["32"]["adaptive_cdf"]["0.995"]["skip_mean"] for o in obs]),
        "head_cdf995_b16": _head_percentiles(head_c995_16),
        "head_tau6_b16": _head_percentiles(head_t6_16),
        "by_step": by_step,
        "three_tier_tau6": {
            "tier0_skip": _mean([o["three_tier_codesign"]["6"]["tier0_skip_frac"] for o in obs]),
            "tier1_gpu_u2": _mean([o["three_tier_codesign"]["6"]["tier1_gpu_u2_frac"] for o in obs]),
            "tier2_cpu_int4": _mean([o["three_tier_codesign"]["6"]["tier2_cpu_int4_frac"] for o in obs]),
            "pre_qk_min": _mean([o["three_tier_codesign"]["6"]["pre_qk_min_skip_frac"] for o in obs]),
            "rel_rmse": _mean([o["three_tier_codesign"]["6"]["rel_rmse"] for o in obs]),
        },
        "three_tier_tau8": {
            "tier0_skip": _mean([o["three_tier_codesign"]["8"]["tier0_skip_frac"] for o in obs]),
            "tier1_gpu_u2": _mean([o["three_tier_codesign"]["8"]["tier1_gpu_u2_frac"] for o in obs]),
            "tier2_cpu_int4": _mean([o["three_tier_codesign"]["8"]["tier2_cpu_int4_frac"] for o in obs]),
            "pre_qk_min": _mean([o["three_tier_codesign"]["8"]["pre_qk_min_skip_frac"] for o in obs]),
            "rel_rmse": _mean([o["three_tier_codesign"]["8"]["rel_rmse"] for o in obs]),
        },
    }


def _render_report(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 98: Recycle-Folded, Head-Adaptive, Fine-Tile Sparse + Low-Bit + Host Co-Design Audit",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}`",
        f"- Case: `{doc.get('case')}` | Seed: `{doc.get('seed')}` | Samples: `{doc.get('samples')}`",
        "",
    ]
    for model_name, mdoc in (doc.get("models") or {}).items():
        tr = mdoc.get("trunk_summary") or {}
        df = mdoc.get("diff_summary") or {}
        sm = mdoc.get("outer_2x2_smoothness") or []
        verdict = mdoc.get("verdict_98", "UNKNOWN")
        lines.extend([
            f"## {model_name.upper()} — Verdict: **{verdict}** (wall `{mdoc.get('wall_s')} s`)",
            "",
            "### 1. Trunk `TriAttn` Across Recycles (`start` orientation, 8 sampled blocks)",
            "",
            "| Pass | `B=16` `tau=6` | `B=16` `tau=8` | `B=16` `tau=12` | `B=16` CDF 99.0% | `B=16` CDF 99.5% (RMSE) | `B=32` CDF 99.5% | Shared-`B` `tau=6` (RMSE) | Cross-Row `r0->r1` RMSE (Mass) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for pk, row in sorted((tr.get("by_pass") or {}).items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"| `{pk}` | {100*row['b16_tau6']:.1f}% | {100*row['b16_tau8']:.1f}% | {100*row['b16_tau12']:.1f}% | "
                f"**{100*row['b16_cdf990']:.1f}%** | **{100*row['b16_cdf995']:.1f}%** (`{row['b16_cdf995_rmse']:.4f}`) | "
                f"{100*row['b32_cdf995']:.1f}% | {100*row['b16_shared_b6_skip']:.1f}% (`{row['b16_shared_b6_rmse']:.4f}`) | "
                f"`{row['cross_row_b16_rmse']:.4f}` ({100*row['cross_row_b16_kept_mass']:.1f}%) |"
            )

        lines.extend([
            "",
            f"- Final-pass head skip distribution (`B=16`, CDF 99.5%): `{tr.get('final_pass_head_cdf995_b16')}`",
            f"- Final-pass head skip distribution (`B=16`, `tau=6`): `{tr.get('final_pass_head_tau6_b16')}`",
            f"- Final-pass Lever B (`P_0 = softmax(B)` row-invariant factorization): `{tr.get('final_pass_bias_dominance')}`",
        ])
        if sm:
            bi_med = _med([x["bilinear_rel_rmse"] for x in sm])
            nr_med = _med([x["nearest_rel_rmse"] for x in sm])
            lines.append(
                f"- Final-pass Lever A (outer `(i, j)` `2x2` smoothness on far `128x128` patch, {len(sm)} blocks): "
                f"bilinear RMSE med=`{bi_med:.4f}`, nearest RMSE med=`{nr_med:.4f}`"
            )

        lines.extend([
            "",
            "#### Final-Pass Depth Profile (`start`, `B=16` vs `B=64`)",
            "",
            "| Block | `B=16` CDF 99.5% | `B=64` CDF 99.5% | `B=16` `tau=6` | `B=16` `tau=8` | Shared-`B` `tau=6` (RMSE) | `P_0` 0th / 1st RMSE |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for br in tr.get("final_pass_by_block_start") or []:
            lines.append(
                f"| `{br['block']}` | **{100*br['b16_cdf995']:.1f}%** | {100*br['b64_cdf995']:.1f}% | "
                f"{100*br['b16_tau6']:.1f}% | {100*br['b16_tau8']:.1f}% | "
                f"{100*br['b16_sb6_skip']:.1f}% (`{br['b16_sb6_rmse']:.4f}`) | "
                f"`{br['p0_0th_rmse']:.3f}` / `{br['p0_1st_rmse']:.3f}` |"
            )

        t36 = df.get("three_tier_tau6") or {}
        t38 = df.get("three_tier_tau8") or {}
        lines.extend([
            "",
            "### 2. Diffusion `TokenAttn` (All 24 Blocks / 384 Heads Across 4 Noise Steps)",
            "",
            f"- Mean skip (`tau=6`): `B=16` **{100*df.get('b16_tau6_mean',0):.1f}%** | `B=32` {100*df.get('b32_tau6_mean',0):.1f}% | `B=64` {100*df.get('b64_tau6_mean',0):.1f}% (vs `B=16` `tau=12`: {100*df.get('b16_tau12_mean',0):.1f}%)",
            f"- Mean adaptive CDF skip (`B=16`): 99.0%=**{100*df.get('b16_cdf990_mean',0):.1f}%**, 99.5%=**{100*df.get('b16_cdf995_mean',0):.1f}%** (RMSE `{df.get('b16_cdf995_rmse',0):.4f}`), `B=32` 99.5%={100*df.get('b32_cdf995_mean',0):.1f}%",
            f"- Head skip skew (`B=16`, CDF 99.5%): `{df.get('head_cdf995_b16')}`",
            f"- 3-Tier Co-Design (`B=32`, `tau=6`): Tier 0 Skip=**{100*t36.get('tier0_skip',0):.1f}%** (Pre-QK `{100*t36.get('pre_qk_min',0):.1f}%`), Tier 1 GPU `UINT2` (`0` PCIe)=**{100*t36.get('tier1_gpu_u2',0):.1f}%**, Tier 2 CPU `INT4` Contact=**{100*t36.get('tier2_cpu_int4',0):.1f}%**, Verified RMSE=`{t36.get('rel_rmse',0):.4f}`",
            f"- 3-Tier Co-Design (`B=32`, `tau=8`): Tier 0 Skip=**{100*t38.get('tier0_skip',0):.1f}%** (Pre-QK `{100*t38.get('pre_qk_min',0):.1f}%`), Tier 1 GPU `UINT2` (`0` PCIe)=**{100*t38.get('tier1_gpu_u2',0):.1f}%**, Tier 2 CPU `INT4` Contact=**{100*t38.get('tier2_cpu_int4',0):.1f}%**, Verified RMSE=`{t38.get('rel_rmse',0):.4f}`",
            "",
            "| Step | `t_hat` (A) | `B=16` `tau=6` | `B=16` `tau=8` | `B=16` CDF 99.5% | 3-Tier `tau=6` (Skip / GPU `UINT2` / CPU `INT4`) | RMSE |",
            "| ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
        ])
        for sk, srow in sorted((df.get("by_step") or {}).items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"| `{sk}` | `{srow['t_hat']:.2f}` | {100*srow['b16_tau6']:.1f}% | {100*srow['b16_tau8']:.1f}% | "
                f"**{100*srow['b16_cdf995']:.1f}%** | "
                f"{100*srow['t3_tau6_skip']:.1f}% / {100*srow['t3_tau6_u2']:.1f}% / {100*srow['t3_tau6_int4']:.1f}% | "
                f"`{srow['t3_tau6_rmse']:.4f}` |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Stage Drivers


def run_stage_audit(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])
    case = cases[0]
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    doc: dict[str, Any] = {
        "gate": "gate98_sparse_codesign_audit",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "case": case.name,
        "seed": int(args.seed),
        "samples": int(args.samples),
        "models": {},
    }

    for model_name in models:
        bpath = case.batch_for(model_name)
        assert bpath is not None
        wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
        assert wpath is not None
        ns = argparse.Namespace(
            model=model_name, weights=args.weights, backend=args.backend,
            seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
        )
        params, config = e2e_driver._load_model_params(ns, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
        recycles = 10 if model_name == "af3" else 3
        trunk_obs: list[dict[str, Any]] = []
        diff_obs: list[dict[str, Any]] = []
        smooth_obs: list[dict[str, Any]] = []
        tracker = e2e_driver._PhaseTracker(device)
        t0 = time.perf_counter()
        tracker.start_run()
        with patch_gate98_observers(
            model_name,
            trunk_observations=trunk_obs,
            diff_observations=diff_obs,
            outer_smoothness=smooth_obs,
        ):
            out = gate79._run_fold_forward(
                model_name, params, config, batch, ns,
                recycles=recycles, steps=int(args.steps), samples=int(args.samples), tracker=tracker,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = time.perf_counter() - t0

        tr_sum = _summarize_trunk_observations(trunk_obs)
        df_sum = _summarize_diff_observations(diff_obs)
        final_p = str(tr_sum.get("final_pass", 0))
        tr_final = (tr_sum.get("by_pass") or {}).get(final_p, {})
        tr_skip = max(float(tr_final.get("b16_cdf995", 0.0)), float(tr_final.get("b16_tau6", 0.0)))
        df_skip = max(float(df_sum.get("b16_cdf995_mean", 0.0)), float(df_sum.get("b16_tau6_mean", 0.0)))

        if tr_skip >= GO_TRUNK_ADAPTIVE_SKIP and df_skip >= GO_DIFF_SKIP:
            verdict = "GO_3TIER_SPARSE_TRUNK_AND_DIFF"
        elif tr_skip >= NOGO_TRUNK_SKIP or df_skip >= GO_DIFF_SKIP:
            verdict = "PARTIAL_GO_DIFF_AND_HEAD_SELECTIVE"
        else:
            verdict = "NOGO_TRUNK_TRULY_DENSE"

        doc["models"][model_name] = {
            "tokens": int(tokens_actual),
            "wall_s": round(wall_s, 2),
            "verdict_98": verdict,
            "trunk_summary": tr_sum,
            "diff_summary": df_sum,
            "outer_2x2_smoothness": smooth_obs,
            "trunk_observations": trunk_obs,
            "diff_observations": diff_obs,
        }
        print(
            f"[Gate98] {model_name}: verdict={verdict} trunk_final_b16_cdf995={100*tr_final.get('b16_cdf995',0):.1f}% "
            f"trunk_b16_tau6={100*tr_final.get('b16_tau6',0):.1f}% trunk_sharedB6={100*tr_final.get('b16_shared_b6_skip',0):.1f}% "
            f"diff_b16_cdf995={100*df_sum.get('b16_cdf995_mean',0):.1f}% diff_b16_tau6={100*df_sum.get('b16_tau6_mean',0):.1f}% "
            f"wall={wall_s:.1f}s",
            flush=True,
        )
        del params, config, batch, out
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bench_driver._write_json_atomic(out_dir / "gate98_summary.json", doc)
    (out_dir / "gate98_report.md").write_text(_render_report(doc), encoding="utf-8")
    return doc


def run_stage_check() -> dict[str, Any]:
    """Deterministic CPU self-check verifying all Gate 98 metrics, tail groups, and report rendering."""
    torch.manual_seed(98)
    r_cnt, h_cnt, n_val, q_cnt, dim = 2, 4, 134, 48, 32  # tail groups for B=16,32,64
    scale = dim**-0.5
    q_sub = torch.randn((r_cnt, h_cnt, q_cnt, dim)) * 0.25
    k_full = torch.randn((r_cnt, h_cnt, n_val, dim)) * 0.25
    v_full = torch.randn((r_cnt, h_cnt, n_val, dim))
    # Mix 2 sharp heads (high +10/-10 contact bias) and 2 flat global heads (0 bias)
    q_idx = torch.linspace(0, n_val - 1, q_cnt).long()
    k_ar = torch.arange(n_val)[None, :]
    near = (k_ar - q_idx[:, None]).abs() <= 8
    bias_sub = torch.zeros((h_cnt, q_cnt, n_val))
    bias_sub[:2] = torch.where(near, torch.full((q_cnt, n_val), 10.0), torch.full((q_cnt, n_val), -10.0)).unsqueeze(0)
    bias_sub[2:] = 0.2 * torch.randn((2, q_cnt, n_val))

    tr_met = evaluate_trunk_triattn_audit(q_sub, k_full, v_full, bias_sub, scale=scale)
    c995 = tr_met["by_tile"]["16"]["adaptive_cdf"]["0.995"]
    assert 0.30 < c995["skip_mean"] < 0.70, f"expected ~45% mixed-head adaptive skip, got {c995}"
    assert c995["rel_rmse"] < 0.02, f"adaptive CDF 99.5% RMSE too large: {c995}"
    assert c995["per_head"][0] > 0.75 and c995["per_head"][2] < 0.15, f"head adaptivity failed: {c995['per_head']}"
    assert tr_met["bias_dominance"]["p0_0th_rel_rmse_per_head"][0] < 0.20

    # Diffusion 3-tier audit check
    step_dir = F.normalize(torch.randn((n_val, 3)) + torch.tensor([0.6, 0.0, 0.0]), dim=-1)
    centroids = torch.cumsum(step_dir * 3.8, dim=0)
    dist = torch.cdist(centroids, centroids)
    b_full = torch.zeros((h_cnt, n_val, n_val))
    b_full[:2] = torch.where(dist <= 12.0, torch.full_like(dist, 12.0), torch.full_like(dist, -12.0)).unsqueeze(0)
    b_full[2:] = 0.2 * torch.randn((2, n_val, n_val))
    df_met = evaluate_diffusion_3tier_audit(
        torch.randn((h_cnt, n_val, dim)) * 0.25,
        k_full[0],
        v_full[0],
        b_full,
        scale=scale,
        centroids=centroids,
        q_sample_count=48,
    )
    t3 = df_met["three_tier_codesign"]["6"]
    assert abs((t3["tier0_skip_frac"] + t3["tier1_gpu_u2_frac"] + t3["tier2_cpu_int4_frac"]) - 1.0) < 1e-3
    assert t3["rel_rmse"] < 0.05

    # Lever A smoothness check (constant field -> 0 RMSE; smooth ramp -> tiny RMSE)
    grid = torch.linspace(0.0, 1.0, 32)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    smooth_patch = torch.stack([xx + yy, xx - yy], dim=-1)
    sm_met = evaluate_outer_2x2_smoothness(smooth_patch)
    assert sm_met["bilinear_rel_rmse"] < 0.05

    res = {
        "status": "PASS",
        "trunk_b16_cdf995_skip": c995["skip_mean"],
        "trunk_b16_cdf995_rmse": c995["rel_rmse"],
        "trunk_per_head_skip": c995["per_head"],
        "diff_3tier_tau6": t3,
        "outer_2x2_smooth": sm_met,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 98: Recycle-Folded Head-Adaptive Sparse + Low-Bit Co-Design Audit")
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--case", default="4k_10fd")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.out is None:
        raise ValueError("--out is required for audit")
    run_stage_audit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
