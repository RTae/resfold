"""Gate 97: Executable Split-Precision Falsification Probe (97A Diffusion L_max + 97B Trunk Z_hi).

Standalone Level-2 / Level-3 diagnostic strictly outside ``src/`` testing the two halves of
Executable Split-Precision (zero NVFP4, zero lossy token averaging) on AlphaFold 3 and Boltz-2:

  1. ``--stage probe_97a`` (97A — Certified Pre-QK^T Skipping from Peak-Anchored UINT2 L_max):
     Runs an unmodified BF16 fold (optionally saving the exact paired ``ctrl_bf16`` structures for
     97B in the same pass) with read-only observers on Diffusion ``TokenAttn`` (all 24 blocks /
     384 heads across high/mid/low noise steps) and Trunk ``TriAttn`` (pass 0 sampled blocks).
     Measures exact pre-QK^T certified skip rates using ResFold's GPU-resident ``1x32`` ``L_max``:
       - Centered sphere bound: ``U_sphere(i, g) = (q_i . mu_g + ||q_i|| r_g) * scale + L_max(i, g)``
       - Quest min-max box bound: ``U_box(i, g) = sum_c max(q_ic k_max_gc, q_ic k_min_gc) * scale + L_max``
       - Combined certified bound ``U_min = min(U_sphere, U_box)`` in both sequence order and
         3D-voxel Morton order, under both oracle ``m_i`` and single-pass contact-first ``m_i_contact``,
       - ``BLASST`` post-QK^T exact skip ceiling ``m_exact(i, g) < m_i - tau``,
       - Three-tier split breakdown (Tier 1 Certified Skip / Tier 2 ``L_hi``-only Skim /
         Tier 3 ``L_hi + L_lo`` Peak Fusion) with verified FP32 output RMSE and zero-violation audit.

  2. ``--stage fold_97b`` / ``worker_97b`` & ``--stage score_97b`` (97B — Asymmetric Z_hi Read /
     Lossless (Z_hi + Z_lo) Write-Back, Zero NVFP4):
     Evaluates shipping ``mxfp8_i4lo`` (GPU MXFP8 ``Z_hi`` + host INT4 ``Z_lo``) with GPU-only
     ``Z_hi`` forward reads (zero ``Z_lo`` H2D on forward reads) and exact compensated write-back:
       - ``r8_mxfp8_read_bf16_op``: GPU MXFP8 ``Z_hi`` forward reads, exact write-back, BF16 ops.
       - ``r8_mxfp8_read_fp8_all``: GPU MXFP8 ``Z_hi`` forward reads, all 5 Pairformer sublayers
         in hardware-exact FP8 E4M3 (TriMul + TriAttn + PairTransition, zero NVFP4), exact write-back.
     Also logs per-recycle ``||Z_hi^(r) - Z_hi^(r-1)||_F / ||Z_hi^(r)||_F`` across trunk recycles.
     Scores against paired ``ctrl_bf16`` via BioIR / USalign / CCP4 MonLib / DockQ v2.

Emulates compute precision numerically for Level-2 / Level-3 falsification only (no Level-4 wall-time
or VRAM deployment claims).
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
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import PACKED_BIAS_GROUP  # noqa: E402
from src.kernels.primitives import layer_norm  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationStages  # noqa: E402
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "probe_97a", "fold_97b", "worker_97b", "score_97b")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
GROUP_SIZE: int = int(PACKED_BIAS_GROUP)  # 32
FP8_E4M3_MAX: float = 448.0
DEFAULT_TAUS: tuple[float, ...] = (8.0, 10.0, 12.0, 14.0)
DEFAULT_EPS_LO: tuple[float, ...] = (1e-3, 1e-4)
DEFAULT_DIFF_STEPS: tuple[int, ...] = (10, 120, 160, 185)  # high (>16A), mid (~16A), 2A edge, low (<2A)
DEFAULT_VOXEL_ANGSTROM: float = 6.0
CONTACT_RADIUS_ANGSTROM: float = 12.0
LOCAL_BAND_KEYS: int = 32
PASS_97A_SKIP_MIN: float = 0.60  # GO if certified pre-QK^T skip >= 60% at tau=12
NOGO_97A_SKIP_MAX: float = 0.30  # NO-GO if < 30%


@dataclass(frozen=True)
class Gate97BArm:
    name: str
    state_mode: str  # "bf16" | "mxfp8_i4lo"
    fwd_read_hi_only: bool
    op_fp8: bool  # True -> FP8 E4M3 TriMul + TriAttn + PairTransition; False -> BF16 ops


GATE97B_ARMS: tuple[Gate97BArm, ...] = (
    Gate97BArm("ctrl_bf16", state_mode="bf16", fwd_read_hi_only=False, op_fp8=False),
    Gate97BArm("r8_mxfp8_read_bf16_op", state_mode="mxfp8_i4lo", fwd_read_hi_only=True, op_fp8=False),
    Gate97BArm("r8_mxfp8_read_fp8_all", state_mode="mxfp8_i4lo", fwd_read_hi_only=True, op_fp8=True),
)
GATE97B_ARM_MAP: dict[str, Gate97BArm] = {a.name: a for a in GATE97B_ARMS}


# ------------------------------------------------------------------ 97A: Certified Pre-QK^T Upper Bounds


@torch.no_grad()
def compute_3d_voxel_permutation(centroids: torch.Tensor, voxel_angstrom: float = DEFAULT_VOXEL_ANGSTROM) -> torch.Tensor:
    """Return a 3D Morton (Z-order) token permutation placing spatially nearby tokens in contiguous groups."""
    n = int(centroids.shape[0])
    if n <= 1:
        return torch.arange(n, device=centroids.device, dtype=torch.long)
    c = centroids.float()
    c_min = c.min(dim=0).values
    grid = torch.floor((c - c_min) / max(float(voxel_angstrom), 1e-3)).to(torch.int64).clamp(0, 1023)
    # 30-bit Morton code interleaving 10 bits of (x, y, z)
    x, y, z = grid[:, 0], grid[:, 1], grid[:, 2]

    def _split3(v: torch.Tensor) -> torch.Tensor:
        v = v & 0x3FF
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    code = _split3(x) | (_split3(y) << 1) | (_split3(z) << 2)
    return torch.argsort(code, stable=True)


@torch.no_grad()
def _group_stats_certified(
    q_sub: torch.Tensor,  # [H, Q, D] float32
    k_full: torch.Tensor,  # [H, N, D] float32
    bias_sub: torch.Tensor,  # [H, Q, N] float32
    *,
    scale: float,
    group_size: int = GROUP_SIZE,
) -> dict[str, torch.Tensor]:
    """Compute exact pre-QK^T certified upper bounds (Sphere + Quest Box) and exact UINT2 L_max / delta."""
    h_cnt, q_cnt, dim = q_sub.shape
    n_k = int(k_full.shape[1])
    g = int(group_size)
    n_grp = (n_k + g - 1) // g
    pad = n_grp * g - n_k

    # Pad K with replicated last valid key of the tail group so mu_g / r_g / min / max never see bogus 0s.
    if pad > 0:
        last_k = k_full[:, -1:, :].expand(h_cnt, pad, dim)
        k_pad = torch.cat([k_full, last_k], dim=1)
        last_b = bias_sub[:, :, -1:].expand(h_cnt, q_cnt, pad)
        b_pad = torch.cat([bias_sub, last_b], dim=-1)
    else:
        k_pad = k_full
        b_pad = bias_sub

    k_g = k_pad.view(h_cnt, n_grp, g, dim)
    b_g = b_pad.view(h_cnt, q_cnt, n_grp, g)

    # Exact Peak-Anchored UINT2 1x32 header metadata: L_max (0.00000 peak err), L_min, step delta = (L_max - L_min)/3.
    l_max = b_g.max(dim=-1).values  # [H, Q, G]
    l_min = b_g.min(dim=-1).values  # [H, Q, G]
    delta = (l_max - l_min) / 3.0  # [H, Q, G]
    # Exact Peak-Anchored UINT2 dequantized bias (matches src.kernels.packed_bias_attention)
    safe_delta = delta.clamp_min(1e-8).unsqueeze(-1)
    q_code = torch.round((l_max.unsqueeze(-1) - b_g) / safe_delta).clamp(0.0, 3.0)
    b_u2 = (l_max.unsqueeze(-1) - q_code * delta.unsqueeze(-1)).reshape(h_cnt, q_cnt, n_grp * g)[..., :n_k]

    # Bound 1: Centered bounding sphere (Cauchy-Schwarz) -> O(N d) per step
    mu_g = k_g.mean(dim=2)  # [H, G, D]
    r_g = torch.linalg.vector_norm(k_g - mu_g.unsqueeze(2), dim=-1).max(dim=-1).values  # [H, G]
    q_norm = torch.linalg.vector_norm(q_sub, dim=-1)  # [H, Q]
    qk_sphere = (torch.einsum("hqd,hgd->hqg", q_sub, mu_g) + q_norm.unsqueeze(-1) * r_g.unsqueeze(1)) * scale
    u_sphere = qk_sphere + l_max

    # Bound 2: Quest coordinate-wise min-max box -> O(N d) per step
    k_min = k_g.min(dim=2).values  # [H, G, D]
    k_max = k_g.max(dim=2).values  # [H, G, D]
    q_pos = q_sub.clamp_min(0.0)
    q_neg = q_sub.clamp_max(0.0)
    qk_box = (
        torch.einsum("hqd,hgd->hqg", q_pos, k_max) + torch.einsum("hqd,hgd->hqg", q_neg, k_min)
    ) * scale
    u_box = qk_box + l_max

    u_min = torch.minimum(u_sphere, u_box)
    return {
        "l_max": l_max,
        "l_min": l_min,
        "delta": delta,
        "b_u2": b_u2,
        "qk_sphere": qk_sphere,
        "qk_box": qk_box,
        "u_sphere": u_sphere,
        "u_box": u_box,
        "u_min": u_min,
    }


@torch.no_grad()
def evaluate_certified_pruning_fp32(
    q: torch.Tensor,  # [H, N, D] or [H, Q, D] when q_indices is given
    k: torch.Tensor,  # [H, N, D]
    v: torch.Tensor,  # [H, N, D]
    bias: torch.Tensor,  # [H, N, N] or [H, Q, N] when q_indices is given
    *,
    scale: float,
    centroids: torch.Tensor | None = None,  # [N, 3]
    q_sample_count: int = 256,
    q_indices: torch.Tensor | None = None,
    group_size: int = GROUP_SIZE,
    taus: Sequence[float] = DEFAULT_TAUS,
    eps_lo_list: Sequence[float] = DEFAULT_EPS_LO,
) -> dict[str, Any]:
    """Evaluate exact certified pre-QK^T bounds, BLASST ceiling, and 3-tier accuracy on one attention block."""
    h_cnt = int(q.shape[0])
    n_val = int(k.shape[1])
    if q_indices is not None:
        q_idx = q_indices.to(device=q.device, dtype=torch.long)
        q_cnt = int(q_idx.numel())
        qf = q.float()  # [H, Q, D]
        bf = bias.float()  # [H, Q, N]
    else:
        q_cnt = min(int(q_sample_count), n_val)
        q_idx = torch.linspace(0, n_val - 1, q_cnt, device=q.device).long()
        qf = q[:, q_idx, :].float()  # [H, Q, D]
        bf = bias[:, q_idx, :].float()  # [H, Q, N]

    kf = k.float()  # [H, N, D]
    vf = v.float()  # [H, N, D]

    # Exact FP32 reference logits & attention output
    qk_exact = torch.einsum("hqd,hkd->hqk", qf, kf) * scale  # [H, Q, N]
    s_exact = qk_exact + bf
    m_oracle = s_exact.max(dim=-1).values  # [H, Q]
    p_ref = torch.softmax(s_exact - m_oracle.unsqueeze(-1), dim=-1)
    o_ref = torch.einsum("hqk,hkd->hqd", p_ref, vf)
    o_ref_norm = float(torch.linalg.vector_norm(o_ref).item())

    # Realistic single-pass contact-first running max (VFA-style: <=12A 3D contacts + |k-q|<=32 local band first)
    k_ar = torch.arange(n_val, device=q.device)[None, :]
    local_mask = (k_ar - q_idx[:, None]).abs() <= LOCAL_BAND_KEYS  # [Q, N]
    if centroids is not None and centroids.shape[0] == n_val:
        c_f = centroids.float()
        dist = torch.cdist(c_f[q_idx], c_f)  # [Q, N]
        contact_mask = local_mask | (dist <= CONTACT_RADIUS_ANGSTROM)
    else:
        contact_mask = local_mask
    s_contact = s_exact.masked_fill(~contact_mask.unsqueeze(0), float("-inf"))
    m_contact = s_contact.max(dim=-1).values  # [H, Q]
    m_contact_gap = float((m_oracle - m_contact).clamp_min(0.0).median().item())

    # Exact group maxima for BLASST post-QK^T ceiling and bound soundness audit
    g = int(group_size)
    n_grp = (n_val + g - 1) // g
    pad = n_grp * g - n_val

    def _pad_neg_inf(t: torch.Tensor) -> torch.Tensor:
        return F.pad(t, (0, pad), value=float("-inf")) if pad > 0 else t

    m_exact_seq = _pad_neg_inf(s_exact).view(h_cnt, q_cnt, n_grp, g).max(dim=-1).values
    qk_max_seq = _pad_neg_inf(qk_exact).view(h_cnt, q_cnt, n_grp, g).max(dim=-1).values

    st_seq = _group_stats_certified(qf, kf, bf, scale=scale, group_size=g)
    # Soundness check: U >= m_exact MUST hold everywhere (max violation <= ~1e-4 FP32 rounding)
    viol_sphere = float((m_exact_seq - st_seq["u_sphere"]).max().item())
    viol_box = float((m_exact_seq - st_seq["u_box"]).max().item())
    viol_min = float((m_exact_seq - st_seq["u_min"]).max().item())

    # Slack anatomy: U_QK slack vs L_max dynamic range (explains why bounds succeed or loosen)
    qk_sphere_slack = float((st_seq["qk_sphere"] - qk_max_seq).median().item())
    qk_box_slack = float((st_seq["qk_box"] - qk_max_seq).median().item())
    l_row_max = bf.max(dim=-1, keepdim=True).values
    l_spread_med = float((l_row_max - st_seq["l_max"]).median().item())
    l_spread_p75 = float(torch.quantile((l_row_max - st_seq["l_max"]).reshape(-1), 0.75).item())

    # Optional 3D-voxel Morton-sorted grouping
    st_3d: dict[str, torch.Tensor] | None = None
    m_exact_3d: torch.Tensor | None = None
    viol_3d: float | None = None
    qk_sphere_slack_3d: float | None = None
    l_spread_med_3d: float | None = None
    if centroids is not None and centroids.shape[0] == n_val:
        perm = compute_3d_voxel_permutation(centroids)
        kf_3d = kf[:, perm, :]
        bf_3d = bf[:, :, perm]
        s_3d = s_exact[:, :, perm]
        qk_3d = qk_exact[:, :, perm]
        m_exact_3d = _pad_neg_inf(s_3d).view(h_cnt, q_cnt, n_grp, g).max(dim=-1).values
        qk_max_3d = _pad_neg_inf(qk_3d).view(h_cnt, q_cnt, n_grp, g).max(dim=-1).values
        st_3d = _group_stats_certified(qf, kf_3d, bf_3d, scale=scale, group_size=g)
        viol_3d = float((m_exact_3d - st_3d["u_min"]).max().item())
        qk_sphere_slack_3d = float((st_3d["qk_sphere"] - qk_max_3d).median().item())
        l_spread_med_3d = float((l_row_max - st_3d["l_max"]).median().item())

    skip_by_tau: dict[str, dict[str, Any]] = {}
    for tau in taus:
        tk = f"{float(tau):.0f}"
        thr_ora = (m_oracle - float(tau)).unsqueeze(-1)
        thr_con = (m_contact - float(tau)).unsqueeze(-1)
        entry: dict[str, Any] = {
            "blasst_post_qk": float((m_exact_seq < thr_ora).float().mean().item()),
            "blasst_post_qk_contact_m": float((m_exact_seq < thr_con).float().mean().item()),
            "pre_qk_sphere": float((st_seq["u_sphere"] < thr_ora).float().mean().item()),
            "pre_qk_box": float((st_seq["u_box"] < thr_ora).float().mean().item()),
            "pre_qk_min": float((st_seq["u_min"] < thr_ora).float().mean().item()),
            "pre_qk_min_contact_m": float((st_seq["u_min"] < thr_con).float().mean().item()),
        }
        if st_3d is not None and m_exact_3d is not None:
            entry["blasst_post_qk_3d"] = float((m_exact_3d < thr_ora).float().mean().item())
            entry["pre_qk_sphere_3d"] = float((st_3d["u_sphere"] < thr_ora).float().mean().item())
            entry["pre_qk_box_3d"] = float((st_3d["u_box"] < thr_ora).float().mean().item())
            entry["pre_qk_min_3d"] = float((st_3d["u_min"] < thr_ora).float().mean().item())
            entry["pre_qk_min_3d_contact_m"] = float((st_3d["u_min"] < thr_con).float().mean().item())

        # Verified FP32 output accuracy when skipping certified U_min < m_contact - tau (exact kept tiles)
        if abs(float(tau) - 10.0) < 1e-6 or abs(float(tau) - 12.0) < 1e-6:
            skip_g = st_seq["u_min"] < thr_con  # [H, Q, G]
            # Never skip all groups in a row (guaranteed false because m_contact <= m_oracle <= max(u_min))
            skip_k = skip_g.unsqueeze(-1).expand(h_cnt, q_cnt, n_grp, g).reshape(h_cnt, q_cnt, n_grp * g)[..., :n_val]
            s_pruned = s_exact.masked_fill(skip_k, float("-inf"))
            p_pruned = torch.softmax(s_pruned - s_pruned.max(dim=-1, keepdim=True).values, dim=-1)
            o_pruned = torch.einsum("hqk,hkd->hqd", p_pruned, vf)
            err_norm = float(torch.linalg.vector_norm(o_pruned - o_ref).item())
            entry["verified_rel_rmse"] = err_norm / max(o_ref_norm, 1e-12)
            entry["verified_cos"] = float(
                F.cosine_similarity(o_pruned.reshape(-1), o_ref.reshape(-1), dim=0).item()
            )
            # Also verify BLASST post-QK^T skip accuracy at the same tau
            skip_bg = m_exact_seq < thr_con
            skip_bk = skip_bg.unsqueeze(-1).expand(h_cnt, q_cnt, n_grp, g).reshape(h_cnt, q_cnt, n_grp * g)[..., :n_val]
            s_bp = s_exact.masked_fill(skip_bk, float("-inf"))
            p_bp = torch.softmax(s_bp - s_bp.max(dim=-1, keepdim=True).values, dim=-1)
            o_bp = torch.einsum("hqk,hkd->hqd", p_bp, vf)
            entry["blasst_verified_rel_rmse"] = float(torch.linalg.vector_norm(o_bp - o_ref).item()) / max(
                o_ref_norm, 1e-12
            )

        skip_by_tau[tk] = entry

    # Three-tier split-precision audit at tau=12 (Tier 1 Skip / Tier 2 L_hi Skim / Tier 3 L_hi+L_lo Refine)
    three_tier: dict[str, dict[str, Any]] = {}
    thr12 = (m_contact - 12.0).unsqueeze(-1)
    t1_skip_g = st_seq["u_min"] < thr12  # [H, Q, G]
    # Upper bound on group softmax weight perturbation from UINT2 step (delta / 2)
    pert_ub = g * torch.exp((st_seq["u_min"] - m_contact.unsqueeze(-1)).clamp_max(0.0)) * (st_seq["delta"] * 0.5)
    for eps_lo in eps_lo_list:
        ek = f"{float(eps_lo):.0e}"
        t2_skim_g = (~t1_skip_g) & (pert_ub < float(eps_lo))
        t3_refine_g = (~t1_skip_g) & (~t2_skim_g)
        t1_k = t1_skip_g.unsqueeze(-1).expand(h_cnt, q_cnt, n_grp, g).reshape(h_cnt, q_cnt, n_grp * g)[..., :n_val]
        t2_k = t2_skim_g.unsqueeze(-1).expand(h_cnt, q_cnt, n_grp, g).reshape(h_cnt, q_cnt, n_grp * g)[..., :n_val]
        # Tier 3 uses exact L (L_hi + L_lo), Tier 2 uses UINT2 L_hi alone, Tier 1 is skipped (-inf)
        b_3tier = torch.where(t2_k, st_seq["b_u2"], bf)
        s_3tier = (qk_exact + b_3tier).masked_fill(t1_k, float("-inf"))
        p_3tier = torch.softmax(s_3tier - s_3tier.max(dim=-1, keepdim=True).values, dim=-1)
        o_3tier = torch.einsum("hqk,hkd->hqd", p_3tier, vf)
        three_tier[ek] = {
            "tier1_skip_frac": float(t1_skip_g.float().mean().item()),
            "tier2_lhi_skim_frac": float(t2_skim_g.float().mean().item()),
            "tier3_lo_refine_frac": float(t3_refine_g.float().mean().item()),
            "verified_rel_rmse": float(torch.linalg.vector_norm(o_3tier - o_ref).item()) / max(o_ref_norm, 1e-12),
            "verified_cos": float(F.cosine_similarity(o_3tier.reshape(-1), o_ref.reshape(-1), dim=0).item()),
        }

    # Per-head skip distribution at tau=12 (shows head skew across 384 heads!)
    thr12_ora = (m_oracle - 12.0).unsqueeze(-1)
    per_head_pre = (st_seq["u_min"] < thr12_ora).float().mean(dim=(1, 2)).cpu().tolist()
    per_head_blasst = (m_exact_seq < thr12_ora).float().mean(dim=(1, 2)).cpu().tolist()
    per_head_pre_3d = (
        (st_3d["u_min"] < thr12_ora).float().mean(dim=(1, 2)).cpu().tolist() if st_3d is not None else None
    )

    return {
        "n_valid": int(n_val),
        "n_heads": int(h_cnt),
        "q_sampled": int(q_cnt),
        "group_size": int(g),
        "contact_frac": float(contact_mask.float().mean().item()),
        "m_contact_gap_med": m_contact_gap,
        "max_bound_violation": {
            "sphere": viol_sphere,
            "box": viol_box,
            "min": viol_min,
            "min_3d": viol_3d,
        },
        "slack_anatomy": {
            "qk_sphere_slack_med": qk_sphere_slack,
            "qk_box_slack_med": qk_box_slack,
            "l_spread_med": l_spread_med,
            "l_spread_p75": l_spread_p75,
            "qk_sphere_slack_3d_med": qk_sphere_slack_3d,
            "l_spread_3d_med": l_spread_med_3d,
        },
        "skip_by_tau": skip_by_tau,
        "three_tier_tau12": three_tier,
        "per_head_tau12": {
            "pre_qk_min": [round(float(x), 4) for x in per_head_pre],
            "pre_qk_min_3d": None if per_head_pre_3d is None else [round(float(x), 4) for x in per_head_pre_3d],
            "blasst_post_qk": [round(float(x), 4) for x in per_head_blasst],
        },
    }


# ------------------------------------------------------------------ 97B: Hardware-Exact FP8 E4M3 Trunk Ops


@torch.no_grad()
def quant_fp8_e4m3_block(x: torch.Tensor, *, group_size: int = 32) -> torch.Tensor:
    """Hardware-exact per-block FP8 E4M3 (``torch.float8_e4m3fn``) fake quantization along last axis."""
    if x.numel() == 0:
        return x.clone()
    orig_shape = x.shape
    k = int(orig_shape[-1])
    g = min(int(group_size), max(1, k))
    pad = (g - (k % g)) % g
    xf = x.float()
    if pad > 0:
        xf = F.pad(xf, (0, pad), value=0.0)
    xg = xf.reshape(-1, g)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / FP8_E4M3_MAX).clamp_min(1e-12)
    q = (xg / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() * scale
    q = torch.where(amax == 0.0, torch.zeros_like(q), q)
    out = q.reshape(*orig_shape[:-1], k + pad)[..., :k]
    return out.to(x.dtype)


@torch.no_grad()
def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, *, group_size: int = 32) -> torch.Tensor:
    """FP8 E4M3 (1x32 along K) matrix multiply with FP32 accumulation -> input dtype."""
    xq = quant_fp8_e4m3_block(x, group_size=group_size).float()
    # weight is [K, N]; quantize along K (dim=0) -> transpose to [N, K], quantize last dim, transpose back
    wq = quant_fp8_e4m3_block(weight.transpose(0, 1).contiguous(), group_size=group_size).transpose(0, 1).float()
    return torch.matmul(xq, wq).to(x.dtype)


@torch.no_grad()
def fp8_triangle_multiplication_delta(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    outgoing: bool,
    band_rows: int | None,
    contraction: str,
    backend: str,
    fast_variance: bool,
    c_chunk: int = 32,
) -> torch.Tensor:
    """FP8 E4M3 ``TriangleMultiplication`` delta (both operands along ``k`` and linear GEMMs in FP8 E4M3)."""
    n, _, c = act.shape
    mask_t = pair_mask.to(act.dtype)
    band = n if band_rows is None else min(int(band_rows), n)
    axis_k = 2 if outgoing else 1

    def _quant_k_inplace(op: torch.Tensor) -> None:
        view = op if axis_k == 2 else op.transpose(1, 2)  # [C, Outer, K]
        for c0 in range(0, c, c_chunk):
            c1 = min(c0 + c_chunk, c)
            q_sub = quant_fp8_e4m3_block(view[c0:c1].contiguous(), group_size=32)
            view[c0:c1].copy_(q_sub)
            del q_sub

    if backend == "torch" or not act.is_cuda:
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        gate_w = w.w_gate.reshape(c, 2 * c)
        proj_w = w.w_projection.reshape(c, 2 * c)
        p = (torch.sigmoid(_fp8_linear(x, gate_w)) * _fp8_linear(x, proj_w)).permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a_full = p[:, 0].contiguous()
        b_full = p[:, 1].contiguous()
        _quant_k_inplace(a_full)
        _quant_k_inplace(b_full)
        out = torch.einsum("cik,cjk->cij" if outgoing else "ckj,cki->cij", a_full.float(), b_full.float()).to(act.dtype)
        out = layer_norm(out.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        return _fp8_linear(out, w.w_output) * torch.sigmoid(_fp8_linear(x, w.w_gating))

    # Use cuBLAS bmm so arbitrary non-multiple-of-8 token lengths (e.g. Boltz-2 4k_10fd N=3802) never hit CuTe pad rules.
    stages = TriangleMultiplicationStages(w, act, contraction="cublas", fast_variance=fast_variance, backend=backend)
    # Quantize gate/projection weights along K (dim=0) in 1x32 FP8 E4M3 blocks for full-sublayer FP8 fidelity.
    stages.glu_a.copy_(quant_fp8_e4m3_block(stages.glu_a.movedim(0, -1).contiguous(), group_size=32).movedim(-1, 0))
    stages.glu_b.copy_(quant_fp8_e4m3_block(stages.glu_b.movedim(0, -1).contiguous(), group_size=32).movedim(-1, 0))
    b = stages.new_operand(n, act.device)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share
    _quant_k_inplace(b)

    out = torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0 : r0 + rb], out[r0 : r0 + rb], mask_t[r0 : r0 + rb]
        else:
            rows, dest, mask_rows = act[:, r0 : r0 + rb], out[:, r0 : r0 + rb], mask_t[:, r0 : r0 + rb]
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        _quant_k_inplace(a)
        cij = stages.bmm(a, b.transpose(1, 2)) if outgoing else stages.bmm(b.transpose(1, 2), a)
        del a
        out_ln = layer_norm(cij.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        del cij
        x_rows = layer_norm(rows, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        upd = _fp8_linear(out_ln, w.w_output) * torch.sigmoid(_fp8_linear(x_rows, w.w_gating))
        dest.copy_(upd)
        del out_ln, x_rows, upd
    del b
    return out


@torch.no_grad()
def fp8_pair_transition_delta(
    act: torch.Tensor,
    w: Any,
    *,
    fast_variance: bool,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """FP8 E4M3 SwiGLU ``PairTransition`` delta (1x32 block E4M3 activations & weights, FP32 SwiGLU)."""
    n = int(act.shape[0])
    out = torch.empty_like(act)
    w_gate = w.glu[:, 0, :].contiguous()
    w_proj = w.glu[:, 1, :].contiguous()
    w_out = w.output.contiguous()
    for r0 in range(0, n, max(1, int(chunk_rows))):
        r1 = min(r0 + int(chunk_rows), n)
        if w.norm_scale is not None:
            x = layer_norm(act[r0:r1], w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        else:
            x = act[r0:r1]
        g = F.silu(_fp8_linear(x, w_gate).float())
        p = _fp8_linear(x, w_proj).float()
        h = (g * p).to(act.dtype)
        out[r0:r1].copy_(_fp8_linear(h, w_out))
        del x, g, p, h
    return out


# ------------------------------------------------------------------ Patched Observers & 97B Trunk


@contextlib.contextmanager
def patch_gate97a_observers(
    model_name: str,
    *,
    diff_observations: list[dict[str, Any]],
    trunk_observations: list[dict[str, Any]],
    diff_steps: Sequence[int] = DEFAULT_DIFF_STEPS,
    samples_expected: int = 5,
    q_sample_count: int = 256,
):
    """Non-interfering read-only observer for Gate 97A (Diffusion all 384 heads + Trunk pass 0)."""
    target_steps = set(int(s) for s in diff_steps)
    state: dict[str, Any] = {
        "in_pf": False,
        "pf_pass": 0,
        "pf_blk": -1,
        "pf_targets": set(),
        "diff_call_idx": 0,
        "cur_step": -1,
        "cur_t_hat": 0.0,
        "cur_sample_slot": 0,
        "in_diff_transformer": False,
        "cur_diff_blk": 0,
        "cur_centroids": None,
        "prev_centroids": None,
        "cur_tok_valid": None,
        "prev_tok_valid": None,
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
        if p_idx != 0:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        state["in_pf"] = True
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
        if state["in_pf"] and int(state["pf_blk"]) in state["pf_targets"] and not transpose:
            t0 = time.perf_counter()
            res = gate93._extract_valid_triattn_qkvb(
                act,
                pair_mask,
                w,
                transpose=False,
                conventions=conventions,
                sample_rows=1,
                sample_queries=min(128, int(act.shape[0])),
            )
            if res is not None:
                q_sub, k_full, v_full, bias_sub, _km_r, _r_pos, q_pos, n_valid = res
                if int(n_valid) >= GROUP_SIZE:
                    met = evaluate_certified_pruning_fp32(
                        q_sub[0],
                        k_full[0],
                        v_full[0],
                        bias_sub,
                        scale=float(q_sub.shape[-1]) ** -0.5,
                        centroids=None,
                        q_indices=q_pos,
                    )
                    met["model"] = model_name
                    met["block_idx"] = int(state["pf_blk"])
                    met["direction"] = "start"
                    met["observer_s"] = round(time.perf_counter() - t0, 4)
                    trunk_observations.append(met)
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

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
            call_i = int(state["diff_call_idx"])
            state["diff_call_idx"] = call_i + 1
            batched = positions_noisy.ndim == 4
            s_exp = max(1, int(samples_expected))
            step_idx = call_i if batched else (call_i // s_exp)
            slot = 0 if batched else (call_i % s_exp)
            state["cur_step"] = step_idx
            state["cur_t_hat"] = gate92.extract_noise_level(noise_level)
            state["cur_sample_slot"] = slot
            if slot == 0 and step_idx in target_steps:
                if state["prev_centroids"] is not None:
                    state["cur_centroids"] = state["prev_centroids"]
                    state["cur_tok_valid"] = state["prev_tok_valid"]
                else:
                    c_n, tv_n = af3_diff._token_centroids_3d(
                        positions_noisy.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                    )
                    state["cur_centroids"], state["cur_tok_valid"] = c_n, tv_n
            else:
                state["cur_centroids"] = None
            denoised = orig_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)
            if slot == 0 and (step_idx + 1) in target_steps:
                c_d, tv_d = af3_diff._token_centroids_3d(
                    denoised.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                )
                state["prev_centroids"], state["prev_tok_valid"] = c_d, tv_d
            return denoised

        @torch.no_grad()
        def w_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs):
            prev_in = state["in_diff_transformer"]
            prev_blk = state["cur_diff_blk"]
            state["in_diff_transformer"] = True
            state["cur_diff_blk"] = 0
            try:
                return orig_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs)
            finally:
                state["in_diff_transformer"] = prev_in
                state["cur_diff_blk"] = prev_blk

        @torch.no_grad()
        def w_fsa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
            if state["in_diff_transformer"]:
                blk_idx = int(state["cur_diff_blk"])
                state["cur_diff_blk"] = blk_idx + 1
                step_idx = int(state["cur_step"])
                if state["cur_sample_slot"] == 0 and step_idx in target_steps:
                    t0 = time.perf_counter()
                    tokens, heads = int(q.shape[-3]), int(q.shape[-2])
                    to_bhtd = lambda t: t.reshape(-1, tokens, heads, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
                    qh, kh, vh = to_bhtd(q), to_bhtd(k), to_bhtd(v)
                    km_bt = (mask != 0).reshape(-1, tokens)
                    valid_idx = torch.nonzero(km_bt[0], as_tuple=False).squeeze(-1)
                    n_valid = int(valid_idx.numel())
                    if n_valid >= GROUP_SIZE:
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
                            # AF3 self_attention pre-scales q by head_dim**-0.5 -> scale=1.0
                            met = evaluate_certified_pruning_fp32(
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

        patches.extend([(af3_diff, "diffusion_head", w_af3_dh), (af3_diff, "diffusion_transformer", w_af3_dt), (attention_ops, "flash_self_attention", w_fsa)])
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
            prev_in = state["in_diff_transformer"]
            prev_blk = state["cur_diff_blk"]
            state["in_diff_transformer"] = True
            state["cur_diff_blk"] = 0
            try:
                return orig_tt(p, a, s, cond, mask, *args, **kwargs)
            finally:
                state["in_diff_transformer"] = prev_in
                state["cur_diff_blk"] = prev_blk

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
                    # Observe sample 0 cleanly (matches AF3 sample 0 observation)
                    q_hnd = (
                        boltz2_atom._linear(p, "proj_q", s[:1].detach(), bias=True)
                        .view(1, -1, num_heads, head_dim)
                        .permute(0, 2, 1, 3)[0]
                    )
                    k_hnd = (
                        boltz2_atom._linear(p, "proj_k", k_in[:1].detach())
                        .view(1, -1, num_heads, head_dim)
                        .permute(0, 2, 1, 3)[0]
                    )
                    v_hnd = (
                        boltz2_atom._linear(p, "proj_v", k_in[:1].detach())
                        .view(1, -1, num_heads, head_dim)
                        .permute(0, 2, 1, 3)[0]
                    )
                    bias_htt = bias[0].detach().permute(2, 0, 1).contiguous()
                    km_0 = (key_mask[0] != 0) if key_mask.ndim >= 2 else (key_mask != 0)
                    valid_idx = torch.nonzero(km_0, as_tuple=False).squeeze(-1)
                    n_valid = int(valid_idx.numel())
                    if n_valid >= GROUP_SIZE:
                        q_v = q_hnd[:, valid_idx, :]
                        k_v = k_hnd[:, valid_idx, :]
                        v_v = v_hnd[:, valid_idx, :]
                        b_v = bias_htt[:, valid_idx, :][:, :, valid_idx]
                        c_v = None
                        if state["cur_centroids"] is not None:
                            c_raw = state["cur_centroids"]
                            c_v = (c_raw[0] if c_raw.ndim == 3 else c_raw)[valid_idx]
                        met = evaluate_certified_pruning_fp32(
                            q_v, k_v, v_v, b_v,
                            scale=float(head_dim) ** -0.5,
                            centroids=c_v,
                            q_sample_count=q_sample_count,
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

        patches.extend([(boltz2_dm, "denoise", w_b2_denoise), (boltz2_dm, "token_transformer", w_b2_tt), (boltz2_atom, "attention_pair_bias", w_b2_apb)])

    with _patched_attrs(patches):
        yield state


@contextlib.contextmanager
def patch_gate97b_trunk(
    arm: Gate97BArm | str,
    *,
    counts: dict[str, int],
    recycle_z_hi_deltas: list[dict[str, Any]],
    chunk_rows: int = 256,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Monkeypatch ``src.stacks.gpu.pairformer_stack`` for Gate 97B (GPU MXFP8 Z_hi reads + lossless write-back)."""
    arm_obj = GATE97B_ARM_MAP[arm] if isinstance(arm, str) else arm
    orig_pf_stack = trunk_gpu.pairformer_stack
    prev_z_hi_snap: dict[str, torch.Tensor | None] = {"z": None}
    pass_counter = {"idx": 0}

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks, pair, single, pair_mask, seq_mask, *, policy: FastPolicy, conventions, inplace: bool = False, extra_logit_bias=None
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        if arm_obj.state_mode == "bf16":
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_buf = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        )
        eff_backend = policy.backend if pair_buf.is_cuda else "torch"
        ta_conv = conventions.triangle_attention()

        mgr = gate83._ResidualPairStateManager(
            pair_buf, pair_mask,
            fmt=arm_obj.state_mode,
            fwd_read_hi_only=arm_obj.fwd_read_hi_only,
            backend=eff_backend,
            chunk_rows=chunk_rows,
        )
        counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1

        try:
            for w in blocks:
                # 1. TriMulOut
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_hi_only_reads"] = counts.get("fwd_hi_only_reads", 0) + 1
                if arm_obj.op_fp8:
                    delta = fp8_triangle_multiplication_delta(
                        pair_buf, pair_mask, w.pair.triangle_multiplication_outgoing,
                        outgoing=True, band_rows=policy.trimul_band_rows,
                        contraction=policy.trimul_contraction, backend=eff_backend,
                        fast_variance=conventions.triangle_multiplication_fast_variance,
                    )
                    counts["trimul_fp8_calls"] = counts.get("trimul_fp8_calls", 0) + 1
                else:
                    delta = gate83._bf16_trimul_delta(
                        pair_buf, pair_mask, w.pair.triangle_multiplication_outgoing,
                        outgoing=True, policy=policy, conventions=conventions,
                    )
                    counts["trimul_bf16_calls"] = counts.get("trimul_bf16_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                del delta

                # 2. TriMulIn
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_hi_only_reads"] = counts.get("fwd_hi_only_reads", 0) + 1
                if arm_obj.op_fp8:
                    delta = fp8_triangle_multiplication_delta(
                        pair_buf, pair_mask, w.pair.triangle_multiplication_incoming,
                        outgoing=False, band_rows=policy.trimul_band_rows,
                        contraction=policy.trimul_contraction, backend=eff_backend,
                        fast_variance=conventions.triangle_multiplication_fast_variance,
                    )
                    counts["trimul_fp8_calls"] = counts.get("trimul_fp8_calls", 0) + 1
                else:
                    delta = gate83._bf16_trimul_delta(
                        pair_buf, pair_mask, w.pair.triangle_multiplication_incoming,
                        outgoing=False, policy=policy, conventions=conventions,
                    )
                    counts["trimul_bf16_calls"] = counts.get("trimul_bf16_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                del delta

                # 3. TriAttnStart
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_hi_only_reads"] = counts.get("fwd_hi_only_reads", 0) + 1
                if arm_obj.op_fp8:
                    delta = gate79.fp8_qkvp_triangle_attention(
                        pair_buf, pair_mask, w.pair.triangle_attention_starting,
                        transpose=False, band_rows=policy.band_rows, backend=eff_backend, residual=False, **ta_conv,
                    )
                    counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                else:
                    tmp = pair_buf.clone()
                    trunk_gpu.triangle_attention(
                        w.pair.triangle_attention_starting, tmp, pair_mask,
                        transpose=False, policy=policy, conventions=conventions,
                    )
                    delta = tmp.sub_(pair_buf)
                    counts["triattn_bf16_calls"] = counts.get("triattn_bf16_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                del delta

                # 4. TriAttnEnd
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_hi_only_reads"] = counts.get("fwd_hi_only_reads", 0) + 1
                if arm_obj.op_fp8:
                    delta = gate79.fp8_qkvp_triangle_attention(
                        pair_buf, pair_mask, w.pair.triangle_attention_ending,
                        transpose=True, band_rows=policy.band_rows, backend=eff_backend, residual=False, **ta_conv,
                    )
                    counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                else:
                    tmp = pair_buf.clone()
                    trunk_gpu.triangle_attention(
                        w.pair.triangle_attention_ending, tmp, pair_mask,
                        transpose=True, policy=policy, conventions=conventions,
                    )
                    delta = tmp.sub_(pair_buf)
                    counts["triattn_bf16_calls"] = counts.get("triattn_bf16_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                del delta

                # 5. PairTransition
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts["fwd_hi_only_reads"] = counts.get("fwd_hi_only_reads", 0) + 1
                if arm_obj.op_fp8:
                    delta = fp8_pair_transition_delta(
                        pair_buf, w.pair.pair_transition,
                        fast_variance=conventions.transition_fast_variance, chunk_rows=chunk_rows,
                    )
                    counts["pair_transition_fp8_calls"] = counts.get("pair_transition_fp8_calls", 0) + 1
                else:
                    delta = gate79._pair_transition_delta(pair_buf, w.pair.pair_transition, policy, conventions)
                    counts["pair_transition_bf16_calls"] = counts.get("pair_transition_bf16_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                del delta

                # 6. Single track
                if single_buf is not None:
                    mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                    single_buf = gate79._run_single_track_block(
                        w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )
                    counts["single_track_calls"] = counts.get("single_track_calls", 0) + 1

            # Log per-recycle relative Z_hi convergence before returning full compensated pair_buf
            mgr.reconstruct_fwd_into(pair_buf, pair_mask)
            cur_snap = pair_buf[::4, ::4, :].float().cpu()  # 1/16 subsampled norm (exact, <16 MB CPU)
            p_i = int(pass_counter["idx"])
            pass_counter["idx"] = p_i + 1
            if prev_z_hi_snap["z"] is not None and prev_z_hi_snap["z"].shape == cur_snap.shape:
                num = float(torch.linalg.vector_norm(cur_snap - prev_z_hi_snap["z"]).item())
                den = max(float(torch.linalg.vector_norm(cur_snap).item()), 1e-12)
                recycle_z_hi_deltas.append({"pass_idx": p_i, "rel_z_hi_delta": round(num / den, 6)})
            prev_z_hi_snap["z"] = cur_snap

            mgr.reconstruct_comp_into(pair_buf, pair_mask)
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return pair_buf, single_buf
        finally:
            mgr.close()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]):
        yield


# ------------------------------------------------------------------ Stage Drivers


def _summarize_97a_observations(obs: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
    if not obs:
        return {"count": 0}

    def _med(vals: Sequence[float]) -> float:
        return round(float(statistics.median(vals)), 6) if vals else 0.0

    def _mean(vals: Sequence[float]) -> float:
        return round(float(sum(vals) / len(vals)), 6) if vals else 0.0

    by_tau: dict[str, dict[str, float]] = {}
    for tau in DEFAULT_TAUS:
        tk = f"{float(tau):.0f}"
        keys = list(obs[0]["skip_by_tau"][tk].keys())
        by_tau[tk] = {k: _mean([float(o["skip_by_tau"][tk][k]) for o in obs if k in o["skip_by_tau"][tk]]) for k in keys}

    three_tier: dict[str, dict[str, float]] = {}
    for eps in DEFAULT_EPS_LO:
        ek = f"{float(eps):.0e}"
        keys = list(obs[0]["three_tier_tau12"][ek].keys())
        three_tier[ek] = {k: _mean([float(o["three_tier_tau12"][ek][k]) for o in obs]) for k in keys}

    # Per-head percentiles across all observed (step, block, head) slices at tau=12
    all_pre = [x for o in obs for x in o["per_head_tau12"]["pre_qk_min"]]
    all_blasst = [x for o in obs for x in o["per_head_tau12"]["blasst_post_qk"]]
    all_pre_3d = [x for o in obs for x in (o["per_head_tau12"]["pre_qk_min_3d"] or [])]

    def _pcts(vs: list[float]) -> dict[str, float]:
        if not vs:
            return {}
        s = sorted(vs)
        n = len(s)
        return {
            "mean": round(sum(s) / n, 4),
            "p25": round(s[n // 4], 4),
            "p50": round(s[n // 2], 4),
            "p75": round(s[(3 * n) // 4], 4),
            "frac_heads_ge_60pct": round(sum(1 for x in s if x >= 0.60) / n, 4),
        }

    return {
        "label": label,
        "count": len(obs),
        "max_violation_min": max(float(o["max_bound_violation"]["min"]) for o in obs),
        "max_violation_min_3d": max(
            (float(o["max_bound_violation"]["min_3d"]) for o in obs if o["max_bound_violation"]["min_3d"] is not None),
            default=None,
        ),
        "slack_anatomy_med": {
            "qk_sphere_slack": _med([float(o["slack_anatomy"]["qk_sphere_slack_med"]) for o in obs]),
            "qk_box_slack": _med([float(o["slack_anatomy"]["qk_box_slack_med"]) for o in obs]),
            "l_spread_med": _med([float(o["slack_anatomy"]["l_spread_med"]) for o in obs]),
            "l_spread_p75": _med([float(o["slack_anatomy"]["l_spread_p75"]) for o in obs]),
            "qk_sphere_slack_3d": _med(
                [float(o["slack_anatomy"]["qk_sphere_slack_3d_med"]) for o in obs if o["slack_anatomy"]["qk_sphere_slack_3d_med"] is not None]
            ),
            "l_spread_3d_med": _med(
                [float(o["slack_anatomy"]["l_spread_3d_med"]) for o in obs if o["slack_anatomy"]["l_spread_3d_med"] is not None]
            ),
        },
        "m_contact_gap_med": _med([float(o["m_contact_gap_med"]) for o in obs]),
        "skip_by_tau_mean": by_tau,
        "three_tier_tau12_mean": three_tier,
        "head_distribution_tau12": {
            "pre_qk_min": _pcts(all_pre),
            "pre_qk_min_3d": _pcts(all_pre_3d),
            "blasst_post_qk": _pcts(all_blasst),
        },
    }


def _render_97a_report(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 97A: Certified Pre-QK^T Skipping from Peak-Anchored UINT2 L_max",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}`",
        f"- Case: `{doc.get('case')}` | Seed: `{doc.get('seed')}` | Samples: `{doc.get('samples')}`",
        "",
    ]
    for model_name, mdoc in (doc.get("models") or {}).items():
        diff_sum = mdoc.get("diffusion_summary") or {}
        trunk_sum = mdoc.get("trunk_summary") or {}
        t3 = (diff_sum.get("three_tier_tau12_mean") or {}).get("1e-04", {})
        slk = diff_sum.get("slack_anatomy_med") or {}
        verdict = mdoc.get("verdict_97a", "UNKNOWN")
        lines.extend([
            f"## {model_name.upper()} — Verdict: **{verdict}**",
            "",
            f"- Observed diffusion blocks: `{diff_sum.get('count', 0)}` (all 24 blocks across steps `{doc.get('diff_steps')}`)",
            f"- Soundness max bound violation (`m_exact - U_min`): seq=`{diff_sum.get('max_violation_min', 0.0):.2e}`, 3D=`{diff_sum.get('max_violation_min_3d')}`",
            f"- Slack anatomy (median logits): `U_sphere` QK slack=`{slk.get('qk_sphere_slack', 0):.2f}` (3D: `{slk.get('qk_sphere_slack_3d', 0):.2f}`), `U_box` QK slack=`{slk.get('qk_box_slack', 0):.2f}`, `L_row_max - L_max(g)`=`{slk.get('l_spread_med', 0):.2f}` (p75: `{slk.get('l_spread_p75', 0):.2f}`, 3D: `{slk.get('l_spread_3d_med', 0):.2f}`), `m_oracle - m_contact`=`{diff_sum.get('m_contact_gap_med', 0):.3f}`",
            "",
            "### Diffusion Certified Skip Rates by Threshold `tau` (Mean Across All 384 Heads x Steps)",
            "",
            "| `tau` | Pre-QK Sphere | Pre-QK Box | Pre-QK Min (seq) | Pre-QK Min (contact m) | Pre-QK Min (3D voxel) | BLASST Post-QK | Verified Rel RMSE |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for tau in DEFAULT_TAUS:
            tk = f"{float(tau):.0f}"
            row = (diff_sum.get("skip_by_tau_mean") or {}).get(tk, {})
            vrmse = row.get("verified_rel_rmse")
            vrmse_s = f"{vrmse:.2e}" if vrmse is not None else "n/a"
            lines.append(
                f"| `{tk}` | {100*row.get('pre_qk_sphere', 0):.1f}% | {100*row.get('pre_qk_box', 0):.1f}% | "
                f"**{100*row.get('pre_qk_min', 0):.1f}%** | {100*row.get('pre_qk_min_contact_m', 0):.1f}% | "
                f"**{100*row.get('pre_qk_min_3d', 0):.1f}%** | {100*row.get('blasst_post_qk', 0):.1f}% | {vrmse_s} |"
            )
        lines.extend([
            "",
            f"- Three-tier split at `tau=12, eps_lo=1e-4`: Tier 1 Skip=`{100*t3.get('tier1_skip_frac', 0):.1f}%`, Tier 2 `L_hi` Skim=`{100*t3.get('tier2_lhi_skim_frac', 0):.1f}%`, Tier 3 `L_hi+L_lo` Refine=`{100*t3.get('tier3_lo_refine_frac', 0):.1f}%`, Verified Rel RMSE=`{t3.get('verified_rel_rmse', 0):.2e}`, Cos=`{t3.get('verified_cos', 0):.6f}`",
            f"- Head skip skew at `tau=12`: `{diff_sum.get('head_distribution_tau12')}`",
        ])
        if trunk_sum.get("count", 0) > 0:
            tsk12 = (trunk_sum.get("skip_by_tau_mean") or {}).get("12", {})
            lines.append(
                f"- Trunk `TriAttn` contrast (`tau=12`, pass 0, {trunk_sum['count']} blocks): Pre-QK Min=`{100*tsk12.get('pre_qk_min', 0):.1f}%`, BLASST Post-QK=`{100*tsk12.get('blasst_post_qk', 0):.1f}%`"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_stage_probe_97a(args: argparse.Namespace) -> dict[str, Any]:
    """Run unmodified BF16 folds with 97A read-only observers; optionally save paired ctrl_bf16 outputs."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])
    case = cases[0]
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    doc: dict[str, Any] = {
        "gate": "gate97a",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "case": case.name,
        "seed": int(args.seed),
        "samples": int(args.samples),
        "diff_steps": list(DEFAULT_DIFF_STEPS),
        "models": {},
    }

    for model_name in models:
        bpath = case.batch_for(model_name)
        assert bpath is not None
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        assert wpath is not None
        ns = argparse.Namespace(
            model=model_name, weights=args.weights, backend=args.backend,
            seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
        )
        params, config = e2e_driver._load_model_params(ns, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
        recycles = 10 if model_name == "af3" else 3
        diff_obs: list[dict[str, Any]] = []
        trunk_obs: list[dict[str, Any]] = []
        tracker = e2e_driver._PhaseTracker(device)
        t0 = time.perf_counter()
        tracker.start_run()
        with patch_gate97a_observers(
            model_name,
            diff_observations=diff_obs,
            trunk_observations=trunk_obs,
            diff_steps=DEFAULT_DIFF_STEPS,
            samples_expected=int(args.samples),
        ):
            out = gate79._run_fold_forward(
                model_name, params, config, batch, ns,
                recycles=recycles, steps=int(args.steps), samples=int(args.samples), tracker=tracker,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = time.perf_counter() - t0

        # Optionally write paired ctrl_bf16 structures so 97B reuses this exact same-GPU run!
        ctrl_saved = None
        if args.folds_dir is not None:
            cell_dir = Path(args.folds_dir) / model_name / "control_bf16" / case.name / f"seed-{int(args.seed)}"
            cell_dir.mkdir(parents=True, exist_ok=True)
            coords = e2e_driver._extract_coords(model_name, out)
            if not bool(coords.isfinite().all().item()):
                raise ValueError(f"nonfinite coordinates in Gate 97A ctrl_bf16 ({model_name})")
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
            rec = {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "program": "resfold-gate97-ctrl_bf16",
                "resfold_commit": e2e_driver._git_commit(),
                "model": model_name,
                "arm": "control_bf16",
                "gate79_arm": "ctrl_bf16",
                "gate97_arm": "ctrl_bf16",
                "status": "fit",
                "failure_class": None,
                "first_error_line": None,
                "coords_finite": True,
                "atoms": struct_info.get("real_atoms"),
                "backend": args.backend,
                "case": case.name,
                "pdb_id": case.pdb_id,
                "tokens": int(tokens_actual),
                "seed": int(args.seed),
                "device": str(device),
                "gpu_name": gpu_name,
                "allocator": allocator_in_effect(),
                "wall_s": round(wall_s, 4),
                "timing": timing_summary([wall_s], warmup=False),
                "structures": struct_info,
                "reference_cif": None if case.reference_cif is None else str(case.reference_cif),
                "fold_input": None if case.fold_input is None else str(case.fold_input),
            }
            bench_driver._write_json_atomic(cell_dir / "record.json", rec)
            bench_driver._write_json_atomic(cell_dir / "status.json", {"status": "fit", "arm": "control_bf16"})
            ctrl_saved = str(cell_dir)

        diff_sum = _summarize_97a_observations(diff_obs, f"{model_name}_diffusion")
        trunk_sum = _summarize_97a_observations(trunk_obs, f"{model_name}_trunk")
        sk12 = (diff_sum.get("skip_by_tau_mean") or {}).get("12", {})
        best_pre = max(float(sk12.get("pre_qk_min", 0.0)), float(sk12.get("pre_qk_min_3d", 0.0)))
        if best_pre >= PASS_97A_SKIP_MIN:
            verdict = "GO_CERTIFIED_PRE_QK"
        elif best_pre >= NOGO_97A_SKIP_MAX:
            verdict = "BORDERLINE_HEAD_SELECTIVE"
        else:
            verdict = "NOGO_PRE_QK_TOO_LOOSE"

        doc["models"][model_name] = {
            "tokens": int(tokens_actual),
            "wall_s": round(wall_s, 2),
            "verdict_97a": verdict,
            "ctrl_saved_dir": ctrl_saved,
            "diffusion_summary": diff_sum,
            "trunk_summary": trunk_sum,
            "diffusion_observations": diff_obs,
            "trunk_observations": trunk_obs,
        }
        print(
            f"[97A] {model_name}: verdict={verdict} pre_qk_min@12={100*sk12.get('pre_qk_min',0):.1f}% "
            f"3d={100*sk12.get('pre_qk_min_3d',0):.1f}% blasst={100*sk12.get('blasst_post_qk',0):.1f}% wall={wall_s:.1f}s",
            flush=True,
        )
        del params, config, batch, out
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bench_driver._write_json_atomic(out_dir / "gate97a_summary.json", doc)
    (out_dir / "gate97a_report.md").write_text(_render_97a_report(doc), encoding="utf-8")
    return doc


def run_worker_97b(args: argparse.Namespace) -> int:
    """Isolated single (model, arm, case, seed) L3 fold worker for Gate 97B."""
    arm_obj = GATE97B_ARM_MAP[args.worker_arm]
    model_name = args.worker_model
    dir_arm = gate83._dir_arm_label(arm_obj.name)
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    ns = argparse.Namespace(
        model=model_name, weights=args.weights, backend=args.backend,
        seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
    )
    wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
    assert wpath is not None
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
    case = bench_driver.CaseSpec(
        name=args.worker_case,
        pdb_id=args.worker_pdb_id or None,
        tokens=int(args.worker_tokens),
        case_dir=None,
        fold_input=Path(args.worker_fold_input) if args.worker_fold_input else None,
        reference_cif=Path(args.worker_ref_cif) if args.worker_ref_cif else None,
        af3_batch=Path(args.worker_batch) if model_name == "af3" else None,
        boltz2_batch=Path(args.worker_batch) if model_name == "boltz2" else None,
        openfold3_batch=None,
    )

    tracker = e2e_driver._PhaseTracker(device)
    counts: dict[str, int] = {}
    recycle_deltas: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    tracker.start_run()
    with patch_gate97b_trunk(arm_obj, counts=counts, recycle_z_hi_deltas=recycle_deltas, chunk_rows=int(args.chunk_rows)):
        out = gate79._run_fold_forward(
            model_name, params, config, batch, ns,
            recycles=int(args.recycles), steps=int(args.steps), samples=int(args.samples), tracker=tracker,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    coords = e2e_driver._extract_coords(model_name, out)
    if not bool(coords.isfinite().all().item()):
        raise ValueError(f"nonfinite coordinates in Gate 97B ({model_name}/{arm_obj.name})")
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
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    rec = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate97b-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate97_arm": arm_obj.name,
        "status": "fit",
        "failure_class": None,
        "first_error_line": None,
        "coords_finite": True,
        "atoms": struct_info.get("real_atoms"),
        "emulated_precision_only": True,
        "backend": args.backend,
        "case": case.name,
        "pdb_id": case.pdb_id,
        "tokens": int(tokens_actual),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "wall_s": round(wall_s, 4),
        "counts": counts,
        "recycle_z_hi_deltas": recycle_deltas,
        "structures": struct_info,
        "reference_cif": None if case.reference_cif is None else str(case.reference_cif),
        "fold_input": None if case.fold_input is None else str(case.fold_input),
        "timing": timing_summary([wall_s], warmup=False),
    }
    bench_driver._write_json_atomic(cell_dir / "record.json", rec)
    bench_driver._write_json_atomic(cell_dir / "status.json", {"status": "fit", "arm": arm_obj.name})
    print(f"[97B] {model_name}/{arm_obj.name} wall={wall_s:.1f}s recycle_deltas={recycle_deltas}", flush=True)
    return 0


def run_stage_fold_97b(args: argparse.Namespace) -> dict[str, Any]:
    """Launch isolated subprocess workers for each (model, arm) of Gate 97B."""
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (Path(args.out) / "l3_folds")
    folds_dir.mkdir(parents=True, exist_ok=True)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in GATE97B_ARM_MAP:
            raise ValueError(f"Unknown 97B arm {a!r}")
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])
    case = cases[0]
    results = []
    for model_name in models:
        bpath = case.batch_for(model_name)
        assert bpath is not None
        recycles = 10 if model_name == "af3" else 3
        for arm_name in arms:
            dir_arm = gate83._dir_arm_label(arm_name)
            cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--stage", "worker_97b",
                "--worker-model", model_name,
                "--worker-arm", arm_name,
                "--worker-case", case.name,
                "--worker-tokens", str(case.tokens),
                "--worker-batch", str(bpath),
                "--worker-cell-dir", str(cell_dir),
                "--worker-pdb-id", str(case.pdb_id or ""),
                "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                "--seed", str(int(args.seed)),
                "--recycles", str(recycles),
                "--steps", str(int(args.steps)),
                "--samples", str(int(args.samples)),
                "--backend", args.backend,
                "--device", args.device,
                "--band-rows", str(int(args.band_rows)),
                "--trimul-band", str(int(args.trimul_band)),
                "--chunk-rows", str(int(args.chunk_rows)),
            ]
            if args.weights:
                cmd.extend(["--weights", args.weights])
            p = subprocess.run(cmd, check=False)
            results.append({"model": model_name, "arm": arm_name, "rc": int(p.returncode), "cell_dir": str(cell_dir)})
            if p.returncode != 0:
                raise RuntimeError(f"worker_97b failed for {model_name}/{arm_name} rc={p.returncode}")
    manifest = {"gate": "gate97b_fold", "commit": _git_head(), "runs": results}
    bench_driver._write_json_atomic(Path(args.out) / "gate97b_fold_manifest.json", manifest)
    return manifest


def _stage_97b_folds_readonly(
    *,
    folds_dir: Path,
    ctrl_folds_dir: Path | None,
    stage_root: Path,
    models: Sequence[str],
    dir_arms: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    seeds: Sequence[int],
) -> dict[tuple[str, str, str, int], Path]:
    """Stage folds into ``stage_root/<m>/<arm>/<case>/seed-<s>``, accepting legacy ``seed<s>`` dirs too."""
    resolved = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_folds_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )
    for m in models:
        for da in dir_arms:
            for c in cases:
                for s in seeds:
                    key = (m, da, c.name, int(s))
                    if key in resolved:
                        continue
                    legacy_rel = Path(m) / da / c.name / f"seed{int(s)}"
                    src = folds_dir / legacy_rel
                    if not src.is_dir() and da == "control_bf16" and ctrl_folds_dir is not None:
                        cand = ctrl_folds_dir / legacy_rel
                        if cand.is_dir():
                            src = cand
                    if not src.is_dir():
                        continue
                    resolved[key] = src
                    dst = stage_root / m / da / c.name / f"seed-{int(s)}"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.is_symlink():
                        if dst.resolve() == src.resolve():
                            continue
                        dst.unlink()
                    elif dst.exists():
                        continue
                    os.symlink(src.resolve(), dst, target_is_directory=True)
    return resolved


def run_stage_score_97b(args: argparse.Namespace) -> dict[str, Any]:
    """Score Gate 97B folds paired against ctrl_bf16 via USalign + CCP4 MonLib + DockQ."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l3_folds")
    ctrl_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else None
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])
    seeds = [int(args.seed)]
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(gate83._dir_arm_label(a) for a in score_arms))
    stage_root = out_dir / "_score_stage_97b"
    src_map = _stage_97b_folds_readonly(
        folds_dir=folds_dir, ctrl_folds_dir=ctrl_dir, stage_root=stage_root,
        models=models, dir_arms=dir_arms, cases=cases, seeds=seeds,
    )
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root, models=models, arms=dir_arms, cases=cases, seeds=tuple(seeds),
        usalign_bin=str(args.usalign), monlib_dir=args.monlib, ceilings=None,
        score_workers=int(args.score_workers), use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )
    kept_rows: list[dict[str, Any]] = []
    recycle_summary: dict[str, Any] = {}
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            row["gate79_arm"] = rec.get("gate97_arm", rec.get("gate79_arm", row.get("arm")))
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            if rec.get("recycle_z_hi_deltas"):
                recycle_summary[f"{row['model']}/{row['gate79_arm']}"] = rec["recycle_z_hi_deltas"]
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    doc = {
        **agg,
        "gate": "gate97b_score",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": models,
        "arms": score_arms,
        "cases": [c.name for c in cases],
        "recycle_z_hi_deltas": recycle_summary,
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(out_dir / "gate97b_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    if recycle_summary:
        report += "\n## Per-Recycle `||Z_hi^(r) - Z_hi^(r-1)|| / ||Z_hi^(r)||` Convergence\n\n"
        for k, vals in sorted(recycle_summary.items()):
            seq = ", ".join(f"p{v['pass_idx']}={v['rel_z_hi_delta']:.4f}" for v in vals)
            report += f"- `{k}`: {seq}\n"
    (out_dir / "gate97b_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ CPU Self-Check


def run_stage_check() -> dict[str, Any]:
    """Fast deterministic CPU self-check verifying 97A bound soundness & 97B FP8 / Z_hi ops."""
    torch.manual_seed(97)
    h_cnt, n_val, dim = 4, 260, 32  # non-multiple of 32 tests tail group handling!
    scale = dim**-0.5
    q = torch.randn((h_cnt, n_val, dim), dtype=torch.float32) * 0.5
    k = torch.randn((h_cnt, n_val, dim), dtype=torch.float32) * 0.5
    v = torch.randn((h_cnt, n_val, dim), dtype=torch.float32)
    # Synthetic biomolecular chain (3.8 A C-alpha spacing; +16 near 3D contacts, -19 distant)
    step_dir = F.normalize(torch.randn((n_val, 3)) + torch.tensor([0.6, 0.0, 0.0]), dim=-1)
    centroids = torch.cumsum(step_dir * 3.8, dim=0)
    dist = torch.cdist(centroids, centroids)
    base_b = torch.where(dist <= 12.0, torch.full_like(dist, 16.0), torch.full_like(dist, -19.0))
    bias = base_b.unsqueeze(0).expand(h_cnt, n_val, n_val) + 0.5 * torch.randn((h_cnt, n_val, n_val))

    met = evaluate_certified_pruning_fp32(q, k, v, bias, scale=scale, centroids=centroids, q_sample_count=64)
    for bkey, viol in met["max_bound_violation"].items():
        assert viol is None or viol <= 1e-4, f"97A upper-bound violation on {bkey}: {viol}"
    sk12 = met["skip_by_tau"]["12"]
    assert sk12["pre_qk_min"] > 0.60, f"expected high certified skip on realistic 3.8A chain, got {sk12}"
    assert sk12["verified_rel_rmse"] < 1e-4, f"certified skip error too high: {sk12['verified_rel_rmse']}"
    assert sk12["verified_cos"] > 0.99999, f"certified skip cosine too low: {sk12['verified_cos']}"
    t3 = met["three_tier_tau12"]["1e-04"]
    assert abs((t3["tier1_skip_frac"] + t3["tier2_lhi_skim_frac"] + t3["tier3_lo_refine_frac"]) - 1.0) < 1e-6
    assert t3["verified_rel_rmse"] < 5e-3, f"3-tier error too high: {t3}"

    # 97B FP8 E4M3 block quantizer check
    x_g = torch.randn((16, 128), dtype=torch.bfloat16)
    x_q = quant_fp8_e4m3_block(x_g, group_size=32)
    fp8_rel_err = float(torch.linalg.vector_norm((x_q - x_g).float()).item() / torch.linalg.vector_norm(x_g.float()).item())
    assert fp8_rel_err < 0.04, f"FP8 E4M3 block error too large: {fp8_rel_err}"
    assert torch.equal(quant_fp8_e4m3_block(torch.zeros((4, 32), dtype=torch.bfloat16)), torch.zeros((4, 32), dtype=torch.bfloat16))

    # 97B FP8 PairTransition check
    class _DummyTransW:
        norm_scale = torch.ones((64,), dtype=torch.bfloat16)
        norm_offset = torch.zeros((64,), dtype=torch.bfloat16)
        glu = torch.randn((64, 2, 128), dtype=torch.bfloat16) * 0.1
        output = torch.randn((128, 64), dtype=torch.bfloat16) * 0.1

    act_t = torch.randn((16, 16, 64), dtype=torch.bfloat16)
    out_fp8 = fp8_pair_transition_delta(act_t, _DummyTransW(), fast_variance=False, chunk_rows=8)
    x_ref = layer_norm(act_t, _DummyTransW.norm_scale, _DummyTransW.norm_offset, fast_variance=False)
    h_ref = (F.silu((x_ref @ _DummyTransW.glu[:, 0, :]).float()) * (x_ref @ _DummyTransW.glu[:, 1, :]).float()).to(torch.bfloat16)
    out_ref = h_ref @ _DummyTransW.output
    trans_cos = float(F.cosine_similarity(out_fp8.float().reshape(-1), out_ref.float().reshape(-1), dim=0).item())
    assert trans_cos > 0.995, f"FP8 transition cos too low: {trans_cos}"

    res = {
        "status": "PASS",
        "check_97a_pre_qk_min_tau12": round(sk12["pre_qk_min"], 4),
        "check_97a_verified_rel_rmse": sk12["verified_rel_rmse"],
        "check_97a_max_viol": met["max_bound_violation"],
        "check_97b_fp8_rel_err": round(fp8_rel_err, 5),
        "check_97b_trans_cos": round(trans_cos, 6),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 97: Executable Split-Precision Falsification Probe (97A + 97B)")
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=None)
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default="r8_mxfp8_read_bf16_op,r8_mxfp8_read_fp8_all")
    p.add_argument("--case", default="4k_10fd")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=256)
    # Worker-only args
    p.add_argument("--worker-model", default=None)
    p.add_argument("--worker-arm", default=None)
    p.add_argument("--worker-case", default=None)
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", default=None)
    p.add_argument("--worker-cell-dir", default=None)
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--recycles", type=int, default=10)
    # Score-only args
    p.add_argument("--usalign", default="/mnt/fuse4_data/tae/tools/USalign")
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/monlib"))
    p.add_argument("--dockq-bin", default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=4)
    p.add_argument("--score-workers", type=int, default=4)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.stage == "probe_97a":
        if args.out is None:
            raise ValueError("--out is required for probe_97a")
        run_stage_probe_97a(args)
        return 0
    if args.stage == "fold_97b":
        if args.out is None:
            raise ValueError("--out is required for fold_97b")
        run_stage_fold_97b(args)
        return 0
    if args.stage == "worker_97b":
        return run_worker_97b(args)
    if args.stage == "score_97b":
        if args.out is None:
            raise ValueError("--out is required for score_97b")
        run_stage_score_97b(args)
        return 0
    raise ValueError(f"unsupported stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
