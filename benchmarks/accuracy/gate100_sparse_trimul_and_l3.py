"""Gate 100: Concept 2 (#2) Dynamic Architecture-Aware Sparsity — Part A (TriMul GLU & Output-Gate L2)
and Part B (Anchor-Seeded Online Tile-Skip Triton FlashAttention L3 Fold Check with CCP4 Bonds).

Standalone proof strictly outside ``src/`` validating the two remaining open questions of Concept 2:

  Part 100A (``--stage audit_gates``, Level-2 read-only, trunk-only on ``4k_10fd``):
    1. ``TriMul`` k-axis GLU activation sparsity (``a = sigmoid(g_a) * p_a``, ``b = sigmoid(g_b) * p_b``):
       - Raw sigmoid gate fraction ``< 0.01 / 0.05 / 0.10`` and small-value fraction;
       - Structured ``k``-tile (``B = 16, 32``) pruning ranked by O(N^2) pre-contraction norms
         (joint Cauchy-Schwarz ``||a_tile||_2 * ||b_tile||_2`` and independent single-operand
         ``||a_tile||_2`` / ``||b_tile||_2``) at drop rates 30%..90%;
    2. Outer ``(i, j)`` output-gate sparsity (``O(N^2)``, known BEFORE the O(N^3) k-loop starts!):
       - ``TriMul`` ``sigmoid(x[i, j] @ W_gating)``;
       - ``TriAttn`` ``sigmoid(gate[i, j])`` (both pair-level and per-head!).

  Part 100B (``--stage fold_l3`` + ``--stage score_l3``, Level-3 real E2E folds on ``4k_10fd``):
    - Real Anchor-Seeded Online Tile-Skip Triton kernel (``BLOCK_Q=16, BLOCK_K=32``, pre-seeding
      ``m_i`` on the two moving 2D attention sinks ``k=j`` and ``k=i``, then skipping ``exp2``,
      ``V`` HBM load, and ``P @ V`` whenever ``max_q(m_blk - m_i) < -tau``).
    - Zero 105 GiB index cache, zero extra pass, automatically 100% dense on flat middle heads
      (e.g. AF3 Block 31).
    - Runs paired E2E folds on ``4k_10fd`` (``seed=1, samples=5``) for ``online_skip_tau8`` and
      ``online_skip_tau7`` (reusing paired ``ctrl_bf16`` folds) and scores via ``USalign`` +
      ``CCP4 MonLib`` (TM, lDDT, clashes, covalent bond & angle outliers).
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
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate93_multipole_attention_l2_probe as gate93  # noqa: E402
from benchmarks.accuracy import gate97_compute_on_split_probe as gate97  # noqa: E402
from benchmarks.accuracy import gate99_domain_decomp_probe as gate99  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops import triangle as triangle_ops  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = (
    "check",
    "audit_gates",
    "audit_trimul_per_channel",
    "fold_l3",
    "worker_l3",
    "score_l3",
    "fold_and_score",
    "all",
)
DEFAULT_ARMS: tuple[str, ...] = ("online_skip_tau8", "online_skip_tau7")
ARM_TAU_MAP: dict[str, float] = {
    "online_skip_tau8": 8.0,
    "online_skip_tau7": 7.0,
    "online_skip_tau6": 6.0,
}

TRIMUL_DROP_FRACS: tuple[float, ...] = (0.30, 0.50, 0.60, 0.70, 0.80, 0.90)
OUTGATE_DROP_FRACS: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80)
TILE_SIZES_K: tuple[int, ...] = (16, 32)
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS

DEFAULT_CTRL_FOLDS_DIR: str = "/mnt/fuse4_data/tae/measure/runs/gate97_4k_ab_pro6000/l3_folds"
DEFAULT_USALIGN_BIN: str = "/mnt/fuse4_data/tae/tools/USalign/USalign"
DEFAULT_MONLIB_DIR: str = "/mnt/fuse4_data/tae/data/ccp4_monlib"

# ------------------------------------------------------------------ Part 100A: TriMul GLU & Output-Gate L2 Math


def _rel_rmse_and_cos(pred: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    p = pred.reshape(-1).float()
    r = ref.reshape(-1).float()
    rn = float(torch.linalg.vector_norm(r).item())
    if rn <= 1e-12:
        return 0.0, 1.0
    rmse = float(torch.linalg.vector_norm(p - r).item()) / rn
    cos = float(F.cosine_similarity(p, r, dim=0).item())
    return rmse, cos


def _pad_last_zero_3d(x: torch.Tensor, tile: int) -> tuple[torch.Tensor, int]:
    n = int(x.shape[-1])
    g = (n + tile - 1) // tile
    pad = g * tile - n
    if pad > 0:
        x = F.pad(x, (0, pad), value=0.0)
    return x, g


def _percentiles(t: torch.Tensor) -> dict[str, float]:
    flat = t.detach().float().reshape(-1)
    if flat.numel() == 0:
        return {}
    qs = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], device=flat.device)
    vals = torch.quantile(flat, qs).cpu().tolist()
    return {
        "p10": round(vals[0], 4),
        "p25": round(vals[1], 4),
        "p50": round(vals[2], 4),
        "p75": round(vals[3], 4),
        "p90": round(vals[4], 4),
        "frac_lt_0p05": round(float((flat < 0.05).float().mean().item()), 4),
        "frac_lt_0p10": round(float((flat < 0.10).float().mean().item()), 4),
    }


@torch.no_grad()
def evaluate_trimul_gate_sparsity(
    act: torch.Tensor,
    w: Any,
    valid_idx: torch.Tensor,
    i_sel: torch.Tensor,
    j_sel: torch.Tensor,
    *,
    outgoing: bool,
    fast_variance: bool,
) -> dict[str, Any]:
    """Measure ``TriMul`` GLU sigmoid sparsity, k-tile norm pruning, and outer (i,j) output-gate pruning."""
    dev = act.device
    dt = act.dtype
    c = int(act.shape[-1])
    i_full = valid_idx[i_sel]
    j_full = valid_idx[j_sel]
    r_cnt, s_cnt = int(i_sel.numel()), int(j_sel.numel())
    n_val = int(valid_idx.numel())

    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    w_ga = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()
    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out = w.w_output.to(device=dev, dtype=torch.float32)

    def _proj_with_gate(sub: torch.Tensor, wg: torch.Tensor, wp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = layer_norm(sub, ln_s, ln_o, fast_variance=fast_variance)
        g_sig = torch.sigmoid(linear(xn, wg).float())
        val = g_sig * linear(xn, wp).float()
        return val.permute(2, 0, 1).contiguous(), g_sig

    if outgoing:
        sub_l = act.index_select(0, i_full).index_select(1, valid_idx)
        sub_r = act.index_select(0, j_full).index_select(1, valid_idx)
        left, g_l = _proj_with_gate(sub_l, w_ga, w_pa)  # [C, R, N_val]
        right, g_r = _proj_with_gate(sub_r, w_gb, w_pb)  # [C, S, N_val]
    else:
        sub_l = act.index_select(0, valid_idx).index_select(1, i_full).transpose(0, 1)
        sub_r = act.index_select(0, valid_idx).index_select(1, j_full).transpose(0, 1)
        left, g_l = _proj_with_gate(sub_l, w_gb, w_pb)
        right, g_r = _proj_with_gate(sub_r, w_ga, w_pa)

    sub_ij = act.index_select(0, i_full).index_select(1, j_full)
    x_ij = layer_norm(sub_ij, ln_s, ln_o, fast_variance=fast_variance)
    out_gate = torch.sigmoid(linear(x_ij, w.w_gating.to(device=dev, dtype=dt)).float())  # [R, S, C]

    def _finish(raw_rsc: torch.Tensor) -> torch.Tensor:
        return linear(layer_norm(raw_rsc, cs, co, fast_variance=fast_variance), w_out) * out_gate

    raw_ref = torch.bmm(left, right.transpose(1, 2)).permute(1, 2, 0)  # [R, S, C]
    upd_ref = _finish(raw_ref)

    # 1. Raw GLU sigmoid & activation sparsity statistics
    g_all = torch.cat([g_l.reshape(-1), g_r.reshape(-1)])
    act_abs = torch.cat([left.abs().reshape(-1), right.abs().reshape(-1)])
    act_rms = float(torch.sqrt(torch.mean(act_abs * act_abs)).item())
    glu_stats = {
        "sigmoid_lt_0p01": round(float((g_all < 0.01).float().mean().item()), 4),
        "sigmoid_lt_0p05": round(float((g_all < 0.05).float().mean().item()), 4),
        "sigmoid_lt_0p10": round(float((g_all < 0.10).float().mean().item()), 4),
        "sigmoid_mean": round(float(g_all.mean().item()), 4),
        "act_lt_0p01_rms": round(float((act_abs < 0.01 * act_rms).float().mean().item()), 4),
        "act_lt_0p10_rms": round(float((act_abs < 0.10 * act_rms).float().mean().item()), 4),
    }
    del g_all, act_abs

    # 2. Structured k-tile pruning (B=16, 32): Cauchy-Schwarz joint bound ||l_tile||*||r_tile|| + single-side ||l_tile||
    k_tile_results: dict[str, Any] = {}
    for tile in TILE_SIZES_K:
        l_pad, n_grp = _pad_last_zero_3d(left, tile)  # [C, R, G*T]
        r_pad, _ = _pad_last_zero_3d(right, tile)  # [C, S, G*T]
        l_g = l_pad.view(c, r_cnt, n_grp, tile)
        r_g = r_pad.view(c, s_cnt, n_grp, tile)

        # Pre-contraction O(N^2) tile norms [R, G] and channelwise Cauchy-Schwarz [R, S, G]
        l_norm = torch.linalg.vector_norm(l_g.permute(1, 2, 0, 3).reshape(r_cnt, n_grp, -1), dim=-1)  # [R, G]
        l_cn = torch.linalg.vector_norm(l_g, dim=-1)  # [C, R, G]
        r_cn = torch.linalg.vector_norm(r_g, dim=-1)  # [C, S, G]
        cs_score = torch.einsum("crg,csg->rsg", l_cn, r_cn)  # [R, S, G]

        # Exact per-tile partial contractions P_tile[g, r, s, c] via batched matmul over (C, G)
        # Reshape [C, R, G, T] -> [C*G, R, T] @ [C*G, T, S] -> [C, G, R, S]
        lg_b = l_g.permute(0, 2, 1, 3).reshape(c * n_grp, r_cnt, tile)
        rg_b = r_g.permute(0, 2, 3, 1).reshape(c * n_grp, tile, s_cnt)
        p_tile = torch.bmm(lg_b, rg_b).view(c, n_grp, r_cnt, s_cnt).permute(1, 2, 3, 0)  # [G, R, S, C]

        joint_map: dict[str, Any] = {}
        left_only_map: dict[str, Any] = {}
        for drop_f in TRIMUL_DROP_FRACS:
            dk = f"{int(round(100 * drop_f))}"
            k_keep = max(1, int(round((1.0 - drop_f) * n_grp)))

            # Joint Cauchy-Schwarz top-k tiles per (i, j)
            top_idx = torch.topk(cs_score, k=k_keep, dim=-1, largest=True).indices  # [R, S, k_keep]
            keep_rsg = torch.zeros((r_cnt, s_cnt, n_grp), device=dev, dtype=torch.bool).scatter_(-1, top_idx, True)
            raw_j = (p_tile * keep_rsg.permute(2, 0, 1).unsqueeze(-1).float()).sum(dim=0)
            rmse_j, cos_j = _rel_rmse_and_cos(_finish(raw_j), upd_ref)
            joint_map[dk] = {"rel_rmse": round(rmse_j, 5), "cos": round(cos_j, 6)}

            # Single-operand O(N^2) sparse-row pruning: keep top-k tiles of a[i, :] AND top-k of b[j, :]
            top_l = torch.topk(l_norm, k=k_keep, dim=-1, largest=True).indices  # [R, k_keep]
            keep_rg = torch.zeros((r_cnt, n_grp), device=dev, dtype=torch.bool).scatter_(-1, top_l, True)
            raw_l = (p_tile * keep_rg.T[:, :, None, None].float()).sum(dim=0)
            rmse_l, cos_l = _rel_rmse_and_cos(_finish(raw_l), upd_ref)
            left_only_map[dk] = {"rel_rmse": round(rmse_l, 5), "cos": round(cos_l, 6)}

        k_tile_results[str(tile)] = {
            "n_groups": n_grp,
            "joint_cauchy_schwarz": joint_map,
            "left_row_norm_only": left_only_map,
        }
        del l_pad, r_pad, l_g, r_g, cs_score, p_tile

    # 3. Outer (i, j) output-gate pruning (known BEFORE O(N^3) contraction!)
    og_rms = torch.sqrt(torch.mean(out_gate * out_gate, dim=-1))  # [R, S]
    og_flat = og_rms.reshape(-1)
    n_pairs = int(og_flat.numel())
    og_prune: dict[str, Any] = {}
    for drop_f in OUTGATE_DROP_FRACS:
        dk = f"{int(round(100 * drop_f))}"
        k_drop = int(round(drop_f * n_pairs))
        if k_drop <= 0:
            rmse_o, cos_o = 0.0, 1.0
        else:
            thr = torch.kthvalue(og_flat, k_drop).values
            keep_pair = (og_rms > thr).unsqueeze(-1).float()
            rmse_o, cos_o = _rel_rmse_and_cos(upd_ref * keep_pair, upd_ref)
        og_prune[dk] = {"rel_rmse": round(rmse_o, 5), "cos": round(cos_o, 6)}

    return {
        "n_valid": n_val,
        "glu_stats": glu_stats,
        "k_tile_pruning": k_tile_results,
        "out_gate_rms_dist": _percentiles(og_rms),
        "out_gate_pair_pruning": og_prune,
    }


@torch.no_grad()
def evaluate_triattn_outgate_sparsity(
    q_sub: torch.Tensor,  # [R, H, Q, D]
    k_full: torch.Tensor,  # [R, H, N_val, D]
    v_full: torch.Tensor,  # [R, H, N_val, D]
    gate_sub: torch.Tensor,  # [R, Q, HD]
    bias_sub: torch.Tensor,  # [H, Q, N_val]
    w_out: torch.Tensor,  # [HD, C]
    *,
    scale: float,
) -> dict[str, Any]:
    """Measure ``TriAttn`` outer ``(i, j)`` and per-head ``(i, j, h)`` output-gate skip potential."""
    dev = q_sub.device
    r_cnt, h_cnt, q_cnt, dim = q_sub.shape
    hd = h_cnt * dim
    w_out_f = w_out.to(device=dev, dtype=torch.float32)

    o_ref = torch.empty((r_cnt, h_cnt, q_cnt, dim), device=dev, dtype=torch.float32)
    for r in range(r_cnt):
        sr = torch.einsum("hqd,hkd->hqk", q_sub[r], k_full[r]) * float(scale) + bias_sub
        pr = torch.softmax(sr - sr.max(dim=-1, keepdim=True).values, dim=-1)
        o_ref[r] = torch.einsum("hqk,hkd->hqd", pr, v_full[r])

    o_flat = o_ref.permute(0, 2, 1, 3).reshape(r_cnt, q_cnt, hd)
    sig_g = torch.sigmoid(gate_sub)  # [R, Q, HD]
    upd_ref = linear(o_flat * sig_g, w_out_f)

    # Pair-level gate RMS [R, Q] and per-head gate RMS [R, Q, H]
    g_pair_rms = torch.sqrt(torch.mean(sig_g * sig_g, dim=-1))  # [R, Q]
    g_head_rms = torch.sqrt(torch.mean(sig_g.view(r_cnt, q_cnt, h_cnt, dim).pow(2), dim=-1))  # [R, Q, H]

    pair_prune: dict[str, Any] = {}
    head_prune: dict[str, Any] = {}
    pf_flat = g_pair_rms.reshape(-1)
    hf_flat = g_head_rms.reshape(-1)
    for drop_f in OUTGATE_DROP_FRACS:
        dk = f"{int(round(100 * drop_f))}"
        kp = int(round(drop_f * pf_flat.numel()))
        thr_p = torch.kthvalue(pf_flat, max(1, kp)).values
        rmse_p, cos_p = _rel_rmse_and_cos(upd_ref * (g_pair_rms > thr_p).unsqueeze(-1).float(), upd_ref)
        pair_prune[dk] = {"rel_rmse": round(rmse_p, 5), "cos": round(cos_p, 6)}

        kh = int(round(drop_f * hf_flat.numel()))
        thr_h = torch.kthvalue(hf_flat, max(1, kh)).values
        keep_h = (g_head_rms > thr_h).unsqueeze(-1).expand(r_cnt, q_cnt, h_cnt, dim).reshape(r_cnt, q_cnt, hd).float()
        upd_h = linear(o_flat * sig_g * keep_h, w_out_f)
        rmse_h, cos_h = _rel_rmse_and_cos(upd_h, upd_ref)
        head_prune[dk] = {"rel_rmse": round(rmse_h, 5), "cos": round(cos_h, 6)}

    return {
        "pair_gate_rms_dist": _percentiles(g_pair_rms),
        "head_gate_rms_dist": _percentiles(g_head_rms),
        "pair_pruning": pair_prune,
        "head_pruning": head_prune,
    }


def _apply_nm_sparsity(x: torch.Tensor, keep_n: int, group_m: int = 4) -> torch.Tensor:
    """Apply N:M structured sparsity along the last axis of ``x`` (pads tail, unpads back)."""
    orig_k = int(x.shape[-1])
    rem = orig_k % group_m
    pad = (group_m - rem) if rem else 0
    xp = F.pad(x, (0, pad), value=0.0) if pad else x
    g = xp.shape[-1] // group_m
    v = xp.reshape(*xp.shape[:-1], g, group_m)
    top_idx = torch.topk(v.abs(), k=keep_n, dim=-1, largest=True).indices
    mask = torch.zeros_like(v, dtype=torch.bool).scatter_(-1, top_idx, True)
    out = torch.where(mask, v, torch.zeros_like(v)).reshape(*xp.shape[:-1], g * group_m)
    return out[..., :orig_k]


@torch.no_grad()
def evaluate_trimul_per_channel_sparsity(
    act: torch.Tensor,
    w: Any,
    valid_idx: torch.Tensor,
    i_sel: torch.Tensor,
    j_sel: torch.Tensor,
    *,
    outgoing: bool,
    fast_variance: bool,
) -> dict[str, Any]:
    """Measure per-channel ``TriMul`` GLU sparsity matching its ``[C, N, N] @ [C, N, N]`` batch structure."""
    dev = act.device
    dt = act.dtype
    c = int(act.shape[-1])
    i_full = valid_idx[i_sel]
    j_full = valid_idx[j_sel]
    r_cnt, s_cnt = int(i_sel.numel()), int(j_sel.numel())
    n_val = int(valid_idx.numel())

    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    w_ga = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()
    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out = w.w_output.to(device=dev, dtype=torch.float32)

    def _proj_side(sub: torch.Tensor, wg: torch.Tensor, wp: torch.Tensor) -> torch.Tensor:
        xn = layer_norm(sub, ln_s, ln_o, fast_variance=fast_variance)
        return (torch.sigmoid(linear(xn, wg).float()) * linear(xn, wp).float()).permute(2, 0, 1).contiguous()

    if outgoing:
        left = _proj_side(act.index_select(0, i_full).index_select(1, valid_idx), w_ga, w_pa)  # [C, R, N_val]
        right = _proj_side(act.index_select(0, j_full).index_select(1, valid_idx), w_gb, w_pb)  # [C, S, N_val]
    else:
        left = _proj_side(act.index_select(0, valid_idx).index_select(1, i_full).transpose(0, 1), w_gb, w_pb)
        right = _proj_side(act.index_select(0, valid_idx).index_select(1, j_full).transpose(0, 1), w_ga, w_pa)

    sub_ij = act.index_select(0, i_full).index_select(1, j_full)
    x_ij = layer_norm(sub_ij, ln_s, ln_o, fast_variance=fast_variance)
    out_gate = torch.sigmoid(linear(x_ij, w.w_gating.to(device=dev, dtype=dt)).float())  # [R, S, C]

    def _finish(raw_crs: torch.Tensor) -> torch.Tensor:
        return linear(layer_norm(raw_crs.permute(1, 2, 0), cs, co, fast_variance=fast_variance), w_out) * out_gate

    raw_ref = torch.bmm(left, right.transpose(1, 2))  # [C, R, S]
    upd_ref = _finish(raw_ref)

    # 1. Whole-channel pruning: drop bottom p% of channels c ranked by ||a[c]||_2 * ||b[c]||_2
    ch_score = torch.linalg.vector_norm(left.reshape(c, -1), dim=-1) * torch.linalg.vector_norm(
        right.reshape(c, -1), dim=-1
    )
    whole_channel: dict[str, Any] = {}
    for drop_f in (0.10, 0.25, 0.40, 0.50, 0.60):
        dk = f"{int(round(100 * drop_f))}"
        k_keep = max(1, int(round((1.0 - drop_f) * c)))
        keep_c = torch.zeros(c, device=dev, dtype=torch.bool)
        keep_c[torch.topk(ch_score, k=k_keep, largest=True).indices] = True
        rmse, cos = _rel_rmse_and_cos(_finish(raw_ref * keep_c[:, None, None].float()), upd_ref)
        whole_channel[dk] = {"rel_rmse": round(rmse, 5), "cos": round(cos, 6)}

    # 2. Per-channel k-column pruning: shrink GEMM K dimension per channel c independently!
    # Score(c, k) = ||a[c, :, k]||_2 * ||b[c, :, k]||_2
    k_col_score = torch.linalg.vector_norm(left, dim=1) * torch.linalg.vector_norm(right, dim=1)  # [C, N_val]
    per_channel_kcol: dict[str, Any] = {}
    for drop_f in (0.30, 0.50, 0.60, 0.70, 0.80):
        dk = f"{int(round(100 * drop_f))}"
        k_keep = max(1, int(round((1.0 - drop_f) * n_val)))
        top_k = torch.topk(k_col_score, k=k_keep, dim=-1, largest=True).indices  # [C, k_keep]
        l_k = torch.gather(left, 2, top_k[:, None, :].expand(c, r_cnt, k_keep))
        r_k = torch.gather(right, 2, top_k[:, None, :].expand(c, s_cnt, k_keep))
        rmse, cos = _rel_rmse_and_cos(_finish(torch.bmm(l_k, r_k.transpose(1, 2))), upd_ref)
        per_channel_kcol[dk] = {"rel_rmse": round(rmse, 5), "cos": round(cos, 6)}

    # 3. Hardware N:M structured sparsity along k (2:4 = native 2x Tensor Core throughput; 1:4 = 4x)
    l_24 = _apply_nm_sparsity(left, 2, 4)
    r_24 = _apply_nm_sparsity(right, 2, 4)
    l_14 = _apply_nm_sparsity(left, 1, 4)
    r_14 = _apply_nm_sparsity(right, 1, 4)
    nm_res = {}
    for name, la, rb in (
        ("2_4_left_only", l_24, right),
        ("2_4_both", l_24, r_24),
        ("1_4_left_only", l_14, right),
        ("1_4_both", l_14, r_14),
    ):
        rmse, cos = _rel_rmse_and_cos(_finish(torch.bmm(la, rb.transpose(1, 2))), upd_ref)
        nm_res[name] = {"rel_rmse": round(rmse, 5), "cos": round(cos, 6)}
    del l_24, r_24, l_14, r_14

    # 4. Per-(c, row) elementwise k pruning (B=1) and B=16/32 k-tile pruning per channel c independently!
    per_row_b1: dict[str, Any] = {}
    per_row_b16: dict[str, Any] = {}
    per_row_b32: dict[str, Any] = {}
    for drop_f in (0.50, 0.60, 0.70, 0.80, 0.90):
        dk = f"{int(round(100 * drop_f))}"
        k_keep = max(1, int(round((1.0 - drop_f) * n_val)))
        # Keep top-k elements in each (c, i) row of left AND each (c, j) row of right
        top_l = torch.topk(left.abs(), k=k_keep, dim=-1, largest=True).indices
        mask_l = torch.zeros_like(left, dtype=torch.bool).scatter_(-1, top_l, True)
        top_r = torch.topk(right.abs(), k=k_keep, dim=-1, largest=True).indices
        mask_r = torch.zeros_like(right, dtype=torch.bool).scatter_(-1, top_r, True)
        l_sp = torch.where(mask_l, left, torch.zeros_like(left))
        r_sp = torch.where(mask_r, right, torch.zeros_like(right))
        rmse_b, cos_b = _rel_rmse_and_cos(_finish(torch.bmm(l_sp, r_sp.transpose(1, 2))), upd_ref)
        rmse_l, cos_l = _rel_rmse_and_cos(_finish(torch.bmm(l_sp, right.transpose(1, 2))), upd_ref)
        per_row_b1[dk] = {
            "both_rmse": round(rmse_b, 5),
            "both_cos": round(cos_b, 6),
            "left_only_rmse": round(rmse_l, 5),
        }

    for tile, dst_map in ((16, per_row_b16), (32, per_row_b32)):
        lp, ng = _pad_last_zero_3d(left, tile)
        rp, _ = _pad_last_zero_3d(right, tile)
        l_gn = torch.linalg.vector_norm(lp.view(c, r_cnt, ng, tile), dim=-1)  # [C, R, G]
        r_gn = torch.linalg.vector_norm(rp.view(c, s_cnt, ng, tile), dim=-1)  # [C, S, G]
        for drop_f in (0.50, 0.60, 0.70, 0.80):
            dk = f"{int(round(100 * drop_f))}"
            kg = max(1, int(round((1.0 - drop_f) * ng)))
            tl_i = torch.topk(l_gn, k=kg, dim=-1, largest=True).indices
            ml_g = torch.zeros_like(l_gn, dtype=torch.bool).scatter_(-1, tl_i, True)
            ml = ml_g.unsqueeze(-1).expand(c, r_cnt, ng, tile).reshape(c, r_cnt, ng * tile)[..., :n_val]
            tr_i = torch.topk(r_gn, k=kg, dim=-1, largest=True).indices
            mr_g = torch.zeros_like(r_gn, dtype=torch.bool).scatter_(-1, tr_i, True)
            mr = mr_g.unsqueeze(-1).expand(c, s_cnt, ng, tile).reshape(c, s_cnt, ng * tile)[..., :n_val]
            l_sp = torch.where(ml, left, torch.zeros_like(left))
            r_sp = torch.where(mr, right, torch.zeros_like(right))
            rmse_b, cos_b = _rel_rmse_and_cos(_finish(torch.bmm(l_sp, r_sp.transpose(1, 2))), upd_ref)
            rmse_l, _ = _rel_rmse_and_cos(_finish(torch.bmm(l_sp, right.transpose(1, 2))), upd_ref)
            dst_map[dk] = {
                "both_rmse": round(rmse_b, 5),
                "both_cos": round(cos_b, 6),
                "left_only_rmse": round(rmse_l, 5),
            }

    return {
        "whole_channel": whole_channel,
        "per_channel_kcol": per_channel_kcol,
        "nm_structured": nm_res,
        "per_row_b1": per_row_b1,
        "per_row_b16": per_row_b16,
        "per_row_b32": per_row_b32,
    }


# ------------------------------------------------------------------ Part 100B: Anchor-Seeded Online Tile-Skip FlashAttention


if _HAS_TRITON:
    LOG2_E = tl.constexpr(kconst.LOG2_E)
    FLOAT32_MIN = tl.constexpr(kconst.FLOAT32_MIN)

    @triton.jit
    def _step_online_tile(
        q, m_i, l_i, acc,
        K, V, BIAS, MASK,
        b, h, offs_q, offs_k, offs_d, q_valid, k_valid, d_valid,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        sbb, sbh, sbq, sbk,
        smb, smk,
        qk_scale, add_mask, tau_log2,
        HAS_BIAS: tl.constexpr, HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr,
        IEEE: tl.constexpr, EVEN_K: tl.constexpr, CHECK_SKIP: tl.constexpr,
    ):
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                    mask=k_valid[:, None] & d_valid[None, :], other=0.0)
        if IEEE:
            s = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            s = tl.dot(q, tl.trans(k))
        s = s * qk_scale
        if HAS_BIAS:
            s += tl.load(BIAS + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                         mask=q_valid[:, None] & k_valid[None, :], other=0.0).to(tl.float32) * LOG2_E
        if HAS_MASK:
            keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
            if ADDITIVE:
                s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
            else:
                s = tl.where(keep[None, :], s, FLOAT32_MIN)
        if not EVEN_K:
            s = tl.where(k_valid[None, :], s, float("-inf"))

        m_blk = tl.max(s, 1)
        if CHECK_SKIP:
            diff = tl.where(q_valid, m_blk - m_i, float("-inf"))
            skip_tile = tl.max(diff, 0) < -tau_log2
            if not skip_tile:
                m_new = tl.maximum(m_i, m_blk)
                p = tl.exp2(s - m_new[:, None])
                alpha = tl.exp2(m_i - m_new)
                l_i = l_i * alpha + tl.sum(p, 1)
                v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                            mask=k_valid[:, None] & d_valid[None, :], other=0.0)
                if IEEE:
                    pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
                else:
                    pv = tl.dot(p.to(v.dtype), v)
                acc = acc * alpha[:, None] + pv
                m_i = m_new
            skipped = tl.where(skip_tile, 1, 0)
        else:
            m_new = tl.maximum(m_i, m_blk)
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                        mask=k_valid[:, None] & d_valid[None, :], other=0.0)
            if IEEE:
                pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                pv = tl.dot(p.to(v.dtype), v)
            acc = acc * alpha[:, None] + pv
            m_i = m_new
            skipped = 0
        return m_i, l_i, acc, skipped

    @triton.jit(do_not_specialize=["B", "row_offset", "q_offset"])
    def _flash_fwd_online_skip(
        Q, K, V, BIAS, MASK, OUT, COUNTER,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        sbb, sbh, sbq, sbk,
        smb, smk,
        sob, soh, sot, sod,
        H, TQ, TK, scale, mask_value, tau_log2, B, row_offset, q_offset,
        D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr, HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr, IEEE: tl.constexpr,
        EVEN_K: tl.constexpr, HAS_COUNTER: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        q_valid = offs_q < TQ
        d_valid = (offs_d < D) | (D == BLOCK_D)

        q = tl.load(Q + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                    mask=q_valid[:, None] & d_valid[None, :], other=0.0)
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
        qk_scale = scale * LOG2_E
        add_mask = mask_value * LOG2_E

        # Pre-seed m_i on the two moving 2D attention sinks: covalent diagonal k=j and anchor k=i.
        max_tile = ((TK - 1) // BLOCK_K) * BLOCK_K
        k_diag = tl.minimum(((q_offset + pid_q * BLOCK_Q) // BLOCK_K) * BLOCK_K, max_tile)
        if row_offset >= 0:
            k_sink = tl.minimum((((row_offset + b.to(tl.int32)) // BLOCK_K) * BLOCK_K), max_tile)
        else:
            k_sink = k_diag

        offs_kd = (k_diag + tl.arange(0, BLOCK_K)).to(tl.int64)
        kv_d = (offs_kd < TK) | EVEN_K
        m_i, l_i, acc, _ = _step_online_tile(
            q, m_i, l_i, acc, K, V, BIAS, MASK, b, h, offs_q, offs_kd, offs_d, q_valid, kv_d, d_valid,
            skb, skh, skt, skd, svb, svh, svt, svd, sbb, sbh, sbq, sbk, smb, smk,
            qk_scale, add_mask, tau_log2, HAS_BIAS, HAS_MASK, ADDITIVE, IEEE, EVEN_K, False,
        )
        n_total = 1
        n_skip = 0

        if k_sink != k_diag:
            offs_ks = (k_sink + tl.arange(0, BLOCK_K)).to(tl.int64)
            kv_s = (offs_ks < TK) | EVEN_K
            m_i, l_i, acc, _ = _step_online_tile(
                q, m_i, l_i, acc, K, V, BIAS, MASK, b, h, offs_q, offs_ks, offs_d, q_valid, kv_s, d_valid,
                skb, skh, skt, skd, svb, svh, svt, svd, sbb, sbh, sbq, sbk, smb, smk,
                qk_scale, add_mask, tau_log2, HAS_BIAS, HAS_MASK, ADDITIVE, IEEE, EVEN_K, False,
            )
            n_total += 1

        for start in range(0, TK, BLOCK_K):
            if (start != k_diag) and (start != k_sink):
                offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
                k_valid = (offs_k < TK) | EVEN_K
                m_i, l_i, acc, sk = _step_online_tile(
                    q, m_i, l_i, acc, K, V, BIAS, MASK, b, h, offs_q, offs_k, offs_d, q_valid, k_valid, d_valid,
                    skb, skh, skt, skd, svb, svh, svt, svd, sbb, sbh, sbq, sbk, smb, smk,
                    qk_scale, add_mask, tau_log2, HAS_BIAS, HAS_MASK, ADDITIVE, IEEE, EVEN_K, True,
                )
                n_total += 1
                n_skip += sk

        out = acc / l_i[:, None]
        tl.store(OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                 out.to(OUT.dtype.element_ty), mask=q_valid[:, None] & d_valid[None, :])
        if HAS_COUNTER:
            zero64 = tl.full((), 0, tl.int64)
            tl.atomic_add(COUNTER + 0, zero64 + n_skip)
            tl.atomic_add(COUNTER + 1, zero64 + n_total)


@torch.no_grad()
def ref_online_skip_attention(
    q: torch.Tensor,  # [B, H, TQ, D]
    k: torch.Tensor,  # [B, H, TK, D]
    v: torch.Tensor,  # [B, H, TK, D]
    *,
    bias: torch.Tensor | None = None,  # [B, H, TQ, TK]
    key_mask: torch.Tensor | None = None,  # [B, TK]
    scale: float,
    mask_mode: str = "where",
    mask_value: float = 1e9,
    tau: float = 8.0,
    row_offset: int = -1,
    q_offset: int = 0,
    block_q: int = 16,
    block_k: int = 32,
) -> tuple[torch.Tensor, int, int]:
    """Exact PyTorch reference matching ``_flash_fwd_online_skip`` (used for CPU tests & fallback)."""
    b_sz, h_cnt, tq, d = q.shape
    tk = int(k.shape[2])
    out = torch.empty_like(q)
    n_skip = 0
    n_total = 0
    max_tile = ((tk - 1) // block_k) * block_k

    qf, kf, vf = q.float(), k.float(), v.float()
    bf = bias.float() if bias is not None else None
    km = (key_mask != 0) if key_mask is not None else None

    def _tile_scores(b_i: int, h_i: int, q0: int, q1: int, k0: int, k1: int) -> torch.Tensor:
        s = torch.matmul(qf[b_i, h_i, q0:q1], kf[b_i, h_i, k0:k1].T) * float(scale)
        if bf is not None:
            s = s + bf[b_i, h_i, q0:q1, k0:k1]
        if km is not None:
            keep = km[b_i, k0:k1]
            if mask_mode == "additive":
                s = s - float(mask_value) * (1.0 - keep.float())[None, :]
            else:
                s = torch.where(keep[None, :], s, torch.full_like(s, kconst.FLOAT32_MIN))
        return s

    for b_i in range(b_sz):
        for h_i in range(h_cnt):
            for q0 in range(0, tq, block_q):
                q1 = min(q0 + block_q, tq)
                k_diag = min(((q_offset + q0) // block_k) * block_k, max_tile)
                k_sink = min(((row_offset + b_i) // block_k) * block_k, max_tile) if row_offset >= 0 else k_diag

                m_i = torch.full((q1 - q0,), float("-inf"), device=q.device, dtype=torch.float32)
                l_i = torch.zeros((q1 - q0,), device=q.device, dtype=torch.float32)
                acc = torch.zeros((q1 - q0, d), device=q.device, dtype=torch.float32)

                seed_tiles = [k_diag] if k_sink == k_diag else [k_diag, k_sink]
                for st in seed_tiles:
                    k1 = min(st + block_k, tk)
                    s = _tile_scores(b_i, h_i, q0, q1, st, k1)
                    m_new = torch.maximum(m_i, s.max(dim=-1).values)
                    p = torch.exp(s - m_new[:, None])
                    alpha = torch.exp(m_i - m_new)
                    l_i = l_i * alpha + p.sum(dim=-1)
                    acc = acc * alpha[:, None] + torch.matmul(p, vf[b_i, h_i, st:k1])
                    m_i = m_new
                    n_total += 1

                for st in range(0, tk, block_k):
                    if st == k_diag or st == k_sink:
                        continue
                    k1 = min(st + block_k, tk)
                    s = _tile_scores(b_i, h_i, q0, q1, st, k1)
                    m_blk = s.max(dim=-1).values
                    n_total += 1
                    if float((m_blk - m_i).max().item()) < -float(tau):
                        n_skip += 1
                        continue
                    m_new = torch.maximum(m_i, m_blk)
                    p = torch.exp(s - m_new[:, None])
                    alpha = torch.exp(m_i - m_new)
                    l_i = l_i * alpha + p.sum(dim=-1)
                    acc = acc * alpha[:, None] + torch.matmul(p, vf[b_i, h_i, st:k1])
                    m_i = m_new

                out[b_i, h_i, q0:q1] = (acc / l_i[:, None]).to(q.dtype)
    return out, n_skip, n_total


@torch.no_grad()
def launch_online_skip_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_mode: str = "where",
    mask_value: float = 1e9,
    tau: float = 8.0,
    row_offset: int = -1,
    q_offset: int = 0,
    out: torch.Tensor | None = None,
    counter: torch.Tensor | None = None,
    block_q: int = 16,
    block_k: int = 32,
) -> torch.Tensor:
    """Launch ``_flash_fwd_online_skip`` on CUDA via Triton (or PyTorch ref on CPU)."""
    b_sz, h_cnt, tq, d = q.shape
    tk = int(k.shape[2])
    eff_scale = (d**-0.5) if scale is None else float(scale)
    if out is None:
        out = torch.empty((b_sz, h_cnt, tq, d), device=q.device, dtype=q.dtype)
    if (not q.is_cuda) or (not _HAS_TRITON):
        res, sk, tot = ref_online_skip_attention(
            q, k, v, bias=bias, key_mask=key_mask, scale=eff_scale, mask_mode=mask_mode,
            mask_value=mask_value, tau=tau, row_offset=row_offset, q_offset=q_offset,
            block_q=block_q, block_k=block_k,
        )
        out.copy_(res)
        if counter is not None:
            counter[0] += sk
            counter[1] += tot
        return out

    block_d = max(kconst.DOT_MIN_SIZE, triton.next_power_of_2(d))
    num_stages = 2 if q.dtype == torch.float32 else 3
    num_warps = 4
    bias_arg = bias if bias is not None else q
    bias_strides = bias.stride() if bias is not None else (0, 0, 0, 0)
    mask_arg = key_mask if key_mask is not None else q
    if key_mask is not None and key_mask.dtype == torch.bool:
        mask_arg = key_mask.to(torch.uint8)
    mask_strides = mask_arg.stride() if key_mask is not None else (0, 0)
    cnt_arg = counter if counter is not None else out

    grid = (triton.cdiv(tq, block_q), b_sz * h_cnt)
    _flash_fwd_online_skip[grid](
        q, k, v, bias_arg, mask_arg, out, cnt_arg,
        *q.stride(), *k.stride(), *v.stride(), *bias_strides, *mask_strides, *out.stride(),
        h_cnt, tq, tk, eff_scale, float(mask_value), float(tau) * kconst.LOG2_E,
        b_sz, int(row_offset), int(q_offset),
        D=d, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_K=block_k,
        HAS_BIAS=bias is not None, HAS_MASK=key_mask is not None,
        ADDITIVE=(mask_mode == "additive"), IEEE=(q.dtype == torch.float32 and not attention_ops._tf32_allowed()),
        EVEN_K=(tk % block_k == 0), HAS_COUNTER=(counter is not None),
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


# ------------------------------------------------------------------ L3 Online-Skip Fold Patcher


@contextlib.contextmanager
def patch_gate100_online_skip(model_name: str, *, tau: float, device: torch.device):
    """Patch Trunk ``TriAttn`` and Diffusion ``TokenAttn`` to execute ``_flash_fwd_online_skip``."""
    orig_pf = trunk_gpu.pairformer_stack
    orig_ta_update = triangle_ops.TriangleAttentionBands.update

    trunk_cnt = torch.zeros(2, device=device, dtype=torch.int64)
    diff_cnt = torch.zeros(2, device=device, dtype=torch.int64)
    state: dict[str, Any] = {
        "in_main_pf": False,
        "in_diff_transformer": False,
        "trunk_cnt": trunk_cnt,
        "diff_cnt": diff_cnt,
    }

    @torch.no_grad()
    def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        prev = state["in_main_pf"]
        state["in_main_pf"] = True
        try:
            return orig_pf(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )
        finally:
            state["in_main_pf"] = prev

    @torch.no_grad()
    def w_ta_update(self, rows, start: int, bias, *, transpose: bool) -> None:
        if not state["in_main_pf"]:
            return orig_ta_update(self, rows, start, bias, transpose=transpose)
        heads, dim, hd = self.heads, self.dim, self.hd
        band = rows.shape[1] if transpose else rows.shape[0]
        n = rows.shape[0] if transpose else rows.shape[1]

        def by_head(t):
            t = t.unflatten(-1, (heads, dim))
            return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

        from src.kernels.fused_linear import gated_projection, layer_norm_linear

        proj = layer_norm_linear(
            rows, self.w.norm_scale, self.w.norm_offset, self.w_qkvg,
            fast_variance=self.fast_variance, backend=self.backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=rows.dtype)
        key_mask = self.key_mask
        if transpose and not self.key_mask_swapped:
            key_mask = key_mask.transpose(0, 1)
            if self.batch_group is not None:
                if self._key_mask_columns is None:
                    self._key_mask_columns = key_mask.contiguous()
                key_mask = self._key_mask_columns
        bias_use = bias
        if transpose and not self.bias_from_untransposed and bias is not self._prepared_transposed_bias:
            bias_use = bias.transpose(-1, -2)

        launch_online_skip_attention(
            by_head(q), by_head(k), by_head(v),
            bias=bias_use[None].expand(band, heads, n, n),
            key_mask=key_mask[start : start + band],
            scale=dim**-0.5,
            mask_mode=self.mask_mode,
            mask_value=kconst.ADDITIVE_MASK_VALUE,
            tau=tau,
            row_offset=int(start),
            out=by_head(out),
            counter=trunk_cnt,
        )
        gated_projection(out, gate, self.w_out, residual=rows, out=rows, backend=self.backend)
        del proj, q, k, v, gate, out

    patches: list[tuple[Any, str, Any]] = [
        (trunk_gpu, "pairformer_stack", w_pf),
        (triangle_ops.TriangleAttentionBands, "update", w_ta_update),
    ]

    if model_name == "af3":
        orig_dt = af3_diff.diffusion_transformer
        orig_fsa = attention_ops.flash_self_attention

        @torch.no_grad()
        def w_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs):
            prev = state["in_diff_transformer"]
            state["in_diff_transformer"] = True
            try:
                return orig_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs)
            finally:
                state["in_diff_transformer"] = prev

        @torch.no_grad()
        def w_fsa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
            if not state["in_diff_transformer"]:
                return orig_fsa(
                    q, k, v, mask, pair_logits, backend,
                    mask_mode=mask_mode, bias_rows=bias_rows, query_band_rows=query_band_rows,
                )
            tokens, heads = int(q.shape[-3]), int(q.shape[-2])
            dim = int(q.shape[-1])
            lead = q.shape[:-3]
            orig_v_dtype = v.dtype
            qh = q.reshape(-1, tokens, heads, dim).permute(0, 2, 1, 3).contiguous()
            kh = k.reshape(-1, tokens, heads, dim).permute(0, 2, 1, 3).contiguous()
            vh = v.float().reshape(-1, tokens, heads, dim).permute(0, 2, 1, 3).contiguous()
            b_flat = int(qh.shape[0])
            km = (mask != 0).reshape(-1, tokens)
            if km.shape[0] == 1 and b_flat > 1:
                km = km.expand(b_flat, tokens)
            if isinstance(pair_logits, torch.Tensor):
                b_exp = pair_logits[None].expand(b_flat, heads, tokens, tokens)
                out_h = launch_online_skip_attention(
                    qh, kh, vh, bias=b_exp, key_mask=km, scale=1.0, mask_mode=mask_mode,
                    mask_value=kconst.ADDITIVE_MASK_VALUE, tau=tau, row_offset=-1, q_offset=0, counter=diff_cnt,
                )
            elif bias_rows is not None:
                q_band = int(query_band_rows or 64)
                out_h = torch.empty_like(qh)
                for r0 in range(0, tokens, q_band):
                    r1 = min(r0 + q_band, tokens)
                    b_sub = bias_rows(slice(r0, r1))  # [H, r1-r0, TK]
                    out_h[:, :, r0:r1, :] = launch_online_skip_attention(
                        qh[:, :, r0:r1, :], kh, vh,
                        bias=b_sub[None].expand(b_flat, heads, r1 - r0, tokens),
                        key_mask=km, scale=1.0, mask_mode=mask_mode,
                        mask_value=kconst.ADDITIVE_MASK_VALUE, tau=tau, row_offset=-1, q_offset=r0, counter=diff_cnt,
                    )
                    del b_sub
            else:
                return orig_fsa(
                    q, k, v, mask, pair_logits, backend,
                    mask_mode=mask_mode, bias_rows=bias_rows, query_band_rows=query_band_rows,
                )
            return out_h.permute(0, 2, 1, 3).reshape(*lead, tokens, heads * dim).to(orig_v_dtype)

        patches.extend([
            (af3_diff, "diffusion_transformer", w_af3_dt),
            (attention_ops, "flash_self_attention", w_fsa),
        ])
    else:
        orig_tt = boltz2_dm.token_transformer
        orig_apb = boltz2_atom.attention_pair_bias

        @torch.no_grad()
        def w_b2_tt(p, a, s, cond, mask, *args, **kwargs):
            prev = state["in_diff_transformer"]
            state["in_diff_transformer"] = True
            try:
                return orig_tt(p, a, s, cond, mask, *args, **kwargs)
            finally:
                state["in_diff_transformer"] = prev

        @torch.no_grad()
        def w_b2_apb(p, s, bias, key_mask, k_in, *, num_heads: int, multiplicity: int = 1, attention_backend: str = "torch"):
            if (not state["in_diff_transformer"]) or (not isinstance(bias, torch.Tensor)):
                return orig_apb(
                    p, s, bias, key_mask, k_in,
                    num_heads=num_heads, multiplicity=multiplicity, attention_backend=attention_backend,
                )
            batch, width = int(s.shape[0]), int(s.shape[-1])
            head_dim = width // int(num_heads)
            q = boltz2_atom._linear(p, "proj_q", s, bias=True).view(batch, -1, num_heads, head_dim)
            k = boltz2_atom._linear(p, "proj_k", k_in).view(batch, -1, num_heads, head_dim)
            v = boltz2_atom._linear(p, "proj_v", k_in).view(batch, -1, num_heads, head_dim)
            g = torch.sigmoid(boltz2_atom._linear(p, "proj_g", s))
            qh = q.permute(0, 2, 1, 3).contiguous()
            kh = k.permute(0, 2, 1, 3).contiguous()
            vh = v.permute(0, 2, 1, 3).contiguous()
            b_perm = bias.permute(0, 3, 1, 2)  # [B, H, Q, K]
            if b_perm.shape[0] == 1 and batch > 1:
                b_perm = b_perm.expand(batch, -1, -1, -1)
            elif b_perm.shape[0] != batch:
                b_perm = b_perm.repeat_interleave(multiplicity, dim=0)
            km = (key_mask != 0)
            out_h = launch_online_skip_attention(
                qh, kh, vh, bias=b_perm, key_mask=km, scale=head_dim**-0.5,
                mask_mode="additive", mask_value=boltz2_atom.ATTENTION_MASK_VALUE,
                tau=tau, row_offset=-1, counter=diff_cnt,
            )
            o = out_h.permute(0, 2, 1, 3).to(v.dtype).reshape(batch, -1, width)
            return boltz2_atom._linear(p, "proj_o", g * o)

        patches.extend([
            (boltz2_dm, "token_transformer", w_b2_tt),
            (boltz2_atom, "attention_pair_bias", w_b2_apb),
        ])

    with _patched_attrs(patches):
        yield state


# ------------------------------------------------------------------ Stage Drivers


def _mean(vals: Sequence[float]) -> float:
    return round(float(sum(vals) / len(vals)), 4) if vals else 0.0


def _render_audit_report(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 100A: Concept 2 TriMul GLU Activation & Outer Output-Gate Sparsity Audit",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}` | Case: `{doc.get('case')}`",
        "",
    ]
    for model_name, mdoc in (doc.get("models") or {}).items():
        tm = mdoc.get("trimul_summary") or {}
        ta = mdoc.get("triattn_summary") or {}
        lines.extend([
            f"## {model_name.upper()} (wall `{mdoc.get('wall_s')} s`)",
            "",
            f"- `TriMul` GLU stats: `{tm.get('glu_stats')}`",
            f"- `TriMul` outer `(i,j)` gate RMS dist: `{tm.get('out_gate_rms_dist')}`",
            f"- `TriAttn` outer `(i,j)` pair gate RMS dist: `{ta.get('pair_gate_rms_dist')}`",
            f"- `TriAttn` per-head `(i,j,h)` gate RMS dist: `{ta.get('head_gate_rms_dist')}`",
            "",
            "### 1. `TriMul` `k`-Tile Pruning (`B=32`, Mean Over 8 Blocks x Out/In)",
            "",
            "| Drop % | Cauchy-Schwarz Joint RMSE (Cos) | Single-Side `a`-Norm RMSE (Cos) |",
            "| ---: | :--- | :--- |",
        ])
        kt32 = (tm.get("k_tile_pruning") or {}).get("32") or {}
        for drop_f in TRIMUL_DROP_FRACS:
            dk = f"{int(round(100 * drop_f))}"
            j_row = (kt32.get("joint_cauchy_schwarz") or {}).get(dk) or {}
            l_row = (kt32.get("left_row_norm_only") or {}).get(dk) or {}
            lines.append(
                f"| `{dk}%` | `{j_row.get('rel_rmse', 0):.4f}` (`{j_row.get('cos', 0):.5f}`) | "
                f"`{l_row.get('rel_rmse', 0):.4f}` (`{l_row.get('cos', 0):.5f}`) |"
            )

        lines.extend([
            "",
            "### 2. Outer `(i, j)` Output-Gate Pruning (Zero `O(N)` Work on Skipped Pairs)",
            "",
            "| Drop % | `TriMul` Pair Gate RMSE (Cos) | `TriAttn` Pair Gate RMSE (Cos) | `TriAttn` Per-Head Gate RMSE (Cos) |",
            "| ---: | :--- | :--- | :--- |",
        ])
        for drop_f in OUTGATE_DROP_FRACS:
            dk = f"{int(round(100 * drop_f))}"
            tmo = (tm.get("out_gate_pair_pruning") or {}).get(dk) or {}
            tap = (ta.get("pair_pruning") or {}).get(dk) or {}
            tah = (ta.get("head_pruning") or {}).get(dk) or {}
            lines.append(
                f"| `{dk}%` | `{tmo.get('rel_rmse', 0):.4f}` (`{tmo.get('cos', 0):.5f}`) | "
                f"`{tap.get('rel_rmse', 0):.4f}` (`{tap.get('cos', 0):.5f}`) | "
                f"`{tah.get('rel_rmse', 0):.4f}` (`{tah.get('cos', 0):.5f}`) |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_stage_audit_gates(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    case = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])[0]
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    doc: dict[str, Any] = {
        "gate": "gate100a_trimul_and_outgate_audit",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "case": case.name,
        "seed": int(args.seed),
        "models": {},
    }

    for model_name in models:
        bpath = case.batch_for(model_name)
        assert bpath is not None
        wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
        assert wpath is not None
        recycles = 10 if model_name == "af3" else 3
        ns = argparse.Namespace(
            model=model_name, weights=args.weights, backend=args.backend,
            seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
        )
        params, config = e2e_driver._load_model_params(ns, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
        if model_name == "af3":
            valid_idx = torch.nonzero(batch["seq_mask"].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
            asym_raw = batch["asym_id"][valid_idx]
        else:
            valid_idx = torch.nonzero(batch["token_pad_mask"][0].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
            asym_raw = batch["asym_id"][0][valid_idx]

        chain_ids, _ = gate99.build_chain_partition(asym_raw)
        sub_ids, sub_sizes = gate99.build_subdomain_partition(chain_ids)
        i_sel = gate99.stratified_domain_indices(sub_ids, 128).to(device)
        j_sel = gate99.stratified_domain_indices(sub_ids, 128).to(device)
        r_sel = gate99.stratified_domain_indices(sub_ids, min(24, max(len(sub_sizes), 16))).to(device)
        q_sel = gate99.stratified_domain_indices(sub_ids, 128).to(device)

        orig_pf = trunk_gpu.pairformer_stack
        orig_tm = trunk_gpu.triangle_multiplication
        orig_ta = trunk_gpu.triangle_attention
        st: dict[str, Any] = {"pf_pass": 0, "in_final": False, "blk": -1, "targets": set(), "tm": [], "ta": []}

        @torch.no_grad()
        def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
            if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
                return orig_pf(
                    blocks, pair, single, pair_mask, seq_mask,
                    policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                )
            p_i = int(st["pf_pass"])
            st["pf_pass"] = p_i + 1
            if p_i != recycles:
                return orig_pf(
                    blocks, pair, single, pair_mask, seq_mask,
                    policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                )
            st["in_final"] = True
            st["targets"] = set(gate93.select_triattn_sample_blocks(len(blocks)))
            pw = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
            sw = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
            try:
                for b_idx, blk_w in enumerate(blocks):
                    st["blk"] = b_idx
                    pw, sw = trunk_gpu._pairformer_iteration(
                        blk_w, pw, pair_mask, sw, seq_mask, policy, conventions, extra_logit_bias
                    )
            finally:
                st["in_final"] = False
            return pw, sw

        @torch.no_grad()
        def w_tm(w, act, pair_mask, *, outgoing: bool, policy, conventions):
            if st["in_final"] and int(st["blk"]) in st["targets"]:
                met = evaluate_trimul_gate_sparsity(
                    act, w, valid_idx, i_sel, j_sel,
                    outgoing=outgoing, fast_variance=bool(conventions.triangle_multiplication_fast_variance),
                )
                met["block_idx"] = int(st["blk"])
                met["direction"] = "out" if outgoing else "in"
                st["tm"].append(met)
            return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

        @torch.no_grad()
        def w_ta(w, act, pair_mask, *, transpose: bool, policy, conventions):
            if st["in_final"] and int(st["blk"]) in st["targets"]:
                sub = gate99.extract_triattn_subgrid(
                    act, w, valid_idx, r_sel, q_sel, transpose=transpose, conventions=conventions
                )
                met = evaluate_triattn_outgate_sparsity(
                    sub["q_sub"], sub["k_full"], sub["v_full"], sub["gate_sub"], sub["bias_sub"], w.output,
                    scale=float(sub["q_sub"].shape[-1]) ** -0.5,
                )
                met["block_idx"] = int(st["blk"])
                met["direction"] = "end" if transpose else "start"
                st["ta"].append(met)
                del sub
            return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

        t0 = time.perf_counter()
        with _patched_attrs([
            (trunk_gpu, "pairformer_stack", w_pf),
            (trunk_gpu, "triangle_multiplication", w_tm),
            (trunk_gpu, "triangle_attention", w_ta),
        ]):
            gate99._run_trunk_only(
                model_name, params, config, batch, recycles=recycles, backend=args.backend,
                seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = time.perf_counter() - t0

        # Aggregate means across sampled blocks
        tm_obs = st["tm"]
        ta_obs = st["ta"]
        tm_sum: dict[str, Any] = {
            "count": len(tm_obs),
            "glu_stats": {k: _mean([x["glu_stats"][k] for x in tm_obs]) for k in tm_obs[0]["glu_stats"]} if tm_obs else {},
            "out_gate_rms_dist": {k: _mean([x["out_gate_rms_dist"][k] for x in tm_obs]) for k in tm_obs[0]["out_gate_rms_dist"]} if tm_obs else {},
            "out_gate_pair_pruning": {
                f"{int(round(100*d))}": {
                    "rel_rmse": _mean([x["out_gate_pair_pruning"][f"{int(round(100*d))}"]["rel_rmse"] for x in tm_obs]),
                    "cos": _mean([x["out_gate_pair_pruning"][f"{int(round(100*d))}"]["cos"] for x in tm_obs]),
                }
                for d in OUTGATE_DROP_FRACS
            } if tm_obs else {},
            "k_tile_pruning": {
                str(tile): {
                    mode: {
                        f"{int(round(100*d))}": {
                            "rel_rmse": _mean([x["k_tile_pruning"][str(tile)][mode][f"{int(round(100*d))}"]["rel_rmse"] for x in tm_obs]),
                            "cos": _mean([x["k_tile_pruning"][str(tile)][mode][f"{int(round(100*d))}"]["cos"] for x in tm_obs]),
                        }
                        for d in TRIMUL_DROP_FRACS
                    }
                    for mode in ("joint_cauchy_schwarz", "left_row_norm_only")
                }
                for tile in TILE_SIZES_K
            } if tm_obs else {},
        }
        ta_sum: dict[str, Any] = {
            "count": len(ta_obs),
            "pair_gate_rms_dist": {k: _mean([x["pair_gate_rms_dist"][k] for x in ta_obs]) for k in ta_obs[0]["pair_gate_rms_dist"]} if ta_obs else {},
            "head_gate_rms_dist": {k: _mean([x["head_gate_rms_dist"][k] for x in ta_obs]) for k in ta_obs[0]["head_gate_rms_dist"]} if ta_obs else {},
            "pair_pruning": {
                f"{int(round(100*d))}": {
                    "rel_rmse": _mean([x["pair_pruning"][f"{int(round(100*d))}"]["rel_rmse"] for x in ta_obs]),
                    "cos": _mean([x["pair_pruning"][f"{int(round(100*d))}"]["cos"] for x in ta_obs]),
                }
                for d in OUTGATE_DROP_FRACS
            } if ta_obs else {},
            "head_pruning": {
                f"{int(round(100*d))}": {
                    "rel_rmse": _mean([x["head_pruning"][f"{int(round(100*d))}"]["rel_rmse"] for x in ta_obs]),
                    "cos": _mean([x["head_pruning"][f"{int(round(100*d))}"]["cos"] for x in ta_obs]),
                }
                for d in OUTGATE_DROP_FRACS
            } if ta_obs else {},
        }
        doc["models"][model_name] = {
            "tokens": int(tokens_actual),
            "wall_s": round(wall_s, 2),
            "trimul_summary": tm_sum,
            "triattn_summary": ta_sum,
            "trimul_obs": tm_obs,
            "triattn_obs": ta_obs,
        }
        print(f"[Gate100A] DONE {model_name}: wall={wall_s:.1f}s", flush=True)
        del params, config, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bench_driver._write_json_atomic(out_dir / "gate100a_summary.json", doc)
    (out_dir / "gate100a_report.md").write_text(_render_audit_report(doc), encoding="utf-8")
    return doc


def _run_worker_l3(args: argparse.Namespace) -> int:
    model_name = args.worker_model
    arm_name = args.worker_arm
    if arm_name not in ARM_TAU_MAP:
        raise ValueError(f"unknown Gate 100 L3 arm {arm_name!r}; expected one of {sorted(ARM_TAU_MAP)}")
    tau = ARM_TAU_MAP[arm_name]
    dir_arm = gate83._dir_arm_label(arm_name)
    device = torch.device(args.device)
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        rec_old = json.loads(record_path.read_text(encoding="utf-8"))
        if (
            st.get("status") == "fit"
            and st.get("arm") == arm_name
            and rec_old.get("status") == "fit"
            and (rec_old.get("structures") or {}).get("structure_root")
        ):
            print(f"[Gate100B] RESUME hit {model_name}/{arm_name}", flush=True)
            return 0

    wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
    assert wpath is not None
    ns = argparse.Namespace(
        model=model_name, weights=args.weights, backend=args.backend,
        seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
    )
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
    tracker = e2e_driver._PhaseTracker(device)
    t0 = time.perf_counter()
    tracker.start_run()
    with patch_gate100_online_skip(model_name, tau=tau, device=device) as pstate:
        out = gate79._run_fold_forward(
            model_name, params, config, batch, ns,
            recycles=int(args.recycles), steps=int(args.steps), samples=int(args.samples), tracker=tracker,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    coords = e2e_driver._extract_coords(model_name, out)
    if not bool(coords.isfinite().all().item()):
        raise ValueError(f"nonfinite coordinates in Gate 100B ({model_name}/{arm_name})")

    tk_sk, tk_tot = int(pstate["trunk_cnt"][0].item()), int(pstate["trunk_cnt"][1].item())
    df_sk, df_tot = int(pstate["diff_cnt"][0].item()), int(pstate["diff_cnt"][1].item())
    skip_telemetry = {
        "tau": tau,
        "trunk_skipped_tiles": tk_sk,
        "trunk_total_tiles": tk_tot,
        "trunk_skip_frac": round(tk_sk / max(tk_tot, 1), 4),
        "diff_skipped_tiles": df_sk,
        "diff_total_tiles": df_tot,
        "diff_skip_frac": round(df_sk / max(df_tot, 1), 4),
    }

    pdb_id = args.worker_pdb_id or (args.worker_case.split("_")[-1].upper() if args.worker_case else None)
    case_spec = bench_driver.CaseSpec(
        name=args.worker_case,
        pdb_id=pdb_id,
        tokens=int(args.worker_tokens) if int(args.worker_tokens) > 0 else int(tokens_actual),
        case_dir=Path(args.worker_batch).parent,
        af3_batch=Path(args.worker_batch) if model_name == "af3" else None,
        boltz2_batch=Path(args.worker_batch) if model_name == "boltz2" else None,
        openfold3_batch=None,
        reference_cif=Path(args.worker_ref_cif) if args.worker_ref_cif else None,
        fold_input=Path(args.worker_fold_input) if args.worker_fold_input else None,
    )
    struct_info = bench_driver.write_predicted_structures(
        model_name=model_name,
        case_name=case_spec.name,
        seed=int(args.seed),
        batch=batch,
        out=out,
        structures_dir=cell_dir / "structures",
        fold_input_path=case_spec.fold_input,
        top_coords_path=cell_dir / "top_coords.npz",
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    record = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate100b-{arm_name}",
        "resfold_commit": e2e_driver._git_commit(),
        "gate": "gate100b_l3",
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_name,
        "gate100_arm": arm_name,
        "status": "fit",
        "failure_class": None,
        "first_error_line": None,
        "coords_finite": True,
        "atoms": struct_info.get("real_atoms"),
        "backend": args.backend,
        "case": case_spec.name,
        "pdb_id": case_spec.pdb_id,
        "tokens": int(tokens_actual),
        "seed": int(args.seed),
        "samples": int(args.samples),
        "device": str(device),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "wall_s": round(wall_s, 4),
        "skip_telemetry": skip_telemetry,
        "structures": struct_info,
        "reference_cif": None if case_spec.reference_cif is None else str(case_spec.reference_cif),
        "fold_input": None if case_spec.fold_input is None else str(case_spec.fold_input),
        "timing": timing_summary([wall_s], warmup=False),
    }
    bench_driver._write_json_atomic(record_path, record)
    bench_driver._write_json_atomic(status_path, {"status": "fit", "arm": arm_name})
    print(
        f"[Gate100B] DONE {model_name}/{arm_name}: wall={wall_s:.1f}s "
        f"trunk_tile_skip={100*skip_telemetry['trunk_skip_frac']:.1f}% "
        f"diff_tile_skip={100*skip_telemetry['diff_skip_frac']:.1f}%",
        flush=True,
    )
    return 0


def run_stage_fold_l3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l3_folds")
    folds_dir.mkdir(parents=True, exist_ok=True)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_TAU_MAP:
            raise ValueError(f"unknown Gate 100 L3 arm {a!r}; expected one of {sorted(ARM_TAU_MAP)}")
    case = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])[0]

    runs: list[dict[str, Any]] = []
    for model_name in models:
        bpath = case.batch_for(model_name)
        assert bpath is not None
        recycles = 10 if model_name == "af3" else 3
        for arm_name in arms:
            dir_arm = gate83._dir_arm_label(arm_name)
            cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage", "worker_l3",
                "--worker-model", model_name,
                "--worker-arm", arm_name,
                "--worker-case", case.name,
                "--worker-pdb-id", str(case.pdb_id or ""),
                "--worker-tokens", str(int(case.tokens)),
                "--worker-batch", str(bpath),
                "--worker-cell-dir", str(cell_dir),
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
            ]
            if args.resume:
                cmd.append("--resume")
            if args.weights:
                cmd.extend(["--weights", args.weights])
            p = subprocess.run(cmd, check=False)
            runs.append({"model": model_name, "arm": arm_name, "rc": int(p.returncode), "cell_dir": str(cell_dir)})
            if p.returncode != 0:
                raise RuntimeError(f"worker_l3 failed for {model_name}/{arm_name} rc={p.returncode}")

    manifest = {"gate": "gate100b_fold", "commit": _git_head(), "runs": runs}
    bench_driver._write_json_atomic(out_dir / "gate100b_fold_manifest.json", manifest)
    return manifest


def run_stage_score_l3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l3_folds")
    ctrl_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else Path(DEFAULT_CTRL_FOLDS_DIR)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])
    seeds = [int(args.seed)]
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(gate83._dir_arm_label(a) for a in score_arms))
    stage_root = out_dir / "_score_stage_100b"
    src_map = gate97._stage_97b_folds_readonly(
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
    skip_summary: dict[str, Any] = {}
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            row["gate79_arm"] = rec.get("gate100_arm", rec.get("gate79_arm", row.get("arm")))
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            if rec.get("skip_telemetry"):
                skip_summary[f"{row['model']}/{row['gate79_arm']}"] = rec["skip_telemetry"]
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    doc = {
        **agg,
        "gate": "gate100b_score",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": models,
        "arms": score_arms,
        "cases": [c.name for c in cases],
        "skip_telemetry": skip_summary,
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(out_dir / "gate100b_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    if skip_summary:
        report += "\n## Hardware 16x32 Online Tile-Skip Telemetry\n\n"
        for k, v in sorted(skip_summary.items()):
            report += (
                f"- `{k}` (`tau={v['tau']}`): Trunk skip=**{100*v['trunk_skip_frac']:.1f}%** "
                f"(`{v['trunk_skipped_tiles']}/{v['trunk_total_tiles']}`), "
                f"Diffusion skip=**{100*v['diff_skip_frac']:.1f}%** "
                f"(`{v['diff_skipped_tiles']}/{v['diff_total_tiles']}`)\n"
            )
    (out_dir / "gate100b_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Deterministic CPU Self-Check


def run_stage_check() -> dict[str, Any]:
    """Verify Gate 100A TriMul/out-gate math and Gate 100B anchor-seeded online tile-skip exactness."""
    from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

    torch.manual_seed(100)
    # 1. Online tile-skip attention exactness (huge tau -> 0 diff vs dense; realistic sharp bias -> >50% skip, tiny RMSE)
    b_sz, h_cnt, n_val, d = 2, 4, 134, 32  # tail group (134 % 32 == 6)
    scale = d**-0.5
    q = torch.randn((b_sz, h_cnt, n_val, d)) * 0.25
    k = torch.randn((b_sz, h_cnt, n_val, d)) * 0.25
    v = torch.randn((b_sz, h_cnt, n_val, d))
    idx = torch.arange(n_val)
    near = (idx[:, None] - idx[None, :]).abs() <= 10
    bias = torch.where(near, torch.full((n_val, n_val), 12.0), torch.full((n_val, n_val), -12.0))[None, None].expand(
        b_sz, h_cnt, n_val, n_val
    ).clone()
    km = torch.ones((b_sz, n_val), dtype=torch.bool)
    km[:, -4:] = False

    # Dense exact reference
    s_ref = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale + bias
    s_ref = torch.where(km[:, None, None, :], s_ref, torch.full_like(s_ref, kconst.FLOAT32_MIN))
    p_ref = torch.softmax(s_ref - s_ref.max(dim=-1, keepdim=True).values, dim=-1)
    o_dense = torch.einsum("bhqk,bhkd->bhqd", p_ref, v)

    # tau = 1e6 -> zero skips, bit-close to dense
    o_exact, sk0, tot0 = ref_online_skip_attention(
        q, k, v, bias=bias, key_mask=km, scale=scale, mask_mode="where", tau=1e6, row_offset=32
    )
    assert sk0 == 0 and tot0 > 0
    max_diff = float((o_exact - o_dense).abs().max().item())
    assert max_diff < 1e-5, f"online-skip huge-tau mismatch: {max_diff}"

    # tau = 8.0 on sharp bias -> high skip rate and tiny RMSE
    o_skip, sk8, tot8 = ref_online_skip_attention(
        q, k, v, bias=bias, key_mask=km, scale=scale, mask_mode="where", tau=8.0, row_offset=32
    )
    skip_frac = sk8 / max(tot8, 1)
    rmse_8, cos_8 = _rel_rmse_and_cos(o_skip, o_dense)
    assert skip_frac > 0.50, f"expected >50% skip on sharp bias, got {skip_frac}"
    assert rmse_8 < 1e-3, f"expected <1e-3 RMSE at tau=8 on +/-12 bias, got {rmse_8}"

    # 2. TriMul gate sparsity evaluator smoke
    n_p, c_dim = 64, 16
    act = torch.randn((n_p, n_p, c_dim)) * 0.3
    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c_dim), ln_offset=torch.zeros(c_dim),
        w_projection=torch.randn(c_dim, 2 * c_dim) * 0.2,
        w_gate=torch.randn(c_dim, 2 * c_dim) * 0.2,
        center_scale=torch.ones(c_dim), center_offset=torch.zeros(c_dim),
        w_output=torch.randn(c_dim, c_dim) * 0.2,
        w_gating=torch.randn(c_dim, c_dim) * 0.2,
    )
    v_idx = torch.arange(60)
    sel = torch.arange(0, 60, 4)
    tm_res = evaluate_trimul_gate_sparsity(act, w_tm, v_idx, sel, sel, outgoing=True, fast_variance=True)
    assert "32" in tm_res["k_tile_pruning"] and "50" in tm_res["k_tile_pruning"]["32"]["joint_cauchy_schwarz"]

    res = {
        "status": "PASS",
        "online_skip_exact_max_diff": round(max_diff, 8),
        "online_skip_tau8_frac": round(skip_frac, 4),
        "online_skip_tau8_rmse": round(rmse_8, 6),
        "online_skip_tau8_cos": round(cos_8, 6),
        "trimul_glu_sigmoid_mean": tm_res["glu_stats"]["sigmoid_mean"],
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 100: Concept 2 TriMul Gate L2 Audit + Online-Skip L3 Fold Gate")
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=Path(DEFAULT_CTRL_FOLDS_DIR))
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--case", default="4k_10fd")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", default=DEFAULT_USALIGN_BIN)
    p.add_argument("--monlib", type=Path, default=Path(DEFAULT_MONLIB_DIR))
    p.add_argument("--dockq-bin", default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=4)
    p.add_argument("--score-workers", type=int, default=4)
    # Worker-only args
    p.add_argument("--worker-model", default=None)
    p.add_argument("--worker-arm", default=None)
    p.add_argument("--worker-case", default=None)
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", default=None)
    p.add_argument("--worker-cell-dir", default=None)
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--recycles", type=int, default=10)
    return p.parse_args(argv)


def _render_per_channel_report(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 100C: Per-Channel TriMul GLU Sparsity Audit (4k_10fd)",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}` | Case: `{doc.get('case')}`",
        "",
    ]
    for mname, mdoc in (doc.get("models") or {}).items():
        s = mdoc.get("summary") or {}
        lines.extend([
            f"## {mname.upper()} (wall `{mdoc.get('wall_s')} s`, 8 blocks x out/in)",
            "",
            "### 1. Hardware N:M Structured Sparsity (`2:4` = 2x Tensor Core, `1:4` = 4x)",
            "",
            "| Mode | Rel RMSE | Cosine |",
            "| :--- | ---: | ---: |",
        ])
        for nm_k, nm_v in (s.get("nm_structured") or {}).items():
            lines.append(f"| `{nm_k}` | **`{nm_v['rel_rmse']:.4f}`** | `{nm_v['cos']:.5f}` |")

        lines.extend([
            "",
            "### 2. Per-Channel `k`-Column Pruning (`[C, N, K_c] @ [C, K_c, N]` Dense GEMM Shrink)",
            "",
            "| Drop % | Rel RMSE | Cosine |",
            "| ---: | ---: | ---: |",
        ])
        for dk, v in (s.get("per_channel_kcol") or {}).items():
            lines.append(f"| `{dk}%` | **`{v['rel_rmse']:.4f}`** | `{v['cos']:.5f}` |")

        lines.extend([
            "",
            "### 3. Whole-Channel Pruning (`C -> C_active`)",
            "",
            "| Drop % | Rel RMSE | Cosine |",
            "| ---: | ---: | ---: |",
        ])
        for dk, v in (s.get("whole_channel") or {}).items():
            lines.append(f"| `{dk}%` | **`{v['rel_rmse']:.4f}`** | `{v['cos']:.5f}` |")

        lines.extend([
            "",
            "### 4. Per-`(c, row)` Sparsity Ceiling (`B=1`, `B=16`, `B=32` Both Sides / Left Only)",
            "",
            "| Drop % | `B=1` Both (Left) | `B=16` Both (Left) | `B=32` Both (Left) |",
            "| ---: | :--- | :--- | :--- |",
        ])
        b1 = s.get("per_row_b1") or {}
        b16 = s.get("per_row_b16") or {}
        b32 = s.get("per_row_b32") or {}
        for dk in ("50", "60", "70", "80", "90"):
            v1 = b1.get(dk)
            v16 = b16.get(dk)
            v32 = b32.get(dk)
            c1 = f"`{v1['both_rmse']:.4f}` (`{v1['left_only_rmse']:.4f}`)" if v1 else "-"
            c16 = f"`{v16['both_rmse']:.4f}` (`{v16['left_only_rmse']:.4f}`)" if v16 else "-"
            c32 = f"`{v32['both_rmse']:.4f}` (`{v32['left_only_rmse']:.4f}`)" if v32 else "-"
            lines.append(f"| `{dk}%` | {c1} | {c16} | {c32} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def run_stage_audit_trimul_per_channel(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    case = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])[0]
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    doc: dict[str, Any] = {
        "gate": "gate100c_trimul_per_channel",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "case": case.name,
        "seed": int(args.seed),
        "models": {},
    }
    for model_name in models:
        bpath = case.batch_for(model_name)
        assert bpath is not None
        wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
        assert wpath is not None
        recycles = 10 if model_name == "af3" else 3
        ns = argparse.Namespace(
            model=model_name, weights=args.weights, backend=args.backend,
            seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
        )
        params, config = e2e_driver._load_model_params(ns, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
        if model_name == "af3":
            valid_idx = torch.nonzero(batch["seq_mask"].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
            asym_raw = batch["asym_id"][valid_idx]
        else:
            valid_idx = torch.nonzero(batch["token_pad_mask"][0].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
            asym_raw = batch["asym_id"][0][valid_idx]
        chain_ids, _ = gate99.build_chain_partition(asym_raw)
        sub_ids, _ = gate99.build_subdomain_partition(chain_ids)
        i_sel = gate99.stratified_domain_indices(sub_ids, 128).to(device)
        j_sel = gate99.stratified_domain_indices(sub_ids, 128).to(device)

        orig_pf = trunk_gpu.pairformer_stack
        orig_tm = trunk_gpu.triangle_multiplication
        st: dict[str, Any] = {"pf_pass": 0, "in_final": False, "blk": -1, "targets": set(), "obs": []}

        @torch.no_grad()
        def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
            if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
                return orig_pf(
                    blocks, pair, single, pair_mask, seq_mask,
                    policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                )
            p_i = int(st["pf_pass"])
            st["pf_pass"] = p_i + 1
            if p_i != recycles:
                return orig_pf(
                    blocks, pair, single, pair_mask, seq_mask,
                    policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                )
            st["in_final"] = True
            st["targets"] = set(gate93.select_triattn_sample_blocks(len(blocks)))
            pw = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
            sw = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
            try:
                for b_idx, blk_w in enumerate(blocks):
                    st["blk"] = b_idx
                    pw, sw = trunk_gpu._pairformer_iteration(
                        blk_w, pw, pair_mask, sw, seq_mask, policy, conventions, extra_logit_bias
                    )
            finally:
                st["in_final"] = False
            return pw, sw

        @torch.no_grad()
        def w_tm(w, act, pair_mask, *, outgoing: bool, policy, conventions):
            if st["in_final"] and int(st["blk"]) in st["targets"]:
                met = evaluate_trimul_per_channel_sparsity(
                    act, w, valid_idx, i_sel, j_sel,
                    outgoing=outgoing, fast_variance=bool(conventions.triangle_multiplication_fast_variance),
                )
                met["block_idx"] = int(st["blk"])
                met["direction"] = "out" if outgoing else "in"
                st["obs"].append(met)
            return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

        t0 = time.perf_counter()
        with _patched_attrs([(trunk_gpu, "pairformer_stack", w_pf), (trunk_gpu, "triangle_multiplication", w_tm)]):
            gate99._run_trunk_only(
                model_name, params, config, batch, recycles=recycles, backend=args.backend,
                seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = time.perf_counter() - t0

        obs = st["obs"]

        def _agg_nested(sec: str) -> dict[str, Any]:
            if not obs:
                return {}
            keys = list(obs[0][sec].keys())
            out_s: dict[str, Any] = {}
            for k in keys:
                subkeys = list(obs[0][sec][k].keys())
                out_s[k] = {sk: _mean([o[sec][k][sk] for o in obs]) for sk in subkeys}
            return out_s

        summary = {
            sec: _agg_nested(sec)
            for sec in ("whole_channel", "per_channel_kcol", "nm_structured", "per_row_b1", "per_row_b16", "per_row_b32")
        }
        doc["models"][model_name] = {
            "tokens": int(tokens_actual),
            "wall_s": round(wall_s, 2),
            "summary": summary,
            "obs": obs,
        }
        print(f"[Gate100C] DONE {model_name}: wall={wall_s:.1f}s 2:4_left={summary['nm_structured']['2_4_left_only']['rel_rmse']}", flush=True)
        del params, config, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bench_driver._write_json_atomic(out_dir / "gate100c_summary.json", doc)
    (out_dir / "gate100c_report.md").write_text(_render_per_channel_report(doc), encoding="utf-8")
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.stage == "worker_l3":
        return _run_worker_l3(args)
    if args.out is None:
        raise ValueError("--out is required")
    if args.stage == "audit_gates":
        run_stage_audit_gates(args)
    elif args.stage == "audit_trimul_per_channel":
        run_stage_audit_trimul_per_channel(args)
    elif args.stage == "fold_l3":
        run_stage_fold_l3(args)
    elif args.stage == "score_l3":
        run_stage_score_l3(args)
    elif args.stage == "fold_and_score":
        run_stage_fold_l3(args)
        run_stage_score_l3(args)
    elif args.stage == "all":
        run_stage_audit_gates(args)
        run_stage_audit_trimul_per_channel(args)
        run_stage_fold_l3(args)
        run_stage_score_l3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
