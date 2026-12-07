"""Gate 60b (Iter 1): Block-Hadamard TriMul & Exact Centered Cauchy-Schwarz TriAttn Pruning.

Builds directly on Gate 60 Iter 0 (30459) findings without touching src/:
  - Part A (TriMul): Evaluates per-channel NVFP4 scaling, orthonormal Block-Hadamard rotation H_64
    ((a H)(b H)^T = a b^T), diag32/top2 outlier extraction, H_32/H_64 MXFP8, native zero-micro-scale
    per-row INT8, exact signed INT4+INT4 nibble split of INT8, asymmetric INT8(a) x H64-NVFP4(b),
    and per-channel crest-factor hybrid NVFP4/INT8 across sampled AF3 & Boltz-2 Pairformer blocks.
  - Part B (TriAttn): Quantifies exact full-logit sparsity, key clustering ratio (rad_k / ||k||),
    and online FlashAttention tile skip rates under shared Top-Bias-First key packing (B_k=64)
    using provably sound Exact Centered Cauchy-Schwarz bounds (no heuristic dropping).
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
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _kurtosis,
    _null_mean,
    _patched_attrs,
    _project_trimul_slices,
    _query_gpu_stats,
    _ratio_record,
    _round_e4m3,
    _sampled_blocks,
    _select_top_mask,
    _StopAfterPairformer,
    _trimul_epilogue,
    error_summary,
    per_vector_errors,
    quant_int8_sym,
    quant_mxfp8,
    round_e2m1,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE, FLOAT32_MIN  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


# ------------------------------------------------------------------ Exact Quantizers & Transforms


def hadamard_matrix(block: int, device: torch.device) -> torch.Tensor:
    """Return cached orthonormal ``[block, block]`` FP32 Sylvester Hadamard matrix (``H @ H.T == I``)."""
    if block <= 0 or (block & (block - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a positive power of 2, got {block}")
    key = (block, str(device))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    step = 1
    while step < block:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        step *= 2
    h = h / math.sqrt(float(block))
    _HADAMARD_CACHE[key] = h
    return h


def block_hadamard(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Apply orthonormal Block-Hadamard transform along last dim; keeps full padded width ``K_pad``."""
    xf = x.float()
    k = xf.shape[-1]
    pad = (-k) % block
    if pad:
        xf = F.pad(xf, (0, pad))
    h_mat = hadamard_matrix(block, xf.device)
    rot = xf.unflatten(-1, (-1, block)) @ h_mat.t()
    return rot.flatten(-2)


def quant_nvfp4_per_channel(x: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """NVFP4 E2M1 (1x16 E4M3FN local scale) with independent global FP32 scale per leading channel."""
    xf = x.float()
    c = xf.shape[0]
    n = xf.shape[-1]
    pad = (-n) % group_size
    xp = F.pad(xf, (0, pad)) if pad else xf
    reduce_dims = tuple(range(1, xp.ndim))
    g_amax = xp.abs().amax(dim=reduce_dims, keepdim=True)
    g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)

    grp = xp.unflatten(-1, (-1, group_size))
    g_s = g_scale.view(c, *([1] * (grp.ndim - 1)))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    s_ideal = (amax / (E2M1_MAX * g_s)).clamp(max=E4M3_MAX)
    s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(2.0**-9)
    s_eff = torch.where(amax > 0, s_e4m3 * g_s, torch.ones_like(amax))
    dec = torch.where(amax > 0, round_e2m1(grp / s_eff) * s_eff, torch.zeros_like(grp))
    out = dec.flatten(-2)[..., :n]
    return out.to(x.dtype)


def quant_int8_per_row(x: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 with one FP32 scale per row along ``dim=-1`` (zero micro-scales)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    return torch.where(amax > 0, q * scale, torch.zeros_like(xf)).to(x.dtype)


def quant_int4_int4_split(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Split each 1x32 group into exact signed int4 base ``16*q_hi*s`` and signed int4 residual ``q_lo*s``."""
    xf = x.float()
    n = xf.shape[-1]
    pad = (-n) % group_size
    xp = F.pad(xf, (0, pad)) if pad else xf
    grp = xp.unflatten(-1, (-1, group_size))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    # 119 = 16*7 + 7 keeps 16*q_hi + q_lo == q bit-exact for q_hi in [-7,7], q_lo in [-8,7]
    scale = torch.where(amax > 0, amax / 119.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(grp / scale), -119.0, 119.0)
    q_hi = torch.clamp(torch.floor((q + 8.0) / 16.0), -7.0, 7.0)
    q_lo = q - 16.0 * q_hi
    hi = torch.where(amax > 0, (16.0 * q_hi) * scale, torch.zeros_like(grp)).flatten(-2)[..., :n]
    lo = torch.where(amax > 0, q_lo * scale, torch.zeros_like(grp)).flatten(-2)[..., :n]
    return hi.to(x.dtype), lo.to(x.dtype)


def _channel_error_quantiles(err_crn: torch.Tensor, null_worst: float) -> dict[str, float]:
    """Summarize per-channel max error ratios across ``C`` channels."""
    per_ch = (err_crn.amax(dim=(1, 2)) / max(null_worst, 1e-12)).sort().values
    m = per_ch.numel()
    def _q(p: float) -> float:
        return round(float(per_ch[min(m - 1, max(0, int(round(p * (m - 1)))))].item()), 3)
    return {"min": _q(0.0), "p50": _q(0.50), "p75": _q(0.75), "p90": _q(0.90), "max": _q(1.0)}


# ------------------------------------------------------------------ Part A: TriMul Hadamard & Low-Bit Suite


def evaluate_trimul_iter1(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    sample_rows: int = 64,
    c_chunk: int = 16,
    diag_half_width: int = 32,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate per-channel scaling, Block-Hadamard rotation, native INT8, and hybrid schemes on TriMul."""
    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    left_all, right_all, x_rows, _ = _project_trimul_slices(
        act, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance
    )
    c = left_all.shape[0]
    row_orig_pos = torch.searchsorted(valid_idx, row_idx)
    k_pos = torch.arange(n_v, device=act.device)
    diag_l = ((row_orig_pos[:, None] - k_pos[None, :]).abs() <= diag_half_width)[None, :, :]
    diag_r = ((k_pos[:, None] - k_pos[None, :]).abs() <= diag_half_width)[None, :, :]

    # Compute global crest factor (amax / rms) per channel over persistent operand right_all
    crest_scores = torch.empty(c, device=act.device, dtype=torch.float32)
    for c0 in range(0, c, c_chunk):
        c1 = min(c0 + c_chunk, c)
        rf = right_all[c0:c1].float()
        rms = rf.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
        crest_scores[c0:c1] = rf.abs().amax(dim=(1, 2)) / rms
    hi_kurt_25 = _select_top_mask(crest_scores, 0.25, dim=0)
    hi_kurt_50 = _select_top_mask(crest_scores, 0.50, dim=0)

    arm_names = (
        "nvfp4_chscale",
        "h64_nvfp4",
        "h64_nvfp4_diag32_bf16",
        "h64_nvfp4_top2_bf16",
        "h64_nvfp4_dense_2t",
        "mxfp8_1x32",
        "h32_mxfp8_1x32",
        "h64_mxfp8_1x32",
        "h64_mxfp8_diag32_bf16",
        "int8_per_row",
        "h64_int8_per_row",
        "h64_int8_1x128",
        "int8_1x32",
        "int4_int4_2t_1x32",
        "asym_int8a_h64nvfp4b",
        "ch_hybrid_h64nvfp4_int8_top25",
        "ch_hybrid_h64nvfp4_int8_top50",
    )

    raw_ref = torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32)
    raw_nulls = [torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for _ in range(3)]
    raw_arms = {name: torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for name in arm_names}

    kurt_raw_val = 0.0
    kurt_h64_val = 0.0

    for c0 in range(0, c, c_chunk):
        c1 = min(c0 + c_chunk, c)
        lc = left_all[c0:c1].float()
        rc = right_all[c0:c1].float()
        base_mm = torch.bmm(lc, rc.transpose(1, 2))
        raw_ref[c0:c1] = base_mm

        for s_idx in range(3):
            gen = torch.Generator(device=act.device).manual_seed(seed * 1009 + c0 * 17 + s_idx)
            raw_nulls[s_idx][c0:c1] = torch.bmm(_bf16_ulp_noise(lc, gen), _bf16_ulp_noise(rc, gen).transpose(1, 2))

        lh64 = block_hadamard(lc, 64)
        rh64 = block_hadamard(rc, 64)
        if c0 == 0:
            kurt_raw_val = _kurtosis(rc)
            kurt_h64_val = _kurtosis(rh64)

        # Quantizers in unrotated space
        l_n4 = quant_nvfp4_per_channel(lc, 16)
        r_n4 = quant_nvfp4_per_channel(rc, 16)
        raw_arms["nvfp4_chscale"][c0:c1] = torch.bmm(l_n4, r_n4.transpose(1, 2))
        del l_n4, r_n4

        raw_arms["mxfp8_1x32"][c0:c1] = torch.bmm(quant_mxfp8(lc, 32), quant_mxfp8(rc, 32).transpose(1, 2))
        raw_arms["int8_per_row"][c0:c1] = torch.bmm(quant_int8_per_row(lc), quant_int8_per_row(rc).transpose(1, 2))

        li8_32 = quant_int8_sym(lc, 32)
        ri8_32 = quant_int8_sym(rc, 32)
        mm_i8_32 = torch.bmm(li8_32, ri8_32.transpose(1, 2))
        raw_arms["int8_1x32"][c0:c1] = mm_i8_32
        del li8_32, ri8_32

        li4_h, li4_l = quant_int4_int4_split(lc, 32)
        ri4_h, ri4_l = quant_int4_int4_split(rc, 32)
        raw_arms["int4_int4_2t_1x32"][c0:c1] = (
            torch.bmm(li4_h, ri4_h.transpose(1, 2))
            + torch.bmm(li4_h, ri4_l.transpose(1, 2))
            + torch.bmm(li4_l, ri4_h.transpose(1, 2))
        )
        del li4_h, li4_l, ri4_h, ri4_l

        # H_32 MXFP8
        lh32 = block_hadamard(lc, 32)
        rh32 = block_hadamard(rc, 32)
        raw_arms["h32_mxfp8_1x32"][c0:c1] = torch.bmm(quant_mxfp8(lh32, 32), quant_mxfp8(rh32, 32).transpose(1, 2))
        del lh32, rh32

        # H_64 single-GEMM & dense 2-term NVFP4
        lh64_n4 = quant_nvfp4_per_channel(lh64, 16)
        rh64_n4 = quant_nvfp4_per_channel(rh64, 16)
        mm_h64_n4 = torch.bmm(lh64_n4, rh64_n4.transpose(1, 2))
        raw_arms["h64_nvfp4"][c0:c1] = mm_h64_n4

        lh64_lo = quant_nvfp4_per_channel(lh64 - lh64_n4, 16)
        rh64_lo = quant_nvfp4_per_channel(rh64 - rh64_n4, 16)
        raw_arms["h64_nvfp4_dense_2t"][c0:c1] = (
            mm_h64_n4 + torch.bmm(lh64_n4, rh64_lo.transpose(1, 2)) + torch.bmm(lh64_lo, rh64_n4.transpose(1, 2))
        )
        del lh64_n4, lh64_lo

        # H_64 INT8 per-row / 1x128 / asymmetric
        raw_arms["h64_int8_per_row"][c0:c1] = torch.bmm(
            quant_int8_per_row(lh64), quant_int8_per_row(rh64).transpose(1, 2)
        )
        raw_arms["h64_int8_1x128"][c0:c1] = torch.bmm(
            quant_int8_sym(lh64, 128), quant_int8_sym(rh64, 128).transpose(1, 2)
        )
        raw_arms["asym_int8a_h64nvfp4b"][c0:c1] = torch.bmm(quant_int8_sym(lh64, 32), rh64_n4.transpose(1, 2))
        del rh64_n4

        # H_64 MXFP8
        mm_h64_mx = torch.bmm(quant_mxfp8(lh64, 32), quant_mxfp8(rh64, 32).transpose(1, 2))
        raw_arms["h64_mxfp8_1x32"][c0:c1] = mm_h64_mx
        del lh64, rh64, mm_h64_mx

        # Channel hybrids: top 25% / 50% high-crest channels use int8_1x32, rest use h64_nvfp4
        m25 = hi_kurt_25[c0:c1, None, None]
        m50 = hi_kurt_50[c0:c1, None, None]
        raw_arms["ch_hybrid_h64nvfp4_int8_top25"][c0:c1] = torch.where(m25, mm_i8_32, mm_h64_n4)
        raw_arms["ch_hybrid_h64nvfp4_int8_top50"][c0:c1] = torch.where(m50, mm_i8_32, mm_h64_n4)

        # Diag32 BF16 exact extraction + H_64 on off-diagonal
        l_off = torch.where(diag_l, torch.zeros_like(lc), lc)
        r_off = torch.where(diag_r, torch.zeros_like(rc), rc)
        mm_diag_exact = base_mm - torch.bmm(l_off, r_off.transpose(1, 2))
        l_off_h = block_hadamard(l_off, 64)
        r_off_h = block_hadamard(r_off, 64)
        raw_arms["h64_nvfp4_diag32_bf16"][c0:c1] = mm_diag_exact + torch.bmm(
            quant_nvfp4_per_channel(l_off_h, 16), quant_nvfp4_per_channel(r_off_h, 16).transpose(1, 2)
        )
        raw_arms["h64_mxfp8_diag32_bf16"][c0:c1] = mm_diag_exact + torch.bmm(
            quant_mxfp8(l_off_h, 32), quant_mxfp8(r_off_h, 32).transpose(1, 2)
        )
        del l_off, r_off, l_off_h, r_off_h, mm_diag_exact

        # Top 2% magnitude exact extraction + H_64 NVFP4 on remainder
        m_top2_l = _select_top_mask(lc.abs().flatten(1), 0.02, dim=-1).view_as(lc)
        m_top2_r = _select_top_mask(rc.abs().flatten(1), 0.02, dim=-1).view_as(rc)
        l_rem = torch.where(m_top2_l, torch.zeros_like(lc), lc)
        r_rem = torch.where(m_top2_r, torch.zeros_like(rc), rc)
        mm_top2_exact = base_mm - torch.bmm(l_rem, r_rem.transpose(1, 2))
        raw_arms["h64_nvfp4_top2_bf16"][c0:c1] = mm_top2_exact + torch.bmm(
            quant_nvfp4_per_channel(block_hadamard(l_rem, 64), 16),
            quant_nvfp4_per_channel(block_hadamard(r_rem, 64), 16).transpose(1, 2),
        )
        del l_rem, r_rem, mm_top2_exact

    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    raw_ref_rnc = raw_ref.movedim(0, -1).contiguous()
    blk_ref = _trimul_epilogue(raw_ref, x_rows, w, fast_variance=fast_variance)

    raw_null_stats = [error_summary(per_vector_errors(rn.movedim(0, -1), raw_ref_rnc, valid_vec)) for rn in raw_nulls]
    blk_null_stats = [
        error_summary(per_vector_errors(_trimul_epilogue(rn, x_rows, w, fast_variance=fast_variance), blk_ref, valid_vec))
        for rn in raw_nulls
    ]
    null_raw = _null_mean(raw_null_stats)
    null_blk = _null_mean(blk_null_stats)

    arm_results: dict[str, Any] = {}
    ch_err_arms = {"nvfp4_chscale", "h64_nvfp4", "h64_mxfp8_1x32", "int8_per_row", "h64_int8_per_row"}
    for name in arm_names:
        arm_raw = raw_arms[name]
        raw_err = per_vector_errors(arm_raw.movedim(0, -1), raw_ref_rnc, valid_vec)
        blk_out = _trimul_epilogue(arm_raw, x_rows, w, fast_variance=fast_variance)
        blk_err = per_vector_errors(blk_out, blk_ref, valid_vec)
        rec = {
            "raw_vs_null": _ratio_record(raw_err, null_raw),
            "block_vs_null": _ratio_record(blk_err, null_blk),
        }
        if name in ch_err_arms:
            rec["channel_raw_worst_quantiles"] = _channel_error_quantiles(
                (arm_raw - raw_ref).abs(), null_raw["worst"]
            )
        arm_results[name] = rec

    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "channels": c,
        "outgoing": bool(outgoing),
        "anatomy": {
            "kurtosis_raw": kurt_raw_val,
            "kurtosis_h64": kurt_h64_val,
            "crest_factor_max": round(float(crest_scores.amax().item()), 2),
            "crest_factor_median": round(float(crest_scores.median().item()), 2),
        },
        "null_raw_mean": {k: round(v, 7) for k, v in null_raw.items()},
        "null_block_mean": {k: round(v, 7) for k, v in null_blk.items()},
        "arms": arm_results,
    }


# ------------------------------------------------------------------ Part B: TriAttn Exact Full-Logit & Tile Bounds


def _prepare_tile_permutations(
    bias_v: torch.Tensor, bq: int, bk: int, *, sorted_by_bias: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(perm [H, nq, nk*bk] with -1 padding, q_valid [nq, bq])``."""
    h, n_v, _ = bias_v.shape
    nq = math.ceil(n_v / bq)
    nk = math.ceil(n_v / bk)
    n_q_pad = nq * bq
    n_k_pad = nk * bk

    q_valid = torch.zeros((n_q_pad,), device=bias_v.device, dtype=torch.bool)
    q_valid[:n_v] = True
    q_valid = q_valid.reshape(nq, bq)

    if sorted_by_bias:
        b_pad = F.pad(bias_v, (0, 0, 0, n_q_pad - n_v), value=float("-inf"))
        bmax_tq = b_pad.reshape(h, nq, bq, n_v).amax(dim=2)  # [H, nq, N_v]
        perm_core = torch.argsort(bmax_tq, dim=-1, descending=True)
    else:
        perm_core = torch.arange(n_v, device=bias_v.device).view(1, 1, n_v).expand(h, nq, n_v).contiguous()

    if n_k_pad > n_v:
        perm = F.pad(perm_core, (0, n_k_pad - n_v), value=-1)
    else:
        perm = perm_core
    return perm.reshape(h, nq, nk, bk), q_valid


def compute_centered_cs_tile_bound(
    q_tile: torch.Tensor,
    q_norm: torch.Tensor,
    k_tile: torch.Tensor,
    valid_k: torch.Tensor,
    b_tile_j: torch.Tensor,
    inv_sqrt_d: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Centered Cauchy-Schwarz upper bound per query ``[..., B_q]`` and key cluster ratio.

    Guarantees ``upper_bound >= max_{k valid in tile} (q . k / sqrt(D) + bias[q, k])``.
    """
    w_k = valid_k.unsqueeze(-1).float()  # [..., B_k, 1]
    cnt = w_k.sum(dim=-2, keepdim=True).clamp_min(1.0)
    k_bar = (k_tile.float() * w_k).sum(dim=-2, keepdim=True) / cnt  # [..., 1, D]
    diff = k_tile.float() - k_bar
    diff_norm = torch.where(valid_k, diff.norm(dim=-1), torch.zeros_like(valid_k, dtype=torch.float32))
    rad_k = diff_norm.amax(dim=-1, keepdim=True)  # [..., 1]
    k_norms = torch.where(valid_k, k_tile.float().norm(dim=-1), torch.zeros_like(valid_k, dtype=torch.float32))
    k_norm_max = k_norms.amax(dim=-1).clamp_min(1e-12)
    cluster_ratio = rad_k.squeeze(-1) / k_norm_max

    dot_bar = torch.matmul(q_tile.float(), k_bar.transpose(-1, -2)).squeeze(-1) * inv_sqrt_d  # [..., B_q]
    cs_err = q_norm * (rad_k * inv_sqrt_d)
    bound = dot_bar + cs_err + b_tile_j
    has_valid = valid_k.any(dim=-1)
    bound = torch.where(has_valid.unsqueeze(-1), bound, torch.full_like(bound, float("-inf")))
    return bound, cluster_ratio


def _run_online_tile_suite(
    q_sub: torch.Tensor,
    k_sub: torch.Tensor,
    v_sub: torch.Tensor,
    bias_v: torch.Tensor,
    km_sub: torch.Tensor,
    *,
    mask_mode: str,
    bq: int,
    bk: int,
    sorted_by_bias: bool,
    arm_specs: Sequence[tuple[str, str, float]],
    row_chunk: int = 4,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Simulate exact online FlashAttention tile pruning across multiple non-heuristic bounds.

    ``arm_specs`` is a sequence of ``(arm_name, bound_kind, threshold_delta)`` where ``bound_kind`` is
    one of ``{"all", "oracle", "cs_raw", "cs_kcent"}``.
    """
    r_cnt, h, n_v, d = q_sub.shape
    inv_sqrt_d = d**-0.5
    nq = math.ceil(n_v / bq)
    nk = math.ceil(n_v / bk)
    pad_q = nq * bq - n_v

    perm, q_valid = _prepare_tile_permutations(bias_v, bq, bk, sorted_by_bias=sorted_by_bias)
    perm_k = perm.permute(2, 0, 1, 3).contiguous()  # [nk, H, nq, bk]
    idx_safe = perm_k.clamp_min(0)
    slot_valid = perm_k >= 0

    q_pad = F.pad(q_sub.float(), (0, 0, 0, pad_q)) if pad_q else q_sub.float()
    q_blk = q_pad.reshape(r_cnt, h, nq, bq, d)
    b_pad = F.pad(bias_v.float(), (0, 0, 0, pad_q)) if pad_q else bias_v.float()
    b_blk = b_pad.reshape(h, nq, bq, n_v)

    outs = {name: torch.empty((r_cnt, h, n_v, d), device=q_sub.device, dtype=torch.float32) for name, _, _ in arm_specs}
    kept_counts = {name: 0 for name, _, _ in arm_specs}
    total_valid_tiles = 0
    rad_ratios: list[float] = []

    qv = q_valid[None, None, :, :]  # [1, 1, nq, bq]

    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        rb = r1 - r0
        qr = q_blk[r0:r1]  # [rb, H, nq, bq, d]
        qr_norm = qr.norm(dim=-1)  # [rb, H, nq, bq]
        kr = k_sub[r0:r1].float()  # [rb, H, n_v, d]
        vr = v_sub[r0:r1].float()
        kmr = km_sub[r0:r1]  # [rb, n_v]

        m_state = {name: torch.full((rb, h, nq, bq), float("-inf"), device=q_sub.device) for name, _, _ in arm_specs}
        l_state = {name: torch.zeros((rb, h, nq, bq), device=q_sub.device) for name, _, _ in arm_specs}
        o_state = {name: torch.zeros((rb, h, nq, bq, d), device=q_sub.device) for name, _, _ in arm_specs}

        for tk in range(nk):
            idx_tk = idx_safe[tk]  # [H, nq, bk]
            vslot_tk = slot_valid[tk]  # [H, nq, bk]

            # Gather K_tk, V_tk: [rb, H, nq, bk, d]
            idx_kv = idx_tk.reshape(1, h, nq * bk, 1).expand(rb, h, nq * bk, d)
            k_tk = torch.gather(kr, 2, idx_kv).reshape(rb, h, nq, bk, d)
            v_tk = torch.gather(vr, 2, idx_kv).reshape(rb, h, nq, bk, d)

            # Gather B_tk: [H, nq, bq, bk]
            b_tk = torch.gather(b_blk, 3, idx_tk.unsqueeze(2).expand(h, nq, bq, bk))
            km_tk = torch.gather(
                kmr.reshape(rb, 1, 1, n_v).expand(rb, h, nq, n_v), 3, idx_tk.unsqueeze(0).expand(rb, h, nq, bk)
            )
            valid_k_tk = km_tk & vslot_tk.unsqueeze(0)  # [rb, H, nq, bk]
            has_valid = valid_k_tk.any(dim=-1)  # [rb, H, nq]
            total_valid_tiles += int(has_valid.sum().item())

            b_masked = torch.where(valid_k_tk.unsqueeze(3), b_tk.unsqueeze(0), torch.full_like(b_tk.unsqueeze(0), float("-inf")))
            b_tile_j = b_masked.amax(dim=-1)  # [rb, H, nq, bq]

            # Exact tile scores
            s_tk = torch.matmul(qr, k_tk.transpose(-1, -2)) * inv_sqrt_d + b_tk.unsqueeze(0)
            s_tk = s_tk.masked_fill(~vslot_tk[None, :, :, None, :], float("-inf"))
            km_only_invalid = vslot_tk.unsqueeze(0) & (~km_tk)
            if mask_mode == "where":
                s_tk = s_tk.masked_fill(km_only_invalid.unsqueeze(3), FLOAT32_MIN)
            else:
                s_tk = torch.where(km_only_invalid.unsqueeze(3), s_tk - ADDITIVE_MASK_VALUE, s_tk)
            s_tk = torch.where(has_valid[..., None, None], s_tk, torch.full_like(s_tk, float("-inf")))

            tile_m = s_tk.amax(dim=-1)  # [rb, H, nq, bq]

            need_raw = any(kind == "cs_raw" for _, kind, _ in arm_specs)
            need_kcent = any(kind == "cs_kcent" for _, kind, _ in arm_specs)

            if need_raw:
                k_norms = torch.where(valid_k_tk, k_tk.norm(dim=-1), torch.zeros_like(valid_k_tk, dtype=torch.float32))
                b_raw = qr_norm * (k_norms.amax(dim=-1, keepdim=True) * inv_sqrt_d) + b_tile_j
                b_raw = torch.where(has_valid.unsqueeze(-1), b_raw, torch.full_like(b_raw, float("-inf")))
            else:
                b_raw = None

            if need_kcent:
                b_kcent, cratio = compute_centered_cs_tile_bound(qr, qr_norm, k_tk, valid_k_tk, b_tile_j, inv_sqrt_d)
                if bool(has_valid.any()):
                    rad_ratios.append(float(cratio[has_valid].mean().item()))
            else:
                b_kcent = None

            for name, kind, thr in arm_specs:
                m_old = m_state[name]
                if kind == "all":
                    keep = has_valid
                else:
                    if kind == "oracle":
                        ub = tile_m
                    elif kind == "cs_raw":
                        ub = b_raw
                    else:
                        ub = b_kcent
                    need_q = (ub >= (m_old - thr)) & qv
                    keep = has_valid & need_q.any(dim=-1)

                kept_counts[name] += int(keep.sum().item())
                if not bool(keep.any()):
                    continue

                m_new = torch.maximum(m_old, tile_m)
                safe_m = torch.where(m_new > float("-inf"), m_new, torch.zeros_like(m_new))
                alpha = torch.where(m_old == float("-inf"), torch.zeros_like(m_old), torch.exp(m_old - safe_m))
                p_tk = torch.exp(s_tk - safe_m.unsqueeze(-1))
                l_cand = alpha * l_state[name] + p_tk.sum(dim=-1)
                o_cand = alpha.unsqueeze(-1) * o_state[name] + torch.matmul(p_tk, v_tk)

                km_3 = keep.unsqueeze(-1)
                m_state[name] = torch.where(km_3, m_new, m_old)
                l_state[name] = torch.where(km_3, l_cand, l_state[name])
                o_state[name] = torch.where(km_3.unsqueeze(-1), o_cand, o_state[name])

        for name, _, _ in arm_specs:
            norm_o = o_state[name] / l_state[name].clamp_min(1e-30).unsqueeze(-1)
            outs[name][r0:r1] = norm_o.reshape(rb, h, nq * bq, d)[:, :, :n_v, :]

    arm_outputs: dict[str, dict[str, Any]] = {}
    for name, _, _ in arm_specs:
        skip_frac = 1.0 - (kept_counts[name] / max(total_valid_tiles, 1))
        arm_outputs[name] = {"out": outs[name], "skip_frac": round(skip_frac, 4)}
    mean_rad_ratio = round(float(statistics.fmean(rad_ratios)), 4) if rad_ratios else 0.0
    return arm_outputs, mean_rad_ratio


def evaluate_triattn_exact_pruning(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    sample_rows: int = 32,
    seed: int = 1,
    bias_full: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate element-wise full-logit sparsity & exact online tile pruning bounds for TriAttn."""
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads

    if bias_full is None:
        bias_full = torch.empty((heads, n, n), device=act.device, dtype=act.dtype)
        layer_norm_linear(
            act, w.norm_scale, w.norm_offset, w.pair_bias,
            out=bias_full.permute(1, 2, 0), fast_variance=fast_variance, backend="torch",
        )
    bias_eff = bias_full.transpose(-1, -2) if (transpose and not bias_from_untransposed) else bias_full

    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    bias_v = bias_eff[:, valid_idx][:, :, valid_idx].contiguous()
    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    rows = act.transpose(0, 1)[row_idx][:, valid_idx] if transpose else act[row_idx][:, valid_idx]
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_variance, backend="torch")
    q_sub, k_sub, v_sub = proj.split(hd, dim=-1)
    q_sub = q_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    k_sub = k_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    v_sub = v_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_sub = km_raw[row_idx][:, valid_idx].bool()

    ref_out = _fp32_attn(q_sub, k_sub, v_sub, bias_v, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    bias_null_stats = []
    all_null_stats = []
    for s_idx in range(3):
        g_b = torch.Generator(device=act.device).manual_seed(seed * 2011 + s_idx)
        nb = _fp32_attn(q_sub, k_sub, v_sub, _bf16_ulp_noise(bias_v, g_b), km_sub, mask_mode=mask_mode)
        bias_null_stats.append(error_summary(per_vector_errors(nb.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))

        g_q = torch.Generator(device=act.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=act.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=act.device).manual_seed(seed * 2011 + 300 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_sub, g_q), _bf16_ulp_noise(k_sub, g_k), _bf16_ulp_noise(v_sub, g_v),
            _bf16_ulp_noise(bias_v, g_b), km_sub, mask_mode=mask_mode,
        )
        all_null_stats.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))

    null_bias = _null_mean(bias_null_stats)
    null_all = _null_mean(all_null_stats)

    # 1. Exact element-wise full-logit sparsity & pruning error
    elem_deltas = (8.0, 10.0, 12.0, 14.0, 16.0)
    elem_outs = {dlt: torch.empty_like(ref_out) for dlt in elem_deltas}
    elem_dead_sums = {dlt: 0 for dlt in elem_deltas}
    total_valid_logits = 0
    inv_sqrt_d = dim**-0.5

    for r0 in range(0, r_cnt, 8):
        r1 = min(r0 + 8, r_cnt)
        logits = torch.einsum("bhqd,bhkd->bhqk", q_sub[r0:r1].float(), k_sub[r0:r1].float()) * inv_sqrt_d + bias_v.float()[None]
        km = km_sub[r0:r1, None, None, :].bool()
        if mask_mode == "where":
            logits_m = logits.masked_fill(~km, FLOAT32_MIN)
        else:
            logits_m = logits - ADDITIVE_MASK_VALUE * (~km).float()
        row_max = logits_m.amax(dim=-1, keepdim=True)
        delta_full = logits_m - row_max
        valid_logits = km.expand_as(logits)
        total_valid_logits += int(valid_logits.sum().item())
        vr = v_sub[r0:r1].float()
        for dlt in elem_deltas:
            dead = (delta_full < -dlt) & valid_logits
            elem_dead_sums[dlt] += int(dead.sum().item())
            w_p = torch.softmax(logits_m.masked_fill(dead, float("-inf")), dim=-1)
            elem_outs[dlt][r0:r1] = torch.einsum("bhqk,bhkd->bhqd", w_p, vr)

    elem_arms: dict[str, Any] = {}
    for dlt in elem_deltas:
        err = per_vector_errors(elem_outs[dlt].permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
        elem_arms[f"full_elem_d{int(dlt)}"] = {
            "skip_frac": round(elem_dead_sums[dlt] / max(total_valid_logits, 1), 4),
            "vs_bias_null": _ratio_record(err, null_bias),
            "vs_all_null": _ratio_record(err, null_all),
        }

    # 2. Online FlashAttention tile suites (sorted B_q=16, sorted B_q=32, unsorted B_q=16)
    bq16_sorted_specs = (
        ("sorted_bq16_oracle_d12", "oracle", 12.0),
        ("sorted_bq16_oracle_d16", "oracle", 16.0),
        ("sorted_bq16_cs_raw_d14", "cs_raw", 14.0),
        ("sorted_bq16_cs_raw_d16", "cs_raw", 16.0),
        ("sorted_bq16_cs_kcent_d10", "cs_kcent", 10.0),
        ("sorted_bq16_cs_kcent_d12", "cs_kcent", 12.0),
        ("sorted_bq16_cs_kcent_d14", "cs_kcent", 14.0),
        ("sorted_bq16_cs_kcent_d16", "cs_kcent", 16.0),
    )
    res_s16, cratio_s16 = _run_online_tile_suite(
        q_sub, k_sub, v_sub, bias_v, km_sub,
        mask_mode=mask_mode, bq=16, bk=64, sorted_by_bias=True, arm_specs=bq16_sorted_specs,
    )

    bq32_sorted_specs = (
        ("sorted_bq32_oracle_d14", "oracle", 14.0),
        ("sorted_bq32_cs_kcent_d12", "cs_kcent", 12.0),
        ("sorted_bq32_cs_kcent_d14", "cs_kcent", 14.0),
        ("sorted_bq32_cs_kcent_d16", "cs_kcent", 16.0),
    )
    res_s32, _ = _run_online_tile_suite(
        q_sub, k_sub, v_sub, bias_v, km_sub,
        mask_mode=mask_mode, bq=32, bk=64, sorted_by_bias=True, arm_specs=bq32_sorted_specs,
    )

    bq16_unsorted_specs = (
        ("unsorted_bq16_oracle_d14", "oracle", 14.0),
        ("unsorted_bq16_cs_kcent_d14", "cs_kcent", 14.0),
    )
    res_u16, cratio_u16 = _run_online_tile_suite(
        q_sub, k_sub, v_sub, bias_v, km_sub,
        mask_mode=mask_mode, bq=16, bk=64, sorted_by_bias=False, arm_specs=bq16_unsorted_specs,
    )

    tile_arms: dict[str, Any] = {}
    for res_map in (res_s16, res_s32, res_u16):
        for name, vals in res_map.items():
            vec = vals["out"].permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd)
            err = per_vector_errors(vec, ref_vec, valid_vec)
            tile_arms[name] = {
                "skip_frac": vals["skip_frac"],
                "vs_bias_null": _ratio_record(err, null_bias),
                "vs_all_null": _ratio_record(err, null_all),
            }

    return {
        "transpose": bool(transpose),
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "anatomy": {
            "sorted_bq16_rad_over_knorm": cratio_s16,
            "unsorted_bq16_rad_over_knorm": cratio_u16,
        },
        "elem_arms": elem_arms,
        "tile_arms": tile_arms,
    }


# ------------------------------------------------------------------ Aggregation & Real Model Driver


def _aggregate_trimul_iter1(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    out: dict[str, Any] = {}
    for name in cells[0]["arms"]:
        rec: dict[str, Any] = {
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "total": len(cells),
            "worst_ratio_max": max(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells),
            "worst_ratio_median": round(
                float(statistics.median(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3
            ),
        }
        if "channel_raw_worst_quantiles" in cells[0]["arms"][name]:
            rec["ch_raw_p90_max"] = max(c["arms"][name]["channel_raw_worst_quantiles"]["p90"] for c in cells)
            rec["ch_raw_p75_max"] = max(c["arms"][name]["channel_raw_worst_quantiles"]["p75"] for c in cells)
        out[name] = rec
    return out


def _aggregate_triattn_iter1(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    elem_sum: dict[str, Any] = {}
    for name in cells[0]["elem_arms"]:
        elem_sum[name] = {
            "skip_frac_mean": round(float(statistics.fmean(c["elem_arms"][name]["skip_frac"] for c in cells)), 4),
            "ruleB_all_pass": sum(1 for c in cells if c["elem_arms"][name]["vs_all_null"]["pass_ruleB"]),
            "rule7_all_pass": sum(1 for c in cells if c["elem_arms"][name]["vs_all_null"]["pass_rule7"]),
            "worst_all_max": max(c["elem_arms"][name]["vs_all_null"]["worst_ratio"] for c in cells),
            "total": len(cells),
        }
    tile_sum: dict[str, Any] = {}
    for name in cells[0]["tile_arms"]:
        tile_sum[name] = {
            "skip_frac_mean": round(float(statistics.fmean(c["tile_arms"][name]["skip_frac"] for c in cells)), 4),
            "ruleB_all_pass": sum(1 for c in cells if c["tile_arms"][name]["vs_all_null"]["pass_ruleB"]),
            "rule7_all_pass": sum(1 for c in cells if c["tile_arms"][name]["vs_all_null"]["pass_rule7"]),
            "rule7_bias_pass": sum(1 for c in cells if c["tile_arms"][name]["vs_bias_null"]["pass_rule7"]),
            "worst_all_max": max(c["tile_arms"][name]["vs_all_null"]["worst_ratio"] for c in cells),
            "worst_bias_max": max(c["tile_arms"][name]["vs_bias_null"]["worst_ratio"] for c in cells),
            "total": len(cells),
        }
    return {
        "elem": elem_sum,
        "tile": tile_sum,
        "sorted_rad_over_knorm_mean": round(
            float(statistics.fmean(c["anatomy"]["sorted_bq16_rad_over_knorm"] for c in cells)), 4
        ),
        "unsorted_rad_over_knorm_mean": round(
            float(statistics.fmean(c["anatomy"]["unsorted_bq16_rad_over_knorm"] for c in cells)), 4
        ),
    }


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    trimul_rows: int = 64,
    triattn_rows: int = 32,
    c_chunk: int = 16,
    seed: int = 1,
) -> dict[str, Any]:
    """Run one resident pass through the trunk pairformer and probe sampled blocks cleanly."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    args_ns = argparse.Namespace(
        model=model_name, release="preview2", seed=seed, weights=weights_path,
        band_rows=64, trimul_band=256, backend=backend,
    )
    wpath = weights_path if weights_path is not None else e2e_driver._resolve_weights_path(model_name, None)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    params, config = e2e_driver._load_model_params(args_ns, device, wpath)

    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    bpath = case_spec.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch in {case_dir}: {bpath}")
    batch, n_tokens, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

    orig_pf_stack = gpu.pairformer_stack
    orig_pf_iter = gpu._pairformer_iteration
    orig_trimul = gpu.triangle_multiplication
    orig_triattn = gpu.triangle_attention

    state = {"in_pf": False, "block_idx": -1, "n_blocks": 0, "sampled": frozenset()}
    trimul_cells: list[dict[str, Any]] = []
    triattn_cells: list[dict[str, Any]] = []

    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs):
        state["in_pf"] = True
        state["block_idx"] = -1
        state["n_blocks"] = len(blocks)
        state["sampled"] = _sampled_blocks(len(blocks))
        try:
            out = orig_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs)
            del out
        finally:
            state["in_pf"] = False
        raise _StopAfterPairformer()

    def wrapped_pf_iter(*args, **kwargs):
        if state["in_pf"]:
            state["block_idx"] += 1
        return orig_pf_iter(*args, **kwargs)

    def wrapped_trimul(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if state["in_pf"] and state["block_idx"] in state["sampled"]:
            cell = evaluate_trimul_iter1(
                act, pair_mask, w, outgoing=outgoing,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                sample_rows=trimul_rows, c_chunk=c_chunk, seed=seed + state["block_idx"] * 2 + int(outgoing),
            )
            cell["block"] = state["block_idx"]
            trimul_cells.append(cell)
        return orig_trimul(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        if state["in_pf"] and state["block_idx"] in state["sampled"]:
            ta = evaluate_triattn_exact_pruning(
                act, pair_mask, w, transpose=transpose,
                fast_variance=conventions.triangle_attention_fast_variance,
                bias_from_untransposed=conventions.bias_from_untransposed,
                key_mask_swapped=conventions.key_mask_swapped,
                mask_mode=conventions.triangle_mask_mode,
                sample_rows=triattn_rows,
                seed=seed + state["block_idx"] * 2 + int(transpose),
            )
            ta["block"] = state["block_idx"]
            triattn_cells.append(ta)
        return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    patches = [
        (gpu, "pairformer_stack", wrapped_pf_stack),
        (gpu, "_pairformer_iteration", wrapped_pf_iter),
        (gpu, "triangle_multiplication", wrapped_trimul),
        (gpu, "triangle_attention", wrapped_triattn),
    ]
    with _patched_attrs(patches), contextlib.suppress(_StopAfterPairformer):
        policy = FastPolicy(backend=backend, dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
        if model_name == "af3":
            model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
            gathers = model.atom_gathers(batch)
            emb = model.run_trunk(batch, num_recycles=0, generator=torch.Generator(device="cpu").manual_seed(seed), gathers=gathers)
            close_pair(emb)
        else:
            b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=0, sampling_steps=1, samples=1, msa_indices=None,
                draws=draws, mode="recompute", precision=b2_prec, config=config, offload=boltz2_model.Offload(),
            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    gpu_stats = _query_gpu_stats(device)
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "n_blocks": int(state["n_blocks"]),
        "sampled_blocks": sorted(state["sampled"]),
        "elapsed_s": elapsed_s,
        **gpu_stats,
        "trimul_summary": _aggregate_trimul_iter1(trimul_cells),
        "triattn_summary": _aggregate_triattn_iter1(triattn_cells),
        "trimul_cells": trimul_cells,
        "triattn_cells": triattn_cells,
    }


def _run_dry(device: torch.device, seed: int) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(seed)
    n, c, h, d = 80, 32, 4, 32
    act = torch.randn((n, n, c), generator=gen, device=device, dtype=torch.bfloat16) * 0.4
    idx = torch.arange(n, device=device)
    act[idx, idx] *= 25.0
    mask = torch.ones((n, n), device=device, dtype=torch.bfloat16)
    mask[72:, :] = 0
    mask[:, 72:] = 0

    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        ln_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        w_projection=(torch.randn((c, 2 * c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        w_gate=(torch.randn((c, 2 * c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        center_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        center_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        w_output=(torch.randn((c, c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        w_gating=(torch.randn((c, c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
    )
    hd = h * d
    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, h), generator=gen, device=device) * 4.0).to(torch.bfloat16),
        q=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        k=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        v=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        gate=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        output=(torch.randn((hd, c), generator=gen, device=device) * (hd**-0.5)).to(torch.bfloat16),
        num_heads=h,
    )
    tm_res = evaluate_trimul_iter1(
        act, mask, w_tm, outgoing=True, fast_variance=True, sample_rows=16, c_chunk=16, seed=seed
    )
    ta_res = evaluate_triattn_exact_pruning(
        act, mask, w_ta, transpose=False, fast_variance=True,
        bias_from_untransposed=True, key_mask_swapped=True, mask_mode="where",
        sample_rows=16, seed=seed,
    )
    return {
        "gate": "gate60b",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": {
            "synthetic_dry": {
                "model": "synthetic_dry",
                "tokens": n,
                "trimul_summary": _aggregate_trimul_iter1([tm_res]),
                "triattn_summary": _aggregate_triattn_iter1([ta_res]),
            }
        },
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 60b: Block-Hadamard TriMul & Exact Centered CS TriAttn Pruning")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--trimul-rows", type=int, default=64)
    p.add_argument("--triattn-rows", type=int, default=32)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    if args.dry:
        payload = _run_dry(device, seed=args.seed)
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        bad = [m for m in models if m not in SUPPORTED_MODELS]
        if not models or bad:
            raise ValueError(f"unsupported --models {models}; expected subset of {SUPPORTED_MODELS}")
        results: dict[str, Any] = {}
        for model_name in models:
            results[model_name] = run_model_probe(
                model_name,
                case_dir=args.case_dir,
                backend=args.backend,
                device=device,
                weights_path=args.weights,
                trimul_rows=args.trimul_rows,
                triattn_rows=args.triattn_rows,
                c_chunk=args.c_chunk,
                seed=args.seed,
            )
        payload = {
            "gate": "gate60b",
            "mode": "real",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "torch": torch.__version__,
            "models": results,
            "passed": True,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
