"""Gate 60c (Iter 2): Randomized Hadamard + Outlier-Split TriMul & Weight-Folded R32 TriAttn.

Addresses Gate 60b (30461) findings directly without editing src/:
  - Part A (TriMul): Replaces bare Sylvester H_64 (which spiked DC mode kurtosis 16-21x) with
    sign-flipped orthonormal Hadamard R_64 / R_256 = H_B @ diag(+-1), evaluates single-GEMM NVFP4,
    MXFP8, and zero-micro-scale per-row INT8 with top-p% and 1-pass RMS-threshold sparse BF16/INT8
    outlier residuals, plus dense 2-term R_64 NVFP4 and asymmetric INT8(a) x NVFP4(b).
  - Part B (TriAttn): Tests zero-cost weight-folded head-dim rotation R_32 (W_q' = W_q R_32,
    W_k' = W_k R_32) across MXFP8, INT8, NVFP4, 2-stage NVFP4/INT4 screen -> exact refine, and
    measures sequence-order fine-tile oracle sparsity across (B_q, B_k) in {(1,16)..(16,16)}.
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
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _kurtosis,
    _null_mean,
    _patched_attrs,
    _project_trimul_slices,
    _query_gpu_stats,
    _ratio_record,
    _sampled_blocks,
    _select_top_mask,
    _StopAfterPairformer,
    _trimul_epilogue,
    error_summary,
    per_vector_errors,
    quant_int8_sym,
    quant_mxfp8,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import (  # noqa: E402
    hadamard_matrix,
    quant_int8_per_row,
    quant_nvfp4_per_channel,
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

_SIGN_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


# ------------------------------------------------------------------ Randomized Hadamard & Quantizers


def _hadamard_signs(k_pad: int, seed: int, device: torch.device) -> torch.Tensor:
    key = (k_pad, seed, str(device))
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (k_pad,), generator=gen, dtype=torch.int64)
    signs = torch.where(bits == 0, -1.0, 1.0).to(device=device, dtype=torch.float32)
    _SIGN_CACHE[key] = signs
    return signs


def rand_block_hadamard(x: torch.Tensor, block: int = 64, *, seed: int = 42) -> torch.Tensor:
    """Apply DC-free orthonormal sign-flipped Block-Hadamard ``R_B = diag(+-1) @ H_B`` along dim=-1."""
    xf = x.float()
    k = xf.shape[-1]
    pad = (-k) % block
    xp = F.pad(xf, (0, pad)) if pad else xf
    signs = _hadamard_signs(xp.shape[-1], seed, xf.device)
    signed = xp * signs
    h_mat = hadamard_matrix(block, xf.device)
    return (signed.unflatten(-1, (-1, block)) @ h_mat.t()).flatten(-2)


def quant_int8_per_channel(x: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 with one FP32 scale per leading channel ``c`` (for sparse outlier storage)."""
    xf = x.float()
    reduce_dims = tuple(range(1, xf.ndim))
    amax = xf.abs().amax(dim=reduce_dims, keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    return torch.where(amax > 0, q * scale, torch.zeros_like(xf)).to(x.dtype)


def quant_int4_per_row(x: torch.Tensor) -> torch.Tensor:
    """Symmetric signed INT4 ([-7, 7]) with one FP32 scale per vector along ``dim=-1``."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0)
    return torch.where(amax > 0, q * scale, torch.zeros_like(xf)).to(x.dtype)


def _quant_nvfp4_head(x: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Apply per-head NVFP4 to 4D ``[R, H, N, D]`` tensor."""
    r, h, n, d = x.shape
    flat = x.reshape(r * h, n, d)
    return quant_nvfp4_per_channel(flat, group_size).reshape(r, h, n, d)


def _outlier_split_bmm(
    lc: torch.Tensor,
    rc: torch.Tensor,
    mask_l: torch.Tensor,
    mask_r: torch.Tensor,
    base_mm: torch.Tensor,
    *,
    quant_fn: Callable[[torch.Tensor], torch.Tensor],
    rot_block: int | None,
    seed: int = 42,
    sparse_int8: bool = False,
) -> torch.Tensor:
    """Compute ``sparse_outliers + quant(transform(remainder))`` contraction cleanly."""
    l_sp = torch.where(mask_l, lc, torch.zeros_like(lc))
    r_sp = torch.where(mask_r, rc, torch.zeros_like(rc))
    l_rem = torch.where(mask_l, torch.zeros_like(lc), lc)
    r_rem = torch.where(mask_r, torch.zeros_like(rc), rc)

    lq_rem = quant_fn(rand_block_hadamard(l_rem, rot_block, seed=seed) if rot_block else l_rem)
    rq_rem = quant_fn(rand_block_hadamard(r_rem, rot_block, seed=seed) if rot_block else r_rem)

    if sparse_int8:
        # Pure 4-bit bulk + sparse INT8 outlier storage without keeping any dense BF16 copy
        l_sp_q = torch.where(mask_l, quant_int8_per_channel(l_sp), torch.zeros_like(l_sp))
        r_sp_q = torch.where(mask_r, quant_int8_per_channel(r_sp), torch.zeros_like(r_sp))
        if rot_block:
            l_tot = rand_block_hadamard(l_sp_q, rot_block, seed=seed) + lq_rem
            r_tot = rand_block_hadamard(r_sp_q, rot_block, seed=seed) + rq_rem
        else:
            l_tot = l_sp_q + lq_rem
            r_tot = r_sp_q + rq_rem
        return torch.bmm(l_tot, r_tot.transpose(1, 2))

    # Sparse BF16 outliers exact contribution + quantized remainder GEMM
    mm_rem_exact = torch.bmm(l_rem, r_rem.transpose(1, 2))
    return (base_mm - mm_rem_exact) + torch.bmm(lq_rem, rq_rem.transpose(1, 2))


# ------------------------------------------------------------------ Part A: TriMul R-Hadamard & Outlier-Split


def evaluate_trimul_iter2(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    sample_rows: int = 64,
    c_chunk: int = 16,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate DC-free Randomized Hadamard, outlier-split, and native per-row INT8 schemes on TriMul."""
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

    arm_names = (
        "r64_nvfp4",
        "r64_mxfp8_1x32",
        "r256_mxfp8_1x32",
        "r64_int8_per_row",
        "r256_int8_per_row",
        "r64_int8_1x128",
        "r64_nvfp4_dense_2t",
        "unrot_top2_bf16_nvfp4",
        "unrot_top5_bf16_nvfp4",
        "r64_top1_bf16_nvfp4",
        "r64_top2_bf16_nvfp4",
        "r64_top5_bf16_nvfp4",
        "r64_top2_int8_nvfp4",
        "r64_thresh25_bf16_nvfp4",
        "r64_thresh30_bf16_nvfp4",
        "r64_top1_bf16_mxfp8",
        "r64_top2_bf16_mxfp8",
        "r64_top1_bf16_int8row",
        "r64_top2_bf16_int8row",
        "r64_asym_int8a_top2nvfp4b",
    )

    raw_ref = torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32)
    raw_nulls = [torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for _ in range(3)]
    raw_arms = {name: torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for name in arm_names}

    kurt_raw_val = 0.0
    kurt_r64_val = 0.0
    kurt_r256_val = 0.0
    t25_fracs: list[float] = []
    t30_fracs: list[float] = []

    q_nv4 = lambda t: quant_nvfp4_per_channel(t, 16)  # noqa: E731
    q_mx = lambda t: quant_mxfp8(t, 32)  # noqa: E731

    for c0 in range(0, c, c_chunk):
        c1 = min(c0 + c_chunk, c)
        lc = left_all[c0:c1].float()
        rc = right_all[c0:c1].float()
        base_mm = torch.bmm(lc, rc.transpose(1, 2))
        raw_ref[c0:c1] = base_mm

        for s_idx in range(3):
            gen = torch.Generator(device=act.device).manual_seed(seed * 1009 + c0 * 17 + s_idx)
            raw_nulls[s_idx][c0:c1] = torch.bmm(_bf16_ulp_noise(lc, gen), _bf16_ulp_noise(rc, gen).transpose(1, 2))

        lr64 = rand_block_hadamard(lc, 64, seed=42)
        rr64 = rand_block_hadamard(rc, 64, seed=42)
        lr256 = rand_block_hadamard(lc, 256, seed=42)
        rr256 = rand_block_hadamard(rc, 256, seed=42)
        if c0 == 0:
            kurt_raw_val = _kurtosis(rc)
            kurt_r64_val = _kurtosis(rr64)
            kurt_r256_val = _kurtosis(rr256)

        # Pure R_B rotated single GEMMs & dense 2-term NVFP4
        lr64_n4 = q_nv4(lr64)
        rr64_n4 = q_nv4(rr64)
        mm_r64_n4 = torch.bmm(lr64_n4, rr64_n4.transpose(1, 2))
        raw_arms["r64_nvfp4"][c0:c1] = mm_r64_n4
        raw_arms["r64_nvfp4_dense_2t"][c0:c1] = (
            mm_r64_n4
            + torch.bmm(lr64_n4, q_nv4(rr64 - rr64_n4).transpose(1, 2))
            + torch.bmm(q_nv4(lr64 - lr64_n4), rr64_n4.transpose(1, 2))
        )
        del lr64_n4, rr64_n4, mm_r64_n4

        raw_arms["r64_mxfp8_1x32"][c0:c1] = torch.bmm(q_mx(lr64), q_mx(rr64).transpose(1, 2))
        raw_arms["r256_mxfp8_1x32"][c0:c1] = torch.bmm(q_mx(lr256), q_mx(rr256).transpose(1, 2))
        raw_arms["r64_int8_per_row"][c0:c1] = torch.bmm(
            quant_int8_per_row(lr64), quant_int8_per_row(rr64).transpose(1, 2)
        )
        raw_arms["r256_int8_per_row"][c0:c1] = torch.bmm(
            quant_int8_per_row(lr256), quant_int8_per_row(rr256).transpose(1, 2)
        )
        raw_arms["r64_int8_1x128"][c0:c1] = torch.bmm(
            quant_int8_sym(lr64, 128), quant_int8_sym(rr64, 128).transpose(1, 2)
        )
        del lr256, rr256

        # Precompute top-1/2/5 masks and 1-pass RMS-threshold masks
        l_abs = lc.abs().flatten(1)
        r_abs = rc.abs().flatten(1)
        m1_l = _select_top_mask(l_abs, 0.01, dim=-1).view_as(lc)
        m1_r = _select_top_mask(r_abs, 0.01, dim=-1).view_as(rc)
        m2_l = _select_top_mask(l_abs, 0.02, dim=-1).view_as(lc)
        m2_r = _select_top_mask(r_abs, 0.02, dim=-1).view_as(rc)
        m5_l = _select_top_mask(l_abs, 0.05, dim=-1).view_as(lc)
        m5_r = _select_top_mask(r_abs, 0.05, dim=-1).view_as(rc)

        raw_arms["unrot_top2_bf16_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, m2_l, m2_r, base_mm, quant_fn=q_nv4, rot_block=None
        )
        raw_arms["unrot_top5_bf16_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, m5_l, m5_r, base_mm, quant_fn=q_nv4, rot_block=None
        )
        raw_arms["r64_top1_bf16_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, m1_l, m1_r, base_mm, quant_fn=q_nv4, rot_block=64
        )
        raw_arms["r64_top2_bf16_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, m2_l, m2_r, base_mm, quant_fn=q_nv4, rot_block=64
        )
        raw_arms["r64_top5_bf16_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, m5_l, m5_r, base_mm, quant_fn=q_nv4, rot_block=64
        )
        raw_arms["r64_top2_int8_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, m2_l, m2_r, base_mm, quant_fn=q_nv4, rot_block=64, sparse_int8=True
        )

        # 1-pass zero-sort RMS-threshold outlier detection
        l_rms = lc.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
        r_rms = rc.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
        mt25_l = lc.abs() > (2.5 * l_rms)
        mt25_r = rc.abs() > (2.5 * r_rms)
        mt30_l = lc.abs() > (3.0 * l_rms)
        mt30_r = rc.abs() > (3.0 * r_rms)
        t25_fracs.append(float(mt25_r.float().mean().item()))
        t30_fracs.append(float(mt30_r.float().mean().item()))
        raw_arms["r64_thresh25_bf16_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, mt25_l, mt25_r, base_mm, quant_fn=q_nv4, rot_block=64
        )
        raw_arms["r64_thresh30_bf16_nvfp4"][c0:c1] = _outlier_split_bmm(
            lc, rc, mt30_l, mt30_r, base_mm, quant_fn=q_nv4, rot_block=64
        )
        del mt25_l, mt25_r, mt30_l, mt30_r

        raw_arms["r64_top1_bf16_mxfp8"][c0:c1] = _outlier_split_bmm(
            lc, rc, m1_l, m1_r, base_mm, quant_fn=q_mx, rot_block=64
        )
        raw_arms["r64_top2_bf16_mxfp8"][c0:c1] = _outlier_split_bmm(
            lc, rc, m2_l, m2_r, base_mm, quant_fn=q_mx, rot_block=64
        )
        raw_arms["r64_top1_bf16_int8row"][c0:c1] = _outlier_split_bmm(
            lc, rc, m1_l, m1_r, base_mm, quant_fn=quant_int8_per_row, rot_block=64
        )
        raw_arms["r64_top2_bf16_int8row"][c0:c1] = _outlier_split_bmm(
            lc, rc, m2_l, m2_r, base_mm, quant_fn=quant_int8_per_row, rot_block=64
        )

        # Asymmetric: thin band a in R_64 INT8 1x32, persistent b in top2 BF16 + R_64 NVFP4 (~3.5x b VRAM cut)
        r_sp2 = torch.where(m2_r, rc, torch.zeros_like(rc))
        r_rem2 = torch.where(m2_r, torch.zeros_like(rc), rc)
        a_i8 = quant_int8_sym(lr64, 32)
        b_rem_n4 = q_nv4(rand_block_hadamard(r_rem2, 64, seed=42))
        b_sp_rot = rand_block_hadamard(r_sp2, 64, seed=42)
        raw_arms["r64_asym_int8a_top2nvfp4b"][c0:c1] = torch.bmm(a_i8, (b_rem_n4 + b_sp_rot).transpose(1, 2))
        del lr64, rr64, r_sp2, r_rem2, a_i8, b_rem_n4, b_sp_rot
        del m1_l, m1_r, m2_l, m2_r, m5_l, m5_r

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
    for name in arm_names:
        arm_raw = raw_arms[name]
        raw_err = per_vector_errors(arm_raw.movedim(0, -1), raw_ref_rnc, valid_vec)
        blk_out = _trimul_epilogue(arm_raw, x_rows, w, fast_variance=fast_variance)
        blk_err = per_vector_errors(blk_out, blk_ref, valid_vec)
        arm_results[name] = {
            "raw_vs_null": _ratio_record(raw_err, null_raw),
            "block_vs_null": _ratio_record(blk_err, null_blk),
        }

    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "channels": c,
        "outgoing": bool(outgoing),
        "anatomy": {
            "kurtosis_raw": kurt_raw_val,
            "kurtosis_r64": kurt_r64_val,
            "kurtosis_r256": kurt_r256_val,
            "thresh25_sp_frac": round(float(statistics.fmean(t25_fracs)), 4),
            "thresh30_sp_frac": round(float(statistics.fmean(t30_fracs)), 4),
        },
        "arms": arm_results,
    }


# ------------------------------------------------------------------ Part B: Weight-Folded R32 TriAttn & Fine Tiles


def _fine_tile_dead_frac(dead_bhqk: torch.Tensor, valid_bhqk: torch.Tensor, bq: int, bk: int) -> tuple[int, int]:
    """Return ``(all_dead_valid_tiles, total_valid_tiles)`` for 2D ``[bq, bk]`` blocks."""
    rb, h, q_len, k_len = dead_bhqk.shape
    nq = math.ceil(q_len / bq)
    nk = math.ceil(k_len / bk)
    pq = nq * bq - q_len
    pk = nk * bk - k_len
    d_p = F.pad(dead_bhqk, (0, pk, 0, pq), value=True) if (pq or pk) else dead_bhqk
    v_p = F.pad(valid_bhqk, (0, pk, 0, pq), value=False) if (pq or pk) else valid_bhqk
    d_blk = d_p.reshape(rb, h, nq, bq, nk, bk)
    v_blk = v_p.reshape(rb, h, nq, bq, nk, bk)
    has_val = v_blk.any(dim=(3, 5))
    all_dead = d_blk.all(dim=(3, 5)) & has_val
    return int(all_dead.sum().item()), int(has_val.sum().item())


def evaluate_triattn_iter2(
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
    row_chunk: int = 8,
) -> dict[str, Any]:
    """Evaluate R_32 weight-folded low-bit Q/K/V, 2-stage NVFP4/INT4->BF16 refine, and fine tiles."""
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads
    inv_sqrt_d = dim**-0.5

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

    all_null_stats = []
    for s_idx in range(3):
        g_q = torch.Generator(device=act.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=act.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=act.device).manual_seed(seed * 2011 + 300 + s_idx)
        g_b = torch.Generator(device=act.device).manual_seed(seed * 2011 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_sub, g_q), _bf16_ulp_noise(k_sub, g_k), _bf16_ulp_noise(v_sub, g_v),
            _bf16_ulp_noise(bias_v, g_b), km_sub, mask_mode=mask_mode,
        )
        all_null_stats.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
    null_all = _null_mean(all_null_stats)

    # Zero-cost weight-folded R_32 orthogonal transform along D=32
    q_r32 = rand_block_hadamard(q_sub, 32, seed=101)
    k_r32 = rand_block_hadamard(k_sub, 32, seed=101)

    qkv_arms: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
        "qk_mxfp8_raw": (quant_mxfp8(q_sub, 32).float(), quant_mxfp8(k_sub, 32).float(), v_sub),
        "qk_mxfp8_r32": (quant_mxfp8(q_r32, 32).float(), quant_mxfp8(k_r32, 32).float(), v_sub),
        "qk_int8_raw": (quant_int8_per_row(q_sub).float(), quant_int8_per_row(k_sub).float(), v_sub),
        "qk_int8_r32": (quant_int8_per_row(q_r32).float(), quant_int8_per_row(k_r32).float(), v_sub),
        "qkv_int8_r32": (quant_int8_per_row(q_r32).float(), quant_int8_per_row(k_r32).float(), quant_int8_per_row(v_sub)),
        "qk_nvfp4_raw": (_quant_nvfp4_head(q_sub, 16).float(), _quant_nvfp4_head(k_sub, 16).float(), v_sub),
        "qk_nvfp4_r32": (_quant_nvfp4_head(q_r32, 16).float(), _quant_nvfp4_head(k_r32, 16).float(), v_sub),
    }

    arms_results: dict[str, Any] = {}
    for name, (qa, ka, va) in qkv_arms.items():
        ao = _fp32_attn(qa, ka, va, bias_v, km_sub, mask_mode=mask_mode)
        err = per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
        arms_results[name] = _ratio_record(err, null_all)

    # 2-stage low-bit QK screening + exact BF16/FP32 refine & fine-tile oracle sweep
    q_n4_r = qkv_arms["qk_nvfp4_r32"][0]
    k_n4_r = qkv_arms["qk_nvfp4_r32"][1]
    q_i4_r = quant_int4_per_row(q_r32).float()
    k_i4_r = quant_int4_per_row(k_r32).float()

    s2_outs = {
        k: torch.empty_like(ref_out)
        for k in ("stage2_nvfp4_r32_d10", "stage2_nvfp4_r32_d12", "stage2_nvfp4_r32_d14", "stage2_int4_r32_d12")
    }
    s2_skips = {k: 0 for k in s2_outs}
    total_valid_logits = 0
    fine_specs = ((1, 16), (1, 32), (4, 16), (8, 16), (16, 16))
    fine_counts = {f"oracle_{bq}x{bk}_d12": [0, 0] for bq, bk in fine_specs}

    b_f32 = bias_v.float()[None]
    for r0 in range(0, r_cnt, row_chunk):
        r1 = min(r0 + row_chunk, r_cnt)
        km = km_sub[r0:r1, None, None, :].bool()
        km_exp = km.expand(r1 - r0, heads, n_v, n_v)
        total_valid_logits += int(km_exp.sum().item())
        vr = v_sub[r0:r1].float()

        s_exact = torch.einsum("bhqd,bhkd->bhqk", q_sub[r0:r1].float(), k_sub[r0:r1].float()) * inv_sqrt_d + b_f32
        s_n4 = torch.einsum("bhqd,bhkd->bhqk", q_n4_r[r0:r1], k_n4_r[r0:r1]) * inv_sqrt_d + b_f32
        s_i4 = torch.einsum("bhqd,bhkd->bhqk", q_i4_r[r0:r1], k_i4_r[r0:r1]) * inv_sqrt_d + b_f32

        if mask_mode == "where":
            s_exact = s_exact.masked_fill(~km, FLOAT32_MIN)
            s_n4 = s_n4.masked_fill(~km, FLOAT32_MIN)
            s_i4 = s_i4.masked_fill(~km, FLOAT32_MIN)
        else:
            s_exact = s_exact - ADDITIVE_MASK_VALUE * (~km).float()
            s_n4 = s_n4 - ADDITIVE_MASK_VALUE * (~km).float()
            s_i4 = s_i4 - ADDITIVE_MASK_VALUE * (~km).float()

        # Fine-tile sequence-order oracle sparsity at delta = 12
        dead_exact_d12 = (s_exact - s_exact.amax(dim=-1, keepdim=True)) < -12.0
        for bq, bk in fine_specs:
            ad, tv = _fine_tile_dead_frac(dead_exact_d12, km_exp, bq, bk)
            fine_counts[f"oracle_{bq}x{bk}_d12"][0] += ad
            fine_counts[f"oracle_{bq}x{bk}_d12"][1] += tv

        mn4 = s_n4.amax(dim=-1, keepdim=True)
        for name, dlt in (("stage2_nvfp4_r32_d10", 10.0), ("stage2_nvfp4_r32_d12", 12.0), ("stage2_nvfp4_r32_d14", 14.0)):
            drop = ((s_n4 - mn4) < -dlt) & km_exp
            s2_skips[name] += int(drop.sum().item())
            w_s = torch.softmax(s_exact.masked_fill(drop, float("-inf")), dim=-1)
            s2_outs[name][r0:r1] = torch.einsum("bhqk,bhkd->bhqd", w_s, vr)

        mi4 = s_i4.amax(dim=-1, keepdim=True)
        drop_i4 = ((s_i4 - mi4) < -12.0) & km_exp
        s2_skips["stage2_int4_r32_d12"] += int(drop_i4.sum().item())
        w_si4 = torch.softmax(s_exact.masked_fill(drop_i4, float("-inf")), dim=-1)
        s2_outs["stage2_int4_r32_d12"][r0:r1] = torch.einsum("bhqk,bhkd->bhqd", w_si4, vr)

    stage2_results: dict[str, Any] = {}
    for name, out_t in s2_outs.items():
        err = per_vector_errors(out_t.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
        stage2_results[name] = {
            "skip_frac": round(s2_skips[name] / max(total_valid_logits, 1), 4),
            "vs_all_null": _ratio_record(err, null_all),
        }

    fine_oracle = {
        k: round(v[0] / max(v[1], 1), 4) for k, v in fine_counts.items()
    }

    return {
        "transpose": bool(transpose),
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "qkv_arms": arms_results,
        "stage2_arms": stage2_results,
        "fine_oracle_skip_d12": fine_oracle,
    }


# ------------------------------------------------------------------ Aggregation & Real Model Driver


def _aggregate_trimul_iter2(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    out: dict[str, Any] = {}
    for name in cells[0]["arms"]:
        out[name] = {
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "total": len(cells),
            "worst_ratio_max": max(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells),
            "worst_ratio_median": round(
                float(statistics.median(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3
            ),
        }
    return out


def _aggregate_triattn_iter2(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    qkv_sum: dict[str, Any] = {}
    for name in cells[0]["qkv_arms"]:
        qkv_sum[name] = {
            "ruleB_pass": sum(1 for c in cells if c["qkv_arms"][name]["pass_ruleB"]),
            "rule7_pass": sum(1 for c in cells if c["qkv_arms"][name]["pass_rule7"]),
            "total": len(cells),
            "worst_ratio_max": max(c["qkv_arms"][name]["worst_ratio"] for c in cells),
            "worst_ratio_median": round(
                float(statistics.median(c["qkv_arms"][name]["worst_ratio"] for c in cells)), 3
            ),
        }
    s2_sum: dict[str, Any] = {}
    for name in cells[0]["stage2_arms"]:
        s2_sum[name] = {
            "skip_frac_mean": round(float(statistics.fmean(c["stage2_arms"][name]["skip_frac"] for c in cells)), 4),
            "ruleB_all_pass": sum(1 for c in cells if c["stage2_arms"][name]["vs_all_null"]["pass_ruleB"]),
            "rule7_all_pass": sum(1 for c in cells if c["stage2_arms"][name]["vs_all_null"]["pass_rule7"]),
            "worst_all_max": max(c["stage2_arms"][name]["vs_all_null"]["worst_ratio"] for c in cells),
            "total": len(cells),
        }
    fine_sum = {
        k: round(float(statistics.fmean(c["fine_oracle_skip_d12"][k] for c in cells)), 4)
        for k in cells[0]["fine_oracle_skip_d12"]
    }
    return {"qkv": qkv_sum, "stage2": s2_sum, "fine_oracle_skip_d12": fine_sum}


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
    """Run one resident pass through trunk pairformer and probe sampled blocks cleanly."""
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
            cell = evaluate_trimul_iter2(
                act, pair_mask, w, outgoing=outgoing,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                sample_rows=trimul_rows, c_chunk=c_chunk, seed=seed + state["block_idx"] * 2 + int(outgoing),
            )
            cell["block"] = state["block_idx"]
            trimul_cells.append(cell)
        return orig_trimul(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        if state["in_pf"] and state["block_idx"] in state["sampled"]:
            ta = evaluate_triattn_iter2(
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
        "trimul_summary": _aggregate_trimul_iter2(trimul_cells),
        "triattn_summary": _aggregate_triattn_iter2(triattn_cells),
        "trimul_cells": trimul_cells,
        "triattn_cells": triattn_cells,
    }


def _run_dry(device: torch.device, seed: int) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(seed)
    n, c, h, d = 80, 32, 4, 32
    act = torch.randn((n, n, c), generator=gen, device=device, dtype=torch.bfloat16) * 0.4 + 0.35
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
    tm_res = evaluate_trimul_iter2(
        act, mask, w_tm, outgoing=True, fast_variance=True, sample_rows=16, c_chunk=16, seed=seed
    )
    ta_res = evaluate_triattn_iter2(
        act, mask, w_ta, transpose=False, fast_variance=True,
        bias_from_untransposed=True, key_mask_swapped=True, mask_mode="where",
        sample_rows=16, seed=seed,
    )
    return {
        "gate": "gate60c",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": {
            "synthetic_dry": {
                "model": "synthetic_dry",
                "tokens": n,
                "trimul_summary": _aggregate_trimul_iter2([tm_res]),
                "triattn_summary": _aggregate_triattn_iter2([ta_res]),
            }
        },
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 60c: R-Hadamard + Outlier-Split TriMul & R32 TriAttn")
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
            "gate": "gate60c",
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
