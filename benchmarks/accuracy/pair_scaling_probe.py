"""Gate 42b Level-2 falsification probe: softmax-peak-anchored FP bias and 2D axis-transfer scaling.

Tests two hypotheses left open by Gate 42 (Job 26449) on the 6 cached real AF3 layer-36 captures:
1. Softmax-peak-anchored floating-point & clipped bias encoding (delta = anchor - b >= 0), aligning
   floating-point's finest exponent density near 0 directly with softmax sensitivity exp(-delta).
2. 2D axis-transfer scaling controls (RoMeo / SmoothQuant / K-mean / V-mean / contraction-axis V /
   channel-sort / Hadamard + outlier-row retention) and channel-vs-row outlier anatomy on Q/K, P/V,
   and K=128 LayerNorm(act) @ W_qkvg.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from benchmarks.accuracy.attention_input_error import (
    E4M3_MAX,
    RULE_7_BAR,
    RULE_B_BAR,
    hadamard,
    int8_max_anchored,
    summary,
)
from benchmarks.accuracy.operation_error import per_vector_errors
from benchmarks.accuracy.pair_outlier_precision_probe import (
    FP32_BYTES,
    _apply_grouped_last,
    _compute_nulls_and_ref,
    _ratio_dict,
    _repo_clean_state,
    _round_e4m3,
    apply_sparse_residual,
    m2_p_flex,
    quant_fp8_1x32,
    quant_int8_sym,
    quant_mxfp8,
    quant_nvfp4,
)
from src.kernels.constants import LAYER_NORM_EPS
from src.kernels.fused_linear import layer_norm_linear
from src.kernels.primitives import layer_norm
from src.ops.weights import TriangleAttentionWeights

# Unsigned 4-bit floating-point grids (16 non-negative levels; freed sign bit buys precision/range).
UFP4_E2M2_GRID = (
    0.0, 0.25, 0.5, 0.75,
    1.0, 1.25, 1.5, 1.75,
    2.0, 2.5, 3.0, 3.5,
    4.0, 5.0, 6.0, 7.0,
)
UFP4_E3M1_GRID = (
    0.0, 0.5, 1.0, 1.5,
    2.0, 3.0, 4.0, 6.0,
    8.0, 12.0, 16.0, 24.0,
    32.0, 48.0, 64.0, 96.0,
)
# Unsigned 4-bit log-logit grid tuned for delta in [0, 16] natural logits (scale-free row-max test).
UFP4_LOGIT_GRID = (
    0.0, 0.125, 0.25, 0.375,
    0.5, 0.75, 1.0, 1.25,
    1.5, 2.0, 2.5, 3.25,
    4.0, 5.5, 8.0, 12.0,
)


def _round_grid_nonneg(x: torch.Tensor, grid_vals: tuple[float, ...]) -> torch.Tensor:
    """Round non-negative ``x`` to nearest entry in strictly increasing ``grid_vals`` (ties to lower)."""
    grid = torch.tensor(grid_vals, device=x.device, dtype=torch.float32)
    mids = 0.5 * (grid[:-1] + grid[1:])
    xf = x.float().clamp(min=grid[0].item(), max=grid[-1].item())
    idx = torch.bucketize(xf, mids)
    return grid[idx].to(x.dtype)


def round_ufp8_e4m4(x: torch.Tensor) -> torch.Tensor:
    """Unsigned 8-bit FP (0 sign, 4 exp bias=7, 4 mantissa; 256 levels in [0, 496.0])."""
    xf = x.float().clamp(min=0.0, max=496.0)
    # Subnormals: e=0, step = 2^-10 = 1/1024, values in [0, 15/1024]
    sub_cutoff = 2.0 ** -6
    sub = torch.round(xf * 1024.0) / 1024.0
    # Normals: x in [2^-6, 496], exp = floor(log2(x)) in [-6, 8], mantissa step = 2^(exp - 4)
    safe = xf.clamp_min(sub_cutoff)
    exp = torch.floor(torch.log2(safe)).clamp(min=-6.0, max=8.0)
    step = torch.pow(2.0, exp - 4.0)
    norm = torch.round(safe / step) * step
    out = torch.where(xf < sub_cutoff, sub, norm).clamp(min=0.0, max=496.0)
    return out.to(x.dtype)


# ------------------------------------------------------------------ Part 1: Peak-anchored bias encoders


def _row_max_bias(b_nat: torch.Tensor, pair_valid: torch.Tensor) -> torch.Tensor:
    """Per-(head, query) max over valid keys in natural logits."""
    v = pair_valid.expand_as(b_nat)
    neg = torch.full_like(b_nat, float("-inf"))
    hi = torch.where(v, b_nat, neg).amax(dim=-1, keepdim=True)
    return torch.where(torch.isfinite(hi), hi, torch.zeros_like(hi))


def encode_bias_rowmax_scale_free(b_nat: torch.Tensor, pair_valid: torch.Tensor, fmt: str) -> torch.Tensor:
    """Softmax-invariant row-max shift ``delta = m_row - b_nat >= 0`` encoded directly without group scales.

    Returns reconstructed ``b_hat_nat = m_row - quant(delta)`` (softmax-identical to ``-quant(delta)``).
    """
    m_row = _row_max_bias(b_nat, pair_valid)
    v = pair_valid.expand_as(b_nat)
    delta = torch.where(v, (m_row - b_nat).clamp_min(0.0), torch.zeros_like(b_nat))
    if fmt == "fp8_e4m3":
        dq = _round_e4m3(delta)
    elif fmt == "ufp8_e4m4":
        dq = round_ufp8_e4m4(delta)
    elif fmt == "ufp4_e3m1":
        dq = _round_grid_nonneg(delta, UFP4_E3M1_GRID)
    elif fmt == "ufp4_logit":
        dq = _round_grid_nonneg(delta, UFP4_LOGIT_GRID)
    else:
        raise ValueError(f"unknown scale-free bias fmt {fmt!r}")
    return torch.where(v, m_row - dq, b_nat)


def encode_bias_rowmax_grouped(b_nat: torch.Tensor, pair_valid: torch.Tensor, fmt: str,
                               group_size: int) -> torch.Tensor:
    """Softmax-invariant row-max shift ``delta = m_row - b_nat >= 0``, then per-group microscaled."""
    m_row = _row_max_bias(b_nat, pair_valid)
    v = pair_valid.expand_as(b_nat)
    delta = torch.where(v, (m_row - b_nat).clamp_min(0.0), torch.zeros_like(b_nat))
    if fmt == "fp8_e4m3":
        dq = quant_fp8_1x32(delta, group_size, pair_valid)
    elif fmt == "mxfp8":
        dq = quant_mxfp8(delta, group_size, pair_valid)
    elif fmt == "nvfp4":
        dq = quant_nvfp4(delta, group_size, pair_valid)
    else:
        raise ValueError(f"unknown rowmax grouped fmt {fmt!r}")
    return torch.where(v, m_row - dq, b_nat)


def encode_bias_group_peak(b_nat: torch.Tensor, pair_valid: torch.Tensor, fmt: str,
                           group_size: int = 32, clip_logits: float | None = None) -> torch.Tensor:
    """Per-group max-anchored ``delta = hi_g - b_nat >= 0`` encoded in unsigned FP8/FP4 or clipped INT4."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        neg = torch.full_like(grp, float("-inf"))
        hi = torch.where(mask_g, grp, neg).amax(dim=-1, keepdim=True)
        has = torch.isfinite(hi)
        hi_s = torch.where(has, hi, torch.zeros_like(hi))
        delta = torch.where(mask_g, (hi_s - grp).clamp_min(0.0), torch.zeros_like(grp))
        if clip_logits is not None:
            delta_c = delta.clamp(max=clip_logits)
        else:
            delta_c = delta
        dmax = delta_c.amax(dim=-1, keepdim=True)

        if fmt == "fp8_e4m3":
            scale = torch.where(dmax > 0, dmax / E4M3_MAX, torch.ones_like(dmax)).clamp_min(1e-30)
            dq = _round_e4m3(delta_c / scale) * scale
        elif fmt == "mxfp8":
            raw = (dmax / E4M3_MAX).clamp_min(2.0 ** -127)
            exp = torch.clamp(torch.ceil(torch.log2(raw)), min=-127.0, max=127.0)
            scale = torch.where(dmax > 0, torch.pow(2.0, exp), torch.ones_like(dmax))
            dq = _round_e4m3(delta_c / scale) * scale
        elif fmt == "ufp8_e4m4":
            scale = torch.where(dmax > 0, dmax / 496.0, torch.ones_like(dmax)).clamp_min(1e-30)
            dq = round_ufp8_e4m4(delta_c / scale) * scale
        elif fmt == "ufp4_e2m2":
            scale = torch.where(dmax > 0, dmax / UFP4_E2M2_GRID[-1], torch.ones_like(dmax)).clamp_min(1e-30)
            dq = _round_grid_nonneg(delta_c / scale, UFP4_E2M2_GRID) * scale
        elif fmt == "ufp4_e3m1":
            scale = torch.where(dmax > 0, dmax / UFP4_E3M1_GRID[-1], torch.ones_like(dmax)).clamp_min(1e-30)
            dq = _round_grid_nonneg(delta_c / scale, UFP4_E3M1_GRID) * scale
        elif fmt == "int4":
            scale = torch.where(dmax > 0, dmax / 15.0, torch.ones_like(dmax)).clamp_min(1e-30)
            dq = torch.clamp(torch.round(delta_c / scale), 0.0, 15.0) * scale
        else:
            raise ValueError(f"unknown group-peak bias fmt {fmt!r}")

        rec = hi_s - dq
        return torch.where(mask_g & has, rec, grp)

    return _apply_grouped_last(b_nat, group_size, pair_valid, _enc)


# ------------------------------------------------------------------ Part 2: Axis-transfer & RoMeo helpers


def axis_outlier_anatomy(x: torch.Tensor, valid_rows: torch.Tensor | None = None) -> dict:
    """Measure per-channel (axis=-1) vs per-row (flattened leading axes) amax spread."""
    xf = x.float().reshape(-1, x.shape[-1])
    if valid_rows is not None:
        xf = xf[valid_rows.reshape(-1).to(torch.bool)]
    if xf.numel() == 0:
        return {}
    ch_amax = xf.abs().amax(dim=0)
    ch_rms = xf.pow(2).mean(dim=0).sqrt()
    row_amax = xf.abs().amax(dim=1)
    row_rms = xf.pow(2).mean(dim=1).sqrt()
    ch_med = float(ch_amax.median().item())
    row_med = float(row_amax.median().item())
    ch_rms_med = float(ch_rms.median().item())
    row_rms_med = float(row_rms.median().item())
    top8_ch = torch.topk(ch_amax, k=min(8, ch_amax.numel())).indices.tolist()
    return {
        "channels": int(xf.shape[1]),
        "valid_rows": int(xf.shape[0]),
        "ch_amax_med": round(ch_med, 4),
        "ch_amax_p90": round(float(torch.quantile(ch_amax, 0.90).item()), 4),
        "ch_amax_max": round(float(ch_amax.max().item()), 4),
        "ch_amax_max_over_med": round(float(ch_amax.max().item()) / max(ch_med, 1e-12), 3),
        "ch_rms_max_over_med": round(float(ch_rms.max().item()) / max(ch_rms_med, 1e-12), 3),
        "row_amax_med": round(row_med, 4),
        "row_amax_p99": round(float(torch.quantile(row_amax, 0.99).item()), 4),
        "row_amax_max": round(float(row_amax.max().item()), 4),
        "row_amax_max_over_med": round(float(row_amax.max().item()) / max(row_med, 1e-12), 3),
        "row_rms_max_over_med": round(float(row_rms.max().item()) / max(row_rms_med, 1e-12), 3),
        "top8_channels": top8_ch,
    }


def apply_romeo_row_retention(orig: torch.Tensor, quant: torch.Tensor, valid_rows: torch.Tensor,
                              keep_frac: float) -> tuple[torch.Tensor, float]:
    """RoMeo-style row-axis retention: keep top ``keep_frac`` highest-Linf valid rows in BF16/FP32."""
    shape = orig.shape
    o_flat = orig.reshape(-1, shape[-1])
    q_flat = quant.reshape(-1, shape[-1])
    v_flat = valid_rows.reshape(-1).to(torch.bool)
    n_valid = int(v_flat.sum().item())
    if keep_frac <= 0.0 or n_valid == 0:
        return quant.clone(), 0.0
    k = max(1, min(n_valid, int(round(keep_frac * n_valid))))
    scores = torch.where(v_flat, o_flat.float().abs().amax(dim=-1), torch.full((o_flat.shape[0],), -1.0, device=orig.device))
    idx = torch.topk(scores, k=k).indices
    keep = torch.zeros_like(v_flat)
    keep[idx] = True
    out = torch.where(keep[:, None], o_flat, q_flat).reshape(shape)
    return out, k / n_valid


def smooth_qk_scales(qf: torch.Tensor, kf: torch.Tensor, seq_valid: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """Offline SmoothQK per-(head, dim) scale ``s`` balancing Q and K channel peaks: ``(Q / s) @ (K * s)^T``."""
    v = seq_valid[None, None, :, None].expand_as(qf)
    q_max = torch.where(v, qf.abs(), torch.zeros_like(qf)).amax(dim=(0, 2)).clamp_min(1e-6)  # [H, D]
    k_max = torch.where(v, kf.abs(), torch.zeros_like(kf)).amax(dim=(0, 2)).clamp_min(1e-6)  # [H, D]
    s = (q_max.pow(alpha) / k_max.pow(1.0 - alpha)).clamp(min=1e-4, max=1e4)
    return s[None, :, None, :]


def subtract_k_mean(kf: torch.Tensor, seq_valid: torch.Tensor) -> torch.Tensor:
    """Exact softmax-invariant per-(batch, head) valid-key mean subtraction ``K - mean_k(K)``."""
    v = seq_valid[None, None, :, None].to(dtype=kf.dtype)
    denom = v.sum(dim=2, keepdim=True).clamp_min(1.0)
    mu = (kf * v).sum(dim=2, keepdim=True) / denom
    return torch.where(seq_valid[None, None, :, None].expand_as(kf), kf - mu, kf)


def quant_v_contraction_axis(vf: torch.Tensor, seq_valid: torch.Tensor, fmt: str, group_size: int) -> torch.Tensor:
    """Quantize ``V`` ``[B, H, N, D]`` along its MMA contraction axis ``N`` (not ``D``)."""
    vt = vf.transpose(-1, -2).contiguous()  # [B, H, D, N]
    v_mask = seq_valid[None, None, None, :].expand_as(vt)
    if fmt == "mxfp8":
        qt = quant_mxfp8(vt, group_size, v_mask)
    elif fmt == "fp8_1x32":
        qt = quant_fp8_1x32(vt, group_size, v_mask)
    elif fmt == "nvfp4":
        qt = quant_nvfp4(vt, group_size, v_mask)
    elif fmt == "int8":
        qt = quant_int8_sym(vt, group_size, v_mask)
    else:
        raise ValueError(f"unknown V contraction fmt {fmt!r}")
    return qt.transpose(-1, -2).contiguous()


def smooth_v_quant(vf: torch.Tensor, seq_valid: torch.Tensor, fmt: str, group_size: int,
                   *, center_mean: bool = True, contraction_axis: bool = True) -> torch.Tensor:
    """Offline channel centering + SmoothV (``P(V - mu)/s * s + mu``), exact for softmax weights ``sum(P)=1``."""
    v_bool = seq_valid[None, None, :, None].expand_as(vf)
    v_f = seq_valid[None, None, :, None].to(dtype=vf.dtype)
    if center_mean:
        mu = (vf * v_f).sum(dim=2, keepdim=True) / v_f.sum(dim=2, keepdim=True).clamp_min(1.0)
    else:
        mu = torch.zeros((vf.shape[0], vf.shape[1], 1, vf.shape[3]), device=vf.device, dtype=vf.dtype)
    vc = torch.where(v_bool, vf - mu, torch.zeros_like(vf))
    s = vc.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-6)  # per-(head, dim) offline scale into W_out
    vs = vc / s
    if contraction_axis:
        q = quant_v_contraction_axis(vs, seq_valid, fmt, group_size)
    else:
        if fmt == "mxfp8":
            q = quant_mxfp8(vs, group_size, v_bool)
        elif fmt == "nvfp4":
            q = quant_nvfp4(vs, group_size, v_bool)
        else:
            raise ValueError(fmt)
    return torch.where(v_bool, q * s + mu, vf)


# ------------------------------------------------------------------ Part 3: K=128 Pair Linear Axis Transfers


@torch.no_grad()
def evaluate_linear_axis_transfers(
    act_rows: torch.Tensor,
    row_valid: torch.Tensor,
    w: TriangleAttentionWeights,
) -> dict:
    """Compare raw vs SmoothQuant, channel-sort, 128x128 Hadamard, and RoMeo outlier-row retention on K=128 linear."""
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).contiguous()  # [C, 4*H*D]
    w_t = w_qkvg.t().contiguous().float()  # [N_out, K]
    x_ln_f32 = layer_norm(act_rows.float(), w.norm_scale.float(), w.norm_offset.float(), eps=LAYER_NORM_EPS,
                          fast_variance=True)
    ref_out = torch.matmul(x_ln_f32, w_qkvg.float())
    valid_flat = row_valid.reshape(-1).to(torch.bool)
    backend = "triton" if act_rows.is_cuda else "torch"

    def _score(got: torch.Tensor) -> dict:
        errs = per_vector_errors(got.float().reshape(-1, got.shape[-1]), ref_out.reshape(-1, ref_out.shape[-1]),
                                 valid_flat)
        return summary(errs.cpu())

    bf16_prod = layer_norm_linear(act_rows.bfloat16(), w.norm_scale.bfloat16(), w.norm_offset.bfloat16(),
                                  w_qkvg.bfloat16(), fast_variance=True, backend=backend)
    bf16_stat = _score(bf16_prod)
    base_med = max(bf16_stat["median"], 1e-12)
    base_worst = max(bf16_stat["worst"], 1e-12)

    x_flat = x_ln_f32.reshape(-1, x_ln_f32.shape[-1])
    x_val = valid_flat[:, None]
    k_dim = x_flat.shape[-1]

    # Anatomy of X (post-LN) and W
    anatomy = {
        "x_post_ln": axis_outlier_anatomy(x_flat, valid_flat),
        "w_qkvg": axis_outlier_anatomy(w_t),
    }

    # Exact offline transforms:
    # 1) SmoothQuant scales (alpha=0.5, 0.75)
    x_ch_max = x_flat[valid_flat].abs().amax(dim=0).clamp_min(1e-6)
    w_ch_max = w_t.abs().amax(dim=0).clamp_min(1e-6)
    s_sq50 = (x_ch_max.pow(0.5) / w_ch_max.pow(0.5)).clamp(min=1e-4, max=1e4)
    s_sq75 = (x_ch_max.pow(0.75) / w_ch_max.pow(0.25)).clamp(min=1e-4, max=1e4)
    # 2) Offline channel-magnitude sort (groups similar-scale channels into the same 1x16 / 1x32 block)
    perm = torch.argsort(x_ch_max, descending=True)
    # 3) 128x128 orthogonal Hadamard rotation (RoMeo / QuaRot style)
    h128 = hadamard(k_dim).to(device=x_flat.device, dtype=torch.float32)

    transforms: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "raw": (x_flat, w_t),
        "smooth_a50": (x_flat / s_sq50[None, :], w_t * s_sq50[None, :]),
        "smooth_a75": (x_flat / s_sq75[None, :], w_t * s_sq75[None, :]),
        "chan_sort": (x_flat[:, perm].contiguous(), w_t[:, perm].contiguous()),
        "had128": (torch.matmul(x_flat, h128), torch.matmul(w_t, h128)),
        "smooth50_had128": (torch.matmul(x_flat / s_sq50[None, :], h128),
                            torch.matmul(w_t * s_sq50[None, :], h128)),
    }

    arms: dict[str, dict] = {}
    for tname, (xt, wt) in transforms.items():
        for fname, fn, gs in (
            ("int8_1x32", quant_int8_sym, 32),
            ("mxfp8_1x32", quant_mxfp8, 32),
            ("nvfp4_1x16", quant_nvfp4, 16),
        ):
            if fname == "int8_1x32" and tname not in ("raw", "smooth_a50", "had128"):
                continue
            qx = fn(xt, gs, x_val)
            qw = fn(wt, gs)
            got = torch.matmul(qx.float(), qw.float().t()).to(torch.bfloat16)
            st = _score(got)
            arms[f"{fname}__{tname}"] = {
                **{k: round(st[k], 6) for k in ("median", "p99", "p999", "worst")},
                "vs_bf16_med": round(st["median"] / base_med, 3),
                "vs_bf16_worst": round(st["worst"] / base_worst, 3),
            }
            # RoMeo-style row retention (keep top 5% highest-Linf token-pair rows of xt in BF16)
            if tname in ("had128", "smooth50_had128") and fname in ("mxfp8_1x32", "nvfp4_1x16"):
                qx_r5, _ = apply_romeo_row_retention(xt, qx, valid_flat, 0.05)
                got_r5 = torch.matmul(qx_r5.float(), qw.float().t()).to(torch.bfloat16)
                st_r5 = _score(got_r5)
                arms[f"{fname}__{tname}_romeo_row05"] = {
                    **{k: round(st_r5[k], 6) for k in ("median", "p99", "p999", "worst")},
                    "vs_bf16_med": round(st_r5["median"] / base_med, 3),
                    "vs_bf16_worst": round(st_r5["worst"] / base_worst, 3),
                }

    return {
        "bf16_op": {k: round(bf16_stat[k], 6) for k in ("median", "p99", "p999", "worst")},
        "anatomy": anatomy,
        "arms": arms,
    }


# ------------------------------------------------------------------ Single-cell runner


@torch.no_grad()
def evaluate_scaling_cell(
    *,
    name: str,
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_bf16: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    ref_out: torch.Tensor,
    kept_stat: dict,
    null_bias: list[dict],
    null_qk: list[dict],
    null_v: list[dict],
    rows_per_step: int,
    linear_stats: dict | None = None,
) -> dict:
    """Evaluate all Gate 42b peak-anchored bias and 2D axis-transfer arms on one cell."""
    band, heads, n, dim = qh.shape
    device = qh.device
    valid_q = seq_valid[None].expand(band, n)
    pair_valid = (seq_valid[:, None] & seq_valid[None, :]).to(device=device, dtype=torch.bool)
    qk_valid = seq_valid[None, None, :, None].expand(band, heads, n, dim).to(device=device, dtype=torch.bool)
    qk_row_valid = seq_valid[None, None, :].expand(band, heads, n).to(device=device, dtype=torch.bool)

    def vec_stat(got: torch.Tensor) -> dict:
        errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2), ref_out.float().transpose(1, 2).flatten(-2),
                                 valid_q)
        return summary(errs.cpu())

    def mean_stats(items: list[dict]) -> dict:
        return {k: statistics.mean(x[k] for x in items) for k in ("median", "p99", "p999", "worst")}

    null_b_m = mean_stats(null_bias)
    null_qk_m = mean_stats(null_qk)
    null_v_m = mean_stats(null_v)

    b_nat = bias_bf16.to(torch.bfloat16).float()
    bias_div_f = (b_nat / scale).contiguous()
    qf, kf, vf = qh.float(), kh.float(), vh.float()

    # Axis outlier anatomy of Q, K, V (channel vs row)
    axis_anatomy = {
        "q": axis_outlier_anatomy(qf, qk_row_valid),
        "k": axis_outlier_anatomy(kf, qk_row_valid),
        "v": axis_outlier_anatomy(vf, qk_row_valid),
    }

    # --- Part 1: Peak-anchored & clipped bias encodings (Rule B <= 1.25x) ---
    bias_candidates: dict[str, tuple[torch.Tensor, float]] = {
        # Controls
        "ctrl_int8_max_1x32": (int8_max_anchored(b_nat, 1, 32, valid_k=seq_valid), 1.125),
        "ctrl_raw_fp8_e4m3_1x32": (quant_fp8_1x32(b_nat, 32, pair_valid), 1.125),
        "ctrl_raw_mxfp8_1x32": (quant_mxfp8(b_nat, 32, pair_valid), 1.03125),
        "ctrl_raw_nvfp4_1x16": (quant_nvfp4(b_nat, 16, pair_valid), 0.5625),
        # Softmax-invariant row-max shift: ZERO group scale metadata!
        "rowmax_sf_fp8_e4m3": (encode_bias_rowmax_scale_free(b_nat, pair_valid, "fp8_e4m3"), 1.0),
        "rowmax_sf_ufp8_e4m4": (encode_bias_rowmax_scale_free(b_nat, pair_valid, "ufp8_e4m4"), 1.0),
        "rowmax_sf_ufp4_e3m1": (encode_bias_rowmax_scale_free(b_nat, pair_valid, "ufp4_e3m1"), 0.5),
        "rowmax_sf_ufp4_logit": (encode_bias_rowmax_scale_free(b_nat, pair_valid, "ufp4_logit"), 0.5),
        # Row-max shift + standard hardware microscaling
        "rowmax_fp8_e4m3_1x32": (encode_bias_rowmax_grouped(b_nat, pair_valid, "fp8_e4m3", 32), 1.125),
        "rowmax_mxfp8_1x32": (encode_bias_rowmax_grouped(b_nat, pair_valid, "mxfp8", 32), 1.03125),
        "rowmax_nvfp4_1x16": (encode_bias_rowmax_grouped(b_nat, pair_valid, "nvfp4", 16), 0.5625),
        # Group-max-anchored floating-point (delta = hi_g - b_nat >= 0)
        "peak_fp8_e4m3_1x32": (encode_bias_group_peak(b_nat, pair_valid, "fp8_e4m3", 32), 1.25),
        "peak_mxfp8_1x32": (encode_bias_group_peak(b_nat, pair_valid, "mxfp8", 32), 1.15625),
        "peak_ufp8_e4m4_1x32": (encode_bias_group_peak(b_nat, pair_valid, "ufp8_e4m4", 32), 1.25),
        "peak_ufp4_e2m2_1x16": (encode_bias_group_peak(b_nat, pair_valid, "ufp4_e2m2", 16), 0.75),
        "peak_ufp4_e2m2_1x32": (encode_bias_group_peak(b_nat, pair_valid, "ufp4_e2m2", 32), 0.625),
        "peak_ufp4_e3m1_1x16": (encode_bias_group_peak(b_nat, pair_valid, "ufp4_e3m1", 16), 0.75),
        "peak_ufp4_e3m1_1x32": (encode_bias_group_peak(b_nat, pair_valid, "ufp4_e3m1", 32), 0.625),
        # Group-max-anchored clipped 4-bit (clip dead tail at C natural logits)
        "peak_ufp4_e2m2_1x32_clip8": (encode_bias_group_peak(b_nat, pair_valid, "ufp4_e2m2", 32, clip_logits=8.0), 0.625),
        "peak_ufp4_e2m2_1x32_clip12": (encode_bias_group_peak(b_nat, pair_valid, "ufp4_e2m2", 32, clip_logits=12.0), 0.625),
        "peak_int4_1x32_clip4": (encode_bias_group_peak(b_nat, pair_valid, "int4", 32, clip_logits=4.0), 0.625),
        "peak_int4_1x32_clip8": (encode_bias_group_peak(b_nat, pair_valid, "int4", 32, clip_logits=8.0), 0.625),
        "peak_int4_1x32_clip12": (encode_bias_group_peak(b_nat, pair_valid, "int4", 32, clip_logits=12.0), 0.625),
        "peak_int4_1x16_clip8": (encode_bias_group_peak(b_nat, pair_valid, "int4", 16, clip_logits=8.0), 0.75),
    }

    bias_arms: dict[str, dict] = {}
    for bname, (bq_nat, bpv) in bias_candidates.items():
        got = m2_p_flex(qh, kh, vh, bq_nat / scale, km_b, scale=scale, rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_b_m)
        r["pass_ruleB"] = (r["median_ratio"] <= RULE_B_BAR) and (r["p999_ratio"] <= RULE_B_BAR)
        r["bytes_per_val"] = bpv
        bias_arms[bname] = r
        # Also test tiny 2% row_peak residual on best 4-bit encodings
        if bname in ("peak_ufp4_e2m2_1x32_clip8", "peak_int4_1x32_clip8", "rowmax_sf_ufp4_logit"):
            bmix, af = apply_sparse_residual(b_nat, bq_nat, pair_valid, 0.02, "row_peak", group_size=32)
            got2 = m2_p_flex(qh, kh, vh, bmix / scale, km_b, scale=scale, rows_per_step=rows_per_step)
            r2 = _ratio_dict(vec_stat(got2), null_b_m)
            r2["pass_ruleB"] = (r2["median_ratio"] <= RULE_B_BAR) and (r2["p999_ratio"] <= RULE_B_BAR)
            r2["bytes_per_val"] = round(bpv + 0.04, 4)
            r2["residual_frac"] = round(af, 5)
            bias_arms[f"{bname}__rp02"] = r2
            del bmix
    del bias_candidates

    # --- Part 2: Q/K axis-transfer controls (Rule 7 <= 10.0x) ---
    had32 = hadamard(dim).to(device=device, dtype=torch.float32)
    kf_c = subtract_k_mean(kf, seq_valid)
    s_qk = smooth_qk_scales(qf, kf_c, seq_valid, alpha=0.5)
    qf_s, kf_s = qf / s_qk, kf_c * s_qk
    qf_sh, kf_sh = torch.matmul(qf_s, had32), torch.matmul(kf_s, had32)
    qf_h, kf_ch = torch.matmul(qf, had32), torch.matmul(kf_c, had32)

    q_nv4_sh, k_nv4_sh = quant_nvfp4(qf_sh, 16, qk_valid), quant_nvfp4(kf_sh, 16, qk_valid)
    q_nv4_r5, _ = apply_romeo_row_retention(qf_sh, q_nv4_sh, qk_row_valid, 0.05)
    k_nv4_r5, _ = apply_romeo_row_retention(kf_sh, k_nv4_sh, qk_row_valid, 0.05)

    qk_configs = [
        ("qk_mxfp8_kmean_had", quant_mxfp8(qf_h, 32, qk_valid), quant_mxfp8(kf_ch, 32, qk_valid)),
        ("qk_mxfp8_kmean_smooth_had", quant_mxfp8(qf_sh, 32, qk_valid), quant_mxfp8(kf_sh, 32, qk_valid)),
        ("qk_fp8_1x32_kmean_smooth_had", quant_fp8_1x32(qf_sh, 32, qk_valid), quant_fp8_1x32(kf_sh, 32, qk_valid)),
        ("qk_nvfp4_kmean_smooth_had", q_nv4_sh, k_nv4_sh),
        ("qk_nvfp4_kmean_smooth_had_romeo_row05", q_nv4_r5, k_nv4_r5),
    ]
    qk_arms: dict[str, dict] = {}
    for aname, qa, ka in qk_configs:
        got = m2_p_flex(qa, ka, vh, bias_div_f, km_b, scale=scale, rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_qk_m)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        qk_arms[aname] = r

    # --- Part 3: P/V contraction-axis (N) + SmoothV + V-mean controls (Rule 7 <= 10.0x) ---
    v_n_mxfp8 = quant_v_contraction_axis(vf, seq_valid, "mxfp8", 32)
    v_n_sm_mxfp8 = smooth_v_quant(vf, seq_valid, "mxfp8", 32, center_mean=True, contraction_axis=True)
    v_n_sm_fp8 = smooth_v_quant(vf, seq_valid, "fp8_1x32", 32, center_mean=True, contraction_axis=True)
    v_n_sm_int8 = smooth_v_quant(vf, seq_valid, "int8", 32, center_mean=True, contraction_axis=True)
    v_n_sm_nvfp4 = smooth_v_quant(vf, seq_valid, "nvfp4", 16, center_mean=True, contraction_axis=True)
    v_n_sm_nvfp4_r5, _ = apply_romeo_row_retention(vf, v_n_sm_nvfp4, qk_row_valid, 0.05)

    pv_configs = [
        ("pv_bf16p_mxfp8v_naxis", "bf16", v_n_mxfp8),
        ("pv_bf16p_mxfp8v_naxis_smoothv", "bf16", v_n_sm_mxfp8),
        ("pv_mxfp8_naxis_smoothv", "mxfp8", v_n_sm_mxfp8),
        ("pv_bf16p_fp8v_naxis_smoothv", "bf16", v_n_sm_fp8),
        ("pv_bf16p_int8v_naxis_smoothv", "bf16", v_n_sm_int8),
        ("pv_bf16p_nvfp4v_naxis_smoothv", "bf16", v_n_sm_nvfp4),
        ("pv_bf16p_nvfp4v_naxis_smoothv_romeo_row05", "bf16", v_n_sm_nvfp4_r5),
    ]
    pv_arms: dict[str, dict] = {}
    for aname, pm, va in pv_configs:
        got = m2_p_flex(qh, kh, va, bias_div_f, km_b, scale=scale, p_mode=pm, rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_v_m)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        pv_arms[aname] = r

    return {
        "cell": name,
        "shape": {"sample_rows": band, "heads": heads, "bucket_n": n, "valid_tokens": int(seq_valid.sum().item()),
                  "dim": dim},
        "kept_bf16_record": kept_stat,
        "axis_anatomy": axis_anatomy,
        "bias_arms": bias_arms,
        "qk_arms": qk_arms,
        "pv_arms": pv_arms,
        "linear_k128": linear_stats or {},
    }


@torch.no_grad()
def evaluate_cached_cell(cache_dir: Path, target: str, node: str, device: torch.device, sample_rows: int = 32) -> dict:
    """Load cached real AF3 capture and run Gate 42b scaling & peak-anchored FP evaluation."""
    cap_path = cache_dir / f"{target}_{node}_nat1.pt"
    if not cap_path.exists():
        raise FileNotFoundError(f"missing capture cache {cap_path}")
    blob = torch.load(cap_path, map_location="cpu", weights_only=False)
    rec = blob["record"]
    act_cpu = blob["act_orig"]
    pair_mask = blob["pair_mask"].to(device)
    wd = blob["weights"]
    w = TriangleAttentionWeights(
        norm_scale=wd["norm_scale"].to(device),
        norm_offset=wd["norm_offset"].to(device),
        pair_bias=wd["pair_bias"].to(device),
        q=wd["q"].to(device),
        k=wd["k"].to(device),
        v=wd["v"].to(device),
        gate=wd["gate"].to(device),
        output=wd["output"].to(device),
        num_heads=int(wd["num_heads"]),
    )
    transpose = node == "ending"
    n = act_cpu.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads
    scale = dim ** -0.5
    dtype = act_cpu.dtype
    backend = "triton" if device.type == "cuda" else "torch"

    key_mask = pair_mask.transpose(0, 1).to(torch.bool)
    seq_valid = key_mask.any(dim=0)
    row_valid = key_mask.any(dim=1)
    valid_row_idx = torch.nonzero(row_valid, as_tuple=False).squeeze(-1)
    step = max(1, len(valid_row_idx) // sample_rows)
    chosen = valid_row_idx[::step][:sample_rows]
    band = len(chosen)

    bias = torch.empty((heads, n, n), device=device, dtype=dtype)
    for r0 in range(0, n, 256):
        r1 = min(n, r0 + 256)
        chunk = act_cpu[r0:r1].to(device)
        layer_norm_linear(chunk, w.norm_scale, w.norm_offset, w.pair_bias,
                          out=bias[:, r0:r1, :].permute(1, 2, 0), fast_variance=True, backend=backend)
        del chunk

    chosen_cpu = chosen.cpu()
    rows = (act_cpu[:, chosen_cpu] if transpose else act_cpu[chosen_cpu]).to(device)
    del act_cpu, blob

    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend=backend)
    q, k, v, _ = proj.split(hd, dim=-1)

    def by_head(t: torch.Tensor) -> torch.Tensor:
        t = t.unflatten(-1, (heads, dim))
        return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

    qh, kh, vh = by_head(q), by_head(k), by_head(v)
    del proj, q, k, v

    proj_rows = rows.transpose(0, 1).contiguous() if transpose else rows
    proj_valid = pair_mask[:, chosen].transpose(0, 1) if transpose else pair_mask[chosen]
    linear_stats = evaluate_linear_axis_transfers(proj_rows, proj_valid.to(torch.bool), w)
    del rows, proj_rows

    km_b = key_mask[chosen]
    acc_path = cache_dir / f"{target}_{node}_nat1_acc32.pt"
    rows_per_step = max(1, min(4, int(2 ** 30 // max(1, heads * n * n * FP32_BYTES))))
    if acc_path.exists():
        ab = torch.load(acc_path, map_location="cpu", weights_only=False)
        if rec.get("batch_sha256") is None or ab.get("batch_sha256") == rec.get("batch_sha256"):
            ref_out = ab["ref_out"].to(device=device, dtype=torch.float32)
            kept_stat = ab["kept_stat"]
            null_bias, null_qk, null_v = ab["null_bias"], ab["null_qk"], ab["null_v"]
            acc_source = f"cache:{acc_path.name}"
        else:
            ref_out, kept_stat, null_bias, null_qk, null_v = _compute_nulls_and_ref(
                qh, kh, vh, bias, km_b, scale, rows_per_step=rows_per_step
            )
            acc_source = "recomputed_sha_mismatch"
    else:
        ref_out, kept_stat, null_bias, null_qk, null_v = _compute_nulls_and_ref(
            qh, kh, vh, bias, km_b, scale, rows_per_step=rows_per_step
        )
        acc_source = "recomputed_no_cache"

    res = evaluate_scaling_cell(
        name=f"{target}/{node}",
        qh=qh, kh=kh, vh=vh,
        bias_bf16=bias, km_b=km_b, seq_valid=seq_valid, scale=scale,
        ref_out=ref_out, kept_stat=kept_stat, null_bias=null_bias, null_qk=null_qk, null_v=null_v,
        rows_per_step=rows_per_step, linear_stats=linear_stats,
    )
    res["capture_record"] = {
        "batch_sha256": rec.get("batch_sha256", ""),
        "tokens": rec.get("tokens"),
        "bucket": rec.get("run_bucket"),
        "acc_source": acc_source,
        "band_rows": band,
    }
    return res


def run_dry_probe() -> dict:
    """Synthetic N=96 channel-outlier + shifted-bias self-check on CPU."""
    g = torch.Generator().manual_seed(42)
    band, heads, n, dim, valid_n = 8, 4, 96, 32, 88
    scale = dim ** -0.5
    q = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    k = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    v = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    # Shifted negative bias mimicking AF3's -7..-10 natural logit offset + diagonal peak
    bias = (torch.randn((heads, n, n), generator=g) * 0.5 - 6.0).bfloat16()
    idx = torch.arange(n)
    bias[:, (idx[:, None] - idx[None, :]).abs() <= 4] += 5.5
    seq_valid = torch.arange(n) < valid_n
    km_b = seq_valid[None].expand(band, n).clone()
    ref_out, kept_stat, null_bias, null_qk, null_v = _compute_nulls_and_ref(
        q, k, v, bias, km_b, scale, rows_per_step=4
    )
    return evaluate_scaling_cell(
        name="dry_synthetic_n96",
        qh=q, kh=k, vh=v, bias_bf16=bias, km_b=km_b, seq_valid=seq_valid, scale=scale,
        ref_out=ref_out, kept_stat=kept_stat, null_bias=null_bias, null_qk=null_qk, null_v=null_v,
        rows_per_step=4, linear_stats={"note": "dry-run synthetic cell"},
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache-dir", type=Path, default=Path("/mnt/fuse4_data/tae/run/sm90_mp_capture_cache"))
    p.add_argument("--targets", nargs="+", default=["L1", "9RVY", "9GK2"])
    p.add_argument("--nodes", nargs="+", default=["starting", "ending"], choices=["starting", "ending"])
    p.add_argument("--sample-rows", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--unclean", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sha, dirty = _repo_clean_state()
    if dirty and not args.unclean and not args.dry_run:
        raise SystemExit(
            "FAIL: uncommitted tracked modifications detected; commit first or pass --unclean for scratch runs."
        )
    if args.dry_run:
        cell = run_dry_probe()
        payload = {"gate": "gate42b-pair-scaling-and-peak-fp", "mode": "dry-run", "commit": sha, "unclean": dirty,
                   "cell": cell}
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2))
        print(f"dry-run ok: cell={cell['cell']} bias_arms={len(cell['bias_arms'])} "
              f"qk_arms={len(cell['qk_arms'])} pv_arms={len(cell['pv_arms'])}")
        return 0

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("FAIL: --device cuda requested but CUDA is unavailable (no silent fallback).")

    cells = []
    for target in args.targets:
        for node in args.nodes:
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            res = evaluate_cached_cell(args.cache_dir, target, node, device, sample_rows=args.sample_rows)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                res["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                res["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3)
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            cells.append(res)
            b = res["bias_arms"]
            q = res["qk_arms"]
            pv = res["pv_arms"]
            print(
                f"[{res['cell']}] t={res['elapsed_s']}s | "
                f"bias: sf_fp8={b['rowmax_sf_fp8_e4m3']['p999_ratio']}x "
                f"sf_ufp8={b['rowmax_sf_ufp8_e4m4']['p999_ratio']}x "
                f"pk_ufp8={b['peak_ufp8_e4m4_1x32']['p999_ratio']}x "
                f"pk_ufp4_c8={b['peak_ufp4_e2m2_1x32_clip8']['p999_ratio']}x "
                f"pk_i4_c8={b['peak_int4_1x32_clip8']['p999_ratio']}x | "
                f"qk_mxfp8_smh={q['qk_mxfp8_kmean_smooth_had']['worst_ratio']}x | "
                f"pv_mxfp8_smv={pv['pv_bf16p_mxfp8v_naxis_smoothv']['worst_ratio']}x",
                flush=True,
            )

    payload = {
        "gate": "gate42b-pair-scaling-and-peak-fp",
        "level": "Level-2 operation accuracy + axis-transfer diagnostics (no deployment gain implied)",
        "commit": sha,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "cells": cells,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
