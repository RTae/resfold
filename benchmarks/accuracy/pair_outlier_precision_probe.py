"""Level-2 falsification probe for 2D pair-grid outlier residuals, microscaling, and spatial structure.

Evaluates uniform microscaled formats (MXFP8 1x32 UE8M0, FP8 E4M3 1x32 FP32, NVFP4 1x16 E4M3, MXFP4 1x32 UE8M0)
and sparse BF16/FP32 residual decompositions (oracle_err, row_peak, group_range, abs_mag) on real AF3 layer-36
captures (L1, 9RVY, 9GK2; starting & ending) plus K=128 LayerNorm-Linear projections and 2D spatial clustering.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.accuracy.attention_input_error import (
    E4M3_MAX,
    RULE_7_BAR,
    RULE_B_BAR,
    bf16_noise,
    e4m3,
    hadamard,
    int4_max_anchored,
    int8_max_anchored,
    summary,
)
from benchmarks.accuracy.operation_error import per_vector_errors
from benchmarks.run.gate_status import commit as git_commit_sha
from src.kernels.constants import LAYER_NORM_EPS, SM90_KEY_TILE
from src.kernels.fused_linear import layer_norm_linear
from src.kernels.primitives import layer_norm
from src.kernels.triattn_sm90 import LOG2E, MASKED
from src.ops.weights import TriangleAttentionWeights

E2M1_MAX = 6.0
FP32_BYTES = 4
CHUNK_MAX_ELEMS = 33_554_432  # keep temporary tensors well below 256 MiB on 9GK2


# ------------------------------------------------------------------ low-precision encoders


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to nearest finite OCP FP4 E2M1 value (``±{0, 0.5, 1, 1.5, 2, 3, 4, 6}``), ties to even."""
    xf = x.float()
    ax = xf.abs()
    q = torch.full_like(ax, 6.0)
    q = torch.where(ax <= 5.0, torch.full_like(ax, 4.0), q)
    q = torch.where(ax < 3.5, torch.full_like(ax, 3.0), q)
    q = torch.where(ax <= 2.5, torch.full_like(ax, 2.0), q)
    q = torch.where(ax < 1.75, torch.full_like(ax, 1.5), q)
    q = torch.where(ax <= 1.25, torch.full_like(ax, 1.0), q)
    q = torch.where(ax < 0.75, torch.full_like(ax, 0.5), q)
    q = torch.where(ax <= 0.25, torch.zeros_like(ax), q)
    return torch.where(xf < 0, -q, q).to(x.dtype)


def _round_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to finite FP8 E4M3FN with saturation at ``±448`` (no NaN on overflow)."""
    xf = x.float().clamp(-E4M3_MAX, E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        try:
            return xf.to(torch.float8_e4m3fn).to(x.dtype)
        except (RuntimeError, TypeError):
            pass
    return e4m3(xf).to(x.dtype)


def _group_last(x: torch.Tensor, group_size: int, valid: torch.Tensor | None):
    n = x.shape[-1]
    pad = (-n) % group_size
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    grp = xf.unflatten(-1, (-1, group_size))
    if valid is None:
        mask = torch.ones_like(xf, dtype=torch.bool)
        if pad:
            mask[..., n:] = False
        mask_g = mask.unflatten(-1, (-1, group_size))
        return grp, mask_g, n
    vm = valid.to(device=x.device, dtype=torch.bool).expand_as(x)
    if pad:
        vm = F.pad(vm, (0, pad), value=False)
    mask_g = vm.unflatten(-1, (-1, group_size))
    return grp, mask_g, n


def _ungroup_last(grp: torch.Tensor, orig_n: int, dtype: torch.dtype) -> torch.Tensor:
    return grp.flatten(-2)[..., :orig_n].to(dtype)


def _apply_grouped_last(
    x: torch.Tensor,
    group_size: int,
    valid: torch.Tensor | None,
    encode_fn,
) -> torch.Tensor:
    """Apply a grouped encoder along the last axis in memory-bounded slices along axis 1 when large."""
    if x.numel() <= CHUNK_MAX_ELEMS or x.ndim < 2:
        grp, mask_g, n = _group_last(x, group_size, valid)
        return _ungroup_last(encode_fn(grp, mask_g), n, x.dtype)
    # Process in slices along the first large axis to bound temporary FP32 memory on 9GK2.
    out = torch.empty_like(x)
    slice_dim = 1 if x.shape[1] > 1 else 0
    step = max(1, CHUNK_MAX_ELEMS // max(1, x.numel() // x.shape[slice_dim]))
    for i0 in range(0, x.shape[slice_dim], step):
        slc = [slice(None)] * x.ndim
        slc[slice_dim] = slice(i0, min(x.shape[slice_dim], i0 + step))
        v_slc = None
        if valid is not None:
            v_exp = valid.expand_as(x) if valid.shape != x.shape else valid
            v_slc = v_exp[tuple(slc)]
        grp, mask_g, n = _group_last(x[tuple(slc)], group_size, v_slc)
        out[tuple(slc)] = _ungroup_last(encode_fn(grp, mask_g), n, x.dtype)
    return out


def quant_mxfp8(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """OCP MXFP8: E4M3FN values + UE8M0 power-of-two scale per ``group_size`` elements along last axis."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        raw = (amax / E4M3_MAX).clamp_min(2.0 ** -127)
        exp = torch.clamp(torch.ceil(torch.log2(raw)), min=-127.0, max=127.0)
        scale = torch.where(amax > 0, torch.pow(2.0, exp), torch.ones_like(amax))
        dec = _round_e4m3(clean / scale) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_fp8_1x32(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """E4M3FN values + continuous FP32 absmax scale per ``group_size`` elements along last axis."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax)).clamp_min(1e-30)
        dec = _round_e4m3(clean / scale) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_mxfp4(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """OCP MXFP4: FP4 E2M1 values + UE8M0 power-of-two scale per ``group_size`` elements along last axis."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        raw = (amax / E2M1_MAX).clamp_min(2.0 ** -127)
        exp = torch.clamp(torch.ceil(torch.log2(raw)), min=-127.0, max=127.0)
        scale = torch.where(amax > 0, torch.pow(2.0, exp), torch.ones_like(amax))
        dec = round_e2m1(clean / scale) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_nvfp4(x: torch.Tensor, group_size: int = 16, valid: torch.Tensor | None = None) -> torch.Tensor:
    """NVIDIA NVFP4: FP4 E2M1 + E4M3FN local scale per 16 elements + global FP32 tensor scale."""
    g_amax = 0.0
    if valid is None:
        g_amax = float(x.abs().amax().item()) if x.numel() else 0.0
    else:
        v_exp = valid.expand_as(x)
        if x.numel() <= CHUNK_MAX_ELEMS:
            clean = x[v_exp]
            g_amax = float(clean.abs().amax().item()) if clean.numel() else 0.0
        else:
            for h in range(x.shape[0]):
                vh = v_exp[h]
                if bool(vh.any()):
                    g_amax = max(g_amax, float(x[h][vh].abs().amax().item()))
    if g_amax == 0.0:
        return torch.where(valid.expand_as(x), torch.zeros_like(x), x) if valid is not None else torch.zeros_like(x)
    g_scale = max(g_amax / (E2M1_MAX * E4M3_MAX), 1e-30)

    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        s_ideal = (amax / (E2M1_MAX * g_scale)).clamp(max=E4M3_MAX)
        s_e4m3 = _round_e4m3(s_ideal).float()
        # If small positive values round E4M3 subnormal scale to zero, fall back to smallest positive scale.
        min_pos = 2.0 ** -9
        s_eff = torch.where(amax > 0, s_e4m3.clamp_min(min_pos) * g_scale, torch.ones_like(amax))
        dec = round_e2m1(clean / s_eff) * s_eff
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


def quant_int8_sym(x: torch.Tensor, group_size: int = 32, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Symmetric INT8 ([-127, 127]) with FP32 scale per ``group_size`` elements along last axis."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
        amax = clean.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
        dec = torch.clamp(torch.round(clean / scale), -127.0, 127.0) * scale
        return torch.where((amax > 0) & mask_g, dec, torch.where(mask_g, torch.zeros_like(dec), grp))

    return _apply_grouped_last(x, group_size, valid, _enc)


# ------------------------------------------------------------------ sparse residuals


def _strided_quantile_threshold(score: torch.Tensor, valid: torch.Tensor, keep_frac: float) -> float:
    """Threshold retaining top ``keep_frac`` valid elements of ``score``, safe past PyTorch's 2^24 quantile cap."""
    v_exp = valid.expand_as(score)
    total_valid = int(v_exp.sum().item())
    if total_valid == 0:
        return float("inf")
    max_samples = 2_000_000
    if score.numel() <= CHUNK_MAX_ELEMS and total_valid <= max_samples:
        vals = score[v_exp].float()
        k = max(1, min(total_valid, int(round(keep_frac * total_valid))))
        if k >= total_valid:
            return float("-inf")
        return float(torch.kthvalue(vals, total_valid - k + 1).values.item())
    # Deterministic flat strided sampling over the first axis / flattened slices (O(2M) memory).
    samples = []
    stride_target = max(1, total_valid // max_samples)
    for h in range(score.shape[0]):
        vh = v_exp[h]
        vals_h = score[h][vh].float()
        if vals_h.numel():
            samples.append(vals_h[::stride_target].cpu())
    flat = torch.cat(samples)
    k = max(1, min(flat.numel(), int(round(keep_frac * flat.numel()))))
    if k >= flat.numel():
        return float("-inf")
    return float(torch.kthvalue(flat, flat.numel() - k + 1).values.item())


def select_salient_mask(
    orig: torch.Tensor,
    quant: torch.Tensor | None,
    valid: torch.Tensor,
    frac: float,
    mode: str,
    group_size: int = 32,
) -> tuple[torch.Tensor, float]:
    """Return ``(mask, actual_kept_frac)`` selecting salient valid positions under ``mode``."""
    v_exp = valid.to(device=orig.device, dtype=torch.bool).expand_as(orig)
    n_valid = int(v_exp.sum().item())
    if frac <= 0.0 or n_valid == 0:
        return torch.zeros_like(v_exp), 0.0
    if frac >= 1.0:
        return v_exp.clone(), 1.0

    if mode == "row_peak":
        # Per-(*, row) largest values along the last axis (softmax-salient entries without oracle error).
        n_keys = orig.shape[-1]
        k = max(1, min(n_keys, int(round(frac * n_keys))))
        mask = torch.zeros_like(v_exp)
        step = max(1, CHUNK_MAX_ELEMS // max(1, orig.shape[0] * n_keys)) if orig.ndim >= 3 else orig.shape[0]
        ax_row = orig.shape[-2]
        for r0 in range(0, ax_row, step):
            r1 = min(ax_row, r0 + step)
            s_blk = torch.where(v_exp[..., r0:r1, :], orig[..., r0:r1, :].float(), torch.full_like(orig[..., r0:r1, :].float(), float("-inf")))
            idx = torch.topk(s_blk, k, dim=-1).indices
            blk_m = torch.zeros_like(v_exp[..., r0:r1, :])
            blk_m.scatter_(-1, idx, True)
            mask[..., r0:r1, :] = blk_m & v_exp[..., r0:r1, :]
        return mask, float(mask.sum().item()) / float(n_valid)

    if mode == "group_range":
        grp, mask_g, n = _group_last(orig, group_size, v_exp)
        has_valid = mask_g.any(dim=-1, keepdim=True)
        hi = torch.where(mask_g, grp, torch.full_like(grp, float("-inf"))).amax(dim=-1, keepdim=True)
        lo = torch.where(mask_g, grp, torch.full_like(grp, float("inf"))).amin(dim=-1, keepdim=True)
        rng = torch.where(has_valid, hi - lo, torch.zeros_like(hi))
        thresh = _strided_quantile_threshold(rng.squeeze(-1), has_valid.squeeze(-1), frac)
        grp_keep = (rng >= thresh) & has_valid & mask_g
        mask = grp_keep.flatten(-2)[..., :n].contiguous() & v_exp
        return mask, float(mask.sum().item()) / float(n_valid)

    if mode == "oracle_err":
        if quant is None:
            raise ValueError("oracle_err requires quantized tensor")
        score = torch.empty(orig.shape, dtype=torch.float32, device=orig.device) if orig.numel() <= CHUNK_MAX_ELEMS else None
        if score is not None:
            score.copy_((orig.float() - quant.float()).abs())
            thresh = _strided_quantile_threshold(score, v_exp, frac)
            mask = (score >= thresh) & v_exp
            return mask, float(mask.sum().item()) / float(n_valid)
        # Slicewise fallback to stay memory-bounded
        mask = torch.zeros_like(v_exp)
        samples = []
        stride_t = max(1, n_valid // 2_000_000)
        for h in range(orig.shape[0]):
            dh = (orig[h].float() - quant[h].float()).abs()
            vals_h = dh[v_exp[h]]
            if vals_h.numel():
                samples.append(vals_h[::stride_t].cpu())
        flat = torch.cat(samples)
        k = max(1, min(flat.numel(), int(round(frac * flat.numel()))))
        thresh = float(torch.kthvalue(flat, flat.numel() - k + 1).values.item())
        for h in range(orig.shape[0]):
            dh = (orig[h].float() - quant[h].float()).abs()
            mask[h] = (dh >= thresh) & v_exp[h]
        return mask, float(mask.sum().item()) / float(n_valid)

    if mode == "abs_mag":
        mask = torch.zeros_like(v_exp)
        if orig.numel() <= CHUNK_MAX_ELEMS:
            ax = orig.float().abs()
            thresh = _strided_quantile_threshold(ax, v_exp, frac)
            mask = (ax >= thresh) & v_exp
            return mask, float(mask.sum().item()) / float(n_valid)
        samples = []
        stride_t = max(1, n_valid // 2_000_000)
        for h in range(orig.shape[0]):
            ah = orig[h].float().abs()[v_exp[h]]
            if ah.numel():
                samples.append(ah[::stride_t].cpu())
        flat = torch.cat(samples)
        k = max(1, min(flat.numel(), int(round(frac * flat.numel()))))
        thresh = float(torch.kthvalue(flat, flat.numel() - k + 1).values.item())
        for h in range(orig.shape[0]):
            mask[h] = (orig[h].float().abs() >= thresh) & v_exp[h]
        return mask, float(mask.sum().item()) / float(n_valid)

    raise ValueError(f"unknown residual mode {mode!r}")


def apply_sparse_residual(
    orig: torch.Tensor,
    quant: torch.Tensor,
    valid: torch.Tensor,
    frac: float,
    mode: str,
    group_size: int = 32,
) -> tuple[torch.Tensor, float]:
    """Keep exact ``orig`` values at ``frac`` salient valid positions over ``quant``."""
    if frac <= 0.0:
        return quant, 0.0
    if frac >= 1.0:
        return orig, 1.0
    mask, actual = select_salient_mask(orig, quant, valid, frac, mode, group_size=group_size)
    return torch.where(mask, orig, quant), actual


# ------------------------------------------------------------------ attention evaluator


@torch.no_grad()
def m2_p_flex(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_div_scale: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 32,
    p_mode: str = "bf16",
    rows_per_step: int | None = None,
) -> torch.Tensor:
    """M2 online-softmax attention matching ``reference_mp_attention`` bit-for-bit at ``p_mode='bf16'``."""
    band, heads, n, dim = q.shape
    n_kt = -(-n // SM90_KEY_TILE)
    kp = n_kt * SM90_KEY_TILE
    step = band if rows_per_step is None else max(1, rows_per_step)
    out = torch.empty((band, heads, n, dim), dtype=torch.bfloat16, device=q.device)
    scale_log2 = float(scale * LOG2E)
    ftz = 2.0 ** -126
    bias_f = bias_div_scale.float()[None]

    for r0 in range(0, band, step):
        r1 = min(band, r0 + step)
        s = torch.matmul(q[r0:r1].float(), k[r0:r1].float().transpose(-1, -2)) + bias_f
        keep = key_mask[r0:r1].to(torch.bool)
        s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
        if kp > n:
            s = F.pad(s, (0, kp - n), value=float("-inf"))
            vf = F.pad(v[r0:r1].float(), (0, 0, 0, kp - n))
            keep_pad = F.pad(keep, (0, kp - n), value=False)
        else:
            vf = v[r0:r1].float()
            keep_pad = keep

        m_log2 = torch.full((r1 - r0, heads, n), float("-inf"), dtype=torch.float32, device=q.device)
        acc_o = torch.zeros((r1 - r0, heads, n, dim), dtype=torch.float32, device=q.device)
        acc_l = torch.zeros((r1 - r0, heads, n), dtype=torch.float32, device=q.device)
        for c0 in range(0, kp, key_chunk):
            sc = s[..., c0:c0 + key_chunk]
            mx_l2 = sc.amax(dim=-1) * scale_log2
            old = m_log2
            new = torch.maximum(old, mx_l2)
            grow = (new - old) > 0.0
            alpha = torch.where(grow, torch.exp2((old - new).double()).float(), torch.ones_like(old))
            m_log2 = torch.where(grow, new, old)
            acc_o = acc_o * alpha[..., None]
            acc_l = acc_l * alpha
            neg = torch.where(m_log2 == float("-inf"), torch.zeros_like(m_log2), -m_log2)
            p = torch.exp2((sc * scale_log2 + neg[..., None]).double()).float()
            p = torch.where(p < ftz, torch.zeros_like(p), p)
            if p_mode == "bf16":
                p_q = p.to(torch.bfloat16).float()
            else:
                k_val = keep_pad[:, None, None, c0:c0 + key_chunk]
                if p_mode == "mxfp8":
                    p_q = quant_mxfp8(p, group_size=min(32, key_chunk), valid=k_val)
                elif p_mode == "nvfp4":
                    p_q = quant_nvfp4(p, group_size=min(16, key_chunk), valid=k_val)
                elif p_mode == "mxfp4":
                    p_q = quant_mxfp4(p, group_size=min(32, key_chunk), valid=k_val)
                else:
                    raise ValueError(f"unknown p_mode {p_mode!r}")
            acc_o = acc_o + torch.matmul(p_q, vf[:, :, c0:c0 + key_chunk])
            acc_l = acc_l + p_q.sum(dim=-1)
        out[r0:r1] = (acc_o * (1.0 / acc_l)[..., None]).to(torch.bfloat16)
    return out


# ------------------------------------------------------------------ diagnostics


def tensor_anatomy(x: torch.Tensor, valid: torch.Tensor | None, group_size: int = 32) -> dict:
    """Outlier quantiles, kurtosis, and ``1 x group_size`` range statistics on valid entries."""
    v_exp = valid.to(device=x.device, dtype=torch.bool).expand_as(x) if valid is not None else torch.ones_like(x, dtype=torch.bool)
    n_valid = int(v_exp.sum().item())
    if n_valid == 0:
        return {"n_valid": 0}
    stride = max(1, n_valid // 2_000_000)
    parts = []
    for h in range(x.shape[0]):
        vh = v_exp[h]
        vals = x[h][vh].float()
        if vals.numel():
            parts.append(vals[::stride].cpu())
    samp = torch.cat(parts).double()
    abs_s = samp.abs()
    p50, p90, p99, p999 = [float(v) for v in torch.quantile(abs_s, torch.tensor([0.5, 0.9, 0.99, 0.999], dtype=torch.float64))]
    mean = samp.mean()
    diff = samp - mean
    std = diff.pow(2).mean().sqrt().clamp_min(1e-12)
    kurt = float((diff.pow(4).mean() / (std ** 4)).item())

    # Exact global max & per-group dynamic range
    amax = 0.0
    rng_samples = []
    for h in range(x.shape[0]):
        grp, mg, _ = _group_last(x[h:h + 1], group_size, v_exp[h:h + 1])
        has = mg.any(dim=-1)
        if not bool(has.any()):
            continue
        hi = torch.where(mg, grp, torch.full_like(grp, float("-inf"))).amax(dim=-1)
        lo = torch.where(mg, grp, torch.full_like(grp, float("inf"))).amin(dim=-1)
        rng = (hi - lo)[has]
        g_am = torch.where(mg, grp.abs(), torch.zeros_like(grp)).amax(dim=-1)[has]
        amax = max(amax, float(g_am.max().item()))
        g_stride = max(1, rng.numel() // 500_000)
        rng_samples.append(rng[::g_stride].cpu())
    rng_t = torch.cat(rng_samples).double()
    rp50, rp90, rp99, rmax = [
        float(v) for v in torch.quantile(rng_t, torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float64))
    ]
    return {
        "n_valid": n_valid,
        "abs_p50": round(p50, 6),
        "abs_p90": round(p90, 6),
        "abs_p99": round(p99, 6),
        "abs_p999": round(p999, 6),
        "abs_max": round(amax, 6),
        "max_over_p99": round(amax / max(p99, 1e-12), 2),
        "kurtosis": round(kurt, 2),
        f"group_1x{group_size}_range_p50": round(rp50, 6),
        f"group_1x{group_size}_range_p90": round(rp90, 6),
        f"group_1x{group_size}_range_p99": round(rp99, 6),
        f"group_1x{group_size}_range_max": round(rmax, 6),
        f"group_1x{group_size}_range_p99_over_p50": round(rp99 / max(rp50, 1e-12), 2),
    }


def spatial_structure_metrics(salient: torch.Tensor, valid: torch.Tensor, bands: tuple[int, ...] = (32, 64)) -> dict:
    """Measure diagonal band enrichment, cross-head Jaccard overlap, and tile concentration of ``salient [H, N, N]``."""
    h, n, _ = salient.shape
    v2d = valid.to(device=salient.device, dtype=torch.bool)
    sal = salient & v2d[None]
    tot_sal = int(sal.sum().item())
    tot_val_per_head = int(v2d.sum().item())
    tot_val = h * tot_val_per_head
    out: dict[str, object] = {
        "salient_count": tot_sal,
        "actual_frac": round(tot_sal / max(tot_val, 1), 6),
    }

    idx = torch.arange(n, device=salient.device)
    for w in bands:
        in_band = (idx[:, None] - idx[None, :]).abs() <= w
        val_band = int((v2d & in_band).sum().item()) * h
        sal_band = int((sal & in_band[None]).sum().item())
        band_share = sal_band / max(tot_sal, 1)
        unif_share = val_band / max(tot_val, 1)
        out[f"diag_w{w}_share"] = round(band_share, 4)
        out[f"diag_w{w}_enrichment"] = round(band_share / max(unif_share, 1e-12), 3)

    if h > 1:
        jaccards = []
        for a in range(h):
            for b in range(a + 1, h):
                inter = int((sal[a] & sal[b]).sum().item())
                union = int((sal[a] | sal[b]).sum().item())
                jaccards.append(inter / max(union, 1))
        out["cross_head_jaccard_mean"] = round(statistics.mean(jaccards), 4)

    tiles = {}
    for t in (16, 32, 64):
        pad = (-n) % t
        sp = F.pad(sal, (0, pad, 0, pad), value=False) if pad else sal
        vp = F.pad(v2d, (0, pad, 0, pad), value=False) if pad else v2d
        nt = sp.shape[-1] // t
        s_cnt = sp.view(h, nt, t, nt, t).permute(0, 1, 3, 2, 4).sum(dim=(3, 4))
        v_has = vp.view(nt, t, nt, t).permute(0, 2, 1, 3).any(dim=(2, 3))[None].expand(h, nt, nt)
        counts = s_cnt[v_has]
        n_tiles = int(counts.numel())
        empty = int((counts == 0).sum().item())
        if n_tiles == 0 or tot_sal == 0:
            tiles[f"tile_{t}"] = {"empty_frac": 1.0, "tiles_for_90pct": 0.0}
            continue
        sorted_c, _ = torch.sort(counts, descending=True)
        cum = torch.cumsum(sorted_c.float(), dim=0)
        idx90 = int(torch.searchsorted(cum, torch.tensor(0.9 * tot_sal, device=cum.device)).item()) + 1
        tiles[f"tile_{t}"] = {
            "empty_frac": round(empty / n_tiles, 4),
            "tiles_for_90pct": round(min(idx90, n_tiles) / n_tiles, 4),
        }
    out["tiles"] = tiles
    return out


# ------------------------------------------------------------------ projection benchmark (Part 4)


@torch.no_grad()
def evaluate_pair_projection(
    act_rows: torch.Tensor,
    row_valid: torch.Tensor,
    w: TriangleAttentionWeights,
) -> dict:
    """Evaluate K=128 LayerNorm(act_rows) @ W_qkvg error vs exact FP32 reference and BF16 rounding."""
    if tuple(act_rows.shape[:2]) != tuple(row_valid.shape):
        raise ValueError(
            f"act_rows leading shape {tuple(act_rows.shape[:2])} != row_valid shape {tuple(row_valid.shape)}"
        )
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).contiguous()  # [C, 4*H*D]
    w_t = w_qkvg.t().contiguous()  # [4*H*D, C]
    x_ln_f32 = layer_norm(act_rows.float(), w.norm_scale.float(), w.norm_offset.float(), eps=LAYER_NORM_EPS,
                          fast_variance=True)
    ref_out = torch.matmul(x_ln_f32, w_qkvg.float())
    valid_flat = row_valid.reshape(-1)
    backend = "triton" if act_rows.is_cuda else "torch"

    def _score_out(got: torch.Tensor) -> dict:
        errs = per_vector_errors(got.float().reshape(-1, got.shape[-1]), ref_out.reshape(-1, ref_out.shape[-1]),
                                 valid_flat)
        return summary(errs.cpu())

    bf16_prod = layer_norm_linear(act_rows.bfloat16(), w.norm_scale.bfloat16(), w.norm_offset.bfloat16(),
                                  w_qkvg.bfloat16(), fast_variance=True, backend=backend)
    bf16_stat = _score_out(bf16_prod)
    # Emulated BF16 matmul after FP32 LayerNorm (isolates linear GEMM rounding from LayerNorm output cast).
    ln_bf16 = x_ln_f32.to(torch.bfloat16).float()
    w_bf16 = w_t.to(torch.bfloat16).float()
    bf16_mm_stat = _score_out(torch.matmul(ln_bf16, w_bf16.t()).to(torch.bfloat16))

    x_flat = x_ln_f32.reshape(-1, x_ln_f32.shape[-1])
    x_val = valid_flat[:, None]

    arms = {}
    q_x_mxfp8 = quant_mxfp8(x_flat, 32, x_val)
    q_w_mxfp8 = quant_mxfp8(w_t, 32)
    q_x_nvfp4 = quant_nvfp4(x_flat, 16, x_val)
    q_w_nvfp4 = quant_nvfp4(w_t, 16)
    q_x_mxfp4 = quant_mxfp4(x_flat, 32, x_val)
    q_w_mxfp4 = quant_mxfp4(w_t, 32)

    configs = {
        "mxfp8_1x32": (q_x_mxfp8, q_w_mxfp8),
        "nvfp4_1x16": (q_x_nvfp4, q_w_nvfp4),
        "mxfp4_1x32": (q_x_mxfp4, q_w_mxfp4),
    }
    for frac in (0.02, 0.05):
        tag = f"res{int(frac * 100):02d}_abs"
        xr, _ = apply_sparse_residual(x_flat, q_x_nvfp4, x_val, frac, "abs_mag", 16)
        wr, _ = apply_sparse_residual(w_t, q_w_nvfp4, torch.ones_like(w_t, dtype=torch.bool), frac, "abs_mag", 16)
        configs[f"nvfp4_1x16_act_{tag}"] = (xr, q_w_nvfp4)
        configs[f"nvfp4_1x16_both_{tag}"] = (xr, wr)

    base_med = max(bf16_stat["median"], 1e-12)
    base_worst = max(bf16_stat["worst"], 1e-12)
    for name, (qx, qw) in configs.items():
        got = torch.matmul(qx.float(), qw.float().t()).to(torch.bfloat16)
        st = _score_out(got)
        arms[name] = {
            **{k: round(st[k], 6) for k in ("median", "p99", "p999", "worst")},
            "vs_bf16_op_med": round(st["median"] / base_med, 3),
            "vs_bf16_op_worst": round(st["worst"] / base_worst, 3),
        }

    return {
        "bf16_op": {k: round(bf16_stat[k], 6) for k in ("median", "p99", "p999", "worst")},
        "bf16_mm_only": {k: round(bf16_mm_stat[k], 6) for k in ("median", "p99", "p999", "worst")},
        "arms": arms,
    }


# ------------------------------------------------------------------ single cell evaluation


def _ratio_dict(stat: dict, mean_null: dict) -> dict:
    return {
        "median": round(stat["median"], 6),
        "p99": round(stat["p99"], 6),
        "p999": round(stat["p999"], 6),
        "worst": round(stat["worst"], 6),
        "median_ratio": round(stat["median"] / max(mean_null["median"], 1e-12), 3),
        "p99_ratio": round(stat["p99"] / max(mean_null["p99"], 1e-12), 3),
        "p999_ratio": round(stat["p999"] / max(mean_null["p999"], 1e-12), 3),
        "worst_ratio": round(stat["worst"] / max(mean_null["worst"], 1e-12), 3),
    }


@torch.no_grad()
def evaluate_cell_tensors(
    *,
    name: str,
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_div_scale: torch.Tensor,
    km_b: torch.Tensor,
    seq_valid: torch.Tensor,
    scale: float,
    ref_out: torch.Tensor,
    kept_stat: dict,
    null_bias: list[dict],
    null_qk: list[dict],
    null_v: list[dict],
    bias_bf16: torch.Tensor | None = None,
    rows_per_step: int | None = None,
    proj_stats: dict | None = None,
) -> dict:
    """Run all Gate A arms + anatomy + spatial checks on one cell's ``q/k/v/bias_div_scale``."""
    device = qh.device
    band, heads, n, dim = qh.shape
    valid_q = seq_valid[None].expand(band, n)
    pair_valid = (seq_valid[:, None] & seq_valid[None, :]).to(device=device, dtype=torch.bool)
    qk_valid = seq_valid[None, None, :, None].expand(band, heads, n, dim).to(device=device, dtype=torch.bool)

    if rows_per_step is None:
        # Keep score buffers below ~1.0 GiB per step so 9GK2 (N=7776) runs comfortably on CPU/GPU.
        rows_per_step = max(1, min(band, int(2 ** 30 // max(1, heads * n * n * FP32_BYTES))))

    def vec_stat(got: torch.Tensor) -> dict:
        errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2), ref_out.float().transpose(1, 2).flatten(-2),
                                 valid_q)
        return summary(errs.cpu())

    def mean_stats(items: list[dict]) -> dict:
        return {k: statistics.mean(x[k] for x in items) for k in ("median", "p99", "p999", "worst")}

    null_b_m = mean_stats(null_bias)
    null_qk_m = mean_stats(null_qk)
    null_v_m = mean_stats(null_v)

    # Check exact M2 parity at bf16 baseline
    m2_bf16 = m2_p_flex(qh, kh, vh, bias_div_scale, km_b, scale=scale, p_mode="bf16", rows_per_step=rows_per_step)
    m2_stat = vec_stat(m2_bf16)

    bias_f = bias_div_scale.float()
    anatomy = {
        "bias": tensor_anatomy(bias_f, pair_valid, 32),
        "q": tensor_anatomy(qh[0], seq_valid[None, :, None], 16),
        "k": tensor_anatomy(kh[0], seq_valid[None, :, None], 16),
        "v": tensor_anatomy(vh[0], seq_valid[None, :, None], 16),
    }

    # --- Part 1: Bias uniform controls + sparse residual sweep (Rule B) ---
    bias_raw_bf16 = (
        bias_bf16.to(torch.bfloat16).float()
        if bias_bf16 is not None
        else (bias_f * scale).to(torch.bfloat16).float()
    )
    bias_uniform_encoders = {
        "int8_max_1x32": int8_max_anchored(bias_raw_bf16, 1, 32, valid_k=seq_valid) / scale,
        "int4_max_1x16": int4_max_anchored(bias_raw_bf16, 1, 16, valid_k=seq_valid) / scale,
        "int4_max_1x32": int4_max_anchored(bias_raw_bf16, 1, 32, valid_k=seq_valid) / scale,
        "fp8_e4m3_1x32": quant_fp8_1x32(bias_f, 32, pair_valid),
        "mxfp8_1x32": quant_mxfp8(bias_f, 32, pair_valid),
        "nvfp4_1x16": quant_nvfp4(bias_f, 16, pair_valid),
        "mxfp4_1x32": quant_mxfp4(bias_f, 32, pair_valid),
    }
    bias_arms: dict[str, dict] = {}
    for bname, bq in bias_uniform_encoders.items():
        got = m2_p_flex(qh, kh, vh, bq, km_b, scale=scale, rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_b_m)
        r["pass_ruleB"] = (r["median_ratio"] <= RULE_B_BAR) and (r["p999_ratio"] <= RULE_B_BAR)
        r["residual_frac"] = 0.0
        bias_arms[bname] = r

    # Cache row_peak masks once across formats for fast sweep and spatial analysis
    residual_fracs = (0.005, 0.01, 0.02, 0.05, 0.10)
    sweep_bases = ("fp8_e4m3_1x32", "mxfp8_1x32", "nvfp4_1x16", "int4_max_1x32")
    for bname in sweep_bases:
        bq = bias_uniform_encoders[bname]
        gsize = 16 if bname == "nvfp4_1x16" else 32
        for mode in ("oracle_err", "row_peak", "group_range"):
            for frac in residual_fracs:
                if mode == "group_range" and frac not in (0.01, 0.05, 0.10):
                    continue
                b_mix, actual_f = apply_sparse_residual(bias_f, bq, pair_valid, frac, mode, group_size=gsize)
                got = m2_p_flex(qh, kh, vh, b_mix, km_b, scale=scale, rows_per_step=rows_per_step)
                del b_mix
                r = _ratio_dict(vec_stat(got), null_b_m)
                r["pass_ruleB"] = (r["median_ratio"] <= RULE_B_BAR) and (r["p999_ratio"] <= RULE_B_BAR)
                r["residual_frac"] = round(actual_f, 5)
                bias_arms[f"{bname}__{mode}_{int(round(frac * 1000)):03d}pm"] = r

    # --- Part 3: 2D Spatial structure of bias outliers (on N x N bias) ---
    spatial: dict[str, dict] = {}
    for p in (0.01, 0.02, 0.05):
        tag = f"p{int(round(p * 100)):02d}"
        m_rp, _ = select_salient_mask(bias_f, None, pair_valid, p, "row_peak")
        spatial[f"row_peak_{tag}"] = spatial_structure_metrics(m_rp, pair_valid)
        m_abs, _ = select_salient_mask(bias_f, None, pair_valid, p, "abs_mag")
        spatial[f"abs_mag_{tag}"] = spatial_structure_metrics(m_abs, pair_valid)
        m_or, _ = select_salient_mask(bias_f, bias_uniform_encoders["nvfp4_1x16"], pair_valid, p, "oracle_err")
        spatial[f"nvfp4_oracle_{tag}"] = spatial_structure_metrics(m_or, pair_valid)
        del m_rp, m_abs, m_or
    del bias_uniform_encoders

    # --- Part 2: Q/K and P/V Microscaling + Hadamard + Sparse Residuals (Rule 7) ---
    had = hadamard(dim).to(device=device, dtype=torch.float32)
    qf, kf, vf = qh.float(), kh.float(), vh.float()
    qh_had, kh_had = torch.matmul(qf, had), torch.matmul(kf, had)

    qk_arms: dict[str, dict] = {}
    q_mxfp8, k_mxfp8 = quant_mxfp8(qf, 32, qk_valid), quant_mxfp8(kf, 32, qk_valid)
    q_mxfp8_h, k_mxfp8_h = quant_mxfp8(qh_had, 32, qk_valid), quant_mxfp8(kh_had, 32, qk_valid)
    q_nvfp4, k_nvfp4 = quant_nvfp4(qf, 16, qk_valid), quant_nvfp4(kf, 16, qk_valid)
    q_nvfp4_h, k_nvfp4_h = quant_nvfp4(qh_had, 16, qk_valid), quant_nvfp4(kh_had, 16, qk_valid)
    q_mxfp4_h, k_mxfp4_h = quant_mxfp4(qh_had, 32, qk_valid), quant_mxfp4(kh_had, 32, qk_valid)

    qk_configs: list[tuple[str, torch.Tensor, torch.Tensor]] = [
        ("qk_int8_1x32", quant_int8_sym(qf, 32, qk_valid), quant_int8_sym(kf, 32, qk_valid)),
        ("qk_mxfp8_1x32", q_mxfp8, k_mxfp8),
        ("qk_mxfp8_1x32_had", q_mxfp8_h, k_mxfp8_h),
        ("qk_nvfp4_1x16", q_nvfp4, k_nvfp4),
        ("qk_nvfp4_1x16_had", q_nvfp4_h, k_nvfp4_h),
        ("qk_mxfp4_1x32_had", q_mxfp4_h, k_mxfp4_h),
    ]
    for mode, frac in (("abs_mag", 0.02), ("abs_mag", 0.05), ("oracle_err", 0.05)):
        qr, _ = apply_sparse_residual(qf, q_nvfp4, qk_valid, frac, mode, 16)
        kr, _ = apply_sparse_residual(kf, k_nvfp4, qk_valid, frac, mode, 16)
        qk_configs.append((f"qk_nvfp4_1x16_{mode}_{int(frac * 100):02d}pct", qr, kr))
        qrh, _ = apply_sparse_residual(qh_had, q_nvfp4_h, qk_valid, frac, mode, 16)
        krh, _ = apply_sparse_residual(kh_had, k_nvfp4_h, qk_valid, frac, mode, 16)
        qk_configs.append((f"qk_nvfp4_1x16_had_{mode}_{int(frac * 100):02d}pct", qrh, krh))

    for arm_name, qa, ka in qk_configs:
        is_had = "_had" in arm_name
        # Transform back only conceptually? No: dot product (Q H)(K H)^T == Q K^T when unquantized, exact orthogonal!
        got = m2_p_flex(qa, ka, vh, bias_f, km_b, scale=scale, rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_qk_m)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        r["orthogonal_hadamard"] = is_had
        qk_arms[arm_name] = r

    pv_arms: dict[str, dict] = {}
    v_mxfp8 = quant_mxfp8(vf, 32, qk_valid)
    v_nvfp4 = quant_nvfp4(vf, 16, qk_valid)
    v_mxfp4 = quant_mxfp4(vf, 32, qk_valid)
    v_nvfp4_res05, _ = apply_sparse_residual(vf, v_nvfp4, qk_valid, 0.05, "abs_mag", 16)
    pv_configs = [
        ("pv_bf16p_mxfp8v", "bf16", v_mxfp8),
        ("pv_mxfp8", "mxfp8", v_mxfp8),
        ("pv_bf16p_nvfp4v", "bf16", v_nvfp4),
        ("pv_nvfp4", "nvfp4", v_nvfp4),
        ("pv_mxfp4", "mxfp4", v_mxfp4),
        ("pv_bf16p_nvfp4v_abs05pct", "bf16", v_nvfp4_res05),
    ]
    for arm_name, pm, va in pv_configs:
        got = m2_p_flex(qh, kh, va, bias_f, km_b, scale=scale, p_mode=pm, rows_per_step=rows_per_step)
        r = _ratio_dict(vec_stat(got), null_v_m)
        r["pass_rule7"] = (r["median_ratio"] <= RULE_7_BAR) and (r["worst_ratio"] <= RULE_7_BAR)
        pv_arms[arm_name] = r

    return {
        "cell": name,
        "shape": {"sample_rows": band, "heads": heads, "bucket_n": n, "valid_tokens": int(seq_valid.sum().item()),
                  "dim": dim},
        "kept_bf16_record": kept_stat,
        "m2_p_bf16_recomputed": {k: round(m2_stat[k], 6) for k in ("median", "p99", "p999", "worst")},
        "null_bias_mean": {k: round(null_b_m[k], 6) for k in ("median", "p99", "p999", "worst")},
        "null_qk_mean": {k: round(null_qk_m[k], 6) for k in ("median", "p99", "p999", "worst")},
        "null_v_mean": {k: round(null_v_m[k], 6) for k in ("median", "p99", "p999", "worst")},
        "anatomy": anatomy,
        "bias_arms": bias_arms,
        "qk_arms": qk_arms,
        "pv_arms": pv_arms,
        "spatial": spatial,
        "projection_k128": proj_stats or {},
    }


@torch.no_grad()
def _compute_nulls_and_ref(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias: torch.Tensor,
    km_b: torch.Tensor,
    scale: float,
    *,
    rows_per_step: int,
) -> tuple[torch.Tensor, dict, list[dict], list[dict], list[dict]]:
    """Fallback exact FP32 ref_out + M2 BF16 + 3-seed BF16-ULP nulls when ``_acc32.pt`` is absent."""
    from src.kernels.flash_attention import reference_attention

    band, heads, n, dim = qh.shape
    seq_valid = km_b.any(dim=0)
    valid_q = seq_valid[None].expand(band, n)
    ref_out = torch.empty((band, heads, n, dim), dtype=torch.float32, device=qh.device)
    bias_f = bias.float()[None]
    for r0 in range(0, band, rows_per_step):
        r1 = min(band, r0 + rows_per_step)
        ref_out[r0:r1] = reference_attention(qh[r0:r1].float(), kh[r0:r1].float(), vh[r0:r1].float(),
                                             bias=bias_f, key_mask=km_b[r0:r1], mask_mode="where")

    def vec_err(got: torch.Tensor) -> dict:
        return summary(per_vector_errors(got.float().transpose(1, 2).flatten(-2),
                                         ref_out.transpose(1, 2).flatten(-2), valid_q).cpu())

    bias_div_f = (bias.float() / scale).contiguous()
    kept_stat = vec_err(m2_p_flex(qh, kh, vh, bias_div_f, km_b, scale=scale, rows_per_step=rows_per_step))
    qh_f, kh_f, vh_f = qh.float(), kh.float(), vh.float()
    qh_cpu, kh_cpu, vh_cpu, bias_cpu = qh_f.cpu(), kh_f.cpu(), vh_f.cpu(), bias.float().cpu()
    null_qk, null_bias, null_v = [], [], []
    for seed in (0, 1, 2):
        nq = bf16_noise(qh_cpu, (seed, 0)).to(device=qh.device, dtype=torch.float32)
        nk = bf16_noise(kh_cpu, (seed, 1)).to(device=qh.device, dtype=torch.float32)
        null_qk.append(vec_err(m2_p_flex(nq, nk, vh_f, bias_div_f, km_b, scale=scale, rows_per_step=rows_per_step)))
        del nq, nk
        nb = (bf16_noise(bias_cpu, (seed, 3)).to(device=qh.device, dtype=torch.float32) / scale).contiguous()
        null_bias.append(vec_err(m2_p_flex(qh_f, kh_f, vh_f, nb, km_b, scale=scale, rows_per_step=rows_per_step)))
        del nb
        nv = bf16_noise(vh_cpu, (seed, 2)).to(device=qh.device, dtype=torch.float32)
        null_v.append(vec_err(m2_p_flex(qh_f, kh_f, nv, bias_div_f, km_b, scale=scale, rows_per_step=rows_per_step)))
        del nv
    return ref_out, kept_stat, null_bias, null_qk, null_v


@torch.no_grad()
def evaluate_cached_cell(cache_dir: Path, target: str, node: str, device: torch.device, sample_rows: int = 32) -> dict:
    """Load cached real AF3 ``_nat1.pt`` (+ ``_acc32.pt`` if available) cleanly inside a bounded VRAM budget."""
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

    # Chunk bias construction [H, N, N] on target device so 9GK2 uses < 1.3 GiB peak.
    bias = torch.empty((heads, n, n), device=device, dtype=dtype)
    for r0 in range(0, n, 256):
        r1 = min(n, r0 + 256)
        chunk = act_cpu[r0:r1].to(device)
        layer_norm_linear(chunk, w.norm_scale, w.norm_offset, w.pair_bias,
                          out=bias[:, r0:r1, :].permute(1, 2, 0), fast_variance=True, backend=backend)
        del chunk

    chosen_cpu = chosen.cpu()
    rows = (act_cpu[:, chosen_cpu] if transpose else act_cpu[chosen_cpu]).to(device)
    del act_cpu, blob  # free multi-GB pair grid early!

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
    proj_stats = evaluate_pair_projection(proj_rows, proj_valid.to(torch.bool), w)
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

    res = evaluate_cell_tensors(
        name=f"{target}/{node}",
        qh=qh,
        kh=kh,
        vh=vh,
        bias_div_scale=(bias.float() / scale).contiguous(),
        km_b=km_b,
        seq_valid=seq_valid,
        scale=scale,
        ref_out=ref_out,
        kept_stat=kept_stat,
        null_bias=null_bias,
        null_qk=null_qk,
        null_v=null_v,
        bias_bf16=bias,
        rows_per_step=rows_per_step,
        proj_stats=proj_stats,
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
    """Synthetic N=96 outlier-injected self-check runnable on CPU with zero external weights."""
    g = torch.Generator().manual_seed(42)
    band, heads, n, dim, valid_n = 8, 4, 96, 32, 88
    scale = dim ** -0.5
    q = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    k = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    v = (torch.randn((band, heads, n, dim), generator=g) * 0.4).bfloat16()
    bias = (torch.randn((heads, n, n), generator=g) * 0.15).bfloat16()
    # Inject strong diagonal contact spikes + rare extreme outliers to exercise sparse residuals.
    idx = torch.arange(n)
    diag = (idx[:, None] - idx[None, :]).abs() <= 4
    bias[:, diag] = (bias[:, diag].float() + 2.5).bfloat16()
    seq_valid = torch.arange(n) < valid_n
    km_b = seq_valid[None].expand(band, n).clone()
    km_b[-1, valid_n - 5:] = False

    ref_out, kept_stat, null_bias, null_qk, null_v = _compute_nulls_and_ref(
        q, k, v, bias, km_b, scale, rows_per_step=4
    )
    cell = evaluate_cell_tensors(
        name="dry_synthetic_n96",
        qh=q, kh=k, vh=v,
        bias_div_scale=(bias.float() / scale).contiguous(),
        km_b=km_b, seq_valid=seq_valid, scale=scale,
        ref_out=ref_out, kept_stat=kept_stat, null_bias=null_bias, null_qk=null_qk, null_v=null_v,
        bias_bf16=bias, rows_per_step=4, proj_stats={"note": "dry-run synthetic attention cell"},
    )
    return cell


def _repo_clean_state() -> tuple[str, bool]:
    sha = git_commit_sha()
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
        dirty = bool(out)
    except Exception:
        dirty = True
    return sha, dirty


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache-dir", type=Path, default=Path("/mnt/fuse4_data/tae/run/sm90_mp_capture_cache"),
                   help="Directory holding {target}_{node}_nat1.pt and _acc32.pt captures")
    p.add_argument("--targets", nargs="+", default=["L1", "9RVY", "9GK2"])
    p.add_argument("--nodes", nargs="+", default=["starting", "ending"])
    p.add_argument("--sample-rows", type=int, default=32)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    p.add_argument("--dry-run", action="store_true", help="Run synthetic N=96 CPU pipeline check")
    p.add_argument("--unclean", action="store_true", help="Allow running with dirty tracked files (scratch only)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sha, dirty = _repo_clean_state()
    if dirty and not args.unclean and not args.dry_run:
        print(f"REFUSED: dirty tracked checkout at {sha}; commit first or pass --unclean for scratch", file=sys.stderr)
        return 1
    if dirty:
        print(f"WARN: running on unclean tree {sha} (scratch only; rerun after commit for record)", file=sys.stderr)

    dev_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_name)
    if args.dry_run:
        device = torch.device("cpu")

    report = {
        "gate": "gate42-pair-outlier-microscaling",
        "level": "Level-2 operation accuracy + spatial diagnostics (no deployment gain implied)",
        "commit": sha,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "cells": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        t0 = time.perf_counter()
        cell = run_dry_probe()
        cell["elapsed_s"] = round(time.perf_counter() - t0, 2)
        report["cells"].append(cell)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        b_u = cell["bias_arms"]["nvfp4_1x16"]["p999_ratio"]
        b_o = cell["bias_arms"]["nvfp4_1x16__oracle_err_050pm"]["p999_ratio"]
        print(f"[dry-run OK] elapsed={cell['elapsed_s']}s nvfp4_bias p999_ratio={b_u}x -> oracle_5%={b_o}x -> {args.out}")
        return 0

    for target in args.targets:
        for node in args.nodes:
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            cell = evaluate_cached_cell(args.cache_dir, target, node, device, sample_rows=args.sample_rows)
            cell["elapsed_s"] = round(time.perf_counter() - t0, 2)
            if device.type == "cuda":
                cell["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                cell["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 3)
            report["cells"].append(cell)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            sp_p01 = cell["spatial"]["row_peak_p01"]
            print(
                f"[{target}/{node}] elapsed={cell['elapsed_s']}s | "
                f"bias int8={cell['bias_arms']['int8_max_1x32']['p999_ratio']}x "
                f"fp8={cell['bias_arms']['fp8_e4m3_1x32']['p999_ratio']}x "
                f"mxfp8={cell['bias_arms']['mxfp8_1x32']['p999_ratio']}x "
                f"nvfp4={cell['bias_arms']['nvfp4_1x16']['p999_ratio']}x | "
                f"diag32_enr(rp1%)={sp_p01['diag_w32_enrichment']}x "
                f"empty32={sp_p01['tiles']['tile_32']['empty_frac']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
