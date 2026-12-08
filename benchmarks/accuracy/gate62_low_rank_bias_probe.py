"""Gate 62 Level-1/Level-2 discovery probe: Training-free lossless low-rank + local-band + residual pair bias ablation.

Evaluates on real Pairformer trunk (TriAttn ``B``) and Diffusion token-transformer (pair logits ``L``) captures of
AlphaFold 3 and Boltz-2 without editing ``src/``:
  - Q1 (Band-peeling spectrum decay): Splits ``B = B_band(w) + B_off(w)`` across band half-widths
    ``w in {0, 16, 32, 64}`` and measures singular-value decay and ``90%/95%/99%`` Frobenius energy ranks.
  - Q2 (Hadamard necessity ablation): Compares plain low-rank factors ``(U, V)`` WITHOUT Hadamard first against
    Hadamard-rotated ``(U R_r, V R_r)`` across ``FP32``, ``BF16``, ``INT8``, and ``INT4`` factor quantization.
  - Q3 (Lossless training-free residual closure): Measures exact, sparse top-``{1,2,5,10}%`` INT8, and dense ``UINT4`` /
    ``UINT2`` residual closure ``R = B_off - U_hat V_hat^T`` under exact FP32 attention and 3-seed BF16-ULP nulls
    (Rule B ``<= 1.25x`` and Rule 7 ``<= 10.0x``).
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
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _null_mean,
    _patched_attrs,
    _query_gpu_stats,
    _ratio_record,
    _sampled_blocks,
    error_summary,
    per_vector_errors,
    quant_uint4_max_anchored,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import (  # noqa: E402
    quant_int8_per_row,
)
from benchmarks.accuracy.gate60c_rhadamard_outlier_trimul_and_2stage_triattn import (  # noqa: E402
    quant_int4_per_row,
    rand_block_hadamard,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.primitives import linear  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom_attn  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = float(2**30)
DEFAULT_BAND_WIDTHS = (0, 16, 32, 64)
DEFAULT_EVAL_RANKS = (16, 32, 64, 128)
DEFAULT_SPECTRAL_RANKS = (8, 16, 32, 64, 96, 128)
DEFAULT_RESIDUAL_PCTS = (0.01, 0.02, 0.05, 0.10)
BOLTZ2_PROBE_SAMPLING_STEPS = 2


class _StopAfterDiffusion(Exception):
    """Raised cleanly after sampling the target diffusion token-transformer layers."""


def _boltz2_probe_offload():
    """Build a validated Boltz-2 offload object keeping trunk pair off GPU during diffusion."""
    return parse_offload("pair:diffusion+confidence", BOLTZ2_RULES, mode="recompute")


# ------------------------------------------------------------------ Math, Band Peeling & Quantizers


def band_mask_2d(n: int, half_width: int, device: torch.device) -> torch.Tensor:
    """Boolean ``[N, N]`` mask that is ``True`` on sequence-local band ``|i - j| <= half_width``."""
    if half_width < 0:
        return torch.zeros((n, n), device=device, dtype=torch.bool)
    idx = torch.arange(n, device=device)
    return (idx[:, None] - idx[None, :]).abs() <= int(half_width)


def split_local_band(b: torch.Tensor, half_width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``[..., N, N]`` bias into exact ``(B_band, B_off)`` so ``B_band + B_off == B``."""
    if half_width <= 0:
        return torch.zeros_like(b), b.clone()
    n = b.shape[-1]
    if b.shape[-2] != n:
        raise ValueError(f"split_local_band expects square trailing dims, got {tuple(b.shape)}")
    mask = band_mask_2d(n, half_width, b.device)
    zeros = torch.zeros_like(b)
    return torch.where(mask, b, zeros), torch.where(mask, zeros, b)


def channel_kurtosis(x: torch.Tensor) -> float:
    """Mean excess-peakedness kurtosis computed along the rank channel ``dim=-1``."""
    xf = x.float()
    if xf.shape[-1] < 2:
        return 1.0
    mu = xf.mean(dim=-1, keepdim=True)
    diff = xf - mu
    var = (diff * diff).mean(dim=-1).clamp_min(1e-12)
    kurt = (diff**4).mean(dim=-1) / (var * var)
    return round(float(kurt.mean().item()), 3)


def svd_spectrum_stats(
    b_hnn: torch.Tensor,
    *,
    ranks: Sequence[int] = DEFAULT_SPECTRAL_RANKS,
) -> dict[str, Any]:
    """Compute head-by-head singular-value decay and cumulative Frobenius energy ranks on ``[H, N, N]``."""
    if b_hnn.ndim != 3 or b_hnn.shape[1] != b_hnn.shape[2]:
        raise ValueError(f"svd_spectrum_stats expects [H, N, N], got {tuple(b_hnn.shape)}")
    h_cnt, n, _ = b_hnn.shape
    bf = b_hnn.float()
    total_e_all = float(bf.square().sum().item())
    row_mean_e = float((bf.mean(dim=-1, keepdim=True).expand_as(bf).square().sum()).item())

    r90_list: list[int] = []
    r95_list: list[int] = []
    r99_list: list[int] = []
    cum_by_r: dict[int, list[float]] = {int(r): [] for r in ranks}
    ratio_s0_s31: list[float] = []
    ratio_s0_med: list[float] = []

    for h in range(h_cnt):
        s = torch.linalg.svdvals(bf[h])
        e = s * s
        tot = float(e.sum().item())
        if tot <= 0.0:
            r90_list.append(0)
            r95_list.append(0)
            r99_list.append(0)
            for r in ranks:
                cum_by_r[int(r)].append(1.0)
            ratio_s0_s31.append(1.0)
            ratio_s0_med.append(1.0)
            continue
        cum = torch.cumsum(e, dim=0) / tot
        r90_list.append(int(torch.searchsorted(cum, 0.90).item()) + 1 if float(cum[-1]) >= 0.90 else n)
        r95_list.append(int(torch.searchsorted(cum, 0.95).item()) + 1 if float(cum[-1]) >= 0.95 else n)
        r99_list.append(int(torch.searchsorted(cum, 0.99).item()) + 1 if float(cum[-1]) >= 0.99 else n)
        for r in ranks:
            r_idx = min(int(r), n) - 1
            cum_by_r[int(r)].append(float(cum[r_idx].item()) if r_idx >= 0 else 0.0)
        s0 = float(s[0].item())
        s31 = float(s[min(31, n - 1)].item())
        smed = float(s.median().item())
        ratio_s0_s31.append(s0 / max(s31, 1e-12))
        ratio_s0_med.append(s0 / max(smed, 1e-12))

    return {
        "heads": h_cnt,
        "n": n,
        "row_mean_energy_frac": round(row_mean_e / max(total_e_all, 1e-30), 4),
        "r_90_mean": round(float(statistics.fmean(r90_list)), 2),
        "r_90_max": max(r90_list),
        "r_95_mean": round(float(statistics.fmean(r95_list)), 2),
        "r_95_max": max(r95_list),
        "r_99_mean": round(float(statistics.fmean(r99_list)), 2),
        "r_99_max": max(r99_list),
        "cum_energy_mean": {f"r_{r}": round(float(statistics.fmean(v)), 4) for r, v in cum_by_r.items()},
        "cum_energy_min": {f"r_{r}": round(float(min(v)), 4) for r, v in cum_by_r.items()},
        "sv_ratio_s0_s31_mean": round(float(statistics.fmean(ratio_s0_s31)), 2),
        "sv_ratio_s0_med_mean": round(float(statistics.fmean(ratio_s0_med)), 2),
    }


def randomized_low_rank_uv(
    mat_hnn: torch.Tensor,
    rank: int,
    *,
    n_iter: int = 1,
    oversample: int = 8,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Training-free head-by-head randomized SVD: returns balanced ``(U [H, N, r], V [H, N, r], s_top [H, r])``."""
    if mat_hnn.ndim != 3 or mat_hnn.shape[1] != mat_hnn.shape[2]:
        raise ValueError(f"randomized_low_rank_uv expects [H, N, N], got {tuple(mat_hnn.shape)}")
    h_cnt, n, _ = mat_hnn.shape
    r = max(1, min(int(rank), n))
    k = min(r + max(0, int(oversample)), n)
    device = mat_hnn.device

    u_out = torch.empty((h_cnt, n, r), device=device, dtype=torch.float32)
    v_out = torch.empty((h_cnt, n, r), device=device, dtype=torch.float32)
    s_out = torch.empty((h_cnt, r), device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    for h in range(h_cnt):
        a = mat_hnn[h].float()
        omega = torch.randn((n, k), generator=gen, dtype=torch.float32).to(device)
        y = a @ omega
        for _ in range(n_iter):
            q, _ = torch.linalg.qr(y, mode="reduced")
            z = a.T @ q
            qz, _ = torch.linalg.qr(z, mode="reduced")
            y = a @ qz
        q, _ = torch.linalg.qr(y, mode="reduced")
        core = q.T @ a
        u_s, s, vh = torch.linalg.svd(core, full_matrices=False)
        s_top = s[:r]
        sq = s_top.clamp_min(0.0).sqrt()
        u_out[h] = (q @ u_s[:, :r]) * sq[None, :]
        v_out[h] = vh[:r, :].T * sq[None, :]
        s_out[h] = s_top

    return u_out, v_out, s_out


def rotate_rank_hadamard(
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate rank channels of ``(U, V)`` by shared orthonormal ``R_r`` so ``(U R_r)(V R_r)^T == U V^T``."""
    r = u.shape[-1]
    r_block = 1 << (r - 1).bit_length()
    return (
        rand_block_hadamard(u, block=r_block, seed=seed),
        rand_block_hadamard(v, block=r_block, seed=seed),
    )


def quant_int8_per_col(x: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 with one FP32 scale per rank column (max over token axis dim=-2)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-2, keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    return torch.where(amax > 0, q * scale, torch.zeros_like(xf)).to(x.dtype)


def quant_int4_per_col(x: torch.Tensor) -> torch.Tensor:
    """Symmetric signed INT4 ([-7, 7]) with one FP32 scale per rank column (max over token axis dim=-2)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-2, keepdim=True)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0)
    return torch.where(amax > 0, q * scale, torch.zeros_like(xf)).to(x.dtype)


def quant_uint2_sym(
    x: torch.Tensor,
    group_size: int = 32,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric 4-level (2-bit) uniform group quantizer along the last axis over valid entries."""
    n = x.shape[-1]
    pad = (-n) % group_size
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    if valid is None:
        mask = torch.ones_like(xf, dtype=torch.bool)
        if pad:
            mask[..., n:] = False
    else:
        mask = valid.to(device=x.device, dtype=torch.bool).expand_as(x)
        if pad:
            mask = F.pad(mask, (0, pad), value=False)
    grp = xf.unflatten(-1, (-1, group_size))
    mg = mask.unflatten(-1, (-1, group_size))
    clean = torch.where(mg, grp, torch.zeros_like(grp))
    amax = clean.abs().amax(dim=-1, keepdim=True)
    step = torch.where(amax > 0, amax / 1.5, torch.ones_like(amax)).clamp_min(1e-30)
    codes = torch.clamp(torch.round(clean / step + 1.5), 0.0, 3.0)
    dec = (codes - 1.5) * step
    out = torch.where((amax > 0) & mg, dec, torch.zeros_like(dec))
    return out.flatten(-2)[..., :n].to(x.dtype)


def sparse_topk_residual(
    res: torch.Tensor,
    keep_frac: float,
    *,
    valid_mask: torch.Tensor | None = None,
    int8: bool = True,
) -> tuple[torch.Tensor, float]:
    """Select top-``keep_frac`` off-band entries per head (via ``torch.topk``, avoiding quantile's 16M limit)."""
    if res.ndim != 3:
        raise ValueError(f"sparse_topk_residual expects [H, N, N], got {tuple(res.shape)}")
    h_cnt, n_q, n_k = res.shape
    total_entries = n_q * n_k
    out = torch.zeros_like(res, dtype=torch.float32)
    if keep_frac <= 0.0 or total_entries == 0:
        return out, 0.0

    vm_exp = valid_mask.to(device=res.device, dtype=torch.bool).expand_as(res) if valid_mask is not None else None
    nnz_fracs: list[float] = []
    for h in range(h_cnt):
        rh = res[h].float()
        if vm_exp is None:
            valid_h = None
            max_valid = total_entries
            score = rh.abs().reshape(-1)
        else:
            valid_h = vm_exp[h]
            max_valid = int(valid_h.sum().item())
            if max_valid == 0:
                nnz_fracs.append(0.0)
                continue
            score = torch.where(valid_h, rh.abs(), torch.full_like(rh, -1.0)).reshape(-1)
        k = max(1, min(max_valid, int(round(keep_frac * total_entries))))
        idx = torch.topk(score, k, largest=True, sorted=False).indices
        vals = rh.reshape(-1)[idx]
        if int8:
            amax = float(vals.abs().amax().item())
            if amax > 0.0:
                scale = max(amax / 127.0, 1e-30)
                vals = torch.clamp(torch.round(vals / scale), -127.0, 127.0) * scale
            else:
                vals = torch.zeros_like(vals)
        out[h].reshape(-1).scatter_(0, idx, vals)
        nnz_fracs.append(float(k) / float(total_entries))
    return out, float(statistics.fmean(nnz_fracs))


def _quantize_uv_pair(u: torch.Tensor, v: torch.Tensor, fmt: str) -> tuple[torch.Tensor, torch.Tensor]:
    if fmt == "fp32":
        return u.float(), v.float()
    if fmt == "bf16":
        return u.bfloat16().float(), v.bfloat16().float()
    if fmt == "col_int8":
        return quant_int8_per_col(u).float(), quant_int8_per_col(v).float()
    if fmt == "col_int4":
        return quant_int4_per_col(u).float(), quant_int4_per_col(v).float()
    if fmt == "int8":
        return quant_int8_per_row(u).float(), quant_int8_per_row(v).float()
    if fmt == "int4":
        return quant_int4_per_row(u).float(), quant_int4_per_row(v).float()
    raise ValueError(f"unsupported factor format {fmt!r}")


def _eval_residual_arm(
    b_band_comp: torch.Tensor,
    uv_hat: torch.Tensor,
    res: torch.Tensor,
    res_norm: float,
    res_q: torch.Tensor,
    nnz_frac: float,
    *,
    w: int,
    r: int,
    fmt_name: str,
    attn_err_fn,
    null_bias: dict[str, float],
    null_all: dict[str, float],
) -> dict[str, Any]:
    b_rec = b_band_comp + uv_hat + res_q
    err_r = attn_err_fn(b_rec)
    rel_r = float((res_q - res).norm().item()) / max(res_norm, 1e-12)
    del b_rec
    return {
        "half_width": w,
        "rank": r,
        "factor_format": fmt_name,
        "res_nnz_frac": round(nnz_frac, 4),
        "res_rel_frob_err": round(rel_r, 5),
        "vs_bias_null": _ratio_record(err_r, null_bias),
        "vs_all_null": _ratio_record(err_r, null_all),
    }


# ------------------------------------------------------------------ Unified Low-Rank + Residual Evaluator


def evaluate_bias_low_rank_ablation(
    q_sub: torch.Tensor,
    k_sub: torch.Tensor,
    v_sub: torch.Tensor,
    bias_v: torch.Tensor,
    km_sub: torch.Tensor | None,
    *,
    mask_mode: str,
    band_widths: Sequence[int] = DEFAULT_BAND_WIDTHS,
    eval_ranks: Sequence[int] = DEFAULT_EVAL_RANKS,
    residual_pcts: Sequence[float] = DEFAULT_RESIDUAL_PCTS,
    primary_band: int = 32,
    seed: int = 1,
) -> dict[str, Any]:
    """Run Q1 spectrum decay, Q2 plain vs Hadamard UV ablation, and Q3 residual closure on one block."""
    r_cnt, h_cnt, n_v, dim = q_sub.shape
    hd = h_cnt * dim
    bias_f32 = bias_v.float().contiguous()
    if bias_f32.shape != (h_cnt, n_v, n_v):
        raise ValueError(f"bias_v shape {tuple(bias_f32.shape)} does not match Q heads/len {(h_cnt, n_v)}")

    ref_out = _fp32_attn(q_sub, k_sub, v_sub, bias_f32, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=q_sub.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()
    del ref_out

    def _attn_err(b_eff: torch.Tensor) -> torch.Tensor:
        out = _fp32_attn(q_sub, k_sub, v_sub, b_eff, km_sub, mask_mode=mask_mode)
        vec = out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd)
        err = per_vector_errors(vec, ref_vec, valid_vec)
        del out, vec
        return err

    bias_null_stats = []
    all_null_stats = []
    for s_idx in range(3):
        g_b = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + s_idx)
        bias_null_stats.append(error_summary(_attn_err(_bf16_ulp_noise(bias_f32, g_b))))

        g_q = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + 300 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_sub, g_q),
            _bf16_ulp_noise(k_sub, g_k),
            _bf16_ulp_noise(v_sub, g_v),
            _bf16_ulp_noise(bias_f32, g_b),
            km_sub,
            mask_mode=mask_mode,
        )
        all_null_stats.append(
            error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec))
        )
        del na

    null_bias = _null_mean(bias_null_stats)
    null_all = _null_mean(all_null_stats)

    # Q1: Band peeling and singular-value spectrum across band half-widths
    b_norm_sq = float(bias_f32.square().sum().item())
    spectrum_by_band: dict[str, Any] = {}
    for w in band_widths:
        b_band, b_off = split_local_band(bias_f32, w)
        band_e = float(b_band.square().sum().item())
        bmask = band_mask_2d(n_v, w, bias_f32.device) if w > 0 else None
        band_nnz = float(bmask.float().mean().item()) if bmask is not None else 0.0
        spec = svd_spectrum_stats(b_off)
        spec["half_width"] = int(w)
        spec["band_nnz_frac"] = round(band_nnz, 4)
        spec["band_energy_frac"] = round(band_e / max(b_norm_sq, 1e-30), 4)
        spectrum_by_band[f"w_{w}"] = spec
        del b_band, b_off, bmask

    # Valid rank subset within n_v
    valid_ranks = tuple(int(r) for r in eval_ranks if int(r) <= n_v)
    if not valid_ranks:
        valid_ranks = (n_v,)

    factor_quant_arms: dict[str, Any] = {}
    residual_closure_arms: dict[str, Any] = {}
    uv_cache: dict[tuple[int, int, str], tuple[torch.Tensor, float]] = {}

    # Direct dense uint4 baseline without low-rank or band splitting
    qb_raw4 = quant_uint4_max_anchored(bias_f32, 32).float()
    err_raw4 = _attn_err(qb_raw4)
    residual_closure_arms["dense_uint4_raw"] = {
        "res_nnz_frac": 1.0,
        "res_rel_frob_err": round(float((qb_raw4 - bias_f32).norm().item()) / max(float(bias_f32.norm().item()), 1e-12), 4),
        "vs_bias_null": _ratio_record(err_raw4, null_bias),
        "vs_all_null": _ratio_record(err_raw4, null_all),
    }
    del qb_raw4, err_raw4

    # Q2: Plain (U, V) vs Hadamard (U R_r, V R_r) across factor quantizations
    r_cmp = min(32, n_v)
    band_configs: list[tuple[int, tuple[int, ...]]] = [(primary_band, valid_ranks)]
    for w_extra in (0, 64):
        if w_extra not in (primary_band,):
            band_configs.append((w_extra, (r_cmp,)))

    res_capture_specs = {
        (primary_band, 16, "plain_bf16"),
        (primary_band, 16, "plain_int8"),
        (primary_band, r_cmp, "plain_bf16"),
        (primary_band, r_cmp, "plain_col_int8"),
        (primary_band, r_cmp, "plain_col_int4"),
        (primary_band, r_cmp, "plain_int8"),
        (primary_band, r_cmp, "had_int8"),
        (primary_band, r_cmp, "plain_int4"),
        (primary_band, r_cmp, "had_int4"),
        (primary_band, 64, "plain_bf16"),
        (primary_band, 64, "plain_int8"),
        (64, r_cmp, "plain_bf16"),
        (64, r_cmp, "plain_int8"),
    }

    rsvd_capture_vs_exact: dict[str, float] = {}
    for w, r_list in band_configs:
        _, b_off = split_local_band(bias_f32, w)
        off_mask = (
            ~band_mask_2d(n_v, w, bias_f32.device)
            if w > 0
            else torch.ones((n_v, n_v), device=bias_f32.device, dtype=torch.bool)
        )
        b_off_norm = float(b_off.norm().item())
        b_norm = float(bias_f32.norm().item())
        r_max = max(r_list)
        u_full, v_full, _ = randomized_low_rank_uv(b_off, r_max, n_iter=1, oversample=8, seed=seed + w * 13)

        for r in r_list:
            u = u_full[..., :r].contiguous()
            v = v_full[..., :r].contiguous()
            u_rot, v_rot = rotate_rank_hadamard(u, v, seed=seed * 31 + r)

            uv_ref = torch.matmul(u, v.transpose(-1, -2))
            uv_ref_norm = float(uv_ref.norm().item())
            exact_e = spectrum_by_band.get(f"w_{w}", {}).get("cum_energy_mean", {}).get(f"r_{r}")
            if exact_e is not None and b_off_norm > 0.0:
                rsvd_e = float(uv_ref.square().sum().item()) / max(b_off_norm * b_off_norm, 1e-30)
                rsvd_capture_vs_exact[f"w{w}_r{r}"] = round(rsvd_e / max(exact_e, 1e-12), 4)

            kurt_plain_u = channel_kurtosis(u)
            kurt_plain_v = channel_kurtosis(v)
            kurt_had_u = channel_kurtosis(u_rot)
            kurt_had_v = channel_kurtosis(v_rot)

            specs = (
                ("plain_fp32", u, v, "fp32", kurt_plain_u, kurt_plain_v),
                ("plain_bf16", u, v, "bf16", kurt_plain_u, kurt_plain_v),
                ("plain_col_int8", u, v, "col_int8", kurt_plain_u, kurt_plain_v),
                ("plain_col_int4", u, v, "col_int4", kurt_plain_u, kurt_plain_v),
                ("plain_int8", u, v, "int8", kurt_plain_u, kurt_plain_v),
                ("plain_int4", u, v, "int4", kurt_plain_u, kurt_plain_v),
                ("had_bf16", u_rot, v_rot, "bf16", kurt_had_u, kurt_had_v),
                ("had_int8", u_rot, v_rot, "int8", kurt_had_u, kurt_had_v),
                ("had_int4", u_rot, v_rot, "int4", kurt_had_u, kurt_had_v),
            )
            for fmt_name, u_src, v_src, qkind, ku, kv in specs:
                u_q, v_q = _quantize_uv_pair(u_src, v_src, qkind)
                uv_hat = torch.matmul(u_q, v_q.transpose(-1, -2))
                # Compensated O(N w) local band: stores (B - uv_hat)|_band so B_band_comp + uv_hat == B on band
                b_band_comp = torch.where(off_mask, torch.zeros_like(bias_f32), bias_f32 - uv_hat)
                b_hat = b_band_comp + uv_hat
                uv_rel_err = float((uv_hat - uv_ref).norm().item()) / max(uv_ref_norm, 1e-12)
                b_rel_err = float((b_hat - bias_f32).norm().item()) / max(b_norm, 1e-12)
                err = _attn_err(b_hat)
                arm_key = f"w{w}_r{r}_{fmt_name}"
                factor_quant_arms[arm_key] = {
                    "half_width": w,
                    "rank": r,
                    "format": fmt_name,
                    "hadamard": fmt_name.startswith("had_"),
                    "kurtosis_u": ku,
                    "kurtosis_v": kv,
                    "uv_rel_frob_err": round(uv_rel_err, 5),
                    "bias_rel_frob_err": round(b_rel_err, 5),
                    "vs_bias_null": _ratio_record(err, null_bias),
                    "vs_all_null": _ratio_record(err, null_all),
                }
                if (w, r, fmt_name) in res_capture_specs:
                    uv_cache[(w, r, fmt_name)] = (uv_hat.detach().cpu(), b_rel_err)
                del u_q, v_q, uv_hat, b_band_comp, b_hat, err
            del u, v, u_rot, v_rot, uv_ref
        del b_off, off_mask, u_full, v_full

    # Q3: Residual closure (res = b_off - uv_hat|_off) with compensated O(N w) band
    for (w, r, fmt_name), (uv_hat_cpu, _) in uv_cache.items():
        _, b_off = split_local_band(bias_f32, w)
        off_mask = (
            ~band_mask_2d(n_v, w, bias_f32.device)
            if w > 0
            else torch.ones((n_v, n_v), device=bias_f32.device, dtype=torch.bool)
        )
        uv_hat = uv_hat_cpu.to(device=bias_f32.device, dtype=torch.float32)
        b_band_comp = torch.where(off_mask, torch.zeros_like(bias_f32), bias_f32 - uv_hat)
        res = torch.where(off_mask, b_off - uv_hat, torch.zeros_like(b_off))
        res_norm = float(res.norm().item())
        prefix = f"w{w}_r{r}_{fmt_name}"

        if w == primary_band and r == r_cmp and fmt_name == "plain_int8":
            residual_closure_arms[f"{prefix}__exact_lossless"] = _eval_residual_arm(
                b_band_comp, uv_hat, res, res_norm, res, float(off_mask.float().mean().item()),
                w=w, r=r, fmt_name=fmt_name, attn_err_fn=_attn_err, null_bias=null_bias, null_all=null_all,
            )

        for pct in residual_pcts:
            r_sp, nnz_f = sparse_topk_residual(res, pct, valid_mask=off_mask, int8=True)
            residual_closure_arms[f"{prefix}__sparse_int8_p{int(round(pct * 100))}"] = _eval_residual_arm(
                b_band_comp, uv_hat, res, res_norm, r_sp, nnz_f,
                w=w, r=r, fmt_name=fmt_name, attn_err_fn=_attn_err, null_bias=null_bias, null_all=null_all,
            )
            del r_sp

        r_u4 = quant_uint4_max_anchored(res, 32, valid=off_mask).float()
        residual_closure_arms[f"{prefix}__dense_uint4_g32"] = _eval_residual_arm(
            b_band_comp, uv_hat, res, res_norm, r_u4, float(off_mask.float().mean().item()),
            w=w, r=r, fmt_name=fmt_name, attn_err_fn=_attn_err, null_bias=null_bias, null_all=null_all,
        )
        del r_u4

        r_u2 = quant_uint2_sym(res, 32, valid=off_mask).float()
        residual_closure_arms[f"{prefix}__dense_uint2_g32"] = _eval_residual_arm(
            b_band_comp, uv_hat, res, res_norm, r_u2, float(off_mask.float().mean().item()),
            w=w, r=r, fmt_name=fmt_name, attn_err_fn=_attn_err, null_bias=null_bias, null_all=null_all,
        )
        del r_u2, b_off, off_mask, uv_hat, b_band_comp, res
    uv_cache.clear()

    return {
        "heads": h_cnt,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "null_bias_mean": {k: round(v, 7) for k, v in null_bias.items()},
        "null_all_mean": {k: round(v, 7) for k, v in null_all.items()},
        "rsvd_capture_vs_exact": rsvd_capture_vs_exact,
        "spectrum_by_band": spectrum_by_band,
        "factor_quant_arms": factor_quant_arms,
        "residual_closure_arms": residual_closure_arms,
    }


# ------------------------------------------------------------------ Aggregations & Analytical Cost Model


def _aggregate_phase_cells(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    spec_summary: dict[str, Any] = {}
    for bkey in cells[0]["spectrum_by_band"]:
        rows = [c["spectrum_by_band"][bkey] for c in cells if bkey in c["spectrum_by_band"]]
        spec_summary[bkey] = {
            "band_nnz_frac": rows[0]["band_nnz_frac"],
            "band_energy_frac_mean": round(float(statistics.fmean(r["band_energy_frac"] for r in rows)), 4),
            "row_mean_energy_frac_mean": round(float(statistics.fmean(r["row_mean_energy_frac"] for r in rows)), 4),
            "r_90_mean": round(float(statistics.fmean(r["r_90_mean"] for r in rows)), 2),
            "r_90_max": max(r["r_90_max"] for r in rows),
            "r_95_mean": round(float(statistics.fmean(r["r_95_mean"] for r in rows)), 2),
            "r_95_max": max(r["r_95_max"] for r in rows),
            "r_99_mean": round(float(statistics.fmean(r["r_99_mean"] for r in rows)), 2),
            "r_99_max": max(r["r_99_max"] for r in rows),
            "cum_energy_mean": {
                rk: round(float(statistics.fmean(r["cum_energy_mean"][rk] for r in rows)), 4)
                for rk in rows[0]["cum_energy_mean"]
            },
        }

    fq_summary: dict[str, Any] = {}
    for akey in cells[0]["factor_quant_arms"]:
        rows = [c["factor_quant_arms"][akey] for c in cells if akey in c["factor_quant_arms"]]
        fq_summary[akey] = {
            "ruleB_bias_pass": sum(1 for r in rows if r["vs_bias_null"]["pass_ruleB"]),
            "rule7_bias_pass": sum(1 for r in rows if r["vs_bias_null"]["pass_rule7"]),
            "rule7_all_pass": sum(1 for r in rows if r["vs_all_null"]["pass_rule7"]),
            "total": len(rows),
            "worst_ratio_max": max(r["vs_bias_null"]["worst_ratio"] for r in rows),
            "median_ratio_median": round(float(statistics.median(r["vs_bias_null"]["median_ratio"] for r in rows)), 3),
            "uv_rel_frob_mean": round(float(statistics.fmean(r["uv_rel_frob_err"] for r in rows)), 5),
            "kurtosis_u_mean": round(float(statistics.fmean(r["kurtosis_u"] for r in rows)), 2),
            "kurtosis_v_mean": round(float(statistics.fmean(r["kurtosis_v"] for r in rows)), 2),
        }

    rc_summary: dict[str, Any] = {}
    for rkey in cells[0]["residual_closure_arms"]:
        rows = [c["residual_closure_arms"][rkey] for c in cells if rkey in c["residual_closure_arms"]]
        rc_summary[rkey] = {
            "res_nnz_frac_mean": round(float(statistics.fmean(r["res_nnz_frac"] for r in rows)), 4),
            "ruleB_bias_pass": sum(1 for r in rows if r["vs_bias_null"]["pass_ruleB"]),
            "rule7_bias_pass": sum(1 for r in rows if r["vs_bias_null"]["pass_rule7"]),
            "rule7_all_pass": sum(1 for r in rows if r["vs_all_null"]["pass_rule7"]),
            "total": len(rows),
            "worst_ratio_max": max(r["vs_bias_null"]["worst_ratio"] for r in rows),
            "median_ratio_median": round(float(statistics.median(r["vs_bias_null"]["median_ratio"] for r in rows)), 3),
        }

    return {
        "num_cells": len(cells),
        "spectrum_by_band": spec_summary,
        "factor_quant_summary": fq_summary,
        "residual_closure_summary": rc_summary,
    }


def build_cost_projection(
    lengths: Sequence[int] = (2048, 4096, 8192),
    *,
    half_width: int = 32,
    rank: int = 32,
    sparse_pct: float = 0.05,
) -> dict[str, Any]:
    """Analytical memory (MiB/layer) and QK FLOP comparison for dense BF16 bias vs B_band + UV + sparse residual."""
    rows: list[dict[str, Any]] = []
    for phase, heads, head_dim, reuse_calls in (
        ("triattn", 4, 32, None),
        ("diffusion", 16, 48, 200),
    ):
        for n in lengths:
            dense_bf16_mib = (heads * n * n * 2.0) / (1024.0 * 1024.0)
            band_elems = heads * n * min(n, 2 * half_width + 1)
            uv_elems = heads * 2 * n * rank
            # Sparse COO/CSR (idx int32 or uint16 col + scale + int8 val ~ 3 B/nnz) vs dense BF16 (2 B)
            sp_bytes = heads * n * n * sparse_pct * 3.0
            decomp_mib = ((band_elems + uv_elems) * 2.0 + sp_bytes) / (1024.0 * 1024.0)
            qk_mult = float(head_dim + rank) / float(head_dim)
            attn_instances = n if reuse_calls is None else reuse_calls
            svd_amort_frac = (2.0 * n * n * rank * 3.0) / max(attn_instances * (2.0 * n * n * head_dim), 1.0)
            rows.append({
                "phase": phase,
                "n": int(n),
                "heads": heads,
                "head_dim": head_dim,
                "half_width": half_width,
                "rank": rank,
                "sparse_pct": sparse_pct,
                "dense_bf16_mib": round(dense_bf16_mib, 2),
                "decomp_mib": round(decomp_mib, 2),
                "bytes_reduction": round(dense_bf16_mib / max(decomp_mib, 1e-6), 2),
                "qk_flop_multiplier": round(qk_mult, 3),
                "svd_amortized_frac_of_qk": round(svd_amort_frac, 4),
            })
    return {"entries": rows}


# ------------------------------------------------------------------ Real Model Capture Driver


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    triattn_rows: int = 32,
    seed: int = 1,
    max_diff_layers: int = 24,
) -> dict[str, Any]:
    """Capture real TriAttn + Diffusion pair biases on 5 sampled blocks/layers of ``model_name``."""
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
    orig_triattn = gpu.triangle_attention

    state = {"in_pf": False, "block_idx": -1, "n_blocks": 0, "sampled": frozenset()}
    triattn_cells: list[dict[str, Any]] = []
    diffusion_cells: list[dict[str, Any]] = []

    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs):
        state["in_pf"] = True
        state["block_idx"] = -1
        state["n_blocks"] = len(blocks)
        state["sampled"] = _sampled_blocks(len(blocks))
        try:
            return orig_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs)
        finally:
            state["in_pf"] = False

    def wrapped_pf_iter(*args, **kwargs):
        if state["in_pf"]:
            state["block_idx"] += 1
        return orig_pf_iter(*args, **kwargs)

    def _eval_triattn_cell(w: TriangleAttentionWeights, act: torch.Tensor, pair_mask: torch.Tensor,
                           *, transpose: bool, conventions) -> dict[str, Any]:
        n = act.shape[0]
        heads = w.num_heads
        hd = w.q.shape[1]
        dim = hd // heads
        fast_var = conventions.triangle_attention_fast_variance

        bias = torch.empty((heads, n, n), device=act.device, dtype=act.dtype)
        layer_norm_linear(
            act, w.norm_scale, w.norm_offset, w.pair_bias,
            out=bias.permute(1, 2, 0), fast_variance=fast_var, backend="torch",
        )
        bias_eff = bias.transpose(-1, -2) if (transpose and not conventions.bias_from_untransposed) else bias

        valid_tok = pair_mask.diagonal() > 0.5
        valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
        n_v = int(valid_idx.numel())
        r_cnt = min(int(triattn_rows), n_v)
        row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
        row_idx = valid_idx[row_pos].contiguous()

        bias_v = bias_eff[:, valid_idx][:, :, valid_idx].contiguous()
        del bias, bias_eff

        w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
        rows = act.transpose(0, 1)[row_idx][:, valid_idx] if transpose else act[row_idx][:, valid_idx]
        proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_var, backend="torch")
        q_sub, k_sub, v_sub = proj.split(hd, dim=-1)
        q_sub = q_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        k_sub = k_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        v_sub = v_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
        del rows, proj, w_qkv

        km_raw = pair_mask.transpose(0, 1) if conventions.key_mask_swapped else pair_mask
        if transpose and not conventions.key_mask_swapped:
            km_raw = km_raw.transpose(0, 1)
        km_sub = km_raw[row_idx][:, valid_idx].bool()

        cell = evaluate_bias_low_rank_ablation(
            q_sub, k_sub, v_sub, bias_v, km_sub,
            mask_mode=conventions.triangle_mask_mode,
            seed=seed + state["block_idx"] * 2 + int(transpose),
        )
        del q_sub, k_sub, v_sub, bias_v, km_sub
        cell["block"] = int(state["block_idx"])
        cell["transpose"] = bool(transpose)
        return cell

    def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        if state["in_pf"] and state["block_idx"] in state["sampled"]:
            triattn_cells.append(_eval_triattn_cell(w, act, pair_mask, transpose=transpose, conventions=conventions))
        return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    diff_sampled = _sampled_blocks(max_diff_layers)
    diff_state = {"block_idx": 0}

    if model_name == "af3":
        orig_af3_sa = af3_diffusion.self_attention
        valid_tok_cnt = int((batch["seq_mask"] > 0.5).sum().item())

        def wrapped_af3_sa(p, x, mask, pair_logits=None, *, num_head: int, single_cond=None,
                           name: str = "", key_dim=None, value_dim=None, attention_backend=None,
                           bias_rows=None, query_band_rows=None):
            if pair_logits is not None and pair_logits.ndim == 3 and pair_logits.shape[1] == mask.shape[-1]:
                b_idx = diff_state["block_idx"]
                if b_idx in diff_sampled:
                    x_n = af3_blocks.adaptive_layernorm(p, x, single_cond, name=name)
                    q = linear(x_n, p.get(f"{name}q_projection", "weights"), p.get(f"{name}q_projection", "bias")).float()
                    k = linear(x_n, p.get(f"{name}k_projection", "weights")).float()
                    v = linear(x_n, p.get(f"{name}v_projection", "weights")).float()
                    if q.ndim == 4:
                        q, k, v = q[0], k[0], v[0]
                    mask_1d = (mask[0] if mask.ndim > 1 else mask) > 0.5
                    valid_idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1).contiguous()
                    q_sub = q[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                    k_sub = k[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                    v_sub = v[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                    bias_v = pair_logits[:, valid_idx][:, :, valid_idx].contiguous()
                    del x_n, q, k, v
                    cell = evaluate_bias_low_rank_ablation(
                        q_sub, k_sub, v_sub, bias_v, None,
                        mask_mode="additive",
                        seed=seed + 1000 + b_idx,
                    )
                    del q_sub, k_sub, v_sub, bias_v
                    cell["layer"] = int(b_idx)
                    cell["valid_tokens"] = valid_tok_cnt
                    diffusion_cells.append(cell)
                diff_state["block_idx"] += 1
                if diff_state["block_idx"] >= max_diff_layers or b_idx >= max(diff_sampled):
                    raise _StopAfterDiffusion()
            return orig_af3_sa(
                p, x, mask, pair_logits=pair_logits, num_head=num_head, single_cond=single_cond,
                name=name, key_dim=key_dim, value_dim=value_dim, attention_backend=attention_backend,
                bias_rows=bias_rows, query_band_rows=query_band_rows,
            )

        patches = [
            (gpu, "pairformer_stack", wrapped_pf_stack),
            (gpu, "_pairformer_iteration", wrapped_pf_iter),
            (gpu, "triangle_attention", wrapped_triattn),
            (af3_diffusion, "self_attention", wrapped_af3_sa),
        ]
        policy = FastPolicy(backend=backend, dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
        emb = None
        with _patched_attrs(patches):
            model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
            gathers = model.atom_gathers(batch)
            try:
                emb = model.run_trunk(
                    batch, num_recycles=0, generator=torch.Generator(device="cpu").manual_seed(seed), gathers=gathers,
                )
                with contextlib.suppress(_StopAfterDiffusion):
                    model.sample_diffusion(
                        batch, emb, num_steps=1, num_samples=1,
                        generator=torch.Generator(device="cpu").manual_seed(seed + 1),
                        cache_pair_logits=False, cache_dtype=torch.float32,
                        offload_pair=True, offload_whole=False, gathers=gathers,
                    )
            finally:
                if emb is not None:
                    close_pair(emb)
                    del emb
    else:
        orig_b2_layer = boltz2_dm.diffusion_transformer_layer

        def wrapped_b2_layer(p, a, s, bias, mask, *, num_heads: int, to_keys=None,
                             multiplicity: int = 1, attention_backend: str = "torch"):
            b_idx = diff_state["block_idx"]
            if b_idx in diff_sampled:
                b_in = boltz2_atom_attn.adaln(p.child("adaln"), a, s)
                pa = p.child("pair_bias_attn")
                head_dim = b_in.shape[-1] // num_heads
                q = boltz2_atom_attn._linear(pa, "proj_q", b_in, bias=True).view(-1, num_heads, head_dim).float()
                k = boltz2_atom_attn._linear(pa, "proj_k", b_in).view(-1, num_heads, head_dim).float()
                v = boltz2_atom_attn._linear(pa, "proj_v", b_in).view(-1, num_heads, head_dim).float()
                mask_1d = (mask[0] if mask.ndim > 1 else mask) > 0.5
                valid_idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1).contiguous()
                q_sub = q[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                k_sub = k[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                v_sub = v[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                bias_v = bias[0].permute(2, 0, 1)[:, valid_idx][:, :, valid_idx].contiguous()
                del b_in, q, k, v
                cell = evaluate_bias_low_rank_ablation(
                    q_sub, k_sub, v_sub, bias_v, None,
                    mask_mode="additive",
                    seed=seed + 2000 + b_idx,
                )
                del q_sub, k_sub, v_sub, bias_v
                cell["layer"] = int(b_idx)
                diffusion_cells.append(cell)
            diff_state["block_idx"] += 1
            if diff_state["block_idx"] >= max_diff_layers or b_idx >= max(diff_sampled):
                raise _StopAfterDiffusion()
            return orig_b2_layer(
                p, a, s, bias, mask, num_heads=num_heads, to_keys=to_keys,
                multiplicity=multiplicity, attention_backend=attention_backend,
            )

        patches = [
            (gpu, "pairformer_stack", wrapped_pf_stack),
            (gpu, "_pairformer_iteration", wrapped_pf_iter),
            (gpu, "triangle_attention", wrapped_triattn),
            (boltz2_dm, "diffusion_transformer_layer", wrapped_b2_layer),
        ]
        b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
        draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(seed + 1))
        with _patched_attrs(patches), contextlib.suppress(_StopAfterDiffusion):
            boltz2_model.fold(
                params, batch, recycling_steps=0, sampling_steps=BOLTZ2_PROBE_SAMPLING_STEPS, samples=1,
                msa_indices=None, draws=draws, mode="recompute", precision=b2_prec, config=config,
                offload=_boltz2_probe_offload(),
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
        "sampled_trunk_blocks": sorted(state["sampled"]),
        "sampled_diffusion_layers": sorted(diff_sampled),
        "elapsed_s": elapsed_s,
        **gpu_stats,
        "triattn_summary": _aggregate_phase_cells(triattn_cells),
        "diffusion_summary": _aggregate_phase_cells(diffusion_cells),
        "cost_projection": build_cost_projection(),
        "triattn_cells": triattn_cells,
        "diffusion_cells": diffusion_cells,
    }


def _make_synthetic_bias(
    n: int,
    h: int,
    device: torch.device,
    gen: torch.Generator,
    *,
    band_hw: int = 8,
    rank: int = 4,
    spike_scale: float = 12.0,
) -> torch.Tensor:
    idx = torch.arange(n, device=device, dtype=torch.float32)
    dist = (idx[:, None] - idx[None, :]).abs()
    local = torch.where(dist <= band_hw, spike_scale * torch.exp(-dist / 3.0), torch.zeros_like(dist))
    u = torch.randn((h, n, rank), generator=gen, device=device, dtype=torch.float32)
    v = torch.randn((h, n, rank), generator=gen, device=device, dtype=torch.float32)
    off = torch.matmul(u, v.transpose(-1, -2)) / (rank**0.5)
    # Plant a sparse long-range contact outlier + rank-channel outlier scaling
    off[..., 0, n - 1] += 8.0
    return local[None] + off


def _run_dry(device: torch.device, seed: int) -> dict[str, Any]:
    """Synthetic CPU/GPU smoke check validating both TriAttn and Diffusion probe paths end-to-end."""
    gen = torch.Generator(device=device).manual_seed(seed)
    n = 64

    # Synthetic TriAttn cell: H=4, D=32, R=8
    r_ta, h_ta, d_ta = 8, 4, 32
    q_ta = torch.randn((r_ta, h_ta, n, d_ta), generator=gen, device=device, dtype=torch.float32) * 0.4
    k_ta = torch.randn((r_ta, h_ta, n, d_ta), generator=gen, device=device, dtype=torch.float32) * 0.4
    v_ta = torch.randn((r_ta, h_ta, n, d_ta), generator=gen, device=device, dtype=torch.float32) * 0.4
    km_ta = torch.ones((r_ta, n), device=device, dtype=torch.bool)
    km_ta[:, 58:] = False
    b_ta = _make_synthetic_bias(n, h_ta, device, gen, band_hw=8, rank=4)
    ta_cell = evaluate_bias_low_rank_ablation(q_ta, k_ta, v_ta, b_ta, km_ta, mask_mode="where", seed=seed)

    # Synthetic Diffusion cell: H=8, D=48, R=1
    h_df, d_df = 8, 48
    q_df = torch.randn((1, h_df, n, d_df), generator=gen, device=device, dtype=torch.float32) * 0.4
    k_df = torch.randn((1, h_df, n, d_df), generator=gen, device=device, dtype=torch.float32) * 0.4
    v_df = torch.randn((1, h_df, n, d_df), generator=gen, device=device, dtype=torch.float32) * 0.4
    b_df = _make_synthetic_bias(n, h_df, device, gen, band_hw=8, rank=4)
    df_cell = evaluate_bias_low_rank_ablation(q_df, k_df, v_df, b_df, None, mask_mode="additive", seed=seed + 10)

    return {
        "gate": "gate62",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": {
            "synthetic_dry": {
                "model": "synthetic_dry",
                "tokens": n,
                "triattn_summary": _aggregate_phase_cells([ta_cell]),
                "diffusion_summary": _aggregate_phase_cells([df_cell]),
                "cost_projection": build_cost_projection(),
                "triattn_cells": [ta_cell],
                "diffusion_cells": [df_cell],
            }
        },
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 62: Training-free lossless low-rank + band + residual bias ablation")
    p.add_argument("--dry", action="store_true", help="Run fast synthetic CPU/GPU sanity check")
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", type=Path, default=None)
    # Accepted for drop-in compatibility with benchmarks/cluster/gate60_probe_job.sh
    p.add_argument("--trimul-rows", type=int, default=64)
    p.add_argument("--triattn-rows", type=int, default=32)
    p.add_argument("--c-chunk", type=int, default=32)
    p.add_argument("--diffusion-layers", type=int, default=24)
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
                triattn_rows=args.triattn_rows,
                seed=args.seed,
                max_diff_layers=args.diffusion_layers,
            )
        payload = {
            "gate": "gate62",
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
