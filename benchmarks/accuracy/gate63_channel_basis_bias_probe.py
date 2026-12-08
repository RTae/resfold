"""Gate 63 Level-1/Level-2 probe: Offline/Gram channel-basis low-rank + tail residual on diffusion pair bias.

Evaluates on real diffusion token-transformer captures of AlphaFold 3 and Boltz-2 without editing ``src/``:
  - Q1 (Channel-basis spectrum & truncation): Reorders/rotates the shared 128-channel normalized pair conditioning
    ``Z [N, N, 128]`` before ``W [128, 384]`` across ``raw_channels``, ``weight_svd``, ``act_cov_svd``, and
    softmax-invariant row-centered ``rc_cov_svd``; measures ``90%/95%/99%/99.9%`` energy ranks and exact attention errors.
  - Q2 (Base quantization across r and r=128): Evaluates ``BF16``, ``INT8_g32``, ``INT4_g32``, and ``had_INT4_g32``
    on compact base ``Z'_hi [N, N, r]`` across ``r in {16, 32, 48, 64, 128}``.
  - Q3 (Selective tail-channel residuals & systems projection): Tests ``DecDEC``-style ``blk_topk``, ``head_topk``,
    and ``peak_tile_topk`` residual fetches from ``Z'_lo`` alongside an analytical ``M in {1, 5}`` cost projection.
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
import dataclasses  # noqa: E402
import functools  # noqa: E402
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
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _null_mean,
    _patched_attrs,
    _query_gpu_stats,
    _ratio_record,
    error_summary,
    per_vector_errors,
    quant_uint4_max_anchored,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import hadamard_matrix  # noqa: E402
from benchmarks.accuracy.gate60c_rhadamard_outlier_trimul_and_2stage_triattn import (  # noqa: E402
    _hadamard_signs,
    rand_block_hadamard,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.primitives import linear  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom_attn  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

GIB = float(2**30)
MIB = float(2**20)
DEFAULT_DIFF_LAYERS = (0, 3, 6, 9, 12, 15, 18, 23)
DEFAULT_EVAL_RANKS = (8, 16, 24, 32, 48, 64, 96, 128)
DEFAULT_Q2_RANKS = (16, 32, 48, 64, 128)
DEFAULT_Q3_RANKS = (16, 32, 48)
DEFAULT_QUANT_FMTS = ("bf16", "int8_g32", "int4_g32", "had_int4_g32")
DEFAULT_BLK_TOPK = (8, 16, 32)
DEFAULT_HEAD_TOPK = (0.15, 0.20, 0.30)
DEFAULT_PEAK_TILE_TOPK = (0.05, 0.10, 0.25)
BASIS_ORDER = ("raw_channels", "weight_svd", "act_cov_svd", "rc_cov_svd")
Q2_BASES = ("weight_svd", "rc_cov_svd")
PACKED_TILE_SIZE = 16


class _StopAfterDiffusion(Exception):
    """Raised cleanly after sampling the target diffusion token-transformer layers."""


@dataclasses.dataclass(frozen=True)
class ChannelBasis:
    """Invertible channel-space basis ``L = (Z_eff @ t_enc) @ w_dec`` modulo softmax row shifts."""

    name: str
    t_enc: torch.Tensor
    w_dec: torch.Tensor
    row_centered: bool
    singular_values: torch.Tensor
    energy_stats: dict[str, Any]
    identity_rel_frob_err: float


def _boltz2_probe_offload():
    """Build a validated Boltz-2 offload setting keeping trunk pair off GPU during diffusion."""
    return parse_offload("pair:diffusion+confidence", BOLTZ2_RULES, mode="recompute")


def _sampled_layer_indices(num_layers: int, target_layers: Sequence[int] = DEFAULT_DIFF_LAYERS) -> tuple[int, ...]:
    valid = sorted({i for i in target_layers if 0 <= i < num_layers})
    if not valid and num_layers > 0:
        return (0, num_layers - 1) if num_layers > 1 else (0,)
    return tuple(valid)


# ------------------------------------------------------------------ Gram & Basis Construction


def _accumulate_gram_and_stats(
    pair_act_f32: torch.Tensor,
    w_all_f32: torch.Tensor,
    *,
    row_chunk: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Accumulate ``[C, C]`` raw and row-centered Gram matrices in FP64 plus total ``L`` / ``L_rc`` energies."""
    n, n_cols, c = pair_act_f32.shape
    if n != n_cols:
        raise ValueError(f"pair_act must be square [N, N, C], got {tuple(pair_act_f32.shape)}")
    dev = w_all_f32.device
    g_raw = torch.zeros((c, c), device=dev, dtype=torch.float64)
    g_rc = torch.zeros((c, c), device=dev, dtype=torch.float64)
    denom = float(max(n * n, 1))
    for i0 in range(0, n, row_chunk):
        i1 = min(i0 + row_chunk, n)
        chunk = pair_act_f32[i0:i1].to(device=dev, dtype=torch.float64)
        flat = chunk.reshape(-1, c)
        g_raw.add_(flat.t() @ flat, alpha=1.0 / denom)
        chunk_rc = (chunk - chunk.mean(dim=1, keepdim=True)).reshape(-1, c)
        g_rc.add_(chunk_rc.t() @ chunk_rc, alpha=1.0 / denom)
        del chunk, flat, chunk_rc

    g_raw = 0.5 * (g_raw + g_raw.t())
    g_rc = 0.5 * (g_rc + g_rc.t())
    w_d = w_all_f32.double()
    e_raw_tot = float((w_d * (g_raw @ w_d)).sum().item())
    e_rc_tot = float((w_d * (g_rc @ w_d)).sum().item())
    return g_raw, g_rc, max(e_raw_tot, 1e-30), max(e_rc_tot, 1e-30)


def _cov_whiten_svd(gram: torch.Tensor, w_all_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factor ``W`` in whitened activation metric ``G = E[Z^T Z]`` via rank-safe eigendecomposition."""
    c, h_tot = w_all_d.shape
    evals, evecs = torch.linalg.eigh(gram)
    max_ev = float(evals.max().item()) if evals.numel() else 0.0
    if max_ev <= 0.0:
        eye = torch.eye(c, device=gram.device, dtype=torch.float64)
        s_vec = torch.zeros(min(c, h_tot), device=gram.device, dtype=torch.float64)
        return eye, w_all_d.clone(), s_vec

    eps = 1e-10 * max_ev
    pos = evals > eps
    inv_sqrt = torch.where(pos, torch.rsqrt(evals.clamp_min(eps)), torch.zeros_like(evals))
    sqrt_ev = torch.where(pos, torch.sqrt(evals.clamp_min(0.0)), torch.zeros_like(evals))
    g_half = (evecs * sqrt_ev.unsqueeze(0)) @ evecs.t()
    g_inv_half = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.t()

    u, s, vh = torch.linalg.svd(g_half @ w_all_d, full_matrices=True)
    s_mat = torch.zeros((c, h_tot), device=gram.device, dtype=torch.float64)
    k = min(c, h_tot)
    s_mat[:k, :k] = torch.diag(s)
    t_enc = g_inv_half @ u
    w_dec = s_mat @ vh
    return t_enc, w_dec, s


def _spectrum_stats_for_basis(
    t_enc_d: torch.Tensor,
    w_dec_d: torch.Tensor,
    *,
    g_raw: torch.Tensor,
    g_rc: torch.Tensor,
    e_raw_tot: float,
    e_rc_tot: float,
    row_centered: bool,
    num_heads: int,
    ranks: Sequence[int] = DEFAULT_EVAL_RANKS,
) -> dict[str, Any]:
    """Compute exact 384-head energy curve and per-block tail concentration from ``C x C`` Gram forms."""
    c, h_tot = w_dec_d.shape
    m_rc = t_enc_d.t() @ g_rc @ t_enc_d
    diag_rc = ((w_dec_d * (m_rc @ w_dec_d)).sum(dim=1)).clamp_min(0.0)
    # Cross terms sum zero only when M_rc is diagonal; evaluate cumulative prefix matrices directly.
    cum_rc = []
    for r in range(1, c + 1):
        wr = w_dec_d[:r]
        e_r = float((wr * (m_rc[:r, :r] @ wr)).sum().item())
        cum_rc.append(max(0.0, min(1.0, e_r / e_rc_tot)))
    cum_rc_t = torch.tensor(cum_rc, dtype=torch.float64)

    def _rank_at(frac: float) -> int:
        idx = int(torch.searchsorted(cum_rc_t, frac).item())
        return min(idx + 1, c)

    stats: dict[str, Any] = {
        "row_centered": bool(row_centered),
        "rc_r_90": _rank_at(0.90),
        "rc_r_95": _rank_at(0.95),
        "rc_r_99": _rank_at(0.99),
        "rc_r_999": _rank_at(0.999),
        "rc_cum_energy": {f"r_{r}": round(cum_rc[r - 1], 4) for r in ranks if r <= c},
        "rc_marginal_diag_top10": [round(float(v), 4) for v in (diag_rc[: min(10, c)] / e_rc_tot).tolist()],
    }

    if not row_centered:
        m_raw = t_enc_d.t() @ g_raw @ t_enc_d
        cum_raw = []
        for r in range(1, c + 1):
            wr = w_dec_d[:r]
            e_r = float((wr * (m_raw[:r, :r] @ wr)).sum().item())
            cum_raw.append(max(0.0, min(1.0, e_r / e_raw_tot)))
        cum_raw_t = torch.tensor(cum_raw, dtype=torch.float64)
        stats["raw_r_90"] = min(int(torch.searchsorted(cum_raw_t, 0.90).item()) + 1, c)
        stats["raw_r_95"] = min(int(torch.searchsorted(cum_raw_t, 0.95).item()) + 1, c)
        stats["raw_r_99"] = min(int(torch.searchsorted(cum_raw_t, 0.99).item()) + 1, c)
        stats["raw_r_999"] = min(int(torch.searchsorted(cum_raw_t, 0.999).item()) + 1, c)
        stats["raw_cum_energy"] = {f"r_{r}": round(cum_raw[r - 1], 4) for r in ranks if r <= c}

    # Tail concentration across the 24 blocks of 16 heads each for r in (16, 32, 48).
    n_blocks = max(1, h_tot // num_heads)
    tail_conc: dict[str, dict[str, float]] = {}
    for r_base in (16, 32, 48):
        if r_base >= c:
            continue
        rem = c - r_base
        m_tail = m_rc[r_base:, r_base:]
        by_k: dict[int, list[float]] = {k: [] for k in (4, 8, 16, 32) if k <= rem}
        for blk in range(n_blocks):
            cols = slice(blk * num_heads, min((blk + 1) * num_heads, h_tot))
            wb = w_dec_d[r_base:, cols]
            e_tot = float((wb * (m_tail @ wb)).sum().item())
            if e_tot <= 1e-30:
                for k in by_k:
                    by_k[k].append(1.0)
                continue
            col_scores = wb.square().sum(dim=1)
            for k in by_k:
                _, top_idx = torch.topk(col_scores, k=k)
                keep = torch.zeros(rem, device=wb.device, dtype=torch.bool)
                keep[top_idx] = True
                un_idx = torch.nonzero(~keep, as_tuple=False).squeeze(-1)
                if un_idx.numel() == 0:
                    by_k[k].append(1.0)
                else:
                    w_un = wb[un_idx]
                    e_un = float((w_un * (m_tail[un_idx][:, un_idx] @ w_un)).sum().item())
                    by_k[k].append(max(0.0, 1.0 - e_un / e_tot))
        tail_conc[f"r_{r_base}"] = {
            f"blk_top{k}_frac": round(float(statistics.fmean(vals)), 4)
            for k, vals in by_k.items()
            if vals
        }
    stats["block_tail_concentration"] = tail_conc
    return stats


def _identity_sample_error(
    pair_act_f32: torch.Tensor,
    w_all_f32: torch.Tensor,
    t_enc: torch.Tensor,
    w_dec: torch.Tensor,
    *,
    row_centered: bool,
    sample_rows: int = 16,
) -> float:
    n = pair_act_f32.shape[0]
    rows = min(sample_rows, n)
    idx = torch.linspace(0, n - 1, steps=rows).long()
    z_sub = pair_act_f32[idx].to(device=w_all_f32.device, dtype=torch.float64)
    if row_centered:
        z_eff = z_sub - z_sub.mean(dim=1, keepdim=True)
    else:
        z_eff = z_sub
    ref = z_eff @ w_all_f32.double()
    rec = (z_eff @ t_enc.double()) @ w_dec.double()
    denom = max(float(ref.norm().item()), 1e-30)
    return round(float((rec - ref).norm().item()) / denom, 8)


def compute_channel_bases(
    pair_act_f32: torch.Tensor,
    w_all_f32: torch.Tensor,
    *,
    num_heads: int = 16,
    row_chunk: int = 128,
) -> dict[str, ChannelBasis]:
    """Build ``raw_channels``, ``weight_svd``, ``act_cov_svd``, and ``rc_cov_svd`` bases."""
    c, h_tot = w_all_f32.shape
    if pair_act_f32.shape[-1] != c:
        raise ValueError(f"channel mismatch: pair_act has {pair_act_f32.shape[-1]}, W has {c}")

    dev = w_all_f32.device
    w_d = w_all_f32.double()
    g_raw, g_rc, e_raw_tot, e_rc_tot = _accumulate_gram_and_stats(pair_act_f32, w_all_f32, row_chunk=row_chunk)

    raw_specs: dict[str, tuple[torch.Tensor, torch.Tensor, bool, torch.Tensor]] = {}

    # 1. raw_channels: sort native channels descending by L2 output weight norm.
    ch_norm = w_d.norm(dim=1)
    perm = torch.argsort(ch_norm, descending=True)
    t_raw = torch.zeros((c, c), device=dev, dtype=torch.float64)
    t_raw[perm, torch.arange(c, device=dev)] = 1.0
    raw_specs["raw_channels"] = (t_raw, t_raw.t() @ w_d, False, ch_norm[perm])

    # 2. weight_svd: offline SVD on W = U Sigma V^T.
    u_w, s_w, vh_w = torch.linalg.svd(w_d, full_matrices=True)
    s_mat_w = torch.zeros((c, h_tot), device=dev, dtype=torch.float64)
    k = min(c, h_tot)
    s_mat_w[:k, :k] = torch.diag(s_w)
    raw_specs["weight_svd"] = (u_w, s_mat_w @ vh_w, False, s_w)

    # 3. act_cov_svd: SVD on whitened activation Gram G_raw^{1/2} W.
    t_ac, w_ac, s_ac = _cov_whiten_svd(g_raw, w_d)
    raw_specs["act_cov_svd"] = (t_ac, w_ac, False, s_ac)

    # 4. rc_cov_svd: SVD on whitened row-centered Gram G_rc^{1/2} W (softmax-invariant).
    t_rc, w_rc, s_rc = _cov_whiten_svd(g_rc, w_d)
    raw_specs["rc_cov_svd"] = (t_rc, w_rc, True, s_rc)

    out: dict[str, ChannelBasis] = {}
    for name in BASIS_ORDER:
        t_d, w_dec_d, rc_flag, sv = raw_specs[name]
        stats = _spectrum_stats_for_basis(
            t_d, w_dec_d,
            g_raw=g_raw, g_rc=g_rc,
            e_raw_tot=e_raw_tot, e_rc_tot=e_rc_tot,
            row_centered=rc_flag, num_heads=num_heads,
        )
        id_err = _identity_sample_error(pair_act_f32, w_all_f32, t_d, w_dec_d, row_centered=rc_flag)
        out[name] = ChannelBasis(
            name=name,
            t_enc=t_d.float(),
            w_dec=w_dec_d.float(),
            row_centered=rc_flag,
            singular_values=sv.float(),
            energy_stats=stats,
            identity_rel_frob_err=id_err,
        )
    return out


# ------------------------------------------------------------------ Channel Quantizers


def _grouped_apply_last(x: torch.Tensor, group_size: int, fn) -> torch.Tensor:
    n = x.shape[-1]
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    eff_g = min(group_size, n) if n > 0 else group_size
    pad = (-n) % eff_g
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    grp = xf.unflatten(-1, (-1, eff_g))
    mask = torch.ones_like(xf, dtype=torch.bool)
    if pad:
        mask[..., n:] = False
    dec = fn(grp, mask.unflatten(-1, (-1, eff_g)))
    return dec.flatten(-2)[..., :n].to(x.dtype)


def quant_u2_max_anchored(x: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """2-bit peak-anchored quantization (levels 0..3 with code 0 exact at group max)."""
    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        has_v = mask_g.any(dim=-1, keepdim=True)
        hi = torch.where(mask_g, grp, torch.full_like(grp, float("-inf"))).amax(dim=-1, keepdim=True)
        lo = torch.where(mask_g, grp, torch.full_like(grp, float("inf"))).amin(dim=-1, keepdim=True)
        hi = torch.where(has_v, hi, torch.zeros_like(hi))
        lo = torch.where(has_v, lo, torch.zeros_like(lo))
        step = ((hi - lo) / 3.0).clamp_min(1e-30)
        codes = torch.clamp(torch.round((hi - grp) / step), 0.0, 3.0)
        return torch.where(mask_g, hi - codes * step, grp)

    return _grouped_apply_last(x, group_size, _enc)


def quant_sym_int_grouped(x: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Symmetric signed grouped quantization along the last dimension (e.g., INT8 or INT4)."""
    qmax = float((1 << (bits - 1)) - 1)

    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        amax = torch.where(mask_g, grp.abs(), torch.zeros_like(grp)).amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0, amax / qmax, torch.ones_like(amax)).clamp_min(1e-30)
        q = torch.clamp(torch.round(grp / scale), -qmax, qmax)
        dec = torch.where(amax > 0, q * scale, torch.zeros_like(grp))
        return torch.where(mask_g, dec, grp)

    return _grouped_apply_last(x, group_size, _enc)


def quant_asym_uint_grouped(x: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Asymmetric unsigned grouped quantization along the last dimension (e.g., UINT4)."""
    qmax = float((1 << bits) - 1)

    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        has_v = mask_g.any(dim=-1, keepdim=True)
        hi = torch.where(mask_g, grp, torch.full_like(grp, float("-inf"))).amax(dim=-1, keepdim=True)
        lo = torch.where(mask_g, grp, torch.full_like(grp, float("inf"))).amin(dim=-1, keepdim=True)
        hi = torch.where(has_v, hi, torch.zeros_like(hi))
        lo = torch.where(has_v, lo, torch.zeros_like(lo))
        step = ((hi - lo) / qmax).clamp_min(1e-30)
        codes = torch.clamp(torch.round((grp - lo) / step), 0.0, qmax)
        return torch.where(mask_g, lo + codes * step, grp)

    return _grouped_apply_last(x, group_size, _enc)


def _quant_z_single_chunk(z_sub: torch.Tensor, fmt: str, *, seed: int = 1) -> torch.Tensor:
    r = z_sub.shape[-1]
    if fmt == "fp32":
        return z_sub.float()
    if fmt == "bf16":
        return z_sub.bfloat16().float()
    if fmt == "int8_g32":
        return quant_sym_int_grouped(z_sub, bits=8, group_size=min(32, r)).float()
    if fmt == "int4_g32":
        if r < 32:
            return quant_sym_int_grouped(z_sub, bits=4, group_size=r).float()
        return quant_asym_uint_grouped(z_sub, bits=4, group_size=32).float()
    if fmt == "had_int4_g32":
        block = 32
        rot = rand_block_hadamard(z_sub, block=block, seed=seed)
        q_rot = quant_asym_uint_grouped(rot, bits=4, group_size=block).float()
        h_mat = hadamard_matrix(block, q_rot.device)
        signs = _hadamard_signs(rot.shape[-1], seed, q_rot.device)
        inv = (q_rot.unflatten(-1, (-1, block)) @ h_mat).flatten(-2) * signs
        return inv[..., :r].float()
    raise ValueError(f"unsupported channel quant format: {fmt!r}")


def quant_z_channels(
    z_sub: torch.Tensor,
    fmt: str,
    *,
    seed: int = 1,
    row_chunk: int = 256,
) -> torch.Tensor:
    """Quantize ``z_sub [N, N, r]`` along channels in bounded row chunks to avoid VRAM spikes."""
    if fmt == "fp32":
        return z_sub.float()
    if fmt == "bf16":
        return z_sub.bfloat16().float()
    n = z_sub.shape[0]
    if n <= row_chunk:
        return _quant_z_single_chunk(z_sub, fmt, seed=seed)
    out = torch.empty_like(z_sub, dtype=torch.float32)
    for i0 in range(0, n, row_chunk):
        i1 = min(i0 + row_chunk, n)
        out[i0:i1] = _quant_z_single_chunk(z_sub[i0:i1], fmt, seed=seed)
    return out


# ------------------------------------------------------------------ Basis Projection & Tile Masking


def _compute_z_prime(
    pair_act_src: torch.Tensor,
    basis: ChannelBasis,
    device: torch.device,
    *,
    row_chunk: int = 256,
) -> torch.Tensor:
    """Materialize ``Z' = Z_eff @ t_enc [N, N, C]`` on ``device`` via bounded row chunks."""
    n, _, c = pair_act_src.shape
    t_enc = basis.t_enc.to(device=device, dtype=torch.float32)
    z_prime = torch.empty((n, n, c), device=device, dtype=torch.float32)
    for i0 in range(0, n, row_chunk):
        i1 = min(i0 + row_chunk, n)
        chunk = pair_act_src[i0:i1].to(device=device, dtype=torch.float32)
        if basis.row_centered:
            chunk = chunk - chunk.mean(dim=1, keepdim=True)
        z_prime[i0:i1] = chunk @ t_enc
        del chunk
    return z_prime


def _project_bias_layer(
    z_sub: torch.Tensor,
    w_sub: torch.Tensor,
    *,
    row_chunk: int = 256,
) -> torch.Tensor:
    """Project ``[N, N, k] @ [k, H] -> [H, N, N]`` in FP32 without large intermediate buffers."""
    n, n2, _ = z_sub.shape
    h = w_sub.shape[1]
    out = torch.empty((h, n, n2), device=z_sub.device, dtype=torch.float32)
    for i0 in range(0, n, row_chunk):
        i1 = min(i0 + row_chunk, n)
        prod = z_sub[i0:i1].float() @ w_sub.float()
        out[:, i0:i1, :] = prod.permute(2, 0, 1)
        del prod
    return out


def _peak_tile_mask(base_bias: torch.Tensor, frac: float, *, tile_size: int = PACKED_TILE_SIZE) -> torch.Tensor:
    """Build ``[H, N, N]`` boolean mask selecting the top-``frac`` ``tile_size x tile_size`` tiles by peak base logit."""
    h, n, _ = base_bias.shape
    pad = (-n) % tile_size
    if pad:
        padded = F.pad(base_bias.float(), (0, pad, 0, pad), value=float("-inf"))
    else:
        padded = base_bias.float()
    nt = padded.shape[1] // tile_size
    scores = padded.view(h, nt, tile_size, nt, tile_size).amax(dim=(2, 4)).reshape(h, nt * nt)
    k_tiles = max(1, min(nt * nt, int(math.ceil(float(frac) * (nt * nt)))))
    _, top_idx = torch.topk(scores, k=k_tiles, dim=1)
    tile_mask = torch.zeros((h, nt * nt), device=base_bias.device, dtype=torch.bool)
    tile_mask.scatter_(1, top_idx, True)
    full = tile_mask.view(h, nt, 1, nt, 1).expand(h, nt, tile_size, nt, tile_size).reshape(h, nt * tile_size, nt * tile_size)
    return full[:, :n, :n].contiguous()


# ------------------------------------------------------------------ Layer & Model Ablation Engine


def _aggregate_arms(
    layer_records: Sequence[dict[str, dict[str, Any]]],
    arm_keys: Sequence[str],
    meta_by_arm: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for arm in arm_keys:
        recs = [lr[arm] for lr in layer_records if arm in lr]
        if not recs:
            continue
        b_meds = [r["vs_bias_null"]["median_ratio"] for r in recs]
        b_wrsts = [r["vs_bias_null"]["worst_ratio"] for r in recs]
        a_meds = [r["vs_all_null"]["median_ratio"] for r in recs]
        a_wrsts = [r["vs_all_null"]["worst_ratio"] for r in recs]
        entry = {
            **meta_by_arm.get(arm, {}),
            "n_layers": len(recs),
            "bias_ruleB_pass": sum(1 for r in recs if r["vs_bias_null"]["pass_ruleB"]),
            "bias_rule7_pass": sum(1 for r in recs if r["vs_bias_null"]["pass_rule7"]),
            "all_ruleB_pass": sum(1 for r in recs if r["vs_all_null"]["pass_ruleB"]),
            "all_rule7_pass": sum(1 for r in recs if r["vs_all_null"]["pass_rule7"]),
            "bias_median_ratio_med": round(float(statistics.median(b_meds)), 3),
            "bias_worst_ratio_max": round(float(max(b_wrsts)), 3),
            "all_median_ratio_med": round(float(statistics.median(a_meds)), 3),
            "all_worst_ratio_max": round(float(max(a_wrsts)), 3),
        }
        summary[arm] = entry
    return summary


def evaluate_channel_basis_ablation(
    pair_act_f32: torch.Tensor,
    w_all_f32: torch.Tensor,
    layer_captures: Sequence[dict[str, Any]],
    *,
    num_heads: int = 16,
    eval_ranks: Sequence[int] = DEFAULT_EVAL_RANKS,
    q2_ranks: Sequence[int] = DEFAULT_Q2_RANKS,
    q3_ranks: Sequence[int] = DEFAULT_Q3_RANKS,
    q3_blk_topk: Sequence[int] = DEFAULT_BLK_TOPK,
    q3_head_topk: Sequence[float] = DEFAULT_HEAD_TOPK,
    q3_peak_tile_topk: Sequence[float] = DEFAULT_PEAK_TILE_TOPK,
    seed: int = 1,
) -> dict[str, Any]:
    """Run Q1/Q2/Q3 channel-basis and tail-residual ablation across captured diffusion layers."""
    if not layer_captures:
        raise ValueError("evaluate_channel_basis_ablation needs at least one captured layer")
    dev = w_all_f32.device
    c, h_tot = w_all_f32.shape
    n_v = pair_act_f32.shape[0]
    valid_ranks = tuple(r for r in eval_ranks if r <= c) or (c,)
    valid_q2_ranks = tuple(r for r in q2_ranks if r <= c) or (c,)
    valid_q3_ranks = tuple(r for r in q3_ranks if r < c)

    bases = compute_channel_bases(pair_act_f32, w_all_f32, num_heads=num_heads)
    layer_ids = [int(cap["layer"]) for cap in layer_captures]

    # Step 0: Cache exact reference outputs, 3-seed BF16-ULP nulls, and dense L baselines per layer.
    ref_cache: list[dict[str, Any]] = []
    arm_order: list[str] = ["dense_uint4_raw", "u2_max_raw"]
    meta_by_arm: dict[str, dict[str, Any]] = {
        "dense_uint4_raw": {"group": "baseline", "bits_per_bias_entry": 4.5},
        "u2_max_raw": {"group": "baseline", "bits_per_bias_entry": 3.0},
    }
    layer_arms: list[dict[str, dict[str, Any]]] = [{} for _ in layer_captures]

    for li, cap in enumerate(layer_captures):
        b_idx = int(cap["layer"])
        cols = slice(b_idx * num_heads, (b_idx + 1) * num_heads)
        q_sub = cap["q"].to(device=dev, dtype=torch.float32)
        k_sub = cap["k"].to(device=dev, dtype=torch.float32)
        v_sub = cap["v"].to(device=dev, dtype=torch.float32)
        hd = q_sub.shape[1] * q_sub.shape[3]
        valid_vec = torch.ones((1, n_v), device=dev, dtype=torch.bool)

        # Compute exact bias_ref directly from row-chunked pair_act @ W_b.
        w_b = w_all_f32[:, cols]
        bias_ref = torch.empty((num_heads, n_v, n_v), device=dev, dtype=torch.float32)
        for i0 in range(0, n_v, 256):
            i1 = min(i0 + 256, n_v)
            bias_ref[:, i0:i1, :] = (pair_act_f32[i0:i1].to(device=dev, dtype=torch.float32) @ w_b).permute(2, 0, 1)

        ref_attn = _fp32_attn(q_sub, k_sub, v_sub, bias_ref, None, mask_mode="additive")
        ref_vec = ref_attn.permute(0, 2, 1, 3).reshape(1, n_v, hd)
        del ref_attn

        bias_nulls = []
        all_nulls = []
        for s_off in range(3):
            g_b = torch.Generator(device=dev).manual_seed(seed + b_idx * 10 + s_off * 100)
            nb = _fp32_attn(q_sub, k_sub, v_sub, _bf16_ulp_noise(bias_ref, g_b), None, mask_mode="additive")
            bias_nulls.append(error_summary(per_vector_errors(nb.permute(0, 2, 1, 3).reshape(1, n_v, hd), ref_vec, valid_vec)))
            g_q = torch.Generator(device=dev).manual_seed(seed + b_idx * 10 + s_off * 100 + 1)
            g_k = torch.Generator(device=dev).manual_seed(seed + b_idx * 10 + s_off * 100 + 2)
            g_v = torch.Generator(device=dev).manual_seed(seed + b_idx * 10 + s_off * 100 + 3)
            g_b2 = torch.Generator(device=dev).manual_seed(seed + b_idx * 10 + s_off * 100 + 4)
            na = _fp32_attn(
                _bf16_ulp_noise(q_sub, g_q), _bf16_ulp_noise(k_sub, g_k), _bf16_ulp_noise(v_sub, g_v),
                _bf16_ulp_noise(bias_ref, g_b2), None, mask_mode="additive",
            )
            all_nulls.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(1, n_v, hd), ref_vec, valid_vec)))
            del nb, na

        null_bias = _null_mean(bias_nulls)
        null_all = _null_mean(all_nulls)

        def _score_bias(bias_approx: torch.Tensor, *, q=q_sub, k=k_sub, v=v_sub, rv=ref_vec, vv=valid_vec,
                        nb=null_bias, na=null_all, h_dim=hd) -> dict[str, Any]:
            out_a = _fp32_attn(q, k, v, bias_approx, None, mask_mode="additive")
            err = per_vector_errors(out_a.permute(0, 2, 1, 3).reshape(1, n_v, h_dim), rv, vv)
            rec = {"vs_bias_null": _ratio_record(err, nb), "vs_all_null": _ratio_record(err, na)}
            del out_a, err
            return rec

        layer_arms[li]["dense_uint4_raw"] = _score_bias(quant_uint4_max_anchored(bias_ref, 32).float())
        layer_arms[li]["u2_max_raw"] = _score_bias(quant_u2_max_anchored(bias_ref, 32).float())
        del bias_ref
        ref_cache.append({
            "layer": b_idx, "cols": cols,
            "q": q_sub, "k": k_sub, "v": v_sub,
            "ref_vec": ref_vec, "valid_vec": valid_vec,
            "null_bias": null_bias, "null_all": null_all,
            "hd": hd,
        })

    def _eval_cached_layer(rc: dict[str, Any], bias_approx: torch.Tensor) -> dict[str, Any]:
        out_a = _fp32_attn(rc["q"], rc["k"], rc["v"], bias_approx, None, mask_mode="additive")
        err = per_vector_errors(out_a.permute(0, 2, 1, 3).reshape(1, n_v, rc["hd"]), rc["ref_vec"], rc["valid_vec"])
        rec = {
            "vs_bias_null": _ratio_record(err, rc["null_bias"]),
            "vs_all_null": _ratio_record(err, rc["null_all"]),
        }
        del out_a, err
        return rec

    # Loop outer over bases so Z' [N, N, C] only exists for ONE basis at a time on GPU.
    for b_name in BASIS_ORDER:
        basis = bases[b_name]
        z_prime = _compute_z_prime(pair_act_f32, basis, dev)

        # Q1: Exact FP32 channel truncation across all bases.
        for r in valid_ranks:
            arm_key = f"q1__{b_name}__r{r}__fp32"
            if arm_key not in meta_by_arm:
                arm_order.append(arm_key)
                meta_by_arm[arm_key] = {"group": "q1_trunc", "basis": b_name, "rank": int(r), "base_fmt": "fp32"}
            w_sub = basis.w_dec[:r]
            z_sub = z_prime[:, :, :r]
            for li, rc in enumerate(ref_cache):
                bias_b = _project_bias_layer(z_sub, w_sub[:, rc["cols"]])
                layer_arms[li][arm_key] = _eval_cached_layer(rc, bias_b)
                del bias_b

        if b_name in Q2_BASES:
            # Precompute quantized tail Z'_lo once for Q3 arms needing tail channels.
            q3_lo_cache: dict[int, torch.Tensor] = {}
            for r in valid_q3_ranks:
                q3_lo_cache[r] = quant_z_channels(z_prime[:, :, r:], "int4_g32", seed=seed + 300 + r)

            for r in valid_q2_ranks:
                for fmt in DEFAULT_QUANT_FMTS:
                    arm_key = f"q2__{b_name}__r{r}__{fmt}"
                    if arm_key not in meta_by_arm:
                        arm_order.append(arm_key)
                        meta_by_arm[arm_key] = {"group": "q2_quant", "basis": b_name, "rank": int(r), "base_fmt": fmt}
                    z_hi_q = quant_z_channels(z_prime[:, :, :r], fmt, seed=seed + r)
                    w_hi = basis.w_dec[:r]

                    run_q3 = r in valid_q3_ranks and fmt in ("int8_g32", "int4_g32")
                    # Precompute head_topk global head masks once per (b_name, r).
                    head_masks_by_frac: dict[float, torch.Tensor] = {}
                    if run_q3:
                        w_tail = basis.w_dec[r:]
                        h_scores = w_tail.norm(dim=0)
                        for frac in q3_head_topk:
                            k_h = max(1, min(h_tot, int(math.ceil(float(frac) * h_tot))))
                            _, top_h = torch.topk(h_scores, k=k_h)
                            hmask = torch.zeros(h_tot, device=dev, dtype=torch.bool)
                            hmask[top_h] = True
                            head_masks_by_frac[float(frac)] = hmask

                    for li, rc in enumerate(ref_cache):
                        cols = rc["cols"]
                        base_bias = _project_bias_layer(z_hi_q, w_hi[:, cols])
                        base_rec = _eval_cached_layer(rc, base_bias)
                        layer_arms[li][arm_key] = base_rec

                        if not run_q3:
                            del base_bias
                            continue

                        z_lo_q = q3_lo_cache[r]
                        w_tail_b = basis.w_dec[r:, cols]

                        # 3a. blk_topk: static per-block top k_tail channels by ||W'[r:, b]||_2.
                        w_tail_scores = w_tail_b.norm(dim=1)
                        rem = c - r
                        for k_t in q3_blk_topk:
                            k_eff = min(int(k_t), rem)
                            arm_t = f"q3__{b_name}__r{r}__{fmt}__blk_topk_{k_t}"
                            if arm_t not in meta_by_arm:
                                arm_order.append(arm_t)
                                meta_by_arm[arm_t] = {
                                    "group": "q3_blk_topk", "basis": b_name, "rank": int(r),
                                    "base_fmt": fmt, "k_tail": int(k_t), "k_tail_eff": int(k_eff),
                                }
                            _, sel = torch.topk(w_tail_scores, k=k_eff)
                            delta = _project_bias_layer(z_lo_q[:, :, sel], w_tail_b[sel])
                            layer_arms[li][arm_t] = _eval_cached_layer(rc, base_bias + delta)
                            del delta

                        # Compute full quantized tail bias once for head_topk + peak_tile_topk in this layer.
                        full_tail_bias = _project_bias_layer(z_lo_q, w_tail_b)

                        # 3b. head_topk: top-frac global heads get full quantized tail channels.
                        for frac in q3_head_topk:
                            f_val = float(frac)
                            arm_h = f"q3__{b_name}__r{r}__{fmt}__head_topk_{int(round(f_val * 100))}"
                            if arm_h not in meta_by_arm:
                                arm_order.append(arm_h)
                                meta_by_arm[arm_h] = {
                                    "group": "q3_head_topk", "basis": b_name, "rank": int(r),
                                    "base_fmt": fmt, "head_frac": f_val,
                                }
                            hm_b = head_masks_by_frac[f_val][cols]
                            if not bool(hm_b.any()):
                                layer_arms[li][arm_h] = base_rec
                            else:
                                masked = base_bias.clone()
                                masked[hm_b] = masked[hm_b] + full_tail_bias[hm_b]
                                layer_arms[li][arm_h] = _eval_cached_layer(rc, masked)
                                del masked

                        # 3c. peak_tile_topk: top-frac 16x16 tiles by peak base logit get quantized tail channels.
                        for frac in q3_peak_tile_topk:
                            f_val = float(frac)
                            arm_p = f"q3__{b_name}__r{r}__{fmt}__peak_tile_{int(round(f_val * 100))}"
                            if arm_p not in meta_by_arm:
                                arm_order.append(arm_p)
                                meta_by_arm[arm_p] = {
                                    "group": "q3_peak_tile_topk", "basis": b_name, "rank": int(r),
                                    "base_fmt": fmt, "tile_frac": f_val,
                                }
                            tmask = _peak_tile_mask(base_bias, f_val, tile_size=PACKED_TILE_SIZE)
                            cand = base_bias + torch.where(tmask, full_tail_bias, torch.zeros_like(full_tail_bias))
                            layer_arms[li][arm_p] = _eval_cached_layer(rc, cand)
                            del tmask, cand

                        del full_tail_bias, base_bias
                    del z_hi_q
            q3_lo_cache.clear()
        del z_prime

    ref_cache.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    bases_summary = {
        name: {
            "row_centered": bases[name].row_centered,
            "identity_rel_frob_err": bases[name].identity_rel_frob_err,
            "singular_values_top16": [round(float(v), 5) for v in bases[name].singular_values[:16].tolist()],
            **bases[name].energy_stats,
        }
        for name in BASIS_ORDER
    }

    arms_summary = _aggregate_arms(layer_arms, arm_order, meta_by_arm)
    return {
        "tokens": int(n_v),
        "channels": int(c),
        "total_heads": int(h_tot),
        "heads_per_block": int(num_heads),
        "sampled_layers": layer_ids,
        "bases": bases_summary,
        "arms_summary": arms_summary,
        "per_layer_arms": [{"layer": lid, "arms": lr} for lid, lr in zip(layer_ids, layer_arms, strict=True)],
    }


# ------------------------------------------------------------------ Analytical Systems Cost Model


def build_cost_projection(
    *,
    num_blocks: int = 24,
    heads_per_block: int = 16,
    head_dim: int = 48,
    channels: int = 128,
    super_block_size: int = 4,
) -> dict[str, Any]:
    """Compare GPU VRAM, HBM reads/block, Z'@W' FLOP ratio vs QK^T, and PCIe tile slab across N and M."""
    h_tot = num_blocks * heads_per_block
    lengths = (2048, 4096, 8192, 10000, 16384)
    batch_sizes = (1, 5)
    # ResFold packed bias bytes/entry: int4=4.5 bits/entry (0.5625 B), u2max=3.0 bits/entry (0.375 B).
    bpe_bf16 = 2.0
    bpe_int4_sym = 4.5 / 8.0
    bpe_uint4_asym = 5.0 / 8.0
    bpe_u2max = 3.0 / 8.0

    rows: list[dict[str, Any]] = []
    for n in lengths:
        n2 = float(n * n)
        for m in batch_sizes:
            qk_flops_per_pair_blk = float(m * 2 * heads_per_block * head_dim)
            l_bf16_vram = (n2 * h_tot * bpe_bf16) / GIB
            l_int4_vram = (n2 * h_tot * bpe_int4_sym) / GIB
            l_u2_vram = (n2 * h_tot * bpe_u2max) / GIB

            # 16x16 dense host residual size per step if unpruned (or amortized reference unit)
            l_lo_tile_kib = (256.0 * h_tot * bpe_int4_sym) / 1024.0

            base_entries = [
                {
                    "format": "bf16_L_384",
                    "gpu_vram_gib": round(l_bf16_vram, 3),
                    "hbm_read_b_per_pair_blk_per_sample": round(heads_per_block * bpe_bf16 / m, 3),
                    "extra_proj_qk_flop_ratio": 0.0,
                    "host_slab_gib": 0.0,
                    "pcie_tile_kib_all_blocks": 0.0,
                },
                {
                    "format": "int4_L_384",
                    "gpu_vram_gib": round(l_int4_vram, 3),
                    "hbm_read_b_per_pair_blk_per_sample": round(heads_per_block * bpe_int4_sym / m, 3),
                    "extra_proj_qk_flop_ratio": 0.0,
                    "host_slab_gib": 0.0,
                    "pcie_tile_kib_all_blocks": 0.0,
                },
                {
                    "format": "u2max_L_384_plus_3d_int4",
                    "gpu_vram_gib": round(l_u2_vram, 3),
                    "hbm_read_b_per_pair_blk_per_sample": round(heads_per_block * bpe_u2max / m, 3),
                    "extra_proj_qk_flop_ratio": 0.0,
                    "host_slab_gib": round(l_int4_vram, 3),
                    "pcie_tile_kib_all_blocks": round(l_lo_tile_kib, 2),
                },
            ]

            for r in (16, 32, 48, 64, 128):
                tail = max(0, channels - r)
                bpe_z_i8 = (8.0 + 16.0 / min(32, r)) / 8.0
                bpe_z_i4 = bpe_int4_sym if r < 32 else bpe_uint4_asym
                proj_flops_per_pair_blk = float(2 * r * heads_per_block)
                flop_ratio = proj_flops_per_pair_blk / qk_flops_per_pair_blk
                tail_tile_kib = (256.0 * tail * bpe_uint4_asym) / 1024.0
                host_tail_gib = (n2 * tail * bpe_uint4_asym) / GIB

                for tag, bpe_z in (("int8_g32", bpe_z_i8), ("int4_g32", bpe_z_i4)):
                    pair_bytes = float(r) * bpe_z
                    base_entries.append({
                        "format": f"chan_z_{tag}_r{r}",
                        "rank": r,
                        "gpu_vram_gib": round((n2 * pair_bytes) / GIB, 3),
                        "vram_vs_u2max_L": round(l_u2_vram / max((n2 * pair_bytes) / GIB, 1e-12), 2),
                        "hbm_read_b_per_pair_blk_per_sample": round(pair_bytes / m, 3),
                        "hbm_read_b_superblk4_per_sample": round(pair_bytes / (super_block_size * m), 3),
                        "extra_proj_qk_flop_ratio": round(flop_ratio, 4),
                        "host_slab_gib": round(host_tail_gib, 3),
                        "pcie_tile_kib_all_blocks": round(tail_tile_kib, 2),
                    })

            rows.append({"tokens": n, "samples_M": m, "formats": base_entries})

    return {
        "assumptions": {
            "num_blocks": num_blocks,
            "heads_per_block": heads_per_block,
            "head_dim": head_dim,
            "channels": channels,
            "super_block_size": super_block_size,
            "u2max_bpe": bpe_u2max,
            "sym_int4_bpe": bpe_int4_sym,
            "asym_uint4_bpe": bpe_uint4_asym,
        },
        "entries": rows,
    }


# ------------------------------------------------------------------ Model Capture & Driver


def _capture_af3_diffusion(
    params,
    config,
    batch: dict[str, Any],
    *,
    backend: str,
    device: torch.device,
    seed: int,
    target_layers: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]], float, int]:
    """Run trunk once and capture ``pair_act``, ``W_all``, and sampled ``Q,K,V`` from AF3 diffusion."""
    valid_mask = batch["seq_mask"] > 0.5
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    sampled = _sampled_layer_indices(24, target_layers)
    last_layer = max(sampled)

    captured: dict[str, Any] = {
        "pair_act_cpu": None,
        "w_all_cpu": None,
        "layers": [],
        "block_idx": 0,
        "identity_err": None,
    }
    orig_dt = af3_diffusion.diffusion_transformer
    orig_sa = af3_diffusion.self_attention

    def wrapped_dt(p, act, mask, single_cond, pair_cond, *, num_blocks: int = 24,
                   super_block_size: int = 4, num_head: int = 16, num_intermediate_factor: int = 2,
                   pair_logits=None, pair_act=None, attention_backend: str | None = None,
                   token_bias_projection: str | None = None, query_band_rows: int | None = None,
                   pair_logit_blocks=None, packed_logit_blocks=None):
        if captured["pair_act_cpu"] is None:
            pa = pair_act
            if pa is None and pair_cond is not None and pair_logits is None:
                pa = af3_diffusion.transformer_pair_act(p, pair_cond)
            if pa is None:
                raise RuntimeError("Gate 63 AF3 capture expected non-None pair_act in diffusion_transformer")
            c_dim = pa.shape[-1]
            pa_v = pa[valid_idx][:, valid_idx].float().cpu().contiguous()
            w_parts = [
                af3_diffusion.super_block_weights(p, sb, super_block_size=super_block_size, num_head=num_head)
                .reshape(c_dim, -1)
                .float()
                for sb in range(num_blocks // super_block_size)
            ]
            captured["pair_act_cpu"] = pa_v
            captured["w_all_cpu"] = torch.cat(w_parts, dim=-1).cpu().contiguous()
        return orig_dt(
            p, act, mask, single_cond, pair_cond,
            num_blocks=num_blocks, super_block_size=super_block_size, num_head=num_head,
            num_intermediate_factor=num_intermediate_factor, pair_logits=pair_logits, pair_act=pair_act,
            attention_backend=attention_backend, token_bias_projection=token_bias_projection,
            query_band_rows=query_band_rows, pair_logit_blocks=pair_logit_blocks,
            packed_logit_blocks=packed_logit_blocks,
        )

    def wrapped_sa(p, x, mask, pair_logits=None, *, num_head: int, single_cond=None,
                   name: str = "", key_dim=None, value_dim=None, attention_backend=None,
                   bias_rows=None, query_band_rows=None):
        if pair_logits is not None and pair_logits.ndim == 3 and pair_logits.shape[1] == mask.shape[-1]:
            b_idx = captured["block_idx"]
            if b_idx in sampled:
                x_n = af3_blocks.adaptive_layernorm(p, x, single_cond, name=name)
                q = linear(x_n, p.get(f"{name}q_projection", "weights"), p.get(f"{name}q_projection", "bias")).float()
                k = linear(x_n, p.get(f"{name}k_projection", "weights")).float()
                v = linear(x_n, p.get(f"{name}v_projection", "weights")).float()
                if q.ndim == 4:
                    q, k, v = q[0], k[0], v[0]
                q_sub = q[valid_idx].permute(1, 0, 2).unsqueeze(0).cpu().contiguous()
                k_sub = k[valid_idx].permute(1, 0, 2).unsqueeze(0).cpu().contiguous()
                v_sub = v[valid_idx].permute(1, 0, 2).unsqueeze(0).cpu().contiguous()
                if captured["identity_err"] is None:
                    cols = slice(b_idx * num_head, (b_idx + 1) * num_head)
                    pa_dev = captured["pair_act_cpu"].to(device)
                    w_b_dev = captured["w_all_cpu"][:, cols].to(device)
                    exp_b = (pa_dev @ w_b_dev).permute(2, 0, 1)
                    obs_b = pair_logits[:, valid_idx][:, :, valid_idx].float()
                    err_val = float((exp_b - obs_b).abs().max().item())
                    captured["identity_err"] = err_val
                    del pa_dev, w_b_dev, exp_b, obs_b
                    if err_val >= 1e-2:
                        raise RuntimeError(f"AF3 Level-1 pair_act@W vs pair_logits mismatch: max_abs={err_val}")
                del x_n, q, k, v
                captured["layers"].append({"layer": int(b_idx), "q": q_sub, "k": k_sub, "v": v_sub})
            captured["block_idx"] += 1
            if b_idx >= last_layer:
                raise _StopAfterDiffusion()
        return orig_sa(
            p, x, mask, pair_logits=pair_logits, num_head=num_head, single_cond=single_cond,
            name=name, key_dim=key_dim, value_dim=value_dim, attention_backend=attention_backend,
            bias_rows=bias_rows, query_band_rows=query_band_rows,
        )

    patches = [
        (af3_diffusion, "diffusion_transformer", wrapped_dt),
        (af3_diffusion, "self_attention", wrapped_sa),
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
        del model, gathers

    if captured["pair_act_cpu"] is None or captured["w_all_cpu"] is None:
        raise RuntimeError("Gate 63 AF3 capture failed to capture pair_act or W_all")
    return (
        captured["pair_act_cpu"],
        captured["w_all_cpu"].to(device),
        captured["layers"],
        round(float(captured["identity_err"] or 0.0), 6),
        n_v,
    )


def _capture_boltz2_diffusion(
    params,
    config,
    batch: dict[str, Any],
    *,
    backend: str,
    device: torch.device,
    seed: int,
    target_layers: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]], float, int]:
    """Run trunk once and capture ``pair_norm``, ``fold.projection``, and sampled ``Q,K,V`` from Boltz-2."""
    mask_1d = batch["token_pad_mask"][0].to(device=device) > 0.5
    valid_idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    sampled = _sampled_layer_indices(24, target_layers)
    last_layer = max(sampled)

    captured: dict[str, Any] = {
        "pair_act_cpu": None,
        "w_all_cpu": None,
        "layers": [],
        "block_idx": 0,
        "identity_err": None,
    }
    orig_dc = boltz2_dm.diffusion_conditioning
    orig_layer = boltz2_dm.diffusion_transformer_layer

    @functools.wraps(orig_dc)
    def wrapped_dc(*args, **kwargs):
        cond = orig_dc(*args, **kwargs)
        if captured["pair_act_cpu"] is None:
            if cond.pair_norm is None:
                raise RuntimeError("Gate 63 Boltz-2 capture requires mode='recompute' so cond.pair_norm is kept")
            captured["pair_act_cpu"] = cond.pair_norm[0, valid_idx][:, valid_idx].float().cpu().contiguous()
            captured["w_all_cpu"] = cond.fold.projection.float().cpu().contiguous()
        return cond

    def wrapped_layer(p, a, s, bias, mask, *, num_heads: int, to_keys=None,
                      multiplicity: int = 1, attention_backend: str = "torch"):
        b_idx = captured["block_idx"]
        if b_idx in sampled:
            b_in = boltz2_atom_attn.adaln(p.child("adaln"), a, s)
            pa = p.child("pair_bias_attn")
            head_dim = b_in.shape[-1] // num_heads
            q = boltz2_atom_attn._linear(pa, "proj_q", b_in, bias=True).view(-1, num_heads, head_dim).float()
            k = boltz2_atom_attn._linear(pa, "proj_k", b_in).view(-1, num_heads, head_dim).float()
            v = boltz2_atom_attn._linear(pa, "proj_v", b_in).view(-1, num_heads, head_dim).float()
            q_sub = q[valid_idx].permute(1, 0, 2).unsqueeze(0).cpu().contiguous()
            k_sub = k[valid_idx].permute(1, 0, 2).unsqueeze(0).cpu().contiguous()
            v_sub = v[valid_idx].permute(1, 0, 2).unsqueeze(0).cpu().contiguous()
            if captured["identity_err"] is None:
                cols = slice(b_idx * num_heads, (b_idx + 1) * num_heads)
                pa_dev = captured["pair_act_cpu"].to(device)
                w_b_dev = captured["w_all_cpu"][:, cols].to(device)
                exp_b = (pa_dev @ w_b_dev).permute(2, 0, 1)
                obs_b = bias[0].permute(2, 0, 1)[:, valid_idx][:, :, valid_idx].float()
                err_val = float((exp_b - obs_b).abs().max().item())
                captured["identity_err"] = err_val
                del pa_dev, w_b_dev, exp_b, obs_b
                if err_val >= 1e-2:
                    raise RuntimeError(f"Boltz-2 Level-1 pair_norm@W vs layer bias mismatch: max_abs={err_val}")
            del b_in, q, k, v
            captured["layers"].append({"layer": int(b_idx), "q": q_sub, "k": k_sub, "v": v_sub})
        captured["block_idx"] += 1
        if b_idx >= last_layer:
            raise _StopAfterDiffusion()
        return orig_layer(
            p, a, s, bias, mask, num_heads=num_heads, to_keys=to_keys,
            multiplicity=multiplicity, attention_backend=attention_backend,
        )

    patches = [
        (boltz2_dm, "diffusion_conditioning", wrapped_dc),
        (boltz2_dm, "diffusion_transformer_layer", wrapped_layer),
    ]
    b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
    draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(seed + 1))
    with _patched_attrs(patches), contextlib.suppress(_StopAfterDiffusion):
        boltz2_model.fold(
            params, batch, recycling_steps=0, sampling_steps=2, samples=1,
            msa_indices=None, draws=draws, mode="recompute", precision=b2_prec, config=config,
            offload=_boltz2_probe_offload(),
        )

    if captured["pair_act_cpu"] is None or captured["w_all_cpu"] is None:
        raise RuntimeError("Gate 63 Boltz-2 capture failed to capture pair_norm or fold.projection")
    return (
        captured["pair_act_cpu"],
        captured["w_all_cpu"].to(device),
        captured["layers"],
        round(float(captured["identity_err"] or 0.0), 6),
        n_v,
    )


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int = 1,
    target_layers: Sequence[int] = DEFAULT_DIFF_LAYERS,
) -> dict[str, Any]:
    """Capture diffusion ``(pair_act, W_all, Q, K, V)`` for ``model_name`` and run Gate 63 ablation."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got {model_name!r}")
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

    cap_fn = _capture_af3_diffusion if model_name == "af3" else _capture_boltz2_diffusion
    pair_act_cpu, w_all_dev, layers, id_err, n_v = cap_fn(
        params, config, batch, backend=backend, device=device, seed=seed, target_layers=target_layers,
    )
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ablation = evaluate_channel_basis_ablation(pair_act_cpu, w_all_dev, layers, seed=seed)
    del pair_act_cpu, w_all_dev, layers
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    gpu_stats = _query_gpu_stats(device)
    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "valid_tokens": int(n_v),
        "level1_pair_act_w_max_abs_err": id_err,
        "elapsed_s": elapsed_s,
        **gpu_stats,
        "cost_projection": build_cost_projection(),
        **ablation,
    }


def _run_dry_synthetic(seed: int = 1) -> dict[str, Any]:
    """Synthetic CPU self-check exercising the complete Gate 63 pipeline and JSON schema."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, c, h, d, n_blocks = 32, 32, 8, 16, 4
    h_tot = n_blocks * h
    z_lat = torch.randn((n, n, 6), generator=gen, dtype=torch.float32)
    a_lat = torch.randn((6, c), generator=gen, dtype=torch.float32)
    z_act = z_lat @ a_lat + 0.05 * torch.randn((n, n, c), generator=gen, dtype=torch.float32)
    # Add row-wise bias to confirm rc_cov_svd removes shift-invariant energy.
    z_act = z_act + torch.randn((n, 1, c), generator=gen, dtype=torch.float32) * 3.0
    w_lat = torch.randn((6, h_tot), generator=gen, dtype=torch.float32)
    w_all = a_lat.t() @ w_lat + 0.02 * torch.randn((c, h_tot), generator=gen, dtype=torch.float32)

    layers = [
        {
            "layer": b,
            "q": torch.randn((1, h, n, d), generator=gen, dtype=torch.float32),
            "k": torch.randn((1, h, n, d), generator=gen, dtype=torch.float32),
            "v": torch.randn((1, h, n, d), generator=gen, dtype=torch.float32),
        }
        for b in range(n_blocks)
    ]
    res = evaluate_channel_basis_ablation(
        z_act, w_all, layers, num_heads=h,
        eval_ranks=(4, 8, 16, 32), q2_ranks=(8, 16, 32), q3_ranks=(8, 16),
        q3_blk_topk=(4, 8), q3_head_topk=(0.25,), q3_peak_tile_topk=(0.125,), seed=seed,
    )
    return {
        "model": "synthetic_dry",
        "case": "synthetic_32x32",
        "tokens": n,
        "valid_tokens": n,
        "level1_pair_act_w_max_abs_err": 0.0,
        "elapsed_s": 0.0,
        "cost_projection": build_cost_projection(num_blocks=n_blocks, heads_per_block=h, head_dim=d, channels=c),
        **res,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="af3,boltz2")
    ap.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    ap.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=Path("autoresearch/gate63_2k_30gd"))
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry", action="store_true", help="Run synthetic CPU schema smoke test.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry:
        payload = {
            "gate": 63,
            "mode": "dry",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "torch": torch.__version__,
            "models": {"synthetic_dry": _run_dry_synthetic(seed=args.seed)},
        }
    else:
        models = tuple(m.strip() for m in args.models.split(",") if m.strip())
        for m in models:
            if m not in SUPPORTED_MODELS:
                raise ValueError(f"unsupported model {m!r}, expected subset of {SUPPORTED_MODELS}")
        dev = torch.device(args.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"--device {args.device!r} requested, but CUDA is not available")
        results = {}
        for m in models:
            results[m] = run_model_probe(
                m, case_dir=args.case_dir, backend=args.backend, device=dev,
                weights_path=args.weights, seed=args.seed,
            )
        payload = {
            "gate": 63,
            "mode": "probe",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "torch": torch.__version__,
            "models": results,
        }

    out_path = args.out_dir / "gate63_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
