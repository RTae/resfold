"""Gate 64 Level-1/Level-2 probe: 1D row/col peeling, softmax-window clipping, and 2D 16x16 tile transforms.

Evaluates on real ``TriAttn`` trunk calls and ``Diffusion`` token-transformer layers of AlphaFold 3 and Boltz-2
without editing ``src/``:
  - Q1 (1D structure inside ``B[h, i, j]``): Measures Frobenius energy in row/column offsets ``r_i + c_j``, softmax-
    relevant column fraction ``||c_j||^2 / ||B - r_i||^2``, negative tail fractions ``< -Delta``, and 2D 16x16 energy
    packing of ``B_pure2d = B - r_i - c_j``.
  - Q2 (Softmax-invariant 1D peeling at 2, 3, and 4 bits): Keeps ``c_j`` in FP32 (``O(H x N)``) and quantizes
    ``B_pure2d`` under ``mean``, ``median``, and ``mid`` peeling across ``uint{4,3,2}_g32``.
  - Q3 (Softmax-window clipping): Evaluates ``clip_d{12,16,20}`` on ``B - row_max`` at 2/3/4 bits, plus ``col_mean``
    peeling on clipped shifted logits.
  - Q4 (2D spatial ``16 x 16`` tile transforms): Evaluates orthonormal 2D DCT-II, 4-level Haar, and centered Hadamard
    transforms on ``B_pure2d`` under ``lowfreq_{4x4,8x8,12x12}``, ``topk_25pct``, ``u4_max_g32``, and ``tile16_mean_u3``.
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
    _sampled_blocks,
    error_summary,
    per_vector_errors,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import hadamard_matrix  # noqa: E402
from benchmarks.accuracy.gate62_low_rank_bias_probe import (  # noqa: E402
    BOLTZ2_PROBE_SAMPLING_STEPS,
    _boltz2_probe_offload,
)
from benchmarks.accuracy.gate63_channel_basis_bias_probe import (  # noqa: E402
    _grouped_apply_last,
    _sampled_layer_indices,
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
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

DEFAULT_TRIATTN_ROWS = 32
DEFAULT_DIFF_LAYERS = (0, 3, 6, 9, 12, 15, 18, 23)
TILE_SIZE = 16
PEEL_MODES = ("mean", "median", "mid")
CLIP_DELTAS = (12, 16, 20)


class _StopProbe(Exception):
    """Raised cleanly once all target diffusion layers are captured."""


# ------------------------------------------------------------------ Core 1D / 2D Operators


def quant_uint_max_anchored(x: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Peak-anchored uniform unsigned grouped quantization with exact max code along keys."""
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    qmax = float((1 << bits) - 1)

    def _enc(grp: torch.Tensor, mask_g: torch.Tensor) -> torch.Tensor:
        has_v = mask_g.any(dim=-1, keepdim=True)
        hi = torch.where(mask_g, grp, torch.full_like(grp, float("-inf"))).amax(dim=-1, keepdim=True)
        lo = torch.where(mask_g, grp, torch.full_like(grp, float("inf"))).amin(dim=-1, keepdim=True)
        hi = torch.where(has_v, hi, torch.zeros_like(hi))
        lo = torch.where(has_v, lo, torch.zeros_like(lo))
        step = ((hi - lo) / qmax).clamp_min(1e-30)
        codes = torch.clamp(torch.round((hi - grp) / step), 0.0, qmax)
        return torch.where(mask_g, hi - codes * step, grp)

    return _grouped_apply_last(x, group_size, _enc)


def _reduce_1d(x: torch.Tensor, dim: int, mode: str) -> torch.Tensor:
    if mode == "mean":
        return x.mean(dim=dim, keepdim=True)
    if mode == "median":
        return x.median(dim=dim, keepdim=True).values
    if mode == "mid":
        return 0.5 * (x.amax(dim=dim, keepdim=True) + x.amin(dim=dim, keepdim=True))
    raise ValueError(f"unsupported peel mode {mode!r}; expected one of {PEEL_MODES}")


def peel_1d_row_col(bias_f32: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Peel row offset ``r_i`` and column offset ``c_j`` from ``[H, N, N]``; return ``(c_j, B_pure2d)``."""
    r_i = _reduce_1d(bias_f32, -1, mode)
    b1 = bias_f32 - r_i
    c_j = _reduce_1d(b1, -2, mode)
    b_pure2d = b1 - c_j
    return c_j, b_pure2d


def peel_tile_mean(x: torch.Tensor, tile_size: int = TILE_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract valid-entry mean per ``tile_size x tile_size`` block; return ``(tile_means [H, nt, nt], res)``."""
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    h, n, m = x.shape
    if n != m:
        raise ValueError(f"expected square [H, N, N] tensor, got {tuple(x.shape)}")
    pad = (-n) % tile_size
    xf = x.float()
    if pad:
        xf_pad = F.pad(xf, (0, pad, 0, pad))
        valid = torch.zeros((1, n + pad, n + pad), device=x.device, dtype=torch.float32)
        valid[:, :n, :n] = 1.0
    else:
        xf_pad = xf
        valid = torch.ones((1, n, n), device=x.device, dtype=torch.float32)
    nt = xf_pad.shape[-1] // tile_size
    x_tiles = xf_pad.view(h, nt, tile_size, nt, tile_size)
    v_tiles = valid.view(1, nt, tile_size, nt, tile_size)
    counts = v_tiles.sum(dim=(2, 4), keepdim=True).clamp_min(1.0)
    t_means = (x_tiles * v_tiles).sum(dim=(2, 4), keepdim=True) / counts
    res = (x_tiles - t_means).view(h, nt * tile_size, nt * tile_size)[:, :n, :n].to(x.dtype)
    return t_means.view(h, nt, nt), res


def expand_tile_means(tile_means: torch.Tensor, n: int, tile_size: int = TILE_SIZE) -> torch.Tensor:
    """Broadcast ``[H, nt, nt]`` tile means back to ``[H, N, N]``."""
    return tile_means.repeat_interleave(tile_size, dim=1).repeat_interleave(tile_size, dim=2)[:, :n, :n].contiguous()


def dct_matrix(block: int = TILE_SIZE, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal 1D DCT-II transform matrix of shape ``[block, block]`` (``M @ M.T == I``)."""
    k = torch.arange(block, device=device, dtype=torch.float64)[:, None]
    n = torch.arange(block, device=device, dtype=torch.float64)[None, :]
    scale = torch.full((block, 1), math.sqrt(2.0 / block), device=device, dtype=torch.float64)
    scale[0, 0] = math.sqrt(1.0 / block)
    mat = scale * torch.cos(math.pi * (n + 0.5) * k / float(block))
    return mat.to(dtype).contiguous()


def haar_matrix(block: int = TILE_SIZE, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal coarse-to-fine 1D Haar wavelet matrix of shape ``[block, block]`` for power-of-2 ``block``."""
    if block <= 0 or (block & (block - 1)) != 0:
        raise ValueError(f"haar_matrix requires power-of-2 block size, got {block}")
    rows = [torch.full((block,), 1.0 / math.sqrt(block), device=device, dtype=torch.float64)]
    step = block
    while step >= 2:
        half = step // 2
        norm = 1.0 / math.sqrt(float(step))
        for g in range(block // step):
            r = torch.zeros((block,), device=device, dtype=torch.float64)
            s = g * step
            r[s : s + half] = norm
            r[s + half : s + step] = -norm
            rows.append(r)
        step //= 2
    return torch.stack(rows, dim=0).to(dtype).contiguous()


def _pad_and_tile(x: torch.Tensor, tile_size: int) -> tuple[torch.Tensor, int, int]:
    h, n, m = x.shape
    if n != m:
        raise ValueError(f"expected square [H, N, N] tensor, got {tuple(x.shape)}")
    pad = (-n) % tile_size
    xf = F.pad(x.float(), (0, pad, 0, pad)) if pad else x.float()
    nt = xf.shape[-1] // tile_size
    tiles = xf.view(h, nt, tile_size, nt, tile_size).permute(0, 1, 3, 2, 4).contiguous()
    return tiles, n, nt


def transform_2d_tiles(
    x: torch.Tensor,
    mat: torch.Tensor,
    *,
    inverse: bool = False,
    n: int | None = None,
) -> torch.Tensor:
    """Apply orthonormal 2D separable block transform ``M X M^T`` (or inverse ``M^T Y M``) on ``B x B`` tiles."""
    b = int(mat.shape[0])
    if mat.shape != (b, b):
        raise ValueError(f"expected square [B, B] transform matrix, got {tuple(mat.shape)}")
    tiles, orig_n, nt = _pad_and_tile(x, b)
    m = mat.to(device=x.device, dtype=torch.float32)
    if inverse:
        out_tiles = m.t() @ tiles @ m
        crop_n = orig_n if n is None else int(n)
    else:
        out_tiles = m @ tiles @ m.t()
        crop_n = nt * b
    h = x.shape[0]
    flat = out_tiles.permute(0, 1, 3, 2, 4).contiguous().view(h, nt * b, nt * b)
    return flat[:, :crop_n, :crop_n].to(x.dtype)


def _keep_tile_topk(tiles: torch.Tensor, frac: float) -> torch.Tensor:
    b = tiles.shape[-1]
    k_keep = max(1, min(b * b, round(frac * (b * b))))
    flat = tiles.reshape(*tiles.shape[:-2], b * b)
    _, idx = torch.topk(flat.abs(), k_keep, dim=-1, largest=True, sorted=False)
    out = torch.zeros_like(flat)
    out.scatter_(-1, idx, torch.gather(flat, -1, idx))
    return out.view_as(tiles)


def eval_2d_transform_arm(
    b_pure2d: torch.Tensor,
    c_j: torch.Tensor,
    mat: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, float]:
    """Transform ``B_pure2d`` via ``mat``, apply ``mode`` compaction per tile, invert, and restore ``c_j``."""
    b = int(mat.shape[0])
    n = int(b_pure2d.shape[-1])
    y_pad = transform_2d_tiles(b_pure2d, mat, inverse=False)
    y_tiles, _, nt = _pad_and_tile(y_pad, b)

    if mode.startswith("lowfreq_"):
        k_sub = int(mode.split("_", 1)[1].split("x", 1)[0])
        y_mod = torch.zeros_like(y_tiles)
        y_mod[..., :k_sub, :k_sub] = y_tiles[..., :k_sub, :k_sub]
        keep_frac = float(k_sub * k_sub) / float(b * b)
    elif mode == "topk_25pct":
        y_mod = _keep_tile_topk(y_tiles, 0.25)
        keep_frac = 0.25
    elif mode == "u4_max_g32":
        flat = y_tiles.reshape(*y_tiles.shape[:-2], b * b)
        y_mod = quant_uint_max_anchored(flat, bits=4, group_size=32).float().view_as(y_tiles)
        keep_frac = 1.0
    else:
        raise ValueError(f"unsupported 2D tile arm mode {mode!r}")

    y_mod_flat = y_mod.permute(0, 1, 3, 2, 4).contiguous().view(b_pure2d.shape[0], nt * b, nt * b)
    b_hat = transform_2d_tiles(y_mod_flat, mat, inverse=True, n=n).float()
    return (c_j + b_hat), keep_frac


def clip_softmax_window(
    bias_f32: torch.Tensor,
    delta: float,
    bits: int,
    *,
    with_col_mean: bool = False,
    group_size: int = 32,
) -> torch.Tensor:
    """Shift ``B`` by row max, clamp ``>= -delta``, optionally peel ``col_mean``, and quantize to ``uint{bits}``."""
    b_clip = (bias_f32 - bias_f32.amax(dim=-1, keepdim=True)).clamp(min=-float(delta))
    if with_col_mean:
        c_j = b_clip.mean(dim=-2, keepdim=True)
        return c_j + quant_uint_max_anchored(b_clip - c_j, bits=bits, group_size=group_size).float()
    return quant_uint_max_anchored(b_clip, bits=bits, group_size=group_size).float()


# ------------------------------------------------------------------ Structural Anatomy (Q1)


def _tile_energy_stats(tiles: torch.Tensor, n_valid_sq: float) -> dict[str, float]:
    total = float(tiles.square().sum().item())
    denom = max(total, 1e-30)
    out = {
        "e_4x4": round(float(tiles[..., :4, :4].square().sum().item()) / denom, 4),
        "e_8x8": round(float(tiles[..., :8, :8].square().sum().item()) / denom, 4),
        "e_12x12": round(float(tiles[..., :12, :12].square().sum().item()) / denom, 4),
        "e_top25pct": round(float(_keep_tile_topk(tiles, 0.25).square().sum().item()) / denom, 4),
    }
    _ = n_valid_sq
    return out


def anatomy_stats(bias_f32: torch.Tensor) -> dict[str, float]:
    """Compute Q1 Frobenius variance decomposition, negative tail fractions, and 2D 16x16 energy packing."""
    r_i = bias_f32.mean(dim=-1, keepdim=True)
    b1 = bias_f32 - r_i
    c_j = b1.mean(dim=-2, keepdim=True)
    b_pure2d = b1 - c_j
    t_means, b_after_tile = peel_tile_mean(b_pure2d, TILE_SIZE)
    t_map = expand_tile_means(t_means, int(bias_f32.shape[-1]), TILE_SIZE)

    e_tot = max(float(bias_f32.square().sum().item()), 1e-30)
    e_r = float(r_i.expand_as(bias_f32).square().sum().item())
    e_c = float(c_j.expand_as(bias_f32).square().sum().item())
    e_rc_rel = max(float(b1.square().sum().item()), 1e-30)
    e_p2d = float(b_pure2d.square().sum().item())
    e_tile = float(t_map.square().sum().item())
    del b_after_tile, t_map, t_means

    m_dct = dct_matrix(TILE_SIZE, device=bias_f32.device, dtype=torch.float32)
    m_haar = haar_matrix(TILE_SIZE, device=bias_f32.device, dtype=torch.float32)
    y_dct_tiles, _, _ = _pad_and_tile(transform_2d_tiles(b_pure2d, m_dct, inverse=False), TILE_SIZE)
    y_haar_tiles, _, _ = _pad_and_tile(transform_2d_tiles(b_pure2d, m_haar, inverse=False), TILE_SIZE)
    dct_e = _tile_energy_stats(y_dct_tiles, float(bias_f32.shape[-1] ** 2))
    haar_e = _tile_energy_stats(y_haar_tiles, float(bias_f32.shape[-1] ** 2))

    b_shift = bias_f32 - bias_f32.amax(dim=-1, keepdim=True)
    rng_raw = float((bias_f32.amax(dim=-1) - bias_f32.amin(dim=-1)).mean().item())
    rng_rc = float((b_pure2d.amax(dim=-1) - b_pure2d.amin(dim=-1)).mean().item())
    rng_clip16 = float((-b_shift.clamp(min=-16.0)).mean().item())

    return {
        "row_mean_frac": round(e_r / e_tot, 4),
        "col_mean_frac": round(e_c / e_tot, 4),
        "row_col_total_frac": round((e_r + e_c) / e_tot, 4),
        "pure2d_frac": round(e_p2d / e_tot, 4),
        "col_mean_of_rc_energy_frac": round(e_c / e_rc_rel, 4),
        "tile16_mean_of_pure2d_frac": round(e_tile / max(e_p2d, 1e-30), 4),
        "dct16_e_4x4": dct_e["e_4x4"],
        "dct16_e_8x8": dct_e["e_8x8"],
        "dct16_e_12x12": dct_e["e_12x12"],
        "dct16_e_top25pct": dct_e["e_top25pct"],
        "haar16_e_8x8": haar_e["e_8x8"],
        "haar16_e_top25pct": haar_e["e_top25pct"],
        "neg_tail_frac_d12": round(float((b_shift < -12.0).float().mean().item()), 4),
        "neg_tail_frac_d16": round(float((b_shift < -16.0).float().mean().item()), 4),
        "neg_tail_frac_d20": round(float((b_shift < -20.0).float().mean().item()), 4),
        "row_range_raw_mean": round(rng_raw, 3),
        "row_range_after_rc_mean": round(rng_rc, 3),
        "abs_mean_after_clip_d16": round(rng_clip16, 3),
    }


# ------------------------------------------------------------------ Unified Cell Evaluation (Q2-Q4)


def _quant_bits_per_entry(bits: int, *, col_state: bool = False, tile_state: bool = False, n: int = 2048) -> float:
    # Base grouped scale+min (2 FP16 per 32 entries = 1.0 b/entry) + uint{bits} payload + O(N)/O((N/16)^2) side state.
    extra = (32.0 / max(n, 1)) if col_state else 0.0
    if tile_state:
        extra += 32.0 / float(TILE_SIZE * TILE_SIZE)
    return round(float(bits) + 1.0 + extra, 3)


def evaluate_peeling_and_2d_transforms(
    q_sub: torch.Tensor,
    k_sub: torch.Tensor,
    v_sub: torch.Tensor,
    bias_v: torch.Tensor,
    km_sub: torch.Tensor | None,
    *,
    mask_mode: str,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate all Gate 64 Q1-Q4 arms against 3-seed BF16-ULP nulls on one captured cell/layer."""
    r_cnt, h_cnt, n_v, dim = q_sub.shape
    hd = h_cnt * dim
    bias_f32 = bias_v.float().contiguous()
    if bias_f32.shape != (h_cnt, n_v, n_v):
        raise ValueError(f"bias_v shape {tuple(bias_f32.shape)} does not match Q shape {(h_cnt, n_v)}")

    ref_out = _fp32_attn(q_sub, k_sub, v_sub, bias_f32, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=q_sub.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()
    del ref_out

    def _score_bias(b_eff: torch.Tensor) -> dict[str, Any]:
        out = _fp32_attn(q_sub, k_sub, v_sub, b_eff, km_sub, mask_mode=mask_mode)
        vec = out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd)
        err = per_vector_errors(vec, ref_vec, valid_vec)
        rec = {"vs_bias_null": _ratio_record(err, null_bias), "vs_all_null": _ratio_record(err, null_all)}
        del out, vec, err
        return rec

    bias_null_stats = []
    all_null_stats = []
    for s_idx in range(3):
        g_b = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + s_idx)
        nb = _fp32_attn(q_sub, k_sub, v_sub, _bf16_ulp_noise(bias_f32, g_b), km_sub, mask_mode=mask_mode)
        bias_null_stats.append(error_summary(per_vector_errors(nb.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))

        g_q = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + 300 + s_idx)
        g_b2 = torch.Generator(device=q_sub.device).manual_seed(seed * 2011 + 400 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_sub, g_q), _bf16_ulp_noise(k_sub, g_k), _bf16_ulp_noise(v_sub, g_v),
            _bf16_ulp_noise(bias_f32, g_b2), km_sub, mask_mode=mask_mode,
        )
        all_null_stats.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
        del nb, na

    null_bias = _null_mean(bias_null_stats)
    null_all = _null_mean(all_null_stats)
    anatomy = anatomy_stats(bias_f32)
    arms: dict[str, dict[str, Any]] = {}

    def _record(name: str, b_hat: torch.Tensor, *, group: str, bits_per_entry: float, keep_frac: float = 1.0) -> None:
        rec = _score_bias(b_hat)
        rec["group"] = group
        rec["bits_per_entry"] = bits_per_entry
        rec["keep_frac"] = round(float(keep_frac), 4)
        arms[name] = rec
        del b_hat

    # 1. Direct baselines
    for bits in (4, 3, 2):
        b_q = quant_uint_max_anchored(bias_f32, bits=bits, group_size=32).float()
        _record(f"u{bits}_max_g32", b_q, group="baseline", bits_per_entry=_quant_bits_per_entry(bits, n=n_v))

    # 2. 1D row+col peeling arms
    c_mean, b_pure_mean = peel_1d_row_col(bias_f32, "mean")
    _record(
        "rc_row_col_mean_noq",
        c_mean + b_pure_mean,
        group="peel_identity",
        bits_per_entry=16.0,
    )
    for mode in PEEL_MODES:
        c_j, b_pure = (c_mean, b_pure_mean) if mode == "mean" else peel_1d_row_col(bias_f32, mode)
        for bits in (4, 3, 2):
            b_q = c_j + quant_uint_max_anchored(b_pure, bits=bits, group_size=32).float()
            _record(
                f"rc_row_col_{mode}_u{bits}_g32",
                b_q,
                group="peel_1d",
                bits_per_entry=_quant_bits_per_entry(bits, col_state=True, n=n_v),
            )
        if mode != "mean":
            del c_j, b_pure

    # 3. Softmax-window clipping arms (with and without col_mean peeling)
    for delta in CLIP_DELTAS:
        for bits in (4, 3, 2):
            b_hat = clip_softmax_window(bias_f32, delta=float(delta), bits=bits, with_col_mean=False)
            _record(
                f"clip_d{delta}_u{bits}_g32",
                b_hat,
                group="clip",
                bits_per_entry=_quant_bits_per_entry(bits, n=n_v),
            )
        if delta in (16, 20):
            for bits in (3, 2):
                b_hat = clip_softmax_window(bias_f32, delta=float(delta), bits=bits, with_col_mean=True)
                _record(
                    f"clip_d{delta}_col_mean_u{bits}_g32",
                    b_hat,
                    group="clip_peel",
                    bits_per_entry=_quant_bits_per_entry(bits, col_state=True, n=n_v),
                )

    # 4. Tile mean residual peeling (16 x 16)
    t_means, res_tile = peel_tile_mean(b_pure_mean, TILE_SIZE)
    t_map = expand_tile_means(t_means, n_v, TILE_SIZE)
    b_tile_u3 = c_mean + t_map + quant_uint_max_anchored(res_tile, bits=3, group_size=32).float()
    _record(
        "rc_tile16_mean_u3_g32",
        b_tile_u3,
        group="tile_peel",
        bits_per_entry=_quant_bits_per_entry(3, col_state=True, tile_state=True, n=n_v),
    )
    del t_means, res_tile, t_map

    # 5. Orthonormal 2D 16x16 spatial tile transforms on B_pure2d
    m_dct = dct_matrix(TILE_SIZE, device=bias_f32.device, dtype=torch.float32)
    for t_mode in ("lowfreq_4x4", "lowfreq_8x8", "lowfreq_12x12", "topk_25pct", "u4_max_g32"):
        b_hat, kfrac = eval_2d_transform_arm(b_pure_mean, c_mean, m_dct, t_mode)
        bpe = round(16.0 * kfrac, 3) if t_mode != "u4_max_g32" else _quant_bits_per_entry(4, col_state=True, n=n_v)
        _record(f"dct16_{t_mode}", b_hat, group="transform_2d_dct", bits_per_entry=bpe, keep_frac=kfrac)

    m_haar = haar_matrix(TILE_SIZE, device=bias_f32.device, dtype=torch.float32)
    for t_mode in ("lowfreq_8x8", "topk_25pct", "u4_max_g32"):
        b_hat, kfrac = eval_2d_transform_arm(b_pure_mean, c_mean, m_haar, t_mode)
        bpe = round(16.0 * kfrac, 3) if t_mode != "u4_max_g32" else _quant_bits_per_entry(4, col_state=True, n=n_v)
        _record(f"haar16_{t_mode}", b_hat, group="transform_2d_haar", bits_per_entry=bpe, keep_frac=kfrac)

    m_had = hadamard_matrix(TILE_SIZE, bias_f32.device).float()
    b_hat, kfrac = eval_2d_transform_arm(b_pure_mean, c_mean, m_had, "u4_max_g32")
    _record(
        "had16_u4_max_g32",
        b_hat,
        group="transform_2d_had",
        bits_per_entry=_quant_bits_per_entry(4, col_state=True, n=n_v),
        keep_frac=kfrac,
    )

    return {
        "heads": h_cnt,
        "tokens": n_v,
        "rows_eval": r_cnt,
        "null_bias_mean": {k: round(v, 7) for k, v in null_bias.items()},
        "null_all_mean": {k: round(v, 7) for k, v in null_all.items()},
        "anatomy": anatomy,
        "arms": arms,
    }


def _aggregate_phase_cells(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {"num_cells": 0, "anatomy": {}, "arms": {}}
    anat_keys = tuple(cells[0]["anatomy"].keys())
    anatomy_summary = {
        k: round(float(statistics.fmean(c["anatomy"][k] for c in cells)), 4) for k in anat_keys
    }
    arm_keys = tuple(cells[0]["arms"].keys())
    arms_summary: dict[str, Any] = {}
    for arm in arm_keys:
        recs = [c["arms"][arm] for c in cells if arm in c["arms"]]
        if not recs:
            continue
        arms_summary[arm] = {
            "group": recs[0]["group"],
            "bits_per_entry": round(float(statistics.fmean(r["bits_per_entry"] for r in recs)), 3),
            "keep_frac": recs[0]["keep_frac"],
            "total": len(recs),
            "ruleB_bias_pass": sum(1 for r in recs if r["vs_bias_null"]["pass_ruleB"]),
            "rule7_bias_pass": sum(1 for r in recs if r["vs_bias_null"]["pass_rule7"]),
            "ruleB_all_pass": sum(1 for r in recs if r["vs_all_null"]["pass_ruleB"]),
            "rule7_all_pass": sum(1 for r in recs if r["vs_all_null"]["pass_rule7"]),
            "bias_median_ratio_med": round(float(statistics.median(r["vs_bias_null"]["median_ratio"] for r in recs)), 3),
            "bias_worst_ratio_max": round(float(max(r["vs_bias_null"]["worst_ratio"] for r in recs)), 3),
            "all_median_ratio_med": round(float(statistics.median(r["vs_all_null"]["median_ratio"] for r in recs)), 3),
            "all_worst_ratio_max": round(float(max(r["vs_all_null"]["worst_ratio"] for r in recs)), 3),
        }
    return {
        "num_cells": len(cells),
        "anatomy": anatomy_summary,
        "arms": arms_summary,
    }


# ------------------------------------------------------------------ Shared TriAttn Extraction + Model Capture


def _extract_triattn_cell(
    w,
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    transpose: bool,
    conventions,
    triattn_rows: int,
    block_idx: int,
    sub_name: str,
) -> dict[str, Any] | None:
    valid_idx = (pair_mask.diagonal() > 0.5).nonzero(as_tuple=False).squeeze(-1)
    n_v = int(valid_idx.numel())
    if n_v == 0:
        return None
    fast_var = conventions.triangle_attention_fast_variance
    n_tot = int(act.shape[0])
    bias = torch.empty((w.num_heads, n_tot, n_tot), device=act.device, dtype=act.dtype)
    layer_norm_linear(
        act, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
        fast_variance=fast_var, backend="torch",
    )
    bias_eff = bias.transpose(-1, -2) if (transpose and not conventions.bias_from_untransposed) else bias
    bias_v = bias_eff[:, valid_idx][:, :, valid_idx].float().contiguous()
    del bias, bias_eff

    km = pair_mask.transpose(0, 1) if conventions.key_mask_swapped else pair_mask
    if transpose and not conventions.key_mask_swapped:
        km = km.transpose(0, 1)
    km_v = km[valid_idx][:, valid_idx].to(torch.bool)

    r_cnt = min(int(triattn_rows), n_v)
    act_v = act[valid_idx][:, valid_idx]
    rows = act_v[:, :r_cnt] if transpose else act_v[:r_cnt]
    del act_v
    km_sub = km_v[:r_cnt].contiguous()

    hd = int(w.q.shape[1])
    head_dim = hd // int(w.num_heads)
    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    proj = layer_norm_linear(
        rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_var, backend="torch",
    )
    q_lin, k_lin, v_lin = proj.split(hd, dim=-1)
    del rows, proj, w_qkv

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (w.num_heads, head_dim))
        return (u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)).float().contiguous()

    return {
        "block": int(block_idx),
        "sub": sub_name,
        "transpose": bool(transpose),
        "mask_mode": conventions.triangle_mask_mode,
        "n_valid": n_v,
        "triattn_rows": r_cnt,
        "q": _by_head(q_lin).cpu(),
        "k": _by_head(k_lin).cpu(),
        "v": _by_head(v_lin).cpu(),
        "bias": bias_v.cpu(),
        "key_mask": km_sub.cpu(),
    }


def _evaluate_captured_list(
    captures: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    seed: int,
    id_key: str,
) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for idx, cap in enumerate(captures):
        q_d = cap["q"].to(device=device, dtype=torch.float32)
        k_d = cap["k"].to(device=device, dtype=torch.float32)
        v_d = cap["v"].to(device=device, dtype=torch.float32)
        b_d = cap["bias"].to(device=device, dtype=torch.float32)
        km_raw = cap.get("key_mask")
        km_d = km_raw.to(device=device, dtype=torch.bool) if km_raw is not None else None
        res = evaluate_peeling_and_2d_transforms(
            q_d, k_d, v_d, b_d, km_d, mask_mode=cap["mask_mode"], seed=seed + idx * 17,
        )
        res[id_key] = cap[id_key]
        if "sub" in cap:
            res["sub"] = cap["sub"]
            res["transpose"] = cap["transpose"]
        cells.append(res)
        del q_d, k_d, v_d, b_d, km_d
    return cells


def _make_triattn_wrappers(
    sampled_ta: frozenset[int],
    triattn_rows: int,
) -> tuple[list[dict[str, Any]], Any, Any]:
    """Create shared ``(pairformer_stack, triangle_attention)`` hooks capturing trunk TriAttn cells."""
    ta_caps: list[dict[str, Any]] = []
    ta_state: dict[str, Any] = {"blk": None}
    orig_triattn = trunk_gpu.triangle_attention

    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions,
                         inplace=False, extra_logit_bias=None):
        capture_stack = len(blocks) >= 20
        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        if single is not None:
            single = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
        for b_idx, blk in enumerate(blocks):
            ta_state["blk"] = b_idx if (capture_stack and b_idx in sampled_ta) else None
            out = trunk_gpu.pairformer_iteration(
                blk, act, pair_mask, single, seq_mask, policy=policy, conventions=conventions,
                inplace=True, extra_logit_bias=extra_logit_bias,
            )
            if single is not None:
                act, single = out
            else:
                act = out
        ta_state["blk"] = None
        return (act, single) if single is not None else act

    def wrapped_triattn(w, act, pair_mask, *, transpose, policy, conventions):
        blk_idx = ta_state["blk"]
        if blk_idx is not None:
            cell = _extract_triattn_cell(
                w, act, pair_mask, transpose=transpose, conventions=conventions,
                triattn_rows=triattn_rows, block_idx=blk_idx,
                sub_name="ending" if transpose else "starting",
            )
            if cell is not None:
                ta_caps.append(cell)
        return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    return ta_caps, wrapped_pf_stack, wrapped_triattn


def _capture_af3_cells(
    params,
    config,
    batch,
    *,
    backend: str,
    device: torch.device,
    seed: int,
    triattn_rows: int,
    target_diff_layers: Sequence[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Run one AF3 trunk pass + diffusion step-0 layer sweep capturing TriAttn and Diffusion cells."""
    fast_policy = FastPolicy(backend=backend, band_rows=64, trimul_band_rows=256)
    model = AF3Model(
        params, config, policy=AF3PrecisionPolicy("official"), fast_policy=fast_policy,
        offload_whole_template=True, offload_whole_trunk=False,
    )
    ta_caps, wrapped_pf_stack, wrapped_triattn = _make_triattn_wrappers(_sampled_blocks(48), triattn_rows)
    diff_caps: list[dict[str, Any]] = []

    gathers = model.atom_gathers(batch)
    with _patched_attrs(
        (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
        (trunk_gpu, "triangle_attention", wrapped_triattn),
    ):
        emb = model.run_trunk(
            batch, num_recycles=0, generator=torch.Generator("cpu").manual_seed(seed), gathers=gathers,
        )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_v = int((batch["seq_mask"] > 0.5).sum().item()) if "seq_mask" in batch else int(emb["pair"].shape[0])
    target_set = set(_sampled_layer_indices(24, target_diff_layers))
    max_target = max(target_set)
    diff_state = {"idx": 0}
    orig_af3_sa = af3_diffusion.self_attention

    def wrapped_af3_sa(p, x, mask, pair_logits=None, *, num_head, single_cond=None, name="", **kw):
        if pair_logits is not None and pair_logits.ndim == 3 and pair_logits.shape[1] == mask.shape[-1]:
            l_idx = diff_state["idx"]
            diff_state["idx"] += 1
            if l_idx in target_set:
                valid_idx = (mask.reshape(-1) > 0.5).nonzero(as_tuple=False).squeeze(-1)
                x_n = af3_blocks.adaptive_layernorm(p, x, single_cond, name=name)
                q_w = p.get(f"{name}q_projection", "weights")
                q_b = p.get(f"{name}q_projection", "bias")
                k_w = p.get(f"{name}k_projection", "weights")
                v_w = p.get(f"{name}v_projection", "weights")
                q = linear(x_n, q_w, q_b).float()
                k = linear(x_n, k_w).float()
                v = linear(x_n, v_w).float()
                if q.shape[-2] != num_head:
                    raise ValueError(f"unexpected AF3 diffusion Q shape {tuple(q.shape)} for num_head={num_head}")
                q_sub = q[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                k_sub = k[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                v_sub = v[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                b_v = pair_logits[:, valid_idx][:, :, valid_idx].float().contiguous()
                diff_caps.append({
                    "layer": l_idx,
                    "mask_mode": "additive",
                    "n_valid": int(valid_idx.numel()),
                    "q": q_sub.cpu(),
                    "k": k_sub.cpu(),
                    "v": v_sub.cpu(),
                    "bias": b_v.cpu(),
                    "key_mask": None,
                })
                del x_n, q, k, v, q_sub, k_sub, v_sub, b_v
                if l_idx >= max_target:
                    raise _StopProbe()
        return orig_af3_sa(p, x, mask, pair_logits, num_head=num_head, single_cond=single_cond, name=name, **kw)

    with _patched_attrs((af3_diffusion, "self_attention", wrapped_af3_sa)):
        try:
            model.sample_diffusion(
                batch, emb, num_steps=1, num_samples=1,
                generator=torch.Generator("cpu").manual_seed(seed),
                cache_pair_logits=False, cache_dtype=torch.float32,
                offload_pair=True, offload_whole=False, gathers=gathers,
            )
        except _StopProbe:
            pass
    return ta_caps, diff_caps, n_v


def _capture_boltz2_cells(
    params,
    config,
    batch,
    *,
    backend: str,
    device: torch.device,
    seed: int,
    triattn_rows: int,
    target_diff_layers: Sequence[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Run one Boltz-2 fold (1 trunk + step 0 diffusion) capturing TriAttn and Diffusion cells."""
    n_v = int((batch["token_pad_mask"] > 0.5).sum().item())
    ta_caps, wrapped_pf_stack, wrapped_triattn = _make_triattn_wrappers(
        _sampled_blocks(config.pairformer_blocks), triattn_rows,
    )
    diff_caps: list[dict[str, Any]] = []

    target_set = set(_sampled_layer_indices(config.token_transformer_depth, target_diff_layers))
    max_target = max(target_set)
    diff_state = {"idx": 0}
    orig_b2_layer = boltz2_dm.diffusion_transformer_layer

    def wrapped_b2_layer(p, a, s, bias, mask, *, num_heads, to_keys=None, multiplicity=1, attention_backend="torch"):
        if to_keys is None:
            l_idx = diff_state["idx"]
            diff_state["idx"] += 1
            if l_idx in target_set:
                valid_idx = (mask[0] > 0.5).nonzero(as_tuple=False).squeeze(-1)
                b_in = boltz2_atom_attn.adaln(p.child("adaln"), a, s)
                pa = p.child("pair_bias_attn")
                head_dim = b_in.shape[-1] // num_heads
                q = boltz2_atom_attn._linear(pa, "proj_q", b_in, bias=True).view(-1, num_heads, head_dim).float()
                k = boltz2_atom_attn._linear(pa, "proj_k", b_in).view(-1, num_heads, head_dim).float()
                v = boltz2_atom_attn._linear(pa, "proj_v", b_in).view(-1, num_heads, head_dim).float()
                q_sub = q[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                k_sub = k[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                v_sub = v[valid_idx].permute(1, 0, 2).unsqueeze(0).contiguous()
                b_v = bias[0].permute(2, 0, 1)[:, valid_idx][:, :, valid_idx].float().contiguous()
                diff_caps.append({
                    "layer": l_idx,
                    "mask_mode": "additive",
                    "n_valid": int(valid_idx.numel()),
                    "q": q_sub.cpu(),
                    "k": k_sub.cpu(),
                    "v": v_sub.cpu(),
                    "bias": b_v.cpu(),
                    "key_mask": None,
                })
                del b_in, q, k, v, q_sub, k_sub, v_sub, b_v
                if l_idx >= max_target:
                    raise _StopProbe()
        return orig_b2_layer(
            p, a, s, bias, mask, num_heads=num_heads, to_keys=to_keys,
            multiplicity=multiplicity, attention_backend=attention_backend,
        )

    draws = boltz2_dm.SamplerDraws.from_generator(torch.Generator("cpu").manual_seed(seed))
    prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
    with _patched_attrs(
        (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
        (trunk_gpu, "triangle_attention", wrapped_triattn),
        (boltz2_dm, "diffusion_transformer_layer", wrapped_b2_layer),
    ):
        try:
            boltz2_model.fold(
                params, batch, recycling_steps=0, sampling_steps=BOLTZ2_PROBE_SAMPLING_STEPS, samples=1,
                msa_indices=None, draws=draws, mode="recompute", precision=prec, config=config,
                offload=_boltz2_probe_offload(),
            )
        except _StopProbe:
            pass
    _ = device
    return ta_caps, diff_caps, n_v


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int = 1,
    triattn_rows: int = DEFAULT_TRIATTN_ROWS,
    target_diff_layers: Sequence[int] = DEFAULT_DIFF_LAYERS,
) -> dict[str, Any]:
    """Capture TriAttn + Diffusion biases for ``model_name`` and evaluate all Gate 64 arms."""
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

    cap_fn = _capture_af3_cells if model_name == "af3" else _capture_boltz2_cells
    ta_caps, diff_caps, n_v = cap_fn(
        params, config, batch, backend=backend, device=device, seed=seed,
        triattn_rows=triattn_rows, target_diff_layers=target_diff_layers,
    )
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    triattn_cells = _evaluate_captured_list(ta_caps, device=device, seed=seed, id_key="block")
    diffusion_cells = _evaluate_captured_list(diff_caps, device=device, seed=seed + 1000, id_key="layer")
    del ta_caps, diff_caps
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
        "elapsed_s": elapsed_s,
        **gpu_stats,
        "triattn_summary": _aggregate_phase_cells(triattn_cells),
        "diffusion_summary": _aggregate_phase_cells(diffusion_cells),
        "triattn_cells": triattn_cells,
        "diffusion_cells": diffusion_cells,
    }


# ------------------------------------------------------------------ Synthetic Self-Check & CLI


def _make_synthetic_bias(n: int, h: int, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    idx = torch.arange(n, device=device, dtype=torch.float32)
    # 1D row and column effects plus smooth 2D cosine surface and moderate long-tail negative floor.
    row_eff = torch.randn((h, n, 1), generator=gen, device=device, dtype=torch.float32) * 3.0
    col_eff = torch.randn((h, 1, n), generator=gen, device=device, dtype=torch.float32) * 2.5
    ang_i = (2.0 * math.pi * idx[:, None]) / float(n)
    ang_j = (2.0 * math.pi * idx[None, :]) / float(n)
    smooth_2d = 1.5 * torch.cos(ang_i) * torch.cos(ang_j)
    return row_eff + col_eff + smooth_2d[None]


def _run_dry_synthetic(seed: int = 1) -> dict[str, Any]:
    """Fast CPU self-check exercising TriAttn and Diffusion schemas and all Gate 64 operators."""
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(seed)
    n, r_ta, h_ta, d_ta = 36, 8, 4, 16

    q_ta = torch.randn((r_ta, h_ta, n, d_ta), generator=gen, device=dev, dtype=torch.float32) * 0.3
    k_ta = torch.randn((r_ta, h_ta, n, d_ta), generator=gen, device=dev, dtype=torch.float32) * 0.3
    v_ta = torch.randn((r_ta, h_ta, n, d_ta), generator=gen, device=dev, dtype=torch.float32) * 0.3
    km_ta = torch.ones((r_ta, n), device=dev, dtype=torch.bool)
    km_ta[:, 32:] = False
    b_ta = _make_synthetic_bias(n, h_ta, dev, gen)
    ta_cell = evaluate_peeling_and_2d_transforms(q_ta, k_ta, v_ta, b_ta, km_ta, mask_mode="where", seed=seed)
    ta_cell.update({"block": 0, "sub": "starting", "transpose": False})

    h_df, d_df = 8, 16
    q_df = torch.randn((1, h_df, n, d_df), generator=gen, device=dev, dtype=torch.float32) * 0.3
    k_df = torch.randn((1, h_df, n, d_df), generator=gen, device=dev, dtype=torch.float32) * 0.3
    v_df = torch.randn((1, h_df, n, d_df), generator=gen, device=dev, dtype=torch.float32) * 0.3
    b_df = _make_synthetic_bias(n, h_df, dev, gen)
    df_cell = evaluate_peeling_and_2d_transforms(q_df, k_df, v_df, b_df, None, mask_mode="additive", seed=seed + 10)
    df_cell["layer"] = 0

    return {
        "gate": "gate64",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": "cpu",
        "backend": "torch",
        "seed": int(seed),
        "models": {
            "synthetic_dry": {
                "model": "synthetic_dry",
                "case": "synthetic_36x36",
                "tokens": n,
                "valid_tokens": n,
                "elapsed_s": 0.0,
                "triattn_summary": _aggregate_phase_cells([ta_cell]),
                "diffusion_summary": _aggregate_phase_cells([df_cell]),
                "triattn_cells": [ta_cell],
                "diffusion_cells": [df_cell],
            }
        },
        "passed": True,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 64: 1D row/col peeling, softmax-window clipping, and 2D 16x16 tile transforms on pair bias"
    )
    p.add_argument("--dry", action="store_true", help="Run fast synthetic CPU sanity check")
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2)")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=Path("autoresearch/gate64_2k_30gd"))
    p.add_argument("--weights", type=Path, default=None, help="Explicit weights path (single model)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--triattn-rows", type=int, default=DEFAULT_TRIATTN_ROWS)
    p.add_argument(
        "--diff-layers",
        default=",".join(str(x) for x in DEFAULT_DIFF_LAYERS),
        help="Comma-separated diffusion block indices",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "gate64_results.json"

    if args.dry:
        payload = _run_dry_synthetic(seed=args.seed)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Gate 64 dry check wrote {out_path}")
        return 0

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    if args.weights is not None and len(models) != 1:
        raise ValueError("--weights applies only when running a single model")
    diff_layers = tuple(int(x.strip()) for x in args.diff_layers.split(",") if x.strip())
    dev = torch.device(args.device)

    results: dict[str, Any] = {}
    for model_name in models:
        res = run_model_probe(
            model_name,
            case_dir=args.case_dir,
            backend=args.backend,
            device=dev,
            weights_path=args.weights,
            seed=args.seed,
            triattn_rows=args.triattn_rows,
            target_diff_layers=diff_layers,
        )
        results[model_name] = res
        for phase in ("triattn_summary", "diffusion_summary"):
            s = res[phase]
            u3 = s["arms"].get("u3_max_g32", {})
            rc_u3 = s["arms"].get("rc_row_col_mean_u3_g32", {})
            clip_u3 = s["arms"].get("clip_d16_col_mean_u3_g32", {})
            print(
                f"[{model_name}] {phase} n={s['num_cells']} "
                f"rc_frac={s['anatomy'].get('row_col_total_frac')} "
                f"col_of_rc={s['anatomy'].get('col_mean_of_rc_energy_frac')} | "
                f"u3_raw={u3.get('ruleB_bias_pass')}/{u3.get('total')} "
                f"rc_u3={rc_u3.get('ruleB_bias_pass')}/{rc_u3.get('total')} "
                f"clip16_col_u3={clip_u3.get('ruleB_bias_pass')}/{clip_u3.get('total')}"
            )

    payload = {
        "gate": "gate64",
        "mode": "real",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(dev),
        "backend": args.backend,
        "seed": int(args.seed),
        "models": results,
        "passed": True,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Gate 64 probe wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
