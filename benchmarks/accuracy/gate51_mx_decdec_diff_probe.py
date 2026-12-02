"""Gate 51: 3D-Geometry & Noise-Scale MX-DecDEC for Diffusion Pair Logits L (Level-3 Accuracy Probe).

Tests whether AlphaFold 3's largest static O(N^2) tensor — the 24-block Diffusion token-transformer pair
logits L ([24, 16, N, N], 48 GiB BF16 at N=8k, 192 GiB at N=16k; written 1x, read 200x) — can be split into:
  1. A 4-bit GPU-resident base L_base (NVFP4 1x16, OCP MXFP4 1x32, INT4 1x32, or SymTile-S8 upper-triangle)
     used with ZERO CPU residual fetches on high-noise steps (t_hat > 16 A, 132/200 = 66% of steps), and
  2. A compact CPU-pinned residual R_CPU (4-bit INT4 mantissa residual, or upper-triangle A_8b parity residual)
     fetched on low-noise steps (t_hat <= 16 A, 68/200 = 34% of steps) ONLY for 32x32 token-pair tiles
     whose 3D atomic coordinates from the prior denoised structure satisfy min_dist(tile) < r_cut.

Runs paired full-model AF3 folds (11 clean BF16 trunk passes cached once per target with exact RNG state
restoration; 5 diffusion samples x 200 steps, seed 1, USalign TM-score & CA lDDT, pinned CCP4 geometry)
with ZERO edits to src/. Directly compares 3D-geometry tile selection against equal-budget static
residual-error (DecDEC/StrataFlux-style), 1D sequence-diagonal, and random tile selectors.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import output_arrays, padded_batch, save_outputs  # noqa: E402

from benchmarks.accuracy.gate45_level3_folds import GIB  # noqa: E402
from benchmarks.accuracy.gate50_full_blackwell_mx_probe import TARGET_SPECS  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    _repo_clean_state,
    quant_mxfp4,
    quant_nvfp4,
)
from benchmarks.kernels.triattn_mp_fold_check import (  # noqa: E402
    _read_accuracy_csv,
    _run_cmd,
    _score_geometry_rows,
)
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

DEFAULT_TILE_SIZE = 32
DEFAULT_MATCHED_FRAC = 0.25

# Effective bits per logical [H, N, N] entry including scale metadata.
BASE_BITS_PER_ENTRY: dict[str, float] = {
    "exact": 16.0,
    "nvfp4_1x16": 4.5,  # 4b E2M1 + 8b E4M3 scale / 16
    "mxfp4_1x32": 4.25,  # 4b E2M1 + 8b UE8M0 scale / 32
    "int4_1x32": 4.5,  # 4b INT4 + 16b FP16 scale / 32
    "sym_s8_a0": 4.25,  # upper-triangle S in INT8 (8b + 16b/32 = 8.5b) x 0.5 pairs
}

RES_BITS_PER_ENTRY: dict[str, float] = {
    "none": 0.0,
    "int4_1x32": 4.5,  # 4b INT4 + 16b FP16 scale / 32
    "anti_int4_1x32": 2.25,  # upper-triangle A in INT4 (4.5b) x 0.5 pairs
    "anti_int8_1x32": 4.25,  # upper-triangle A in INT8 (8.5b) x 0.5 pairs
    "bf16": 16.0,
}


@dataclass(frozen=True)
class Gate51Arm:
    name: str
    base_fmt: str  # "exact" | "nvfp4_1x16" | "mxfp4_1x32" | "int4_1x32" | "sym_s8_a0"
    res_fmt: str = "none"  # "none" | "int4_1x32" | "anti_int4_1x32" | "anti_int8_1x32" | "bf16"
    sigma_cut: float = 0.0  # fetch residual only when t_hat <= sigma_cut
    selector: str = "none"  # "none" | "all" | "geom_3d" | "mag_topk" | "seq_diag" | "rand_tile"
    r_cut: float | None = None
    tile_size: int = DEFAULT_TILE_SIZE
    match_arm: str | None = None
    default_frac: float = DEFAULT_MATCHED_FRAC


GATE51_ARMS: dict[str, Gate51Arm] = {
    "control_bf16": Gate51Arm(name="control_bf16", base_fmt="exact", res_fmt="none", selector="none"),
    # Negative controls: 4-bit GPU base alone across all 200 steps (0% CPU residual fetch)
    "l_nvfp4_all200_nores": Gate51Arm(name="l_nvfp4_all200_nores", base_fmt="nvfp4_1x16", res_fmt="none"),
    "l_mxfp4_all200_nores": Gate51Arm(name="l_mxfp4_all200_nores", base_fmt="mxfp4_1x32", res_fmt="none"),
    "l_int4_all200_nores": Gate51Arm(name="l_int4_all200_nores", base_fmt="int4_1x32", res_fmt="none"),
    "l_sym_s8_a0_all200_nores": Gate51Arm(name="l_sym_s8_a0_all200_nores", base_fmt="sym_s8_a0", res_fmt="none"),
    # Temporal-only ablation: NVFP4 base (>16 A: 0% PCIe) + 100% 4-bit residual (<=16 A: 34% steps)
    "decdec_nvfp4_s16_fullres": Gate51Arm(
        name="decdec_nvfp4_s16_fullres",
        base_fmt="nvfp4_1x16",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="all",
    ),
    # Hero arms: Noise-Scale (<=16 A) + 3D-Geometry contact tiles
    "decdec_nvfp4_s16_3d_r16": Gate51Arm(
        name="decdec_nvfp4_s16_3d_r16",
        base_fmt="nvfp4_1x16",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=16.0,
    ),
    "decdec_nvfp4_s16_3d_r24": Gate51Arm(
        name="decdec_nvfp4_s16_3d_r24",
        base_fmt="nvfp4_1x16",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=24.0,
    ),
    "decdec_mxfp4_s16_3d_r16": Gate51Arm(
        name="decdec_mxfp4_s16_3d_r16",
        base_fmt="mxfp4_1x32",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=16.0,
    ),
    "decdec_sym_s8_s16_3d_r16": Gate51Arm(
        name="decdec_sym_s8_s16_3d_r16",
        base_fmt="sym_s8_a0",
        res_fmt="anti_int8_1x32",
        sigma_cut=16.0,
        selector="geom_3d",
        r_cut=16.0,
    ),
    # Equal-budget selector baselines matched to decdec_nvfp4_s16_3d_r16's observed tile fetch fraction
    "decdec_nvfp4_s16_mag_matched": Gate51Arm(
        name="decdec_nvfp4_s16_mag_matched",
        base_fmt="nvfp4_1x16",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="mag_topk",
        match_arm="decdec_nvfp4_s16_3d_r16",
    ),
    "decdec_nvfp4_s16_seq_matched": Gate51Arm(
        name="decdec_nvfp4_s16_seq_matched",
        base_fmt="nvfp4_1x16",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="seq_diag",
        match_arm="decdec_nvfp4_s16_3d_r16",
    ),
    "decdec_nvfp4_s16_rand_matched": Gate51Arm(
        name="decdec_nvfp4_s16_rand_matched",
        base_fmt="nvfp4_1x16",
        res_fmt="int4_1x32",
        sigma_cut=16.0,
        selector="rand_tile",
        match_arm="decdec_nvfp4_s16_3d_r16",
    ),
}


# ------------------------------------------------------------------ Mask-Safe Quantizers & DecDEC Splits


def quant_int_sym_1x32(
    x: torch.Tensor,
    bits: int,
    *,
    group_size: int = 32,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric signed integer fake-quantization along the last axis with FP16 per-group scales.

    Invalid elements (``valid == False``) are excluded from group amax computation and preserved untouched.
    """
    if bits not in (4, 8):
        raise ValueError(f"unsupported integer bit width {bits}")
    qmax = float((1 << (bits - 1)) - 1)  # 7 for INT4, 127 for INT8
    orig_dtype = x.dtype
    orig_shape = x.shape
    last = orig_shape[-1]
    pad = (-last) % group_size

    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    grp = xf.unflatten(-1, (-1, group_size))

    if valid is not None:
        vm = valid.to(device=x.device, dtype=torch.bool).expand(orig_shape)
        if pad:
            vm = F.pad(vm, (0, pad), value=False)
        mask_g = vm.unflatten(-1, (-1, group_size))
        clean = torch.where(mask_g, grp, torch.zeros_like(grp))
    else:
        mask_g = None
        clean = grp

    amax = clean.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_scale = torch.where(nz, amax / qmax, torch.ones_like(amax))
    # Round per-group scale to FP16 to match real 16-bit scale metadata (with FP32 floor against underflow).
    scale_fp16 = raw_scale.to(torch.float16).float()
    scale = torch.where(nz, torch.where(scale_fp16 > 0.0, scale_fp16, raw_scale.clamp_min(1e-30)), torch.ones_like(amax))
    dec = torch.clamp(torch.round(clean / scale), -qmax, qmax) * scale

    if mask_g is not None:
        out_g = torch.where(mask_g, torch.where(nz, dec, torch.zeros_like(dec)), grp)
    else:
        out_g = torch.where(nz, dec, torch.zeros_like(dec))

    out = out_g.flatten(-2)
    if pad:
        out = out[..., :last]
    return out.reshape(orig_shape).to(orig_dtype)


def _quant_upper_symmetric(
    x: torch.Tensor,
    valid_2d: torch.Tensor | None,
    *,
    sym_bits: int,
    anti_bits: int | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Upper-triangle parity decomposition of ``x [H, N, N]``.

    Returns ``(S_q, S_q + A_q)`` (or ``(S_q, None)`` when ``anti_bits is None``). Only upper-triangle
    entries ``i <= j`` (for S) and ``i < j`` (for A) are quantized and mirrored, matching exact
    upper-triangular storage semantics.
    """
    if x.ndim != 3 or x.shape[-1] != x.shape[-2]:
        raise ValueError(f"expected [H, N, N] tensor, got {tuple(x.shape)}")
    dtype = x.dtype
    n = x.shape[-1]
    xf = x.float()
    if valid_2d is not None:
        v2 = valid_2d.to(device=x.device, dtype=torch.bool)
        xf_clean = xf * v2[None, :, :].to(torch.float32)
    else:
        v2 = None
        xf_clean = xf

    s = 0.5 * (xf_clean + xf_clean.transpose(-1, -2))
    triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool))
    s_valid = triu if v2 is None else (triu & v2)
    sq_raw = quant_int_sym_1x32(s, sym_bits, group_size=32, valid=s_valid[None])
    sq = torch.where(triu[None], sq_raw, sq_raw.transpose(-1, -2))
    if v2 is not None:
        sq = torch.where(v2[None], sq, xf)

    if anti_bits is None:
        return sq.to(dtype), None

    a = 0.5 * (xf_clean - xf_clean.transpose(-1, -2))
    strict_triu = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1)
    a_valid = strict_triu if v2 is None else (strict_triu & v2)
    aq_raw = quant_int_sym_1x32(a, anti_bits, group_size=32, valid=a_valid[None])
    eye = torch.eye(n, device=x.device, dtype=torch.bool)
    aq = torch.where(strict_triu[None], aq_raw, -aq_raw.transpose(-1, -2))
    aq = torch.where(eye[None], torch.zeros_like(aq), aq)
    restored = sq + aq
    if v2 is not None:
        restored = torch.where(v2[None], restored, xf)
    return sq.to(dtype), restored.to(dtype)


def quant_block_decdec_split(
    blk_logits: torch.Tensor,
    valid_2d: torch.Tensor | None,
    *,
    base_fmt: str,
    res_fmt: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Quantize one Diffusion block's pair logits ``[H, N, N]`` into ``(L_base, L_restored)`` in BF16.

    Reference input is rounded to BF16 to match StreamFold's ``--diffusion-cache bf16`` HostStack
    baseline. When ``res_fmt == 'none'``, returns ``(L_base, None)``.
    """
    if blk_logits.ndim != 3:
        raise ValueError(f"expected [H, N, N] block logits, got {tuple(blk_logits.shape)}")
    ref_bf16 = blk_logits.to(torch.bfloat16)
    v_arg = None if valid_2d is None else valid_2d.to(device=blk_logits.device, dtype=torch.bool)[None]

    if base_fmt == "sym_s8_a0":
        anti_bits = {"none": None, "anti_int4_1x32": 4, "anti_int8_1x32": 8}.get(res_fmt)
        if res_fmt not in ("none", "anti_int4_1x32", "anti_int8_1x32", "bf16"):
            raise ValueError(f"unsupported res_fmt {res_fmt!r} for sym_s8_a0")
        if res_fmt == "bf16":
            base, _ = _quant_upper_symmetric(ref_bf16, valid_2d, sym_bits=8, anti_bits=None)
            return base, ref_bf16
        return _quant_upper_symmetric(ref_bf16, valid_2d, sym_bits=8, anti_bits=anti_bits)

    if base_fmt == "nvfp4_1x16":
        base = quant_nvfp4(ref_bf16.float(), group_size=16, valid=v_arg).to(torch.bfloat16)
    elif base_fmt == "mxfp4_1x32":
        base = quant_mxfp4(ref_bf16.float(), group_size=32, valid=v_arg).to(torch.bfloat16)
    elif base_fmt == "int4_1x32":
        base = quant_int_sym_1x32(ref_bf16.float(), 4, group_size=32, valid=v_arg).to(torch.bfloat16)
    else:
        raise ValueError(f"unsupported base_fmt {base_fmt!r}")

    if res_fmt == "none":
        return base, None
    if res_fmt == "bf16":
        return base, ref_bf16
    if res_fmt == "int4_1x32":
        residual = ref_bf16.float() - base.float()
        res_q = quant_int_sym_1x32(residual, 4, group_size=32, valid=v_arg)
        restored = (base.float() + res_q).to(torch.bfloat16)
        if v_arg is not None:
            restored = torch.where(v_arg, restored, ref_bf16)
        return base, restored
    raise ValueError(f"unsupported res_fmt {res_fmt!r} for base_fmt {base_fmt!r}")


# ------------------------------------------------------------------ 3D Geometry & Baseline Tile Selectors


def valid_tile_grid(valid_2d: torch.Tensor, tile_size: int = DEFAULT_TILE_SIZE) -> torch.Tensor:
    """Return ``[NT, NT]`` bool grid marking tiles containing at least one valid token pair."""
    n = valid_2d.shape[0]
    nt = math.ceil(n / tile_size)
    pad = nt * tile_size - n
    v = valid_2d.to(torch.bool)
    if pad:
        v = F.pad(v, (0, pad, 0, pad), value=False)
    return v.view(nt, tile_size, nt, tile_size).any(dim=(1, 3))


def token_centroids_3d(
    atom_positions: torch.Tensor,
    atom_mask: torch.Tensor,
    seq_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked per-token 3D heavy-atom centroids.

    Args:
        atom_positions: ``(N, A, 3)`` or ``(S, N, A, 3)``.
        atom_mask: ``(N, A)`` float/bool mask.
        seq_mask: ``(N,)`` bool mask.
    Returns:
        ``(centroids, tok_valid)`` where ``centroids`` has shape ``(N, 3)`` or ``(S, N, 3)``
        and ``tok_valid`` has shape ``(N,)`` bool.
    """
    am = atom_mask.to(device=atom_positions.device, dtype=torch.float32)
    atom_cnt = am.sum(dim=-1)
    tok_valid = seq_mask.to(device=atom_positions.device, dtype=torch.bool) & (atom_cnt > 0.0)
    pos_f = atom_positions.float()
    if pos_f.ndim == 3:
        centroids = (pos_f * am[:, :, None]).sum(dim=-2) / atom_cnt.clamp_min(1.0)[:, None]
    elif pos_f.ndim == 4:
        centroids = (pos_f * am[None, :, :, None]).sum(dim=-2) / atom_cnt.clamp_min(1.0)[None, :, None]
    else:
        raise ValueError(f"atom_positions must be 3D or 4D, got {tuple(atom_positions.shape)}")
    return centroids, tok_valid


def compute_3d_contact_tile_mask(
    centroids: torch.Tensor,
    tok_valid: torch.Tensor,
    *,
    r_cut: float,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> torch.Tensor:
    """Return ``[NT, NT]`` bool tile mask active where any valid token pair in tile has 3D dist < r_cut.

    Rigid-body invariant (rotation + translation of ``centroids`` preserves all distances).
    Supports both single-sample ``(N, 3)`` and batched-sample ``(S, N, 3)`` centroids (union across samples).
    """
    if centroids.ndim == 2:
        dist = torch.cdist(centroids.float(), centroids.float())
    elif centroids.ndim == 3:
        dist = torch.cdist(centroids.float(), centroids.float()).amin(dim=0)
    else:
        raise ValueError(f"centroids must be 2D or 3D, got {tuple(centroids.shape)}")

    n = dist.shape[0]
    tv = tok_valid.to(device=dist.device, dtype=torch.bool)
    v2 = tv[:, None] & tv[None, :]
    dist = dist.masked_fill(~v2, float("inf"))

    nt = math.ceil(n / tile_size)
    pad = nt * tile_size - n
    if pad:
        dist = F.pad(dist, (0, pad, 0, pad), value=float("inf"))
    tile_min = dist.view(nt, tile_size, nt, tile_size).amin(dim=(1, 3))
    return tile_min < float(r_cut)


def select_topk_tiles(
    scores: torch.Tensor,
    valid_tiles: torch.Tensor,
    target_frac: float,
) -> torch.Tensor:
    """Select exact ``round(target_frac * n_valid)`` valid tiles with largest ``scores``."""
    vt = valid_tiles.to(torch.bool)
    n_valid = int(vt.sum().item())
    out = torch.zeros_like(vt)
    if n_valid == 0 or target_frac <= 0.0:
        return out
    k = max(1, min(n_valid, int(round(float(target_frac) * n_valid))))
    if k >= n_valid:
        return vt.clone()
    flat_scores = scores.float().masked_fill(~vt, float("-inf")).reshape(-1)
    top_idx = torch.topk(flat_scores, k=k, largest=True, sorted=False).indices
    out.reshape(-1)[top_idx] = True
    return out


def select_seq_diag_tiles(valid_tiles: torch.Tensor, target_frac: float) -> torch.Tensor:
    """Select exact ``round(target_frac * n_valid)`` valid tiles closest to the 1D sequence diagonal."""
    nt = valid_tiles.shape[0]
    idx = torch.arange(nt, device=valid_tiles.device, dtype=torch.float32)
    # Negate |ti - tj| with tiny deterministic tie-break so symmetric diagonal bands fill cleanly.
    scores = -(idx[:, None] - idx[None, :]).abs() - 1e-6 * (idx[:, None] + idx[None, :])
    return select_topk_tiles(scores, valid_tiles, target_frac)


def select_random_tiles(valid_tiles: torch.Tensor, target_frac: float, *, seed: int) -> torch.Tensor:
    """Select exact ``round(target_frac * n_valid)`` valid tiles uniformly at random (deterministic)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.rand(valid_tiles.shape, generator=g, dtype=torch.float32).to(valid_tiles.device)
    return select_topk_tiles(scores, valid_tiles, target_frac)


def expand_tile_mask(tile_mask: torch.Tensor, n: int, valid_2d: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Expand ``[NT, NT]`` tile mask to ``[N, N]`` token-pair bool mask intersected with ``valid_2d``."""
    m = tile_mask.repeat_interleave(tile_size, dim=0).repeat_interleave(tile_size, dim=1)[:n, :n]
    return m & valid_2d.to(device=tile_mask.device, dtype=torch.bool)


# ------------------------------------------------------------------ Cached-Trunk & DecDEC Patch Helpers


def prepare_decdec_cache(
    token_pair_logits: list[torch.Tensor],
    valid_2d: torch.Tensor,
    arm: Gate51Arm,
) -> dict:
    """Pre-quantize all 24 blocks of ``DiffusionStatic.token_pair_logits`` for one Gate 51 arm.

    Returns dict with ``base_blocks`` (24 x [H, N, N] BF16), ``restored_blocks`` (24 x [H, N, N] BF16 or None),
    optional ``mag_scores`` ([NT, NT] for ``mag_topk``), and Level-2 logit reconstruction metrics.
    """
    n = valid_2d.shape[0]
    v2 = valid_2d.to(device=token_pair_logits[0].device, dtype=torch.bool)
    nt = math.ceil(n / arm.tile_size)
    pad = nt * arm.tile_size - n

    base_blocks: list[torch.Tensor] = []
    restored_blocks: list[torch.Tensor] | None = [] if arm.res_fmt != "none" else None
    mag_accum = torch.zeros((nt, nt), device=v2.device, dtype=torch.float64) if arm.selector == "mag_topk" else None

    ref_sq_sum = 0.0
    base_err_sq_sum = 0.0
    rest_err_sq_sum = 0.0
    n_blocks = 0

    for sb in token_pair_logits:
        # sb has shape (super_block_size, num_head, N, N)
        for sub_idx in range(sb.shape[0]):
            blk = sb[sub_idx]
            ref_bf16 = blk.to(torch.bfloat16)
            base_b, rest_b = quant_block_decdec_split(
                blk,
                v2,
                base_fmt=arm.base_fmt,
                res_fmt=arm.res_fmt,
            )
            base_blocks.append(base_b)
            if restored_blocks is not None:
                assert rest_b is not None
                restored_blocks.append(rest_b)

            # Level-2 valid-pair relative L2 error telemetry (computed block-by-block to keep VRAM tiny).
            ref_v = ref_bf16.float()[:, v2]
            diff_base = (base_b.float() - ref_bf16.float())[:, v2]
            ref_sq_sum += float((ref_v * ref_v).sum().item())
            base_err_sq_sum += float((diff_base * diff_base).sum().item())
            if rest_b is not None:
                diff_rest = (rest_b.float() - ref_bf16.float())[:, v2]
                rest_err_sq_sum += float((diff_rest * diff_rest).sum().item())

            if mag_accum is not None:
                err2 = ((ref_bf16.float() - base_b.float()) ** 2).mean(dim=0) * v2.to(torch.float32)
                if pad:
                    err2 = F.pad(err2, (0, pad, 0, pad), value=0.0)
                mag_accum += err2.view(nt, arm.tile_size, nt, arm.tile_size).sum(dim=(1, 3)).to(torch.float64)
            n_blocks += 1

    denom = math.sqrt(max(ref_sq_sum, 1e-30))
    return {
        "base_blocks": base_blocks,
        "restored_blocks": restored_blocks,
        "mag_scores": None if mag_accum is None else (mag_accum / max(1, n_blocks)).to(torch.float32),
        "level2_base_rel_l2": round(math.sqrt(base_err_sq_sum) / denom, 5),
        "level2_restored_rel_l2": None if restored_blocks is None else round(math.sqrt(rest_err_sq_sum) / denom, 5),
    }


@contextlib.contextmanager
def patch_diffusion_decdec(
    *,
    arm: Gate51Arm,
    cached_static: af3_diffusion.DiffusionStatic | None,
    decdec_cache: dict | None,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    num_samples: int,
    matched_frac: float | None,
    rand_seed: int,
    telemetry: dict,
):
    """Patch ``diffusion_static``, ``diffusion_head``, and ``diffusion_transformer`` for one Gate 51 arm.

    Zero edits to ``src/``. Reuses ``cached_static`` across arms without mutating it.
    For non-control arms, streams each block's ``[16, N, N]`` pair logits via ``pair_logit_blocks`` so
    only ONE block's merged tensor exists at a time (<256 MiB at N=2048).
    """
    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_dtrans = af3_diffusion.diffusion_transformer

    v2 = valid_2d.to(dtype=torch.bool)
    n = v2.shape[0]
    vt_grid = valid_tile_grid(v2, arm.tile_size)
    n_valid_tiles = int(vt_grid.sum().item())

    # Precompute static tile mask once for non-dynamic selectors (all / mag_topk / seq_diag / rand_tile)
    static_tile_mask: torch.Tensor | None = None
    target_frac = arm.default_frac if matched_frac is None else float(matched_frac)
    if arm.selector == "all":
        static_tile_mask = vt_grid
    elif arm.selector == "mag_topk":
        assert decdec_cache is not None and decdec_cache["mag_scores"] is not None
        static_tile_mask = select_topk_tiles(decdec_cache["mag_scores"], vt_grid, target_frac)
    elif arm.selector == "seq_diag":
        static_tile_mask = select_seq_diag_tiles(vt_grid, target_frac)
    elif arm.selector == "rand_tile":
        static_tile_mask = select_random_tiles(vt_grid, target_frac, seed=rand_seed)

    static_mask_2d: torch.Tensor | None = (
        None if static_tile_mask is None else expand_tile_mask(static_tile_mask, n, v2, arm.tile_size)
    )

    state: dict[str, object] = {
        "active_mask_2d": None,
        "fetch_full": False,
        "fetch_none": True,
        "call_idx": 0,
        "prev_centroids": {},  # sample_slot -> (N, 3) or (S, N, 3) centroids from prior denoised output
        "tok_valid": None,
    }
    low_sigma_tile_fracs: list[float] = []
    all_step_tile_fracs: list[float] = []
    low_sigma_pair_fracs: list[float] = []
    n_valid_pairs = int(v2.sum().item())
    high_sigma_calls = 0
    low_sigma_calls = 0

    def _wrapped_static(*args, **kwargs):
        if cached_static is not None:
            return cached_static
        return orig_static(*args, **kwargs)

    def _wrapped_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
        nonlocal high_sigma_calls, low_sigma_calls
        sigma = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        cidx = int(state["call_idx"])
        state["call_idx"] = cidx + 1
        slot = 0 if positions_noisy.ndim == 4 else (cidx % max(1, num_samples))

        if arm.base_fmt == "exact":
            return orig_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)

        prev_map: dict[int, torch.Tensor] = state["prev_centroids"]  # type: ignore[assignment]
        if arm.res_fmt == "none" or sigma > arm.sigma_cut:
            high_sigma_calls += 1
            state["fetch_none"] = True
            state["fetch_full"] = False
            state["active_mask_2d"] = None
            all_step_tile_fracs.append(0.0)
        else:
            low_sigma_calls += 1
            if arm.selector == "all":
                state["fetch_none"] = False
                state["fetch_full"] = True
                state["active_mask_2d"] = None
                low_sigma_tile_fracs.append(1.0)
                all_step_tile_fracs.append(1.0)
                low_sigma_pair_fracs.append(1.0)
            elif arm.selector == "geom_3d":
                assert arm.r_cut is not None
                if slot in prev_map and state["tok_valid"] is not None:
                    centroids = prev_map[slot]
                    tok_valid = state["tok_valid"]
                else:
                    centroids, tok_valid = token_centroids_3d(
                        positions_noisy, batch["pred_dense_atom_mask"], seq_mask
                    )
                    state["tok_valid"] = tok_valid
                tmask = compute_3d_contact_tile_mask(
                    centroids, tok_valid, r_cut=arm.r_cut, tile_size=arm.tile_size
                )
                t_frac = float((tmask & vt_grid).sum().item()) / max(1, n_valid_tiles)
                m2d = expand_tile_mask(tmask, n, v2, arm.tile_size)
                p_frac = float(m2d.sum().item()) / max(1, n_valid_pairs)
                state["fetch_none"] = t_frac == 0.0
                state["fetch_full"] = False
                state["active_mask_2d"] = m2d
                low_sigma_tile_fracs.append(t_frac)
                all_step_tile_fracs.append(t_frac)
                low_sigma_pair_fracs.append(p_frac)
            else:
                assert static_tile_mask is not None and static_mask_2d is not None
                t_frac = float((static_tile_mask & vt_grid).sum().item()) / max(1, n_valid_tiles)
                p_frac = float(static_mask_2d.sum().item()) / max(1, n_valid_pairs)
                state["fetch_none"] = False
                state["fetch_full"] = False
                state["active_mask_2d"] = static_mask_2d
                low_sigma_tile_fracs.append(t_frac)
                all_step_tile_fracs.append(t_frac)
                low_sigma_pair_fracs.append(p_frac)

        denoised = orig_head(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)
        # Cache clean denoised token centroids (tiny [N, 3] tensor) for next step's rigid-invariant 3D contact query.
        if arm.selector == "geom_3d":
            c_den, tv = token_centroids_3d(denoised, batch["pred_dense_atom_mask"], seq_mask)
            prev_map[slot] = c_den.detach()
            state["tok_valid"] = tv
        state["active_mask_2d"] = None
        return denoised

    def _wrapped_dtrans(p, act, mask, single_cond, pair_cond, **kwargs):
        if arm.base_fmt == "exact":
            return orig_dtrans(p, act, mask, single_cond, pair_cond, **kwargs)
        assert decdec_cache is not None
        base_blocks: list[torch.Tensor] = decdec_cache["base_blocks"]
        restored_blocks: list[torch.Tensor] | None = decdec_cache["restored_blocks"]
        num_head = int(kwargs.get("num_head", 16))
        fetch_none = bool(state["fetch_none"])
        fetch_full = bool(state["fetch_full"])
        m2d = state["active_mask_2d"]

        def _iter_blocks():
            for blk_idx, b_base in enumerate(base_blocks):
                if fetch_none or restored_blocks is None:
                    logits_blk = b_base
                elif fetch_full:
                    logits_blk = restored_blocks[blk_idx]
                else:
                    assert isinstance(m2d, torch.Tensor)
                    logits_blk = torch.where(m2d[None], restored_blocks[blk_idx], b_base)
                yield blk_idx * num_head, (blk_idx + 1) * num_head, logits_blk

        new_kwargs = dict(kwargs)
        new_kwargs["pair_logits"] = None
        new_kwargs["pair_act"] = None
        new_kwargs["query_band_rows"] = None
        new_kwargs["pair_logit_blocks"] = _iter_blocks()
        return orig_dtrans(p, act, mask, single_cond, pair_cond, **new_kwargs)

    af3_diffusion.diffusion_static = _wrapped_static
    af3_diffusion.diffusion_head = _wrapped_head
    af3_diffusion.diffusion_transformer = _wrapped_dtrans
    try:
        yield
    finally:
        af3_diffusion.diffusion_static = orig_static
        af3_diffusion.diffusion_head = orig_head
        af3_diffusion.diffusion_transformer = orig_dtrans

        gpu_bits = BASE_BITS_PER_ENTRY[arm.base_fmt]
        host_bits = RES_BITS_PER_ENTRY[arm.res_fmt]
        low_mean = statistics.mean(low_sigma_tile_fracs) if low_sigma_tile_fracs else 0.0
        low_max = max(low_sigma_tile_fracs) if low_sigma_tile_fracs else 0.0
        low_min = min(low_sigma_tile_fracs) if low_sigma_tile_fracs else 0.0
        all_mean = statistics.mean(all_step_tile_fracs) if all_step_tile_fracs else 0.0
        pair_mean = statistics.mean(low_sigma_pair_fracs) if low_sigma_pair_fracs else 0.0
        # Effective PCIe bytes moved over 200 steps as % of full BF16 HostStack streaming (16 b/entry x 100%).
        eff_pcie_pct = 100.0 if arm.base_fmt == "exact" else round(100.0 * all_mean * (host_bits / 16.0), 3)

        telemetry.update(
            {
                "base_fmt": arm.base_fmt,
                "res_fmt": arm.res_fmt,
                "selector": arm.selector,
                "sigma_cut": arm.sigma_cut,
                "r_cut": arm.r_cut,
                "tile_size": arm.tile_size,
                "coord_source": "prev_denoised" if arm.selector == "geom_3d" else None,
                "n_valid_tiles": n_valid_tiles,
                "high_sigma_calls": high_sigma_calls,
                "low_sigma_calls": low_sigma_calls,
                "low_sigma_tile_frac_mean": round(low_mean, 5),
                "low_sigma_tile_frac_min": round(low_min, 5),
                "low_sigma_tile_frac_max": round(low_max, 5),
                "low_sigma_pair_frac_mean": round(pair_mean, 5),
                "all_steps_tile_frac_mean": round(all_mean, 5),
                "gpu_base_bits_per_entry": gpu_bits,
                "host_res_bits_per_entry": host_bits,
                "eff_pcie_vs_bf16_pct": eff_pcie_pct,
                "matched_target_frac": None if arm.match_arm is None else round(target_frac, 5),
            }
        )
        if decdec_cache is not None:
            telemetry["level2_base_rel_l2"] = decdec_cache["level2_base_rel_l2"]
            telemetry["level2_restored_rel_l2"] = decdec_cache["level2_restored_rel_l2"]


def run_cached_trunk_once(
    model: Model,
    batch: dict,
    *,
    num_recycles: int,
    seed: int,
) -> dict:
    """Run clean BF16 trunk + distogram + static Diffusion build once per target with exact RNG snapshot."""
    device = batch["seq_mask"].device
    gathers = model.atom_gathers(batch)
    g = torch.Generator(device=device).manual_seed(seed)
    embeddings = model.run_trunk(batch, num_recycles=num_recycles, generator=g, gathers=gathers)
    rng_after_trunk = g.get_state().clone()
    distogram = model.distogram_head(batch, embeddings, return_distogram=False)
    band_rows = None if model.fast_policy is None else model.fast_policy.band_rows
    attn_backend = None if model.fast_policy is None else model.fast_policy.backend
    prefetch_depth = model.trunk_ops.copy.depth("diffusion")
    static = af3_diffusion.diffusion_static(
        model.diffusion_scope,
        batch,
        embeddings,
        use_conditioning=True,
        gathers=gathers,
        cache_pair_logits=True,
        keep_pair_cond=False,
        band_rows=band_rows,
        attention_backend=attn_backend,
        prefetch_depth=prefetch_depth,
    )
    return {
        "gathers": gathers,
        "embeddings": embeddings,
        "rng_after_trunk": rng_after_trunk,
        "distogram": distogram,
        "static": static,
    }


def run_diffusion_and_heads_from_cache(
    model: Model,
    batch: dict,
    trunk_cache: dict,
    *,
    num_samples: int,
    num_steps: int,
    draws: dict,
) -> dict:
    """Run diffusion sampling + confidence heads from cached trunk state, bit-identical to ``model(...)``."""
    device = batch["seq_mask"].device
    g_arm = torch.Generator(device=device)
    g_arm.set_state(trunk_cache["rng_after_trunk"])
    emb_arm = dict(trunk_cache["embeddings"])
    sampling = {
        "num_samples": num_samples,
        "num_steps": num_steps,
        "cache_pair_logits": True,
        "cache_pair_cond": True,
        "cache_static": True,
        **draws,
    }
    if trunk_cache["gathers"] is not None:
        sampling.setdefault("gathers", trunk_cache["gathers"])
    if sampling.get("draws") is None and sampling.get("generator") is None:
        sampling["generator"] = g_arm

    samples = model.sample_diffusion(batch, emb_arm, **sampling)
    confidence = model.confidence_heads(batch, emb_arm, samples["atom_positions"])
    output = {"diffusion_samples": samples, "distogram": trunk_cache["distogram"], **confidence}
    output.update(model.confidence_scores(batch, confidence))
    return output


def _fold_and_score_gate51_arm(
    *,
    model: Model,
    batch: dict,
    trunk_cache: dict,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    bucket: int,
    run_bucket: int,
    draws: dict,
    features_sha256: str | None,
    arm: Gate51Arm,
    matched_frac: float | None,
    tid: str,
    spec: dict[str, str],
    seed: int,
    num_samples: int,
    num_steps: int,
    out_dir: Path,
    repo: Path,
    data: Path,
    monlib: Path | None,
    monlib_sha: str | None,
) -> dict:
    af3_repo = repo / "benchmarks-models/alphafold3"
    af3_py = af3_repo / ".venv/bin/python"
    usalign = data / "tools/USalign/USalign"
    bundle = data / spec["bundle"]
    fold_input = data / spec["fold_input"]
    targets_tsv = data / spec["targets_tsv"]

    arm_dir = out_dir / f"{tid}_seed{seed}" / arm.name
    prog_dir = arm_dir / "streamfold" / tid
    raw_dir = prog_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_npz = raw_dir / f"{spec['name']}_seed-{seed}_output.npz"

    device = batch["seq_mask"].device
    t_quant0 = time.perf_counter()
    decdec_cache = None
    if arm.base_fmt != "exact":
        assert trunk_cache["static"].token_pair_logits is not None
        decdec_cache = prepare_decdec_cache(trunk_cache["static"].token_pair_logits, valid_2d, arm)
    quant_prep_s = round(time.perf_counter() - t_quant0, 2)

    telemetry: dict = {"quant_prep_s": quant_prep_s}
    rand_seed = 51000 + seed * 100 + sum(ord(ch) for ch in tid)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with patch_diffusion_decdec(
        arm=arm,
        cached_static=trunk_cache["static"],
        decdec_cache=decdec_cache,
        valid_2d=valid_2d,
        seq_mask=seq_mask,
        num_samples=num_samples,
        matched_frac=matched_frac,
        rand_seed=rand_seed,
        telemetry=telemetry,
    ):
        outputs = run_diffusion_and_heads_from_cache(
            model,
            batch,
            trunk_cache,
            num_samples=num_samples,
            num_steps=num_steps,
            draws=draws,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    diff_and_heads_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 3) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / GIB, 3) if device.type == "cuda" else 0.0

    arrays = output_arrays(outputs, run_bucket, bucket, model.params.identifier)
    save_outputs(out_npz, arrays)
    pos_key = "diffusion_samples/atom_positions"
    pos_finite = bool(np.isfinite(arrays[pos_key]).all()) if pos_key in arrays else True
    meta_sidecar = {
        "fold_input_sha256": hashlib.sha256(fold_input.read_bytes()).hexdigest(),
        "seed": seed,
        "bucket": bucket,
        "positions_finite": pos_finite,
        "arm": arm.name,
        "diff_and_heads_s": diff_and_heads_s,
    }
    if features_sha256:
        meta_sidecar["features_sha256"] = features_sha256
    out_npz.with_suffix(".json").write_text(json.dumps(meta_sidecar, indent=2) + "\n", encoding="utf-8")

    del outputs, arrays, decdec_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    (prog_dir / "job.txt").write_text(f"slurm_job={os.environ.get('SLURM_JOB_ID', 'local')}\n", encoding="utf-8")
    cpu_env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(af3_repo / "src"),
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
    }
    _run_cmd(
        [
            str(af3_py),
            str(repo / "benchmarks/fuse/write_mmcif.py"),
            "--af3-repo",
            str(af3_repo),
            "--fold-input",
            str(fold_input),
            "--features",
            str(bundle),
            "--results",
            str(raw_dir),
            "--output-dir",
            str(prog_dir),
            "--seeds",
            str(seed),
        ],
        cwd=repo,
        env=cpu_env,
        log=arm_dir / "write.log",
    )
    acc_csv = arm_dir / "accuracy.csv"
    single_tsv = arm_dir / f"{tid}.tsv"
    matched_lines = [
        ln for ln in targets_tsv.read_text(encoding="utf-8").splitlines() if ln.split() and ln.split()[0] == tid
    ]
    if not matched_lines:
        raise RuntimeError(f"target {tid} not found in {targets_tsv}")
    single_tsv.write_text("\n".join(matched_lines) + "\n", encoding="utf-8")
    _run_cmd(
        [
            str(af3_py),
            str(repo / "benchmarks/accuracy/score_structures.py"),
            "--root",
            str(arm_dir),
            "--targets",
            str(single_tsv),
            "--programs",
            "streamfold",
            "--residue-match",
            "align",
            "--reference-numbering",
            "label",
            "--usalign",
            str(usalign),
            "--csv",
            str(acc_csv),
            "--all-samples",
        ],
        cwd=repo,
        env=cpu_env,
        log=arm_dir / "score.log",
    )
    rows = _read_accuracy_csv(acc_csv)
    geom = None
    geom_error = None
    if monlib is not None and monlib.is_dir():
        try:
            geom = _score_geometry_rows(
                rows, repo=repo, data=data, monlib=monlib, monlib_sha=monlib_sha, out_dir=arm_dir
            )
        except RuntimeError as exc:
            lines = [ln for ln in str(exc).splitlines() if ln.strip()]
            geom_error = lines[-1] if lines else str(exc)

    top = next((r for r in rows if r["top_ranked"]), rows[0])
    geom_summary = None
    if geom:
        clashes = [geom[r["sample"]]["atom_pair_clashes"]["affected"] for r in rows]
        bonds = [geom[r["sample"]]["bond_distance_outliers"]["affected"] for r in rows]
        angles = [geom[r["sample"]]["bond_angle_outliers"]["affected"] for r in rows]
        geom_summary = {
            "mean_clashes": round(statistics.mean(clashes), 2),
            "max_clashes": max(clashes),
            "max_bond_outliers": max(bonds),
            "max_angle_outliers": max(angles),
            "per_sample": geom,
        }
    elif geom_error:
        geom_summary = {"skipped_reason": geom_error}

    return {
        "arm": arm.name,
        "positions_finite": pos_finite,
        "diff_and_heads_s": diff_and_heads_s,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "top_tm_score": top["tm_score"],
        "mean_tm_score": round(statistics.mean(r["tm_score"] for r in rows), 5),
        "top_lddt": top["lddt"],
        "mean_lddt": round(statistics.mean(r["lddt"] for r in rows), 5),
        "top_ranking_score": top["ranking_score"],
        "top_sample": top["sample"],
        "samples": rows,
        "geometry": geom_summary,
        "decdec_telemetry": telemetry,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument(
        "--monlib",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"),
    )
    ap.add_argument(
        "--monlib-sha256",
        default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c",
    )
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--targets", type=str, default="7NU0,R2,L1")
    ap.add_argument("--arms", type=str, default=",".join(GATE51_ARMS.keys()))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.replace(":", ",").split(",") if x.strip()]
    for t in target_list:
        if t not in TARGET_SPECS:
            raise ValueError(f"unknown target {t!r}; choices: {sorted(TARGET_SPECS)}")
    for a in arm_list:
        if a not in GATE51_ARMS:
            raise ValueError(f"unknown arm {a!r}; choices: {sorted(GATE51_ARMS)}")

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(5100)
        x = torch.randn((4, 64, 64), generator=g, dtype=torch.bfloat16) * 2.0
        v2 = (torch.arange(64) < 56)[:, None] & (torch.arange(64) < 56)[None, :]
        b_nv4, r_nv4 = quant_block_decdec_split(x, v2, base_fmt="nvfp4_1x16", res_fmt="int4_1x32")
        assert r_nv4 is not None
        denom = float(x.float()[:, v2].norm().item())
        payload = {
            "gate": "gate51_mx_decdec_diffusion_l",
            "mode": "dry-run",
            "commit": commit,
            "targets": target_list,
            "arms": arm_list,
            "dry": {
                "nvfp4_base_rel_l2": round(float((b_nv4.float() - x.float())[:, v2].norm().item()) / denom, 5),
                "nvfp4_plus_int4_res_rel_l2": round(float((r_nv4.float() - x.float())[:, v2].norm().item()) / denom, 5),
            },
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 51 dry-run] ok targets={target_list} arms={len(arm_list)} dry={payload['dry']}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "gate": "gate51_mx_decdec_diffusion_l",
        "level": "Level-2/Level-3 (cached BF16 trunk + Diffusion L MX-DecDEC accuracy, geometry, and tile fetch fraction)",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "targets_requested": target_list,
        "arms_requested": arm_list,
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 51] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)

    for tid in target_list:
        spec = TARGET_SPECS[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_valid = int(seq_mask.sum().item())

        torch.cuda.synchronize(device)
        t_trunk0 = time.perf_counter()
        trunk_cache = run_cached_trunk_once(model, batch, num_recycles=args.num_recycles, seed=args.seed)
        torch.cuda.synchronize(device)
        trunk_s = round(time.perf_counter() - t_trunk0, 2)
        print(f"\n[Gate 51 {tid}] cached clean BF16 trunk + static L (N={n_valid}, bucket={int(seq_mask.shape[0])}) in {trunk_s}s", flush=True)

        t_rec: dict = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_valid,
            "bucket": int(seq_mask.shape[0]),
            "cached_trunk_plus_static_s": trunk_s,
            "arms": {},
            "deltas_vs_control": {},
        }
        payload["targets"][tid] = t_rec

        for aname in arm_list:
            arm = GATE51_ARMS[aname]
            matched_frac = None
            if arm.match_arm is not None and arm.match_arm in t_rec["arms"]:
                matched_frac = float(t_rec["arms"][arm.match_arm]["decdec_telemetry"]["low_sigma_tile_frac_mean"])

            rec = _fold_and_score_gate51_arm(
                model=model,
                batch=batch,
                trunk_cache=trunk_cache,
                valid_2d=valid_2d,
                seq_mask=seq_mask,
                bucket=bucket,
                run_bucket=run_b,
                draws=draws,
                features_sha256=raw_payload.get("features_sha256"),
                arm=arm,
                matched_frac=matched_frac,
                tid=tid,
                spec=spec,
                seed=args.seed,
                num_samples=args.num_samples,
                num_steps=args.num_steps,
                out_dir=args.out_dir,
                repo=args.repo,
                data=args.data,
                monlib=args.monlib if args.monlib.is_dir() else None,
                monlib_sha=args.monlib_sha256,
            )
            t_rec["arms"][aname] = rec

            if "control_bf16" in t_rec["arms"] and aname != "control_bf16":
                ctrl = t_rec["arms"]["control_bf16"]
                t_rec["deltas_vs_control"][aname] = {
                    "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                    "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                    "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                    "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                    "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
                }

            tel = rec["decdec_telemetry"]
            g_str = ""
            if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
                gm = rec["geometry"]
                g_str = f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
            print(
                f"[Gate 51 {tid} {aname}] t={rec['diff_and_heads_s']}s topTM={rec['top_tm_score']:.4f} "
                f"meanLDDT={rec['mean_lddt']:.4f}{g_str} "
                f"lowTile={tel['low_sigma_tile_frac_mean']*100:.1f}% effPCIe={tel['eff_pcie_vs_bf16_pct']:.2f}%",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del trunk_cache, batch, padded_arrays, raw_payload
        torch.cuda.empty_cache()

    print(f"\n=== Gate 51 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
