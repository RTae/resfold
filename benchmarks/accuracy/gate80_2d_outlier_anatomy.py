"""Gate 80: Grounded LLM-Style 2D Outlier Anatomy & Multi-Seed L3 Aggregator for AF3 and Boltz-2.

Standalone diagnostic and multi-seed L3 scoring harness strictly outside ``src/``:
  1. **Axis 1 — Channel-Axis Outlier Anatomy (vs. 1D LLM methods):** Measures per-block
     ``mu[C]``, ``sigma[C]``, ``rms[C]``, excess kurtosis on ``(Z - mu)``, per-channel
     crest factor ``max(|Z - mu|) / sigma[C]``, DC dominance ``gamma_dc``, top-4/8/16
     energy fractions, cross-block channel persistence (Jaccard overlap), and controlled
     ``16x16`` tile INT4 relative L2 RMSE across 8 quantization schemes comparing raw 4-bit,
     LLM.int8()/DecDEC top-K channel FP16, SmoothQuant equalization, mean-peeling, and
     1D diagonal / covalent-band excision.
  2. **Axis 2 — 2D Spatial Outlier Anatomy:** Dissects valid pair entries across 6 spatial
     strata (``|i-j| == 0, 1, 2, 3..8, >8`` plus ``diag_tile_offdiag`` where
     ``(i // 16 == j // 16) & (i != j)``) to quantify covalent band spikes and exact
     ``16x16`` diagonal-tile scale leakage under ``mean_peel_i4`` vs. ``mean_peel_diag1d_i4``.
  3. **Axis 3 — Per-Sublayer Carry-Growth Anatomy:** Steps exact BF16 Pairformer blocks
     sublayer-by-sublayer (``trimul_out``, ``trimul_in``, ``triattn_start``, ``triattn_end``,
     ``pair_transition``) via ``src.stacks.gpu`` primitives, measuring per-sublayer ``de0``
     4-bit rounding residuals ``r_s``, adjacent cosine correlation ``cos(r_s, r_{s-1})``,
     and cumulative un-flushed carry growth ``||C_k|| / mean(||r_j||)`` vs. the ``sqrt(k)``
     random-walk baseline globally and on the covalent band ``1 <= |i-j| <= 2``.
  4. **Multi-Seed Paired L3 Aggregator (``--stage multiseed-score``):** 0-GPU BioIR/USalign/
     CCP4 MonLib + DockQ v2 scoring over ``seeds 1..K`` using a staging directory inside
     ``--out`` (preserving cached ``seed-1`` scores while never modifying ``--folds-dir``),
     reporting control resolution floors, paired deltas, and per-seed / paired-median verdicts.

Stages:
  - ``--stage check``: Pure-CPU verification on planted-outlier tensors, carry-growth regimes,
    explicit 5-sublayer parity against ``trunk_gpu._pairformer_iteration`` (AF3 & Boltz-2),
    and 3-seed paired aggregation.
  - ``--stage dry``: ``check`` plus trunk-hook install/restore, exception safety, unsupported
    model rejection, and ``--recycles-map`` parser checks.
  - ``--stage anatomy``: Real-weight GPU diagnostic pass across AF3 and Boltz-2.
  - ``--stage multiseed-score``: 0-GPU multi-seed L3 scoring and paired aggregation.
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
import shutil  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _patched_attrs,
    _query_gpu_stats,
)
from benchmarks.kernels import gate75_de0_pair_offload_trial as gate75  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops.weights import (  # noqa: E402
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
)
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights  # noqa: E402

# ------------------------------------------------------------------ Constants & Validators

MAIN_TRUNK_MIN_BLOCKS = 16
TILE_SPATIAL = gate75.TILE_SPATIAL  # 16
INT4_QMAX = gate75.INT4_QMAX  # 7.0
FP16_MAX = gate75.FP16_MAX  # 65504.0
SCALE_FLOOR = gate75.SCALE_FLOOR  # 1e-7
KURTOSIS_VAR_FLOOR = 1e-12
SIGMA_FLOOR = 1e-6

DEFAULT_CASES: tuple[str, ...] = ("2k_30gd", "n2624_9h1g")
DEFAULT_MULTISEED_ARMS: tuple[str, ...] = ("ctrl_bf16", "c1a_kahan_sublayer")
DEFAULT_SEEDS: tuple[int, ...] = (1, 2, 3)
DEFAULT_FOLDS_DIR = Path("/mnt/fuse4_data/tae/measure/runs/gate79_sg_pairformer/l3_folds")
VALID_STAGES: tuple[str, ...] = ("check", "dry", "anatomy", "multiseed-score")

SUBLAYER_NAMES: tuple[str, ...] = (
    "trimul_out",
    "trimul_in",
    "triattn_start",
    "triattn_end",
    "pair_transition",
)

SPATIAL_STRATA: tuple[str, ...] = (
    "d0_self",
    "d1_peptide",
    "d2_angle",
    "d3_8_local",
    "d_gt8_long",
    "diag_tile_offdiag",
)

AXIS1_SCHEMES: tuple[str, ...] = (
    "raw_i4",
    "llm_top8_ch_fp16",
    "llm_top16_ch_fp16",
    "mean_peel_i4",
    "mean_peel_smooth_i4",
    "mean_peel_top8_var_fp16",
    "mean_peel_diag1d_i4",
    "mean_peel_diag1d_band1_i4",
)

MULTISEED_METRICS: tuple[tuple[str, str], ...] = (
    ("tm_score", "TM"),
    ("lddt", "lDDT"),
    ("dockq_global", "DockQ"),
    ("clashes_top", "Clashes"),
    ("bond_outliers_top", "Bonds"),
    ("angle_outliers_top", "Angles"),
)


class _StopAfterPairformer(Exception):
    """Raised cleanly after the target main Pairformer pass completes during anatomy capture."""


def validate_models(models: Sequence[str]) -> list[str]:
    """Validate that only AF3 and Boltz-2 are requested (reject OpenFold3 or unknown models)."""
    out = [str(m) for m in models]
    if not out:
        raise ValueError(f"--models must specify at least one of {SUPPORTED_MODELS}")
    bad = [m for m in out if m not in SUPPORTED_MODELS]
    if bad:
        raise ValueError(f"unsupported model(s) {bad}; Gate 80 supports ONLY {SUPPORTED_MODELS}")
    return out


def validate_multiseed_arms(arms: Sequence[str]) -> list[str]:
    """Validate multi-seed arm names (accepting ``ctrl_bf16``/``control_bf16`` and Gate 79 arms)."""
    allowed = set(gate79.GATE79_ARM_MAP) | {"control_bf16"}
    out = [str(a) for a in arms]
    if not out:
        raise ValueError("--arms must specify at least one arm")
    bad = [a for a in out if a not in allowed]
    if bad:
        raise ValueError(f"unsupported arm(s) {bad}; expected subset of {sorted(allowed)}")
    return out


def normalize_arm_name(arm_raw: str) -> str:
    return "ctrl_bf16" if arm_raw in ("control_bf16", "ctrl_bf16") else str(arm_raw)


def parse_recycles_map(
    default_recycles: int,
    spec: str | None,
    models: Sequence[str],
) -> dict[str, int]:
    """Resolve per-model recycle count from ``--recycles`` and optional ``--recycles-map af3:0,boltz2:3``."""
    if int(default_recycles) < 0:
        raise ValueError(f"--recycles must be >= 0, got {default_recycles}")
    resolved = {m: int(default_recycles) for m in models}
    if not spec:
        return resolved
    for raw_item in spec.replace("+", ",").split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"invalid --recycles-map entry {item!r}; expected 'model:int'")
        m_name, val_str = (part.strip() for part in item.split(":", 1))
        if m_name not in SUPPORTED_MODELS:
            raise ValueError(f"unsupported model {m_name!r} in --recycles-map; expected one of {SUPPORTED_MODELS}")
        try:
            val = int(val_str)
        except ValueError as exc:
            raise ValueError(f"invalid recycle count {val_str!r} for model {m_name!r}") from exc
        if val < 0:
            raise ValueError(f"recycle count for {m_name!r} must be >= 0, got {val}")
        if m_name in resolved:
            resolved[m_name] = val
    return resolved


def _align_chunk_rows(chunk_rows: int) -> int:
    return max(TILE_SPATIAL, (int(chunk_rows) // TILE_SPATIAL) * TILE_SPATIAL)


def _mask_to_bool(
    mask: torch.Tensor | None,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor | None:
    if mask is None:
        return None
    m = mask.to(device=device)
    mb = m if m.dtype == torch.bool else (m > 0.5)
    if tuple(mb.shape) != tuple(shape):
        mb = mb.expand(shape)
    return mb


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _round_or_none(val: float | None, digits: int = 6) -> float | None:
    return None if val is None else round(float(val), digits)


# ------------------------------------------------------------------ Tile-16 INT4 & Pure-GPU Helpers


@torch.no_grad()
def quant_tile16_i4_chunk(
    x_f32: torch.Tensor,
    pm_sub: torch.Tensor | None,
    *,
    r0: int = 0,
    excise_width: int | None = None,
) -> torch.Tensor:
    """Symmetric ``16x16`` spatial-tile INT4 (``[-7, 7]`` + FP16 per-tile-per-channel scale) on one chunk.

    Matches ``gate75`` ``de0_i4_t16_c1`` tile geometry cleanly on arbitrary ``(d0, N, C)`` including
    non-16-multiple dimensions. Invalid pairs (``~pm_sub``) and optional excised bands
    (``|i - j| <= excise_width``) are zeroed BEFORE computing tile ``amax`` so padded tokens or
    excised diagonal entries never inflate scales. Pure GPU tensor ops (zero syncs).
    """
    if int(r0) % TILE_SPATIAL != 0:
        raise ValueError(f"r0={r0} must be a multiple of {TILE_SPATIAL}")
    d0, d1, c = (int(s) for s in x_f32.shape)
    dev = x_f32.device
    zeros = torch.zeros_like(x_f32)
    valid_x = torch.where(pm_sub.unsqueeze(-1), x_f32, zeros) if pm_sub is not None else x_f32

    excise_m: torch.Tensor | None = None
    if excise_width is not None:
        rows = torch.arange(int(r0), int(r0) + d0, device=dev)[:, None]
        cols = torch.arange(d1, device=dev)[None, :]
        excise_m = (rows - cols).abs() <= int(excise_width)
        if pm_sub is not None:
            excise_m = excise_m & pm_sub
        clean = torch.where(excise_m.unsqueeze(-1), zeros, valid_x)
    else:
        clean = valid_x

    pad_r = (-d0) % TILE_SPATIAL
    pad_c = (-d1) % TILE_SPATIAL
    xp = F.pad(clean, (0, 0, 0, pad_c, 0, pad_r)) if (pad_r or pad_c) else clean
    nt_r = xp.shape[0] // TILE_SPATIAL
    nt_c = xp.shape[1] // TILE_SPATIAL
    tiles = xp.view(nt_r, TILE_SPATIAL, nt_c, TILE_SPATIAL, c)

    amax = tiles.abs().amax(dim=(1, 3))  # [nt_r, nt_c, C]
    s_f16 = (amax / INT4_QMAX).clamp(max=FP16_MAX).to(torch.float16)
    s = s_f16.float()
    active = s > SCALE_FLOOR
    safe_s = torch.where(active, s, torch.ones_like(s))
    q_tiles = torch.where(
        active[:, None, :, None, :],
        torch.round((tiles / safe_s[:, None, :, None, :]).clamp(-INT4_QMAX, INT4_QMAX)),
        torch.zeros_like(tiles),
    )
    rec = (q_tiles * s[:, None, :, None, :]).reshape(nt_r * TILE_SPATIAL, nt_c * TILE_SPATIAL, c)[:d0, :d1]
    if excise_m is not None:
        rec = torch.where(excise_m.unsqueeze(-1), valid_x, rec)
    if pm_sub is not None:
        rec = torch.where(pm_sub.unsqueeze(-1), rec, zeros)
    return rec


@torch.no_grad()
def quant_tile16_i4(
    x: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
    *,
    excise_width: int | None = None,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Full-grid ``16x16`` spatial-tile INT4 quantizer over aligned row chunks (returns FP32)."""
    n = int(x.shape[0])
    dev = x.device
    pm = _mask_to_bool(pair_mask, (n, int(x.shape[1])), dev)
    band = _align_chunk_rows(chunk_rows)
    out = torch.empty(x.shape, device=dev, dtype=torch.float32)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        pm_s = pm[r0:r1] if pm is not None else None
        out[r0:r1].copy_(quant_tile16_i4_chunk(x[r0:r1].float(), pm_s, r0=r0, excise_width=excise_width))
    return out


@torch.no_grad()
def compute_masked_channel_mean(
    z: torch.Tensor,
    pair_mask: torch.Tensor | None,
    *,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Compute masked channel mean ``mu [C]`` (FP32) on ``z.device`` with ZERO CPU syncs."""
    n, _, c = (int(s) for s in z.shape)
    dev = z.device
    pm = _mask_to_bool(pair_mask, (n, n), dev)
    band = _align_chunk_rows(chunk_rows)
    acc = torch.zeros((c,), device=dev, dtype=torch.float64)
    cnt = torch.zeros((), device=dev, dtype=torch.float64)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        sub = z[r0:r1].float()
        if pm is not None:
            ms = pm[r0:r1]
            sub = torch.where(ms.unsqueeze(-1), sub, torch.zeros_like(sub))
            cnt = cnt + ms.sum(dtype=torch.float64)
        else:
            cnt = cnt + float((r1 - r0) * n)
        acc = acc + sub.sum(dim=(0, 1), dtype=torch.float64)
        del sub
    return (acc / cnt.clamp_min(1.0)).float()


@torch.no_grad()
def _de0_hi_reconstruct_chunk(
    res_f32: torch.Tensor,
    pm_sub: torch.Tensor | None,
    *,
    r0: int,
    use_triton: bool,
) -> torch.Tensor:
    """Pack/unpack ``de0`` hi-limb only via ``gate75`` (``C == 128``) or tile-16 generic fallback."""
    c = int(res_f32.shape[2])
    zeros = torch.zeros_like(res_f32)
    clean = torch.where(pm_sub.unsqueeze(-1), res_f32, zeros) if pm_sub is not None else res_f32
    if c == gate75.C_PAIR:
        band_bf16 = clean.to(torch.bfloat16)
        if use_triton and band_bf16.is_cuda and gate75._triton_available():
            pk = gate75.pack_de0_i4_t16_c1_triton(band_bf16, r0=r0, c0=0)
            rec = gate75.unpack_de0_i4_t16_c1_triton(pk, r0=r0, c0=0, include_lo=False).float()
        else:
            pk = gate75.pack_de0_i4_t16_c1_torch(band_bf16, r0=r0, c0=0)
            rec = gate75.unpack_de0_i4_t16_c1_torch(pk, r0=r0, c0=0, include_lo=False).float()
        del band_bf16, pk
    else:
        rec = quant_tile16_i4_chunk(clean.to(torch.bfloat16).float(), pm_sub, r0=r0, excise_width=0)
    if pm_sub is not None:
        rec = torch.where(pm_sub.unsqueeze(-1), rec, zeros)
    return rec


# ------------------------------------------------------------------ Axis 1 & Axis 2 Block Analyzer


@torch.no_grad()
def measure_block_axes12(
    z: torch.Tensor,
    pair_mask: torch.Tensor | None,
    *,
    block_idx: int,
    chunk_rows: int = 256,
) -> dict[str, Any]:
    """Measure Axis 1 (channel outliers & 8-scheme 4-bit RMSE) and Axis 2 (6 spatial strata) for one block.

    All chunked reductions stay strictly on ``z.device`` in FP64/FP32 tensors with ZERO per-chunk
    ``.item()`` or ``nonzero()`` syncs; a single bundled ``.cpu()`` transfer executes at block end.
    """
    if z.ndim != 3:
        raise ValueError(f"z must be 3D [N, N, C], got {tuple(z.shape)}")
    n, n_col, c = (int(s) for s in z.shape)
    if n != n_col:
        raise ValueError(f"z must be square [N, N, C], got {tuple(z.shape)}")
    dev = z.device
    pm = _mask_to_bool(pair_mask, (n, n), dev)
    band = _align_chunk_rows(chunk_rows)

    # Pass 1: mu[C], rms[C], valid_cnt (pure GPU FP64).
    sum_z = torch.zeros((c,), device=dev, dtype=torch.float64)
    sum_z2 = torch.zeros((c,), device=dev, dtype=torch.float64)
    valid_cnt = torch.zeros((), device=dev, dtype=torch.float64)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        sub = z[r0:r1].float()
        if pm is not None:
            ms = pm[r0:r1]
            sub = torch.where(ms.unsqueeze(-1), sub, torch.zeros_like(sub))
            valid_cnt = valid_cnt + ms.sum(dtype=torch.float64)
        else:
            valid_cnt = valid_cnt + float((r1 - r0) * n)
        sum_z = sum_z + sub.sum(dim=(0, 1), dtype=torch.float64)
        sum_z2 = sum_z2 + sub.square().sum(dim=(0, 1), dtype=torch.float64)
        del sub

    denom = valid_cnt.clamp_min(1.0)
    mu_t = (sum_z / denom).float()  # [C]
    rms_t = (sum_z2 / denom).clamp_min(0.0).sqrt().float()  # [C]

    # Pass 2: fluctuation sigma[C], excess kurtosis kurt[C], max(|Z - mu|) (pure GPU FP64/FP32).
    sum_d2 = torch.zeros((c,), device=dev, dtype=torch.float64)
    sum_d4 = torch.zeros((c,), device=dev, dtype=torch.float64)
    max_abs_d = torch.zeros((c,), device=dev, dtype=torch.float32)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        sub = z[r0:r1].float()
        d = sub - mu_t
        if pm is not None:
            d = torch.where(pm[r0:r1].unsqueeze(-1), d, torch.zeros_like(d))
        d2 = d.square()
        sum_d2 = sum_d2 + d2.sum(dim=(0, 1), dtype=torch.float64)
        sum_d4 = sum_d4 + d2.square().sum(dim=(0, 1), dtype=torch.float64)
        max_abs_d = torch.maximum(max_abs_d, d.abs().amax(dim=(0, 1)))
        del sub, d, d2

    var_t = sum_d2 / denom  # [C] float64
    sigma_t = var_t.clamp_min(0.0).sqrt().float()  # [C] float32
    var_clamped = var_t.clamp_min(KURTOSIS_VAR_FLOOR)
    kurt_t = (sum_d4 / denom) / (var_clamped * var_clamped) - 3.0  # [C] float64
    safe_sigma_t = sigma_t.clamp_min(SIGMA_FLOOR)
    crest_t = torch.where(sigma_t > SIGMA_FLOOR, max_abs_d / safe_sigma_t, torch.zeros_like(sigma_t))

    # Pass 3: 8-scheme 4-bit quantization RMSEs + Axis 2 6-stratum breakdown (pure GPU).
    err_raw_ch = torch.zeros((c,), device=dev, dtype=torch.float64)
    err_fp16_raw_ch = torch.zeros((c,), device=dev, dtype=torch.float64)
    err_mp_ch = torch.zeros((c,), device=dev, dtype=torch.float64)
    err_fp16_mp_ch = torch.zeros((c,), device=dev, dtype=torch.float64)
    err_mp_smooth_sq = torch.zeros((), device=dev, dtype=torch.float64)
    err_mp_diag1d_sq = torch.zeros((), device=dev, dtype=torch.float64)
    err_mp_band1_sq = torch.zeros((), device=dev, dtype=torch.float64)

    n_strata = len(SPATIAL_STRATA)
    st_pair_cnt = torch.zeros((n_strata,), device=dev, dtype=torch.float64)
    st_z_sq = torch.zeros((n_strata,), device=dev, dtype=torch.float64)
    st_d_sq = torch.zeros((n_strata,), device=dev, dtype=torch.float64)
    st_err_mp_sq = torch.zeros((n_strata,), device=dev, dtype=torch.float64)
    st_err_d1_sq = torch.zeros((n_strata,), device=dev, dtype=torch.float64)
    st_d_max_abs = torch.zeros((n_strata,), device=dev, dtype=torch.float32)

    col_idx = torch.arange(n, device=dev)
    col_tile = col_idx // TILE_SPATIAL

    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        pm_s = pm[r0:r1] if pm is not None else None
        zb = z[r0:r1].float()
        zeros_3d = torch.zeros_like(zb)
        if pm_s is not None:
            zb = torch.where(pm_s.unsqueeze(-1), zb, zeros_3d)
        d = zb - mu_t
        if pm_s is not None:
            d = torch.where(pm_s.unsqueeze(-1), d, zeros_3d)

        # 1) raw_i4 & exact FP16 raw (enables exact llm_top8_ch_fp16 & llm_top16_ch_fp16 per-channel composition).
        rec_raw = quant_tile16_i4_chunk(zb, pm_s, r0=r0, excise_width=None)
        err_raw_ch = err_raw_ch + (rec_raw - zb).square().sum(dim=(0, 1), dtype=torch.float64)
        del rec_raw
        rec_fp16_raw = zb.clamp(-FP16_MAX, FP16_MAX).to(torch.float16).float()
        err_fp16_raw_ch = err_fp16_raw_ch + (rec_fp16_raw - zb).square().sum(dim=(0, 1), dtype=torch.float64)
        del rec_fp16_raw

        # 2) mean_peel_i4 & exact FP16 mean-peeled (enables exact mean_peel_top8_var_fp16 composition).
        rec_mp_d = quant_tile16_i4_chunk(d, pm_s, r0=r0, excise_width=None)
        diff_mp = rec_mp_d - d
        err_mp_ch = err_mp_ch + diff_mp.square().sum(dim=(0, 1), dtype=torch.float64)
        rec_fp16_d = d.clamp(-FP16_MAX, FP16_MAX).to(torch.float16).float()
        err_fp16_mp_ch = err_fp16_mp_ch + (rec_fp16_d - d).square().sum(dim=(0, 1), dtype=torch.float64)
        del rec_mp_d, rec_fp16_d

        # 3) mean_peel_smooth_i4 (SmoothQuant-style per-channel equalization by sigma[C]).
        d_eq = d / safe_sigma_t
        rec_eq = quant_tile16_i4_chunk(d_eq, pm_s, r0=r0, excise_width=None) * safe_sigma_t
        err_mp_smooth_sq = err_mp_smooth_sq + (rec_eq - d).square().sum(dtype=torch.float64)
        del d_eq, rec_eq

        # 4) mean_peel_diag1d_i4 (excise |i-j| == 0 exact, c1a layout).
        rec_d1_d = quant_tile16_i4_chunk(d, pm_s, r0=r0, excise_width=0)
        diff_d1 = rec_d1_d - d
        err_mp_diag1d_sq = err_mp_diag1d_sq + diff_d1.square().sum(dtype=torch.float64)
        del rec_d1_d

        # 5) mean_peel_diag1d_band1_i4 (excise |i-j| <= 1 exact).
        rec_b1_d = quant_tile16_i4_chunk(d, pm_s, r0=r0, excise_width=1)
        err_mp_band1_sq = err_mp_band1_sq + (rec_b1_d - d).square().sum(dtype=torch.float64)
        del rec_b1_d

        # Axis 2: 6 spatial strata on this chunk (pure GPU reductions, zero nonzero/item syncs).
        rows = torch.arange(r0, r1, device=dev)
        dist = (rows[:, None] - col_idx[None, :]).abs()
        same_tile = (rows // TILE_SPATIAL)[:, None] == col_tile[None, :]
        strata_masks = (
            dist == 0,
            dist == 1,
            dist == 2,
            (dist >= 3) & (dist <= 8),
            dist > 8,
            same_tile & (dist > 0),
        )
        z_sq_2d = zb.square().sum(dim=-1, dtype=torch.float64)
        d_sq_2d = d.square().sum(dim=-1, dtype=torch.float64)
        emp_sq_2d = diff_mp.square().sum(dim=-1, dtype=torch.float64)
        ed1_sq_2d = diff_d1.square().sum(dim=-1, dtype=torch.float64)
        d_max_2d = d.abs().amax(dim=-1)
        zero_2d_f64 = torch.zeros_like(z_sq_2d)
        zero_2d_f32 = torch.zeros_like(d_max_2d)

        for s_idx, sm_raw in enumerate(strata_masks):
            sm = (sm_raw & pm_s) if pm_s is not None else sm_raw
            st_pair_cnt[s_idx] = st_pair_cnt[s_idx] + sm.sum(dtype=torch.float64)
            st_z_sq[s_idx] = st_z_sq[s_idx] + torch.where(sm, z_sq_2d, zero_2d_f64).sum(dtype=torch.float64)
            st_d_sq[s_idx] = st_d_sq[s_idx] + torch.where(sm, d_sq_2d, zero_2d_f64).sum(dtype=torch.float64)
            st_err_mp_sq[s_idx] = st_err_mp_sq[s_idx] + torch.where(sm, emp_sq_2d, zero_2d_f64).sum(dtype=torch.float64)
            st_err_d1_sq[s_idx] = st_err_d1_sq[s_idx] + torch.where(sm, ed1_sq_2d, zero_2d_f64).sum(dtype=torch.float64)
            st_d_max_abs[s_idx] = torch.maximum(st_d_max_abs[s_idx], torch.where(sm, d_max_2d, zero_2d_f32).amax())

        del zb, zeros_3d, d, diff_mp, diff_d1, z_sq_2d, d_sq_2d, emp_sq_2d, ed1_sq_2d, d_max_2d

    # Single bundled GPU -> CPU sync for the entire block.
    ch_pack = torch.stack(
        (
            mu_t.double(),
            sigma_t.double(),
            rms_t.double(),
            kurt_t,
            crest_t.double(),
            err_raw_ch,
            err_fp16_raw_ch,
            err_mp_ch,
            err_fp16_mp_ch,
            sum_z2,
            sum_d2,
        ),
        dim=0,
    ).cpu()
    scalar_pack = torch.stack(
        (valid_cnt, err_mp_smooth_sq, err_mp_diag1d_sq, err_mp_band1_sq), dim=0
    ).cpu().tolist()
    strata_pack = torch.stack(
        (st_pair_cnt, st_z_sq, st_d_sq, st_err_mp_sq, st_err_d1_sq, st_d_max_abs.double()), dim=0
    ).cpu()

    mu_list = ch_pack[0].tolist()
    sigma_list = ch_pack[1].tolist()
    rms_list = ch_pack[2].tolist()
    kurt_list = ch_pack[3].tolist()
    crest_list = ch_pack[4].tolist()
    err_raw_list = ch_pack[5].tolist()
    err_fp16_raw_list = ch_pack[6].tolist()
    err_mp_list = ch_pack[7].tolist()
    err_fp16_mp_list = ch_pack[8].tolist()
    z_sq_tot = float(ch_pack[9].sum().item())
    d_sq_tot = float(ch_pack[10].sum().item())

    valid_pairs = float(scalar_pack[0])
    err_smooth_sq_val = float(scalar_pack[1])
    err_diag1d_sq_val = float(scalar_pack[2])
    err_band1_sq_val = float(scalar_pack[3])

    mu_sq = [x * x for x in mu_list]
    sigma_sq = [x * x for x in sigma_list]
    mu_energy_tot = sum(mu_sq)
    sigma_energy_tot = sum(sigma_sq)

    mu_order = sorted(range(c), key=lambda idx: (-mu_sq[idx], idx))
    sigma_order = sorted(range(c), key=lambda idx: (-sigma_sq[idx], idx))
    rms_order = sorted(range(c), key=lambda idx: (-rms_list[idx], idx))

    def _top_frac(energies: list[float], order: list[int], total: float, k: int) -> float:
        if total <= 1e-30:
            return 0.0
        return sum(energies[idx] for idx in order[: min(k, c)]) / total

    gamma_dc = math.sqrt(mu_energy_tot) / max(math.sqrt(sigma_energy_tot), 1e-12)
    sigma_med = statistics.median(sigma_list) if sigma_list else 0.0
    sigma_max = max(sigma_list) if sigma_list else 0.0
    sigma_max_to_med = sigma_max / max(sigma_med, 1e-12) if sigma_med > 0.0 else 0.0
    rms_med = statistics.median(rms_list) if rms_list else 0.0
    rms_max_to_med = (max(rms_list) / max(rms_med, 1e-12)) if (rms_list and rms_med > 0.0) else 0.0

    top8_mu = mu_order[: min(8, c)]
    top8_sigma = sigma_order[: min(8, c)]
    top8_rms_set = set(rms_order[: min(8, c)])
    top16_rms_set = set(rms_order[: min(16, c)])
    top8_sigma_set = set(top8_sigma)

    scheme_err_sq: dict[str, float] = {
        "raw_i4": sum(err_raw_list),
        "llm_top8_ch_fp16": sum(
            err_fp16_raw_list[i] if i in top8_rms_set else err_raw_list[i] for i in range(c)
        ),
        "llm_top16_ch_fp16": sum(
            err_fp16_raw_list[i] if i in top16_rms_set else err_raw_list[i] for i in range(c)
        ),
        "mean_peel_i4": sum(err_mp_list),
        "mean_peel_smooth_i4": err_smooth_sq_val,
        "mean_peel_top8_var_fp16": sum(
            err_fp16_mp_list[i] if i in top8_sigma_set else err_mp_list[i] for i in range(c)
        ),
        "mean_peel_diag1d_i4": err_diag1d_sq_val,
        "mean_peel_diag1d_band1_i4": err_band1_sq_val,
    }
    z_norm = math.sqrt(max(z_sq_tot, 1e-30))
    d_norm = math.sqrt(max(d_sq_tot, 1e-30))
    scheme_rel_l2 = {k: round(math.sqrt(max(v, 0.0)) / z_norm, 6) for k, v in scheme_err_sq.items()}
    scheme_fluct_rel_l2 = {k: round(math.sqrt(max(v, 0.0)) / d_norm, 6) for k, v in scheme_err_sq.items()}

    axis1_doc: dict[str, Any] = {
        "valid_pairs": int(round(valid_pairs)),
        "gamma_dc": round(gamma_dc, 4),
        "mu_l2_norm": round(math.sqrt(mu_energy_tot), 5),
        "sigma_l2_norm": round(math.sqrt(sigma_energy_tot), 5),
        "mu_top4_energy_frac": round(_top_frac(mu_sq, mu_order, mu_energy_tot, 4), 5),
        "mu_top8_energy_frac": round(_top_frac(mu_sq, mu_order, mu_energy_tot, 8), 5),
        "mu_top16_energy_frac": round(_top_frac(mu_sq, mu_order, mu_energy_tot, 16), 5),
        "sigma_max_to_med": round(sigma_max_to_med, 4),
        "rms_max_to_med": round(rms_max_to_med, 4),
        "sigma_top4_energy_frac": round(_top_frac(sigma_sq, sigma_order, sigma_energy_tot, 4), 5),
        "sigma_top8_energy_frac": round(_top_frac(sigma_sq, sigma_order, sigma_energy_tot, 8), 5),
        "sigma_top16_energy_frac": round(_top_frac(sigma_sq, sigma_order, sigma_energy_tot, 16), 5),
        "kurtosis_med": round(float(statistics.median(kurt_list)), 4),
        "kurtosis_max": round(float(max(kurt_list)), 4),
        "num_channels_kurt_gt_10": int(sum(1 for k in kurt_list if k > 10.0)),
        "max_abs_over_sigma_med": round(float(statistics.median(crest_list)), 4),
        "max_abs_over_sigma_max": round(float(max(crest_list)), 4),
        "top8_mu_channels": top8_mu,
        "top8_sigma_channels": top8_sigma,
        "scheme_rel_l2_rmse": scheme_rel_l2,
        "scheme_fluct_rel_l2_rmse": scheme_fluct_rel_l2,
        "raw_to_mean_peel_ratio": round(
            math.sqrt(max(scheme_err_sq["raw_i4"], 0.0))
            / max(math.sqrt(max(scheme_err_sq["mean_peel_i4"], 0.0)), 1e-12),
            4,
        ),
        "llm_top8_to_mean_peel_ratio": round(
            math.sqrt(max(scheme_err_sq["llm_top8_ch_fp16"], 0.0))
            / max(math.sqrt(max(scheme_err_sq["mean_peel_i4"], 0.0)), 1e-12),
            4,
        ),
        "mean_peel_to_diag1d_ratio": round(
            math.sqrt(max(scheme_err_sq["mean_peel_i4"], 0.0))
            / max(math.sqrt(max(scheme_err_sq["mean_peel_diag1d_i4"], 0.0)), 1e-12),
            4,
        ),
    }

    # Axis 2 strata dictionary.
    strata_doc: dict[str, Any] = {}
    vc_safe = max(valid_pairs, 1.0)
    for s_idx, s_name in enumerate(SPATIAL_STRATA):
        pc = float(strata_pack[0, s_idx].item())
        z_sq_s = float(strata_pack[1, s_idx].item())
        d_sq_s = float(strata_pack[2, s_idx].item())
        emp_sq_s = float(strata_pack[3, s_idx].item())
        ed1_sq_s = float(strata_pack[4, s_idx].item())
        d_max_s = float(strata_pack[5, s_idx].item())
        elems = pc * float(c)
        if pc > 0.0:
            z_rms_s = math.sqrt(max(z_sq_s, 0.0) / elems)
            d_rms_s = math.sqrt(max(d_sq_s, 0.0) / elems)
            z_n_s = math.sqrt(max(z_sq_s, 1e-30))
            d_n_s = math.sqrt(max(d_sq_s, 1e-30))
            rel_mp = math.sqrt(max(emp_sq_s, 0.0)) / z_n_s
            rel_d1 = math.sqrt(max(ed1_sq_s, 0.0)) / z_n_s
            fluct_mp = math.sqrt(max(emp_sq_s, 0.0)) / d_n_s
            fluct_d1 = math.sqrt(max(ed1_sq_s, 0.0)) / d_n_s
        else:
            z_rms_s = d_rms_s = 0.0
            rel_mp = rel_d1 = fluct_mp = fluct_d1 = None
        strata_doc[s_name] = {
            "pair_count": int(round(pc)),
            "pair_frac": round(pc / vc_safe, 6),
            "z_rms": round(z_rms_s, 5),
            "z_centered_rms": round(d_rms_s, 5),
            "z_centered_max_abs": round(d_max_s, 5),
            "rel_rmse_mean_peel_i4": _round_or_none(rel_mp, 6),
            "rel_rmse_mean_peel_diag1d_i4": _round_or_none(rel_d1, 6),
            "fluct_rel_rmse_mean_peel_i4": _round_or_none(fluct_mp, 6),
            "fluct_rel_rmse_mean_peel_diag1d_i4": _round_or_none(fluct_d1, 6),
        }

    dt_mp = strata_doc["diag_tile_offdiag"]["rel_rmse_mean_peel_i4"]
    dt_d1 = strata_doc["diag_tile_offdiag"]["rel_rmse_mean_peel_diag1d_i4"]
    leakage_ratio = (
        round(float(dt_mp) / max(float(dt_d1), 1e-12), 4)
        if (dt_mp is not None and dt_d1 is not None and float(dt_d1) > 0.0)
        else None
    )
    long_c_rms = float(strata_doc["d_gt8_long"]["z_centered_rms"])
    long_z_rms = float(strata_doc["d_gt8_long"]["z_rms"])
    axis2_doc: dict[str, Any] = {
        "strata": strata_doc,
        "diag_tile_leakage_ratio": leakage_ratio,
        "d0_to_long_centered_rms_ratio": (
            round(float(strata_doc["d0_self"]["z_centered_rms"]) / max(long_c_rms, 1e-12), 4)
            if long_c_rms > 0.0
            else None
        ),
        "d1_to_long_centered_rms_ratio": (
            round(float(strata_doc["d1_peptide"]["z_centered_rms"]) / max(long_c_rms, 1e-12), 4)
            if long_c_rms > 0.0
            else None
        ),
        "d2_to_long_centered_rms_ratio": (
            round(float(strata_doc["d2_angle"]["z_centered_rms"]) / max(long_c_rms, 1e-12), 4)
            if long_c_rms > 0.0
            else None
        ),
        "d0_to_long_raw_rms_ratio": (
            round(float(strata_doc["d0_self"]["z_rms"]) / max(long_z_rms, 1e-12), 4)
            if long_z_rms > 0.0
            else None
        ),
    }
    return {"block": int(block_idx), "axis1": axis1_doc, "axis2": axis2_doc}


# ------------------------------------------------------------------ Axis 3: Explicit Sublayers & Carry Growth


class _SublayerCarryTracker:
    """Memory-safe per-block sublayer carry-growth tracker (``r_prev`` BF16 + ``C_cum`` FP32).

    All per-chunk reductions stay strictly on device in FP64 with a single CPU sync per sublayer.
    """

    def __init__(self, shape: tuple[int, int, int], device: torch.device) -> None:
        self.n, self.n_col, self.c = (int(s) for s in shape)
        if self.n != self.n_col:
            raise ValueError(f"expected square [N, N, C], got {shape}")
        self.device = device
        self.r_prev = torch.empty(shape, device=device, dtype=torch.bfloat16)
        self.c_cum = torch.empty(shape, device=device, dtype=torch.float32)
        self._col_idx = torch.arange(self.n, device=device)
        self._step = 0
        self._r_norms_off: list[float] = []
        self._r_norms_cov12: list[float] = []

    def reset_block(self) -> None:
        self.c_cum.zero_()
        self._step = 0
        self._r_norms_off = []
        self._r_norms_cov12 = []

    def close(self) -> None:
        self.r_prev = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
        self.c_cum = torch.empty((0,), device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def observe_sublayer(
        self,
        z_before: torch.Tensor,
        z_after: torch.Tensor,
        mu_before: torch.Tensor,
        mu_after: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        sublayer_name: str,
        use_triton: bool,
        chunk_rows: int = 256,
    ) -> dict[str, Any]:
        """Compute ``de0`` hi-limb rounding residual ``r_s``, cosine with ``r_{s-1}``, and ``C_k`` growth."""
        pm = _mask_to_bool(pair_mask, (self.n, self.n), self.device)
        band = _align_chunk_rows(chunk_rows)
        has_prev = self._step > 0

        # 0: delta_sq_off, 1: zbc_sq_off, 2: zac_sq_off, 3: r_sq_off, 4: c_sq_off, 5: dot_off, 6: rp_sq_off
        # 7: delta_sq_cov, 8: zbc_sq_cov, 9: zac_sq_cov, 10: r_sq_cov, 11: c_sq_cov, 12: dot_cov, 13: rp_sq_cov
        # 14: delta_sq_all, 15: zbc_sq_all
        acc = torch.zeros((16,), device=self.device, dtype=torch.float64)

        for r0 in range(0, self.n, band):
            r1 = min(r0 + band, self.n)
            pm_s = pm[r0:r1] if pm is not None else None
            rows = torch.arange(r0, r1, device=self.device)
            dist = (rows[:, None] - self._col_idx[None, :]).abs()
            m_off = (dist > 0) & pm_s if pm_s is not None else (dist > 0)
            m_cov = ((dist >= 1) & (dist <= 2)) & pm_s if pm_s is not None else ((dist >= 1) & (dist <= 2))

            zb = z_before[r0:r1].float()
            za = z_after[r0:r1].float()
            dl = za - zb
            zbc = zb - mu_before
            zac = za - mu_after
            zeros_3d = torch.zeros_like(za)
            if pm_s is not None:
                m_all_3 = pm_s.unsqueeze(-1)
                dl = torch.where(m_all_3, dl, zeros_3d)
                zbc = torch.where(m_all_3, zbc, zeros_3d)
                zac = torch.where(m_all_3, zac, zeros_3d)

            rec_hi = _de0_hi_reconstruct_chunk(zac, pm_s, r0=r0, use_triton=use_triton)
            r_sub = torch.where(m_off.unsqueeze(-1), zac - rec_hi, zeros_3d)
            self.c_cum[r0:r1].add_(r_sub)
            c_sub = self.c_cum[r0:r1]

            dl_sq_2d = dl.square().sum(dim=-1, dtype=torch.float64)
            zbc_sq_2d = zbc.square().sum(dim=-1, dtype=torch.float64)
            zac_sq_2d = zac.square().sum(dim=-1, dtype=torch.float64)
            r_sq_2d = r_sub.square().sum(dim=-1, dtype=torch.float64)
            c_sq_2d = c_sub.square().sum(dim=-1, dtype=torch.float64)
            zero_2d = torch.zeros_like(dl_sq_2d)

            acc[14] = acc[14] + dl_sq_2d.sum(dtype=torch.float64)
            acc[15] = acc[15] + zbc_sq_2d.sum(dtype=torch.float64)

            acc[0] = acc[0] + torch.where(m_off, dl_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[1] = acc[1] + torch.where(m_off, zbc_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[2] = acc[2] + torch.where(m_off, zac_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[3] = acc[3] + r_sq_2d.sum(dtype=torch.float64)
            acc[4] = acc[4] + torch.where(m_off, c_sq_2d, zero_2d).sum(dtype=torch.float64)

            acc[7] = acc[7] + torch.where(m_cov, dl_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[8] = acc[8] + torch.where(m_cov, zbc_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[9] = acc[9] + torch.where(m_cov, zac_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[10] = acc[10] + torch.where(m_cov, r_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[11] = acc[11] + torch.where(m_cov, c_sq_2d, zero_2d).sum(dtype=torch.float64)

            if has_prev:
                rp = self.r_prev[r0:r1].float()
                dot_2d = (r_sub * rp).sum(dim=-1, dtype=torch.float64)
                rp_sq_2d = rp.square().sum(dim=-1, dtype=torch.float64)
                acc[5] = acc[5] + torch.where(m_off, dot_2d, zero_2d).sum(dtype=torch.float64)
                acc[6] = acc[6] + torch.where(m_off, rp_sq_2d, zero_2d).sum(dtype=torch.float64)
                acc[12] = acc[12] + torch.where(m_cov, dot_2d, zero_2d).sum(dtype=torch.float64)
                acc[13] = acc[13] + torch.where(m_cov, rp_sq_2d, zero_2d).sum(dtype=torch.float64)
                del rp, dot_2d, rp_sq_2d

            self.r_prev[r0:r1].copy_(r_sub.to(torch.bfloat16))
            del zb, za, dl, zbc, zac, zeros_3d, rec_hi, r_sub
            del dl_sq_2d, zbc_sq_2d, zac_sq_2d, r_sq_2d, c_sq_2d, zero_2d

        return self._finalize_step(acc.cpu().tolist(), sublayer_name=sublayer_name, has_prev=has_prev)

    @torch.no_grad()
    def observe_given_residual(
        self,
        r_tensor: torch.Tensor,
        z_centered: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        sublayer_name: str,
        delta: torch.Tensor | None = None,
        chunk_rows: int = 256,
    ) -> dict[str, Any]:
        """Feed an explicit residual tensor ``r_s`` directly into the same carry-growth accumulator (for checks)."""
        pm = _mask_to_bool(pair_mask, (self.n, self.n), self.device)
        band = _align_chunk_rows(chunk_rows)
        has_prev = self._step > 0
        acc = torch.zeros((16,), device=self.device, dtype=torch.float64)

        for r0 in range(0, self.n, band):
            r1 = min(r0 + band, self.n)
            pm_s = pm[r0:r1] if pm is not None else None
            rows = torch.arange(r0, r1, device=self.device)
            dist = (rows[:, None] - self._col_idx[None, :]).abs()
            m_off = (dist > 0) & pm_s if pm_s is not None else (dist > 0)
            m_cov = ((dist >= 1) & (dist <= 2)) & pm_s if pm_s is not None else ((dist >= 1) & (dist <= 2))

            zac = z_centered[r0:r1].float()
            zeros_3d = torch.zeros_like(zac)
            if pm_s is not None:
                zac = torch.where(pm_s.unsqueeze(-1), zac, zeros_3d)
            r_sub = torch.where(m_off.unsqueeze(-1), r_tensor[r0:r1].float(), zeros_3d)
            self.c_cum[r0:r1].add_(r_sub)
            c_sub = self.c_cum[r0:r1]

            dl_sq_2d = (
                torch.where(pm_s.unsqueeze(-1), delta[r0:r1].float(), zeros_3d).square().sum(dim=-1, dtype=torch.float64)
                if (delta is not None and pm_s is not None)
                else (
                    delta[r0:r1].float().square().sum(dim=-1, dtype=torch.float64)
                    if delta is not None
                    else torch.zeros((r1 - r0, self.n), device=self.device, dtype=torch.float64)
                )
            )
            zac_sq_2d = zac.square().sum(dim=-1, dtype=torch.float64)
            r_sq_2d = r_sub.square().sum(dim=-1, dtype=torch.float64)
            c_sq_2d = c_sub.square().sum(dim=-1, dtype=torch.float64)
            zero_2d = torch.zeros_like(zac_sq_2d)

            acc[14] = acc[14] + dl_sq_2d.sum(dtype=torch.float64)
            acc[15] = acc[15] + zac_sq_2d.sum(dtype=torch.float64)
            acc[0] = acc[0] + torch.where(m_off, dl_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[1] = acc[1] + torch.where(m_off, zac_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[2] = acc[2] + torch.where(m_off, zac_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[3] = acc[3] + r_sq_2d.sum(dtype=torch.float64)
            acc[4] = acc[4] + torch.where(m_off, c_sq_2d, zero_2d).sum(dtype=torch.float64)

            acc[7] = acc[7] + torch.where(m_cov, dl_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[8] = acc[8] + torch.where(m_cov, zac_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[9] = acc[9] + torch.where(m_cov, zac_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[10] = acc[10] + torch.where(m_cov, r_sq_2d, zero_2d).sum(dtype=torch.float64)
            acc[11] = acc[11] + torch.where(m_cov, c_sq_2d, zero_2d).sum(dtype=torch.float64)

            if has_prev:
                rp = self.r_prev[r0:r1].float()
                dot_2d = (r_sub * rp).sum(dim=-1, dtype=torch.float64)
                rp_sq_2d = rp.square().sum(dim=-1, dtype=torch.float64)
                acc[5] = acc[5] + torch.where(m_off, dot_2d, zero_2d).sum(dtype=torch.float64)
                acc[6] = acc[6] + torch.where(m_off, rp_sq_2d, zero_2d).sum(dtype=torch.float64)
                acc[12] = acc[12] + torch.where(m_cov, dot_2d, zero_2d).sum(dtype=torch.float64)
                acc[13] = acc[13] + torch.where(m_cov, rp_sq_2d, zero_2d).sum(dtype=torch.float64)
            self.r_prev[r0:r1].copy_(r_sub.to(torch.bfloat16))

        return self._finalize_step(acc.cpu().tolist(), sublayer_name=sublayer_name, has_prev=has_prev)

    def _finalize_step(self, vals: list[float], *, sublayer_name: str, has_prev: bool) -> dict[str, Any]:
        self._step += 1
        k = self._step

        def _build_region(offset: int, norm_hist: list[float]) -> dict[str, Any]:
            dl_sq, zbc_sq, zac_sq, r_sq, c_sq, dot_v, rp_sq = vals[offset : offset + 7]
            dl_n = math.sqrt(max(dl_sq, 0.0))
            zbc_n = math.sqrt(max(zbc_sq, 0.0))
            zac_n = math.sqrt(max(zac_sq, 0.0))
            r_n = math.sqrt(max(r_sq, 0.0))
            c_n = math.sqrt(max(c_sq, 0.0))
            rp_n = math.sqrt(max(rp_sq, 0.0))
            norm_hist.append(r_n)
            mean_r_n = statistics.fmean(norm_hist)
            cos_prev: float | None = None
            if has_prev and r_n > 1e-12 and rp_n > 1e-12:
                cos_prev = max(-1.0, min(1.0, dot_v / (r_n * rp_n)))
            return {
                "delta_rel_rms": round(dl_n / max(zbc_n, 1e-12), 6) if zbc_n > 0.0 else 0.0,
                "r_rel_rms": round(r_n / max(zac_n, 1e-12), 6) if zac_n > 0.0 else 0.0,
                "cos_with_prev_r": _round_or_none(cos_prev, 5),
                "cum_carry_ratio": round(c_n / max(mean_r_n, 1e-12), 5) if mean_r_n > 0.0 else 0.0,
                "cum_carry_vs_sqrt_k": round((c_n / max(mean_r_n, 1e-12)) / math.sqrt(float(k)), 5)
                if mean_r_n > 0.0
                else 0.0,
                "cum_carry_rel_rms": round(c_n / max(zac_n, 1e-12), 6) if zac_n > 0.0 else 0.0,
            }

        reg_off = _build_region(0, self._r_norms_off)
        reg_cov = _build_region(7, self._r_norms_cov12)
        dl_all_n = math.sqrt(max(vals[14], 0.0))
        zbc_all_n = math.sqrt(max(vals[15], 0.0))
        return {
            "step": k,
            "sublayer": sublayer_name,
            "sqrt_k": round(math.sqrt(float(k)), 5),
            "delta_rel_rms_all_valid": round(dl_all_n / max(zbc_all_n, 1e-12), 6) if zbc_all_n > 0.0 else 0.0,
            "all_offdiag": reg_off,
            "covalent_band12": reg_cov,
        }


def summarize_block_carry(sublayers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Extract ``c1b`` pre-flush peak (``k=3``), full-block ``k=5`` carry ratio, and mean cosine per block."""
    by_step = {int(s["step"]): s for s in sublayers}
    s3 = by_step.get(3)
    s5 = by_step.get(5)
    cos_off = [
        float(s["all_offdiag"]["cos_with_prev_r"])
        for s in sublayers
        if s["all_offdiag"].get("cos_with_prev_r") is not None
    ]
    cos_cov = [
        float(s["covalent_band12"]["cos_with_prev_r"])
        for s in sublayers
        if s["covalent_band12"].get("cos_with_prev_r") is not None
    ]
    return {
        "sublayers": list(sublayers),
        "mean_cos_with_prev_r_all_offdiag": round(statistics.fmean(cos_off), 5) if cos_off else None,
        "mean_cos_with_prev_r_cov12": round(statistics.fmean(cos_cov), 5) if cos_cov else None,
        "c1b_preflush_k3_all_offdiag_ratio": s3["all_offdiag"]["cum_carry_ratio"] if s3 else None,
        "c1b_preflush_k3_cov12_ratio": s3["covalent_band12"]["cum_carry_ratio"] if s3 else None,
        "c1b_preflush_k3_all_offdiag_rel_rms": s3["all_offdiag"]["cum_carry_rel_rms"] if s3 else None,
        "c1b_preflush_k3_cov12_rel_rms": s3["covalent_band12"]["cum_carry_rel_rms"] if s3 else None,
        "c1b_preflush_k3_vs_sqrt3_all_offdiag": s3["all_offdiag"]["cum_carry_vs_sqrt_k"] if s3 else None,
        "c1b_preflush_k3_vs_sqrt3_cov12": s3["covalent_band12"]["cum_carry_vs_sqrt_k"] if s3 else None,
        "full_block_k5_all_offdiag_ratio": s5["all_offdiag"]["cum_carry_ratio"] if s5 else None,
        "full_block_k5_cov12_ratio": s5["covalent_band12"]["cum_carry_ratio"] if s5 else None,
        "full_block_k5_all_offdiag_rel_rms": s5["all_offdiag"]["cum_carry_rel_rms"] if s5 else None,
        "full_block_k5_cov12_rel_rms": s5["covalent_band12"]["cum_carry_rel_rms"] if s5 else None,
        "full_block_k5_vs_sqrt5_all_offdiag": s5["all_offdiag"]["cum_carry_vs_sqrt_k"] if s5 else None,
        "full_block_k5_vs_sqrt5_cov12": s5["covalent_band12"]["cum_carry_vs_sqrt_k"] if s5 else None,
    }


@torch.no_grad()
def step_pairformer_block_explicit(
    w: PairformerBlockWeights,
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    single_act: torch.Tensor | None,
    seq_mask: torch.Tensor | None,
    policy: FastPolicy,
    conventions: Any,
    extra_logit_bias: torch.Tensor | None = None,
    *,
    carry_tracker: _SublayerCarryTracker | None = None,
    z_before_buf: torch.Tensor | None = None,
    use_triton: bool = True,
    chunk_rows: int = 256,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any] | None]:
    """Execute one exact BF16 Pairformer block via explicit ``trunk_gpu`` sublayer calls.

    Bit-identical to ``trunk_gpu._pairformer_iteration`` for both ``AF3_TRUNK_CONVENTIONS`` and
    ``BOLTZ2_TRUNK_CONVENTIONS``, while optionally capturing Axis 3 carry-growth metrics after each
    of the 5 pair sublayers (``trimul_out``, ``trimul_in``, ``triattn_start``, ``triattn_end``,
    ``pair_transition``).
    """
    sublayer_fns: tuple[tuple[str, Callable[[], Any]], ...] = (
        (
            "trimul_out",
            lambda: trunk_gpu.triangle_multiplication(
                w.pair.triangle_multiplication_outgoing,
                act,
                pair_mask,
                outgoing=True,
                policy=policy,
                conventions=conventions,
            ),
        ),
        (
            "trimul_in",
            lambda: trunk_gpu.triangle_multiplication(
                w.pair.triangle_multiplication_incoming,
                act,
                pair_mask,
                outgoing=False,
                policy=policy,
                conventions=conventions,
            ),
        ),
        (
            "triattn_start",
            lambda: trunk_gpu.triangle_attention(
                w.pair.triangle_attention_starting,
                act,
                pair_mask,
                transpose=False,
                policy=policy,
                conventions=conventions,
            ),
        ),
        (
            "triattn_end",
            lambda: trunk_gpu.triangle_attention(
                w.pair.triangle_attention_ending,
                act,
                pair_mask,
                transpose=True,
                policy=policy,
                conventions=conventions,
            ),
        ),
        (
            "pair_transition",
            lambda: trunk_gpu.transition(w.pair.pair_transition, act, policy, conventions),
        ),
    )

    axis3_summary: dict[str, Any] | None = None
    if carry_tracker is not None:
        carry_tracker.reset_block()
        z_buf = torch.empty_like(act) if z_before_buf is None else z_before_buf
        mu_cur = compute_masked_channel_mean(act, pair_mask, chunk_rows=chunk_rows)
        sub_recs: list[dict[str, Any]] = []
        for s_name, s_fn in sublayer_fns:
            z_buf.copy_(act)
            s_fn()
            mu_next = compute_masked_channel_mean(act, pair_mask, chunk_rows=chunk_rows)
            rec = carry_tracker.observe_sublayer(
                z_buf,
                act,
                mu_cur,
                mu_next,
                pair_mask,
                sublayer_name=s_name,
                use_triton=use_triton,
                chunk_rows=chunk_rows,
            )
            sub_recs.append(rec)
            mu_cur = mu_next
        if z_before_buf is None:
            del z_buf
        axis3_summary = summarize_block_carry(sub_recs)
    else:
        for _, s_fn in sublayer_fns:
            s_fn()

    # Exact single-track update matching src/stacks/gpu.py:_pairformer_iteration.
    if single_act is not None:
        if policy.stream_pair_logits:
            attn = attention_ops.PairBiasAttentionBands(
                single_act,
                seq_mask,
                w.single_attention,
                backend=policy.backend,
                fast_variance=conventions.single_attention_fast_variance,
                mask_mode=conventions.single_attention_mask_mode,
            )
            n = int(act.shape[0])
            dtype = policy.single_track_dtype
            for start in range(0, n, policy.band_rows):
                stop = min(start + policy.band_rows, n)
                band_in = act[start:stop] if act.dtype == dtype else act[start:stop].to(dtype)
                logits_band = attention_ops.project_pair_logits(
                    band_in,
                    w.single_pair_logits,
                    backend=policy.backend,
                    fast_variance=conventions.single_logits_fast_variance,
                )
                if extra_logit_bias is not None:
                    logits_band = logits_band + extra_logit_bias[start:stop].to(logits_band.dtype)
                attn.add(start, stop, logits_band)
                del logits_band
            attn.finish()
        else:
            pair_logits = trunk_gpu.add_extra_logit_bias(
                trunk_gpu._single_pair_logits(w, act, policy, conventions), extra_logit_bias
            )
            trunk_gpu.single_attention(w.single_attention, single_act, seq_mask, pair_logits, policy, conventions)
            del pair_logits
        trunk_gpu.transition(w.single_transition, single_act, policy, conventions)

    return act, single_act, axis3_summary


# ------------------------------------------------------------------ Cell-Level Anatomy Summaries & Report


def jaccard_overlap(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 1.0
    return float(len(sa & sb)) / float(len(union))


def summarize_channel_persistence(
    blocks: Sequence[Mapping[str, Any]],
    channel_key: str,
) -> dict[str, Any]:
    """Summarize adjacent-block and early-vs-late Jaccard overlap for a top-K channel list."""
    seqs = [list(b["axis1"][channel_key]) for b in blocks if b.get("axis1") and channel_key in b["axis1"]]
    n_blk = len(seqs)
    if n_blk == 0:
        return {
            "adjacent_mean_jaccard": None,
            "early_vs_late_jaccard": None,
            "early_vs_late_pairwise_jaccard": None,
            "first_vs_last_jaccard": None,
            "early_consensus_channels": [],
            "late_consensus_channels": [],
        }
    adj = [jaccard_overlap(seqs[i], seqs[i + 1]) for i in range(n_blk - 1)]
    q = max(1, n_blk // 4)
    early_seqs = seqs[:q]
    late_seqs = seqs[n_blk - q :]
    k = len(seqs[0])

    def _consensus(group: list[list[int]]) -> list[int]:
        counts: Counter[int] = Counter()
        rank_sum: Counter[int] = Counter()
        for chs in group:
            for r, ch in enumerate(chs):
                counts[int(ch)] += 1
                rank_sum[int(ch)] += r
        return sorted(counts, key=lambda ch: (-counts[ch], rank_sum[ch], ch))[:k]

    early_cons = _consensus(early_seqs)
    late_cons = _consensus(late_seqs)
    pair_j = [jaccard_overlap(a, b) for a in early_seqs for b in late_seqs]
    return {
        "adjacent_mean_jaccard": round(statistics.fmean(adj), 4) if adj else None,
        "early_vs_late_jaccard": round(jaccard_overlap(early_cons, late_cons), 4),
        "early_vs_late_pairwise_jaccard": round(statistics.fmean(pair_j), 4) if pair_j else None,
        "first_vs_last_jaccard": round(jaccard_overlap(seqs[0], seqs[-1]), 4),
        "early_consensus_channels": early_cons,
        "late_consensus_channels": late_cons,
    }


def _med(vals: Sequence[float | None], digits: int = 5) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(statistics.median(clean), digits) if clean else None


def _max_v(vals: Sequence[float | None], digits: int = 5) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(max(clean), digits) if clean else None


def summarize_cell_anatomy(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Roll up per-block Axes 1, 2, and 3 records into cell-level medians, peaks, and persistence."""
    n_blk = len(blocks)
    if n_blk == 0:
        return {"n_blocks": 0, "axis1": {}, "axis2": {}, "axis3": {}}

    k20 = max(1, int(round(0.20 * n_blk)))
    late_blocks = blocks[n_blk - k20 :]

    # Axis 1 summary.
    scheme_med = {
        sc: _med([b["axis1"]["scheme_rel_l2_rmse"][sc] for b in blocks], 6) for sc in AXIS1_SCHEMES
    }
    scheme_fluct_med = {
        sc: _med([b["axis1"]["scheme_fluct_rel_l2_rmse"][sc] for b in blocks], 6) for sc in AXIS1_SCHEMES
    }
    axis1_sum = {
        "gamma_dc_med": _med([b["axis1"]["gamma_dc"] for b in blocks], 4),
        "gamma_dc_max": _max_v([b["axis1"]["gamma_dc"] for b in blocks], 4),
        "mu_top4_energy_frac_med": _med([b["axis1"]["mu_top4_energy_frac"] for b in blocks], 5),
        "mu_top8_energy_frac_med": _med([b["axis1"]["mu_top8_energy_frac"] for b in blocks], 5),
        "mu_top16_energy_frac_med": _med([b["axis1"]["mu_top16_energy_frac"] for b in blocks], 5),
        "sigma_max_to_med_med": _med([b["axis1"]["sigma_max_to_med"] for b in blocks], 4),
        "sigma_max_to_med_max": _max_v([b["axis1"]["sigma_max_to_med"] for b in blocks], 4),
        "sigma_top4_energy_frac_med": _med([b["axis1"]["sigma_top4_energy_frac"] for b in blocks], 5),
        "sigma_top8_energy_frac_med": _med([b["axis1"]["sigma_top8_energy_frac"] for b in blocks], 5),
        "sigma_top16_energy_frac_med": _med([b["axis1"]["sigma_top16_energy_frac"] for b in blocks], 5),
        "kurtosis_med_median": _med([b["axis1"]["kurtosis_med"] for b in blocks], 4),
        "kurtosis_max_median": _med([b["axis1"]["kurtosis_max"] for b in blocks], 4),
        "kurtosis_max_peak": _max_v([b["axis1"]["kurtosis_max"] for b in blocks], 4),
        "num_channels_kurt_gt_10_med": _med([b["axis1"]["num_channels_kurt_gt_10"] for b in blocks], 2),
        "num_channels_kurt_gt_10_max": _max_v([b["axis1"]["num_channels_kurt_gt_10"] for b in blocks], 1),
        "max_abs_over_sigma_med_median": _med([b["axis1"]["max_abs_over_sigma_med"] for b in blocks], 4),
        "max_abs_over_sigma_max_peak": _max_v([b["axis1"]["max_abs_over_sigma_max"] for b in blocks], 4),
        "persistence_top8_mu": summarize_channel_persistence(blocks, "top8_mu_channels"),
        "persistence_top8_sigma": summarize_channel_persistence(blocks, "top8_sigma_channels"),
        "scheme_rel_l2_rmse_med": scheme_med,
        "scheme_fluct_rel_l2_rmse_med": scheme_fluct_med,
        "raw_to_mean_peel_ratio_med": _med([b["axis1"]["raw_to_mean_peel_ratio"] for b in blocks], 4),
        "llm_top8_to_mean_peel_ratio_med": _med([b["axis1"]["llm_top8_to_mean_peel_ratio"] for b in blocks], 4),
        "mean_peel_to_diag1d_ratio_med": _med([b["axis1"]["mean_peel_to_diag1d_ratio"] for b in blocks], 4),
    }

    # Axis 2 summary.
    strata_sum: dict[str, Any] = {}
    for st in SPATIAL_STRATA:
        strata_sum[st] = {
            "z_rms_med": _med([b["axis2"]["strata"][st]["z_rms"] for b in blocks], 5),
            "z_centered_rms_med": _med([b["axis2"]["strata"][st]["z_centered_rms"] for b in blocks], 5),
            "z_centered_max_abs_med": _med([b["axis2"]["strata"][st]["z_centered_max_abs"] for b in blocks], 5),
            "z_centered_max_abs_peak": _max_v([b["axis2"]["strata"][st]["z_centered_max_abs"] for b in blocks], 5),
            "rel_rmse_mean_peel_i4_med": _med([b["axis2"]["strata"][st]["rel_rmse_mean_peel_i4"] for b in blocks], 6),
            "rel_rmse_mean_peel_diag1d_i4_med": _med(
                [b["axis2"]["strata"][st]["rel_rmse_mean_peel_diag1d_i4"] for b in blocks], 6
            ),
        }
    axis2_sum = {
        "strata_med": strata_sum,
        "diag_tile_leakage_ratio_med": _med([b["axis2"]["diag_tile_leakage_ratio"] for b in blocks], 4),
        "diag_tile_leakage_ratio_max": _max_v([b["axis2"]["diag_tile_leakage_ratio"] for b in blocks], 4),
        "diag_tile_leakage_ratio_late20_med": _med(
            [b["axis2"]["diag_tile_leakage_ratio"] for b in late_blocks], 4
        ),
        "d0_to_long_centered_rms_ratio_med": _med(
            [b["axis2"]["d0_to_long_centered_rms_ratio"] for b in blocks], 4
        ),
        "d0_to_long_centered_rms_ratio_max": _max_v(
            [b["axis2"]["d0_to_long_centered_rms_ratio"] for b in blocks], 4
        ),
        "d1_to_long_centered_rms_ratio_med": _med(
            [b["axis2"]["d1_to_long_centered_rms_ratio"] for b in blocks], 4
        ),
        "d2_to_long_centered_rms_ratio_med": _med(
            [b["axis2"]["d2_to_long_centered_rms_ratio"] for b in blocks], 4
        ),
    }

    # Axis 3 summary.
    axis3_blocks = [b["axis3"] for b in blocks if b.get("axis3")]
    axis3_late = [b["axis3"] for b in late_blocks if b.get("axis3")]
    per_sublayer_med: dict[str, Any] = {}
    for s_idx, s_name in enumerate(SUBLAYER_NAMES):
        s_rows = [a["sublayers"][s_idx] for a in axis3_blocks if len(a.get("sublayers") or ()) > s_idx]
        if not s_rows:
            continue
        per_sublayer_med[s_name] = {
            "step": s_idx + 1,
            "sqrt_k": round(math.sqrt(float(s_idx + 1)), 5),
            "all_offdiag": {
                "delta_rel_rms_med": _med([r["all_offdiag"]["delta_rel_rms"] for r in s_rows], 6),
                "r_rel_rms_med": _med([r["all_offdiag"]["r_rel_rms"] for r in s_rows], 6),
                "cos_with_prev_r_med": _med([r["all_offdiag"]["cos_with_prev_r"] for r in s_rows], 5),
                "cum_carry_ratio_med": _med([r["all_offdiag"]["cum_carry_ratio"] for r in s_rows], 5),
                "cum_carry_vs_sqrt_k_med": _med([r["all_offdiag"]["cum_carry_vs_sqrt_k"] for r in s_rows], 5),
                "cum_carry_rel_rms_med": _med([r["all_offdiag"]["cum_carry_rel_rms"] for r in s_rows], 6),
            },
            "covalent_band12": {
                "delta_rel_rms_med": _med([r["covalent_band12"]["delta_rel_rms"] for r in s_rows], 6),
                "r_rel_rms_med": _med([r["covalent_band12"]["r_rel_rms"] for r in s_rows], 6),
                "cos_with_prev_r_med": _med([r["covalent_band12"]["cos_with_prev_r"] for r in s_rows], 5),
                "cum_carry_ratio_med": _med([r["covalent_band12"]["cum_carry_ratio"] for r in s_rows], 5),
                "cum_carry_vs_sqrt_k_med": _med([r["covalent_band12"]["cum_carry_vs_sqrt_k"] for r in s_rows], 5),
                "cum_carry_rel_rms_med": _med([r["covalent_band12"]["cum_carry_rel_rms"] for r in s_rows], 6),
            },
        }
    axis3_sum = {
        "per_sublayer_med": per_sublayer_med,
        "mean_cos_all_offdiag_med": _med([a["mean_cos_with_prev_r_all_offdiag"] for a in axis3_blocks], 5),
        "mean_cos_cov12_med": _med([a["mean_cos_with_prev_r_cov12"] for a in axis3_blocks], 5),
        "c1b_preflush_k3_all_offdiag_ratio_med": _med(
            [a["c1b_preflush_k3_all_offdiag_ratio"] for a in axis3_blocks], 5
        ),
        "c1b_preflush_k3_all_offdiag_ratio_max": _max_v(
            [a["c1b_preflush_k3_all_offdiag_ratio"] for a in axis3_blocks], 5
        ),
        "c1b_preflush_k3_cov12_ratio_med": _med([a["c1b_preflush_k3_cov12_ratio"] for a in axis3_blocks], 5),
        "c1b_preflush_k3_cov12_ratio_max": _max_v([a["c1b_preflush_k3_cov12_ratio"] for a in axis3_blocks], 5),
        "c1b_preflush_k3_cov12_ratio_late20_med": _med(
            [a["c1b_preflush_k3_cov12_ratio"] for a in axis3_late], 5
        ),
        "full_block_k5_all_offdiag_ratio_med": _med(
            [a["full_block_k5_all_offdiag_ratio"] for a in axis3_blocks], 5
        ),
        "full_block_k5_all_offdiag_ratio_max": _max_v(
            [a["full_block_k5_all_offdiag_ratio"] for a in axis3_blocks], 5
        ),
        "full_block_k5_cov12_ratio_med": _med([a["full_block_k5_cov12_ratio"] for a in axis3_blocks], 5),
        "full_block_k5_cov12_ratio_max": _max_v([a["full_block_k5_cov12_ratio"] for a in axis3_blocks], 5),
        "full_block_k5_cov12_ratio_late20_med": _med(
            [a["full_block_k5_cov12_ratio"] for a in axis3_late], 5
        ),
        "sqrt_k3": round(math.sqrt(3.0), 5),
        "sqrt_k5": round(math.sqrt(5.0), 5),
    }

    return {"n_blocks": n_blk, "axis1": axis1_sum, "axis2": axis2_sum, "axis3": axis3_sum}


def _fmt(val: Any, spec: str = ".4f") -> str:
    return "n/a" if val is None else format(float(val), spec)


def render_anatomy_report(doc: Mapping[str, Any]) -> str:
    """Render concise Markdown summary covering Axes 1, 2, and 3 across all analyzed cells."""
    lines = [
        "# Gate 80: Grounded 2D Outlier Anatomy Report (AF3 & Boltz-2)",
        "",
        f"- Commit: `{doc.get('commit', 'unknown')}`  Host: `{doc.get('hostname', 'unknown')}`  "
        f"GPU: `{doc.get('gpu_name', 'n/a')}`",
        f"- Recycles map: `{doc.get('recycles_map')}`",
        "",
        "## Axis 1: Channel-Axis Outlier Anatomy vs. 1D LLM Baselines (Per-Block Medians)",
        "",
        "| Cell (recycles) | gamma_dc (med/max) | mu top8% | sigma max/med | kurt>10 ch | J_adj(mu/sig) | raw_i4 | llm_top8 | llm_top16 | mean_peel | mp+smooth | mp+top8v | mp+diag1d | mp+band1 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cells = doc.get("cells") or {}
    for ck, cinfo in sorted(cells.items()):
        s1 = (cinfo.get("summary") or {}).get("axis1") or {}
        sc = s1.get("scheme_rel_l2_rmse_med") or {}
        pmu = (s1.get("persistence_top8_mu") or {}).get("adjacent_mean_jaccard")
        psig = (s1.get("persistence_top8_sigma") or {}).get("adjacent_mean_jaccard")
        mu8 = s1.get("mu_top8_energy_frac_med")
        lines.append(
            f"| `{ck}` (r={cinfo.get('recycles')}) | {_fmt(s1.get('gamma_dc_med'), '.2f')}/{_fmt(s1.get('gamma_dc_max'), '.2f')} | "
            f"{_fmt(100.0 * mu8 if mu8 is not None else None, '.1f')}% | {_fmt(s1.get('sigma_max_to_med_med'), '.2f')} | "
            f"{_fmt(s1.get('num_channels_kurt_gt_10_med'), '.0f')} | {_fmt(pmu, '.2f')}/{_fmt(psig, '.2f')} | "
            f"{_fmt(sc.get('raw_i4'))} | {_fmt(sc.get('llm_top8_ch_fp16'))} | {_fmt(sc.get('llm_top16_ch_fp16'))} | "
            f"{_fmt(sc.get('mean_peel_i4'))} | {_fmt(sc.get('mean_peel_smooth_i4'))} | {_fmt(sc.get('mean_peel_top8_var_fp16'))} | "
            f"{_fmt(sc.get('mean_peel_diag1d_i4'))} | {_fmt(sc.get('mean_peel_diag1d_band1_i4'))} |"
        )

    lines.extend(
        [
            "",
            "## Axis 2: 2D Spatial Strata & 16x16 Diagonal-Tile Leakage (Per-Block Medians)",
            "",
            "| Cell | d0/long (med/max) | d1/long | d2/long | Tile Leakage (med/max/late20) | diag_tile RMSE (no_diag1d -> diag1d) |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for ck, cinfo in sorted(cells.items()):
        s2 = (cinfo.get("summary") or {}).get("axis2") or {}
        dt = (s2.get("strata_med") or {}).get("diag_tile_offdiag") or {}
        lines.append(
            f"| `{ck}` | {_fmt(s2.get('d0_to_long_centered_rms_ratio_med'), '.2f')}/{_fmt(s2.get('d0_to_long_centered_rms_ratio_max'), '.2f')}x | "
            f"{_fmt(s2.get('d1_to_long_centered_rms_ratio_med'), '.2f')}x | {_fmt(s2.get('d2_to_long_centered_rms_ratio_med'), '.2f')}x | "
            f"{_fmt(s2.get('diag_tile_leakage_ratio_med'), '.2f')}/{_fmt(s2.get('diag_tile_leakage_ratio_max'), '.2f')}/{_fmt(s2.get('diag_tile_leakage_ratio_late20_med'), '.2f')}x | "
            f"{_fmt(dt.get('rel_rmse_mean_peel_i4'))} -> {_fmt(dt.get('rel_rmse_mean_peel_diag1d_i4'))} |"
        )

    lines.extend(
        [
            "",
            "## Axis 3: Per-Sublayer Carry-Growth Anatomy (`c1b` k=3 vs. `sqrt(3)=1.732`, k=5 vs. `sqrt(5)=2.236`)",
            "",
            "| Cell | mean cos(r_s, r_{s-1}) (off/cov12) | k=3 ratio off (med/max) | k=3 ratio cov12 (med/max/late20) | k=5 ratio off (med/max) | k=5 ratio cov12 (med/max/late20) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for ck, cinfo in sorted(cells.items()):
        s3 = (cinfo.get("summary") or {}).get("axis3") or {}
        lines.append(
            f"| `{ck}` | {_fmt(s3.get('mean_cos_all_offdiag_med'), '.3f')}/{_fmt(s3.get('mean_cos_cov12_med'), '.3f')} | "
            f"{_fmt(s3.get('c1b_preflush_k3_all_offdiag_ratio_med'), '.3f')}/{_fmt(s3.get('c1b_preflush_k3_all_offdiag_ratio_max'), '.3f')} | "
            f"{_fmt(s3.get('c1b_preflush_k3_cov12_ratio_med'), '.3f')}/{_fmt(s3.get('c1b_preflush_k3_cov12_ratio_max'), '.3f')}/{_fmt(s3.get('c1b_preflush_k3_cov12_ratio_late20_med'), '.3f')} | "
            f"{_fmt(s3.get('full_block_k5_all_offdiag_ratio_med'), '.3f')}/{_fmt(s3.get('full_block_k5_all_offdiag_ratio_max'), '.3f')} | "
            f"{_fmt(s3.get('full_block_k5_cov12_ratio_med'), '.3f')}/{_fmt(s3.get('full_block_k5_cov12_ratio_max'), '.3f')}/{_fmt(s3.get('full_block_k5_cov12_ratio_late20_med'), '.3f')} |"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Stage: anatomy (GPU Diagnostic)


def run_stage_anatomy(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    device: torch.device,
) -> dict[str, Any]:
    """Run real-weight 2D outlier-anatomy diagnostic across AF3 and Boltz-2."""
    if args.out is None:
        raise ValueError("--out is required for --stage anatomy")
    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "gate80_anatomy_summary.json"
    report_path = args.out / "gate80_anatomy_report.md"
    recycles_map = parse_recycles_map(int(args.recycles), args.recycles_map, models)

    doc: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.resume and summary_path.is_file())
        else {
            "gate": "gate80",
            "stage": "anatomy",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "seed": int(args.seed),
            "recycles_map": dict(recycles_map),
            "cells": {},
            "skipped_missing_batch": [],
        }
    )
    doc["recycles_map"] = {**(doc.get("recycles_map") or {}), **recycles_map}
    doc.update(_query_gpu_stats(device))

    for model_name in models:
        recycles_req = int(recycles_map[model_name])
        load_ns = argparse.Namespace(
            model=model_name,
            release="preview2",
            seed=int(args.seed),
            weights=args.weights,
            band_rows=int(args.band_rows),
            trimul_band=int(args.trimul_band),
            backend=args.backend,
        )
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(load_ns, device, wpath)

        for case in cases:
            cell_key = f"{model_name}/{case.name}"
            if (
                args.resume
                and cell_key in doc["cells"]
                and int(doc["cells"][cell_key].get("recycles", -1)) == recycles_req
            ):
                print(
                    f"[gate80-anatomy] skipping completed {cell_key} (recycles={recycles_req}, --resume)",
                    flush=True,
                )
                continue
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                msg = f"{cell_key}: missing {model_name} batch ({bpath})"
                print(f"[gate80-anatomy] SKIP {msg}", flush=True)
                if cell_key not in doc["skipped_missing_batch"]:
                    doc["skipped_missing_batch"].append(cell_key)
                continue

            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
            orig_pf_stack = trunk_gpu.pairformer_stack
            pass_counter = {"idx": -1}
            block_records: list[dict[str, Any]] = []
            pre_block0_holder: dict[str, Any] = {}
            eff_use_triton = args.backend in ("triton", "cute") and device.type == "cuda"

            @torch.no_grad()
            def _anatomy_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                *,
                policy: FastPolicy,
                conventions,
                inplace: bool = False,
                extra_logit_bias=None,
            ):
                if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
                    return orig_pf_stack(
                        blocks,
                        pair,
                        single,
                        pair_mask,
                        seq_mask,
                        policy=policy,
                        conventions=conventions,
                        inplace=inplace,
                        extra_logit_bias=extra_logit_bias,
                    )
                pass_counter["idx"] += 1
                p_idx = pass_counter["idx"]
                if p_idx < recycles_req:
                    return orig_pf_stack(
                        blocks,
                        pair,
                        single,
                        pair_mask,
                        seq_mask,
                        policy=policy,
                        conventions=conventions,
                        inplace=inplace,
                        extra_logit_bias=extra_logit_bias,
                    )

                act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
                s_act = (
                    trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
                    if single is not None
                    else None
                )
                pre_block0_holder["record"] = measure_block_axes12(
                    act, pair_mask, block_idx=-1, chunk_rows=int(args.chunk_rows)
                )
                z_before_buf = torch.empty_like(act)
                carry_tracker = _SublayerCarryTracker(tuple(int(s) for s in act.shape), act.device)
                try:
                    for b_idx, blk in enumerate(blocks):
                        act, s_act, axis3_rec = step_pairformer_block_explicit(
                            blk,
                            act,
                            pair_mask,
                            s_act,
                            seq_mask,
                            policy,
                            conventions,
                            extra_logit_bias,
                            carry_tracker=carry_tracker,
                            z_before_buf=z_before_buf,
                            use_triton=eff_use_triton,
                            chunk_rows=int(args.chunk_rows),
                        )
                        rec12 = measure_block_axes12(
                            act, pair_mask, block_idx=b_idx, chunk_rows=int(args.chunk_rows)
                        )
                        rec12["axis3"] = axis3_rec
                        block_records.append(rec12)
                finally:
                    carry_tracker.close()
                    del z_before_buf, carry_tracker
                raise _StopAfterPairformer()

            with _patched_attrs([(trunk_gpu, "pairformer_stack", _anatomy_pf_stack)]), contextlib.suppress(
                _StopAfterPairformer
            ):
                if model_name == "af3":
                    policy = FastPolicy(
                        backend=args.backend,
                        dtype=torch.bfloat16,
                        band_rows=int(args.band_rows),
                        trimul_band_rows=int(args.trimul_band),
                    )
                    af3_m = AF3Model(
                        params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
                    )
                    gathers = af3_m.atom_gathers(batch)
                    emb = af3_m.run_trunk(
                        batch,
                        num_recycles=recycles_req,
                        generator=torch.Generator(device="cpu").manual_seed(int(args.seed)),
                        gathers=gathers,
                    )
                    close_pair(emb)
                else:
                    b2_prec = boltz2_model.Boltz2Precision(
                        "native",
                        backend=args.backend,
                        band_rows=int(args.band_rows),
                        trimul_band_rows=int(args.trimul_band),
                    )
                    draws = boltz2_dm.SamplerDraws(
                        generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1)
                    )
                    boltz2_model.fold(
                        params,
                        batch,
                        recycling_steps=recycles_req,
                        sampling_steps=1,
                        samples=1,
                        msa_indices=None,
                        draws=draws,
                        mode="recompute",
                        precision=b2_prec,
                        config=config,
                        offload=boltz2_model.Offload(),
                    )

            peak_alloc = (
                round(float(torch.cuda.max_memory_allocated(device)) / gate70.GIB, 4)
                if device.type == "cuda"
                else None
            )
            peak_resv = (
                round(float(torch.cuda.max_memory_reserved(device)) / gate70.GIB, 4)
                if device.type == "cuda"
                else None
            )
            cell_sum = summarize_cell_anatomy(block_records)
            doc["cells"][cell_key] = {
                "model": model_name,
                "case": case.name,
                "pdb_id": case.pdb_id,
                "tokens": int(tokens_actual),
                "recycles": recycles_req,
                "pass_measured": recycles_req,
                "wall_s": round(time.perf_counter() - t0, 2),
                "peak_allocated_gib": peak_alloc,
                "peak_reserved_gib": peak_resv,
                "summary": cell_sum,
                "pre_block0": pre_block0_holder.get("record"),
                "blocks": block_records,
            }
            bench_driver._write_json_atomic(summary_path, doc)
            report_path.write_text(render_anatomy_report(doc), encoding="utf-8")
            print(
                f"[gate80-anatomy] {cell_key} (r={recycles_req}, {len(block_records)} blocks): "
                f"gamma_dc_med={cell_sum['axis1'].get('gamma_dc_med')} "
                f"leakage_med={cell_sum['axis2'].get('diag_tile_leakage_ratio_med')}x "
                f"k3_cov12_med={cell_sum['axis3'].get('c1b_preflush_k3_cov12_ratio_med')} "
                f"peak_alloc={peak_alloc}GiB wall={doc['cells'][cell_key]['wall_s']}s",
                flush=True,
            )
            del batch
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del params, config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not doc["cells"]:
        raise FileNotFoundError(
            f"no valid (model, case) batches found for models={list(models)} cases={[c.name for c in cases]}"
        )
    bench_driver._write_json_atomic(summary_path, doc)
    report_path.write_text(render_anatomy_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: multiseed-score & Aggregator


def _dist_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None, "spread": None}
    mn = min(values)
    mx = max(values)
    return {
        "n": len(values),
        "median": round(float(statistics.median(values)), 5),
        "mean": round(float(statistics.fmean(values)), 5),
        "min": round(float(mn), 5),
        "max": round(float(mx), 5),
        "spread": round(float(mx - mn), 5),
    }


def _delta_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": round(float(statistics.median(values)), 5),
        "mean": round(float(statistics.fmean(values)), 5),
        "min": round(float(min(values)), 5),
        "max": round(float(max(values)), 5),
    }


def _is_fit_row(row: Mapping[str, Any] | None) -> bool:
    return bool(
        row is not None
        and row.get("status") == "fit"
        and bool(row.get("coords_finite", True))
        and row.get("geometry_status") == "ok"
    )


def aggregate_multiseed_l3(
    rows: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int] | None = None,
    tm_tol: float = 0.015,
    lddt_tol: float = 0.015,
    dockq_tol: float = 0.030,
    bond_margin: int = 5,
    angle_margin: int = 10,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
    boltz2_9h1g_bond_cap: int = gate79.DEFAULT_BOLTZ2_9H1G_BOND_CAP,
) -> dict[str, Any]:
    """Aggregate paired multi-seed L3 metrics, control resolution floors, deltas, and Gate 79 verdicts."""
    verdict_kwargs = {
        "tm_tol": tm_tol,
        "lddt_tol": lddt_tol,
        "dockq_tol": dockq_tol,
        "bond_margin": bond_margin,
        "angle_margin": angle_margin,
        "clash_ratio": clash_ratio,
        "clash_margin": clash_margin,
        "boltz2_9h1g_bond_cap": boltz2_9h1g_bond_cap,
    }
    seed_filter = set(int(s) for s in seeds) if seeds is not None else None
    filtered: list[dict[str, Any]] = []
    for r in rows:
        s_int = int(r["seed"])
        if seed_filter is not None and s_int not in seed_filter:
            continue
        item = dict(r)
        raw_arm = str(item.get("gate79_arm") or item.get("arm") or "")
        item["gate80_arm"] = normalize_arm_name(raw_arm)
        item["seed"] = s_int
        filtered.append(item)

    all_seeds = (
        sorted(set(int(s) for s in seeds))
        if seeds is not None
        else sorted({int(r["seed"]) for r in filtered})
    )
    if not filtered:
        return {
            "gate": "gate80_multiseed_l3",
            "margin_origin": "measured_control_seed_floor_and_gate79_caps",
            "seeds": all_seeds,
            "cells": {},
            "per_seed_verdicts": {},
            "paired_median_verdict": gate79.evaluate_gate79_verdict([], **verdict_kwargs),
            "arm_summaries": {},
        }

    # Per-seed Gate 79 verdicts.
    per_seed_verdicts: dict[str, Any] = {}
    for s in all_seeds:
        s_rows = [r for r in filtered if int(r["seed"]) == s]
        per_seed_verdicts[str(s)] = gate79.evaluate_gate79_verdict(s_rows, **verdict_kwargs)

    # Index rows by (model, case) -> arm -> seed -> row.
    grouped: dict[tuple[str, str], dict[str, dict[int, dict[str, Any]]]] = {}
    cand_arms_seen: set[str] = set()
    for r in filtered:
        arm_n = str(r["gate80_arm"])
        if arm_n != "ctrl_bf16":
            cand_arms_seen.add(arm_n)
        grouped.setdefault((str(r["model"]), str(r["case"])), {}).setdefault(arm_n, {})[int(r["seed"])] = r

    cells_out: dict[str, Any] = {}
    median_rows_for_verdict: list[dict[str, Any]] = []
    arm_delta_pools: dict[str, dict[str, list[float]]] = {
        a: {m_key: [] for m_key, _ in MULTISEED_METRICS} for a in cand_arms_seen
    }
    arm_pass_counts: dict[str, dict[str, int]] = {
        a: {"cell_seeds_passed": 0, "cell_seeds_evaluated": 0} for a in cand_arms_seen
    }

    for (model_name, case_name), arm_seed_map in sorted(grouped.items()):
        cell_key = f"{model_name}/{case_name}"
        ctrl_by_seed = arm_seed_map.get("ctrl_bf16") or {}
        ctrl_fit_seeds = [s for s in all_seeds if _is_fit_row(ctrl_by_seed.get(s))]

        ctrl_metrics: dict[str, Any] = {}
        for m_key, _ in MULTISEED_METRICS:
            vals = [
                v
                for s in ctrl_fit_seeds
                if (v := _finite_float(ctrl_by_seed[s].get(m_key))) is not None
            ]
            ctrl_metrics[m_key] = _dist_stats(vals)

        if ctrl_fit_seeds and ctrl_metrics["tm_score"]["median"] is not None:
            dq_med = ctrl_metrics["dockq_global"]["median"]
            median_rows_for_verdict.append(
                {
                    "model": model_name,
                    "case": case_name,
                    "arm": "control_bf16",
                    "gate79_arm": "ctrl_bf16",
                    "status": "fit",
                    "coords_finite": True,
                    "geometry_status": "ok",
                    "tm_score": ctrl_metrics["tm_score"]["median"],
                    "lddt": ctrl_metrics["lddt"]["median"],
                    "dockq_status": "ok" if dq_med is not None else "not_requested",
                    "dockq_global": dq_med,
                    "clashes_top": ctrl_metrics["clashes_top"]["median"],
                    "bond_outliers_top": (
                        int(round(ctrl_metrics["bond_outliers_top"]["median"]))
                        if ctrl_metrics["bond_outliers_top"]["median"] is not None
                        else None
                    ),
                    "angle_outliers_top": (
                        int(round(ctrl_metrics["angle_outliers_top"]["median"]))
                        if ctrl_metrics["angle_outliers_top"]["median"] is not None
                        else None
                    ),
                }
            )

        ctrl_per_seed_summary = {
            str(s): {
                "status": ctrl_by_seed[s].get("status"),
                "geometry_status": ctrl_by_seed[s].get("geometry_status"),
                **{m_key: _finite_float(ctrl_by_seed[s].get(m_key)) for m_key, _ in MULTISEED_METRICS},
            }
            for s in all_seeds
            if s in ctrl_by_seed
        }

        arms_out: dict[str, Any] = {}
        for arm_name in sorted(a for a in arm_seed_map if a != "ctrl_bf16"):
            cand_by_seed = arm_seed_map[arm_name]
            cand_fit_seeds = [s for s in all_seeds if _is_fit_row(cand_by_seed.get(s))]
            paired_fit_seeds = [s for s in all_seeds if s in ctrl_fit_seeds and s in cand_fit_seeds]

            cand_metrics: dict[str, Any] = {}
            paired_deltas: dict[str, Any] = {}
            within_ctrl_spread: dict[str, bool | None] = {}
            for m_key, _ in MULTISEED_METRICS:
                c_vals = [
                    v
                    for s in cand_fit_seeds
                    if (v := _finite_float(cand_by_seed[s].get(m_key))) is not None
                ]
                cand_metrics[m_key] = _dist_stats(c_vals)

                deltas_by_seed: dict[str, float] = {}
                delta_vals: list[float] = []
                for s in paired_fit_seeds:
                    cv = _finite_float(ctrl_by_seed[s].get(m_key))
                    av = _finite_float(cand_by_seed[s].get(m_key))
                    if cv is not None and av is not None:
                        dv = av - cv
                        deltas_by_seed[str(s)] = round(dv, 5)
                        delta_vals.append(dv)
                        arm_delta_pools[arm_name][m_key].append(dv)
                d_stat = _delta_stats(delta_vals)
                d_stat["by_seed"] = deltas_by_seed
                paired_deltas[m_key] = d_stat
                c_spread = ctrl_metrics[m_key].get("spread")
                if d_stat["median"] is not None and c_spread is not None:
                    within_ctrl_spread[m_key] = abs(float(d_stat["median"])) <= float(c_spread)
                else:
                    within_ctrl_spread[m_key] = None

            per_seed_pass: dict[str, bool] = {}
            per_seed_rows_summary: dict[str, Any] = {}
            for s in all_seeds:
                sv = per_seed_verdicts.get(str(s)) or {}
                c_entry = (sv.get("cells") or {}).get(cell_key) or {}
                a_entry = (c_entry.get("arms") or {}).get(arm_name)
                if a_entry is not None:
                    passed_s = bool(a_entry.get("pass"))
                    per_seed_pass[str(s)] = passed_s
                    arm_pass_counts[arm_name]["cell_seeds_evaluated"] += 1
                    if passed_s:
                        arm_pass_counts[arm_name]["cell_seeds_passed"] += 1
                elif s in cand_by_seed or s in ctrl_by_seed:
                    per_seed_pass[str(s)] = False
                    arm_pass_counts[arm_name]["cell_seeds_evaluated"] += 1
                if s in cand_by_seed:
                    per_seed_rows_summary[str(s)] = {
                        "status": cand_by_seed[s].get("status"),
                        "geometry_status": cand_by_seed[s].get("geometry_status"),
                        "pass": per_seed_pass.get(str(s), False),
                        **{m_key: _finite_float(cand_by_seed[s].get(m_key)) for m_key, _ in MULTISEED_METRICS},
                    }

            if cand_fit_seeds and cand_metrics["tm_score"]["median"] is not None:
                dq_c_med = cand_metrics["dockq_global"]["median"]
                median_rows_for_verdict.append(
                    {
                        "model": model_name,
                        "case": case_name,
                        "arm": arm_name,
                        "gate79_arm": arm_name,
                        "status": "fit",
                        "coords_finite": True,
                        "geometry_status": "ok",
                        "tm_score": cand_metrics["tm_score"]["median"],
                        "lddt": cand_metrics["lddt"]["median"],
                        "dockq_status": "ok" if dq_c_med is not None else "not_requested",
                        "dockq_global": dq_c_med,
                        "clashes_top": cand_metrics["clashes_top"]["median"],
                        "bond_outliers_top": (
                            int(round(cand_metrics["bond_outliers_top"]["median"]))
                            if cand_metrics["bond_outliers_top"]["median"] is not None
                            else None
                        ),
                        "angle_outliers_top": (
                            int(round(cand_metrics["angle_outliers_top"]["median"]))
                            if cand_metrics["angle_outliers_top"]["median"] is not None
                            else None
                        ),
                    }
                )

            n_eval = len(per_seed_pass)
            n_pass = sum(1 for ok in per_seed_pass.values() if ok)
            arms_out[arm_name] = {
                "seeds_present": sorted(cand_by_seed),
                "seeds_fit": cand_fit_seeds,
                "seeds_paired_fit": paired_fit_seeds,
                "seeds_passed": n_pass,
                "seeds_evaluated": n_eval,
                "all_seeds_passed": bool(n_eval > 0 and n_pass == n_eval),
                "per_seed_pass": per_seed_pass,
                "per_seed": per_seed_rows_summary,
                "candidate_stats": cand_metrics,
                "paired_deltas": paired_deltas,
                "within_ctrl_spread": within_ctrl_spread,
            }

        cells_out[cell_key] = {
            "model": model_name,
            "case": case_name,
            "control": {
                "seeds_present": sorted(ctrl_by_seed),
                "seeds_fit": ctrl_fit_seeds,
                "resolution_floor": ctrl_metrics,
                "per_seed": ctrl_per_seed_summary,
            },
            "arms": arms_out,
        }

    paired_median_verdict = gate79.evaluate_gate79_verdict(median_rows_for_verdict, **verdict_kwargs)

    # Attach per-cell paired-median pass flag back into cells_out for convenient inspection.
    for ck, cinfo in cells_out.items():
        pm_cell = (paired_median_verdict.get("cells") or {}).get(ck) or {}
        for aname, ainfo in cinfo["arms"].items():
            pm_arm = (pm_cell.get("arms") or {}).get(aname)
            ainfo["paired_median_pass"] = bool(pm_arm.get("pass")) if pm_arm is not None else False

    arm_summaries: dict[str, Any] = {}
    for arm_name in sorted(cand_arms_seen):
        pm_sum = (paired_median_verdict.get("arm_summaries") or {}).get(arm_name) or {}
        pc = arm_pass_counts[arm_name]
        arm_summaries[arm_name] = {
            "total_cell_seeds_passed": pc["cell_seeds_passed"],
            "total_cell_seeds_evaluated": pc["cell_seeds_evaluated"],
            "all_cell_seeds_passed": bool(
                pc["cell_seeds_evaluated"] > 0 and pc["cell_seeds_passed"] == pc["cell_seeds_evaluated"]
            ),
            "paired_median_cells_passed": pm_sum.get("cells_passed", 0),
            "paired_median_cells_total": pm_sum.get("cells_total", len(cells_out)),
            "paired_median_passes_all_cells": bool(pm_sum.get("passes_all_cells", False)),
            "overall_paired_deltas": {
                m_key: _delta_stats(arm_delta_pools[arm_name][m_key]) for m_key, _ in MULTISEED_METRICS
            },
        }

    return {
        "gate": "gate80_multiseed_l3",
        "margin_origin": "measured_control_seed_floor_and_gate79_caps",
        "seeds": all_seeds,
        "cells": cells_out,
        "per_seed_verdicts": per_seed_verdicts,
        "paired_median_verdict": paired_median_verdict,
        "arm_summaries": arm_summaries,
    }


def render_multiseed_report(doc: Mapping[str, Any]) -> str:
    """Render concise Markdown report for multi-seed paired L3 accuracy & geometry."""
    pm_v = doc.get("paired_median_verdict") or {}
    lines = [
        "# Gate 80: Multi-Seed Paired L3 Accuracy & Resolution Floor Report",
        "",
        f"- Seeds: `{doc.get('seeds')}`  Margin origin: `{doc.get('margin_origin')}`",
        f"- Paired-median Gate 79 verdict: **{pm_v.get('verdict')}** (`go={pm_v.get('go')}`, winner=`{pm_v.get('winner')}`)",
        "",
        "## Paired Multi-Seed Summary (Median [min, max] & Control Spread)",
        "",
        "| Cell | Arm | Seeds Pass | Med Pass | TM (dTM med) | lDDT (dlDDT med) | DockQ (dDQ med) | Clashes (d med) | Bonds (d med) | Angles (d med) |",
        "| --- | --- | :---: | :---: | --- | --- | --- | --- | --- | --- |",
    ]

    def _rng(st: Mapping[str, Any], digits: int = 4) -> str:
        if not st or st.get("median") is None:
            return "n/a"
        fmt = f".{digits}f"
        return (
            f"{format(st['median'], fmt)} [{format(st['min'], fmt)},{format(st['max'], fmt)}] "
            f"(sp={format(st['spread'], fmt)})"
        )

    def _cand_str(st: Mapping[str, Any], dst: Mapping[str, Any], digits: int = 4) -> str:
        if not st or st.get("median") is None:
            return "n/a"
        fmt = f".{digits}f"
        dfmt = f"+.{digits}f"
        d_s = format(dst["median"], dfmt) if (dst and dst.get("median") is not None) else "n/a"
        return f"{format(st['median'], fmt)} ({d_s})"

    for ck, cinfo in sorted((doc.get("cells") or {}).items()):
        rf = (cinfo.get("control") or {}).get("resolution_floor") or {}
        lines.append(
            f"| `{ck}` | `ctrl_bf16` | CTRL | CTRL | "
            f"{_rng(rf.get('tm_score') or {}, 4)} | {_rng(rf.get('lddt') or {}, 4)} | "
            f"{_rng(rf.get('dockq_global') or {}, 4)} | {_rng(rf.get('clashes_top') or {}, 1)} | "
            f"{_rng(rf.get('bond_outliers_top') or {}, 1)} | {_rng(rf.get('angle_outliers_top') or {}, 1)} |"
        )
        for aname, ainfo in sorted((cinfo.get("arms") or {}).items()):
            cs = ainfo.get("candidate_stats") or {}
            pd = ainfo.get("paired_deltas") or {}
            sp_s = f"{ainfo.get('seeds_passed')}/{ainfo.get('seeds_evaluated')}"
            mp_s = "PASS" if ainfo.get("paired_median_pass") else "FAIL"
            lines.append(
                f"| `{ck}` | `{aname}` | {sp_s} | {mp_s} | "
                f"{_cand_str(cs.get('tm_score') or {}, pd.get('tm_score') or {}, 4)} | "
                f"{_cand_str(cs.get('lddt') or {}, pd.get('lddt') or {}, 4)} | "
                f"{_cand_str(cs.get('dockq_global') or {}, pd.get('dockq_global') or {}, 4)} | "
                f"{_cand_str(cs.get('clashes_top') or {}, pd.get('clashes_top') or {}, 1)} | "
                f"{_cand_str(cs.get('bond_outliers_top') or {}, pd.get('bond_outliers_top') or {}, 1)} | "
                f"{_cand_str(cs.get('angle_outliers_top') or {}, pd.get('angle_outliers_top') or {}, 1)} |"
            )

    lines.extend(
        [
            "",
            "## Per-Seed Breakdown",
            "",
            "| Cell | Seed | Arm | Pass | TM | lDDT | DockQ | Clashes | Bonds | Angles |",
            "| --- | ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ck, cinfo in sorted((doc.get("cells") or {}).items()):
        ctrl_ps = (cinfo.get("control") or {}).get("per_seed") or {}
        for s in doc.get("seeds") or ():
            s_key = str(s)
            if s_key in ctrl_ps:
                r = ctrl_ps[s_key]
                lines.append(
                    f"| `{ck}` | {s} | `ctrl_bf16` | CTRL | {_fmt(r.get('tm_score'))} | {_fmt(r.get('lddt'))} | "
                    f"{_fmt(r.get('dockq_global'))} | {_fmt(r.get('clashes_top'), '.0f')} | "
                    f"{_fmt(r.get('bond_outliers_top'), '.0f')} | {_fmt(r.get('angle_outliers_top'), '.0f')} |"
                )
            for aname, ainfo in sorted((cinfo.get("arms") or {}).items()):
                r = (ainfo.get("per_seed") or {}).get(s_key)
                if r is None:
                    continue
                lines.append(
                    f"| `{ck}` | {s} | `{aname}` | {'PASS' if r.get('pass') else 'FAIL'} | "
                    f"{_fmt(r.get('tm_score'))} | {_fmt(r.get('lddt'))} | {_fmt(r.get('dockq_global'))} | "
                    f"{_fmt(r.get('clashes_top'), '.0f')} | {_fmt(r.get('bond_outliers_top'), '.0f')} | "
                    f"{_fmt(r.get('angle_outliers_top'), '.0f')} |"
                )
    return "\n".join(lines) + "\n"


def _stage_folds_readonly(
    *,
    folds_dir: Path,
    stage_root: Path,
    models: Sequence[str],
    dir_arms: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    seeds: Sequence[int],
) -> None:
    """Create a symlink/cache-copy workspace inside ``--out`` so ``folds_dir`` is NEVER modified."""
    stage_root.mkdir(parents=True, exist_ok=True)
    for model in models:
        for arm in dir_arms:
            for case in cases:
                for seed in seeds:
                    src_cell = folds_dir / model / arm / case.name / f"seed-{int(seed)}"
                    if not ((src_cell / "record.json").is_file() or (src_cell / "status.json").is_file()):
                        continue
                    dst_cell = stage_root / model / arm / case.name / f"seed-{int(seed)}"
                    dst_cell.mkdir(parents=True, exist_ok=True)
                    for fname in ("record.json", "status.json", "top_coords.npz", "structures"):
                        src_p = src_cell / fname
                        if not src_p.exists():
                            continue
                        dst_p = dst_cell / fname
                        if dst_p.is_symlink() or dst_p.is_file():
                            dst_p.unlink()
                        elif dst_p.is_dir():
                            shutil.rmtree(dst_p)
                        os.symlink(src_p.resolve(), dst_p)
                    src_cache = src_cell / "score_cache.json"
                    dst_cache = dst_cell / "score_cache.json"
                    if src_cache.is_file():
                        if not dst_cache.is_file() or (
                            src_cache.stat().st_mtime_ns > dst_cache.stat().st_mtime_ns
                        ):
                            shutil.copy2(src_cache, dst_cache)


def _discover_cases_for_scoring(
    *,
    prepared_dir: Path,
    extra_prepared_dirs: Sequence[Path],
    folds_dir: Path,
    case_names: Sequence[str],
    models: Sequence[str],
    dir_arms: Sequence[str],
    seeds: Sequence[int],
) -> list[bench_driver.CaseSpec]:
    """Resolve CaseSpecs from prepared roots, falling back to ``record.json`` metadata inside ``folds_dir``."""
    specs: list[bench_driver.CaseSpec] = []
    for cname in case_names:
        found: bench_driver.CaseSpec | None = None
        try:
            found = gate79.discover_cases_multi_root(
                prepared_dir, [cname], extra_prepared_dirs=extra_prepared_dirs
            )[0]
        except FileNotFoundError:
            found = None
        if found is None:
            for m in models:
                for a in dir_arms:
                    for s in seeds:
                        rp = folds_dir / m / a / cname / f"seed-{int(s)}" / "record.json"
                        if rp.is_file():
                            rec = json.loads(rp.read_text(encoding="utf-8"))
                            found = bench_driver.CaseSpec(
                                name=cname,
                                pdb_id=rec.get("pdb_id"),
                                tokens=int(rec.get("tokens") or 0),
                                case_dir=None,
                                fold_input=Path(rec["fold_input"]) if rec.get("fold_input") else None,
                                reference_cif=Path(rec["reference_cif"]) if rec.get("reference_cif") else None,
                                af3_batch=None,
                                boltz2_batch=None,
                                openfold3_batch=None,
                            )
                            break
                    if found is not None:
                        break
                if found is not None:
                    break
        if found is None:
            raise FileNotFoundError(
                f"requested case {cname!r} not found under prepared dirs or folds_dir={folds_dir}"
            )
        specs.append(found)
    return specs


def run_stage_multiseed_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Score all requested ``(model, arm, case, seed)`` cells without writing inside ``--folds-dir``."""
    if args.out is None:
        raise ValueError("--out is required for --stage multiseed-score")
    folds_dir = Path(args.folds_dir)
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"--folds-dir does not exist: {folds_dir}")
    if args.out.resolve() == folds_dir.resolve() or folds_dir.resolve() in args.out.resolve().parents:
        raise ValueError(f"--out ({args.out}) must be separate from --folds-dir ({folds_dir})")

    args.out.mkdir(parents=True, exist_ok=True)
    dir_arms = list(dict.fromkeys(gate79._dir_arm_label(a) for a in arms))
    stage_root = args.out / "_score_stage"
    _stage_folds_readonly(
        folds_dir=folds_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )

    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=list(models),
        arms=dir_arms,
        cases=cases,
        seeds=tuple(int(s) for s in seeds),
        usalign_bin=args.usalign,
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"], dockq_bin=args.dockq_bin, dockq_n_cpu=args.dockq_n_cpu
    )
    kept_rows: list[dict[str, Any]] = []
    for row in enriched:
        orig_rec = (
            folds_dir
            / str(row["model"])
            / str(row["arm"])
            / str(row["case"])
            / f"seed-{int(row['seed'])}"
            / "record.json"
        )
        row["record_path"] = str(orig_rec)
        if orig_rec.is_file():
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            row["gate79_arm"] = rec.get("gate79_arm", row.get("arm"))
            row["gate79_family"] = rec.get("gate79_family")
            row["gate79_call_counts"] = rec.get("gate79_call_counts")
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = aggregate_multiseed_l3(kept_rows, seeds=seeds)
    doc = {
        **agg,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "models": list(models),
        "arms": list(arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out / "gate80_multiseed_summary.json", doc)
    (args.out / "gate80_multiseed_report.md").write_text(render_multiseed_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check & dry (CPU-Safe)


def _make_synthetic_pf_block(
    c_pair: int = 128,
    c_single: int = 64,
    heads: int = 4,
    seed: int = 8001,
) -> PairformerBlockWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * (shape[0] ** -0.5) * 0.2).to(dtype)

    def _tm() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=torch.ones(c_pair, dtype=dtype),
            ln_offset=torch.zeros(c_pair, dtype=dtype),
            w_projection=_w(c_pair, 2 * c_pair),
            w_gate=_w(c_pair, 2 * c_pair),
            center_scale=torch.ones(c_pair, dtype=dtype),
            center_offset=torch.zeros(c_pair, dtype=dtype),
            w_output=_w(c_pair, c_pair),
            w_gating=_w(c_pair, c_pair),
        )

    def _ta() -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            pair_bias=_w(c_pair, heads),
            q=_w(c_pair, c_pair),
            k=_w(c_pair, c_pair),
            v=_w(c_pair, c_pair),
            gate=_w(c_pair, c_pair),
            output=_w(c_pair, c_pair),
            num_heads=heads,
        )

    def _tr(dim: int) -> TransitionWeights:
        return TransitionWeights(
            norm_scale=torch.ones(dim, dtype=dtype),
            norm_offset=torch.zeros(dim, dtype=dtype),
            glu=_w(dim, 2, 2 * dim),
            output=_w(2 * dim, dim),
        )

    return PairformerBlockWeights(
        pair=PairUpdateWeights(_tm(), _tm(), _ta(), _ta(), _tr(c_pair)),
        single_pair_logits=PairLogitsWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            projection=_w(c_pair, heads),
        ),
        single_attention=PairBiasAttentionWeights(
            norm_scale=torch.ones(c_single, dtype=dtype),
            norm_offset=torch.zeros(c_single, dtype=dtype),
            q=_w(c_single, c_single),
            q_bias=torch.zeros(c_single, dtype=dtype),
            k=_w(c_single, c_single),
            v=_w(c_single, c_single),
            gate=_w(c_single, c_single),
            output=_w(c_single, c_single),
            num_heads=heads,
        ),
        single_transition=_tr(c_single),
    )


def run_check_planted_outliers() -> dict[str, Any]:
    """Verify Axis 1 & Axis 2 on a non-16-multiple synthetic tensor with planted DC, 25x diag, 4x band1, high-var ch."""
    gen = torch.Generator(device="cpu").manual_seed(8011)
    n, c = 69, 128
    pm = torch.ones((n, n), dtype=torch.bool)
    pm[65:, :] = False
    pm[:, 65:] = False

    # Plant strong DC mu[C] (gamma_dc ~ 15), 4 high-variance channels (8x sigma), 4x d1_peptide, 25x d0_self.
    mu_dir = torch.randn((c,), generator=gen)
    mu_dir[:4] += 4.5
    mu_dir = mu_dir / mu_dir.square().mean().sqrt()
    mu_planted = 90.0 * mu_dir

    fluct = torch.randn((n, n, c), generator=gen)
    fluct[:, :, 10:14] *= 8.0  # planted high-variance channels
    idx = torch.arange(n)
    dist = (idx[:, None] - idx[None, :]).abs()
    fluct = torch.where((dist == 1).unsqueeze(-1), fluct * 4.0, fluct)
    fluct = torch.where((dist == 0).unsqueeze(-1), fluct * 25.0, fluct)

    z = mu_planted[None, None, :] + fluct
    # Inject large garbage inside masked invalid region (~pm) to verify strict zero-masking.
    z = torch.where(pm.unsqueeze(-1), z, torch.full_like(z, 1.0e4))

    rec = measure_block_axes12(z, pm, block_idx=0, chunk_rows=16)
    a1 = rec["axis1"]
    a2 = rec["axis2"]
    sc = a1["scheme_rel_l2_rmse"]

    raw_vs_mp = float(sc["raw_i4"]) / max(float(sc["mean_peel_i4"]), 1e-12)
    leakage = float(a2["diag_tile_leakage_ratio"] or 0.0)
    d0_ratio = float(a2["d0_to_long_centered_rms_ratio"] or 0.0)
    d1_ratio = float(a2["d1_to_long_centered_rms_ratio"] or 0.0)
    band1_beats_d1 = float(sc["mean_peel_diag1d_band1_i4"]) < float(sc["mean_peel_diag1d_i4"])

    ok = bool(
        raw_vs_mp > 3.0
        and leakage > 3.0
        and 18.0 <= d0_ratio <= 32.0
        and 2.8 <= d1_ratio <= 5.5
        and float(a1["sigma_max_to_med"]) > 5.0
        and band1_beats_d1
    )
    return {
        "passed": ok,
        "raw_to_mean_peel_ratio": round(raw_vs_mp, 4),
        "diag_tile_leakage_ratio": round(leakage, 4),
        "d0_to_long_centered_rms_ratio": round(d0_ratio, 4),
        "d1_to_long_centered_rms_ratio": round(d1_ratio, 4),
        "sigma_max_to_med": a1["sigma_max_to_med"],
        "gamma_dc": a1["gamma_dc"],
        "band1_beats_diag1d": band1_beats_d1,
        "scheme_rel_l2_rmse": sc,
    }


def run_check_carry_growth() -> dict[str, Any]:
    """Verify constructive residuals give cos > 0.8 & ratio > sqrt(k), while orthogonal residuals match ~sqrt(k)."""
    gen = torch.Generator(device="cpu").manual_seed(8012)
    n, c = 37, 128
    pm = torch.ones((n, n), dtype=torch.bool)
    pm[33:, :] = False
    pm[:, 33:] = False
    z_c = torch.randn((n, n, c), generator=gen)

    # 1. Constructive bias regime: shared base residual + small perturbation.
    base_r = torch.randn((n, n, c), generator=gen)
    tr_con = _SublayerCarryTracker((n, n, c), torch.device("cpu"))
    tr_con.reset_block()
    con_steps = [
        tr_con.observe_given_residual(
            base_r + 0.15 * torch.randn((n, n, c), generator=gen),
            z_c,
            pm,
            sublayer_name=SUBLAYER_NAMES[s],
            chunk_rows=16,
        )
        for s in range(5)
    ]
    tr_con.close()

    # 2. Orthogonal / random-walk regime: independent Gaussian residuals of equal scale.
    tr_orth = _SublayerCarryTracker((n, n, c), torch.device("cpu"))
    tr_orth.reset_block()
    orth_steps = [
        tr_orth.observe_given_residual(
            torch.randn((n, n, c), generator=gen),
            z_c,
            pm,
            sublayer_name=SUBLAYER_NAMES[s],
            chunk_rows=16,
        )
        for s in range(5)
    ]
    tr_orth.close()

    con_cos_off = [float(s["all_offdiag"]["cos_with_prev_r"]) for s in con_steps[1:]]
    con_cos_cov = [float(s["covalent_band12"]["cos_with_prev_r"]) for s in con_steps[1:]]
    con_k3 = float(con_steps[2]["all_offdiag"]["cum_carry_ratio"])
    con_k5 = float(con_steps[4]["all_offdiag"]["cum_carry_ratio"])

    orth_cos_off = [abs(float(s["all_offdiag"]["cos_with_prev_r"])) for s in orth_steps[1:]]
    orth_k3 = float(orth_steps[2]["all_offdiag"]["cum_carry_ratio"])
    orth_k5 = float(orth_steps[4]["all_offdiag"]["cum_carry_ratio"])

    ok = bool(
        min(con_cos_off) > 0.8
        and min(con_cos_cov) > 0.8
        and con_k3 > math.sqrt(3.0) * 1.4
        and con_k5 > math.sqrt(5.0) * 1.8
        and max(orth_cos_off) < 0.05
        and abs(orth_k3 - math.sqrt(3.0)) < 0.12
        and abs(orth_k5 - math.sqrt(5.0)) < 0.15
    )
    return {
        "passed": ok,
        "constructive_min_cos_offdiag": round(min(con_cos_off), 5),
        "constructive_min_cos_cov12": round(min(con_cos_cov), 5),
        "constructive_k3_ratio": round(con_k3, 5),
        "constructive_k5_ratio": round(con_k5, 5),
        "orthogonal_max_abs_cos_offdiag": round(max(orth_cos_off), 5),
        "orthogonal_k3_ratio": round(orth_k3, 5),
        "orthogonal_k5_ratio": round(orth_k5, 5),
        "sqrt_3": round(math.sqrt(3.0), 5),
        "sqrt_5": round(math.sqrt(5.0), 5),
    }


def run_check_explicit_sublayer_parity() -> dict[str, Any]:
    """Verify explicit 5-sublayer stepping matches ``trunk_gpu._pairformer_iteration`` for AF3 & Boltz-2."""
    n, c_pair, c_single = 19, 128, 64
    gen = torch.Generator(device="cpu").manual_seed(8013)
    pair0 = (0.4 * torch.randn((n, n, c_pair), generator=gen)).to(torch.bfloat16)
    single0 = (0.4 * torch.randn((n, c_single), generator=gen)).to(torch.bfloat16)
    seq_mask = torch.ones((n,), dtype=torch.bfloat16)
    seq_mask[16:] = 0.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    pair0 = pair0 * pair_mask.unsqueeze(-1)
    blk = _make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=8014)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)

    cases_out: list[dict[str, Any]] = []
    all_ok = True
    for name, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)):
        ref_p, ref_s = trunk_gpu._pairformer_iteration(
            blk, pair0.clone(), pair_mask, single0.clone(), seq_mask, policy, conv, None
        )
        tracker = _SublayerCarryTracker((n, n, c_pair), torch.device("cpu"))
        got_p, got_s, a3 = step_pairformer_block_explicit(
            blk,
            pair0.clone(),
            pair_mask,
            single0.clone(),
            seq_mask,
            policy,
            conv,
            None,
            carry_tracker=tracker,
            use_triton=False,
            chunk_rows=16,
        )
        tracker.close()
        assert got_s is not None and a3 is not None
        p_max_abs = float((got_p.float() - ref_p.float()).abs().max().item())
        s_max_abs = float((got_s.float() - ref_s.float()).abs().max().item())
        exact_p = bool(torch.equal(got_p, ref_p))
        exact_s = bool(torch.equal(got_s, ref_s))
        a3_ok = bool(len(a3["sublayers"]) == 5 and a3["c1b_preflush_k3_all_offdiag_ratio"] is not None)
        ok = exact_p and exact_s and a3_ok
        all_ok = all_ok and ok
        cases_out.append(
            {
                "conventions": name,
                "pair_exact": exact_p,
                "single_exact": exact_s,
                "pair_max_abs": p_max_abs,
                "single_max_abs": s_max_abs,
                "axis3_sublayers": len(a3["sublayers"]),
                "ok": ok,
            }
        )
    return {"passed": all_ok, "cases": cases_out}


def run_check_multiseed_aggregator() -> dict[str, Any]:
    """Verify multi-seed paired aggregator computes exact medians, spreads, deltas, and pass counts on 3 seeds."""
    rows: list[dict[str, Any]] = []
    # Synthetic 3-seed data for af3/2k_30gd and boltz2/n2624_9h1g.
    ctrl_af3 = [(0.980, 0.920, 0.840, 10, 0, 0), (0.990, 0.930, 0.860, 14, 0, 1), (0.985, 0.925, 0.850, 12, 0, 0)]
    c1a_af3 = [(0.979, 0.919, 0.838, 11, 0, 0), (0.988, 0.929, 0.855, 13, 0, 1), (0.986, 0.924, 0.852, 12, 0, 0)]
    ctrl_b2 = [(0.840, 0.800, None, 180, 60, 2), (0.860, 0.820, None, 220, 66, 4), (0.850, 0.810, None, 200, 63, 3)]
    c1a_b2 = [(0.838, 0.799, None, 185, 62, 2), (0.856, 0.818, None, 215, 70, 5), (0.849, 0.809, None, 205, 64, 3)]
    c1b_b2 = [(0.838, 0.799, None, 185, 62, 2), (0.827, 0.795, None, 401, 113, 8), (0.848, 0.808, None, 202, 65, 3)]

    def _add(model: str, case: str, arm: str, seed: int, tup: tuple) -> None:
        tm, ld, dq, cl, bo, an = tup
        rows.append(
            {
                "model": model,
                "case": case,
                "arm": "control_bf16" if arm == "ctrl_bf16" else arm,
                "gate79_arm": arm,
                "seed": seed,
                "status": "fit",
                "coords_finite": True,
                "geometry_status": "ok",
                "tm_score": tm,
                "lddt": ld,
                "dockq_status": "ok" if dq is not None else "not_requested",
                "dockq_global": dq,
                "clashes_top": cl,
                "bond_outliers_top": bo,
                "angle_outliers_top": an,
            }
        )

    for idx, seed in enumerate((1, 2, 3)):
        _add("af3", "2k_30gd", "ctrl_bf16", seed, ctrl_af3[idx])
        _add("af3", "2k_30gd", "c1a_kahan_sublayer", seed, c1a_af3[idx])
        _add("af3", "2k_30gd", "c1b_kahan_block_cpu", seed, c1a_af3[idx])
        _add("boltz2", "n2624_9h1g", "ctrl_bf16", seed, ctrl_b2[idx])
        _add("boltz2", "n2624_9h1g", "c1a_kahan_sublayer", seed, c1a_b2[idx])
        _add("boltz2", "n2624_9h1g", "c1b_kahan_block_cpu", seed, c1b_b2[idx])

    agg = aggregate_multiseed_l3(rows, seeds=(1, 2, 3))
    af3_ctrl_tm = agg["cells"]["af3/2k_30gd"]["control"]["resolution_floor"]["tm_score"]
    af3_c1a = agg["cells"]["af3/2k_30gd"]["arms"]["c1a_kahan_sublayer"]
    b2_c1a = agg["cells"]["boltz2/n2624_9h1g"]["arms"]["c1a_kahan_sublayer"]
    b2_c1b = agg["cells"]["boltz2/n2624_9h1g"]["arms"]["c1b_kahan_block_cpu"]

    # Expected: af3 ctrl TM median=0.985, spread=0.010; af3 c1a paired deltas=[-0.001, -0.002, +0.001] -> med=-0.001.
    # b2 c1a passes 3/3, b2 c1b passes 2/3 (fails seed 2 with 113 bonds / 401 clashes).
    ok = bool(
        math.isclose(af3_ctrl_tm["median"], 0.985, abs_tol=1e-6)
        and math.isclose(af3_ctrl_tm["spread"], 0.010, abs_tol=1e-6)
        and math.isclose(af3_c1a["paired_deltas"]["tm_score"]["median"], -0.001, abs_tol=1e-6)
        and af3_c1a["seeds_passed"] == 3
        and b2_c1a["seeds_passed"] == 3
        and b2_c1b["seeds_passed"] == 2
        and b2_c1b["per_seed_pass"]["2"] is False
        and agg["arm_summaries"]["c1a_kahan_sublayer"]["total_cell_seeds_passed"] == 6
        and agg["arm_summaries"]["c1a_kahan_sublayer"]["all_cell_seeds_passed"] is True
        and agg["arm_summaries"]["c1b_kahan_block_cpu"]["total_cell_seeds_passed"] == 5
        and agg["arm_summaries"]["c1b_kahan_block_cpu"]["all_cell_seeds_passed"] is False
        and agg["paired_median_verdict"]["arm_summaries"]["c1a_kahan_sublayer"]["passes_all_cells"] is True
    )
    return {
        "passed": ok,
        "af3_ctrl_tm_floor": af3_ctrl_tm,
        "af3_c1a_tm_delta": af3_c1a["paired_deltas"]["tm_score"],
        "c1a_cell_seeds_passed": agg["arm_summaries"]["c1a_kahan_sublayer"]["total_cell_seeds_passed"],
        "c1b_cell_seeds_passed": agg["arm_summaries"]["c1b_kahan_block_cpu"]["total_cell_seeds_passed"],
    }


def run_stage_check(args: argparse.Namespace) -> dict[str, Any]:
    """Run all 4 CPU-safe verification checks."""
    planted = run_check_planted_outliers()
    carry = run_check_carry_growth()
    parity = run_check_explicit_sublayer_parity()
    multiseed = run_check_multiseed_aggregator()
    passed = bool(planted["passed"] and carry["passed"] and parity["passed"] and multiseed["passed"])
    doc = {
        "gate": "gate80",
        "stage": "check",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(args.device),
        "passed": passed,
        "planted_outliers": planted,
        "carry_growth": carry,
        "explicit_sublayer_parity": parity,
        "multiseed_aggregator": multiseed,
    }
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(args.out / "gate80_check_summary.json", doc)
    return doc


def run_stage_dry(args: argparse.Namespace) -> dict[str, Any]:
    """Fast CPU dry run verifying all checks + model guard + recycles-map + trunk hook restoration."""
    check_doc = run_stage_check(args)

    rejected_of3 = False
    try:
        validate_models(("openfold3",))
    except ValueError:
        rejected_of3 = True

    rmap = parse_recycles_map(0, "af3:0,boltz2:3", ("af3", "boltz2"))
    rmap_ok = rmap == {"af3": 0, "boltz2": 3}

    orig_pf = trunk_gpu.pairformer_stack
    hook_ok = False
    try:
        with _patched_attrs([(trunk_gpu, "pairformer_stack", lambda *a, **kw: None)]):
            hook_ok = trunk_gpu.pairformer_stack is not orig_pf
            raise RuntimeError("intentional exception test")
    except RuntimeError:
        pass
    hook_restore_ok = trunk_gpu.pairformer_stack is orig_pf

    passed = bool(check_doc["passed"] and rejected_of3 and rmap_ok and hook_ok and hook_restore_ok)
    doc = {
        "gate": "gate80",
        "stage": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "passed": passed,
        "check_passed": check_doc["passed"],
        "rejected_unsupported_model": rejected_of3,
        "recycles_map_ok": rmap_ok,
        "hook_restore_ok": hook_ok and hook_restore_ok,
    }
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(args.out / "gate80_dry_summary.json", doc)
    return doc


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 80: Grounded 2D Outlier Anatomy & Multi-Seed L3 Aggregator (AF3 & Boltz-2)",
        allow_abbrev=False,
    )
    p.add_argument("--stage", default="check", choices=VALID_STAGES)
    p.add_argument("--models", default="af3,boltz2", help="Comma-separated models (af3, boltz2 only)")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES), help="Comma-separated prepared cases")
    p.add_argument(
        "--arms",
        default=",".join(DEFAULT_MULTISEED_ARMS),
        help="Comma-separated arms for --stage multiseed-score",
    )
    p.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated seeds for --stage multiseed-score",
    )
    p.add_argument(
        "--folds-dir",
        type=Path,
        default=DEFAULT_FOLDS_DIR,
        help="Read-only root containing Gate 79 L3 fold outputs for --stage multiseed-score",
    )
    p.add_argument("--prepared-dir", type=Path, default=bench_driver.DEFAULT_PREPARED_DIR)
    p.add_argument(
        "--extra-prepared-dirs",
        type=str,
        default="/mnt/fuse4_data/tae/external_bench_inputs",
        help="Optional colon- or comma-separated extra prepared case directories searched in order.",
    )
    p.add_argument("--seed", type=int, default=1, help="RNG seed for --stage anatomy")
    p.add_argument("--recycles", type=int, default=0, help="Default recycle pass to analyze in --stage anatomy")
    p.add_argument(
        "--recycles-map",
        type=str,
        default=None,
        help="Optional per-model recycle override (e.g. 'af3:0,boltz2:3')",
    )
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=256)
    p.add_argument("--backend", default="triton", choices=("triton", "cute", "torch"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--usalign", type=str, default=bench_driver.DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--dockq-bin", type=str, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=None)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    models = validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))

    if args.stage == "check":
        doc = run_stage_check(args)
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0 if doc["passed"] else 1

    if args.stage == "dry":
        doc = run_stage_dry(args)
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0 if doc["passed"] else 1

    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    extra_dirs = gate79._parse_extra_dirs(args.extra_prepared_dirs)

    if args.stage == "anatomy":
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested without available CUDA GPU")
        case_specs = gate79.discover_cases_multi_root(
            args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs
        )
        doc = run_stage_anatomy(args, models, case_specs, device)
        print(
            f"[gate80-anatomy] complete -> {args.out / 'gate80_anatomy_summary.json'} "
            f"(cells={len(doc['cells'])})",
            flush=True,
        )
        return 0

    if args.stage == "multiseed-score":
        arms = validate_multiseed_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))
        seeds = bench_driver.parse_csv_nonneg_ints(args.seeds, flag_name="--seeds")
        dir_arms = list(dict.fromkeys(gate79._dir_arm_label(a) for a in arms))
        case_specs = _discover_cases_for_scoring(
            prepared_dir=args.prepared_dir,
            extra_prepared_dirs=extra_dirs,
            folds_dir=args.folds_dir,
            case_names=case_names,
            models=models,
            dir_arms=dir_arms,
            seeds=seeds,
        )
        doc = run_stage_multiseed_score(args, models, case_specs, arms, seeds)
        pm_v = doc["paired_median_verdict"]
        print(
            f"[gate80-multiseed-score] complete -> {args.out / 'gate80_multiseed_summary.json'} "
            f"(seeds={seeds}, paired_median_verdict={pm_v['verdict']})",
            flush=True,
        )
        return 0 if pm_v["verdict"] != "HALT_CTRL_FAILED" else 1

    raise ValueError(f"unsupported stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
