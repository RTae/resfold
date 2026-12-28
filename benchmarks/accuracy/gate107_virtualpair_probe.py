"""Gate 107: VirtualPair Falsification Probe (Check A1 L1/L2, Check A2 Stacked L3, and Scorer).

Standalone verification harness strictly outside ``src/`` evaluating Concept 11 ``VirtualPair`` on
unmodified pretrained AlphaFold 3 and Boltz-2 weights with zero retraining and zero ``e_cpu``:

  - **Pre-Butterfly Covalent-Split ``NVFP4`` ``TriMul``:**
      Splits the self-copy covalent strip ``h = 0, |i - j| <= 16`` into ``(x_bulk, d_cov)`` BEFORE
      ``RealButterfly`` (real cyclic DFT), collapses frequency-mode peaks across ``k = 0..M-1``,
      quantizes bulk modes with Four-Over-Six ``1x16`` ``NVFP4`` (``all_k`` or ``dc_bf16`` keeping
      ``k = 0`` in ``BF16``), and restores exact Outgoing/Incoming cross-terms via an exact ``BF16``
      spatial epilogue. Contrasted against ``naive_freq_nvfp4`` (deliberate negative control).
  - **Row-``0`` ``FP8`` ``TriAttn``:**
      Wraps ``gate102.orbit_triattn`` with ``gate79.fp8_qkvp_flash_attention`` (zero dropped keys;
      fails clearly if CUDA/FP8 kernel execution is requested when unavailable).
  - **Exact ``INT4 (1x32)`` ``L_orb`` Emulation:**
      Applies ``pack_int4_bias`` + ``unpack_int4_bias`` (``src/kernels/packed_bias_attention.py``)
      into ``BF16`` before ``_gate104_offset_l_orb_cute.launch`` for low-``M`` (``M < 4``), keeping
      exact ``BF16`` on ``M >= 4``.
  - **``O(1)`` Phase-Aware Virtual Pair Planner:**
      Routes ``(TRUNK, DIFF, CONF)`` across ``(rep, prec, tier, est_peak_gib)`` with zero fake
      offloads (``GPU-Res`` whenever ``est_peak_gib <= 0.90 * v_gpu_gib``, ``Host-BandStream``
      otherwise).
  - **Stages:** ``check`` (CPU L1/L2 + planner + guard self-checks), ``l2_probe`` (Check A1 on real
      ``4k_10fd`` & ``8k_8vb4`` blocks), ``l3_fold`` (Check A2 isolated subprocess L3 folds), and
      ``score`` (0-GPU ``USalign`` + ``CCP4 MonLib`` scoring and Gate 107 verdicts).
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
import dataclasses  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84  # noqa: E402
from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102  # noqa: E402
from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103  # noqa: E402
from benchmarks.accuracy import gate104_symfold_whole_bench as gate104  # noqa: E402
from benchmarks.accuracy import gate105_whole_trunk_bench as gate105  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels import gate78_fp8_cute_triattn_trial as gate78  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE, PACKED_BIAS_GROUP  # noqa: E402
from src.kernels.packed_bias_attention import pack_int4_bias, unpack_int4_bias  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import TriangleMultiplicationStages  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks.conventions import TrunkConventions  # noqa: E402
from src.stacks.weights import (  # noqa: E402
    PairformerBlockWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "l2_probe", "l3_fold", "score")
VALID_TRIMUL_MODES: tuple[str, ...] = ("fp32_ref", "bf16_ref", "naive_freq_nvfp4", "all_k", "dc_bf16")
VALID_MODE_POLICIES: tuple[str, ...] = ("auto", "all_k", "dc_bf16")
VALID_DIRECTIONS: tuple[str, ...] = ("outgoing", "incoming")
ARM_NAME: str = "g107_virtualpair"
DEFAULT_CTRL_DIR: Path = Path("/mnt/fuse4_data/tae/measure/runs/gate79_4k_generalization/l3_folds")
DEFAULT_PREPARED_DIR: Path = Path("/home/tae/protein-sequence-input-data")
DEFAULT_USALIGN_BIN: Path = Path("/mnt/fuse4_data/tae/tools/USalign/USalign")
DEFAULT_MONLIB_DIR: Path = Path("/mnt/fuse4_data/tae/data/ccp4_monlib")
CHECK_A1_BLOCKS: dict[str, tuple[int, ...]] = {"af3": (0, 15, 31, 45), "boltz2": (0, 15, 31, 60)}
DEFAULT_BAND_W: int = 16
DEFAULT_L_ORB_INT4_MAX_M: int = 3
DEFAULT_CHANNEL_CHUNK: int = 32
GIB: float = float(2**30)
MIB: float = float(2**20)
EPS: float = 1e-12

# Measured 5-seed RTX PRO 6000 control bands (benchmarks/result-data/resfold_pro6000.csv:106,110,294-297,311-314)
# plus Gate 103 H100 Job 45311 AF3 control (TM = 0.9314).
EIGHT_K_CONTROL_BANDS: dict[str, dict[str, Any]] = {
    "af3": {
        "tm_band": (0.8958, 0.9341),
        "h100_ref_tm": 0.9314,
        "tm_h100_screen_floor": 0.9164,
        "lddt_band": (0.7136, 0.7715),
        "bonds_max": 1.0,
        "bonds_hard_fail": 2.0,
        "clashes_ref": 150.0,
        "clashes_range": (101.0, 193.0),
        "clashes_max": 197.0,
        "clashes_hard_fail": 245.0,
        "tm_hard_fail": 0.880,
    },
    "boltz2": {
        "tm_band": (0.8704, 0.8765),
        "tm_screen_floor": 0.8585,
        "lddt_band": (0.6407, 0.6478),
        "bonds_range": (585.0, 795.0),
        "bonds_max": 795.0,
        "bonds_hard_fail": 850.0,
        "clashes_ref": 711.0,
        "clashes_range": (585.0, 750.0),
        "clashes_max": 898.0,
        "clashes_hard_fail": 1086.5,
        "tm_hard_fail": 0.840,
    },
}


class _StopAfterTrunk(Exception):
    """Raised cleanly after the final probed trunk pass finishes in ``l2_probe``."""


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _metric_float(m: Mapping[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in m and m[k] is not None and not isinstance(m[k], bool):
            try:
                return float(m[k])
            except (TypeError, ValueError):
                return None
    return None


def _is_finite(val: float | None) -> bool:
    return val is not None and math.isfinite(val)


def _normalize_valid_mask_2d(
    valid_mask: torch.Tensor | None,
    unit_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Normalize optional 1D ``[L]`` or 2D ``[L, L]`` validity mask to boolean ``[L, L]``."""
    if valid_mask is None:
        return None
    vm = valid_mask.to(device=device)
    vb = vm if vm.dtype == torch.bool else (vm > 0.5)
    if vb.ndim == 1:
        if int(vb.shape[0]) != unit_len:
            raise ValueError(f"1D valid_mask length {vb.shape[0]} != L={unit_len}")
        return vb[:, None] & vb[None, :]
    if vb.ndim == 2:
        if tuple(vb.shape) != (unit_len, unit_len):
            raise ValueError(f"2D valid_mask shape {tuple(vb.shape)} != ({unit_len}, {unit_len})")
        return vb
    raise ValueError(f"valid_mask must be 1D [L] or 2D [L, L], got {tuple(vb.shape)}")


# ------------------------------------------------------------------ Pre-Butterfly Covalent-Split TriMul


@torch.no_grad()
def split_h0_covalent_band(
    x_orb: torch.Tensor,
    band_w: int = DEFAULT_BAND_W,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split self-copy covalent band ``h = 0, |i - j| <= band_w`` out of ``x_orb [..., M, L, L]``.

    Returns ``(x_bulk, d_cov)`` with shapes ``([..., M, L, L], [..., L, L])`` without mutating
    ``x_orb``. Guarantees ``x_bulk[..., 0, :, :] + d_cov == x_orb[..., 0, :, :]`` on all valid
    positions, and strictly zeros masked padding entries when ``valid_mask`` is supplied.
    """
    if x_orb.ndim < 3 or x_orb.shape[-2] != x_orb.shape[-1]:
        raise ValueError(f"x_orb must have shape [..., M, L, L], got {tuple(x_orb.shape)}")
    unit_len = int(x_orb.shape[-1])
    if int(x_orb.shape[-3]) < 1 or unit_len < 1:
        raise ValueError(f"x_orb must have positive M and L, got {tuple(x_orb.shape)}")

    valid2d = _normalize_valid_mask_2d(valid_mask, unit_len, x_orb.device)
    x_clean = torch.where(valid2d, x_orb, torch.zeros_like(x_orb)) if valid2d is not None else x_orb.clone()
    h0 = x_clean[..., 0, :, :]

    if int(band_w) < 0:
        return x_clean, torch.zeros_like(h0)

    idx = torch.arange(unit_len, device=x_orb.device)
    band_mask = (idx[:, None] - idx[None, :]).abs() <= int(band_w)
    if valid2d is not None:
        band_mask = band_mask & valid2d

    d_cov = torch.where(band_mask, h0, torch.zeros_like(h0)).contiguous()
    x_bulk = x_clean
    x_bulk[..., 0, :, :] = torch.where(band_mask, torch.zeros_like(h0), h0)
    return x_bulk.contiguous(), d_cov


@torch.no_grad()
def spatial_covalent_epilogue(
    a_bulk: torch.Tensor,
    b_bulk: torch.Tensor,
    d_a: torch.Tensor,
    d_b: torch.Tensor,
    direction: str,
    *,
    gemm_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype = torch.float32,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact spatial epilogue over all cyclic offsets ``h = 0..M-1`` with ``-h = (M - h) % M``.

    - Outgoing: ``d_a @ b_bulk[-h]^T + a_bulk[h] @ d_b^T + delta_{h,0} d_a @ d_b^T``
    - Incoming: ``d_b^T @ a_bulk[h] + b_bulk[-h]^T @ d_a + delta_{h,0} d_b^T @ d_a``

    Accepts ``a_bulk, b_bulk`` of shape ``[cc, M, L, L]`` (or ``[M, L, L]``) and ``d_a, d_b`` of
    shape ``[cc, L, L]`` (or ``[L, L]``). Accumulates in FP32 and zeros masked padding entries.
    """
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"direction must be one of {VALID_DIRECTIONS}, got {direction!r}")
    if a_bulk.shape != b_bulk.shape or d_a.shape != d_b.shape:
        raise ValueError(
            f"mismatched operand shapes: a_bulk={tuple(a_bulk.shape)}, b_bulk={tuple(b_bulk.shape)}, "
            f"d_a={tuple(d_a.shape)}, d_b={tuple(d_b.shape)}"
        )

    squeezed = a_bulk.ndim == 3
    if squeezed:
        ab = a_bulk.unsqueeze(0)
        bb = b_bulk.unsqueeze(0)
        da = d_a.unsqueeze(0)
        db = d_b.unsqueeze(0)
    elif a_bulk.ndim == 4:
        ab, bb, da, db = a_bulk, b_bulk, d_a, d_b
    else:
        raise ValueError(f"a_bulk must be 3D [M, L, L] or 4D [cc, M, L, L], got {tuple(a_bulk.shape)}")

    cc, m, unit_len, width = (int(s) for s in ab.shape)
    if unit_len != width or tuple(da.shape) != (cc, unit_len, unit_len):
        raise ValueError(
            f"expected square [cc, M, L, L] and [cc, L, L], got {tuple(ab.shape)} and {tuple(da.shape)}"
        )

    dev = ab.device
    g_dt = ab.dtype if gemm_dtype is None else gemm_dtype
    valid2d = _normalize_valid_mask_2d(valid_mask, unit_len, dev)

    ab_g = ab.to(dtype=g_dt)
    bb_g = bb.to(dtype=g_dt)
    da_g = da.to(dtype=g_dt)
    db_g = db.to(dtype=g_dt)
    if valid2d is not None:
        ab_g = torch.where(valid2d, ab_g, torch.zeros_like(ab_g))
        bb_g = torch.where(valid2d, bb_g, torch.zeros_like(bb_g))
        da_g = torch.where(valid2d, da_g, torch.zeros_like(da_g))
        db_g = torch.where(valid2d, db_g, torch.zeros_like(db_g))

    out = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=torch.float32)
    if direction == "outgoing":
        db_t = db_g.transpose(1, 2)
        for h in range(m):
            h_neg = (m - h) % m
            term = torch.bmm(da_g, bb_g[:, h_neg].transpose(1, 2)).float()
            term.add_(torch.bmm(ab_g[:, h], db_t).float())
            if h == 0:
                term.add_(torch.bmm(da_g, db_t).float())
            out[:, h] = term
    else:
        db_t = db_g.transpose(1, 2)
        for h in range(m):
            h_neg = (m - h) % m
            term = torch.bmm(db_t, ab_g[:, h]).float()
            term.add_(torch.bmm(bb_g[:, h_neg].transpose(1, 2), da_g).float())
            if h == 0:
                term.add_(torch.bmm(db_t, da_g).float())
            out[:, h] = term

    if valid2d is not None:
        out = torch.where(valid2d, out, torch.zeros_like(out))
    res = out if out_dtype == torch.float32 else out.to(dtype=out_dtype)
    return res.squeeze(0) if squeezed else res


@torch.no_grad()
def _quantize_freq_modes_nvfp4(
    x_modes: torch.Tensor,  # [cc, K_modes, L, L]
    *,
    outgoing: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Quantize frequency modes in ``1x16`` ``4/6`` ``NVFP4`` strictly along the GEMM reduction axis."""
    if x_modes.shape[1] == 0:
        return x_modes.float(), {
            "nonzero_blocks": 0.0,
            "subnormal_block_frac": 0.0,
            "zero_flush_block_frac": 0.0,
            "picked_4_frac": 0.0,
        }
    # Outgoing contracts along last axis (dim=-1); Incoming contracts along row axis (dim=-2).
    x_k = x_modes if outgoing else x_modes.transpose(-1, -2).contiguous()
    gmax = x_k.float().abs().amax(dim=(-2, -1))  # [cc, K_modes] per-channel per-mode scale
    dq_k, stats = gate84.quantize_dequant_nvfp4(x_k, global_amax=gmax, four_over_six=True)
    dq = dq_k if outgoing else dq_k.transpose(-1, -2).contiguous()
    return dq, stats


@torch.no_grad()
def _contract_freq_modes_real(
    a_hat: torch.Tensor,  # [cc, M, L, L]
    b_hat: torch.Tensor,  # [cc, M, L, L]
    *,
    outgoing: bool,
    dc_gemm_dtype: torch.dtype,
    ac_gemm_dtype: torch.dtype,
) -> torch.Tensor:
    """Multiply real-DFT frequency modes ``(a_hat, b_hat)`` and return ``o_hat [cc, M, L, L]`` FP32."""
    cc, m, unit_len, _ = (int(s) for s in a_hat.shape)
    dev = a_hat.device
    o_hat = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=torch.float32)

    # DC mode (k = 0, purely real)
    a0 = a_hat[:, 0].to(dtype=dc_gemm_dtype)
    b0 = b_hat[:, 0].to(dtype=dc_gemm_dtype)
    o_hat[:, 0] = (torch.bmm(a0, b0.transpose(1, 2)) if outgoing else torch.bmm(b0.transpose(1, 2), a0)).float()

    # Interior conjugate frequency pairs (cosine = 2f - 1, sine = 2f)
    n_pairs = (m - 1) // 2
    for f in range(1, n_pairs + 1):
        r_idx = 2 * f - 1
        i_idx = 2 * f
        ar = a_hat[:, r_idx].to(dtype=ac_gemm_dtype)
        ai = a_hat[:, i_idx].to(dtype=ac_gemm_dtype)
        br = b_hat[:, r_idx].to(dtype=ac_gemm_dtype)
        bi = b_hat[:, i_idx].to(dtype=ac_gemm_dtype)
        if outgoing:
            o_hat[:, r_idx] = torch.bmm(ar, br.transpose(1, 2)).float() + torch.bmm(ai, bi.transpose(1, 2)).float()
            o_hat[:, i_idx] = torch.bmm(ai, br.transpose(1, 2)).float() - torch.bmm(ar, bi.transpose(1, 2)).float()
        else:
            o_hat[:, r_idx] = torch.bmm(br.transpose(1, 2), ar).float() + torch.bmm(bi.transpose(1, 2), ai).float()
            o_hat[:, i_idx] = torch.bmm(br.transpose(1, 2), ai).float() - torch.bmm(bi.transpose(1, 2), ar).float()

    # Even Nyquist mode (k = M - 1, purely real)
    if m % 2 == 0:
        an = a_hat[:, m - 1].to(dtype=ac_gemm_dtype)
        bn = b_hat[:, m - 1].to(dtype=ac_gemm_dtype)
        o_hat[:, m - 1] = (
            torch.bmm(an, bn.transpose(1, 2)) if outgoing else torch.bmm(bn.transpose(1, 2), an)
        ).float()

    return o_hat


@torch.no_grad()
def measure_mode_peak_collapse(
    x_orb: torch.Tensor,  # [cc, M, L, L]
    *,
    band_w: int = DEFAULT_BAND_W,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Measure ``RealButterfly`` frequency-mode peak collapse from Pre-Butterfly ``h = 0`` excision."""
    if x_orb.ndim != 4:
        raise ValueError(f"expected [cc, M, L, L], got {tuple(x_orb.shape)}")
    cc, m, unit_len, _ = (int(s) for s in x_orb.shape)
    dev = x_orb.device
    valid2d = _normalize_valid_mask_2d(valid_mask, unit_len, dev)
    x_clean = torch.where(valid2d, x_orb.float(), 0.0) if valid2d is not None else x_orb.float()
    x_bulk, _ = split_h0_covalent_band(x_clean, band_w=band_w, valid_mask=valid2d)

    q_f32, _ = gate103._real_cyclic_dft_matrices(m, dev)
    raw_hat = torch.matmul(q_f32, x_clean.reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)
    bulk_hat = torch.matmul(q_f32, x_bulk.reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)

    raw_peaks = [float(raw_hat[:, k].abs().amax().item()) for k in range(m)]
    bulk_peaks = [float(bulk_hat[:, k].abs().amax().item()) for k in range(m)]
    raw_max = max(raw_peaks) if raw_peaks else 0.0
    bulk_max = max(bulk_peaks) if bulk_peaks else 0.0
    peak_drop_ratio = raw_max / max(bulk_max, EPS)

    # Modes coupled to h = 0 have |Q[k, 0]| > 0 (DC k=0, cosine rows 2f-1, and even Nyquist k=M-1).
    q_col0 = q_f32[:, 0].abs().cpu().tolist()
    coupled_drops = [
        raw_peaks[k] / max(bulk_peaks[k], EPS) for k in range(m) if q_col0[k] > 1e-6
    ]
    # Complex frequency bands f = 0..M//2 combine cosine+sine pairs.
    band_drops: list[float] = [raw_peaks[0] / max(bulk_peaks[0], EPS)]
    for f in range(1, (m - 1) // 2 + 1):
        r_idx, i_idx = 2 * f - 1, 2 * f
        raw_b = float(torch.hypot(raw_hat[:, r_idx], raw_hat[:, i_idx]).amax().item())
        bulk_b = float(torch.hypot(bulk_hat[:, r_idx], bulk_hat[:, i_idx]).amax().item())
        band_drops.append(raw_b / max(bulk_b, EPS))
    if m % 2 == 0:
        band_drops.append(raw_peaks[m - 1] / max(bulk_peaks[m - 1], EPS))

    return {
        "raw_mode_peaks": [round(v, 6) for v in raw_peaks],
        "bulk_mode_peaks": [round(v, 6) for v in bulk_peaks],
        "raw_peak_max": round(raw_max, 6),
        "bulk_peak_max": round(bulk_max, 6),
        "peak_drop_ratio": round(peak_drop_ratio, 4),
        "coupled_modes_min_drop": round(min(coupled_drops), 4) if coupled_drops else 1.0,
        "freq_band_min_drop": round(min(band_drops), 4) if band_drops else 1.0,
    }


@torch.no_grad()
def pre_butterfly_covalent_split_trimul(
    a_orb: torch.Tensor,  # [cc, M, L, L]
    b_orb: torch.Tensor,  # [cc, M, L, L]
    *,
    outgoing: bool,
    mode: str = "dc_bf16",
    band_w: int = DEFAULT_BAND_W,
    gemm_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype = torch.float32,
    valid_mask: torch.Tensor | None = None,
    use_covalent_split_for_ref: bool = True,
    stats_out: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Pre-Butterfly Covalent-Split cyclic-orbit ``TriMul`` contraction on ``[cc, M, L, L]``.

    Modes:
      - ``fp32_ref``: exact FP32 ``RealButterfly`` (+ exact FP32 spatial epilogue when ``band_w >= 0``).
      - ``bf16_ref``: ``BF16`` (or explicit ``gemm_dtype``) ``RealButterfly`` (+ exact spatial epilogue).
      - ``naive_freq_nvfp4``: deliberate negative control — ``RealButterfly`` FIRST, then ``4/6``
        ``NVFP4`` across all modes ``k = 0..M-1`` (no covalent excision).
      - ``all_k``: excises ``h = 0, |i - j| <= band_w`` BEFORE ``RealButterfly``, ``4/6`` ``NVFP4``
        on all modes ``k = 0..M-1``, inverse butterfly, plus exact ``BF16`` spatial epilogue.
      - ``dc_bf16``: excises ``h = 0, |i - j| <= band_w`` BEFORE ``RealButterfly``, keeps ``k = 0``
        (DC mode) in exact ``BF16``, ``4/6`` ``NVFP4`` on ``k >= 1``, plus exact ``BF16`` epilogue.
    """
    if mode not in VALID_TRIMUL_MODES:
        raise ValueError(f"unsupported mode {mode!r}; expected one of {VALID_TRIMUL_MODES}")
    if a_orb.ndim != 4 or b_orb.shape != a_orb.shape or a_orb.shape[-2] != a_orb.shape[-1]:
        raise ValueError(
            f"a_orb and b_orb must have matching shape [cc, M, L, L], got {tuple(a_orb.shape)} and {tuple(b_orb.shape)}"
        )

    cc, m, unit_len, _ = (int(s) for s in a_orb.shape)
    dev = a_orb.device
    valid2d = _normalize_valid_mask_2d(valid_mask, unit_len, dev)
    a_clean = torch.where(valid2d, a_orb, torch.zeros_like(a_orb)) if valid2d is not None else a_orb
    b_clean = torch.where(valid2d, b_orb, torch.zeros_like(b_orb)) if valid2d is not None else b_orb

    direction = "outgoing" if outgoing else "incoming"
    q_f32, s_inv_f32 = gate103._real_cyclic_dft_matrices(m, dev)

    if mode == "fp32_ref":
        eff_dt = torch.float32
    elif mode == "bf16_ref":
        eff_dt = torch.bfloat16 if gemm_dtype is None else gemm_dtype
    else:
        eff_dt = torch.bfloat16 if gemm_dtype is None else gemm_dtype

    do_split = (
        (mode in ("all_k", "dc_bf16"))
        or (mode in ("fp32_ref", "bf16_ref") and use_covalent_split_for_ref and int(band_w) >= 0)
    )
    if do_split:
        a_bulk, d_a = split_h0_covalent_band(a_clean, band_w=band_w, valid_mask=valid2d)
        b_bulk, d_b = split_h0_covalent_band(b_clean, band_w=band_w, valid_mask=valid2d)
    else:
        a_bulk, b_bulk = a_clean, b_clean
        d_a = d_b = None

    q_g = q_f32.to(dtype=eff_dt)
    a_hat = torch.matmul(q_g, a_bulk.to(dtype=eff_dt).reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)
    b_hat = torch.matmul(q_g, b_bulk.to(dtype=eff_dt).reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)

    if mode in ("fp32_ref", "bf16_ref"):
        o_hat = _contract_freq_modes_real(
            a_hat, b_hat, outgoing=outgoing, dc_gemm_dtype=eff_dt, ac_gemm_dtype=eff_dt,
        )
        nvfp4_stats: dict[str, float] | None = None
    elif mode in ("naive_freq_nvfp4", "all_k"):
        a_q, st_a = _quantize_freq_modes_nvfp4(a_hat, outgoing=outgoing)
        b_q, st_b = _quantize_freq_modes_nvfp4(b_hat, outgoing=outgoing)
        # Native SM120 NVFP4 Tensor Cores compute exact FP4*FP4 products accumulated in FP32.
        o_hat = _contract_freq_modes_real(
            a_q, b_q, outgoing=outgoing, dc_gemm_dtype=torch.float32, ac_gemm_dtype=torch.float32,
        )
        del a_q, b_q
        nvfp4_stats = {
            "subnormal_block_frac": 0.5 * (st_a["subnormal_block_frac"] + st_b["subnormal_block_frac"]),
            "zero_flush_block_frac": 0.5 * (st_a["zero_flush_block_frac"] + st_b["zero_flush_block_frac"]),
            "picked_4_frac": 0.5 * (st_a["picked_4_frac"] + st_b["picked_4_frac"]),
        }
    else:  # mode == "dc_bf16"
        if m > 1:
            a_ac_q, st_a = _quantize_freq_modes_nvfp4(a_hat[:, 1:], outgoing=outgoing)
            b_ac_q, st_b = _quantize_freq_modes_nvfp4(b_hat[:, 1:], outgoing=outgoing)
            a_comb = torch.cat([a_hat[:, :1].float(), a_ac_q], dim=1)
            b_comb = torch.cat([b_hat[:, :1].float(), b_ac_q], dim=1)
            del a_ac_q, b_ac_q
            nvfp4_stats = {
                "subnormal_block_frac": 0.5 * (st_a["subnormal_block_frac"] + st_b["subnormal_block_frac"]),
                "zero_flush_block_frac": 0.5 * (st_a["zero_flush_block_frac"] + st_b["zero_flush_block_frac"]),
                "picked_4_frac": 0.5 * (st_a["picked_4_frac"] + st_b["picked_4_frac"]),
            }
        else:
            a_comb, b_comb = a_hat.float(), b_hat.float()
            nvfp4_stats = {"subnormal_block_frac": 0.0, "zero_flush_block_frac": 0.0, "picked_4_frac": 0.0}
        o_hat = _contract_freq_modes_real(
            a_comb, b_comb, outgoing=outgoing, dc_gemm_dtype=eff_dt, ac_gemm_dtype=torch.float32,
        )
        del a_comb, b_comb

    del a_hat, b_hat
    out_f32 = torch.matmul(s_inv_f32, o_hat.reshape(cc, m, -1)).view(cc, m, unit_len, unit_len)
    del o_hat

    if do_split and d_a is not None and d_b is not None:
        corr = spatial_covalent_epilogue(
            a_bulk, b_bulk, d_a, d_b, direction,
            gemm_dtype=eff_dt, out_dtype=torch.float32, valid_mask=valid2d,
        )
        out_f32.add_(corr)
        del corr

    if valid2d is not None:
        out_f32 = torch.where(valid2d, out_f32, torch.zeros_like(out_f32))

    if stats_out is not None and nvfp4_stats is not None:
        stats_out.update(nvfp4_stats)
    return out_f32 if out_dtype == torch.float32 else out_f32.to(dtype=out_dtype)


@torch.no_grad()
def orbit_trimul_pre_butterfly(
    w: TriangleMultiplicationWeights,
    z_orb: torch.Tensor,  # [M, L, L, C], updated in place!
    *,
    outgoing: bool,
    fast_variance: bool,
    mode: str = "dc_bf16",
    band_w: int = DEFAULT_BAND_W,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = DEFAULT_CHANNEL_CHUNK,
    backend: str = "torch",
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full cyclic-orbit ``TriMul`` using ``pre_butterfly_covalent_split_trimul`` on ``Z_orb [M, L, L, C]``."""
    m, unit_len, _, c = (int(s) for s in z_orb.shape)
    dev = z_orb.device
    dt = z_orb.dtype
    chunk = max(1, int(channel_chunk))
    valid2d = _normalize_valid_mask_2d(valid_mask, unit_len, dev)

    if backend in ("triton", "cute") and dt in (torch.bfloat16, torch.float16) and valid2d is None:
        stages = TriangleMultiplicationStages(
            w, z_orb, contraction="cublas", fast_variance=fast_variance, backend=backend,
        )
        z_flat = z_orb.reshape(m * unit_len, unit_len, c)
        mask_ones = torch.ones((m * unit_len, unit_len), device=dev, dtype=dt)
        a = stages.operand_a(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        b = stages.operand(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        del mask_ones

        for c0 in range(0, c, chunk):
            c1 = min(c0 + chunk, c)
            out_c = pre_butterfly_covalent_split_trimul(
                a[c0:c1], b[c0:c1],
                outgoing=outgoing, mode=mode, band_w=band_w,
                gemm_dtype=bmm_dtype, out_dtype=dt,
            )
            a[c0:c1].copy_(out_c)
            del out_c
        del b

        stages._epilogue(a.view(c, m * unit_len, unit_len), z_flat, z_flat, residual=True)
        del a
        return z_orb

    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    x = layer_norm(z_orb, ln_s, ln_o, fast_variance=fast_variance)
    w_ga_all = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa_all = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb_all = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb_all = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()

    raw_out = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    for c0 in range(0, c, chunk):
        c1 = min(c0 + chunk, c)
        a = torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float()
        b = torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float()
        ac = a.permute(3, 0, 1, 2).contiguous()
        bc = b.permute(3, 0, 1, 2).contiguous()
        del a, b

        out_c = pre_butterfly_covalent_split_trimul(
            ac, bc,
            outgoing=outgoing, mode=mode, band_w=band_w,
            gemm_dtype=bmm_dtype, out_dtype=torch.float32, valid_mask=valid2d,
        )
        del ac, bc
        raw_out[:, :, :, c0:c1] = out_c.permute(1, 2, 3, 0)
        del out_c

    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    normed = layer_norm(raw_out, cs, co, fast_variance=fast_variance).to(dtype=dt)
    del raw_out
    out_proj = linear(normed, w.w_output.to(device=dev, dtype=dt))
    del normed
    out_gate = torch.sigmoid(linear(x, w.w_gating.to(device=dev, dtype=dt)))
    del x
    delta = out_proj * out_gate
    if valid2d is not None:
        delta = torch.where(valid2d.unsqueeze(0).unsqueeze(-1), delta, torch.zeros_like(delta))
    z_orb.add_(delta)
    del out_proj, out_gate, delta
    return z_orb


# ------------------------------------------------------------------ Row-0 FP8 TriAttn & INT4 L_orb Emulation


@torch.no_grad()
def orbit_triattn_fp8(
    w: TriangleAttentionWeights,
    z_orb: torch.Tensor,  # [M, L, L, C], updated in place!
    *,
    transpose: bool,
    policy: Any,
    conventions: TrunkConventions,
    pad_align: int | None = None,
    require_fp8_kernel: bool | None = None,
    key_chunk: int = 256,
) -> torch.Tensor:
    """Wrap ``gate102.orbit_triattn`` using ``gate79.fp8_qkvp_flash_attention`` on Row ``0`` (zero dropped keys).

    Fails clearly with ``RuntimeError`` when a GPU FP8 backend (``triton`` or ``cute``) is
    requested on CPU or on a device where Gate 78 FP8 CuTe/Triton kernels are unavailable.
    """
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads
    req_backend = str(getattr(policy, "backend", "torch"))
    strict_gpu = (req_backend in ("triton", "cute")) if require_fp8_kernel is None else bool(require_fp8_kernel)

    if strict_gpu:
        if not z_orb.is_cuda:
            raise RuntimeError(
                f"orbit_triattn_fp8 requires a CUDA tensor for backend={req_backend!r}, got device={z_orb.device}"
            )
        if req_backend == "cute" and not gate79._cute_fp8_usable(z_orb.device, dim):
            raise RuntimeError(
                f"orbit_triattn_fp8 requested CuTe FP8 kernel on {z_orb.device} (dim={dim}), "
                "but Gate 78 CuTe FP8 / Triton prequant is unavailable"
            )
        if req_backend == "triton" and not gate78._triton_available():
            raise RuntimeError("orbit_triattn_fp8 requested Triton backend, but Triton is unavailable")

    @torch.no_grad()
    def _fp8_flash_adapter(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        scale: float | None = None,
        mask_mode: str = "where",
        mask_value: float = ADDITIVE_MASK_VALUE,
        backend: str = "torch",
        out: torch.Tensor | None = None,
        batch_group: int | None = None,
        **tile_kw: Any,
    ) -> torch.Tensor:
        del batch_group, tile_kw
        km_eff = key_mask
        if km_eff is not None and backend == "torch" and int(km_eff.shape[-1]) > int(k.shape[2]):
            km_eff = km_eff[..., : int(k.shape[2])]
        return gate79.fp8_qkvp_flash_attention(
            q,
            k,
            v,
            bias=bias,
            key_mask=km_eff,
            scale=scale,
            mask_mode=mask_mode,
            mask_value=mask_value,
            bias_prescaled_log2=False,
            out=out,
            out_dtype=q.dtype,
            backend=backend,
            key_chunk=key_chunk,
        )

    with _patched_attrs([(gate102, "flash_attention", _fp8_flash_adapter)]):
        return gate102.orbit_triattn(
            w,
            z_orb,
            transpose=transpose,
            policy=policy,
            conventions=conventions,
            pad_align=pad_align,
        )


def should_quantize_l_orb_int4(m_copies: int, max_m: int = DEFAULT_L_ORB_INT4_MAX_M) -> bool:
    """Return True when ``L_orb`` uses verified ``INT4 (1x32)`` emulation (``M <= max_m``, default ``M < 4``)."""
    return int(m_copies) <= int(max_m)


@torch.no_grad()
def quantize_l_orb_int4_emul(
    l_orb: torch.Tensor,
    group_size: int = PACKED_BIAS_GROUP,
    *,
    m_copies: int | None = None,
    max_m: int = DEFAULT_L_ORB_INT4_MAX_M,
    unit_len: int | None = None,
    backend: str = "torch",
    inplace: bool = False,
) -> torch.Tensor:
    """Apply exact ``pack_int4_bias`` + ``unpack_int4_bias`` into ``BF16`` for ``M <= max_m`` (default ``M < 4``).

    Accepts ``l_orb`` of shape ``[num_blocks, H, K_orb, L, L_stride]`` (5D) or ``[H, K_orb, L, L_stride]``
    (4D). When ``eff_m > max_m`` (``M >= 4``), returns ``BF16`` untouched without INT4 quantization.
    """
    if int(group_size) != PACKED_BIAS_GROUP:
        raise ValueError(f"pack_int4_bias requires group_size == {PACKED_BIAS_GROUP}, got {group_size}")
    if l_orb.ndim not in (4, 5):
        raise ValueError(f"l_orb must be 4D [H, K_orb, L, L_stride] or 5D [B, H, K_orb, L, L_stride], got {tuple(l_orb.shape)}")

    is_4d = l_orb.ndim == 4
    l5 = l_orb.unsqueeze(0) if is_4d else l_orb
    n_blk, _heads, k_orb, l_rows, l_stride = (int(s) for s in l5.shape)
    eff_l = l_rows if unit_len is None else int(unit_len)
    if eff_l <= 0 or eff_l > l_rows or eff_l > l_stride:
        raise ValueError(f"invalid unit_len={eff_l} for l_orb shape {tuple(l_orb.shape)}")

    eff_m = k_orb if m_copies is None else int(m_copies)
    if not should_quantize_l_orb_int4(eff_m, max_m=max_m):
        res = l_orb if (inplace and l_orb.dtype == torch.bfloat16) else l_orb.to(dtype=torch.bfloat16).clone()
        return res

    eff_backend = backend if l5.is_cuda else "torch"
    if inplace and l5.dtype == torch.bfloat16:
        out5 = l5
    else:
        out5 = torch.zeros(l5.shape, device=l5.device, dtype=torch.bfloat16)

    for bi in range(n_blk):
        for k in range(k_orb):
            blk_sq = l5[bi, :, k, :eff_l, :eff_l].contiguous()
            packed = pack_int4_bias(blk_sq, backend=eff_backend)
            dq = unpack_int4_bias(packed).to(dtype=torch.bfloat16)
            out5[bi, :, k, :eff_l, :eff_l].copy_(dq)
            if l_stride > eff_l:
                out5[bi, :, k, :, eff_l:].zero_()
            del blk_sq, packed, dq

    return out5.squeeze(0) if is_4d else out5


# ------------------------------------------------------------------ O(1) Phase-Aware Virtual Pair Planner


@dataclass(frozen=True)
class PhasePlan:
    """Single-phase execution plan returned by :func:`resolve_virtualpair_plan`."""

    rep: str
    prec: str
    tier: str
    est_peak_gib: float
    table_gib: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rep": self.rep,
            "prec": self.prec,
            "tier": self.tier,
            "est_peak_gib": self.est_peak_gib,
            "table_gib": self.table_gib,
        }


def resolve_virtualpair_plan(
    n_tokens: int,
    m_copies: int,
    l_b: int,
    v_gpu_gib: float,
    *,
    sm_arch: int = 120,
    l2_mib: float = 128.0,
    l_min_nvfp4: int = 1024,
    l_orb_int4_max_m: int = DEFAULT_L_ORB_INT4_MAX_M,
) -> dict[str, PhasePlan]:
    """O(1) Phase-Aware Virtual Pair Planner over ``(TRUNK, DIFF, CONF)`` with zero fake offloads.

    Selects ``GPU-Res`` whenever ``est_peak_gib <= 0.90 * v_gpu_gib`` and ``Host-BandStream``
    otherwise, matching Concept 11 Section 3.3 across ``A_m``, ``A_m + B_1``, and ``M = 1`` complexes.
    """
    n = int(n_tokens)
    m = int(m_copies)
    lb = int(l_b)
    v_gpu = float(v_gpu_gib)
    if n < 1 or m < 1 or lb < 0 or lb >= n:
        raise ValueError(f"invalid stoichiometry: n_tokens={n}, m_copies={m}, l_b={lb}")
    if (n - lb) % m != 0:
        raise ValueError(f"(n_tokens - l_b) = {n - lb} is not divisible by m_copies = {m}")
    if v_gpu <= 0.0:
        raise ValueError(f"v_gpu_gib must be positive, got {v_gpu}")

    l_a = (n - lb) // m
    budget_gib = 0.90 * v_gpu
    use_unique = m >= 2
    unique_pair_elems = (m * l_a * l_a + 2 * l_a * lb + lb * lb) if use_unique else (n * n)

    # 1. TRUNK: CanonicalBlockTable BF16 Z + Pre-Butterfly NVFP4 TriMul (SM>=120 & L_eff>=l_min) + FP8 TriAttn
    trunk_rep = "Unique" if use_unique else "Dense"
    z_table_gib = float(unique_pair_elems * 128 * 2) / GIB
    b_circ_gib = float(4 * n * n * 2) / GIB
    trunk_est_peak_gib = 1.5 * z_table_gib + b_circ_gib + 1.0
    l_eff_trunk = l_a if use_unique else n
    trimul_prec_trunk = "NVFP4" if (int(sm_arch) >= 120 and l_eff_trunk >= int(l_min_nvfp4)) else "BF16"
    triattn_prec = "FP8" if int(sm_arch) >= 89 else "BF16"
    trunk_prec = f"{trimul_prec_trunk}+{triattn_prec}"
    trunk_tier = "GPU-Res" if trunk_est_peak_gib <= budget_gib else "Host-BandStream"

    # 2. DIFF: Indirect-indexed CuTe D=48 L_table (BF16 when M>=4 & fits, or fits & layer<=L2; else verified INT4)
    diff_rep = "Unique" if use_unique else "Dense"
    l_bf16_gib = float(24 * 16 * unique_pair_elems * 2) / GIB
    l_int4_gib = float(24 * 16 * unique_pair_elems) * 0.5625 / GIB  # 4-bit code + FP16 scale/32 = 4.5 bits/elem
    layer_bf16_mib = float(16 * unique_pair_elems * 2) / MIB
    diff_overhead_gib = 2.0 + 0.5 * (float(n) / 4096.0)
    bf16_fits = (l_bf16_gib + diff_overhead_gib) <= budget_gib
    if bf16_fits and (m > int(l_orb_int4_max_m) or layer_bf16_mib <= float(l2_mib)):
        diff_prec = "BF16_L"
        diff_table_gib = l_bf16_gib
    else:
        diff_prec = "INT4_L"
        diff_table_gib = l_int4_gib
    diff_est_peak_gib = diff_table_gib + diff_overhead_gib
    diff_tier = "GPU-Res" if diff_est_peak_gib <= budget_gib else "Host-BandStream"

    # 3. CONF: 3D coordinates break symmetry completely -> Dense; 1.695x bare-Z empirical cliff scaling
    dense_z_gib = float(n * n * 128 * 2) / GIB
    conf_est_peak_gib = 1.695 * dense_z_gib
    trimul_prec_conf = "NVFP4" if (int(sm_arch) >= 120 and n >= int(l_min_nvfp4)) else "BF16"
    conf_prec = f"{trimul_prec_conf}+{triattn_prec}"
    conf_tier = "GPU-Res" if conf_est_peak_gib <= budget_gib else "Host-BandStream"

    return {
        "TRUNK": PhasePlan(
            rep=trunk_rep,
            prec=trunk_prec,
            tier=trunk_tier,
            est_peak_gib=round(trunk_est_peak_gib, 4),
            table_gib=round(z_table_gib, 4),
        ),
        "DIFF": PhasePlan(
            rep=diff_rep,
            prec=diff_prec,
            tier=diff_tier,
            est_peak_gib=round(diff_est_peak_gib, 4),
            table_gib=round(diff_table_gib, 4),
        ),
        "CONF": PhasePlan(
            rep="Dense",
            prec=conf_prec,
            tier=conf_tier,
            est_peak_gib=round(conf_est_peak_gib, 4),
            table_gib=round(dense_z_gib, 4),
        ),
    }


# ------------------------------------------------------------------ Gate 107 Evaluators (Section 1.3)


def evaluate_a1_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate Gate 107 Check A1 L1/L2 numerical gate and deterministic mode policy selection."""
    row_list = list(rows)
    if not row_list:
        return {
            "pass": False,
            "verdict": "INCOMPLETE",
            "unlock_a2_and_b": False,
            "selected_mode_policy": None,
            "reasons": ["no_rows"],
            "n_cells": 0,
            "margin_origin": "gate107_a1_l1_l2_calibrated_against_bf16_floor",
        }

    reasons: list[str] = []
    epi_vals = [_metric_float(r, "fp32_epilogue_rel_rmse") for r in row_list]
    epi_ok = all(_is_finite(v) and float(v) <= 1e-5 for v in epi_vals)  # type: ignore[arg-type]
    if not epi_ok:
        bad_max = max((float(v) for v in epi_vals if _is_finite(v)), default=float("nan"))
        reasons.append(f"fp32_epilogue_rel_rmse_exceeds_1e-5 (max={bad_max:.6g})")

    af3_rows = [r for r in row_list if str(r.get("model", "")).lower() == "af3"]
    peak_rows = af3_rows if af3_rows else row_list
    peak_vals = [_metric_float(r, "peak_drop_ratio") for r in peak_rows]
    peak_ok = all(_is_finite(v) and float(v) >= 20.0 for v in peak_vals)  # type: ignore[arg-type]
    if not peak_ok:
        min_drop = min((float(v) for v in peak_vals if _is_finite(v)), default=float("nan"))
        reasons.append(f"af3_peak_drop_below_20x (min={min_drop:.3f}x)")

    policy_reports: dict[str, dict[str, Any]] = {}
    for pol in ("all_k", "dc_bf16"):
        pol_reasons: list[str] = []
        ratios: list[float] = []
        cosines: list[float] = []
        worst_rmse_by_case: dict[str, float] = {}
        beats_naive_cnt = 0
        all_finite = True

        for r in row_list:
            bf16_floor = _metric_float(r, "bf16_ref_rel_rmse")
            naive_d = r.get("naive_freq_nvfp4")
            pol_d = r.get(pol)
            if not isinstance(naive_d, Mapping) or not isinstance(pol_d, Mapping):
                all_finite = False
                continue
            p_rmse = _metric_float(pol_d, "rel_rmse")
            p_cos = _metric_float(pol_d, "cos")
            n_rmse = _metric_float(naive_d, "rel_rmse")
            if not (_is_finite(bf16_floor) and _is_finite(p_rmse) and _is_finite(p_cos) and _is_finite(n_rmse)):
                all_finite = False
                continue
            assert bf16_floor is not None and p_rmse is not None and p_cos is not None and n_rmse is not None
            ratios.append(p_rmse / max(bf16_floor, EPS))
            cosines.append(p_cos)
            if p_rmse < n_rmse:
                beats_naive_cnt += 1
            cname = str(r.get("case", "default"))
            worst_rmse_by_case[cname] = max(worst_rmse_by_case.get(cname, 0.0), p_rmse)

        if not all_finite or len(ratios) != len(row_list):
            pol_reasons.append("non_finite_or_missing_metrics")
            med_ratio = float("nan")
            max_ratio = float("nan")
            min_cos = float("nan")
            beats_all_naive = False
        else:
            med_ratio = statistics.median(ratios)
            max_ratio = max(ratios)
            min_cos = min(cosines)
            beats_all_naive = beats_naive_cnt == len(row_list)
            if not beats_all_naive:
                pol_reasons.append(f"beats_naive={beats_naive_cnt}/{len(row_list)}")
            if med_ratio > 3.0:
                pol_reasons.append(f"median_ratio_to_bf16={med_ratio:.3f}>3.0")
            if max_ratio > 4.0:
                pol_reasons.append(f"max_ratio_to_bf16={max_ratio:.3f}>4.0")
            if min_cos < 0.990:
                pol_reasons.append(f"min_cos={min_cos:.6f}<0.990")

        policy_reports[pol] = {
            "pass": not pol_reasons,
            "reasons": pol_reasons,
            "beats_naive_cells": f"{beats_naive_cnt}/{len(row_list)}",
            "median_ratio_to_bf16": round(med_ratio, 4) if _is_finite(med_ratio) else None,
            "max_ratio_to_bf16": round(max_ratio, 4) if _is_finite(max_ratio) else None,
            "min_cos": round(min_cos, 6) if _is_finite(min_cos) else None,
            "worst_rmse_by_case": {k: round(v, 6) for k, v in sorted(worst_rmse_by_case.items())},
        }

    all_k_pass = bool(policy_reports["all_k"]["pass"])
    dc_bf16_pass = bool(policy_reports["dc_bf16"]["pass"])
    if not (all_k_pass or dc_bf16_pass):
        reasons.append("both_all_k_and_dc_bf16_failed")

    overall_pass = bool(epi_ok and peak_ok and (all_k_pass or dc_bf16_pass))
    selected_mode_policy: str | None = None
    selection_note = "hard_stop_check_a1_failed"
    if overall_pass:
        if all_k_pass and dc_bf16_pass:
            w_all = policy_reports["all_k"]["worst_rmse_by_case"]
            w_dc = policy_reports["dc_bf16"]["worst_rmse_by_case"]
            within_115 = all(
                w_all[c] <= 1.15 * max(w_dc[c], EPS) for c in set(w_all) | set(w_dc)
            )
            if within_115:
                selected_mode_policy = "all_k"
                selection_note = "all_k_within_1.15x_dc_bf16_across_cases_carry_all_k_on_M2_and_dc_bf16_on_M_ge_4"
            else:
                selected_mode_policy = "dc_bf16"
                selection_note = "all_k_exceeded_1.15x_dc_bf16_worst_case_locked_dc_bf16"
        elif dc_bf16_pass:
            selected_mode_policy = "dc_bf16"
            selection_note = "dc_bf16_only_passing_policy"
        else:
            selected_mode_policy = "all_k"
            selection_note = "all_k_only_passing_policy"

    return {
        "pass": overall_pass,
        "verdict": "PASS" if overall_pass else "STOP_FAIL",
        "unlock_a2_and_b": overall_pass,
        "selected_mode_policy": selected_mode_policy,
        "selection_note": selection_note,
        "n_cells": len(row_list),
        "fp32_epilogue_ok": epi_ok,
        "af3_peak_drop_ok": peak_ok,
        "policies": policy_reports,
        "reasons": reasons,
        "margin_origin": "gate107_a1_l1_l2_calibrated_against_bf16_floor",
    }


def _extract_model_metrics_map(summary: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Accept either ``{model: metrics}`` or a summary doc containing ``per_model`` / ``per_model_medians``."""
    if isinstance(summary.get("per_model_medians"), Mapping):
        return {str(k): v for k, v in summary["per_model_medians"].items() if isinstance(v, Mapping)}
    if isinstance(summary.get("per_model"), Mapping):
        return {str(k): v for k, v in summary["per_model"].items() if isinstance(v, Mapping)}
    return {str(k): v for k, v in summary.items() if isinstance(v, Mapping)}


def _resolve_dtm_dlddt(m: Mapping[str, Any]) -> tuple[float | None, float | None]:
    dtm = _metric_float(m, "dTM", "delta_tm")
    if dtm is None:
        tm = _metric_float(m, "tm", "tm_score")
        ctm = _metric_float(m, "ctrl_tm", "ctrl_tm_score")
        dtm = (tm - ctm) if (_is_finite(tm) and _is_finite(ctm)) else None
    dlddt = _metric_float(m, "dlDDT", "delta_lddt")
    if dlddt is None:
        ld = _metric_float(m, "lddt")
        cld = _metric_float(m, "ctrl_lddt")
        dlddt = (ld - cld) if (_is_finite(ld) and _is_finite(cld)) else None
    return dtm, dlddt


def evaluate_a2_fast_fail(
    summary: Mapping[str, Any],
    *,
    required_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate Gate 107 Section 1.3 Stage-1 hard fast-fail rule on ``4k_10fd`` ``seed = 1``.

    Triggers auto-stop and cancels ``8k_8vb4`` jobs ``J2b`` / ``J2bs`` if any model hits:
      - non-finite coordinates or ``geometry_status != "ok"``,
      - ``dTM < -0.030``,
      - ``dlDDT < -0.025``,
      - ``AF3 bonds > 2`` or ``Boltz-2 bonds > 45``,
      - ``clashes > 1.50 * ctrl_clashes + 20``.
    """
    per_model_in = _extract_model_metrics_map(summary)
    models = list(required_models) if required_models is not None else (list(per_model_in.keys()) or list(SUPPORTED_MODELS))
    per_model_out: dict[str, dict[str, Any]] = {}
    all_reasons: list[str] = []

    for model in models:
        m = per_model_in.get(model)
        reasons: list[str] = []
        if not isinstance(m, Mapping):
            reasons.append("missing_model")
        else:
            if m.get("coords_finite") is not True:
                reasons.append(f"coords_finite={m.get('coords_finite')!r}")
            gstat = m.get("geometry_status")
            if str(gstat) != "ok":
                reasons.append(f"geometry_status={gstat!r}")
            dtm, dlddt = _resolve_dtm_dlddt(m)
            bonds = _metric_float(m, "bonds", "bond_outliers", "bond_outliers_top")
            clashes = _metric_float(m, "clashes", "clash_count", "clashes_top")
            ctrl_clashes = _metric_float(m, "ctrl_clashes", "ctrl_clash_count", "ctrl_clashes_top")

            if not _is_finite(dtm):
                reasons.append("non_finite_dTM")
            elif dtm < -0.030:
                reasons.append(f"dTM={dtm:.4f}<-0.030")
            if not _is_finite(dlddt):
                reasons.append("non_finite_dlDDT")
            elif dlddt < -0.025:
                reasons.append(f"dlDDT={dlddt:.4f}<-0.025")
            bond_cap = 2.0 if model == "af3" else 45.0
            if not _is_finite(bonds):
                reasons.append("non_finite_bonds")
            elif bonds > bond_cap:
                reasons.append(f"{model}_bonds={bonds:.1f}>{bond_cap:.0f}")
            if not _is_finite(clashes) or not _is_finite(ctrl_clashes):
                reasons.append("non_finite_clashes")
            elif clashes > 1.50 * ctrl_clashes + 20.0:
                reasons.append(f"clashes={clashes:.1f}>1.50*{ctrl_clashes:.1f}+20")

        per_model_out[model] = {"fast_fail": bool(reasons), "reasons": reasons}
        all_reasons.extend(f"{model}:{r}" for r in reasons)

    triggered = bool(all_reasons)
    return {
        "fast_fail": triggered,
        "cancel_8k": triggered,
        "per_model": per_model_out,
        "reasons": all_reasons,
        "margin_origin": "gate_chosen_screening_margin_single_seed",
    }


def evaluate_a2_verdict(
    summary: Mapping[str, Any],
    case: str,
    *,
    required_models: Sequence[str] = SUPPORTED_MODELS,
) -> dict[str, Any]:
    """Evaluate Gate 107 Section 1.3 Check A2 verdict for ``4k_10fd`` or ``8k_8vb4``."""
    per_model_in = _extract_model_metrics_map(summary)
    models = list(required_models)

    if case == "4k_10fd":
        ff = evaluate_a2_fast_fail(per_model_in, required_models=models)
        per_model_out: dict[str, dict[str, Any]] = {}
        all_pass_reasons: list[str] = []

        for model in models:
            m = per_model_in.get(model)
            m_reasons: list[str] = []
            if not isinstance(m, Mapping):
                m_reasons.append("missing_model")
            else:
                if m.get("coords_finite") is not True:
                    m_reasons.append(f"coords_finite={m.get('coords_finite')!r}")
                gstat = m.get("geometry_status")
                if str(gstat) != "ok":
                    m_reasons.append(f"geometry_status={gstat!r}")
                dtm, dlddt = _resolve_dtm_dlddt(m)
                bonds = _metric_float(m, "bonds", "bond_outliers", "bond_outliers_top")
                angles = _metric_float(m, "angles", "angle_outliers", "angle_outliers_top")
                ctrl_angles = _metric_float(m, "ctrl_angles", "ctrl_angle_outliers", "ctrl_angle_outliers_top")
                clashes = _metric_float(m, "clashes", "clash_count", "clashes_top")
                ctrl_clashes = _metric_float(m, "ctrl_clashes", "ctrl_clash_count", "ctrl_clashes_top")

                if not _is_finite(dtm) or dtm < -0.015:
                    m_reasons.append(f"dTM={dtm}<-0.015")
                if not _is_finite(dlddt) or dlddt < -0.015:
                    m_reasons.append(f"dlDDT={dlddt}<-0.015")
                bond_cap = 1.0 if model == "af3" else 32.0
                if not _is_finite(bonds) or bonds > bond_cap:
                    m_reasons.append(f"bonds={bonds}>{bond_cap:.0f}")
                if not _is_finite(angles) or not _is_finite(ctrl_angles) or angles > ctrl_angles + 10.0:
                    m_reasons.append(f"angles={angles}>ctrl({ctrl_angles})+10")
                if not _is_finite(clashes) or not _is_finite(ctrl_clashes) or clashes > 1.25 * ctrl_clashes + 10.0:
                    m_reasons.append(f"clashes={clashes}>1.25*ctrl({ctrl_clashes})+10")

            m_ff = bool(ff["per_model"][model]["fast_fail"])
            m_pass = (not m_reasons) and (not m_ff)
            m_verdict = "PASS" if m_pass else ("FAST_FAIL" if m_ff else "UNRESOLVED")
            per_model_out[model] = {
                "pass": m_pass,
                "verdict": m_verdict,
                "fast_fail": m_ff,
                "reasons": m_reasons,
                "fast_fail_reasons": ff["per_model"][model]["reasons"],
            }
            all_pass_reasons.extend(f"{model}:{r}" for r in m_reasons)

        if ff["fast_fail"]:
            verdict = "FAST_FAIL"
        elif not all_pass_reasons:
            verdict = "PASS"
        else:
            verdict = "UNRESOLVED"

        return {
            "case": case,
            "pass": verdict == "PASS",
            "verdict": verdict,
            "fast_fail": ff["fast_fail"],
            "cancel_8k": ff["cancel_8k"],
            "per_model": per_model_out,
            "reasons": all_pass_reasons,
            "margin_origin": "gate_chosen_screening_margin_single_seed",
        }

    if case == "8k_8vb4":
        per_model_out = {}
        all_reasons: list[str] = []
        any_hard_fail = False

        for model in models:
            m = per_model_in.get(model)
            band = EIGHT_K_CONTROL_BANDS[model]
            m_reasons: list[str] = []
            hard_reasons: list[str] = []
            if not isinstance(m, Mapping):
                m_reasons.append("missing_model")
                hard_reasons.append("missing_model")
            else:
                if m.get("coords_finite") is not True:
                    m_reasons.append(f"coords_finite={m.get('coords_finite')!r}")
                    hard_reasons.append(f"coords_finite={m.get('coords_finite')!r}")
                gstat = m.get("geometry_status")
                if str(gstat) != "ok":
                    m_reasons.append(f"geometry_status={gstat!r}")
                    hard_reasons.append(f"geometry_status={gstat!r}")

                tm = _metric_float(m, "tm", "tm_score")
                lddt = _metric_float(m, "lddt")
                bonds = _metric_float(m, "bonds", "bond_outliers", "bond_outliers_top")
                clashes = _metric_float(m, "clashes", "clash_count", "clashes_top")

                if not _is_finite(tm):
                    m_reasons.append("non_finite_tm")
                    hard_reasons.append("non_finite_tm")
                else:
                    assert tm is not None
                    if model == "af3":
                        tm_lo, tm_hi = band["tm_band"]
                        tm_ok = (tm_lo <= tm <= tm_hi) or (tm >= band["tm_h100_screen_floor"])
                    else:
                        tm_lo, tm_hi = band["tm_band"]
                        tm_ok = (tm_lo <= tm <= tm_hi) or (tm >= band["tm_screen_floor"])
                    if not tm_ok:
                        m_reasons.append(f"tm={tm:.4f}_outside_band")
                    if tm < band["tm_hard_fail"]:
                        hard_reasons.append(f"tm={tm:.4f}<{band['tm_hard_fail']:.3f}")

                if not _is_finite(lddt):
                    m_reasons.append("non_finite_lddt")
                    hard_reasons.append("non_finite_lddt")
                else:
                    assert lddt is not None
                    ld_lo, _ld_hi = band["lddt_band"]
                    if lddt < ld_lo:
                        m_reasons.append(f"lddt={lddt:.4f}<{ld_lo:.4f}")
                    if lddt < ld_lo - 0.025:
                        hard_reasons.append(f"lddt={lddt:.4f}<{ld_lo - 0.025:.4f}")

                if not _is_finite(bonds):
                    m_reasons.append("non_finite_bonds")
                    hard_reasons.append("non_finite_bonds")
                else:
                    assert bonds is not None
                    if bonds > band["bonds_max"]:
                        m_reasons.append(f"bonds={bonds:.1f}>{band['bonds_max']:.0f}")
                    if bonds > band["bonds_hard_fail"]:
                        hard_reasons.append(f"bonds={bonds:.1f}>{band['bonds_hard_fail']:.0f}")

                if not _is_finite(clashes):
                    m_reasons.append("non_finite_clashes")
                    hard_reasons.append("non_finite_clashes")
                else:
                    assert clashes is not None
                    if clashes > band["clashes_max"]:
                        m_reasons.append(f"clashes={clashes:.1f}>{band['clashes_max']:.0f}")
                    if clashes > band["clashes_hard_fail"]:
                        hard_reasons.append(f"clashes={clashes:.1f}>{band['clashes_hard_fail']:.1f}")

            m_pass = (not m_reasons) and (not hard_reasons)
            m_hard = bool(hard_reasons)
            any_hard_fail = any_hard_fail or m_hard
            m_verdict = "PASS" if m_pass else ("FAIL" if m_hard else "UNRESOLVED")
            per_model_out[model] = {
                "pass": m_pass,
                "verdict": m_verdict,
                "reasons": m_reasons,
                "hard_fail_reasons": hard_reasons,
                "control_band": band,
            }
            all_reasons.extend(f"{model}:{r}" for r in m_reasons)

        verdict = "PASS" if not all_reasons else ("FAIL" if any_hard_fail else "UNRESOLVED")
        return {
            "case": case,
            "pass": verdict == "PASS",
            "verdict": verdict,
            "fast_fail": any_hard_fail,
            "cancel_8k": False,
            "per_model": per_model_out,
            "reasons": all_reasons,
            "margin_origin": "measured_5seed_pro6000_control_band_and_h100_45311",
        }

    raise ValueError(f"unsupported Check A2 case {case!r}; expected '4k_10fd' or '8k_8vb4'")


def resolve_trimul_mode_policy(
    requested_policy: str,
    m_copies: int,
    *,
    a1_summary_path: Path | None = None,
) -> str:
    """Resolve effective Pre-Butterfly ``TriMul`` mode policy for ``m_copies`` honoring Check A1 + ``M >= 4`` lock."""
    if requested_policy not in VALID_MODE_POLICIES:
        raise ValueError(f"unsupported --mode-policy {requested_policy!r}; expected one of {VALID_MODE_POLICIES}")
    if requested_policy == "auto":
        if a1_summary_path is not None:
            summary_p = Path(a1_summary_path)
            if not summary_p.is_file():
                raise FileNotFoundError(f"Gate 107 Check A1 summary not found: {a1_summary_path}")
            doc = json.loads(summary_p.read_text(encoding="utf-8"))
            sel = doc.get("selected_mode_policy")
            if sel is None and isinstance(doc.get("verdict"), Mapping):
                sel = doc["verdict"].get("selected_mode_policy")
            if sel not in ("all_k", "dc_bf16"):
                raise RuntimeError(
                    f"Check A1 summary {a1_summary_path} did not select a passing mode policy (got {sel!r}); "
                    "refusing to unlock Check A2"
                )
            base_policy = str(sel)
        else:
            base_policy = "dc_bf16"
    else:
        if a1_summary_path is not None and not Path(a1_summary_path).is_file():
            raise FileNotFoundError(f"Gate 107 Check A1 summary not found: {a1_summary_path}")
        base_policy = requested_policy

    # Gate 107 Table 2.2 / Section 1.3: lock dc_bf16 on M >= 4 to protect DC energy and A_m + B_1 coupling.
    if int(m_copies) >= 4:
        return "dc_bf16"
    return base_policy


# ------------------------------------------------------------------ Stage: l2_probe (Check A1)


@torch.no_grad()
def _stage3_trimul_delta(
    w: TriangleMultiplicationWeights,
    raw_out: torch.Tensor,  # [M, L, L, C] FP32
    x_ln: torch.Tensor,  # [M, L, L, C]
    *,
    fast_variance: bool,
) -> torch.Tensor:
    """Compute exact Stage-3 ``TriMul`` delta ``output(LN(raw_out)) * sigmoid(gate(x_ln))`` in FP32."""
    dev = raw_out.device
    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    normed = layer_norm(raw_out, cs, co, fast_variance=fast_variance).float()
    out_proj = linear(normed, w.w_output.to(device=dev, dtype=torch.float32))
    out_gate = torch.sigmoid(linear(x_ln.float(), w.w_gating.to(device=dev, dtype=torch.float32)))
    return out_proj * out_gate


@torch.no_grad()
def _eval_trimul_l2_variant(
    w: TriangleMultiplicationWeights,
    a_all: torch.Tensor,
    b_all: torch.Tensor,
    x_ln: torch.Tensor,
    raw_fp32_ref: torch.Tensor,
    delta_ref: torch.Tensor,
    *,
    variant_name: str,
    outgoing: bool,
    fast_variance: bool,
    band_w: int,
    chunk: int,
    ref_raw_norm: float,
    ref_delta_norm: float,
    use_unmodified_bf16: bool = False,
) -> dict[str, Any]:
    """Evaluate one Check A1 ``TriMul`` variant against exact FP32 raw and Stage-3 delta references."""
    c, m, unit_len, _ = (int(s) for s in a_all.shape)
    dev = a_all.device
    raw_cand = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    sub_sum = zf_sum = p4_sum = 0.0
    n_chunks = 0
    for c0 in range(0, c, chunk):
        c1 = min(c0 + chunk, c)
        ac_b = a_all[c0:c1]
        bc_b = b_all[c0:c1]
        if use_unmodified_bf16:
            o_c = gate103._contract_orbit_chunk_real(
                ac_b, bc_b, outgoing=outgoing, gemm_dt=torch.bfloat16, out_dt=torch.float32,
            )
        else:
            st_c: dict[str, Any] = {}
            o_c = pre_butterfly_covalent_split_trimul(
                ac_b,
                bc_b,
                outgoing=outgoing,
                mode=variant_name,
                band_w=band_w,
                gemm_dtype=torch.bfloat16,
                out_dtype=torch.float32,
                stats_out=st_c,
            )
            if st_c:
                sub_sum += float(st_c.get("subnormal_block_frac", 0.0))
                zf_sum += float(st_c.get("zero_flush_block_frac", 0.0))
                p4_sum += float(st_c.get("picked_4_frac", 0.0))
                n_chunks += 1
        raw_cand[:, :, :, c0:c1] = o_c.permute(1, 2, 3, 0)
        del o_c
    delta_cand = _stage3_trimul_delta(w, raw_cand, x_ln, fast_variance=fast_variance)
    raw_rel = float((raw_cand - raw_fp32_ref).norm().item()) / ref_raw_norm
    delta_rel = float((delta_cand - delta_ref).norm().item()) / ref_delta_norm
    cos_val = float(F.cosine_similarity(delta_cand.reshape(-1), delta_ref.reshape(-1), dim=0).item())
    del raw_cand, delta_cand
    out_m: dict[str, Any] = {
        "rel_rmse": round(delta_rel, 6),
        "raw_rel_rmse": round(raw_rel, 6),
        "cos": round(cos_val, 6),
    }
    if n_chunks > 0:
        out_m["subnormal_block_frac"] = round(sub_sum / n_chunks, 6)
        out_m["zero_flush_block_frac"] = round(zf_sum / n_chunks, 6)
        out_m["picked_4_frac"] = round(p4_sum / n_chunks, 6)
    return out_m


@torch.no_grad()
def probe_trimul_cell_l2(
    w: TriangleMultiplicationWeights,
    z_orb: torch.Tensor,  # [M, L, L, C]
    *,
    outgoing: bool,
    fast_variance: bool,
    band_w: int = DEFAULT_BAND_W,
    channel_chunk: int = DEFAULT_CHANNEL_CHUNK,
    model_name: str,
    case_name: str,
    pass_idx: int,
    block_idx: int,
) -> dict[str, Any]:
    """Measure Check A1 L1/L2 metrics on one real ``Z_orb [M, L, L, C]`` ``TriMul`` block/direction."""
    m, unit_len, _, c = (int(s) for s in z_orb.shape)
    dev = z_orb.device
    chunk = max(1, int(channel_chunk))

    x_ln = layer_norm(
        z_orb.float(),
        w.ln_scale.to(device=dev, dtype=torch.float32),
        w.ln_offset.to(device=dev, dtype=torch.float32),
        fast_variance=fast_variance,
    )
    w_ga = w.w_gate[:, 0::2].to(device=dev, dtype=torch.float32).contiguous()
    w_pa = w.w_projection[:, 0::2].to(device=dev, dtype=torch.float32).contiguous()
    w_gb = w.w_gate[:, 1::2].to(device=dev, dtype=torch.float32).contiguous()
    w_pb = w.w_projection[:, 1::2].to(device=dev, dtype=torch.float32).contiguous()

    # Compute Stage-1 operands once (BF16 storage matches runtime footprint; FP32 used per chunk for ref).
    a_all = torch.empty((c, m, unit_len, unit_len), device=dev, dtype=torch.bfloat16)
    b_all = torch.empty((c, m, unit_len, unit_len), device=dev, dtype=torch.bfloat16)
    raw_fp32_ref = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    raw_fp32_epi = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)

    raw_peak_max = 0.0
    bulk_peak_max = 0.0
    coupled_min_drop = float("inf")
    band_min_drop = float("inf")

    for c0 in range(0, c, chunk):
        c1 = min(c0 + chunk, c)
        a_f = torch.sigmoid(linear(x_ln, w_ga[:, c0:c1])) * linear(x_ln, w_pa[:, c0:c1])
        b_f = torch.sigmoid(linear(x_ln, w_gb[:, c0:c1])) * linear(x_ln, w_pb[:, c0:c1])
        ac = a_f.permute(3, 0, 1, 2).contiguous()
        bc = b_f.permute(3, 0, 1, 2).contiguous()
        del a_f, b_f

        a_all[c0:c1].copy_(ac.to(torch.bfloat16))
        b_all[c0:c1].copy_(bc.to(torch.bfloat16))

        pk_a = measure_mode_peak_collapse(ac, band_w=band_w)
        pk_b = measure_mode_peak_collapse(bc, band_w=band_w)
        raw_peak_max = max(raw_peak_max, pk_a["raw_peak_max"], pk_b["raw_peak_max"])
        bulk_peak_max = max(bulk_peak_max, pk_a["bulk_peak_max"], pk_b["bulk_peak_max"])
        coupled_min_drop = min(coupled_min_drop, pk_a["coupled_modes_min_drop"], pk_b["coupled_modes_min_drop"])
        band_min_drop = min(band_min_drop, pk_a["freq_band_min_drop"], pk_b["freq_band_min_drop"])

        # Exact unmodified gate103 FP32 reference vs Pre-Butterfly FP32 spatial epilogue identity.
        o_ref_c = gate103._contract_orbit_chunk_real(
            ac, bc, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32,
        )
        o_epi_c = pre_butterfly_covalent_split_trimul(
            ac, bc, outgoing=outgoing, mode="fp32_ref", band_w=band_w, out_dtype=torch.float32,
        )
        raw_fp32_ref[:, :, :, c0:c1] = o_ref_c.permute(1, 2, 3, 0)
        raw_fp32_epi[:, :, :, c0:c1] = o_epi_c.permute(1, 2, 3, 0)
        del ac, bc, o_ref_c, o_epi_c

    delta_ref = _stage3_trimul_delta(w, raw_fp32_ref, x_ln, fast_variance=fast_variance)
    delta_epi = _stage3_trimul_delta(w, raw_fp32_epi, x_ln, fast_variance=fast_variance)
    ref_raw_norm = max(float(raw_fp32_ref.norm().item()), EPS)
    ref_delta_norm = max(float(delta_ref.norm().item()), EPS)
    fp32_epilogue_raw_rel = float((raw_fp32_epi - raw_fp32_ref).norm().item()) / ref_raw_norm
    fp32_epilogue_delta_rel = float((delta_epi - delta_ref).norm().item()) / ref_delta_norm
    del raw_fp32_epi, delta_epi

    eval_kw = {
        "outgoing": outgoing,
        "fast_variance": fast_variance,
        "band_w": band_w,
        "chunk": chunk,
        "ref_raw_norm": ref_raw_norm,
        "ref_delta_norm": ref_delta_norm,
    }
    bf16_ref_m = _eval_trimul_l2_variant(
        w, a_all, b_all, x_ln, raw_fp32_ref, delta_ref, variant_name="bf16_ref", use_unmodified_bf16=True, **eval_kw,
    )
    bf16_epi_m = _eval_trimul_l2_variant(
        w, a_all, b_all, x_ln, raw_fp32_ref, delta_ref, variant_name="bf16_ref", use_unmodified_bf16=False, **eval_kw,
    )
    naive_m = _eval_trimul_l2_variant(
        w, a_all, b_all, x_ln, raw_fp32_ref, delta_ref, variant_name="naive_freq_nvfp4", **eval_kw,
    )
    all_k_m = _eval_trimul_l2_variant(
        w, a_all, b_all, x_ln, raw_fp32_ref, delta_ref, variant_name="all_k", **eval_kw,
    )
    dc_bf16_m = _eval_trimul_l2_variant(
        w, a_all, b_all, x_ln, raw_fp32_ref, delta_ref, variant_name="dc_bf16", **eval_kw,
    )

    del a_all, b_all, raw_fp32_ref, delta_ref, x_ln
    bf16_floor = max(float(bf16_ref_m["rel_rmse"]), EPS)
    return {
        "model": model_name,
        "case": case_name,
        "m_copies": m,
        "unit_len": unit_len,
        "pass_idx": int(pass_idx),
        "block_idx": int(block_idx),
        "direction": "outgoing" if outgoing else "incoming",
        "band_w": int(band_w),
        "fp32_epilogue_rel_rmse": round(max(fp32_epilogue_raw_rel, fp32_epilogue_delta_rel), 9),
        "fp32_epilogue_raw_rel_rmse": round(fp32_epilogue_raw_rel, 9),
        "fp32_epilogue_delta_rel_rmse": round(fp32_epilogue_delta_rel, 9),
        "bf16_ref_rel_rmse": bf16_ref_m["rel_rmse"],
        "bf16_ref": bf16_ref_m,
        "bf16_epilogue": bf16_epi_m,
        "bf16_epilogue_vs_floor_x": round(bf16_epi_m["rel_rmse"] / bf16_floor, 4),
        "peak_drop_ratio": round(raw_peak_max / max(bulk_peak_max, EPS), 4),
        "raw_peak_max": round(raw_peak_max, 6),
        "bulk_peak_max": round(bulk_peak_max, 6),
        "coupled_modes_min_drop": round(coupled_min_drop, 4) if math.isfinite(coupled_min_drop) else 1.0,
        "freq_band_min_drop": round(band_min_drop, 4) if math.isfinite(band_min_drop) else 1.0,
        "naive_freq_nvfp4": naive_m,
        "all_k": all_k_m,
        "dc_bf16": dc_bf16_m,
        "all_k_vs_bf16_x": round(all_k_m["rel_rmse"] / bf16_floor, 4),
        "dc_bf16_vs_bf16_x": round(dc_bf16_m["rel_rmse"] / bf16_floor, 4),
        "naive_vs_all_k_x": round(naive_m["rel_rmse"] / max(all_k_m["rel_rmse"], EPS), 4),
        "naive_vs_dc_bf16_x": round(naive_m["rel_rmse"] / max(dc_bf16_m["rel_rmse"], EPS), 4),
    }


def run_stage_l2_probe(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    seeds: Sequence[int] = (1,),
) -> dict[str, Any]:
    """Run Check A1 L1/L2 Pre-Butterfly probe on real ``Z_orb`` activations across ``models`` and ``cases``."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage l2_probe")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    probe_seed = int(seeds[0]) if seeds else 1
    all_rows: list[dict[str, Any]] = []
    recycles_used: dict[str, int] = {}
    t_start = time.perf_counter()

    for model_name in models:
        probed_blocks = set(CHECK_A1_BLOCKS[model_name])
        # Default recycles = 1 (pass 0 + pass 1 recycled) keeps J1 inside its 20 min wall budget unless overridden.
        eff_recycles = 1 if args.recycles is None else int(args.recycles)
        recycles_used[model_name] = eff_recycles
        last_pass = max(0, eff_recycles)

        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        ns = argparse.Namespace(
            model=model_name,
            weights=args.weights,
            backend=args.backend,
            seed=probe_seed,
            band_rows=int(args.band_rows),
            trimul_band=int(args.trimul_band),
        )
        params, config = e2e_driver._load_model_params(ns, device, wpath)

        for case_spec in cases:
            bpath = case_spec.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                raise FileNotFoundError(f"missing {model_name} batch for {case_spec.name}: {bpath}")
            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
            layout = gate104.build_orbit_layout_from_batch(
                model_name, batch, device=device, use_cyclic_relsym=True,
            )
            if layout is None:
                raise ValueError(f"case {case_spec.name} has M_gcd < 2; Check A1 requires symmetric M >= 2")

            pass_state = {"pass_idx": -1}

            @torch.no_grad()
            def _probed_pf_stack(
                blocks: Sequence[PairformerBlockWeights],
                z_orb: torch.Tensor,
                s_orb: torch.Tensor | None,
                *,
                policy: Any,
                conventions: TrunkConventions,
                bmm_dtype: torch.dtype | None = None,
                channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                pass_state["pass_idx"] += 1
                pi = int(pass_state["pass_idx"])
                m_c, unit_l, _, c_dim = (int(s) for s in z_orb.shape)
                z_orb = z_orb.to(dtype=policy.dtype).contiguous()
                if s_orb is not None:
                    s_orb = s_orb.to(dtype=policy.single_track_dtype).contiguous().clone()

                fv = bool(conventions.triangle_multiplication_fast_variance)
                for bi, bw in enumerate(blocks):
                    do_probe = (pi in (0, last_pass)) and (bi in probed_blocks)
                    if do_probe:
                        row_out = probe_trimul_cell_l2(
                            bw.pair.triangle_multiplication_outgoing,
                            z_orb,
                            outgoing=True,
                            fast_variance=fv,
                            band_w=int(args.band_w),
                            channel_chunk=int(args.channel_chunk),
                            model_name=model_name,
                            case_name=case_spec.name,
                            pass_idx=pi,
                            block_idx=bi,
                        )
                        all_rows.append(row_out)
                        print(
                            f"[gate107-a1] {model_name}/{case_spec.name} p={pi} b={bi} out "
                            f"peak_drop={row_out['peak_drop_ratio']:.1f}x epi={row_out['fp32_epilogue_rel_rmse']:.2e} "
                            f"naive={row_out['naive_freq_nvfp4']['rel_rmse']:.4f} "
                            f"all_k={row_out['all_k']['rel_rmse']:.4f} dc_bf16={row_out['dc_bf16']['rel_rmse']:.4f}",
                            flush=True,
                        )
                    gate103.orbit_trimul_fft_fast(
                        bw.pair.triangle_multiplication_outgoing,
                        z_orb,
                        outgoing=True,
                        fast_variance=fv,
                        bmm_dtype=bmm_dtype,
                        channel_chunk=channel_chunk,
                        backend=policy.backend,
                    )
                    if do_probe:
                        row_in = probe_trimul_cell_l2(
                            bw.pair.triangle_multiplication_incoming,
                            z_orb,
                            outgoing=False,
                            fast_variance=fv,
                            band_w=int(args.band_w),
                            channel_chunk=int(args.channel_chunk),
                            model_name=model_name,
                            case_name=case_spec.name,
                            pass_idx=pi,
                            block_idx=bi,
                        )
                        all_rows.append(row_in)
                        print(
                            f"[gate107-a1] {model_name}/{case_spec.name} p={pi} b={bi} in  "
                            f"peak_drop={row_in['peak_drop_ratio']:.1f}x epi={row_in['fp32_epilogue_rel_rmse']:.2e} "
                            f"naive={row_in['naive_freq_nvfp4']['rel_rmse']:.4f} "
                            f"all_k={row_in['all_k']['rel_rmse']:.4f} dc_bf16={row_in['dc_bf16']['rel_rmse']:.4f}",
                            flush=True,
                        )
                    gate103.orbit_trimul_fft_fast(
                        bw.pair.triangle_multiplication_incoming,
                        z_orb,
                        outgoing=False,
                        fast_variance=fv,
                        bmm_dtype=bmm_dtype,
                        channel_chunk=channel_chunk,
                        backend=policy.backend,
                    )
                    gate102.orbit_triattn(
                        bw.pair.triangle_attention_starting,
                        z_orb,
                        transpose=False,
                        policy=policy,
                        conventions=conventions,
                    )
                    gate102.orbit_triattn(
                        bw.pair.triangle_attention_ending,
                        z_orb,
                        transpose=True,
                        policy=policy,
                        conventions=conventions,
                    )
                    trunk_gpu.transition(
                        bw.pair.pair_transition, z_orb.reshape(m_c * unit_l, unit_l, c_dim), policy, conventions,
                    )
                    if s_orb is not None:
                        gate102.orbit_single_attention_and_transition(
                            bw, z_orb, s_orb, policy=policy, conventions=conventions,
                        )
                if pi >= last_pass:
                    raise _StopAfterTrunk()
                return z_orb, s_orb

            pol = FastPolicy(
                backend=args.backend,
                dtype=torch.bfloat16,
                single_dtype=torch.float32 if model_name == "boltz2" else None,
                band_rows=int(args.band_rows),
                trimul_band_rows=int(args.trimul_band),
            )
            tracker = e2e_driver._PhaseTracker(device)
            tracker.start_run()
            try:
                with (
                    gate105.patch_gate105_whole_trunk_runtime(
                        model_name,
                        layout=layout,
                        l_orb_dtype=torch.bfloat16,
                        use_cyclic_relsym=(layout.m >= 3),
                        policy=pol,
                        channel_chunk=int(args.channel_chunk),
                        l_orb_backend=args.backend,
                    ),
                    _patched_attrs([(gate103, "orbit_pairformer_stack_fast", _probed_pf_stack)]),
                ):
                    gate105._run_gate105_fold_forward(
                        model_name,
                        "stage2_whole_trunk_cyclic",
                        params,
                        config,
                        batch,
                        ns,
                        tokens_actual=int(tokens_actual),
                        recycles=eff_recycles,
                        steps=1,
                        samples=1,
                        tracker=tracker,
                        af3_l_orb_dtype=torch.bfloat16,
                    )
            except _StopAfterTrunk:
                pass
            del batch
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del params, config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    verdict = evaluate_a1_gate(all_rows)
    pass0_rows = [r for r in all_rows if r["pass_idx"] == 0]
    last_rows = [r for r in all_rows if r["pass_idx"] > 0] or pass0_rows
    summary: dict[str, Any] = {
        "gate": "gate107_a1_l2_probe",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "allocator": allocator_in_effect(),
        "models": list(models),
        "cases": [c.name for c in cases],
        "seed": probe_seed,
        "band_w": int(args.band_w),
        "recycles_used": recycles_used,
        "wall_s": round(time.perf_counter() - t_start, 3),
        "selected_mode_policy": verdict["selected_mode_policy"],
        "verdict": verdict,
        "verdict_pass0": evaluate_a1_gate(pass0_rows) if pass0_rows else None,
        "verdict_last_pass": evaluate_a1_gate(last_rows) if last_rows else None,
        "rows": all_rows,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate107_a1_l2_summary.json", summary)
    return summary


# ------------------------------------------------------------------ Stage: l3_fold (Check A2 Runtime Patcher & Worker)


@contextlib.contextmanager
def patch_gate107_virtualpair_runtime(
    model_name: str,
    *,
    layout: gate104.OrbitLayout,
    mode_policy: str,
    band_w: int = DEFAULT_BAND_W,
    l_orb_int4_max_m: int = DEFAULT_L_ORB_INT4_MAX_M,
    policy: FastPolicy | None = None,
    channel_chunk: int = DEFAULT_CHANNEL_CHUNK,
    l_orb_backend: str | None = None,
    stream_confidence_threshold: int = gate105.STREAM_CONFIDENCE_TOKEN_THRESHOLD,
):
    """Patch Gate 105 whole-trunk ``BF16 Z_orb`` with Pre-Butterfly ``NVFP4 TriMul``, Row-``0 FP8 TriAttn``, and ``INT4 L_orb``."""
    eff_mode = resolve_trimul_mode_policy(mode_policy, layout.m)
    use_cyclic = layout.m >= 3
    hooks: dict[str, Any] = {
        "mode_policy": eff_mode,
        "band_w": int(band_w),
        "m_copies": int(layout.m),
        "k_orb": int(layout.k_orb),
        "l_orb_int4_max_m": int(l_orb_int4_max_m),
        "l_orb_int4_applied": False,
        "l_orb_int4_calls": 0,
        "l_orb_bf16_calls": 0,
        "trimul_calls": 0,
        "triattn_calls": 0,
        "pf_passes_run": 0,
        "pf_blocks_run": 0,
    }

    @torch.no_grad()
    def _vp_pairformer_stack(
        blocks: Sequence[PairformerBlockWeights],
        z_orb: torch.Tensor,
        s_orb: torch.Tensor | None,
        *,
        policy: Any,
        conventions: TrunkConventions,
        bmm_dtype: torch.dtype | None = None,
        channel_chunk: int = DEFAULT_CHANNEL_CHUNK,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        m_c, unit_l, _, c_dim = (int(s) for s in z_orb.shape)
        z_orb = z_orb.to(dtype=policy.dtype).contiguous()
        if s_orb is not None:
            s_orb = s_orb.to(dtype=policy.single_track_dtype).contiguous().clone()

        fv = bool(conventions.triangle_multiplication_fast_variance)
        for bw in blocks:
            orbit_trimul_pre_butterfly(
                bw.pair.triangle_multiplication_outgoing,
                z_orb,
                outgoing=True,
                fast_variance=fv,
                mode=eff_mode,
                band_w=band_w,
                bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk,
                backend=policy.backend,
            )
            hooks["trimul_calls"] += 1
            orbit_trimul_pre_butterfly(
                bw.pair.triangle_multiplication_incoming,
                z_orb,
                outgoing=False,
                fast_variance=fv,
                mode=eff_mode,
                band_w=band_w,
                bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk,
                backend=policy.backend,
            )
            hooks["trimul_calls"] += 1
            orbit_triattn_fp8(
                bw.pair.triangle_attention_starting,
                z_orb,
                transpose=False,
                policy=policy,
                conventions=conventions,
            )
            hooks["triattn_calls"] += 1
            orbit_triattn_fp8(
                bw.pair.triangle_attention_ending,
                z_orb,
                transpose=True,
                policy=policy,
                conventions=conventions,
            )
            hooks["triattn_calls"] += 1
            # Keep PairTransition exact BF16 (Concept 11 cut list: never quantize PairTransition).
            trunk_gpu.transition(
                bw.pair.pair_transition, z_orb.reshape(m_c * unit_l, unit_l, c_dim), policy, conventions,
            )
            if s_orb is not None:
                gate102.orbit_single_attention_and_transition(
                    bw, z_orb, s_orb, policy=policy, conventions=conventions,
                )
        hooks["pf_passes_run"] += 1
        hooks["pf_blocks_run"] += len(blocks)
        return z_orb, s_orb

    orig_af3_static_orb = gate104.af3_diffusion_static_orbit
    orig_b2_cond_orb = gate104.boltz2_diffusion_conditioning_orbit

    @torch.no_grad()
    def _w_af3_static_orb(*a: Any, **kw: Any) -> Any:
        static = orig_af3_static_orb(*a, **kw)
        tok_logits = getattr(static, "token_pair_logits", None)
        if isinstance(tok_logits, gate104.OrbitTokenLogits) and tok_logits.l_orb is not None:
            eff_be = (l_orb_backend or (policy.backend if policy is not None else "torch"))
            if should_quantize_l_orb_int4(tok_logits.layout.m, max_m=l_orb_int4_max_m):
                l_final = quantize_l_orb_int4_emul(
                    tok_logits.l_orb,
                    group_size=PACKED_BIAS_GROUP,
                    m_copies=tok_logits.layout.m,
                    max_m=l_orb_int4_max_m,
                    unit_len=tok_logits.layout.unit_len,
                    backend=eff_be,
                    inplace=(tok_logits.l_orb.dtype == torch.bfloat16),
                )
                hooks["l_orb_int4_applied"] = True
                hooks["l_orb_int4_calls"] += 1
                static = dataclasses.replace(
                    static,
                    token_pair_logits=gate104.OrbitTokenLogits(l_orb=l_final, layout=tok_logits.layout),
                )
            else:
                l_final = tok_logits.l_orb
                hooks["l_orb_bf16_calls"] += 1
            hooks["l_orb_gib"] = round(float(l_final.numel() * l_final.element_size()) / GIB, 6)
        return static

    @torch.no_grad()
    def _w_b2_cond_orb(*a: Any, **kw: Any) -> Any:
        cond = orig_b2_cond_orb(*a, **kw)
        if isinstance(cond, gate104.OrbitDiffusionConditioning) and cond.l_orb is not None and cond.layout is not None:
            eff_be = (l_orb_backend or (policy.backend if policy is not None else "torch"))
            if should_quantize_l_orb_int4(cond.layout.m, max_m=l_orb_int4_max_m):
                l_final = quantize_l_orb_int4_emul(
                    cond.l_orb,
                    group_size=PACKED_BIAS_GROUP,
                    m_copies=cond.layout.m,
                    max_m=l_orb_int4_max_m,
                    unit_len=cond.layout.unit_len,
                    backend=eff_be,
                    inplace=(cond.l_orb.dtype == torch.bfloat16),
                )
                hooks["l_orb_int4_applied"] = True
                hooks["l_orb_int4_calls"] += 1
                cond = dataclasses.replace(cond, l_orb=l_final)
            else:
                l_final = cond.l_orb
                hooks["l_orb_bf16_calls"] += 1
            hooks["l_orb_gib"] = round(float(l_final.numel() * l_final.element_size()) / GIB, 6)
        return cond

    g107_patches = [
        (gate103, "orbit_pairformer_stack_fast", _vp_pairformer_stack),
        (gate104, "af3_diffusion_static_orbit", _w_af3_static_orb),
        (gate104, "boltz2_diffusion_conditioning_orbit", _w_b2_cond_orb),
    ]
    g105_state_ref: dict[str, Any] = {}
    try:
        with (
            gate105.patch_gate105_whole_trunk_runtime(
                model_name,
                layout=layout,
                l_orb_dtype=torch.bfloat16,
                use_cyclic_relsym=use_cyclic,
                policy=policy,
                channel_chunk=channel_chunk,
                l_orb_backend=l_orb_backend,
                stream_confidence_threshold=stream_confidence_threshold,
                l_orb_offload="never",
            ) as g105_state,
            _patched_attrs(g107_patches),
        ):
            g105_state_ref = g105_state
            yield hooks
    finally:
        hooks["confidence_streamed"] = bool(g105_state_ref.get("confidence_streamed", False))
        hooks["confidence_trimul_tiles"] = bool(g105_state_ref.get("confidence_trimul_tiles", False))
        if hooks.get("l_orb_gib") is None:
            hooks["l_orb_gib"] = g105_state_ref.get("l_orb_gib")
        hooks["passes_factored"] = int(g105_state_ref.get("passes_factored", 0))


def run_worker_fold(args: argparse.Namespace) -> int:
    """Execute one isolated Gate 107 Check A2 L3 fold subprocess and write ``record.json`` + mmCIFs."""
    model_name = str(args.worker_model)
    gate80.validate_models((model_name,))
    seed = int(args.worker_seed)
    case_name = str(args.worker_case)
    cell_dir = (
        Path(args.worker_cell_dir)
        if args.worker_cell_dir
        else (Path(args.out_dir) / "l3_folds" / model_name / ARM_NAME / case_name / f"seed-{seed}")
    )
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    wl = bench_driver._effective_workload(args, model_name)
    recycles, steps, samples = int(wl["recycles"]), int(wl["steps"]), int(wl["samples"])
    req_mode_policy = str(args.worker_mode_policy or args.mode_policy)

    sig: dict[str, Any] = {
        "gate": "gate107_virtualpair",
        "model": model_name,
        "arm": ARM_NAME,
        "case": case_name,
        "tokens": int(args.worker_tokens),
        "seed": seed,
        "mode_policy": req_mode_policy,
        "band_w": int(args.band_w),
        "l_orb_int4_max_m": int(args.l_orb_int4_max_m),
        "recycles": recycles,
        "steps": steps,
        "samples": samples,
        "backend": str(args.backend),
    }
    if args.skip_existing and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            print(f"[gate107-l3] SKIP existing {model_name}/{ARM_NAME}/{case_name}/seed-{seed}", flush=True)
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_rec: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate107-{ARM_NAME}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": ARM_NAME,
        "gate79_arm": ARM_NAME,
        "backend": str(args.backend),
        "case": case_name,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": seed,
        "device": str(device),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated (primary) / max_memory_reserved (secondary)"
        if device.type == "cuda"
        else "cpu",
        "workload": {
            "recycles": recycles,
            "trunk_passes": recycles + 1,
            "steps": steps,
            "samples": samples,
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }
    try:
        ns = argparse.Namespace(
            model=model_name,
            weights=args.weights,
            backend=args.backend,
            seed=seed,
            band_rows=int(args.band_rows),
            trimul_band=int(args.trimul_band),
        )
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(ns, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_rec["tokens"] = int(tokens_actual)

        # Build layout: unmodified rel_sym (K_orb=3) on M=2; cyclic rel_sym (K_orb=M) on M>=3.
        raw_layout = gate104.build_orbit_layout_from_batch(model_name, batch, device=device, use_cyclic_relsym=False)
        if raw_layout is None:
            raise ValueError(f"case {case_name} has M_gcd < 2; Gate 107 Check A2 requires symmetric M >= 2")
        layout = (
            gate104.build_orbit_layout_from_batch(model_name, batch, device=device, use_cyclic_relsym=True)
            if raw_layout.m >= 3
            else raw_layout
        )
        assert layout is not None
        eff_mode_policy = resolve_trimul_mode_policy(
            req_mode_policy, layout.m, a1_summary_path=args.a1_summary,
        )
        pol = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            single_dtype=torch.float32 if model_name == "boltz2" else None,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
        )
        tracker = e2e_driver._PhaseTracker(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate107_virtualpair_runtime(
            model_name,
            layout=layout,
            mode_policy=eff_mode_policy,
            band_w=int(args.band_w),
            l_orb_int4_max_m=int(args.l_orb_int4_max_m),
            policy=pol,
            channel_chunk=int(args.channel_chunk),
            l_orb_backend=args.backend,
        ) as hooks:
            out = gate105._run_gate105_fold_forward(
                model_name,
                "stage2_whole_trunk_cyclic",
                params,
                config,
                batch,
                ns,
                tokens_actual=int(tokens_actual),
                recycles=recycles,
                steps=steps,
                samples=samples,
                tracker=tracker,
                af3_l_orb_dtype=torch.bfloat16,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 107 L3 forward")
        if int(hooks["trimul_calls"]) == 0 or int(hooks["triattn_calls"]) == 0:
            raise RuntimeError(f"Gate 107 hooks did not fire: {hooks}")

        s_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=case_name,
            seed=seed,
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        phases = {bench_driver._normalize_phase_name(k): dict(v) for k, v in tracker.phases.items()}
        phase_seconds = {
            k: (round(float(v["seconds"]), 6) if v.get("seconds") is not None else None)
            for k, v in phases.items()
        }
        phase_memory = {
            k: {
                "peak_allocated_gib": (
                    round(float(v["peak_allocated_gib"]), 6) if v.get("peak_allocated_gib") is not None else None
                ),
                "peak_reserved_gib": (
                    round(float(v["peak_reserved_gib"]), 6) if v.get("peak_reserved_gib") is not None else None
                ),
            }
            for k, v in phases.items()
        }
        alloc_peak = tracker.max_peak("peak_allocated_gib")
        resv_peak = tracker.max_peak("peak_reserved_gib")

        rec = {
            **base_rec,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": s_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "wall_s": round(float(wall), 6),
            "phases": phases,
            "phase_seconds": phase_seconds,
            "memory": {
                "peak_allocated_gib": round(float(alloc_peak), 6) if alloc_peak is not None else None,
                "peak_reserved_gib": round(float(resv_peak), 6) if resv_peak is not None else None,
            },
            "phase_memory": phase_memory,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate107_hooks": hooks,
            "coords_finite": True,
            "structures": s_info,
        }
        bench_driver._write_json_atomic(record_path, rec)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        st_lbl = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        bench_driver._write_json_atomic(
            record_path,
            {**base_rec, "status": st_lbl, "failure_class": fclass, "first_error_line": fline, "coords_finite": False},
        )
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": st_lbl,
                "failure_class": fclass,
                "first_error_line": fline,
                "config_signature": sig,
            },
        )
        print(f"GATE107_WORKER_FAILED [{st_lbl}] {model_name}/{ARM_NAME}/{case_name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_l3_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Dispatch isolated Gate 107 Check A2 L3 fold subprocesses and emit ``gate107_fold_manifest.json``."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage l3_fold")
    folds_dir = args.out_dir / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ran: list[dict[str, Any]] = []

    for case_spec in cases:
        for seed in seeds:
            for model_name in models:
                bpath = case_spec.batch_for(model_name)
                if bpath is None or not bpath.is_file():
                    raise FileNotFoundError(f"missing {model_name} batch for {case_spec.name}: {bpath}")
                wl = bench_driver._effective_workload(args, model_name)
                cell_dir = folds_dir / model_name / ARM_NAME / case_spec.name / f"seed-{int(seed)}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--worker-model", model_name,
                    "--worker-case", case_spec.name,
                    "--worker-seed", str(int(seed)),
                    "--worker-pdb-id", case_spec.pdb_id or "",
                    "--worker-tokens", str(case_spec.tokens),
                    "--worker-batch", str(bpath),
                    "--worker-fold-input", "" if case_spec.fold_input is None else str(case_spec.fold_input),
                    "--worker-ref-cif", "" if case_spec.reference_cif is None else str(case_spec.reference_cif),
                    "--worker-cell-dir", str(cell_dir),
                    "--worker-mode-policy", str(args.mode_policy),
                    "--out-dir", str(args.out_dir),
                    "--band-w", str(args.band_w),
                    "--l-orb-int4-max-m", str(args.l_orb_int4_max_m),
                    "--channel-chunk", str(args.channel_chunk),
                    "--recycles", str(wl["recycles"]),
                    "--steps", str(wl["steps"]),
                    "--samples", str(wl["samples"]),
                    "--band-rows", str(args.band_rows),
                    "--trimul-band", str(args.trimul_band),
                    "--device", str(args.device),
                    "--backend", str(args.backend),
                ]
                if args.a1_summary is not None:
                    cmd.extend(["--a1-summary", str(args.a1_summary)])
                if args.weights is not None:
                    cmd.extend(["--weights", str(args.weights)])
                if args.skip_existing:
                    cmd.append("--skip-existing")
                timeout_s = None if int(args.cell_timeout_s) <= 0 else float(args.cell_timeout_s)
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
                    rc, out_txt, err_txt = int(proc.returncode), proc.stdout or "", proc.stderr or ""
                except subprocess.TimeoutExpired as exc:
                    rc = 124
                    out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                    err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                    fclass, fline = bench_driver.classify_failure(exc, timed_out=True)
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    bench_driver._write_json_atomic(
                        cell_dir / "status.json",
                        {"schema_version": bench_driver.SCHEMA_VERSION, "status": "timeout", "failure_class": fclass, "first_error_line": fline},
                    )
                cell_dir.mkdir(parents=True, exist_ok=True)
                (cell_dir / "stdout.log").write_text(out_txt, encoding="utf-8")
                (cell_dir / "stderr.log").write_text(err_txt, encoding="utf-8")
                print(f"[gate107-l3] {model_name}/{ARM_NAME}/{case_spec.name}/seed-{seed}: rc={rc}", flush=True)
                ran.append({
                    "model": model_name,
                    "arm": ARM_NAME,
                    "case": case_spec.name,
                    "seed": int(seed),
                    "returncode": rc,
                    "cell_dir": str(cell_dir),
                })

    manifest = {
        "gate": "gate107",
        "stage": "l3_fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": list(models),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "mode_policy": str(args.mode_policy),
        "a1_summary": None if args.a1_summary is None else str(args.a1_summary),
        "l_orb_int4_max_m": int(args.l_orb_int4_max_m),
        "ran": ran,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate107_fold_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score (0-GPU USalign + MonLib)


def aggregate_case_model_metrics(
    by_key: Mapping[tuple[str, str, str, int], Mapping[str, Any]],
    *,
    case_name: str,
    models: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-model seed medians for one case; missing/non-finite seeds fail cleanly."""
    seed_list = [int(s) for s in seeds]
    out: dict[str, dict[str, Any]] = {}

    for m in models:
        rows_m: list[dict[str, Any]] = []
        missing: list[int] = []
        cand_gpus: list[str] = []
        ctrl_gpus: list[str] = []
        for s in seed_list:
            cand = by_key.get((m, ARM_NAME, case_name, s))
            ctrl = by_key.get((m, "control_bf16", case_name, s))
            if cand is None or (case_name == "4k_10fd" and ctrl is None):
                missing.append(s)
                continue
            tm = _metric_float(cand, "tm_score")
            ld = _metric_float(cand, "lddt")
            ctm = _metric_float(ctrl, "tm_score") if ctrl is not None else None
            cld = _metric_float(ctrl, "lddt") if ctrl is not None else None
            if cand.get("gpu_name"):
                cand_gpus.append(str(cand["gpu_name"]))
            if ctrl is not None and ctrl.get("gpu_name"):
                ctrl_gpus.append(str(ctrl["gpu_name"]))
            rows_m.append({
                "coords_finite": (cand.get("coords_finite") is True) and (cand.get("status") == "fit"),
                "geometry_status": cand.get("geometry_status"),
                "tm": tm,
                "ctrl_tm": ctm,
                "dTM": (tm - ctm) if (_is_finite(tm) and _is_finite(ctm)) else None,
                "lddt": ld,
                "ctrl_lddt": cld,
                "dlDDT": (ld - cld) if (_is_finite(ld) and _is_finite(cld)) else None,
                "bonds": _metric_float(cand, "bond_outliers_top"),
                "angles": _metric_float(cand, "angle_outliers_top"),
                "ctrl_angles": _metric_float(ctrl, "angle_outliers_top") if ctrl is not None else None,
                "clashes": _metric_float(cand, "clashes_top"),
                "ctrl_clashes": _metric_float(ctrl, "clashes_top") if ctrl is not None else None,
            })

        metric_keys = ("tm", "ctrl_tm", "dTM", "lddt", "ctrl_lddt", "dlDDT", "bonds", "angles", "ctrl_angles", "clashes", "ctrl_clashes")
        if len(rows_m) != len(seed_list) or not rows_m:
            out[m] = {
                "coords_finite": False,
                "geometry_status": "missing",
                "missing_seeds": missing,
                "cand_gpus": sorted(set(cand_gpus)),
                "ctrl_gpus": sorted(set(ctrl_gpus)),
                **{k: None for k in metric_keys},
            }
        else:
            geom_ok = all(str(r.get("geometry_status")) == "ok" for r in rows_m)
            bad_geom = next((r.get("geometry_status") for r in rows_m if str(r.get("geometry_status")) != "ok"), None)
            out[m] = {
                "coords_finite": all(r["coords_finite"] for r in rows_m),
                "geometry_status": "ok" if geom_ok else ("missing" if bad_geom is None else str(bad_geom)),
                "missing_seeds": [],
                "cand_gpus": sorted(set(cand_gpus)),
                "ctrl_gpus": sorted(set(ctrl_gpus)),
                **{
                    k: (
                        round(statistics.median([float(r[k]) for r in rows_m]), 6)
                        if all(_is_finite(r[k]) for r in rows_m)
                        else None
                    )
                    for k in metric_keys
                },
            }
    return out


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Score Gate 107 L3 folds via ``USalign`` + ``CCP4 MonLib`` and emit ``gate107_score_summary.json``."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage score")
    folds_dir = args.out_dir / "l3_folds"
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"l3_folds does not exist under --out-dir: {folds_dir}")

    dir_arms = ["control_bf16", ARM_NAME]
    stage_root = args.out_dir / "_score_stage"
    src_map = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=args.ctrl_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )
    usalign_fast = bool(getattr(args, "usalign_fast", False))
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=list(models),
        arms=dir_arms,
        cases=list(cases),
        seeds=tuple(int(s) for s in seeds),
        usalign_bin=str(args.usalign),
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
        usalign_fast=usalign_fast,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )
    kept: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for row in enriched:
        k = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        od = src_map.get(k)
        if od is not None and (od / "record.json").is_file():
            row["record_path"] = str(od / "record.json")
            row["gate79_arm"] = "ctrl_bf16" if row["arm"] == "control_bf16" else ARM_NAME
            kept.append(row)
            by_key[k] = row

    agg = gate80.aggregate_multiseed_l3(kept, seeds=seeds)
    per_case: dict[str, Any] = {}
    for c in cases:
        meds = aggregate_case_model_metrics(by_key, case_name=c.name, models=models, seeds=seeds)
        verdict = evaluate_a2_verdict(meds, c.name, required_models=models) if c.name in ("4k_10fd", "8k_8vb4") else None
        fast_fail = evaluate_a2_fast_fail(meds, required_models=models) if c.name == "4k_10fd" else None
        per_case[c.name] = {
            "per_model_medians": meds,
            "fast_fail": fast_fail,
            "verdict": verdict,
        }

    overall_pass = all(
        (v["verdict"] is not None and bool(v["verdict"]["pass"]))
        for v in per_case.values()
        if v["verdict"] is not None
    )
    doc = {
        **agg,
        "gate": "gate107_score",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": list(models),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "usalign_fast": usalign_fast,
        "usalign_options": sorted({str(r["usalign_options"]) for r in kept if r.get("usalign_options")}),
        "per_case": per_case,
        "overall_pass": overall_pass,
        "rows": kept,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate107_score_summary.json", doc)
    return doc


# ------------------------------------------------------------------ Stage: check (CPU Self-Checks)


def run_stage_check(device_str: str = "cpu") -> dict[str, Any]:
    """Run self-contained Gate 107 L1/L2, positive-control, INT4 L_orb, planner, and evaluator checks."""
    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(10701)

    # 1. Exact Outgoing/Incoming FP32 parity against gate103._contract_orbit_chunk_real across M in (2, 5, 12).
    parity_errs: dict[str, float] = {}
    peak_drops: dict[str, float] = {}
    nvfp4_beats_naive: dict[str, bool] = {}

    for m in (2, 5, 12):
        cc, unit_len = 4, 32
        a = torch.randn((cc, m, unit_len, unit_len), generator=gen, dtype=torch.float32).to(dev)
        b = torch.randn((cc, m, unit_len, unit_len), generator=gen, dtype=torch.float32).to(dev)
        # Inject 40x covalent spike on h = 0, |i - j| <= 4 with realistic inter-copy decay on h >= 1.
        bw = 4
        idx = torch.arange(unit_len, device=dev)
        band = (idx[:, None] - idx[None, :]).abs() <= bw
        if m > 1:
            a[:, 1:] = a[:, 1:] * 0.3
            b[:, 1:] = b[:, 1:] * 0.3
        a[:, 0] = torch.where(band, a[:, 0] * 40.0, a[:, 0])
        b[:, 0] = torch.where(band, b[:, 0] * 40.0, b[:, 0])

        pk = measure_mode_peak_collapse(a, band_w=bw)
        peak_drops[f"M{m}"] = pk["peak_drop_ratio"]

        for outgoing in (True, False):
            tag = f"M{m}_{'out' if outgoing else 'in'}"
            ref = gate103._contract_orbit_chunk_real(
                a, b, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32,
            )
            got = pre_butterfly_covalent_split_trimul(
                a, b, outgoing=outgoing, mode="fp32_ref", band_w=bw, out_dtype=torch.float32,
            )
            rel = float((got - ref).norm().item() / max(float(ref.norm().item()), EPS))
            parity_errs[tag] = round(rel, 9)

            o_naive = pre_butterfly_covalent_split_trimul(
                a, b, outgoing=outgoing, mode="naive_freq_nvfp4", band_w=bw, out_dtype=torch.float32,
            )
            o_allk = pre_butterfly_covalent_split_trimul(
                a, b, outgoing=outgoing, mode="all_k", band_w=bw, out_dtype=torch.float32,
            )
            o_dc = pre_butterfly_covalent_split_trimul(
                a, b, outgoing=outgoing, mode="dc_bf16", band_w=bw, out_dtype=torch.float32,
            )
            r_naive = float((o_naive - ref).norm().item() / max(float(ref.norm().item()), EPS))
            r_allk = float((o_allk - ref).norm().item() / max(float(ref.norm().item()), EPS))
            r_dc = float((o_dc - ref).norm().item() / max(float(ref.norm().item()), EPS))
            nvfp4_beats_naive[tag] = bool(r_allk < r_naive and r_dc < r_naive)

    # 2. INT4 L_orb gating check (M=2 quantized, M=12 untouched BF16).
    l2 = torch.randn((2, 4, 2, 32, 32), generator=gen, dtype=torch.bfloat16).to(dev)
    l12 = torch.randn((2, 4, 12, 32, 32), generator=gen, dtype=torch.bfloat16).to(dev)
    l2_q = quantize_l_orb_int4_emul(l2, m_copies=2, max_m=3)
    l12_q = quantize_l_orb_int4_emul(l12, m_copies=12, max_m=3)
    l_orb_ok = bool((not torch.equal(l2_q, l2)) and torch.equal(l12_q, l12))

    # 3. Planner check on key 96 GB PRO 6000 archetypes.
    p4k = resolve_virtualpair_plan(3802, 2, 0, 96.0)
    p16k = resolve_virtualpair_plan(15522, 26, 0, 96.0)
    p16k_m1 = resolve_virtualpair_plan(16384, 1, 0, 96.0)
    planner_ok = bool(
        p4k["TRUNK"].tier == "GPU-Res"
        and p4k["DIFF"].prec == "INT4_L"
        and p16k["TRUNK"].tier == "GPU-Res"
        and p16k["CONF"].tier == "Host-BandStream"
        and p16k_m1["TRUNK"].tier == "Host-BandStream"
    )

    passed = bool(
        all(v <= 1e-5 for v in parity_errs.values())
        and all(v >= 20.0 for v in peak_drops.values())
        and all(nvfp4_beats_naive.values())
        and l_orb_ok
        and planner_ok
    )
    return {
        "gate": "gate107_check",
        "passed": passed,
        "device": str(dev),
        "fp32_parity_rel_rmse": parity_errs,
        "peak_drop_ratios": peak_drops,
        "nvfp4_beats_naive": nvfp4_beats_naive,
        "l_orb_int4_gating_ok": l_orb_ok,
        "planner_ok": planner_ok,
    }


# ------------------------------------------------------------------ CLI & Main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--models", default="af3+boltz2", help="Comma or '+' delimited models (af3, boltz2)")
    p.add_argument("--cases", default="4k_10fd+8k_8vb4", help="Comma or '+' delimited cases")
    p.add_argument("--case", default=None, help="Optional single-case alias overriding --cases")
    p.add_argument("--seeds", default="1", help="Comma or '+' delimited integer seeds")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ctrl-dir", type=Path, default=DEFAULT_CTRL_DIR)
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--mode-policy", choices=VALID_MODE_POLICIES, default="auto")
    p.add_argument("--a1-summary", type=Path, default=None)
    p.add_argument("--l-orb-int4-max-m", type=int, default=DEFAULT_L_ORB_INT4_MAX_M)
    p.add_argument("--band-w", type=int, default=DEFAULT_BAND_W)
    p.add_argument("--channel-chunk", type=int, default=DEFAULT_CHANNEL_CHUNK)
    p.add_argument("--skip-existing", "--resume", dest="skip_existing", action="store_true")
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="cute")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--usalign", type=Path, default=DEFAULT_USALIGN_BIN)
    p.add_argument(
        "--usalign-fast",
        action="store_true",
        help="Pass -fast to US-align (opt-in heuristic alignment for large >=30-chain complexes)",
    )
    p.add_argument("--monlib", type=Path, default=DEFAULT_MONLIB_DIR)
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--score-workers", type=int, default=1)
    # Isolated worker subprocess flags for --stage l3_fold
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-model", default="af3")
    p.add_argument("--worker-case", default="4k_10fd")
    p.add_argument("--worker-seed", type=int, default=1)
    p.add_argument("--worker-batch", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=3802)
    p.add_argument("--worker-cell-dir", default="")
    p.add_argument("--worker-mode-policy", default="")
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return run_worker_fold(args)
    if args.stage == "check":
        dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(device_str=dev)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = gate80.validate_models(_split_items(args.models))
    case_names = _split_items(args.case) if args.case else _split_items(args.cases)
    seeds = [int(s) for s in _split_items(args.seeds)]
    extra_dirs = [Path(x) for x in _split_items(args.extra_prepared_dirs)] if args.extra_prepared_dirs else []
    cases = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)

    if args.stage == "l2_probe":
        summary = run_stage_l2_probe(args, models, cases, seeds)
        v = summary["verdict"]
        print(
            f"[gate107-a1] complete -> {args.out_dir / 'gate107_a1_l2_summary.json'} "
            f"(verdict={v['verdict']}, policy={v['selected_mode_policy']})",
            flush=True,
        )
        return 0

    if args.stage == "l3_fold":
        mf = run_stage_l3_fold(args, models, cases, seeds)
        n_fail = sum(1 for r in mf["ran"] if r["returncode"] != 0)
        print(
            f"[gate107-l3] complete -> {args.out_dir / 'gate107_fold_manifest.json'} (failed={n_fail})",
            flush=True,
        )
        return 0 if n_fail == 0 else 1

    doc = run_stage_score(args, models, cases, seeds)
    print(
        f"[gate107-score] complete -> {args.out_dir / 'gate107_score_summary.json'} "
        f"(overall_pass={doc['overall_pass']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
