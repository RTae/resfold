"""Gate 84 (Probe A / Decision 32a): Zero-SVD Polymer-Physics 2D Decomposition + 4/6 + Spatial RHT-16.

Standalone Level-1/Level-2 falsification harness strictly outside ``src/`` testing Insight 1 from
``deep-research-llm4bit-to-af3-insights.md`` on real AlphaFold 3 and Boltz-2 activations before any
Level-3 folds or CUDA/Triton kernel work:

  1. Exact zero-SVD polymer-physics 2D decomposition:
       X_c = (r_c m^T + m c_c^T) + D_c(|i - k| <= W) + X_far(|i - k| > W)
     measuring Frobenius energy share, extreme outlier localization (|x| > 10 * median), and
     UE4M3 subnormal/zero-flush block underflow across W in {0, 2, 4, 8, 16, 32}.
  2. Nine-way controlled NVFP4 (1x16 E2M1 + UE4M3) TriMul Stage-2 ablation on O_c = A_c B_c^T
     and center_norm(O_c):
       - raw_global_nvfp4    (1 tensor-wide alpha, max-6)
       - per_ch_nvfp4        (128 per-channel alpha_c, max-6)
       - per_ch_46           (per-channel alpha_c + Four Over Six)
       - per_ch_46_rht16     (per-channel alpha_c + 4/6 + block-16 RHT along k)
       - l_rc_46             (per-channel + doubly-centered (r, c) + 4/6, no band)
       - lbr_w0_46           (+ W=0 self-diagonal band + 4/6)
       - lbr_w16_46          (+ W=16 local polymer band + 4/6)
       - lbr_w16_46_rht16    (+ W=16 band + 4/6 + spatial RHT-16 along k)
       - lbr_w32_46_rht16    (+ W=32 band + 4/6 + spatial RHT-16 along k)
  3. Seven-way persistent pair state Z[N, N, 128] reconstruction comparison across covalent
     (|i-j| in {1, 2}), local (3..16), and far (>32) strata:
       raw NVFP4, raw 4/6, c1a (mu + diag_1d INT4 16x16), L+B+4/6 NVFP4 (W in {2, 16, 32}),
       and shipping GPU-only MXFP8 E4M3 direct read (Gate 83 baseline).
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
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm  # noqa: E402
from src.kernels.residual_pair import (  # noqa: E402
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_band,
    unpack_residual_pair_hi_band,
)
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "op-probe")
NVFP4_GROUP: int = 16
E2M1_MAX: float = 6.0
E2M1_ALT_MAX: float = 4.0  # Four Over Six (arXiv:2512.02010)
UE4M3_MAX: float = 448.0
UE4M3_MIN_NORMAL: float = 2.0**-6  # 0.015625
BAND_SWEEP_WIDTHS: tuple[int, ...] = (0, 2, 4, 8, 16, 32)
EPS: float = 1e-12

TRIMUL_ABLATIONS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("raw_global_nvfp4", {"per_channel": False, "use_rc": False, "band_w": -1, "four_over_six": False, "rht16": False}),
    ("per_ch_nvfp4", {"per_channel": True, "use_rc": False, "band_w": -1, "four_over_six": False, "rht16": False}),
    ("per_ch_46", {"per_channel": True, "use_rc": False, "band_w": -1, "four_over_six": True, "rht16": False}),
    ("per_ch_46_rht16", {"per_channel": True, "use_rc": False, "band_w": -1, "four_over_six": True, "rht16": True}),
    ("l_rc_46", {"per_channel": True, "use_rc": True, "band_w": -1, "four_over_six": True, "rht16": False}),
    ("lbr_w0_46", {"per_channel": True, "use_rc": True, "band_w": 0, "four_over_six": True, "rht16": False}),
    ("lbr_w16_46", {"per_channel": True, "use_rc": True, "band_w": 16, "four_over_six": True, "rht16": False}),
    ("lbr_w16_46_rht16", {"per_channel": True, "use_rc": True, "band_w": 16, "four_over_six": True, "rht16": True}),
    ("lbr_w32_46_rht16", {"per_channel": True, "use_rc": True, "band_w": 32, "four_over_six": True, "rht16": True}),
)

Z_SCHEMES: tuple[str, ...] = (
    "z_raw_nvfp4",
    "z_raw_46",
    "z_c1a_w0_int4",
    "z_lbr_w2_46",
    "z_lbr_w16_46",
    "z_lbr_w32_46",
    "z_mxfp8_hi",
)


# ------------------------------------------------------------------ Exact NVFP4 / 4-6 / RHT-16 Primitives


def make_rht16_matrix(*, device: torch.device, seed: int = 8401) -> torch.Tensor:
    """Return an exact orthogonal 16x16 Random Hadamard Transform matrix ``R = diag(s) @ H_16``."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    h = h / math.sqrt(16.0)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = torch.where(torch.randint(0, 2, (16,), generator=gen) == 1, 1.0, -1.0)
    return (signs.unsqueeze(1) * h).to(device=device, dtype=torch.float32)


def quantize_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest-even rounding onto the signed E2M1 grid ``±{0, 0.5, 1, 1.5, 2, 3, 4, 6}``."""
    ax = x.abs().clamp(max=E2M1_MAX)
    q = torch.zeros_like(ax)
    q = torch.where(ax > 0.25, torch.full_like(ax, 0.5), q)
    q = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), q)
    q = torch.where(ax > 1.25, torch.full_like(ax, 1.5), q)
    q = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), q)
    q = torch.where(ax > 2.50, torch.full_like(ax, 3.0), q)
    q = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), q)
    q = torch.where(ax > 5.00, torch.full_like(ax, 6.0), q)
    return torch.copysign(q, x)


def quantize_dequant_nvfp4(
    x: torch.Tensor,
    *,
    global_amax: torch.Tensor | float,
    four_over_six: bool = False,
    rht16: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Quantize and dequantize ``x[..., K]`` in native 1x16 NVFP4 (E2M1 + UE4M3 block scale).

    Supports ``global_amax`` as a scalar (global tensor scale) or broadcastable tensor ``[..., 1]``
    (per-channel ``alpha_c``). When ``rht16`` is supplied, applies the orthogonal block-16 transform
    along the last axis before quantization and returns the **transformed** quantized tensor (for
    ``(A R)(B R)^T = A B^T`` cancellation inside ``TriMul``).
    """
    orig_k = int(x.shape[-1])
    pad_k = (NVFP4_GROUP - (orig_k % NVFP4_GROUP)) % NVFP4_GROUP
    xf = x.to(torch.float32)
    if pad_k:
        xf = torch.nn.functional.pad(xf, (0, pad_k))
    n_blocks = xf.shape[-1] // NVFP4_GROUP
    xb = xf.reshape(*xf.shape[:-1], n_blocks, NVFP4_GROUP)
    if rht16 is not None:
        xb = xb @ rht16

    if isinstance(global_amax, torch.Tensor):
        gmax = global_amax.to(device=xf.device, dtype=torch.float32)
        while gmax.ndim < xb.ndim - 1:
            gmax = gmax.unsqueeze(-1)
    else:
        gmax = torch.tensor(float(global_amax), device=xf.device, dtype=torch.float32)

    alpha = gmax / (E2M1_MAX * UE4M3_MAX)
    safe_alpha = torch.where(alpha > 0.0, alpha, torch.ones_like(alpha))

    b_max = xb.abs().amax(dim=-1)  # [..., n_blocks]
    nonzero_blk = b_max > 0.0
    s6_raw = torch.where(alpha > 0.0, b_max / (E2M1_MAX * safe_alpha), torch.zeros_like(b_max))
    s6_fp8 = s6_raw.clamp(0.0, UE4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)

    eff6 = alpha * s6_fp8
    safe_eff6 = torch.where(eff6 > 0.0, eff6, torch.ones_like(eff6))
    q6 = torch.where(eff6.unsqueeze(-1) > 0.0, quantize_e2m1(xb / safe_eff6.unsqueeze(-1)), torch.zeros_like(xb))
    dq6 = q6 * eff6.unsqueeze(-1)

    if four_over_six:
        s4_raw = torch.where(alpha > 0.0, b_max / (E2M1_ALT_MAX * safe_alpha), torch.zeros_like(b_max))
        s4_fp8 = s4_raw.clamp(0.0, UE4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
        eff4 = alpha * s4_fp8
        safe_eff4 = torch.where(eff4 > 0.0, eff4, torch.ones_like(eff4))
        q4 = torch.where(eff4.unsqueeze(-1) > 0.0, quantize_e2m1(xb / safe_eff4.unsqueeze(-1)), torch.zeros_like(xb))
        dq4 = q4 * eff4.unsqueeze(-1)
        mse6 = (xb - dq6).pow(2).sum(dim=-1)
        mse4 = (xb - dq4).pow(2).sum(dim=-1)
        pick4 = mse4 < mse6
        dq = torch.where(pick4.unsqueeze(-1), dq4, dq6)
        s_chosen_raw = torch.where(pick4, s4_raw, s6_raw)
        s_chosen_fp8 = torch.where(pick4, s4_fp8, s6_fp8)
        frac_4 = float(pick4[nonzero_blk].float().mean().item()) if bool(nonzero_blk.any()) else 0.0
    else:
        dq = dq6
        s_chosen_raw = s6_raw
        s_chosen_fp8 = s6_fp8
        frac_4 = 0.0

    nz_count = int(nonzero_blk.sum().item())
    if nz_count > 0:
        subnormal_frac = float(((s_chosen_raw < UE4M3_MIN_NORMAL) & nonzero_blk).sum().item()) / nz_count
        zero_flush_frac = float(((s_chosen_fp8 == 0.0) & nonzero_blk).sum().item()) / nz_count
    else:
        subnormal_frac = 0.0
        zero_flush_frac = 0.0

    out = dq.reshape(*xf.shape[:-1], n_blocks * NVFP4_GROUP)
    if pad_k and rht16 is None:
        out = out[..., :orig_k]
    stats = {
        "nonzero_blocks": float(nz_count),
        "subnormal_block_frac": subnormal_frac,
        "zero_flush_block_frac": zero_flush_frac,
        "picked_4_frac": frac_4,
    }
    return out, stats


# ------------------------------------------------------------------ Exact Zero-SVD Polymer Split (L + B + R)


def _valid_1d_mask(pair_mask: torch.Tensor) -> torch.Tensor:
    """Extract 1D token validity ``m[i]`` from ``[N, N]`` pair mask (exact for outer-product masks)."""
    pm = pair_mask > 0.5
    return pm.any(dim=1)


def _band_and_far_masks(n: int, m1d: torch.Tensor, band_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return boolean ``(band_mask, far_mask)`` of shape ``[N, N]`` respecting 1D token validity."""
    idx = torch.arange(n, device=m1d.device)
    dist = (idx[:, None] - idx[None, :]).abs()
    valid2d = m1d[:, None] & m1d[None, :]
    if band_w < 0:
        band = torch.zeros((n, n), device=m1d.device, dtype=torch.bool)
        far = valid2d
    else:
        band = valid2d & (dist <= int(band_w))
        far = valid2d & (dist > int(band_w))
    return band, far


def polymer_split_2d(
    x: torch.Tensor,
    m1d: torch.Tensor,
    *,
    use_rc: bool,
    band_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-SVD polymer split of ``x[..., N, N]`` into ``(r, c, band_D, far_R)``.

    Guarantees exact identity on all valid pairs ``m_i = m_k = 1``:
        ``x[..., i, k] == (r[..., i] * m_k + m_i * c[..., k]) + band_D[..., i, k] + far_R[..., i, k]``.
    """
    n = int(x.shape[-1])
    xf = x.to(torch.float32)
    valid2d = m1d[:, None] & m1d[None, :]
    xf = torch.where(valid2d, xf, torch.zeros_like(xf))

    band_mask, far_mask = _band_and_far_masks(n, m1d, band_w)
    if use_rc:
        # Compute row/col means strictly over far-field valid entries so diagonal spikes cannot bias them.
        # Fall back to all valid entries for rows/cols with zero far-field entries (tiny N <= W).
        far_f = far_mask.to(torch.float32)
        val_f = valid2d.to(torch.float32)

        row_cnt_far = far_f.sum(dim=-1)
        use_far_row = row_cnt_far > 0
        row_num = torch.where(use_far_row, (xf * far_f).sum(dim=-1), (xf * val_f).sum(dim=-1))
        row_den = torch.where(use_far_row, row_cnt_far, val_f.sum(dim=-1).clamp(min=1.0))
        r = torch.where(m1d, row_num / row_den, torch.zeros_like(row_num))

        x1 = torch.where(valid2d, xf - r.unsqueeze(-1), torch.zeros_like(xf))
        col_cnt_far = far_f.sum(dim=-2)
        use_far_col = col_cnt_far > 0
        col_num = torch.where(use_far_col, (x1 * far_f).sum(dim=-2), (x1 * val_f).sum(dim=-2))
        col_den = torch.where(use_far_col, col_cnt_far, val_f.sum(dim=-2).clamp(min=1.0))
        c = torch.where(m1d, col_num / col_den, torch.zeros_like(col_num))

        e = torch.where(valid2d, x1 - c.unsqueeze(-2), torch.zeros_like(xf))
    else:
        r = torch.zeros((*xf.shape[:-2], n), device=xf.device, dtype=torch.float32)
        c = torch.zeros((*xf.shape[:-2], n), device=xf.device, dtype=torch.float32)
        e = xf

    band_d = torch.where(band_mask, e, torch.zeros_like(e))
    far_r = torch.where(far_mask, e, torch.zeros_like(e))
    return r, c, band_d, far_r


def polymer_bilinear_contract_chunk(
    a_chunk: torch.Tensor,
    b_chunk: torch.Tensor,
    m1d: torch.Tensor,
    *,
    use_rc: bool,
    band_w: int,
    quantize_far: bool,
    per_channel: bool,
    a_global_amax: float,
    b_global_amax: float,
    four_over_six: bool,
    rht16: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact bilinear ``A_c B_c^T`` contraction under ``L + B + Q_4(R)`` for chunk ``[Cc, N, N]``."""
    m_f = m1d.to(torch.float32)
    m_count = float(m_f.sum().item())

    r_a, c_a, d_a, a_far = polymer_split_2d(a_chunk, m1d, use_rc=use_rc, band_w=band_w)
    r_b, c_b, d_b, b_far = polymer_split_2d(b_chunk, m1d, use_rc=use_rc, band_w=band_w)

    e_a = d_a + a_far
    e_b = d_b + b_far

    # Quantize far-field operands only (local band D_a, D_b stays exact BF16).
    if quantize_far:
        a_gmax: torch.Tensor | float = a_far.abs().amax(dim=(-2, -1)) if per_channel else a_global_amax
        b_gmax: torch.Tensor | float = b_far.abs().amax(dim=(-2, -1)) if per_channel else b_global_amax
        a_far_q, st_a = quantize_dequant_nvfp4(
            a_far, global_amax=a_gmax, four_over_six=four_over_six, rht16=rht16
        )
        b_far_q, st_b = quantize_dequant_nvfp4(
            b_far, global_amax=b_gmax, four_over_six=four_over_six, rht16=rht16
        )
        # Main O(N^3) NVFP4 GEMM (with RHT-16 canceling identically: (A R)(B R)^T = A B^T).
        out = torch.bmm(a_far_q, b_far_q.transpose(-1, -2))
        if band_w >= 0:
            # Banded BF16 terms read quantized far-field in original basis (invert RHT-16 if rotated).
            if rht16 is not None:
                n = int(a_chunk.shape[-1])
                n_blk = a_far_q.shape[-1] // NVFP4_GROUP
                a_far_orig = (a_far_q.reshape(*a_far_q.shape[:-1], n_blk, NVFP4_GROUP) @ rht16.T).reshape(
                    *a_far_q.shape[:-1], n_blk * NVFP4_GROUP
                )[..., :n]
                b_far_orig = (b_far_q.reshape(*b_far_q.shape[:-1], n_blk, NVFP4_GROUP) @ rht16.T).reshape(
                    *b_far_q.shape[:-1], n_blk * NVFP4_GROUP
                )[..., :n]
            else:
                a_far_orig, b_far_orig = a_far_q, b_far_q
            d_a_bf = d_a.to(torch.bfloat16).to(torch.float32)
            d_b_bf = d_b.to(torch.bfloat16).to(torch.float32)
            out = out + torch.bmm(d_a_bf, b_far_orig.transpose(-1, -2))
            out = out + torch.bmm(a_far_orig, d_b_bf.transpose(-1, -2))
            out = out + torch.bmm(d_a_bf, d_b_bf.transpose(-1, -2))
        stats = {
            "subnormal_block_frac": 0.5 * (st_a["subnormal_block_frac"] + st_b["subnormal_block_frac"]),
            "zero_flush_block_frac": 0.5 * (st_a["zero_flush_block_frac"] + st_b["zero_flush_block_frac"]),
            "picked_4_frac": 0.5 * (st_a["picked_4_frac"] + st_b["picked_4_frac"]),
        }
    else:
        # Exact unquantized check path (proves algebraic identity to FP32 machine precision).
        out = torch.bmm(a_far, b_far.transpose(-1, -2))
        if band_w >= 0:
            out = out + torch.bmm(d_a, b_far.transpose(-1, -2))
            out = out + torch.bmm(a_far, d_b.transpose(-1, -2))
            out = out + torch.bmm(d_a, d_b.transpose(-1, -2))
        stats = {"subnormal_block_frac": 0.0, "zero_flush_block_frac": 0.0, "picked_4_frac": 0.0}

    # Exact O(N^2) FP32 rank-5 epilogue for L_A = r_A m^T + m c_A^T, L_B = r_B m^T + m c_B^T.
    if use_rc:
        s_a = torch.einsum("cik,k->ci", e_a, m_f)
        s_b = torch.einsum("cjk,k->cj", e_b, m_f)
        mc_b = torch.einsum("k,ck->c", m_f, c_b)
        mc_a = torch.einsum("k,ck->c", m_f, c_a)
        u = torch.einsum("cik,ck->ci", e_a, c_b) + mc_b.unsqueeze(-1) * r_a
        v = torch.einsum("cjk,ck->cj", e_b, c_a) + mc_a.unsqueeze(-1) * r_b
        gamma = (c_a * c_b).sum(dim=-1)  # [Cc]

        epilogue = (
            m_count * (r_a.unsqueeze(-1) * r_b.unsqueeze(-2))
            + s_a.unsqueeze(-1) * r_b.unsqueeze(-2)
            + r_a.unsqueeze(-1) * s_b.unsqueeze(-2)
            + u.unsqueeze(-1) * m_f.view(1, 1, -1)
            + m_f.view(1, -1, 1) * v.unsqueeze(-2)
            + gamma.view(-1, 1, 1) * (m_f.view(1, -1, 1) * m_f.view(1, 1, -1))
        )
        out = out + epilogue

    valid2d = m1d[:, None] & m1d[None, :]
    out = torch.where(valid2d, out, torch.zeros_like(out))
    return out, stats


# ------------------------------------------------------------------ Outlier Localization & Z Quantization


def measure_polymer_localization(
    x_cnn: torch.Tensor,
    m1d: torch.Tensor,
    *,
    widths: Sequence[int] = BAND_SWEEP_WIDTHS,
    c_chunk: int = 16,
) -> dict[str, Any]:
    """Measure Frobenius energy and extreme outlier (|x| > 10 * median(|x|)) localization for ``[C, N, N]``."""
    c_tot, n, _ = x_cnn.shape
    valid2d = m1d[:, None] & m1d[None, :]
    n_valid = int(valid2d.sum().item())
    if n_valid == 0:
        return {}

    # Estimate global median(|x|) accurately using deterministic strided subsample (up to ~1M elements).
    stride = max(1, (c_tot * n_valid) // 1_000_000)
    sample_parts: list[torch.Tensor] = []
    for c0 in range(0, c_tot, c_chunk):
        c1 = min(c0 + c_chunk, c_tot)
        vals = x_cnn[c0:c1][:, valid2d].abs().to(torch.float32).reshape(-1)[::stride]
        sample_parts.append(vals)
    med_abs = float(torch.median(torch.cat(sample_parts)).item())
    thresh10 = max(10.0 * med_abs, EPS)

    total_e2 = 0.0
    total_out10 = 0
    w_stats: dict[int, dict[str, float]] = {
        w: {"rc_e2": 0.0, "band_e2": 0.0, "far_e2": 0.0, "band_out10": 0.0, "far_out10": 0.0, "far_post_out10": 0.0}
        for w in widths
    }

    idx = torch.arange(n, device=x_cnn.device)
    dist = (idx[:, None] - idx[None, :]).abs()
    m_f = m1d.to(torch.float32)

    for c0 in range(0, c_tot, c_chunk):
        c1 = min(c0 + c_chunk, c_tot)
        xc = torch.where(valid2d, x_cnn[c0:c1].to(torch.float32), torch.zeros(1, device=x_cnn.device))
        total_e2 += float(xc.pow(2).sum().item())
        raw_out = (xc.abs() > thresh10) & valid2d
        total_out10 += int(raw_out.sum().item())

        for w in widths:
            band_m = valid2d & (dist <= w)
            far_m = valid2d & (dist > w)
            r, col, d_b, far_r = polymer_split_2d(xc, m1d, use_rc=True, band_w=w)
            l_rc = torch.where(valid2d, r.unsqueeze(-1) * m_f.view(1, 1, -1) + m_f.view(1, -1, 1) * col.unsqueeze(-2), 0.0)
            st = w_stats[w]
            st["rc_e2"] += float(l_rc.pow(2).sum().item())
            st["band_e2"] += float(d_b.pow(2).sum().item())
            st["far_e2"] += float(far_r.pow(2).sum().item())
            st["band_out10"] += float((raw_out & band_m).sum().item())
            st["far_out10"] += float((raw_out & far_m).sum().item())
            # Outliers remaining in far_r AFTER subtracting (r, c) relative to original 10x median threshold.
            st["far_post_out10"] += float(((far_r.abs() > thresh10) & far_m).sum().item())

    out_by_w: dict[str, Any] = {}
    for w in widths:
        st = w_stats[w]
        band_frac = float(((dist <= w) & valid2d).sum().item()) / max(n_valid, 1)
        out_by_w[f"w{w}"] = {
            "band_entry_frac": round(band_frac, 6),
            "rc_energy_frac": round(st["rc_e2"] / max(total_e2, EPS), 6),
            "band_energy_frac": round(st["band_e2"] / max(total_e2, EPS), 6),
            "far_energy_frac": round(st["far_e2"] / max(total_e2, EPS), 6),
            "raw_out10_in_band_frac": round(st["band_out10"] / max(total_out10, 1), 6),
            "raw_out10_in_far_frac": round(st["far_out10"] / max(total_out10, 1), 6),
            "post_rc_far_out10_vs_raw_frac": round(st["far_post_out10"] / max(total_out10, 1), 6),
        }
    return {
        "median_abs": round(med_abs, 6),
        "thresh10": round(thresh10, 6),
        "total_out10_count": total_out10,
        "total_valid_elements": c_tot * n_valid,
        "by_width": out_by_w,
    }


def _c1a_w0_int4_quant_dequant_chunk(xc: torch.Tensor, m1d: torch.Tensor) -> torch.Tensor:
    """Emulate Gate 80 ``c1a`` (channel mean peel + exact ``diag_1d`` W=0 + 16x16 INT4) on ``[Cc, N, N]``."""
    cc, n, _ = xc.shape
    valid2d = m1d[:, None] & m1d[None, :]
    idx = torch.arange(n, device=xc.device)
    diag = valid2d & (idx[:, None] == idx[None, :])
    off = valid2d & ~diag
    xf = torch.where(valid2d, xc.to(torch.float32), torch.zeros(1, device=xc.device))
    n_off = max(float(off.sum().item()), 1.0)
    mu = (xf * off.to(torch.float32)).sum(dim=(-2, -1), keepdim=True) / n_off
    centered = torch.where(off, xf - mu, torch.zeros_like(xf))

    pad = (16 - (n % 16)) % 16
    cp = torch.nn.functional.pad(centered, (0, pad, 0, pad)) if pad else centered
    nt = cp.shape[-1] // 16
    tiles = cp.reshape(cc, nt, 16, nt, 16)
    amax = tiles.abs().amax(dim=(2, 4), keepdim=True)
    scale = (amax / 7.0).clamp(min=1e-7, max=65504.0).to(torch.float16).to(torch.float32)
    q = torch.where(amax > 0.0, torch.round(tiles / scale).clamp(-7.0, 7.0), torch.zeros_like(tiles))
    dq = (q * scale).reshape(cc, nt * 16, nt * 16)[:, :n, :n]
    recon = torch.where(off, dq + mu, torch.zeros_like(xf))
    return torch.where(diag, xf.to(torch.bfloat16).to(torch.float32), recon)


def analyze_pair_z_polymer(
    z_nnc: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    backend: str = "torch",
    c_chunk: int = 16,
) -> dict[str, Any]:
    """Compare 7 forward-read compression schemes on persistent pair grid ``Z [N, N, C]``."""
    n, _, c_tot = z_nnc.shape
    m1d = _valid_1d_mask(pair_mask)
    valid2d = m1d[:, None] & m1d[None, :]
    idx = torch.arange(n, device=z_nnc.device)
    dist = (idx[:, None] - idx[None, :]).abs()
    strata = {
        "all": valid2d,
        "cov12": valid2d & ((dist == 1) | (dist == 2)),
        "local3_16": valid2d & (dist >= 3) & (dist <= 16),
        "far_gt32": valid2d & (dist > 32),
    }

    z_cnn = z_nnc.permute(2, 0, 1).contiguous()  # [C, N, N]
    loc = measure_polymer_localization(z_cnn, m1d, widths=BAND_SWEEP_WIDTHS, c_chunk=c_chunk)

    # Precompute reference energy per stratum and GPU-only MXFP8 direct read baseline.
    ref_e2 = {k: 0.0 for k in strata}
    err_e2: dict[str, dict[str, float]] = {s: {k: 0.0 for k in strata} for s in Z_SCHEMES}
    nvfp4_meta: dict[str, dict[str, float]] = {
        s: {"sub_sum": 0.0, "zf_sum": 0.0, "p4_sum": 0.0, "chunks": 0.0} for s in Z_SCHEMES
    }

    # Shipping GPU-only MXFP8 direct read (Gate 83 winner) computed in row bands.
    hi_b, lo_b = RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
    eff_be = backend if z_nnc.is_cuda else "torch"
    z_mxfp8_rec = torch.empty_like(z_nnc, dtype=torch.bfloat16)
    band_rows = 256
    for r0 in range(0, n, band_rows):
        r1 = min(r0 + band_rows, n)
        b_in = torch.where(valid2d[r0:r1].unsqueeze(-1), z_nnc[r0:r1].to(torch.bfloat16), torch.zeros(1, device=z_nnc.device, dtype=torch.bfloat16)).contiguous()
        hi_buf = torch.empty((r1 - r0, n, hi_b), device=z_nnc.device, dtype=torch.uint8)
        lo_buf = torch.empty((r1 - r0, n, lo_b), device=z_nnc.device, dtype=torch.uint8)
        pack_residual_pair_band(b_in, hi_buf, lo_buf, fmt="mxfp8_i4lo", backend=eff_be)
        unpack_residual_pair_hi_band(hi_buf, out=z_mxfp8_rec[r0:r1], fmt="mxfp8_i4lo", backend=eff_be)
        del b_in, hi_buf, lo_buf
    z_mxfp8_cnn = z_mxfp8_rec.permute(2, 0, 1).contiguous()
    del z_mxfp8_rec

    m_f = m1d.to(torch.float32)
    for c0 in range(0, c_tot, c_chunk):
        c1 = min(c0 + c_chunk, c_tot)
        xc = torch.where(valid2d, z_cnn[c0:c1].to(torch.float32), torch.zeros(1, device=z_cnn.device))
        for sk, sm in strata.items():
            ref_e2[sk] += float(xc[:, sm].pow(2).sum().item())

        ch_amax = xc.abs().amax(dim=(-2, -1))
        # 1 & 2: raw NVFP4 / raw 4/6
        for sname, use46 in (("z_raw_nvfp4", False), ("z_raw_46", True)):
            dq, st = quantize_dequant_nvfp4(xc, global_amax=ch_amax, four_over_six=use46)
            dq = torch.where(valid2d, dq, torch.zeros_like(dq))
            for sk, sm in strata.items():
                err_e2[sname][sk] += float((dq[:, sm] - xc[:, sm]).pow(2).sum().item())
            nvfp4_meta[sname]["sub_sum"] += st["subnormal_block_frac"]
            nvfp4_meta[sname]["zf_sum"] += st["zero_flush_block_frac"]
            nvfp4_meta[sname]["p4_sum"] += st["picked_4_frac"]
            nvfp4_meta[sname]["chunks"] += 1.0

        # 3: c1a W=0 INT4
        dq_c1a = _c1a_w0_int4_quant_dequant_chunk(xc, m1d)
        for sk, sm in strata.items():
            err_e2["z_c1a_w0_int4"][sk] += float((dq_c1a[:, sm] - xc[:, sm]).pow(2).sum().item())

        # 4, 5, 6: Polymer L + B(W) + 4/6 NVFP4
        for sname, bw in (("z_lbr_w2_46", 2), ("z_lbr_w16_46", 16), ("z_lbr_w32_46", 32)):
            r, col, d_b, far_r = polymer_split_2d(xc, m1d, use_rc=True, band_w=bw)
            far_amax = far_r.abs().amax(dim=(-2, -1))
            far_q, st = quantize_dequant_nvfp4(far_r, global_amax=far_amax, four_over_six=True)
            l_rc = r.unsqueeze(-1) * m_f.view(1, 1, -1) + m_f.view(1, -1, 1) * col.unsqueeze(-2)
            recon = torch.where(valid2d, l_rc + d_b.to(torch.bfloat16).to(torch.float32) + far_q, torch.zeros_like(xc))
            for sk, sm in strata.items():
                err_e2[sname][sk] += float((recon[:, sm] - xc[:, sm]).pow(2).sum().item())
            nvfp4_meta[sname]["sub_sum"] += st["subnormal_block_frac"]
            nvfp4_meta[sname]["zf_sum"] += st["zero_flush_block_frac"]
            nvfp4_meta[sname]["p4_sum"] += st["picked_4_frac"]
            nvfp4_meta[sname]["chunks"] += 1.0

        # 7: GPU-only MXFP8 hi
        dq_mx = torch.where(valid2d, z_mxfp8_cnn[c0:c1].to(torch.float32), torch.zeros_like(xc))
        for sk, sm in strata.items():
            err_e2["z_mxfp8_hi"][sk] += float((dq_mx[:, sm] - xc[:, sm]).pow(2).sum().item())

    del z_mxfp8_cnn, z_cnn
    schemes_out: dict[str, Any] = {}
    for sname in Z_SCHEMES:
        entry: dict[str, Any] = {
            f"rel_rmse_{sk}": round(math.sqrt(err_e2[sname][sk] / max(ref_e2[sk], EPS)), 6) for sk in strata
        }
        nc = nvfp4_meta[sname]["chunks"]
        if nc > 0:
            entry["subnormal_block_frac"] = round(nvfp4_meta[sname]["sub_sum"] / nc, 6)
            entry["zero_flush_block_frac"] = round(nvfp4_meta[sname]["zf_sum"] / nc, 6)
            entry["picked_4_frac"] = round(nvfp4_meta[sname]["p4_sum"] / nc, 6)
        schemes_out[sname] = entry

    return {"localization": loc, "schemes": schemes_out}


# ------------------------------------------------------------------ TriMul 9-Way Ablation


@torch.no_grad()
def project_trimul_operands(
    act_nnc: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    outgoing: bool,
    fast_variance: bool,
    row_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact official Stage-1 ``(a_cnn, b_cnn)`` of shape ``[C, N, N]`` (BF16) in row bands."""
    n, _, c = act_nnc.shape
    a_out = torch.empty((c, n, n), device=act_nnc.device, dtype=torch.bfloat16)
    b_out = torch.empty((c, n, n), device=act_nnc.device, dtype=torch.bfloat16)
    glu = torch.stack([w.w_gate, w.w_projection], dim=1)  # [C, 2, 2C]
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        x_band = layer_norm(act_nnc[r0:r1], w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        p = gated_linear_unit(x_band, glu, "sigmoid") * pair_mask[r0:r1, :, None].to(act_nnc.dtype)
        # p is [R, N, 2C] -> [R, N, C, 2]
        p = p.reshape(r1 - r0, n, c, 2)
        a_out[:, r0:r1, :] = p[..., 0].permute(2, 0, 1).to(torch.bfloat16)
        b_out[:, r0:r1, :] = p[..., 1].permute(2, 0, 1).to(torch.bfloat16)
    if not outgoing:
        # Incoming: einsum("ckj,cki->cij", a, b) == einsum("cik,cjk->cij", b.T, a.T)
        a_t = b_out.transpose(-1, -2).contiguous()
        b_t = a_out.transpose(-1, -2).contiguous()
        return a_t, b_t
    return a_out, b_out


@torch.no_grad()
def analyze_trimul_polymer(
    act_nnc: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    outgoing: bool,
    fast_variance: bool,
    rht16: torch.Tensor,
    c_chunk: int = 8,
) -> dict[str, Any]:
    """Run exact localization + 9-way NVFP4 TriMul ablation on ``O_c`` and ``center_norm(O_c)``."""
    n, _, c_tot = act_nnc.shape
    m1d = _valid_1d_mask(pair_mask)
    valid2d = m1d[:, None] & m1d[None, :]
    a_cnn, b_cnn = project_trimul_operands(
        act_nnc, pair_mask, w, outgoing=outgoing, fast_variance=fast_variance
    )

    loc_a = measure_polymer_localization(a_cnn, m1d, widths=BAND_SWEEP_WIDTHS, c_chunk=max(c_chunk, 16))
    a_global_amax = float(a_cnn.abs().amax().item())
    b_global_amax = float(b_cnn.abs().amax().item())

    # Reference FP32 contraction (stored in BF16 [N, N, C] for center_norm parity).
    o_ref_nnc = torch.empty((n, n, c_tot), device=act_nnc.device, dtype=torch.bfloat16)
    ref_raw_e2 = 0.0
    for c0 in range(0, c_tot, c_chunk):
        c1 = min(c0 + c_chunk, c_tot)
        oc = torch.bmm(a_cnn[c0:c1].to(torch.float32), b_cnn[c0:c1].to(torch.float32).transpose(-1, -2))
        oc = torch.where(valid2d, oc, torch.zeros_like(oc))
        ref_raw_e2 += float(oc.pow(2).sum().item())
        o_ref_nnc[:, :, c0:c1] = oc.permute(1, 2, 0).to(torch.bfloat16)
        del oc

    # Compute center_norm(O_ref) in row bands to avoid large FP32 temporaries.
    cn_ref = torch.empty_like(o_ref_nnc)
    cn_ref_e2 = 0.0
    for r0 in range(0, n, 256):
        r1 = min(r0 + 256, n)
        cn = layer_norm(o_ref_nnc[r0:r1], w.center_scale, w.center_offset, fast_variance=fast_variance)
        cn = torch.where(valid2d[r0:r1].unsqueeze(-1), cn, torch.zeros_like(cn))
        cn_ref[r0:r1] = cn.to(torch.bfloat16)
        cn_ref_e2 += float(cn.to(torch.float32).pow(2).sum().item())

    ablations_out: dict[str, Any] = {}
    o_cand_nnc = torch.empty_like(o_ref_nnc)

    for name, cfg in TRIMUL_ABLATIONS:
        raw_err_e2 = 0.0
        sub_sum, zf_sum, p4_sum, n_ch = 0.0, 0.0, 0.0, 0
        for c0 in range(0, c_tot, c_chunk):
            c1 = min(c0 + c_chunk, c_tot)
            oc, st = polymer_bilinear_contract_chunk(
                a_cnn[c0:c1],
                b_cnn[c0:c1],
                m1d,
                use_rc=bool(cfg["use_rc"]),
                band_w=int(cfg["band_w"]),
                quantize_far=True,
                per_channel=bool(cfg["per_channel"]),
                a_global_amax=a_global_amax,
                b_global_amax=b_global_amax,
                four_over_six=bool(cfg["four_over_six"]),
                rht16=rht16 if bool(cfg["rht16"]) else None,
            )
            ref_c = o_ref_nnc[:, :, c0:c1].permute(2, 0, 1).to(torch.float32)
            raw_err_e2 += float((oc - ref_c).pow(2).sum().item())
            o_cand_nnc[:, :, c0:c1] = oc.permute(1, 2, 0).to(torch.bfloat16)
            sub_sum += st["subnormal_block_frac"]
            zf_sum += st["zero_flush_block_frac"]
            p4_sum += st["picked_4_frac"]
            n_ch += 1
            del oc, ref_c

        cn_err_e2 = 0.0
        cn_max_abs = 0.0
        for r0 in range(0, n, 256):
            r1 = min(r0 + 256, n)
            cn_c = layer_norm(o_cand_nnc[r0:r1], w.center_scale, w.center_offset, fast_variance=fast_variance)
            cn_c = torch.where(valid2d[r0:r1].unsqueeze(-1), cn_c, torch.zeros_like(cn_c))
            diff = (cn_c.to(torch.float32) - cn_ref[r0:r1].to(torch.float32)).abs()
            cn_err_e2 += float(diff.pow(2).sum().item())
            cur_max = float(diff.max().item())
            if cur_max > cn_max_abs:
                cn_max_abs = cur_max

        ablations_out[name] = {
            "rel_rmse_raw": round(math.sqrt(raw_err_e2 / max(ref_raw_e2, EPS)), 6),
            "rel_rmse_cnorm": round(math.sqrt(cn_err_e2 / max(cn_ref_e2, EPS)), 6),
            "max_abs_cnorm": round(cn_max_abs, 6),
            "subnormal_block_frac": round(sub_sum / max(n_ch, 1), 6),
            "zero_flush_block_frac": round(zf_sum / max(n_ch, 1), 6),
            "picked_4_frac": round(p4_sum / max(n_ch, 1), 6),
        }

    del a_cnn, b_cnn, o_ref_nnc, cn_ref, o_cand_nnc
    return {
        "orientation": "outgoing" if outgoing else "incoming",
        "a_localization": loc_a,
        "ablations": ablations_out,
    }


# ------------------------------------------------------------------ Pass/Kill Decision Evaluator


def evaluate_gate84_verdict(cells: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Gate 84 Probe A hard kill gates across all measured cells."""
    if not cells:
        return {"verdict": "INCOMPLETE", "go_l3": False, "reason": "no cells measured", "per_cell": {}}

    per_cell: dict[str, Any] = {}
    all_pass = True
    for ck, cdata in sorted(cells.items()):
        blocks = cdata.get("blocks") or []
        if not blocks:
            all_pass = False
            per_cell[ck] = {"pass": False, "reason": "no blocks captured"}
            continue

        raw_rmses = [b["trimul_out"]["ablations"]["raw_global_nvfp4"]["rel_rmse_cnorm"] for b in blocks]
        perch_rmses = [b["trimul_out"]["ablations"]["per_ch_nvfp4"]["rel_rmse_cnorm"] for b in blocks]
        w16_rmses = [b["trimul_out"]["ablations"]["lbr_w16_46_rht16"]["rel_rmse_cnorm"] for b in blocks]
        w32_rmses = [b["trimul_out"]["ablations"]["lbr_w32_46_rht16"]["rel_rmse_cnorm"] for b in blocks]
        w16_sub = [b["trimul_out"]["ablations"]["lbr_w16_46_rht16"]["subnormal_block_frac"] for b in blocks]
        w32_sub = [b["trimul_out"]["ablations"]["lbr_w32_46_rht16"]["subnormal_block_frac"] for b in blocks]
        z_c1a_cov = [b["pair_z"]["schemes"]["z_c1a_w0_int4"]["rel_rmse_cov12"] for b in blocks]
        z_w16_cov = [b["pair_z"]["schemes"]["z_lbr_w16_46"]["rel_rmse_cov12"] for b in blocks]
        z_w16_far = [b["pair_z"]["schemes"]["z_lbr_w16_46"]["rel_rmse_far_gt32"] for b in blocks]
        z_c1a_far = [b["pair_z"]["schemes"]["z_c1a_w0_int4"]["rel_rmse_far_gt32"] for b in blocks]
        z_mxfp8_far = [b["pair_z"]["schemes"]["z_mxfp8_hi"]["rel_rmse_far_gt32"] for b in blocks]
        z_out_far32 = [b["pair_z"]["localization"]["by_width"]["w32"]["post_rc_far_out10_vs_raw_frac"] for b in blocks]

        med_raw = statistics.median(raw_rmses)
        med_perch = statistics.median(perch_rmses)
        med_w16 = statistics.median(w16_rmses)
        med_w32 = statistics.median(w32_rmses)
        best_lbr = min(med_w16, med_w32)
        gain_vs_raw = med_raw / max(best_lbr, EPS)
        gain_vs_perch = med_perch / max(best_lbr, EPS)
        max_sub = min(max(w16_sub), max(w32_sub))
        med_z_out_far = statistics.median(z_out_far32)

        trimul_gain_ok = (gain_vs_raw >= 3.0) and (best_lbr < med_perch)
        underflow_ok = max_sub < 0.001
        outlier_loc_ok = med_z_out_far < 0.50
        z_cov_ok = statistics.median(z_w16_cov) < 0.005  # exact BF16 inside band (~0.002 BF16 rounding)
        cell_pass = bool(trimul_gain_ok and underflow_ok and outlier_loc_ok and z_cov_ok)
        if not cell_pass:
            all_pass = False

        per_cell[ck] = {
            "pass": cell_pass,
            "trimul_cnorm_med_raw_global": round(med_raw, 6),
            "trimul_cnorm_med_per_ch": round(med_perch, 6),
            "trimul_cnorm_med_lbr_w16_46_rht16": round(med_w16, 6),
            "trimul_cnorm_med_lbr_w32_46_rht16": round(med_w32, 6),
            "gain_vs_raw_global_x": round(gain_vs_raw, 3),
            "gain_vs_per_ch_x": round(gain_vs_perch, 3),
            "max_subnormal_block_frac": round(max_sub, 6),
            "z_post_rc_far32_out10_frac": round(med_z_out_far, 6),
            "z_cov12_rmse_c1a_vs_lbr16": [round(statistics.median(z_c1a_cov), 6), round(statistics.median(z_w16_cov), 6)],
            "z_far_rmse_c1a_lbr16_mxfp8": [
                round(statistics.median(z_c1a_far), 6),
                round(statistics.median(z_w16_far), 6),
                round(statistics.median(z_mxfp8_far), 6),
            ],
            "checks": {
                "trimul_gain_ge_3x_and_beats_perch": trimul_gain_ok,
                "underflow_lt_0p1pct": underflow_ok,
                "z_far32_outliers_lt_50pct": outlier_loc_ok,
                "z_covalent_band_exact_bf16": z_cov_ok,
            },
        }

    return {
        "gate": "gate84_polymer_4bit_probe",
        "verdict": "GO_L3_POLYMER_4B" if all_pass else "KILL_OR_REFINE_POLYMER_4B",
        "go_l3": all_pass,
        "per_cell": per_cell,
    }


def render_gate84_report(doc: Mapping[str, Any]) -> str:
    verdict = doc.get("verdict") or {}
    lines = [
        "# Gate 84 (Probe A): Polymer-Physics L + B + Q_4(R) + Four Over Six + Spatial RHT-16",
        "",
        f"- Commit: `{doc.get('commit')}`  Host: `{doc.get('hostname')}`  GPU: `{doc.get('gpu_name')}`",
        f"- Verdict: **{verdict.get('verdict')}** (`go_l3={verdict.get('go_l3')}`)",
        "",
        "## 1. TriMul `center_norm(O)` Relative RMSE Across 9 NVFP4 Ablations (Median Across Probed Blocks)",
        "",
        "| Cell | raw_glob | per_ch | +4/6 | +4/6+RHT16 | +(r,c)+4/6 | +W0+4/6 | +W16+4/6 | +W16+4/6+RHT16 | +W32+4/6+RHT16 | Gain vs glob |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ck, cdata in sorted((doc.get("cells") or {}).items()):
        blocks = cdata.get("blocks") or []
        if not blocks:
            continue
        vals = [
            statistics.median([b["trimul_out"]["ablations"][nm]["rel_rmse_cnorm"] for b in blocks])
            for nm, _ in TRIMUL_ABLATIONS
        ]
        gain = vals[0] / max(min(vals[-2], vals[-1]), EPS)
        row = " | ".join(f"{v:.4f}" for v in vals)
        lines.append(f"| `{ck}` | {row} | **{gain:.2f}x** |")

    lines.extend(
        [
            "",
            "## 2. Persistent Pair State `Z` 4-Bit vs. MXFP8 Forward-Read RMSE (Median Across Probed Blocks)",
            "",
            "| Cell | Scheme | All RMSE | Cov12 (`|i-j| in {1,2}`) | Local `3..16` | Far `>32` | Subnormal Blk% |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ck, cdata in sorted((doc.get("cells") or {}).items()):
        blocks = cdata.get("blocks") or []
        if not blocks:
            continue
        for sname in Z_SCHEMES:
            r_all = statistics.median([b["pair_z"]["schemes"][sname]["rel_rmse_all"] for b in blocks])
            r_cov = statistics.median([b["pair_z"]["schemes"][sname]["rel_rmse_cov12"] for b in blocks])
            r_loc = statistics.median([b["pair_z"]["schemes"][sname]["rel_rmse_local3_16"] for b in blocks])
            r_far = statistics.median([b["pair_z"]["schemes"][sname]["rel_rmse_far_gt32"] for b in blocks])
            sub_vals = [b["pair_z"]["schemes"][sname].get("subnormal_block_frac") for b in blocks]
            sub_s = f"{100.0 * statistics.median(sub_vals):.3f}%" if all(v is not None for v in sub_vals) else "—"
            lines.append(f"| `{ck}` | `{sname}` | {r_all:.4f} | {r_cov:.4f} | {r_loc:.4f} | {r_far:.4f} | {sub_s} |")

    lines.extend(["", "## 3. Kill-Gate Summary", ""])
    for ck, pc in sorted((verdict.get("per_cell") or {}).items()):
        lines.append(
            f"- `{ck}`: pass=`{pc.get('pass')}`, gain_vs_raw=`{pc.get('gain_vs_raw_global_x')}x`, "
            f"gain_vs_perch=`{pc.get('gain_vs_per_ch_x')}x`, max_subnormal=`{pc.get('max_subnormal_block_frac')}`, "
            f"z_far32_out10=`{pc.get('z_post_rc_far32_out10_frac')}`, checks=`{pc.get('checks')}`"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Stage: op-probe (Live AF3 / Boltz-2 GPU)


def _select_probe_blocks(num_blocks: int, n_samples: int = 5) -> list[int]:
    if num_blocks <= n_samples:
        return list(range(num_blocks))
    return sorted({int(round(i * (num_blocks - 1) / (n_samples - 1))) for i in range(n_samples)})


def run_stage_op_probe(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
) -> dict[str, Any]:
    if args.out is None:
        raise ValueError("--out is required for --stage op-probe")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    recycles_map = gate80.parse_recycles_map(int(args.recycles), args.recycles_map, models)
    rht16 = make_rht16_matrix(device=device, seed=8401)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    doc: dict[str, Any] = {
        "gate": "gate84_polymer_4bit_probe",
        "stage": "op-probe",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "backend": args.backend,
        "allocator": allocator_in_effect(),
        "seed": int(args.seed),
        "recycles_map": recycles_map,
        "cells": {},
    }

    for model_name in models:
        args.model = model_name
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        recycles_req = int(recycles_map[model_name])

        for case in cases:
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                continue
            cell_key = f"{model_name}/{case.name}"
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

            orig_pf_stack = trunk_gpu.pairformer_stack
            pass_counter = {"idx": -1}
            block_records: list[dict[str, Any]] = []

            @torch.no_grad()
            def _probe_pf_stack(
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
                if len(blocks) < gate79.MAIN_TRUNK_MIN_BLOCKS:
                    return orig_pf_stack(
                        blocks, pair, single, pair_mask, seq_mask,
                        policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                    )
                pass_counter["idx"] += 1
                if pass_counter["idx"] < recycles_req:
                    return orig_pf_stack(
                        blocks, pair, single, pair_mask, seq_mask,
                        policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                    )

                act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
                s_act = (
                    trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
                    if single is not None
                    else None
                )
                probe_ids = _select_probe_blocks(len(blocks), int(args.probe_blocks))
                mid_id = probe_ids[len(probe_ids) // 2]

                for b_idx, blk in enumerate(blocks):
                    if b_idx in probe_ids:
                        z_rec = analyze_pair_z_polymer(
                            act, pair_mask, backend=policy.backend, c_chunk=int(args.c_chunk)
                        )
                        tm_out_rec = analyze_trimul_polymer(
                            act,
                            pair_mask,
                            blk.pair.triangle_multiplication_outgoing,
                            outgoing=True,
                            fast_variance=conventions.triangle_multiplication_fast_variance,
                            rht16=rht16,
                            c_chunk=int(args.c_chunk),
                        )
                        tm_in_rec = None
                        if b_idx == mid_id:
                            tm_in_rec = analyze_trimul_polymer(
                                act,
                                pair_mask,
                                blk.pair.triangle_multiplication_incoming,
                                outgoing=False,
                                fast_variance=conventions.triangle_multiplication_fast_variance,
                                rht16=rht16,
                                c_chunk=int(args.c_chunk),
                            )
                        block_records.append(
                            {
                                "block_idx": b_idx,
                                "pair_z": z_rec,
                                "trimul_out": tm_out_rec,
                                "trimul_in": tm_in_rec,
                            }
                        )
                        print(
                            f"[gate84] {cell_key} blk={b_idx}: "
                            f"TriMul cnorm raw={tm_out_rec['ablations']['raw_global_nvfp4']['rel_rmse_cnorm']:.4f} "
                            f"perch={tm_out_rec['ablations']['per_ch_nvfp4']['rel_rmse_cnorm']:.4f} "
                            f"4/6={tm_out_rec['ablations']['per_ch_46']['rel_rmse_cnorm']:.4f} "
                            f"w16+4/6+rht={tm_out_rec['ablations']['lbr_w16_46_rht16']['rel_rmse_cnorm']:.4f} | "
                            f"Z cov12 c1a={z_rec['schemes']['z_c1a_w0_int4']['rel_rmse_cov12']:.4f} "
                            f"lbr16={z_rec['schemes']['z_lbr_w16_46']['rel_rmse_cov12']:.4f} "
                            f"far lbr16={z_rec['schemes']['z_lbr_w16_46']['rel_rmse_far_gt32']:.4f} "
                            f"mxfp8={z_rec['schemes']['z_mxfp8_hi']['rel_rmse_far_gt32']:.4f}",
                            flush=True,
                        )
                        if b_idx == probe_ids[-1]:
                            raise gate80._StopAfterPairformer()

                    # Advance state exactly with standard trunk_gpu ops.
                    trunk_gpu.triangle_multiplication(
                        blk.pair.triangle_multiplication_outgoing, act, pair_mask,
                        outgoing=True, policy=policy, conventions=conventions,
                    )
                    trunk_gpu.triangle_multiplication(
                        blk.pair.triangle_multiplication_incoming, act, pair_mask,
                        outgoing=False, policy=policy, conventions=conventions,
                    )
                    trunk_gpu.triangle_attention(
                        blk.pair.triangle_attention_starting, act, pair_mask,
                        transpose=False, policy=policy, conventions=conventions,
                    )
                    trunk_gpu.triangle_attention(
                        blk.pair.triangle_attention_ending, act, pair_mask,
                        transpose=True, policy=policy, conventions=conventions,
                    )
                    trunk_gpu.transition(blk.pair.pair_transition, act, policy, conventions)
                    if s_act is not None:
                        s_act = gate79._run_single_track_block(
                            blk, act, s_act, seq_mask, policy, conventions, extra_logit_bias
                        )
                raise gate80._StopAfterPairformer()

            with _patched_attrs([(trunk_gpu, "pairformer_stack", _probe_pf_stack)]), contextlib.suppress(
                gate80._StopAfterPairformer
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

            wall_s = round(time.perf_counter() - t0, 2)
            peak_alloc = (
                round(float(torch.cuda.max_memory_allocated(device)) / gate70.GIB, 4)
                if device.type == "cuda"
                else None
            )
            doc["cells"][cell_key] = {
                "model": model_name,
                "case": case.name,
                "tokens": int(tokens_actual),
                "recycles": recycles_req,
                "wall_s": wall_s,
                "peak_allocated_gib": peak_alloc,
                "blocks": block_records,
            }
            doc["verdict"] = evaluate_gate84_verdict(doc["cells"])
            bench_driver._write_json_atomic(args.out / "gate84_polymer_probe_summary.json", doc)
            (args.out / "gate84_polymer_probe_report.md").write_text(render_gate84_report(doc), encoding="utf-8")

            del batch
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del params, config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    doc["verdict"] = evaluate_gate84_verdict(doc["cells"])
    bench_driver._write_json_atomic(args.out / "gate84_polymer_probe_summary.json", doc)
    (args.out / "gate84_polymer_probe_report.md").write_text(render_gate84_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (CPU-Safe Self-Tests)


def run_stage_check() -> dict[str, Any]:
    """Verify exact L+B+R algebraic identity, RHT-16 orthogonality, 4/6 MSE improvement, and padded tails."""
    gen = torch.Generator(device="cpu").manual_seed(8402)
    n, n_valid, cc = 37, 31, 4
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    valid2d = m1d[:, None] & m1d[None, :]

    # Synthetic polymer matrix with rank-2 row/col DC + strong local band + smooth far-field.
    row_dc = torch.randn((cc, n, 1), generator=gen) * 5.0
    col_dc = torch.randn((cc, 1, n), generator=gen) * 5.0
    idx = torch.arange(n)
    dist = (idx[:, None] - idx[None, :]).abs()
    diag_spike = torch.where(dist <= 2, torch.randn((cc, n, n), generator=gen) * 40.0, 0.0)
    far_noise = torch.randn((cc, n, n), generator=gen) * 0.5

    a = torch.where(valid2d, row_dc + col_dc + diag_spike + far_noise, 0.0)
    b = torch.where(valid2d, -0.5 * row_dc + 0.8 * col_dc + diag_spike * 0.6 + torch.randn((cc, n, n), generator=gen) * 0.5, 0.0)
    ref = torch.where(valid2d, torch.bmm(a, b.transpose(-1, -2)), 0.0)

    # 1. Exact algebraic identity (unquantized) for W in {-1, 0, 4, 16}.
    identity_max_rel: dict[str, float] = {}
    ref_norm = float(ref.norm().item())
    for bw in (-1, 0, 4, 16):
        got, _ = polymer_bilinear_contract_chunk(
            a, b, m1d, use_rc=True, band_w=bw, quantize_far=False, per_channel=True,
            a_global_amax=1.0, b_global_amax=1.0, four_over_six=False, rht16=None,
        )
        identity_max_rel[f"w{bw}"] = float((got - ref).norm().item() / max(ref_norm, EPS))

    # 2. RHT-16 orthogonality check.
    rht16 = make_rht16_matrix(device=torch.device("cpu"), seed=8401)
    rht_err = float((rht16 @ rht16.T - torch.eye(16)).abs().max().item())

    # 3. Four Over Six strictly <= standard max-6 MSE on random Gaussian tensor.
    x_g = torch.randn((64, 128), generator=gen)
    gmax = float(x_g.abs().amax().item())
    dq6, _ = quantize_dequant_nvfp4(x_g, global_amax=gmax, four_over_six=False)
    dq46, st46 = quantize_dequant_nvfp4(x_g, global_amax=gmax, four_over_six=True)
    mse6 = float((x_g - dq6).pow(2).mean().item())
    mse46 = float((x_g - dq46).pow(2).mean().item())

    # 4. Polymer L+B+4/6+RHT16 beats raw global NVFP4 cleanly on synthetic polymer matrix.
    raw_o, _ = polymer_bilinear_contract_chunk(
        a, b, m1d, use_rc=False, band_w=-1, quantize_far=True, per_channel=False,
        a_global_amax=float(a.abs().amax().item()), b_global_amax=float(b.abs().amax().item()),
        four_over_six=False, rht16=None,
    )
    lbr_o, _ = polymer_bilinear_contract_chunk(
        a, b, m1d, use_rc=True, band_w=4, quantize_far=True, per_channel=True,
        a_global_amax=1.0, b_global_amax=1.0, four_over_six=True, rht16=rht16,
    )
    raw_rel = float((raw_o - ref).norm().item() / max(ref_norm, EPS))
    lbr_rel = float((lbr_o - ref).norm().item() / max(ref_norm, EPS))

    passed = bool(
        all(v < 1e-5 for v in identity_max_rel.values())
        and rht_err < 1e-6
        and mse46 <= mse6
        and st46["picked_4_frac"] > 0.0
        and lbr_rel < raw_rel * 0.2
    )
    return {
        "gate": "gate84_check",
        "passed": passed,
        "identity_max_rel": {k: round(v, 9) for k, v in identity_max_rel.items()},
        "rht16_orth_err": round(rht_err, 9),
        "gaussian_mse_6_vs_46": [round(mse6, 6), round(mse46, 6)],
        "gaussian_picked_4_frac": round(st46["picked_4_frac"], 4),
        "synthetic_polymer_rel_rmse_raw_vs_lbr": [round(raw_rel, 6), round(lbr_rel, 6)],
    }


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="2k_30gd,4k_10fd")
    p.add_argument("--recycles", type=int, default=3)
    p.add_argument("--recycles-map", default="af3:3,boltz2:3")
    p.add_argument("--probe-blocks", type=int, default=5)
    p.add_argument("--c-chunk", type=int, default=8)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        res = run_stage_check()
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    cases = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)
    doc = run_stage_op_probe(args, models, cases)
    v = doc["verdict"]
    print(
        f"[gate84-op-probe] complete -> {args.out / 'gate84_polymer_probe_summary.json'} "
        f"(verdict={v['verdict']}, go_l3={v['go_l3']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
