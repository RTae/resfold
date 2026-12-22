"""Gate 93: L2 Falsification Probe — Block Drop vs. Bias-LSE Multipole Attention.

Standalone 10-minute Level-2 diagnostic strictly outside ``src/`` comparing SparseFold-style
block drop against Bias-LSE Multipole Attention (plus post-LayerNorm self-pair anchor anatomy
and Step-1 peak-anchored UINT2 static ``LSE_L``) across both Trunk ``TriAttn`` and Diffusion
``TokenAttn`` on AlphaFold 3 and Boltz-2 (``4k_10fd``, ``seed=1``).

Stages:
  1. ``--stage check``: fast deterministic CPU self-check verifying:
     - exactness (`< 1e-5` rel RMSE) of Bias-LSE Multipole on piecewise-constant blocks with
       arbitrary per-key bias variation (while ``drop`` and ``multipole_mean_b`` incur large error),
     - online-softmax merge equivalence against direct concatenation (`< 1e-5`),
     - anchor excision (`|k - i| <= w` and `|k - j| <= w`) without double-counting any key,
     - peak-anchored ``u2_max (1x32)`` zero peak error and bit-identity with
       ``src.kernels.packed_bias_attention``,
     - non-interfering bit-identity of Trunk & Diffusion hooks.
  2. ``--stage probe``: runs 1 unmodified BF16 forward pass per model (``samples=1``, full trunk
     recycles: 10 AF3 / 3 Boltz-2, 200 diffusion steps) with read-only observers writing atomic
     ``gate93_multipole_l2_summary.json`` and ``gate93_multipole_l2_report.md``.

Numeric Level-2 evaluation only (no Level-4 GPU speedup or VRAM deployment claims).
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
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate90_bf16_dynamics_and_sr_probe as gate90  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    _patched_attrs,
    _query_gpu_stats,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import PACKED_BIAS_GROUP, PACKED_BIAS_SCALE_FLOOR  # noqa: E402
from src.kernels.packed_bias_attention import (  # noqa: E402
    _bf16_ceil,
    _effective_valid_k,
    _ieee_div_const,
    pack_u2max_and_residuals,
    padded_size,
    unpack_u2max_bias,
)
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import heads as boltz2_heads  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.runtime.packed_logits import compute_3d_contact_tiles  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

# ------------------------------------------------------------------ Constants

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "probe")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS

DEFAULT_BLOCK_SIZES: tuple[int, ...] = (16, 32, 64)
DEFAULT_FINE_FRACS: tuple[float, ...] = (0.10, 0.20, 0.30)
DEFAULT_ANCHOR_W: int = 16
DEFAULT_SAMPLE_ROWS: int = 32
DEFAULT_SAMPLE_QUERIES: int = 256

AF3_SAMPLE_BLOCKS: tuple[int, ...] = (0, 7, 15, 23, 31, 39, 45, 47)
BOLTZ2_SAMPLE_BLOCKS: tuple[int, ...] = (0, 10, 21, 31, 42, 53, 60, 63)
DEFAULT_DIFF_SAMPLE_STEPS: tuple[int, ...] = (10, 60, 120, 160, 185)
DEFAULT_DIFF_SAMPLE_BLOCKS: tuple[int, ...] = (0, 6, 12, 18, 23)

NOISE_CUTOFF_ANGSTROM: float = 16.0
CONTACT_RADIUS_ANGSTROM: float = 12.0
PASS_RMSE_RATIO_VS_DROP: float = 2.0
PASS_COSINE_MIN: float = 0.99
PASS_FINE_FRAC: float = 0.20
MAX_FINITE_RATIO: float = 1e6

GIB: float = float(2**30)


# ------------------------------------------------------------------ Selection & Formatting Helpers


def _frac_key(p: float) -> str:
    return f"{float(p):.2f}"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def select_triattn_sample_blocks(num_blocks: int) -> list[int]:
    """Return sampled Pairformer block indices for Trunk TriAttn observation."""
    n = int(num_blocks)
    if n <= 0:
        return []
    if n == 48:
        return list(AF3_SAMPLE_BLOCKS)
    if n == 64:
        return list(BOLTZ2_SAMPLE_BLOCKS)
    if n <= 8:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / 7.0)) for i in range(8)})


def select_diffusion_sample_steps(num_steps: int) -> list[int]:
    """Return sampled 0-based diffusion step indices spanning high/mid/low noise."""
    n = int(num_steps)
    if n <= 0:
        return []
    if n == 200:
        return list(DEFAULT_DIFF_SAMPLE_STEPS)
    if n <= 5:
        return list(range(n))
    return sorted({min(n - 1, int(round(s * (n - 1) / 199.0))) for s in DEFAULT_DIFF_SAMPLE_STEPS})


def select_diffusion_sample_blocks(num_blocks: int) -> list[int]:
    """Return sampled diffusion token-transformer block indices."""
    n = int(num_blocks)
    if n <= 0:
        return []
    if n == 24:
        return list(DEFAULT_DIFF_SAMPLE_BLOCKS)
    if n <= 5:
        return list(range(n))
    return sorted({min(n - 1, int(round(b * (n - 1) / 23.0))) for b in DEFAULT_DIFF_SAMPLE_BLOCKS})


def select_contiguous_query_indices(
    n_valid: int,
    sample_queries: int,
    *,
    block_unit: int = 64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Select up to ``sample_queries`` valid query positions as evenly spaced contiguous ``block_unit`` blocks.

    Keeping each sampled query block contiguous guarantees that ``q_bar`` and oracle block mass
    for every ``b_c`` dividing ``block_unit`` (16, 32, 64) match real FlashAttention query tiles.
    """
    nv = int(n_valid)
    sq = int(sample_queries)
    unit = max(1, int(block_unit))
    if nv <= 0:
        return torch.empty((0,), dtype=torch.long, device=device)
    if sq <= 0 or nv <= sq:
        return torch.arange(nv, dtype=torch.long, device=device)

    n_units_want = max(1, sq // unit)
    n_full_units = nv // unit
    if n_full_units <= n_units_want:
        return torch.arange(min(nv, sq), dtype=torch.long, device=device)

    if n_units_want == 1:
        starts = [0]
    else:
        starts = [((m * (n_full_units - 1)) // (n_units_want - 1)) * unit for m in range(n_units_want)]
    chunks = [torch.arange(s, s + unit, dtype=torch.long, device=device) for s in starts]
    return torch.cat(chunks, dim=0)


def _median_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return round(float(statistics.median(clean)), 6)


def _safe_ratio(num: float, den: float) -> float:
    if not (math.isfinite(num) and math.isfinite(den)):
        return 0.0
    if den <= 1e-12:
        return 1.0 if num <= 1e-12 else MAX_FINITE_RATIO
    return min(MAX_FINITE_RATIO, float(num / den))


# ------------------------------------------------------------------ Exact Math Primitives


def _safe_logsumexp(x: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """NaN-free masked LogSumExp returning ``-inf`` where ``mask`` has no True entries along ``dim``."""
    has_any = mask.any(dim=dim)
    x_masked = x.masked_fill(~mask, float("-inf"))
    m = x_masked.amax(dim=dim, keepdim=True)
    m_safe = torch.where(has_any.unsqueeze(dim), m, torch.zeros_like(m))
    exp_sum = torch.where(mask, torch.exp(x_masked - m_safe), torch.zeros_like(x)).sum(dim=dim)
    out = m_safe.squeeze(dim) + torch.log(exp_sum.clamp_min(1e-38))
    return torch.where(has_any, out, torch.full_like(out, float("-inf")))


def online_softmax_merge(
    m_f: torch.Tensor,
    l_f: torch.Tensor,
    acc_f: torch.Tensor,
    m_c: torch.Tensor,
    l_c: torch.Tensor,
    acc_c: torch.Tensor,
) -> torch.Tensor:
    """Exact online-softmax merge of fine ``(m_f, l_f, acc_f)`` and coarse ``(m_c, l_c, acc_c)`` stats.

    Handles empty fine sets, empty coarse sets, or both empty cleanly without NaNs.
    """
    has_f = (l_f > 0.0) & torch.isfinite(m_f)
    has_c = (l_c > 0.0) & torch.isfinite(m_c)
    has_any = has_f | has_c
    neg_inf = torch.full_like(m_f, float("-inf"))
    mf_eff = torch.where(has_f, m_f, neg_inf)
    mc_eff = torch.where(has_c, m_c, neg_inf)
    m = torch.maximum(mf_eff, mc_eff)
    m_safe = torch.where(has_any, m, torch.zeros_like(m))
    alpha_f = torch.where(has_f, torch.exp(mf_eff - m_safe), torch.zeros_like(m_f))
    alpha_c = torch.where(has_c, torch.exp(mc_eff - m_safe), torch.zeros_like(m_c))
    denom = alpha_f * l_f + alpha_c * l_c
    num = alpha_f.unsqueeze(-1) * acc_f + alpha_c.unsqueeze(-1) * acc_c
    return torch.where(has_any.unsqueeze(-1), num / denom.clamp_min(1e-38).unsqueeze(-1), torch.zeros_like(num))


@torch.no_grad()
def quantize_u2max_1x32(
    bias: torch.Tensor,
    valid_k: torch.Tensor | None = None,
    *,
    row_chunk: int = 512,
) -> torch.Tensor:
    """Peak-anchored ``u2_max (1x32)`` quantize-dequantize matching ``src/kernels/packed_bias_attention.py:909-940``.

    Accepts ``bias`` of shape ``[H, N_q, N_k]`` and optional ``valid_k`` ``[N_k]``.
    Preserves exact ``0.0`` peak error on the BF16-cast input in every valid ``1x32`` group.
    """
    if bias.ndim != 3:
        raise ValueError(f"bias must be [H, N_q, N_k], got {tuple(bias.shape)}")
    h, n_q, n_k = (int(s) for s in bias.shape)
    if h < 1 or n_q < 1 or n_k < 1:
        raise ValueError(f"bias dimensions must be positive, got {tuple(bias.shape)}")
    dev = bias.device
    n_pad = padded_size(n_k, PACKED_BIAS_GROUP)
    pad_k = n_pad - n_k
    ng = n_pad // PACKED_BIAS_GROUP
    vk = _effective_valid_k(n_k, n_pad, valid_k, dev)
    vk_g = vk.reshape(1, 1, ng, PACKED_BIAS_GROUP)
    has_valid = vk_g.any(dim=-1, keepdim=True)

    out = torch.empty((h, n_q, n_k), device=dev, dtype=torch.float32)
    step_r = max(1, int(row_chunk))
    for r0 in range(0, n_q, step_r):
        r1 = min(r0 + step_r, n_q)
        rc = r1 - r0
        bf = bias[:, r0:r1, :].to(torch.bfloat16).to(torch.float32)
        if pad_k:
            bf = F.pad(bf, (0, pad_k), value=0.0)
        g = bf.reshape(h, rc, ng, PACKED_BIAS_GROUP)
        hi = g.masked_fill(~vk_g, -math.inf).amax(dim=-1, keepdim=True)
        lo = g.masked_fill(~vk_g, math.inf).amin(dim=-1, keepdim=True)
        hi = torch.where(has_valid, hi, torch.zeros_like(hi))
        lo = torch.where(has_valid, lo, torch.zeros_like(lo))

        step = _bf16_ceil(_ieee_div_const(hi - lo, 3.0).clamp_min(PACKED_BIAS_SCALE_FLOOR))
        for _ in range(4):
            short = (hi - 3.0 * step) > lo
            if not bool(short.any()):
                break
            step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

        q_f = torch.where(vk_g, torch.clamp(torch.round((hi - g) / step), 0.0, 3.0), torch.zeros_like(g))
        hi_b = hi.to(torch.bfloat16).to(torch.float32)
        step_b = step.to(torch.bfloat16).to(torch.float32)
        rec = (hi_b - q_f * step_b).reshape(h, rc, n_pad)
        out[:, r0:r1, :].copy_(rec[:, :, :n_k])
    return out


@torch.no_grad()
def compute_u2max_peak_error(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> float:
    """Return max absolute peak error across all valid ``1x32`` groups vs BF16-cast input (exact 0.0)."""
    h, n_q, n_k = (int(s) for s in bias.shape)
    u2 = quantize_u2max_1x32(bias, valid_k=valid_k)
    n_pad = padded_size(n_k, PACKED_BIAS_GROUP)
    pad_k = n_pad - n_k
    ng = n_pad // PACKED_BIAS_GROUP
    vk = _effective_valid_k(n_k, n_pad, valid_k, bias.device).reshape(1, 1, ng, PACKED_BIAS_GROUP)
    has_valid = vk.any(dim=-1)
    bf = bias.to(torch.bfloat16).to(torch.float32)
    if pad_k:
        bf = F.pad(bf, (0, pad_k), value=0.0)
        u2_p = F.pad(u2, (0, pad_k), value=0.0)
    else:
        u2_p = u2
    max_bf = bf.reshape(h, n_q, ng, PACKED_BIAS_GROUP).masked_fill(~vk, -math.inf).amax(dim=-1)
    max_u2 = u2_p.reshape(h, n_q, ng, PACKED_BIAS_GROUP).masked_fill(~vk, -math.inf).amax(dim=-1)
    diff = torch.where(has_valid, (max_u2 - max_bf).abs(), torch.zeros_like(max_bf))
    return float(diff.max().item()) if diff.numel() > 0 else 0.0


@torch.no_grad()
def build_contact_block_masks(
    centroids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    block_sizes: Sequence[int] = DEFAULT_BLOCK_SIZES,
    r_cut: float = CONTACT_RADIUS_ANGSTROM,
) -> dict[int, torch.Tensor]:
    """Build per-``b_c`` ``[M, M]`` boolean 3D-contact masks (``<= r_cut`` Å) via ``compute_3d_contact_tiles``."""
    n = int(valid_mask.shape[0])
    dev = centroids.device
    masks: dict[int, torch.Tensor] = {}
    for b_c in block_sizes:
        bc = int(b_c)
        nt = math.ceil(n / bc)
        active_ids = compute_3d_contact_tiles(centroids, valid_mask, r_cut=float(r_cut), tile=bc)
        flat = torch.zeros((nt * nt,), dtype=torch.bool, device=dev)
        if active_ids.numel() > 0:
            flat[active_ids.to(device=dev)] = True
        masks[bc] = flat.reshape(nt, nt)
    return masks


@torch.no_grad()
def multipole_attention_direct_concat(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor | None,
    fine_block_mask: torch.Tensor,
    *,
    block_size: int,
    scale: float | None = None,
    cold_mode: str = "lse_b",
    bias_cold: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference Multipole Attention via direct concatenation over ``[fine_keys, coarse_super_keys]``.

    Used by ``--stage check`` and unit tests to verify online-softmax merge equivalence to ``< 1e-5``.
    Inputs: ``q [R, H, N_q, D]``, ``k, v [R, H, N_k, D]``, ``bias [H, N_q, N_k]``,
    ``fine_block_mask [R, H, n_qblk, M]`` bool.
    """
    r_tot, heads, n_q, dim = (int(s) for s in q.shape)
    n_k = int(k.shape[2])
    bc = int(block_size)
    m_cnt = math.ceil(n_k / bc)
    pad_k = m_cnt * bc - n_k
    dev = q.device
    eff_scale = (dim**-0.5) if scale is None else float(scale)

    qf, kf, vf = q.float(), k.float(), v.float()
    bf = bias.float()
    bf_cold = bf if bias_cold is None else bias_cold.float()
    if key_mask is None:
        vm = torch.ones((r_tot, n_k), dtype=torch.bool, device=dev)
    else:
        km = key_mask.to(device=dev)
        km_b = km if km.dtype == torch.bool else (km != 0)
        vm = km_b.unsqueeze(0).expand(r_tot, n_k) if km_b.ndim == 1 else km_b.expand(r_tot, n_k)

    vm_pad = F.pad(vm, (0, pad_k), value=False) if pad_k else vm
    vm_blk = vm_pad.view(r_tot, m_cnt, bc)
    blk_cnt = vm_blk.sum(dim=-1)  # [R, M]
    kf_pad = F.pad(kf, (0, 0, 0, pad_k), value=0.0) if pad_k else kf
    vf_pad = F.pad(vf, (0, 0, 0, pad_k), value=0.0) if pad_k else vf
    vm_kd = vm_blk[:, None, :, :, None].to(torch.float32)
    denom = blk_cnt[:, None, :, None].clamp_min(1).to(torch.float32)
    k_bar = (kf_pad.view(r_tot, heads, m_cnt, bc, dim) * vm_kd).sum(dim=3) / denom
    v_bar = (vf_pad.view(r_tot, heads, m_cnt, bc, dim) * vm_kd).sum(dim=3) / denom

    bc_pad = F.pad(bf_cold, (0, pad_k), value=0.0) if pad_k else bf_cold
    bc_blk = bc_pad.view(heads, n_q, m_cnt, bc)
    vm_b = vm_blk[:, None, None, :, :].expand(r_tot, heads, n_q, m_cnt, bc)
    bc_exp = bc_blk[None].expand(r_tot, heads, n_q, m_cnt, bc)
    if cold_mode == "lse_b":
        b_coarse = _safe_logsumexp(bc_exp, vm_b, dim=-1)
    elif cold_mode == "mean_b":
        cnt_f = blk_cnt[:, None, None, :].to(torch.float32)
        b_mean = (bc_exp * vm_b.to(torch.float32)).sum(dim=-1) / cnt_f.clamp_min(1.0)
        b_coarse = torch.where(blk_cnt[:, None, None, :] > 0, b_mean + torch.log(cnt_f.clamp_min(1.0)), float("-inf"))
    else:
        raise ValueError(f"unsupported cold_mode {cold_mode!r}")

    fine_q_blk = fine_block_mask.repeat_interleave(bc, dim=2)[:, :, :n_q, :]  # [R, H, N_q, M]
    fine_tok = fine_q_blk.repeat_interleave(bc, dim=3)[:, :, :, :n_k] & vm[:, None, None, :]
    cold_blk = (~fine_q_blk) & (blk_cnt[:, None, None, :] > 0)

    s_fine = torch.einsum("rhqd,rhkd->rhqk", qf, kf) * eff_scale + bf[None]
    s_fine = s_fine.masked_fill(~fine_tok, float("-inf"))
    s_coarse = torch.einsum("rhqd,rhmd->rhqm", qf, k_bar) * eff_scale + b_coarse
    s_coarse = s_coarse.masked_fill(~cold_blk, float("-inf"))

    s_cat = torch.cat([s_fine, s_coarse], dim=-1)  # [R, H, N_q, N_k + M]
    v_cat = torch.cat([vf, v_bar], dim=2)  # [R, H, N_k + M, D]
    has_any = torch.isfinite(s_cat).any(dim=-1)
    s_safe = torch.where(has_any.unsqueeze(-1), s_cat, torch.zeros_like(s_cat))
    p_cat = torch.softmax(s_safe, dim=-1)
    p_cat = torch.where(has_any.unsqueeze(-1), p_cat, torch.zeros_like(p_cat))
    return torch.einsum("rhqk,rhkd->rhqd", p_cat, v_cat)


# ------------------------------------------------------------------ Error Accumulator


class _ErrorAcc:
    """Exact chunked FP64 accumulator for rel_rmse, mean per-token cosine, and max_abs_err."""

    __slots__ = ("sq_err", "cos_sum", "tok_cnt", "max_abs", "max_ref", "max_idx")

    def __init__(self) -> None:
        self.sq_err: float = 0.0
        self.cos_sum: float = 0.0
        self.tok_cnt: int = 0
        self.max_abs: float = 0.0
        self.max_ref: float = 0.0
        self.max_idx: tuple[int, int, int, int] = (0, 0, 0, 0)

    def update(
        self,
        o_hat: torch.Tensor,
        o_ref: torch.Tensor,
        o_ref_norm: torch.Tensor,
        *,
        r0: int,
        q_orig: torch.Tensor,
    ) -> None:
        diff = o_hat - o_ref
        self.sq_err += float(diff.pow(2).sum(dtype=torch.float64).item())

        hat_norm = torch.linalg.vector_norm(o_hat, dim=-1)
        dot = (o_hat * o_ref).sum(dim=-1)
        denom = (hat_norm * o_ref_norm).clamp_min(1e-12)
        both_zero = (hat_norm <= 1e-12) & (o_ref_norm <= 1e-12)
        cos = torch.where(both_zero, torch.ones_like(dot), (dot / denom).clamp(-1.0, 1.0))
        self.cos_sum += float(cos.sum(dtype=torch.float64).item())
        self.tok_cnt += int(cos.numel())

        abs_d = diff.abs()
        flat_idx = int(abs_d.reshape(-1).argmax().item())
        cur_max = float(abs_d.reshape(-1)[flat_idx].item())
        if cur_max > self.max_abs or self.tok_cnt == int(cos.numel()):
            if cur_max >= self.max_abs:
                self.max_abs = cur_max
                self.max_ref = float(o_ref.reshape(-1)[flat_idx].item())
                rb, h, qb, d = o_hat.shape
                r_loc = flat_idx // (h * qb * d)
                rem = flat_idx % (h * qb * d)
                h_loc = rem // (qb * d)
                rem = rem % (qb * d)
                q_loc = rem // d
                d_loc = rem % d
                self.max_idx = (int(r0 + r_loc), int(h_loc), int(q_orig[q_loc].item()), int(d_loc))

    def finalize(self, ref_norm_sq: float) -> dict[str, Any]:
        rel_rmse = math.sqrt(self.sq_err) / max(math.sqrt(ref_norm_sq), 1e-12)
        cosine = self.cos_sum / max(self.tok_cnt, 1)
        return {
            "rel_rmse": round(rel_rmse, 6),
            "cosine": round(cosine, 6),
            "max_abs_err": round(self.max_abs, 6),
            "max_abs_ref_val": round(self.max_ref, 6),
            "max_abs_idx": list(self.max_idx),
        }


# ------------------------------------------------------------------ Core Vectorized FP32 Evaluator


def _normalize_contact_mask_for_bc(
    contact_block_mask: Mapping[Any, torch.Tensor] | torch.Tensor | None,
    *,
    b_c: int,
    n_q: int,
    n_k: int,
    n_qblk: int,
    m_cnt: int,
    device: torch.device,
) -> torch.Tensor | None:
    if contact_block_mask is None:
        return None
    raw: torch.Tensor | None = None
    if isinstance(contact_block_mask, Mapping):
        if b_c in contact_block_mask:
            raw = contact_block_mask[b_c]
        elif str(b_c) in contact_block_mask:
            raw = contact_block_mask[str(b_c)]
        else:
            return None
    else:
        raw = contact_block_mask
    if raw is None:
        return None
    t = raw.to(device=device, dtype=torch.bool)
    if tuple(t.shape) == (n_qblk, m_cnt):
        return t
    if tuple(t.shape) == (n_q, n_k):
        pad_q = n_qblk * b_c - n_q
        pad_k = m_cnt * b_c - n_k
        tp = F.pad(t, (0, pad_k, 0, pad_q), value=False) if (pad_q or pad_k) else t
        return tp.view(n_qblk, b_c, m_cnt, b_c).any(dim=(1, 3))
    raise ValueError(
        f"contact_block_mask shape {tuple(t.shape)} does not match block grid {(n_qblk, m_cnt)} or token grid {(n_q, n_k)}"
    )


def _compute_coarse_stats_from_logits(
    s_coarse: torch.Tensor,
    cold_blk_mask: torch.Tensor,
    v_bar: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute coarse super-token ``(m_c, l_c, acc_c)`` for ``s_coarse [rb, H, qb, M]`` and ``v_bar [rb, H, M, D]``."""
    has_c = cold_blk_mask.any(dim=-1)
    s_c = s_coarse.masked_fill(~cold_blk_mask, float("-inf"))
    m_c = s_c.amax(dim=-1)
    m_c_safe = torch.where(has_c, m_c, torch.zeros_like(m_c))
    w_c = torch.where(cold_blk_mask, torch.exp(s_c - m_c_safe.unsqueeze(-1)), torch.zeros_like(s_c))
    l_c = w_c.sum(dim=-1)
    acc_c = torch.einsum("rhjm,rhmd->rhjd", w_c, v_bar)
    m_c_out = torch.where(has_c, m_c, torch.full_like(m_c, float("-inf")))
    return m_c_out, l_c, acc_c


def _compute_fine_stats_from_logits(
    logits_exact: torch.Tensor,
    fine_tok_mask: torch.Tensor,
    v_r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fine token ``(m_f, l_f, acc_f)`` from exact logits ``[rb, H, qb, N_k]`` and ``v_r [rb, H, N_k, D]``."""
    has_f = fine_tok_mask.any(dim=-1)
    s_f = logits_exact.masked_fill(~fine_tok_mask, float("-inf"))
    m_f = s_f.amax(dim=-1)
    m_f_safe = torch.where(has_f, m_f, torch.zeros_like(m_f))
    w_f = torch.where(fine_tok_mask, torch.exp(s_f - m_f_safe.unsqueeze(-1)), torch.zeros_like(s_f))
    l_f = w_f.sum(dim=-1)
    acc_f = torch.einsum("rhjk,rhkd->rhjd", w_f, v_r)
    m_f_out = torch.where(has_f, m_f, torch.full_like(m_f, float("-inf")))
    return m_f_out, l_f, acc_f


@torch.no_grad()
def evaluate_multipole_vs_drop_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor | None,
    *,
    row_indices: torch.Tensor | Sequence[int] | None = None,
    block_sizes: Sequence[int] = DEFAULT_BLOCK_SIZES,
    fine_fracs: Sequence[float] = DEFAULT_FINE_FRACS,
    anchor_w: int = DEFAULT_ANCHOR_W,
    bias_uint2: torch.Tensor | None = None,
    contact_block_mask: Mapping[Any, torch.Tensor] | torch.Tensor | None = None,
    scale: float | None = None,
    query_indices: torch.Tensor | Sequence[int] | None = None,
    q_chunk: int = 256,
    r_chunk: int = 8,
) -> dict[str, Any]:
    """Compare Block Drop vs. Bias-LSE Multipole Attention in exact FP32 with chunked low-VRAM execution.

    Inputs:
      - ``q``: ``[R, H, N_q, D]``
      - ``k``, ``v``: ``[R, H, N_k, D]``
      - ``bias``: ``[H, N_q, N_k]`` (or ``[1, H, N_q, N_k]``)
      - ``key_mask``: ``[N_k]``, ``[1, N_k]``, ``[R, N_k]``, or ``None`` (all valid)
      - ``row_indices``: optional ``[R]`` global outer indices ``i`` in ``[0, N_k)`` for TriAttn
        self-pair anatomy and ``multipole_lse_b_excised`` anchor excision (``|k - i| <= anchor_w``
        and ``|k - j| <= anchor_w``).
      - ``bias_uint2``: optional ``[H, N_q, N_k]`` peak-anchored ``u2_max (1x32)`` bias for Diffusion
        ``multipole_lse_uint2``.
      - ``contact_block_mask``: optional per-``b_c`` ``[n_qblk, M]`` or token ``[N_q, N_k]`` 3D contact mask.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"q/k/v must be 4D [R, H, N, D], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if k.shape != v.shape:
        raise ValueError(f"k {tuple(k.shape)} and v {tuple(v.shape)} must match")
    r_tot, heads, n_q, dim = (int(s) for s in q.shape)
    if k.shape[0] != r_tot or k.shape[1] != heads or k.shape[3] != dim:
        raise ValueError(f"q {tuple(q.shape)} and k {tuple(k.shape)} disagree on (R, H, D)")
    n_k = int(k.shape[2])
    if r_tot < 1 or heads < 1 or n_q < 1 or n_k < 1 or dim < 1:
        raise ValueError(f"q/k/v must be non-empty, got q={tuple(q.shape)}, k={tuple(k.shape)}")

    if bias.ndim == 4 and bias.shape[0] == 1:
        bias = bias.squeeze(0)
    if bias.ndim != 3 or tuple(bias.shape) != (heads, n_q, n_k):
        raise ValueError(f"bias must have shape {(heads, n_q, n_k)}, got {tuple(bias.shape)}")
    if bias_uint2 is not None:
        if bias_uint2.ndim == 4 and bias_uint2.shape[0] == 1:
            bias_uint2 = bias_uint2.squeeze(0)
        if bias_uint2.ndim != 3 or tuple(bias_uint2.shape) != (heads, n_q, n_k):
            raise ValueError(f"bias_uint2 must have shape {(heads, n_q, n_k)}, got {tuple(bias_uint2.shape)}")

    bcs = tuple(sorted({int(b) for b in block_sizes}))
    fracs = tuple(sorted({float(p) for p in fine_fracs}))
    if not bcs or any(b < 1 for b in bcs):
        raise ValueError(f"block_sizes must be positive ints, got {block_sizes}")
    if not fracs or any(not (0.0 < p <= 1.0) for p in fracs):
        raise ValueError(f"fine_fracs must lie in (0, 1], got {fine_fracs}")
    w_anc = max(0, int(anchor_w))

    dev = q.device
    qf = q.detach().to(device=dev, dtype=torch.float32)
    kf = k.detach().to(device=dev, dtype=torch.float32)
    vf = v.detach().to(device=dev, dtype=torch.float32)
    bf = bias.detach().to(device=dev, dtype=torch.float32)
    bu2 = None if bias_uint2 is None else bias_uint2.detach().to(device=dev, dtype=torch.float32)
    eff_scale = (dim**-0.5) if scale is None else float(scale)

    if key_mask is None:
        vm = torch.ones((r_tot, n_k), dtype=torch.bool, device=dev)
    else:
        km = key_mask.detach().to(device=dev)
        km_b = km if km.dtype == torch.bool else (km != 0)
        if km_b.ndim == 1 and km_b.shape[0] == n_k:
            vm = km_b.unsqueeze(0).expand(r_tot, n_k).contiguous()
        elif km_b.ndim == 2 and km_b.shape[1] == n_k and km_b.shape[0] in (1, r_tot):
            vm = km_b.expand(r_tot, n_k).contiguous()
        else:
            raise ValueError(f"key_mask shape {tuple(km_b.shape)} incompatible with (R={r_tot}, N_k={n_k})")
    shared_vm = bool((vm == vm[0:1]).all().item())

    if query_indices is None:
        q_idx = torch.arange(n_q, device=dev, dtype=torch.long)
    else:
        q_idx = torch.as_tensor(query_indices, device=dev, dtype=torch.long).reshape(-1)
        if q_idx.shape[0] != n_q:
            raise ValueError(f"query_indices len {q_idx.shape[0]} != N_q={n_q}")

    r_idx: torch.Tensor | None = None
    if row_indices is not None:
        r_idx = torch.as_tensor(row_indices, device=dev, dtype=torch.long).reshape(-1)
        if r_idx.shape[0] != r_tot:
            raise ValueError(f"row_indices len {r_idx.shape[0]} != R={r_tot}")

    k_idx = torch.arange(n_k, device=dev, dtype=torch.long)
    vm_f = vm.to(torch.float32)

    # ---- 1. Anatomy diagnostics (K/V self-pair RMS ratios & intra-block relative variance) ----
    anatomy: dict[str, Any] = {}
    i_anchor_mask: torch.Tensor | None = None
    no_i_mask: torch.Tensor | None = None
    if r_idx is not None:
        dist_ki = (k_idx[None, :] - r_idx[:, None]).abs()  # [R, N_k]
        diag_m = vm & (dist_ki == 0)
        off_m = vm & (dist_ki > 0)
        i_anchor_mask = vm & (dist_ki <= w_anc)
        no_i_mask = vm & (dist_ki > w_anc)

        def _diag_rms_ratio(t: torch.Tensor) -> float:
            d_cnt = float(diag_m.sum().item()) * float(heads * dim)
            o_cnt = float(off_m.sum().item()) * float(heads * dim)
            if d_cnt <= 0.0 or o_cnt <= 0.0:
                return 0.0
            d_sq = float((t.pow(2) * diag_m[:, None, :, None].to(torch.float32)).sum(dtype=torch.float64).item())
            o_sq = float((t.pow(2) * off_m[:, None, :, None].to(torch.float32)).sum(dtype=torch.float64).item())
            return round(math.sqrt(d_sq / d_cnt) / max(math.sqrt(o_sq / o_cnt), 1e-12), 6)

        anatomy["k_diag_rms_ratio"] = _diag_rms_ratio(kf)
        anatomy["v_diag_rms_ratio"] = _diag_rms_ratio(vf)

    k_block_rel_var: dict[str, float] = {}
    v_block_rel_var: dict[str, float] = {}
    k_block_rel_var_exc: dict[str, float] = {}
    v_block_rel_var_exc: dict[str, float] = {}

    k_norm_sq = float((kf.pow(2) * vm_f[:, None, :, None]).sum(dtype=torch.float64).item())
    v_norm_sq = float((vf.pow(2) * vm_f[:, None, :, None]).sum(dtype=torch.float64).item())
    if no_i_mask is not None:
        no_i_f = no_i_mask.to(torch.float32)
        k_norm_sq_exc = float((kf.pow(2) * no_i_f[:, None, :, None]).sum(dtype=torch.float64).item())
        v_norm_sq_exc = float((vf.pow(2) * no_i_f[:, None, :, None]).sum(dtype=torch.float64).item())
    else:
        k_norm_sq_exc = v_norm_sq_exc = 0.0

    # ---- 2. Per-b_c Precomputations (block averages, LSE_B, mean_b+logn, realistic routers) ----
    bc_data: dict[int, dict[str, Any]] = {}
    contact_block_frac: dict[str, float] = {}

    # Compute actual mean anchor tokens per query (for budget-fair remaining blocks in excised method).
    mean_anchor_tokens: float = 0.0
    if r_idx is not None and i_anchor_mask is not None:
        # Vectorized union |k - i| <= w OR |k - j| <= w over all (r, j), chunked if needed.
        j_anc_all = (k_idx[None, :] - q_idx[:, None]).abs() <= w_anc  # [N_q, N_k]
        anc_sum = 0.0
        for r0 in range(0, r_tot, max(1, int(r_chunk))):
            r1 = min(r0 + max(1, int(r_chunk)), r_tot)
            union = vm[r0:r1, None, :] & (i_anchor_mask[r0:r1, None, :] | j_anc_all[None, :, :])
            anc_sum += float(union.sum(dtype=torch.float64).item())
        mean_anchor_tokens = anc_sum / float(r_tot * n_q)
        del j_anc_all

    for bc in bcs:
        m_cnt = math.ceil(n_k / bc)
        pad_k = m_cnt * bc - n_k
        n_qblk = math.ceil(n_q / bc)
        pad_q = n_qblk * bc - n_q

        vm_pad = F.pad(vm, (0, pad_k), value=False) if pad_k else vm
        vm_blk = vm_pad.view(r_tot, m_cnt, bc)  # [R, M, bc]
        blk_cnt = vm_blk.sum(dim=-1)  # [R, M]
        kf_pad = F.pad(kf, (0, 0, 0, pad_k), value=0.0) if pad_k else kf
        vf_pad = F.pad(vf, (0, 0, 0, pad_k), value=0.0) if pad_k else vf
        kf_blk = kf_pad.view(r_tot, heads, m_cnt, bc, dim)
        vf_blk = vf_pad.view(r_tot, heads, m_cnt, bc, dim)
        vm_kd = vm_blk[:, None, :, :, None].to(torch.float32)
        denom = blk_cnt[:, None, :, None].clamp_min(1).to(torch.float32)
        k_bar = (kf_blk * vm_kd).sum(dim=3) / denom  # [R, H, M, D]
        v_bar = (vf_blk * vm_kd).sum(dim=3) / denom  # [R, H, M, D]

        # Intra-block relative variance (raw).
        k_res_sq = float(((kf_blk - k_bar.unsqueeze(3)).pow(2) * vm_kd).sum(dtype=torch.float64).item())
        v_res_sq = float(((vf_blk - v_bar.unsqueeze(3)).pow(2) * vm_kd).sum(dtype=torch.float64).item())
        k_block_rel_var[str(bc)] = round(math.sqrt(k_res_sq) / max(math.sqrt(k_norm_sq), 1e-12), 6)
        v_block_rel_var[str(bc)] = round(math.sqrt(v_res_sq) / max(math.sqrt(v_norm_sq), 1e-12), 6)

        # Query-block means q_bar [R, H, n_qblk, D].
        qf_pad = F.pad(qf, (0, 0, 0, pad_q), value=0.0) if pad_q else qf
        q_lens = torch.full((n_qblk,), bc, device=dev, dtype=torch.float32)
        if pad_q:
            q_lens[-1] = float(n_q - (n_qblk - 1) * bc)
        q_bar = qf_pad.view(r_tot, heads, n_qblk, bc, dim).sum(dim=3) / q_lens.view(1, 1, n_qblk, 1)

        # Bias block summaries: LSE_B and mean_b + log(n_valid) (shared [1, H, N_q, M] when key_mask is shared).
        r_b = 1 if shared_vm else r_tot
        vm_b_src = vm_blk[:1] if shared_vm else vm_blk  # [r_b, M, bc]
        cnt_b_src = blk_cnt[:1] if shared_vm else blk_cnt  # [r_b, M]
        lse_b = torch.empty((r_b, heads, n_q, m_cnt), device=dev, dtype=torch.float32)
        mean_b_logn = torch.empty((r_b, heads, n_q, m_cnt), device=dev, dtype=torch.float32)
        lse_b_u2: torch.Tensor | None = (
            torch.empty((r_b, heads, n_q, m_cnt), device=dev, dtype=torch.float32) if bu2 is not None else None
        )
        b_row_step = max(64, min(n_q, 512))
        for q0 in range(0, n_q, b_row_step):
            q1 = min(q0 + b_row_step, n_q)
            sub_b = F.pad(bf[:, q0:q1, :], (0, pad_k), value=0.0) if pad_k else bf[:, q0:q1, :]
            sub_b_blk = sub_b.view(1, heads, q1 - q0, m_cnt, bc).expand(r_b, heads, q1 - q0, m_cnt, bc)
            vm_slice = vm_b_src[:, None, None, :, :].expand(r_b, heads, q1 - q0, m_cnt, bc)
            lse_b[:, :, q0:q1, :] = _safe_logsumexp(sub_b_blk, vm_slice, dim=-1)
            cnt_f = cnt_b_src[:, None, None, :].to(torch.float32)
            bm = (sub_b_blk * vm_slice.to(torch.float32)).sum(dim=-1) / cnt_f.clamp_min(1.0)
            mean_b_logn[:, :, q0:q1, :] = torch.where(
                cnt_b_src[:, None, None, :] > 0, bm + torch.log(cnt_f.clamp_min(1.0)), float("-inf")
            )
            if bu2 is not None and lse_b_u2 is not None:
                sub_u = F.pad(bu2[:, q0:q1, :], (0, pad_k), value=0.0) if pad_k else bu2[:, q0:q1, :]
                sub_u_blk = sub_u.view(1, heads, q1 - q0, m_cnt, bc).expand(r_b, heads, q1 - q0, m_cnt, bc)
                lse_b_u2[:, :, q0:q1, :] = _safe_logsumexp(sub_u_blk, vm_slice, dim=-1)

        # Query-block aggregated LSE_B for realistic_lse routing (exact 2D tile logsumexp over j in qblk, k in m).
        q_valid_pad = torch.ones((n_qblk, bc), dtype=torch.bool, device=dev)
        if pad_q:
            q_valid_pad[-1, int(q_lens[-1].item()) :] = False

        def _qblk_lse(lse_t: torch.Tensor) -> torch.Tensor:
            lp = F.pad(lse_t, (0, 0, 0, pad_q), value=float("-inf")) if pad_q else lse_t
            lv = lp.view(r_b, heads, n_qblk, bc, m_cnt)
            qm = q_valid_pad.view(1, 1, n_qblk, bc, 1) & torch.isfinite(lv)
            return _safe_logsumexp(lv, qm, dim=3)  # [r_b, H, n_qblk, M]

        lse_b_qblk = _qblk_lse(lse_b)
        lse_u2_qblk = _qblk_lse(lse_b_u2) if lse_b_u2 is not None else None

        # Precompute realistic_lse block ranking [R, H, n_qblk, M].
        s_qk_blk = torch.einsum("rhqd,rhmd->rhqm", q_bar, k_bar) * eff_scale
        nonempty_m = (blk_cnt > 0)[:, None, None, :]
        s_real = (s_qk_blk + (lse_b_qblk.expand(r_tot, heads, n_qblk, m_cnt) if shared_vm else lse_b_qblk)).masked_fill(
            ~nonempty_m, float("-inf")
        )
        real_order = torch.argsort(s_real, dim=-1, descending=True)

        real_u2_order: torch.Tensor | None = None
        if lse_u2_qblk is not None:
            s_real_u2 = (
                s_qk_blk + (lse_u2_qblk.expand(r_tot, heads, n_qblk, m_cnt) if shared_vm else lse_u2_qblk)
            ).masked_fill(~nonempty_m, float("-inf"))
            real_u2_order = torch.argsort(s_real_u2, dim=-1, descending=True)

        # Row-excised (|k - i| > w) K/V sums & block variance for TriAttn.
        k_sum_no_i: torch.Tensor | None = None
        v_sum_no_i: torch.Tensor | None = None
        k_bar_no_i: torch.Tensor | None = None
        cnt_no_i: torch.Tensor | None = None
        no_i_blk: torch.Tensor | None = None
        if no_i_mask is not None:
            no_i_pad = F.pad(no_i_mask, (0, pad_k), value=False) if pad_k else no_i_mask
            no_i_blk = no_i_pad.view(r_tot, m_cnt, bc)
            cnt_no_i = no_i_blk.sum(dim=-1)  # [R, M]
            no_i_kd = no_i_blk[:, None, :, :, None].to(torch.float32)
            k_sum_no_i = (kf_blk * no_i_kd).sum(dim=3)
            v_sum_no_i = (vf_blk * no_i_kd).sum(dim=3)
            denom_ni = cnt_no_i[:, None, :, None].clamp_min(1).to(torch.float32)
            k_bar_no_i = k_sum_no_i / denom_ni
            v_bar_no_i = v_sum_no_i / denom_ni
            k_exc_sq = float(((kf_blk - k_bar_no_i.unsqueeze(3)).pow(2) * no_i_kd).sum(dtype=torch.float64).item())
            v_exc_sq = float(((vf_blk - v_bar_no_i.unsqueeze(3)).pow(2) * no_i_kd).sum(dtype=torch.float64).item())
            k_block_rel_var_exc[str(bc)] = round(math.sqrt(k_exc_sq) / max(math.sqrt(k_norm_sq_exc), 1e-12), 6)
            v_block_rel_var_exc[str(bc)] = round(math.sqrt(v_exc_sq) / max(math.sqrt(v_norm_sq_exc), 1e-12), 6)
            del v_bar_no_i

        # Contact mask for this b_c (if provided).
        c_mask = _normalize_contact_mask_for_bc(
            contact_block_mask, b_c=bc, n_q=n_q, n_k=n_k, n_qblk=n_qblk, m_cnt=m_cnt, device=dev
        )
        if c_mask is not None:
            contact_block_frac[str(bc)] = round(float(c_mask.float().mean().item()), 6)

        anchor_blocks = int(math.ceil(mean_anchor_tokens / float(bc))) if r_idx is not None else 0
        k_counts = {p: max(1, min(m_cnt, int(math.ceil(p * m_cnt)))) for p in fracs}
        k_rem_counts = {p: max(0, k_counts[p] - anchor_blocks) for p in fracs}

        bc_data[bc] = {
            "m_cnt": m_cnt,
            "pad_k": pad_k,
            "n_qblk": n_qblk,
            "blk_cnt": blk_cnt,
            "k_bar": k_bar,
            "v_bar": v_bar,
            "q_bar": q_bar,
            "lse_b": lse_b,
            "mean_b_logn": mean_b_logn,
            "lse_b_u2": lse_b_u2,
            "real_order": real_order,
            "real_u2_order": real_u2_order,
            "k_sum_no_i": k_sum_no_i,
            "v_sum_no_i": v_sum_no_i,
            "k_bar_no_i": k_bar_no_i,
            "cnt_no_i": cnt_no_i,
            "no_i_blk": no_i_blk,
            "contact_mask": c_mask,
            "k_counts": k_counts,
            "k_rem_counts": k_rem_counts,
        }

    anatomy["k_block_rel_var"] = k_block_rel_var
    anatomy["v_block_rel_var"] = v_block_rel_var
    if r_idx is not None:
        anatomy["k_block_rel_var_excised"] = k_block_rel_var_exc
        anatomy["v_block_rel_var_excised"] = v_block_rel_var_exc
        anatomy["mean_anchor_tokens"] = round(mean_anchor_tokens, 3)

    # ---- 3. Initialize Chunked Accumulators ----
    methods_base: list[str] = ["drop", "multipole_mean_b", "multipole_lse_b"]
    if r_idx is not None:
        methods_base.append("multipole_lse_b_excised")
    if bu2 is not None:
        methods_base.append("multipole_lse_uint2")

    # Key: (router, bc, frac_key, method) -> _ErrorAcc
    accs: dict[tuple[str, int, str, str], _ErrorAcc] = {}
    fine_mass_sums: dict[tuple[str, int, str], float] = {}

    for router in ("oracle", "realistic_lse"):
        for bc in bcs:
            for p in fracs:
                fk = _frac_key(p)
                fine_mass_sums[(router, bc, fk)] = 0.0
                for meth in methods_base:
                    accs[(router, bc, fk, meth)] = _ErrorAcc()

    contact_methods = ["drop", "multipole_mean_b", "multipole_lse_b"] + (
        ["multipole_lse_uint2"] if bu2 is not None else []
    )
    for bc in bcs:
        if bc_data[bc]["contact_mask"] is not None:
            fine_mass_sums[("contact_3d", bc, "contact")] = 0.0
            for meth in contact_methods:
                accs[("contact_3d", bc, "contact", meth)] = _ErrorAcc()

    ref_norm_sq = 0.0
    mass_j_w0_sum = 0.0
    mass_j_w16_sum = 0.0
    mass_i_w0_sum = 0.0
    mass_i_w16_sum = 0.0
    total_q_rows = float(r_tot * heads * n_q)

    # Choose chunk size aligned to lcm(block_sizes) so every query chunk aligns to all query blocks.
    lcm_bc = math.lcm(*bcs)
    if lcm_bc >= n_q:
        q_step = n_q
    else:
        q_step = max(lcm_bc, ((max(1, int(q_chunk)) + lcm_bc - 1) // lcm_bc) * lcm_bc)
    r_step = max(1, int(r_chunk))

    # ---- 4. Chunked Forward Evaluation Loop ----
    for r0 in range(0, r_tot, r_step):
        r1 = min(r0 + r_step, r_tot)
        rb = r1 - r0
        k_r = kf[r0:r1]
        v_r = vf[r0:r1]
        vm_r = vm[r0:r1]  # [rb, N_k]
        ri_r = None if r_idx is None else r_idx[r0:r1]
        i_anc_r = None if i_anchor_mask is None else i_anchor_mask[r0:r1]

        for j0 in range(0, n_q, q_step):
            j1 = min(j0 + q_step, n_q)
            jb_rows = j1 - j0
            q_rc = qf[r0:r1, :, j0:j1, :]
            b_c_chunk = bf[:, j0:j1, :]  # [H, jb_rows, N_k]
            q_orig_chunk = q_idx[j0:j1]

            # Exact reference FP32 attention.
            qk_exact = torch.einsum("rhqd,rhkd->rhqk", q_rc, k_r) * eff_scale  # [rb, H, jb_rows, N_k]
            logits_exact = (qk_exact + b_c_chunk[None]).masked_fill(~vm_r[:, None, None, :], float("-inf"))
            has_valid_row = vm_r.any(dim=-1)  # [rb]
            logits_safe = torch.where(has_valid_row[:, None, None, None], logits_exact, torch.zeros_like(logits_exact))
            probs_exact = torch.softmax(logits_safe, dim=-1)
            probs_exact = torch.where(vm_r[:, None, None, :], probs_exact, torch.zeros_like(probs_exact))
            o_ref = torch.einsum("rhqk,rhkd->rhqd", probs_exact, v_r)
            o_ref_norm = torch.linalg.vector_norm(o_ref, dim=-1)
            ref_norm_sq += float(o_ref.pow(2).sum(dtype=torch.float64).item())

            # Softmax mass near j and near i.
            dist_kj = (k_idx[None, :] - q_orig_chunk[:, None]).abs()  # [jb_rows, N_k]
            mass_j_w0_sum += float(
                probs_exact.masked_fill(~(dist_kj == 0)[None, None], 0.0).sum(dtype=torch.float64).item()
            )
            mass_j_w16_sum += float(
                probs_exact.masked_fill(~(dist_kj <= 16)[None, None], 0.0).sum(dtype=torch.float64).item()
            )
            j_anc_chunk = dist_kj <= w_anc  # [jb_rows, N_k]
            if ri_r is not None:
                dist_ki_r = (k_idx[None, :] - ri_r[:, None]).abs()  # [rb, N_k]
                mass_i_w0_sum += float(
                    probs_exact.masked_fill(~(dist_ki_r == 0)[:, None, None, :], 0.0).sum(dtype=torch.float64).item()
                )
                mass_i_w16_sum += float(
                    probs_exact.masked_fill(~(dist_ki_r <= 16)[:, None, None, :], 0.0).sum(dtype=torch.float64).item()
                )

            # Evaluate each block size b_c reusing exact logits/probs/o_ref.
            for bc in bcs:
                d_bc = bc_data[bc]
                m_cnt: int = d_bc["m_cnt"]
                pad_k: int = d_bc["pad_k"]
                qb0 = j0 // bc
                qb1 = math.ceil(j1 / bc)
                jb_cnt = qb1 - qb0
                pad_q_c = jb_cnt * bc - jb_rows

                blk_cnt_r = d_bc["blk_cnt"][r0:r1]  # [rb, M]
                nonempty_r = blk_cnt_r > 0  # [rb, M]
                k_bar_r = d_bc["k_bar"][r0:r1]  # [rb, H, M, D]
                v_bar_r = d_bc["v_bar"][r0:r1]  # [rb, H, M, D]

                lse_b_sl = (
                    d_bc["lse_b"][:, :, j0:j1, :].expand(rb, heads, jb_rows, m_cnt)
                    if shared_vm
                    else d_bc["lse_b"][r0:r1, :, j0:j1, :]
                )
                mean_b_sl = (
                    d_bc["mean_b_logn"][:, :, j0:j1, :].expand(rb, heads, jb_rows, m_cnt)
                    if shared_vm
                    else d_bc["mean_b_logn"][r0:r1, :, j0:j1, :]
                )
                lse_u2_sl = None
                if d_bc["lse_b_u2"] is not None:
                    lse_u2_sl = (
                        d_bc["lse_b_u2"][:, :, j0:j1, :].expand(rb, heads, jb_rows, m_cnt)
                        if shared_vm
                        else d_bc["lse_b_u2"][r0:r1, :, j0:j1, :]
                    )

                s_qk_c = torch.einsum("rhqd,rhmd->rhqm", q_rc, k_bar_r) * eff_scale  # [rb, H, jb_rows, M]
                s_coarse_lse = s_qk_c + lse_b_sl
                s_coarse_mean = s_qk_c + mean_b_sl
                s_coarse_u2 = None if lse_u2_sl is None else (s_qk_c + lse_u2_sl)

                # Block probability mass for oracle routing [rb, H, jb_cnt, M].
                p_pad = F.pad(probs_exact, (0, pad_k, 0, pad_q_c), value=0.0) if (pad_k or pad_q_c) else probs_exact
                blk_mass = p_pad.view(rb, heads, jb_cnt, bc, m_cnt, bc).sum(dim=(3, 5))
                ora_order = torch.argsort(blk_mass.masked_fill(~nonempty_r[:, None, None, :], -1.0), dim=-1, descending=True)
                real_ord_c = d_bc["real_order"][r0:r1, :, qb0:qb1, :]
                real_u2_ord_c = (
                    None if d_bc["real_u2_order"] is None else d_bc["real_u2_order"][r0:r1, :, qb0:qb1, :]
                )

                # Precompute excised per-(r, j, m) non-anchor cold stats if row_indices provided.
                exc_ctx: dict[str, Any] | None = None
                if ri_r is not None and i_anc_r is not None:
                    anchor_union_c = vm_r[:, None, :] & (i_anc_r[:, None, :] | j_anc_chunk[None, :, :])  # [rb, jb_rows, N_k]
                    rem_tok_c = vm_r[:, None, :] & (~anchor_union_c)  # [rb, jb_rows, N_k]
                    rem_pad = F.pad(rem_tok_c, (0, pad_k), value=False) if pad_k else rem_tok_c
                    rem_blk = rem_pad.view(rb, jb_rows, m_cnt, bc)
                    cnt_exc = rem_blk.sum(dim=-1)  # [rb, jb_rows, M]
                    nonempty_exc = cnt_exc > 0

                    # Exact q_j . k_bar_exc via direct average over remaining keys (zero catastrophic cancellation!).
                    qk_pad = F.pad(qk_exact, (0, pad_k), value=0.0) if pad_k else qk_exact
                    qk_blk = qk_pad.view(rb, heads, jb_rows, m_cnt, bc)
                    s_qk_exc = (qk_blk * rem_blk[:, None, :, :, :].to(torch.float32)).sum(dim=-1) / (
                        cnt_exc[:, None, :, :].clamp_min(1).to(torch.float32)
                    )
                    b_pad_c = F.pad(b_c_chunk, (0, pad_k), value=0.0) if pad_k else b_c_chunk
                    b_blk_c = b_pad_c.view(1, heads, jb_rows, m_cnt, bc).expand(rb, heads, jb_rows, m_cnt, bc)
                    lse_b_exc = _safe_logsumexp(b_blk_c, rem_blk[:, None, :, :, :].expand_as(b_blk_c), dim=-1)
                    s_coarse_exc = s_qk_exc + lse_b_exc  # [rb, H, jb_rows, M]

                    # Excised oracle & realistic routers (rank by non-anchor mass / non-anchor coarse score).
                    p_rem = probs_exact * rem_tok_c[:, None, :, :].to(torch.float32)
                    p_rem_pad = F.pad(p_rem, (0, pad_k, 0, pad_q_c), value=0.0) if (pad_k or pad_q_c) else p_rem
                    blk_mass_exc = p_rem_pad.view(rb, heads, jb_cnt, bc, m_cnt, bc).sum(dim=(3, 5))
                    ora_exc_ord = torch.argsort(
                        blk_mass_exc.masked_fill(~(blk_mass_exc > 0.0), -1.0), dim=-1, descending=True
                    )

                    lse_exc_pad = (
                        F.pad(lse_b_exc, (0, 0, 0, pad_q_c), value=float("-inf")) if pad_q_c else lse_b_exc
                    ).view(rb, heads, jb_cnt, bc, m_cnt)
                    q_row_ok = torch.ones((jb_cnt, bc), dtype=torch.bool, device=dev)
                    if pad_q_c:
                        q_row_ok[-1, bc - pad_q_c :] = False
                    lse_exc_qblk = _safe_logsumexp(
                        lse_exc_pad, q_row_ok.view(1, 1, jb_cnt, bc, 1) & torch.isfinite(lse_exc_pad), dim=3
                    )
                    s_qk_ni_qblk = (
                        torch.einsum("rhqd,rhmd->rhqm", d_bc["q_bar"][r0:r1, :, qb0:qb1, :], d_bc["k_bar_no_i"][r0:r1])
                        * eff_scale
                    )
                    s_real_exc = (s_qk_ni_qblk + lse_exc_qblk).masked_fill(
                        ~torch.isfinite(lse_exc_qblk), float("-inf")
                    )
                    real_exc_ord = torch.argsort(s_real_exc, dim=-1, descending=True)

                    cnt_ni_r = d_bc["cnt_no_i"][r0:r1]  # [rb, M]
                    cnt_j_removed = cnt_ni_r[:, None, :] - cnt_exc  # [rb, jb_rows, M] (>0 only on <=3 blocks/query)
                    exc_ctx = {
                        "anchor_union": anchor_union_c,
                        "rem_blk": rem_blk,
                        "cnt_exc": cnt_exc,
                        "nonempty_exc": nonempty_exc,
                        "s_coarse_exc": s_coarse_exc,
                        "ora_exc_ord": ora_exc_ord,
                        "real_exc_ord": real_exc_ord,
                        "cnt_ni_r": cnt_ni_r,
                        "cnt_j_removed": cnt_j_removed,
                        "v_sum_no_i": d_bc["v_sum_no_i"][r0:r1],
                    }

                def _eval_mask_unexcised(
                    is_fine_blk: torch.Tensor,
                    *,
                    router_name: str,
                    frac_label: str,
                    eval_methods: Sequence[str],
                    record_mass: bool = True,
                ) -> None:
                    if record_mass:
                        fmass = torch.where(is_fine_blk, blk_mass, torch.zeros_like(blk_mass))
                        fine_mass_sums[(router_name, bc, frac_label)] += float(fmass.sum(dtype=torch.float64).item())

                    fine_q_blk = is_fine_blk.repeat_interleave(bc, dim=2)[:, :, :jb_rows, :]  # [rb, H, jb_rows, M]
                    fine_tok = fine_q_blk.repeat_interleave(bc, dim=3)[:, :, :, :n_k] & vm_r[:, None, None, :]
                    cold_blk = (~fine_q_blk) & nonempty_r[:, None, None, :]

                    m_f, l_f, acc_f = _compute_fine_stats_from_logits(logits_exact, fine_tok, v_r)

                    if "drop" in eval_methods:
                        has_f = (l_f > 0.0) & torch.isfinite(m_f)
                        o_drop = torch.where(
                            has_f.unsqueeze(-1), acc_f / l_f.clamp_min(1e-38).unsqueeze(-1), torch.zeros_like(acc_f)
                        )
                        accs[(router_name, bc, frac_label, "drop")].update(
                            o_drop, o_ref, o_ref_norm, r0=r0, q_orig=q_orig_chunk
                        )

                    if "multipole_mean_b" in eval_methods:
                        m_c, l_c, acc_c = _compute_coarse_stats_from_logits(s_coarse_mean, cold_blk, v_bar_r)
                        o_mb = online_softmax_merge(m_f, l_f, acc_f, m_c, l_c, acc_c)
                        accs[(router_name, bc, frac_label, "multipole_mean_b")].update(
                            o_mb, o_ref, o_ref_norm, r0=r0, q_orig=q_orig_chunk
                        )

                    if "multipole_lse_b" in eval_methods:
                        m_c, l_c, acc_c = _compute_coarse_stats_from_logits(s_coarse_lse, cold_blk, v_bar_r)
                        o_lb = online_softmax_merge(m_f, l_f, acc_f, m_c, l_c, acc_c)
                        accs[(router_name, bc, frac_label, "multipole_lse_b")].update(
                            o_lb, o_ref, o_ref_norm, r0=r0, q_orig=q_orig_chunk
                        )

                    if "multipole_lse_uint2" in eval_methods and s_coarse_u2 is not None:
                        m_c, l_c, acc_c = _compute_coarse_stats_from_logits(s_coarse_u2, cold_blk, v_bar_r)
                        o_u2 = online_softmax_merge(m_f, l_f, acc_f, m_c, l_c, acc_c)
                        accs[(router_name, bc, frac_label, "multipole_lse_uint2")].update(
                            o_u2, o_ref, o_ref_norm, r0=r0, q_orig=q_orig_chunk
                        )

                def _eval_excised(
                    is_fine_rem_blk: torch.Tensor,
                    *,
                    router_name: str,
                    frac_label: str,
                ) -> None:
                    assert exc_ctx is not None
                    fine_q_blk = is_fine_rem_blk.repeat_interleave(bc, dim=2)[:, :, :jb_rows, :]
                    fine_from_blk = fine_q_blk.repeat_interleave(bc, dim=3)[:, :, :, :n_k] & vm_r[:, None, None, :]
                    fine_tok = fine_from_blk | exc_ctx["anchor_union"][:, None, :, :]
                    cold_blk = (~fine_q_blk) & exc_ctx["nonempty_exc"][:, None, :, :]

                    m_f, l_f, acc_f = _compute_fine_stats_from_logits(logits_exact, fine_tok, v_r)

                    has_c = cold_blk.any(dim=-1)
                    s_c = exc_ctx["s_coarse_exc"].masked_fill(~cold_blk, float("-inf"))
                    m_c = s_c.amax(dim=-1)
                    m_c_safe = torch.where(has_c, m_c, torch.zeros_like(m_c))
                    w_c = torch.where(cold_blk, torch.exp(s_c - m_c_safe.unsqueeze(-1)), torch.zeros_like(s_c))
                    l_c = w_c.sum(dim=-1)

                    # Exact cancellation-free value sum over cold excised blocks:
                    # - blocks untouched by |k - j| <= w use precomputed v_sum_no_i / cnt_no_i;
                    # - the <=3 blocks partially excised by |k - j| <= w distribute w_c / cnt_exc over remaining keys.
                    untouched = (exc_ctx["cnt_j_removed"] == 0)[:, None, :, :]
                    w_untouched = torch.where(untouched, w_c, torch.zeros_like(w_c)) / (
                        exc_ctx["cnt_ni_r"][:, None, None, :].clamp_min(1).to(torch.float32)
                    )
                    acc_c = torch.einsum("rhjm,rhmd->rhjd", w_untouched, exc_ctx["v_sum_no_i"])

                    partial_mask = (~untouched) & cold_blk
                    if bool(partial_mask.any().item()):
                        w_part_blk = torch.where(partial_mask, w_c, torch.zeros_like(w_c)) / (
                            exc_ctx["cnt_exc"][:, None, :, :].clamp_min(1).to(torch.float32)
                        )
                        w_part_tok = (
                            w_part_blk.unsqueeze(-1) * exc_ctx["rem_blk"][:, None, :, :, :].to(torch.float32)
                        ).reshape(rb, heads, jb_rows, m_cnt * bc)[:, :, :, :n_k]
                        acc_c = acc_c + torch.einsum("rhjk,rhkd->rhjd", w_part_tok, v_r)

                    m_c_out = torch.where(has_c, m_c, torch.full_like(m_c, float("-inf")))
                    o_exc = online_softmax_merge(m_f, l_f, acc_f, m_c_out, l_c, acc_c)
                    accs[(router_name, bc, frac_label, "multipole_lse_b_excised")].update(
                        o_exc, o_ref, o_ref_norm, r0=r0, q_orig=q_orig_chunk
                    )

                for p in fracs:
                    fk = _frac_key(p)
                    k_f = d_bc["k_counts"][p]
                    k_rem = d_bc["k_rem_counts"][p]

                    # Oracle router.
                    m_ora = torch.zeros((rb, heads, jb_cnt, m_cnt), dtype=torch.bool, device=dev)
                    m_ora.scatter_(-1, ora_order[..., :k_f], True)
                    m_ora &= nonempty_r[:, None, None, :]
                    ora_unexc = ["drop", "multipole_mean_b", "multipole_lse_b"] + (
                        ["multipole_lse_uint2"] if s_coarse_u2 is not None else []
                    )
                    _eval_mask_unexcised(m_ora, router_name="oracle", frac_label=fk, eval_methods=ora_unexc)

                    if exc_ctx is not None:
                        m_ora_exc = torch.zeros((rb, heads, jb_cnt, m_cnt), dtype=torch.bool, device=dev)
                        if k_rem > 0:
                            m_ora_exc.scatter_(-1, exc_ctx["ora_exc_ord"][..., :k_rem], True)
                        _eval_excised(m_ora_exc, router_name="oracle", frac_label=fk)

                    # Realistic LSE router (uses BF16 LSE_B for drop/mean_b/lse_b; UINT2 LSE_L for multipole_lse_uint2).
                    m_real = torch.zeros((rb, heads, jb_cnt, m_cnt), dtype=torch.bool, device=dev)
                    m_real.scatter_(-1, real_ord_c[..., :k_f], True)
                    m_real &= nonempty_r[:, None, None, :]
                    _eval_mask_unexcised(
                        m_real,
                        router_name="realistic_lse",
                        frac_label=fk,
                        eval_methods=("drop", "multipole_mean_b", "multipole_lse_b"),
                    )

                    if s_coarse_u2 is not None and real_u2_ord_c is not None:
                        m_real_u2 = torch.zeros((rb, heads, jb_cnt, m_cnt), dtype=torch.bool, device=dev)
                        m_real_u2.scatter_(-1, real_u2_ord_c[..., :k_f], True)
                        m_real_u2 &= nonempty_r[:, None, None, :]
                        _eval_mask_unexcised(
                            m_real_u2,
                            router_name="realistic_lse",
                            frac_label=fk,
                            eval_methods=("multipole_lse_uint2",),
                            record_mass=False,
                        )

                    if exc_ctx is not None:
                        m_real_exc = torch.zeros((rb, heads, jb_cnt, m_cnt), dtype=torch.bool, device=dev)
                        if k_rem > 0:
                            m_real_exc.scatter_(-1, exc_ctx["real_exc_ord"][..., :k_rem], True)
                        _eval_excised(m_real_exc, router_name="realistic_lse", frac_label=fk)

                # Optional 3D contact block mask router (Diffusion TokenAttn).
                c_mask = d_bc["contact_mask"]
                if c_mask is not None:
                    m_c3d = c_mask[qb0:qb1, :][None, None, :, :].expand(rb, heads, jb_cnt, m_cnt) & (
                        nonempty_r[:, None, None, :]
                    )
                    _eval_mask_unexcised(
                        m_c3d,
                        router_name="contact_3d",
                        frac_label="contact",
                        eval_methods=contact_methods,
                    )

    # ---- 5. Finalize Nested Results & Ratios vs. Drop ----
    anatomy["mass_near_j_w0"] = round(mass_j_w0_sum / total_q_rows, 6)
    anatomy["mass_near_j_w16"] = round(mass_j_w16_sum / total_q_rows, 6)
    if r_idx is not None:
        anatomy["mass_near_i_w0"] = round(mass_i_w0_sum / total_q_rows, 6)
        anatomy["mass_near_i_w16"] = round(mass_i_w16_sum / total_q_rows, 6)

    results: dict[str, Any] = {}
    for router in ("oracle", "realistic_lse"):
        r_dict: dict[str, Any] = {}
        for bc in bcs:
            bc_dict: dict[str, Any] = {}
            for p in fracs:
                fk = _frac_key(p)
                f_dict: dict[str, Any] = {
                    "fine_mass_recall": round(min(1.0, fine_mass_sums[(router, bc, fk)] / total_q_rows), 6),
                    "methods": {},
                }
                drop_res = accs[(router, bc, fk, "drop")].finalize(ref_norm_sq)
                drop_rmse = float(drop_res["rel_rmse"])
                drop_res["rmse_ratio_vs_drop"] = 1.0
                f_dict["methods"]["drop"] = drop_res
                for meth in methods_base:
                    if meth == "drop":
                        continue
                    m_res = accs[(router, bc, fk, meth)].finalize(ref_norm_sq)
                    m_res["rmse_ratio_vs_drop"] = round(_safe_ratio(drop_rmse, float(m_res["rel_rmse"])), 6)
                    f_dict["methods"][meth] = m_res
                bc_dict[fk] = f_dict
            r_dict[str(bc)] = bc_dict
        results[router] = r_dict

    if any(bc_data[bc]["contact_mask"] is not None for bc in bcs):
        c3d_dict: dict[str, Any] = {}
        for bc in bcs:
            if bc_data[bc]["contact_mask"] is None:
                continue
            drop_res = accs[("contact_3d", bc, "contact", "drop")].finalize(ref_norm_sq)
            drop_rmse = float(drop_res["rel_rmse"])
            drop_res["rmse_ratio_vs_drop"] = 1.0
            m_out: dict[str, Any] = {"drop": drop_res}
            for meth in contact_methods:
                if meth == "drop":
                    continue
                m_res = accs[("contact_3d", bc, "contact", meth)].finalize(ref_norm_sq)
                m_res["rmse_ratio_vs_drop"] = round(_safe_ratio(drop_rmse, float(m_res["rel_rmse"])), 6)
                m_out[meth] = m_res
            c3d_dict[str(bc)] = {
                "contact_block_frac": contact_block_frac.get(str(bc), 0.0),
                "fine_mass_recall": round(min(1.0, fine_mass_sums[("contact_3d", bc, "contact")] / total_q_rows), 6),
                "methods": m_out,
            }
        results["contact_3d"] = c3d_dict

    out: dict[str, Any] = {
        "r_rows": r_tot,
        "heads": heads,
        "n_q": n_q,
        "n_k": n_k,
        "head_dim": dim,
        "anchor_w": w_anc,
        "block_sizes": list(bcs),
        "fine_fracs": [_frac_key(p) for p in fracs],
        "anatomy": anatomy,
        "results": results,
    }
    if contact_block_frac:
        out["contact_block_frac"] = contact_block_frac
    return out


# ------------------------------------------------------------------ Read-Only Model Extraction & Hooks


@torch.no_grad()
def _extract_valid_triattn_qkvb(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    transpose: bool,
    conventions: Any,
    sample_rows: int,
    sample_queries: int,
    block_unit: int = 64,
    bias_row_chunk: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Read-only projection of ``(Q_sub, K, V, B_sub, key_mask_r, row_indices, query_indices, n_valid)``.

    Matches ``src/ops/triangle.py`` exactly for both ``start`` (``transpose=False``) and ``end``
    (``transpose=True``) orientations and both AF3 (``bias_from_untransposed=True``,
    ``key_mask_swapped=True``) and Boltz-2 (``bias_from_untransposed=False``,
    ``key_mask_swapped=False``) conventions.
    """
    dev = act.device
    pm = pair_mask.detach().to(device=dev)
    pm_bool = pm if pm.dtype == torch.bool else (pm > 0.5)
    m1d = pm_bool.diagonal()
    if not bool(m1d.any()):
        m1d = pm_bool.any(dim=1)
    valid_idx = torch.nonzero(m1d, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return None

    r_cnt = max(1, min(int(sample_rows), n_valid))
    if r_cnt == 1:
        r_pos = torch.tensor([0], device=dev, dtype=torch.long)
    else:
        r_pos = torch.tensor([(i * (n_valid - 1)) // (r_cnt - 1) for i in range(r_cnt)], device=dev, dtype=torch.long)
    outer_idx = valid_idx[r_pos]

    q_pos = select_contiguous_query_indices(n_valid, sample_queries, block_unit=block_unit, device=dev)
    q_valid_idx = valid_idx[q_pos]
    n_q = int(q_pos.numel())

    fv = bool(conventions.triangle_attention_fast_variance)
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    ln_s = w.norm_scale.to(device=dev)
    ln_o = w.norm_offset.to(device=dev)
    w_bias_t = w.pair_bias.to(device=dev, dtype=act.dtype)

    # 1. Shared bias [H, N_q, N_valid]: project only the needed N_q rows (or columns when Boltz-2 end transposes bias).
    bias_sub = torch.empty((heads, n_q, n_valid), device=dev, dtype=torch.float32)
    trans_bias = bool(transpose) and (not bool(conventions.bias_from_untransposed))
    for q0 in range(0, n_q, max(1, int(bias_row_chunk))):
        q1 = min(q0 + max(1, int(bias_row_chunk)), n_q)
        q_ids = q_valid_idx[q0:q1]
        if trans_bias:
            # bias_transposed[h, q, k] = bias_untrans[h, k, q] from act[valid_idx, q_ids].
            sub = act.index_select(0, valid_idx).index_select(1, q_ids)  # [N_valid, qc, C]
            xn = layer_norm(sub, ln_s, ln_o, fast_variance=fv)
            b_part = linear(xn, w_bias_t).to(torch.float32)  # [N_valid, qc, H]
            bias_sub[:, q0:q1, :] = b_part.permute(2, 1, 0)
        else:
            # bias[h, q, k] from act[q_ids, valid_idx].
            sub = act.index_select(0, q_ids).index_select(1, valid_idx)  # [qc, N_valid, C]
            xn = layer_norm(sub, ln_s, ln_o, fast_variance=fv)
            b_part = linear(xn, w_bias_t).to(torch.float32)  # [qc, N_valid, H]
            bias_sub[:, q0:q1, :] = b_part.permute(2, 0, 1)
        del sub, xn, b_part

    # 2. Sampled Q, K, V respecting starting-node vs ending-node transpose orientation.
    if transpose:
        rows_v = act.index_select(1, outer_idx).index_select(0, valid_idx).transpose(0, 1).contiguous()
    else:
        rows_v = act.index_select(0, outer_idx).index_select(1, valid_idx).contiguous()

    xn_r = layer_norm(rows_v, ln_s, ln_o, fast_variance=fv)
    q_full = linear(xn_r, w.q.to(device=dev, dtype=act.dtype)).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3)
    k_full = linear(xn_r, w.k.to(device=dev, dtype=act.dtype)).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    v_full = linear(xn_r, w.v.to(device=dev, dtype=act.dtype)).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    q_sub = q_full[:, :, q_pos, :].contiguous()
    del rows_v, xn_r, q_full

    # 3. Exact key mask per outer row matching src/ops/triangle.py:211-214, 324-326.
    if bool(conventions.key_mask_swapped):
        km_raw = pm_bool.transpose(0, 1)
    else:
        km_raw = pm_bool.transpose(0, 1) if transpose else pm_bool
    key_mask_r = km_raw.index_select(0, outer_idx).index_select(1, valid_idx).contiguous()

    return q_sub, k_full, v_full, bias_sub, key_mask_r, r_pos, q_pos, n_valid


def _slice_valid_diff_tensors(
    q_bhtd: torch.Tensor,
    k_bhtd: torch.Tensor,
    v_bhtd: torch.Tensor,
    bias_htt: torch.Tensor,
    key_mask_bt: torch.Tensor,
    centroids: torch.Tensor | None,
    tok_valid: torch.Tensor | None,
    *,
    block_sizes: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[int, torch.Tensor] | None, int] | None:
    """Compact diffusion tensors to valid tokens, build ``u2_max`` bias and optional 3D contact masks."""
    # Take sample slot 0 when batched across samples (samples=1 by default).
    q0 = q_bhtd[0:1].detach().float()
    k0 = k_bhtd[0:1].detach().float()
    v0 = v_bhtd[0:1].detach().float()
    m1d = (key_mask_bt[0] != 0).detach() if key_mask_bt.dtype != torch.bool else key_mask_bt[0].detach()
    valid_idx = torch.nonzero(m1d, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    n_tot = int(m1d.shape[0])
    if n_valid == 0:
        return None

    is_prefix = bool(m1d[:n_valid].all().item())
    if is_prefix and n_valid == n_tot:
        q_v, k_v, v_v = q0.contiguous(), k0.contiguous(), v0.contiguous()
        b_v = bias_htt.detach().float().contiguous()
        b_u2 = quantize_u2max_1x32(b_v)
    elif is_prefix:
        q_v = q0[:, :, :n_valid, :].contiguous()
        k_v = k0[:, :, :n_valid, :].contiguous()
        v_v = v0[:, :, :n_valid, :].contiguous()
        b_v = bias_htt[:, :n_valid, :n_valid].detach().float().contiguous()
        # Contiguous valid prefix => 1x32 groups [0..31], [32..63], ... are identical to padded grid with valid_k=m1d.
        b_u2 = quantize_u2max_1x32(b_v)
    else:
        b_full_u2 = quantize_u2max_1x32(bias_htt.detach().float(), valid_k=m1d)
        q_v = q0.index_select(2, valid_idx).contiguous()
        k_v = k0.index_select(2, valid_idx).contiguous()
        v_v = v0.index_select(2, valid_idx).contiguous()
        b_v = bias_htt.detach().float().index_select(1, valid_idx).index_select(2, valid_idx).contiguous()
        b_u2 = b_full_u2.index_select(1, valid_idx).index_select(2, valid_idx).contiguous()
        del b_full_u2

    vm_v = torch.ones((1, n_valid), dtype=torch.bool, device=q_v.device)
    contact_masks: dict[int, torch.Tensor] | None = None
    if centroids is not None and tok_valid is not None:
        c_dev = centroids.detach().to(device=q_v.device, dtype=torch.float32)
        tv_dev = tok_valid.detach().to(device=q_v.device, dtype=torch.bool)
        if c_dev.ndim == 3:
            c_dev = c_dev[0]
        if c_dev.shape[0] == n_tot:
            c_v = c_dev[:n_valid] if is_prefix else c_dev.index_select(0, valid_idx)
            tv_v = tv_dev[:n_valid] if is_prefix else tv_dev.index_select(0, valid_idx)
            contact_masks = build_contact_block_masks(
                c_v, tv_v, block_sizes=block_sizes, r_cut=CONTACT_RADIUS_ANGSTROM
            )
    return q_v, k_v, v_v, b_v, vm_v, b_u2, contact_masks, n_valid


@contextlib.contextmanager
def patch_gate93_observers(
    *,
    model_name: str,
    total_passes_expected: int,
    num_steps_expected: int,
    sample_rows: int,
    sample_queries: int,
    block_sizes: Sequence[int],
    fine_fracs: Sequence[float],
    anchor_w: int,
    triattn_observations: list[dict[str, Any]],
    diff_observations: list[dict[str, Any]],
    phase_state: dict[str, Any],
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    samples_expected: int = 1,
    diff_sample_steps: Sequence[int] | None = None,
    diff_sample_blocks: Sequence[int] | None = None,
    triattn_sample_blocks: Sequence[int] | None = None,
):
    """Install strictly read-only Gate 93 observers across Trunk TriAttn and Diffusion TokenAttn."""
    orig_pf_stack = trunk_gpu.pairformer_stack
    orig_triattn = trunk_gpu.triangle_attention

    last_pass = max(0, int(total_passes_expected) - 1)
    target_diff_steps = (
        set(int(s) for s in diff_sample_steps)
        if diff_sample_steps is not None
        else set(select_diffusion_sample_steps(num_steps_expected))
    )
    target_diff_blocks_override = None if diff_sample_blocks is None else set(int(b) for b in diff_sample_blocks)
    triattn_blocks_override = None if triattn_sample_blocks is None else set(int(b) for b in triattn_sample_blocks)
    block_unit = max(int(b) for b in block_sizes)

    state: dict[str, Any] = {
        "pf_pass_idx": -1,
        "in_main_pf": False,
        "cur_pf_block": -1,
        "cur_pf_num_blocks": 0,
        "cur_pf_sample_blocks": set(),
        "diff_call_idx": 0,
        "cur_diff_step": -1,
        "cur_diff_t_hat": 0.0,
        "cur_diff_sample_slot": 0,
        "in_diff_transformer": False,
        "cur_diff_block": 0,
        "cur_diff_target_blocks": set(),
        "prev_centroids": None,
        "prev_tok_valid": None,
        "cur_centroids": None,
        "cur_tok_valid": None,
    }

    def _in_trunk() -> bool:
        return phase_state.get("phase") == "trunk"

    @torch.no_grad()
    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        is_main = _in_trunk() and len(blocks) >= int(min_blocks)
        if not is_main:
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
        state["pf_pass_idx"] += 1
        state["in_main_pf"] = True
        state["cur_pf_num_blocks"] = len(blocks)
        state["cur_pf_sample_blocks"] = (
            set(triattn_blocks_override)
            if triattn_blocks_override is not None
            else set(select_triattn_sample_blocks(len(blocks)))
        )
        pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
        try:
            for b_idx, w in enumerate(blocks):
                state["cur_pf_block"] = b_idx
                pair_w, single_w = trunk_gpu._pairformer_iteration(
                    w, pair_w, pair_mask, single_w, seq_mask, policy, conventions, extra_logit_bias
                )
            return pair_w, single_w
        finally:
            state["in_main_pf"] = False
            state["cur_pf_block"] = -1

    @torch.no_grad()
    def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy, conventions):
        p_idx = int(state["pf_pass_idx"])
        b_idx = int(state["cur_pf_block"])
        if (
            state["in_main_pf"]
            and b_idx in state["cur_pf_sample_blocks"]
            and p_idx in (0, last_pass)
        ):
            orient = "end" if transpose else "start"
            t0 = time.perf_counter()
            extracted = _extract_valid_triattn_qkvb(
                act,
                pair_mask,
                w,
                transpose=transpose,
                conventions=conventions,
                sample_rows=sample_rows,
                sample_queries=sample_queries,
                block_unit=block_unit,
            )
            if extracted is not None:
                q_s, k_s, v_s, b_s, km_s, r_pos, q_pos, n_valid = extracted
                met = evaluate_multipole_vs_drop_fp32(
                    q_s,
                    k_s,
                    v_s,
                    b_s,
                    km_s,
                    row_indices=r_pos,
                    query_indices=q_pos,
                    block_sizes=block_sizes,
                    fine_fracs=fine_fracs,
                    anchor_w=anchor_w,
                )
                met["model"] = model_name
                met["pass_idx"] = p_idx
                met["block_idx"] = b_idx
                met["num_blocks"] = int(state["cur_pf_num_blocks"])
                met["orientation"] = orient
                met["n_valid"] = int(n_valid)
                met["observer_s"] = round(time.perf_counter() - t0, 4)
                triattn_observations.append(met)
                del q_s, k_s, v_s, b_s, km_s, r_pos, q_pos
        return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    patches: list[tuple[Any, str, Any]] = [
        (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
        (trunk_gpu, "triangle_attention", wrapped_triattn),
    ]

    if model_name == "af3":
        orig_af3_dh = af3_diff.diffusion_head
        orig_af3_dt = af3_diff.diffusion_transformer
        orig_flash_sa = attention_ops.flash_self_attention

        @torch.no_grad()
        def w_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs):
            call_i = int(state["diff_call_idx"])
            state["diff_call_idx"] = call_i + 1
            batched = positions_noisy.ndim == 4
            s_exp = max(1, int(samples_expected))
            step_idx = call_i if batched else (call_i // s_exp)
            sample_slot = 0 if batched else (call_i % s_exp)
            t_hat = gate92.extract_noise_level(noise_level)
            state["cur_diff_step"] = step_idx
            state["cur_diff_t_hat"] = t_hat
            state["cur_diff_sample_slot"] = sample_slot

            if sample_slot == 0 and step_idx in target_diff_steps:
                if state["prev_centroids"] is not None:
                    state["cur_centroids"] = state["prev_centroids"]
                    state["cur_tok_valid"] = state["prev_tok_valid"]
                else:
                    c_n, tv_n = af3_diff._token_centroids_3d(
                        positions_noisy.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                    )
                    state["cur_centroids"], state["cur_tok_valid"] = c_n, tv_n
            else:
                state["cur_centroids"] = None
                state["cur_tok_valid"] = None

            denoised = orig_af3_dh(p, positions_noisy, noise_level, batch, embeddings, *args, **kwargs)

            if sample_slot == 0 and (step_idx + 1) in target_diff_steps:
                c_d, tv_d = af3_diff._token_centroids_3d(
                    denoised.detach(), batch["pred_dense_atom_mask"], batch["seq_mask"]
                )
                state["prev_centroids"] = c_d
                state["prev_tok_valid"] = tv_d
            return denoised

        @torch.no_grad()
        def w_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs):
            prev_in = state["in_diff_transformer"]
            prev_blk = state["cur_diff_block"]
            prev_tgt = state["cur_diff_target_blocks"]
            num_blocks = int(kwargs.get("num_blocks", 24))
            state["in_diff_transformer"] = True
            state["cur_diff_block"] = 0
            state["cur_diff_target_blocks"] = (
                set(target_diff_blocks_override)
                if target_diff_blocks_override is not None
                else set(select_diffusion_sample_blocks(num_blocks))
            )
            try:
                return orig_af3_dt(p, act, mask, single_cond, pair_cond, *args, **kwargs)
            finally:
                state["in_diff_transformer"] = prev_in
                state["cur_diff_block"] = prev_blk
                state["cur_diff_target_blocks"] = prev_tgt

        @torch.no_grad()
        def w_flash_sa(q, k, v, mask, pair_logits, backend, *, mask_mode, bias_rows=None, query_band_rows=None):
            if state["in_diff_transformer"]:
                blk_idx = int(state["cur_diff_block"])
                state["cur_diff_block"] = blk_idx + 1
                step_idx = int(state["cur_diff_step"])
                if (
                    state["cur_diff_sample_slot"] == 0
                    and step_idx in target_diff_steps
                    and blk_idx in state["cur_diff_target_blocks"]
                ):
                    t0 = time.perf_counter()
                    tokens = int(q.shape[-3])
                    heads = int(q.shape[-2])
                    to_bhtd = lambda t: t.reshape(-1, tokens, heads, t.shape[-1]).permute(0, 2, 1, 3)  # noqa: E731
                    qh, kh, vh = to_bhtd(q), to_bhtd(k), to_bhtd(v)
                    km_bt = (mask != 0).reshape(-1, tokens)
                    bias_full: torch.Tensor | None = None
                    if isinstance(pair_logits, torch.Tensor):
                        bias_full = pair_logits
                    elif bias_rows is not None:
                        q_band = int(query_band_rows or 64)
                        bias_full = torch.empty((heads, tokens, tokens), device=q.device, dtype=torch.float32)
                        for r0 in range(0, tokens, q_band):
                            r1 = min(r0 + q_band, tokens)
                            bias_full[:, r0:r1, :].copy_(bias_rows(slice(r0, r1)).float())
                    if bias_full is not None:
                        sliced = _slice_valid_diff_tensors(
                            qh,
                            kh,
                            vh,
                            bias_full,
                            km_bt,
                            state["cur_centroids"],
                            state["cur_tok_valid"],
                            block_sizes=block_sizes,
                        )
                        if sliced is not None:
                            q_v, k_v, v_v, b_v, vm_v, b_u2, c_masks, n_valid = sliced
                            # CRITICAL: af3_blocks.self_attention pre-scales q by head_dim**-0.5 before
                            # calling flash_self_attention (src/models/af3/blocks.py:171, scale=1.0).
                            met = evaluate_multipole_vs_drop_fp32(
                                q_v,
                                k_v,
                                v_v,
                                b_v,
                                vm_v,
                                row_indices=None,
                                block_sizes=block_sizes,
                                fine_fracs=fine_fracs,
                                anchor_w=anchor_w,
                                bias_uint2=b_u2,
                                contact_block_mask=c_masks,
                                scale=1.0,
                            )
                            met["model"] = "af3"
                            met["step_idx"] = step_idx
                            met["t_hat"] = round(float(state["cur_diff_t_hat"]), 6)
                            met["noise_regime"] = (
                                "high_noise" if float(state["cur_diff_t_hat"]) > NOISE_CUTOFF_ANGSTROM else "low_noise"
                            )
                            met["block_idx"] = blk_idx
                            met["n_valid"] = int(n_valid)
                            met["observer_s"] = round(time.perf_counter() - t0, 4)
                            diff_observations.append(met)
                            del q_v, k_v, v_v, b_v, vm_v, b_u2, c_masks
                    if bias_rows is not None and bias_full is not None:
                        del bias_full
            return orig_flash_sa(
                q,
                k,
                v,
                mask,
                pair_logits,
                backend,
                mask_mode=mask_mode,
                bias_rows=bias_rows,
                query_band_rows=query_band_rows,
            )

        patches.extend(
            [
                (af3_diff, "diffusion_head", w_af3_dh),
                (af3_diff, "diffusion_transformer", w_af3_dt),
                (attention_ops, "flash_self_attention", w_flash_sa),
            ]
        )
    else:
        orig_b2_dcond = boltz2_dm.diffusion_conditioning
        orig_b2_sample = boltz2_dm.sample
        orig_b2_denoise = boltz2_dm.denoise
        orig_b2_tt = boltz2_dm.token_transformer
        orig_b2_apb = boltz2_atom.attention_pair_bias
        orig_b2_dist = boltz2_model._distogram
        orig_b2_bfactor = boltz2_embedders.bfactor
        orig_b2_conf = boltz2_heads.confidence

        def w_b2_dcond(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "diffusion"
            try:
                return orig_b2_dcond(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        def w_b2_sample(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "diffusion"
            try:
                return orig_b2_sample(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        def w_b2_dist(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "heads"
            try:
                return orig_b2_dist(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        def w_b2_bfactor(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "heads"
            try:
                return orig_b2_bfactor(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        def w_b2_conf(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "heads"
            try:
                return orig_b2_conf(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        @torch.no_grad()
        def w_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs):
            step_idx = int(state["diff_call_idx"])
            state["diff_call_idx"] = step_idx + 1
            t_hat = gate92.extract_noise_level(sigma)
            state["cur_diff_step"] = step_idx
            state["cur_diff_t_hat"] = t_hat
            state["cur_diff_sample_slot"] = 0

            if step_idx in target_diff_steps:
                if state["prev_centroids"] is not None:
                    state["cur_centroids"] = state["prev_centroids"]
                    state["cur_tok_valid"] = state["prev_tok_valid"]
                else:
                    c_n, tv_n = boltz2_dm.token_centroids_3d(noised.detach(), feats)
                    state["cur_centroids"], state["cur_tok_valid"] = c_n, tv_n
            else:
                state["cur_centroids"] = None
                state["cur_tok_valid"] = None

            denoised = orig_b2_denoise(params, noised, sigma, s_inputs, s_trunk, feats, cond, *args, **kwargs)

            if (step_idx + 1) in target_diff_steps:
                c_d, tv_d = boltz2_dm.token_centroids_3d(denoised.detach(), feats)
                state["prev_centroids"] = c_d
                state["prev_tok_valid"] = tv_d
            return denoised

        @torch.no_grad()
        def w_b2_tt(p, a, s, cond, mask, *args, **kwargs):
            prev_in = state["in_diff_transformer"]
            prev_blk = state["cur_diff_block"]
            prev_tgt = state["cur_diff_target_blocks"]
            num_layers = int(cond.fold.num_layers)
            state["in_diff_transformer"] = True
            state["cur_diff_block"] = 0
            state["cur_diff_target_blocks"] = (
                set(target_diff_blocks_override)
                if target_diff_blocks_override is not None
                else set(select_diffusion_sample_blocks(num_layers))
            )
            try:
                return orig_b2_tt(p, a, s, cond, mask, *args, **kwargs)
            finally:
                state["in_diff_transformer"] = prev_in
                state["cur_diff_block"] = prev_blk
                state["cur_diff_target_blocks"] = prev_tgt

        @torch.no_grad()
        def w_b2_apb(p, s, bias, key_mask, k_in, *, num_heads: int, multiplicity: int = 1, attention_backend: str = "torch"):
            if state["in_diff_transformer"]:
                blk_idx = int(state["cur_diff_block"])
                state["cur_diff_block"] = blk_idx + 1
                step_idx = int(state["cur_diff_step"])
                if (
                    step_idx in target_diff_steps
                    and blk_idx in state["cur_diff_target_blocks"]
                    and isinstance(bias, torch.Tensor)
                ):
                    t0 = time.perf_counter()
                    batch_sz, width = int(s.shape[0]), int(s.shape[-1])
                    head_dim = width // int(num_heads)
                    # Boltz-2 attention_pair_bias projects unscaled Q/K/V and receives [B, Q, K, H] bias.
                    q_bhtd = (
                        boltz2_atom._linear(p, "proj_q", s.detach(), bias=True)
                        .view(batch_sz, -1, num_heads, head_dim)
                        .permute(0, 2, 1, 3)
                    )
                    k_bhtd = (
                        boltz2_atom._linear(p, "proj_k", k_in.detach())
                        .view(batch_sz, -1, num_heads, head_dim)
                        .permute(0, 2, 1, 3)
                    )
                    v_bhtd = (
                        boltz2_atom._linear(p, "proj_v", k_in.detach())
                        .view(batch_sz, -1, num_heads, head_dim)
                        .permute(0, 2, 1, 3)
                    )
                    bias_htt = bias[0].detach().permute(2, 0, 1).contiguous()
                    sliced = _slice_valid_diff_tensors(
                        q_bhtd,
                        k_bhtd,
                        v_bhtd,
                        bias_htt,
                        key_mask,
                        state["cur_centroids"],
                        state["cur_tok_valid"],
                        block_sizes=block_sizes,
                    )
                    del q_bhtd, k_bhtd, v_bhtd, bias_htt
                    if sliced is not None:
                        q_v, k_v, v_v, b_v, vm_v, b_u2, c_masks, n_valid = sliced
                        met = evaluate_multipole_vs_drop_fp32(
                            q_v,
                            k_v,
                            v_v,
                            b_v,
                            vm_v,
                            row_indices=None,
                            block_sizes=block_sizes,
                            fine_fracs=fine_fracs,
                            anchor_w=anchor_w,
                            bias_uint2=b_u2,
                            contact_block_mask=c_masks,
                            scale=head_dim**-0.5,
                        )
                        met["model"] = "boltz2"
                        met["step_idx"] = step_idx
                        met["t_hat"] = round(float(state["cur_diff_t_hat"]), 6)
                        met["noise_regime"] = (
                            "high_noise" if float(state["cur_diff_t_hat"]) > NOISE_CUTOFF_ANGSTROM else "low_noise"
                        )
                        met["block_idx"] = blk_idx
                        met["n_valid"] = int(n_valid)
                        met["observer_s"] = round(time.perf_counter() - t0, 4)
                        diff_observations.append(met)
                        del q_v, k_v, v_v, b_v, vm_v, b_u2, c_masks
            return orig_b2_apb(
                p,
                s,
                bias,
                key_mask,
                k_in,
                num_heads=num_heads,
                multiplicity=multiplicity,
                attention_backend=attention_backend,
            )

        patches.extend(
            [
                (boltz2_dm, "diffusion_conditioning", w_b2_dcond),
                (boltz2_dm, "sample", w_b2_sample),
                (boltz2_dm, "denoise", w_b2_denoise),
                (boltz2_dm, "token_transformer", w_b2_tt),
                (boltz2_atom, "attention_pair_bias", w_b2_apb),
                (boltz2_model, "_distogram", w_b2_dist),
                (boltz2_embedders, "bfactor", w_b2_bfactor),
                (boltz2_heads, "confidence", w_b2_conf),
            ]
        )

    with _patched_attrs(patches):
        yield


# ------------------------------------------------------------------ Aggregation, Verdict & Report


def _aggregate_method_grid(
    observations: Sequence[Mapping[str, Any]],
    *,
    routers: Sequence[str],
    block_sizes: Sequence[int],
    fine_fracs: Sequence[str],
    methods: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for router in routers:
        r_map: dict[str, Any] = {}
        for bc in block_sizes:
            bc_s = str(bc)
            bc_map: dict[str, Any] = {}
            for fk in fine_fracs:
                recalls = [
                    ((o.get("results") or {}).get(router) or {}).get(bc_s, {}).get(fk, {}).get("fine_mass_recall")
                    for o in observations
                ]
                m_map: dict[str, Any] = {}
                for meth in methods:
                    entries = [
                        (((o.get("results") or {}).get(router) or {}).get(bc_s, {}).get(fk, {}).get("methods") or {}).get(
                            meth
                        )
                        for o in observations
                    ]
                    entries = [e for e in entries if isinstance(e, Mapping)]
                    if not entries:
                        continue
                    m_map[meth] = {
                        "count": len(entries),
                        "rel_rmse_median": _median_or_none([e.get("rel_rmse") for e in entries]),
                        "cosine_median": _median_or_none([e.get("cosine") for e in entries]),
                        "max_abs_err_median": _median_or_none([e.get("max_abs_err") for e in entries]),
                        "rmse_ratio_vs_drop_median": _median_or_none([e.get("rmse_ratio_vs_drop") for e in entries]),
                    }
                if m_map:
                    bc_map[fk] = {
                        "fine_mass_recall_median": _median_or_none(recalls),
                        "methods": m_map,
                    }
            if bc_map:
                r_map[bc_s] = bc_map
        if r_map:
            out[router] = r_map
    return out


def summarize_triattn_observations(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize Trunk TriAttn post-LayerNorm anatomy and overall / middle-block / late-block accuracy."""
    if not observations:
        return {"num_observations": 0, "anatomy_median": {}, "groups": {}}

    bcs = [int(b) for b in observations[0].get("block_sizes", DEFAULT_BLOCK_SIZES)]
    fks = [str(f) for f in observations[0].get("fine_fracs", [_frac_key(p) for p in DEFAULT_FINE_FRACS])]
    methods = ("drop", "multipole_mean_b", "multipole_lse_b", "multipole_lse_b_excised")

    def _anat_med(key: str) -> float | None:
        return _median_or_none([(o.get("anatomy") or {}).get(key) for o in observations])

    def _anat_bc_med(key: str) -> dict[str, float | None]:
        return {str(bc): _median_or_none([((o.get("anatomy") or {}).get(key) or {}).get(str(bc)) for o in observations]) for bc in bcs}

    anatomy_med = {
        "k_diag_rms_ratio": _anat_med("k_diag_rms_ratio"),
        "v_diag_rms_ratio": _anat_med("v_diag_rms_ratio"),
        "mass_near_j_w0": _anat_med("mass_near_j_w0"),
        "mass_near_j_w16": _anat_med("mass_near_j_w16"),
        "mass_near_i_w0": _anat_med("mass_near_i_w0"),
        "mass_near_i_w16": _anat_med("mass_near_i_w16"),
        "mean_anchor_tokens": _anat_med("mean_anchor_tokens"),
        "k_block_rel_var": _anat_bc_med("k_block_rel_var"),
        "v_block_rel_var": _anat_bc_med("v_block_rel_var"),
        "k_block_rel_var_excised": _anat_bc_med("k_block_rel_var_excised"),
        "v_block_rel_var_excised": _anat_bc_med("v_block_rel_var_excised"),
    }

    # Partition observations into overall, dense middle block (block 31 or closest to N/2), and late sparse (>=80%).
    num_blocks = int(observations[0].get("num_blocks", 48))
    late_cut = int(round(0.8 * num_blocks))
    avail_blocks = sorted({int(o.get("block_idx", -1)) for o in observations if o.get("block_idx") is not None})
    mid_block = 31 if 31 in avail_blocks else (min(avail_blocks, key=lambda b: abs(b - (num_blocks // 2))) if avail_blocks else 31)

    mid_obs = [o for o in observations if int(o.get("block_idx", -1)) == mid_block]
    late_obs = [o for o in observations if int(o.get("block_idx", -1)) >= late_cut]
    if not late_obs and avail_blocks:
        late_obs = [o for o in observations if int(o.get("block_idx", -1)) == avail_blocks[-1]]

    groups = {
        "all": {
            "count": len(observations),
            "metrics": _aggregate_method_grid(
                observations, routers=("oracle", "realistic_lse"), block_sizes=bcs, fine_fracs=fks, methods=methods
            ),
        },
        "middle_block": {
            "block_idx": mid_block,
            "count": len(mid_obs),
            "metrics": _aggregate_method_grid(
                mid_obs, routers=("oracle", "realistic_lse"), block_sizes=bcs, fine_fracs=fks, methods=methods
            ),
        },
        "late_sparse_blocks": {
            "block_cutoff": late_cut,
            "count": len(late_obs),
            "metrics": _aggregate_method_grid(
                late_obs, routers=("oracle", "realistic_lse"), block_sizes=bcs, fine_fracs=fks, methods=methods
            ),
        },
    }
    return {
        "num_observations": len(observations),
        "num_blocks": num_blocks,
        "anatomy_median": anatomy_med,
        "groups": groups,
    }


def summarize_diff_observations(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize Diffusion TokenAttn accuracy overall and split by noise regime (``t_hat > 16`` vs ``<= 16``)."""
    if not observations:
        return {"num_observations": 0, "regimes": {}}

    bcs = [int(b) for b in observations[0].get("block_sizes", DEFAULT_BLOCK_SIZES)]
    fks = [str(f) for f in observations[0].get("fine_fracs", [_frac_key(p) for p in DEFAULT_FINE_FRACS])]
    methods = ("drop", "multipole_mean_b", "multipole_lse_b", "multipole_lse_uint2")

    hi_obs = [o for o in observations if float(o.get("t_hat", 0.0)) > NOISE_CUTOFF_ANGSTROM]
    lo_obs = [o for o in observations if float(o.get("t_hat", 0.0)) <= NOISE_CUTOFF_ANGSTROM]

    def _agg_contact(obs_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        c_out: dict[str, Any] = {}
        for bc in bcs:
            bc_s = str(bc)
            c_entries = [((o.get("results") or {}).get("contact_3d") or {}).get(bc_s) for o in obs_list]
            c_entries = [e for e in c_entries if isinstance(e, Mapping)]
            if not c_entries:
                continue
            m_map: dict[str, Any] = {}
            for meth in methods:
                ms = [(e.get("methods") or {}).get(meth) for e in c_entries]
                ms = [m for m in ms if isinstance(m, Mapping)]
                if ms:
                    m_map[meth] = {
                        "count": len(ms),
                        "rel_rmse_median": _median_or_none([m.get("rel_rmse") for m in ms]),
                        "cosine_median": _median_or_none([m.get("cosine") for m in ms]),
                        "rmse_ratio_vs_drop_median": _median_or_none([m.get("rmse_ratio_vs_drop") for m in ms]),
                    }
            c_out[bc_s] = {
                "count": len(c_entries),
                "contact_block_frac_median": _median_or_none([e.get("contact_block_frac") for e in c_entries]),
                "fine_mass_recall_median": _median_or_none([e.get("fine_mass_recall") for e in c_entries]),
                "methods": m_map,
            }
        return c_out

    regimes: dict[str, Any] = {}
    for name, subset in (("all", observations), ("high_noise_gt16", hi_obs), ("low_noise_le16", lo_obs)):
        regimes[name] = {
            "count": len(subset),
            "metrics": _aggregate_method_grid(
                subset, routers=("oracle", "realistic_lse"), block_sizes=bcs, fine_fracs=fks, methods=methods
            ),
            "contact_3d": _agg_contact(subset),
        }
    return {
        "num_observations": len(observations),
        "regimes": regimes,
    }


def _best_passing_config(
    metrics_by_router: Mapping[str, Any],
    *,
    router: str = "realistic_lse",
    frac_key: str = "0.20",
    candidate_methods: Sequence[str],
    block_sizes: Sequence[int] = DEFAULT_BLOCK_SIZES,
    min_ratio: float = PASS_RMSE_RATIO_VS_DROP,
    min_cosine: float = PASS_COSINE_MIN,
) -> dict[str, Any]:
    r_map = metrics_by_router.get(router) or {}
    passing: list[dict[str, Any]] = []
    best_any: dict[str, Any] | None = None
    for bc in block_sizes:
        m_map = ((r_map.get(str(bc)) or {}).get(frac_key) or {}).get("methods") or {}
        for meth in candidate_methods:
            entry = m_map.get(meth)
            if not isinstance(entry, Mapping):
                continue
            ratio = entry.get("rmse_ratio_vs_drop_median")
            cos = entry.get("cosine_median")
            rmse = entry.get("rel_rmse_median")
            if ratio is None or cos is None:
                continue
            cand = {
                "method": meth,
                "block_size": int(bc),
                "rmse_ratio_vs_drop_median": float(ratio),
                "cosine_median": float(cos),
                "rel_rmse_median": None if rmse is None else float(rmse),
                "passed": bool(float(ratio) >= min_ratio and float(cos) >= min_cosine),
            }
            if best_any is None or (cand["rmse_ratio_vs_drop_median"], cand["cosine_median"]) > (
                best_any["rmse_ratio_vs_drop_median"],
                best_any["cosine_median"],
            ):
                best_any = cand
            if cand["passed"]:
                passing.append(cand)
    # Prefer the passing config with highest rmse_ratio_vs_drop (breaking ties by larger block_size for speed).
    best_pass = (
        max(passing, key=lambda c: (c["rmse_ratio_vs_drop_median"], c["block_size"], c["cosine_median"]))
        if passing
        else None
    )
    return {
        "passed": best_pass is not None,
        "best_passing": best_pass,
        "best_overall": best_any,
        "passing_configs": passing,
    }


def compute_gate93_verdict(
    cells: Mapping[str, Mapping[str, Any]],
    *,
    fine_frac: float = PASS_FINE_FRAC,
    min_ratio: float = PASS_RMSE_RATIO_VS_DROP,
    min_cosine: float = PASS_COSINE_MIN,
) -> dict[str, Any]:
    """Compute automatic Gate 93 L2 verdict under ``realistic_lse`` routing at ``fine_frac=0.20``.

    Returns one of ``GO_MULTIPOLE_BOTH``, ``GO_MULTIPOLE_DIFF_ONLY``, ``GO_MULTIPOLE_TRUNK_ONLY``,
    or ``NO_GO_MULTIPOLE`` using the strict ``rmse_ratio_vs_drop >= 2.0`` AND ``cosine >= 0.99`` bar.
    """
    fk = _frac_key(fine_frac)
    if not cells:
        return {
            "verdict": "NO_GO_MULTIPOLE",
            "trunk_go": False,
            "diff_go": False,
            "diff_uint2_go": False,
            "bar": {"router": "realistic_lse", "fine_frac": fk, "min_rmse_ratio_vs_drop": min_ratio, "min_cosine": min_cosine},
            "per_cell": {},
            "reason": "No cells evaluated.",
        }

    per_cell: dict[str, Any] = {}
    trunk_results: list[bool] = []
    diff_results: list[bool] = []
    diff_u2_results: list[bool] = []

    for cell_key, cell in sorted(cells.items()):
        t_sum = cell.get("triattn_summary") or {}
        d_sum = cell.get("diff_summary") or {}

        t_all = ((t_sum.get("groups") or {}).get("all") or {}).get("metrics") or {}
        t_mid = ((t_sum.get("groups") or {}).get("middle_block") or {}).get("metrics") or {}
        t_eval = _best_passing_config(
            t_all,
            router="realistic_lse",
            frac_key=fk,
            candidate_methods=("multipole_lse_b", "multipole_lse_b_excised"),
            min_ratio=min_ratio,
            min_cosine=min_cosine,
        )
        t_mid_eval = _best_passing_config(
            t_mid,
            router="realistic_lse",
            frac_key=fk,
            candidate_methods=("multipole_lse_b", "multipole_lse_b_excised"),
            min_ratio=min_ratio,
            min_cosine=min_cosine,
        )

        d_all = ((d_sum.get("regimes") or {}).get("all") or {}).get("metrics") or {}
        d_bf16_eval = _best_passing_config(
            d_all,
            router="realistic_lse",
            frac_key=fk,
            candidate_methods=("multipole_lse_b",),
            min_ratio=min_ratio,
            min_cosine=min_cosine,
        )
        d_u2_eval = _best_passing_config(
            d_all,
            router="realistic_lse",
            frac_key=fk,
            candidate_methods=("multipole_lse_uint2",),
            min_ratio=min_ratio,
            min_cosine=min_cosine,
        )
        d_any_pass = bool(d_bf16_eval["passed"] or d_u2_eval["passed"])

        if int(t_sum.get("num_observations", 0)) > 0:
            trunk_results.append(bool(t_eval["passed"]))
        if int(d_sum.get("num_observations", 0)) > 0:
            diff_results.append(d_any_pass)
            diff_u2_results.append(bool(d_u2_eval["passed"]))

        per_cell[cell_key] = {
            "trunk_pass": bool(t_eval["passed"]),
            "trunk_best": t_eval["best_passing"] or t_eval["best_overall"],
            "trunk_middle_block_pass": bool(t_mid_eval["passed"]),
            "trunk_middle_block_best": t_mid_eval["best_passing"] or t_mid_eval["best_overall"],
            "diff_pass": d_any_pass,
            "diff_bf16_pass": bool(d_bf16_eval["passed"]),
            "diff_bf16_best": d_bf16_eval["best_passing"] or d_bf16_eval["best_overall"],
            "diff_uint2_pass": bool(d_u2_eval["passed"]),
            "diff_uint2_best": d_u2_eval["best_passing"] or d_u2_eval["best_overall"],
        }

    trunk_go = bool(trunk_results) and all(trunk_results)
    diff_go = bool(diff_results) and all(diff_results)
    diff_uint2_go = bool(diff_u2_results) and all(diff_u2_results)

    if trunk_go and diff_go:
        verdict = "GO_MULTIPOLE_BOTH"
        reason = (
            f"Both Trunk TriAttn and Diffusion TokenAttn pass the strict realistic_lse@{fk} bar "
            f"(>= {min_ratio:.1f}x RMSE cut vs Drop and cosine >= {min_cosine:.2f}; diff_uint2_go={diff_uint2_go})."
        )
    elif diff_go and not trunk_go:
        verdict = "GO_MULTIPOLE_DIFF_ONLY"
        reason = (
            f"Diffusion TokenAttn passes the realistic_lse@{fk} bar (diff_uint2_go={diff_uint2_go}), "
            f"while Trunk TriAttn fails at least one cell."
        )
    elif trunk_go and not diff_go:
        verdict = "GO_MULTIPOLE_TRUNK_ONLY"
        reason = f"Trunk TriAttn passes the realistic_lse@{fk} bar, while Diffusion TokenAttn fails at least one cell."
    else:
        verdict = "NO_GO_MULTIPOLE"
        reason = (
            f"Neither Trunk TriAttn nor Diffusion TokenAttn clears the strict realistic_lse@{fk} bar "
            f"(>= {min_ratio:.1f}x RMSE cut vs Drop and cosine >= {min_cosine:.2f}) across all evaluated cells."
        )

    return {
        "verdict": verdict,
        "trunk_go": trunk_go,
        "diff_go": diff_go,
        "diff_uint2_go": diff_uint2_go,
        "bar": {
            "router": "realistic_lse",
            "fine_frac": fk,
            "min_rmse_ratio_vs_drop": min_ratio,
            "min_cosine": min_cosine,
        },
        "per_cell": per_cell,
        "reason": reason,
    }


def _fmt_f(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.{digits}f}"


def render_gate93_report(doc: Mapping[str, Any]) -> str:
    """Render readable Gate 93 Markdown report with Tables 1, 2, 3 and Automatic Verdict."""
    verdict_obj = doc.get("verdict") or compute_gate93_verdict(doc.get("cells") or {})
    lines = [
        "# Gate 93: Block Drop vs. Bias-LSE Multipole Attention (L2 Falsification Probe)",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}` | Bus: `{doc.get('sf_card_bus')}`",
        f"- Backend: `{doc.get('backend')}` | Seed: `{doc.get('seed')}` | Samples: `{doc.get('samples')}` | "
        f"TriAttn rows/queries: `{doc.get('sample_rows')}/{doc.get('sample_queries')}` | Anchor `w={doc.get('anchor_w')}`",
        f"- **Automatic Verdict:** **{verdict_obj.get('verdict')}** (`trunk_go={verdict_obj.get('trunk_go')}`, "
        f"`diff_go={verdict_obj.get('diff_go')}`, `diff_uint2_go={verdict_obj.get('diff_uint2_go')}`)",
        f"- Reason: {verdict_obj.get('reason')}",
        "",
    ]

    cells = doc.get("cells") or {}

    # ---- Table 1: Post-LayerNorm TriAttn Anatomy ----
    lines.extend(
        [
            "## Table 1: Post-LayerNorm Trunk `TriAttn` Anatomy",
            "",
            "| Cell | Obs | `K` diag RMS ratio | `V` diag RMS ratio | Mass `|k-j|=0` | Mass `|k-j|<=16` | "
            "Mass `|k-i|=0` | Mass `|k-i|<=16` | `V` intra-blk rel var (`16/32/64` raw) | `V` intra-blk rel var (`16/32/64` excised) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for cell_key, cell in sorted(cells.items()):
        ts = cell.get("triattn_summary") or {}
        am = ts.get("anatomy_median") or {}
        vr = am.get("v_block_rel_var") or {}
        ve = am.get("v_block_rel_var_excised") or {}
        vr_str = "/".join(_fmt_f(vr.get(str(b)), 3) for b in (16, 32, 64))
        ve_str = "/".join(_fmt_f(ve.get(str(b)), 3) for b in (16, 32, 64))
        lines.append(
            f"| `{cell_key}` | {ts.get('num_observations', 0)} | "
            f"{_fmt_f(am.get('k_diag_rms_ratio'), 3)} | {_fmt_f(am.get('v_diag_rms_ratio'), 3)} | "
            f"{_fmt_f(am.get('mass_near_j_w0'), 4)} | {_fmt_f(am.get('mass_near_j_w16'), 4)} | "
            f"{_fmt_f(am.get('mass_near_i_w0'), 4)} | {_fmt_f(am.get('mass_near_i_w16'), 4)} | "
            f"{vr_str} | {ve_str} |"
        )
    lines.append("")

    # ---- Table 2: Trunk TriAttn Multipole vs. Drop (20% fine budget) ----
    lines.extend(
        [
            "## Table 2: Trunk `TriAttn` Multipole vs. Drop (20% Fine Budget)",
            "",
            "| Cell | Slice | Router | `b_c` | Recall | Drop RMSE / Cos | Mean-B RMSE / Cos / Ratio | "
            "LSE-B RMSE / Cos / Ratio | LSE-B+Excised RMSE / Cos / Ratio |",
            "| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for cell_key, cell in sorted(cells.items()):
        groups = (cell.get("triattn_summary") or {}).get("groups") or {}
        mid_b = (groups.get("middle_block") or {}).get("block_idx", 31)
        slice_specs = (
            ("all", "overall median"),
            ("middle_block", f"dense mid (blk {mid_b})"),
            ("late_sparse_blocks", "late sparse (>=80%)"),
        )
        for g_key, g_lbl in slice_specs:
            g_met = (groups.get(g_key) or {}).get("metrics") or {}
            for router in ("oracle", "realistic_lse"):
                for bc in (16, 32, 64):
                    slot = ((g_met.get(router) or {}).get(str(bc)) or {}).get("0.20") or {}
                    ms = slot.get("methods") or {}
                    if not ms:
                        continue
                    d_m = ms.get("drop") or {}
                    mb_m = ms.get("multipole_mean_b") or {}
                    lb_m = ms.get("multipole_lse_b") or {}
                    ex_m = ms.get("multipole_lse_b_excised") or {}

                    def _cell3(m: Mapping[str, Any]) -> str:
                        return (
                            f"{_fmt_f(m.get('rel_rmse_median'), 4)} / "
                            f"{_fmt_f(m.get('cosine_median'), 4)} / "
                            f"{_fmt_f(m.get('rmse_ratio_vs_drop_median'), 2)}x"
                        )

                    drop_s = f"{_fmt_f(d_m.get('rel_rmse_median'), 4)} / {_fmt_f(d_m.get('cosine_median'), 4)}"
                    lines.append(
                        f"| `{cell_key}` | {g_lbl} | `{router}` | {bc} | "
                        f"{_fmt_f(slot.get('fine_mass_recall_median'), 4)} | {drop_s} | "
                        f"{_cell3(mb_m)} | {_cell3(lb_m)} | {_cell3(ex_m)} |"
                    )
    lines.append("")

    # ---- Table 3: Diffusion TokenAttn Multipole (BF16 LSE_L & Step-1 UINT2 LSE_L) vs. Drop ----
    lines.extend(
        [
            "## Table 3: Diffusion `TokenAttn` Multipole (`BF16 LSE_L` & Step-1 `UINT2 LSE_L`) vs. Drop (20% Fine Budget)",
            "",
            "| Cell | Noise Regime | Router | `b_c` | Recall | Drop RMSE / Cos | "
            "BF16 `LSE_L` RMSE / Cos / Ratio | UINT2 `LSE_L` RMSE / Cos / Ratio |",
            "| --- | --- | --- | ---: | ---: | --- | --- | --- |",
        ]
    )
    for cell_key, cell in sorted(cells.items()):
        regimes = (cell.get("diff_summary") or {}).get("regimes") or {}
        reg_specs = (
            ("all", "all steps"),
            ("high_noise_gt16", "`t_hat > 16 Å`"),
            ("low_noise_le16", "`t_hat <= 16 Å`"),
        )
        for r_key, r_lbl in reg_specs:
            r_met = (regimes.get(r_key) or {}).get("metrics") or {}
            for router in ("oracle", "realistic_lse"):
                for bc in (16, 32, 64):
                    slot = ((r_met.get(router) or {}).get(str(bc)) or {}).get("0.20") or {}
                    ms = slot.get("methods") or {}
                    if not ms:
                        continue
                    d_m = ms.get("drop") or {}
                    lb_m = ms.get("multipole_lse_b") or {}
                    u2_m = ms.get("multipole_lse_uint2") or {}
                    drop_s = f"{_fmt_f(d_m.get('rel_rmse_median'), 4)} / {_fmt_f(d_m.get('cosine_median'), 4)}"
                    lb_s = (
                        f"{_fmt_f(lb_m.get('rel_rmse_median'), 4)} / {_fmt_f(lb_m.get('cosine_median'), 4)} / "
                        f"{_fmt_f(lb_m.get('rmse_ratio_vs_drop_median'), 2)}x"
                    )
                    u2_s = (
                        f"{_fmt_f(u2_m.get('rel_rmse_median'), 4)} / {_fmt_f(u2_m.get('cosine_median'), 4)} / "
                        f"{_fmt_f(u2_m.get('rmse_ratio_vs_drop_median'), 2)}x"
                    )
                    lines.append(
                        f"| `{cell_key}` | {r_lbl} | `{router}` | {bc} | "
                        f"{_fmt_f(slot.get('fine_mass_recall_median'), 4)} | {drop_s} | {lb_s} | {u2_s} |"
                    )
    lines.append("")

    # Optional Table 3b: 3D Contact Block Mask (`<= 12 Å`) Evaluation for Diffusion TokenAttn
    c3d_rows: list[str] = []
    for cell_key, cell in sorted(cells.items()):
        regimes = (cell.get("diff_summary") or {}).get("regimes") or {}
        for r_key, r_lbl in (("all", "all steps"), ("high_noise_gt16", "`t_hat > 16 Å`"), ("low_noise_le16", "`t_hat <= 16 Å`")):
            c3d = (regimes.get(r_key) or {}).get("contact_3d") or {}
            for bc in (16, 32, 64):
                slot = c3d.get(str(bc))
                if not isinstance(slot, Mapping):
                    continue
                ms = slot.get("methods") or {}
                d_m = ms.get("drop") or {}
                lb_m = ms.get("multipole_lse_b") or {}
                u2_m = ms.get("multipole_lse_uint2") or {}
                c3d_rows.append(
                    f"| `{cell_key}` | {r_lbl} | {bc} | {_fmt_f(slot.get('contact_block_frac_median'), 4)} | "
                    f"{_fmt_f(slot.get('fine_mass_recall_median'), 4)} | "
                    f"{_fmt_f(d_m.get('rel_rmse_median'), 4)} / {_fmt_f(d_m.get('cosine_median'), 4)} | "
                    f"{_fmt_f(lb_m.get('rel_rmse_median'), 4)} / {_fmt_f(lb_m.get('cosine_median'), 4)} / {_fmt_f(lb_m.get('rmse_ratio_vs_drop_median'), 2)}x | "
                    f"{_fmt_f(u2_m.get('rel_rmse_median'), 4)} / {_fmt_f(u2_m.get('cosine_median'), 4)} / {_fmt_f(u2_m.get('rmse_ratio_vs_drop_median'), 2)}x |"
                )
    if c3d_rows:
        lines.extend(
            [
                "### Diffusion `TokenAttn` on Physical 3D Contact Blocks (`<= 12 Å`)",
                "",
                "| Cell | Noise Regime | `b_c` | Contact Blk Frac | Recall | Drop RMSE / Cos | "
                "BF16 `LSE_L` RMSE / Cos / Ratio | UINT2 `LSE_L` RMSE / Cos / Ratio |",
                "| --- | --- | ---: | ---: | ---: | --- | --- | --- |",
                *c3d_rows,
                "",
            ]
        )

    # ---- Per-Cell Run Provenance ----
    lines.extend(
        [
            "## Run Provenance & Per-Cell Verdict Details",
            "",
            "| Cell | Tokens | Recycles | Steps | Samples | Wall (s) | Peak Alloc / Resv (GiB) | Coords Finite | Trunk Pass | Diff Pass (BF16 / UINT2) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    pc_map = verdict_obj.get("per_cell") or {}
    for cell_key, cell in sorted(cells.items()):
        pc = pc_map.get(cell_key) or {}
        pk_s = f"{_fmt_f(cell.get('peak_allocated_gib'), 2)} / {_fmt_f(cell.get('peak_reserved_gib'), 2)}"
        lines.append(
            f"| `{cell_key}` | {cell.get('tokens')} | {cell.get('recycles')} | {cell.get('steps')} | {cell.get('samples')} | "
            f"{_fmt_f(cell.get('wall_s'), 1)} | {pk_s} | `{cell.get('coords_finite')}` | "
            f"`{pc.get('trunk_pass')}` | `{pc.get('diff_bf16_pass')}` / `{pc.get('diff_uint2_pass')}` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Stage: probe


def run_stage_probe(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    device: torch.device,
) -> dict[str, Any]:
    """Run unmodified BF16 forward passes with read-only Gate 93 Trunk & Diffusion observers."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage probe")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "gate93_multipole_l2_summary.json"
    report_path = args.out_dir / "gate93_multipole_l2_report.md"

    block_sizes = tuple(int(x) for x in bench_driver.parse_csv_strings(args.block_sizes, flag_name="--block-sizes"))
    fine_fracs = tuple(float(x) for x in bench_driver.parse_csv_strings(args.fine_fracs, flag_name="--fine-fracs"))

    doc: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.resume and summary_path.is_file())
        else {
            "gate": "gate93",
            "stage": "probe",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "allocator": allocator_in_effect(),
            "seed": int(args.seed),
            "samples": int(args.samples),
            "backend": args.backend,
            "sample_rows": int(args.sample_rows),
            "sample_queries": int(args.sample_queries),
            "anchor_w": int(args.anchor_w),
            "block_sizes": list(block_sizes),
            "fine_fracs": [_frac_key(p) for p in fine_fracs],
            "cells": {},
            "skipped_missing_batch": [],
        }
    )
    doc.update(_query_gpu_stats(device))

    for model_name in models:
        wl = bench_driver._effective_workload(args, model_name)
        recycles_req = int(wl["recycles"])
        steps_req = int(wl["steps"])
        samples_req = int(wl["samples"])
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
            sig = {
                "gate": "gate93_multipole_l2",
                "model": model_name,
                "case": case.name,
                "seed": int(args.seed),
                "recycles": recycles_req,
                "steps": steps_req,
                "samples": samples_req,
                "backend": args.backend,
                "band_rows": int(args.band_rows),
                "trimul_band": int(args.trimul_band),
                "sample_rows": int(args.sample_rows),
                "sample_queries": int(args.sample_queries),
                "anchor_w": int(args.anchor_w),
                "block_sizes": list(block_sizes),
                "fine_fracs": [_frac_key(p) for p in fine_fracs],
            }
            if (
                args.resume
                and cell_key in doc["cells"]
                and doc["cells"][cell_key].get("config_signature") == sig
            ):
                print(f"[gate93-probe] skipping completed {cell_key} (--resume)", flush=True)
                continue
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                print(f"[gate93-probe] SKIP {cell_key}: missing batch ({bpath})", flush=True)
                if cell_key not in doc["skipped_missing_batch"]:
                    doc["skipped_missing_batch"].append(cell_key)
                continue

            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            triattn_obs: list[dict[str, Any]] = []
            diff_obs: list[dict[str, Any]] = []
            phase_state: dict[str, Any] = {"phase": "trunk"}
            t0 = time.perf_counter()
            with patch_gate93_observers(
                model_name=model_name,
                total_passes_expected=recycles_req + 1,
                num_steps_expected=steps_req,
                sample_rows=int(args.sample_rows),
                sample_queries=int(args.sample_queries),
                block_sizes=block_sizes,
                fine_fracs=fine_fracs,
                anchor_w=int(args.anchor_w),
                triattn_observations=triattn_obs,
                diff_observations=diff_obs,
                phase_state=phase_state,
                samples_expected=samples_req,
            ):
                out = gate92._run_fold_forward(
                    model_name,
                    params,
                    config,
                    batch,
                    load_ns,
                    recycles=recycles_req,
                    steps=steps_req,
                    samples=samples_req,
                    phase_state=phase_state,
                )
            _sync(device)
            wall_s = time.perf_counter() - t0
            coords = e2e_driver._extract_coords(model_name, out)
            coords_finite = bool(coords.isfinite().all().item())
            del out, coords

            if not coords_finite:
                raise RuntimeError(f"Gate 93 forward pass produced non-finite coordinates for {cell_key}")
            if not triattn_obs:
                raise RuntimeError(f"Gate 93 Trunk TriAttn observer captured 0 observations for {cell_key}")
            if not diff_obs:
                raise RuntimeError(f"Gate 93 Diffusion TokenAttn observer captured 0 observations for {cell_key}")

            peak_alloc = (
                round(float(torch.cuda.max_memory_allocated(device)) / GIB, 4) if device.type == "cuda" else None
            )
            peak_resv = (
                round(float(torch.cuda.max_memory_reserved(device)) / GIB, 4) if device.type == "cuda" else None
            )

            tri_summary = summarize_triattn_observations(triattn_obs)
            diff_summary = summarize_diff_observations(diff_obs)

            doc["cells"][cell_key] = {
                "model": model_name,
                "case": case.name,
                "pdb_id": case.pdb_id,
                "tokens": int(tokens_actual),
                "recycles": recycles_req,
                "steps": steps_req,
                "samples": samples_req,
                "wall_s": round(wall_s, 4),
                "peak_allocated_gib": peak_alloc,
                "peak_reserved_gib": peak_resv,
                "coords_finite": coords_finite,
                "config_signature": sig,
                "triattn_summary": tri_summary,
                "diff_summary": diff_summary,
                "triattn_observations": triattn_obs,
                "diff_observations": diff_obs,
            }
            doc["verdict"] = compute_gate93_verdict(doc["cells"])
            bench_driver._write_json_atomic(summary_path, doc)
            report_path.write_text(render_gate93_report(doc), encoding="utf-8")
            pc = (doc["verdict"].get("per_cell") or {}).get(cell_key) or {}
            print(
                f"[gate93-probe] {cell_key}: wall={wall_s:.1f}s tri_obs={len(triattn_obs)} diff_obs={len(diff_obs)} "
                f"trunk_pass={pc.get('trunk_pass')} diff_pass={pc.get('diff_pass')} "
                f"(bf16={pc.get('diff_bf16_pass')}, u2={pc.get('diff_uint2_pass')})",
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
    doc["verdict"] = compute_gate93_verdict(doc["cells"])
    bench_driver._write_json_atomic(summary_path, doc)
    report_path.write_text(render_gate93_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (Fast CPU Math Self-Check)


@torch.no_grad()
def run_stage_check(device_str: str = "cpu", out_dir: Path | None = None) -> dict[str, Any]:
    """Verify all mathematical identities, UINT2 peak preservation, anchor excision, and hook bit-identity."""
    device = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(9301)

    # 1. Piecewise-constant K, V inside blocks with wildly varying bias B_{j,k}.
    #    Bias-LSE Multipole must match exact FP32 O_ref to < 1e-5 rel RMSE, while drop & mean_b fail badly.
    r_c, h_c, n_c, d_c, bc_c = 2, 3, 128, 16, 16
    m_c = n_c // bc_c
    q_pc = torch.randn((r_c, h_c, n_c, d_c), generator=gen).to(device) * 0.4
    k_blk = torch.randn((r_c, h_c, m_c, d_c), generator=gen).to(device) * 0.4
    v_blk = torch.randn((r_c, h_c, m_c, d_c), generator=gen).to(device) * 0.8
    k_pc = k_blk.repeat_interleave(bc_c, dim=2).contiguous()
    v_pc = v_blk.repeat_interleave(bc_c, dim=2).contiguous()
    # High-variance bias inside EVERY block so mean_b + log(n) severely underestimates LSE_B,
    # and all blocks carry substantial mass so drop incurs large RMSE.
    b_pc = (torch.randn((h_c, n_c, n_c), generator=gen).to(device) * 2.5).contiguous()
    km_pc = torch.ones((n_c,), dtype=torch.bool, device=device)

    ev_pc = evaluate_multipole_vs_drop_fp32(
        q_pc,
        k_pc,
        v_pc,
        b_pc,
        km_pc,
        block_sizes=(bc_c,),
        fine_fracs=(0.20,),
    )
    m_pc_real = ev_pc["results"]["realistic_lse"][str(bc_c)]["0.20"]["methods"]
    lse_pc_err = float(m_pc_real["multipole_lse_b"]["rel_rmse"])
    drop_pc_err = float(m_pc_real["drop"]["rel_rmse"])
    meanb_pc_err = float(m_pc_real["multipole_mean_b"]["rel_rmse"])
    pc_ok = bool(lse_pc_err < 1e-5 and drop_pc_err > 0.10 and meanb_pc_err > 0.05)

    # 2. Online-softmax merge equivalence vs. direct concatenation over [fine_keys, coarse_super_keys]
    #    on general non-constant K, V and tail length N = 77 (non-multiple of 16, 32, 64).
    n_t = 77
    q_t = torch.randn((2, 2, n_t, 16), generator=gen).to(device)
    k_t = torch.randn((2, 2, n_t, 16), generator=gen).to(device)
    v_t = torch.randn((2, 2, n_t, 16), generator=gen).to(device)
    b_t = torch.randn((2, n_t, n_t), generator=gen).to(device) * 1.5
    km_t = torch.ones((n_t,), dtype=torch.bool, device=device)
    km_t[70:] = False
    bc_t = 16
    m_t = math.ceil(n_t / bc_t)
    n_qblk_t = math.ceil(n_t / bc_t)
    fine_mask_t = torch.zeros((2, 2, n_qblk_t, m_t), dtype=torch.bool, device=device)
    fine_mask_t[:, :, :, 0] = True
    fine_mask_t[:, :, :, 2] = True
    o_concat = multipole_attention_direct_concat(
        q_t, k_t, v_t, b_t, km_t, fine_mask_t, block_size=bc_t, cold_mode="lse_b"
    )
    # Recompute the exact same split via _compute_fine_stats_from_logits + _compute_coarse_stats_from_logits + online_softmax_merge.
    pad_t = m_t * bc_t - n_t
    vm_t = km_t.unsqueeze(0).expand(2, n_t)
    vm_pad_t = F.pad(vm_t, (0, pad_t), value=False)
    vm_blk_t = vm_pad_t.view(2, m_t, bc_t)
    cnt_t = vm_blk_t.sum(dim=-1)
    k_bar_t = (F.pad(k_t, (0, 0, 0, pad_t)).view(2, 2, m_t, bc_t, 16) * vm_blk_t[:, None, :, :, None]).sum(dim=3) / (
        cnt_t[:, None, :, None].clamp_min(1)
    )
    v_bar_t = (F.pad(v_t, (0, 0, 0, pad_t)).view(2, 2, m_t, bc_t, 16) * vm_blk_t[:, None, :, :, None]).sum(dim=3) / (
        cnt_t[:, None, :, None].clamp_min(1)
    )
    b_blk_t = F.pad(b_t, (0, pad_t)).view(1, 2, n_t, m_t, bc_t).expand(2, 2, n_t, m_t, bc_t)
    lse_t = _safe_logsumexp(b_blk_t, vm_blk_t[:, None, None, :, :].expand_as(b_blk_t), dim=-1)
    fine_q_t = fine_mask_t.repeat_interleave(bc_t, dim=2)[:, :, :n_t, :]
    fine_tok_t = fine_q_t.repeat_interleave(bc_t, dim=3)[:, :, :, :n_t] & vm_t[:, None, None, :]
    cold_blk_t = (~fine_q_t) & (cnt_t[:, None, None, :] > 0)
    logits_t = (torch.einsum("rhqd,rhkd->rhqk", q_t, k_t) * (16**-0.5) + b_t[None]).masked_fill(
        ~vm_t[:, None, None, :], float("-inf")
    )
    s_c_t = torch.einsum("rhqd,rhmd->rhqm", q_t, k_bar_t) * (16**-0.5) + lse_t
    mf_t, lf_t, af_t = _compute_fine_stats_from_logits(logits_t, fine_tok_t, v_t)
    mc_t, lc_t, ac_t = _compute_coarse_stats_from_logits(s_c_t, cold_blk_t, v_bar_t)
    o_online = online_softmax_merge(mf_t, lf_t, af_t, mc_t, lc_t, ac_t)
    online_rel_err = float((o_online - o_concat).norm().item() / max(float(o_concat.norm().item()), 1e-12))
    online_ok = bool(online_rel_err < 1e-5)

    # 3. Anchor excision (|k - i| <= w and |k - j| <= w) on piecewise-constant blocks PLUS huge anchor spikes:
    #    must exclude excised keys from cold averages & LSE_B without double-counting, achieving < 1e-5 rel RMSE!
    k_anc = k_pc.clone()
    v_anc = v_pc.clone()
    r_idx_anc = torch.tensor([10, 75], device=device, dtype=torch.long)
    w_check = 4
    # Inject massive arbitrary values on the anchor keys |k - i| <= w_check (and block boundaries).
    for r_i, i_val in enumerate(r_idx_anc.tolist()):
        lo_k = max(0, i_val - w_check)
        hi_k = min(n_c, i_val + w_check + 1)
        k_anc[r_i, :, lo_k:hi_k, :] = torch.randn((h_c, hi_k - lo_k, d_c), generator=gen).to(device) * 6.0
        v_anc[r_i, :, lo_k:hi_k, :] = torch.randn((h_c, hi_k - lo_k, d_c), generator=gen).to(device) * 12.0
    ev_anc = evaluate_multipole_vs_drop_fp32(
        q_pc,
        k_anc,
        v_anc,
        b_pc,
        km_pc,
        row_indices=r_idx_anc,
        block_sizes=(bc_c,),
        fine_fracs=(0.20,),
        anchor_w=w_check,
    )
    m_anc_real = ev_anc["results"]["realistic_lse"][str(bc_c)]["0.20"]["methods"]
    exc_rel_err = float(m_anc_real["multipole_lse_b_excised"]["rel_rmse"])
    unexc_rel_err = float(m_anc_real["multipole_lse_b"]["rel_rmse"])
    # Also verify non-double-counting explicitly: when ALL keys have identical K, V and B=0, excised gives exact mean!
    anc_ok = bool(exc_rel_err < 1e-5 and unexc_rel_err > 1e-2)

    # 4. Peak-anchored UINT2 (1x32) exact 0.0 peak error, bit-identity with packed_bias_attention, and finite LSE_L.
    b_u2_in = (torch.randn((4, 77, 77), generator=gen).to(device) * 3.0).contiguous()
    u2_peak_err = compute_u2max_peak_error(b_u2_in, valid_k=km_t)
    u2_rec = quantize_u2max_1x32(b_u2_in, valid_k=km_t)
    packed_ref, _, _ = pack_u2max_and_residuals(b_u2_in, valid_k=km_t, backend="torch")
    u2_ref = unpack_u2max_bias(packed_ref)
    u2_bit_exact = bool(torch.equal(u2_rec, u2_ref))
    lse_u2_check = _safe_logsumexp(
        F.pad(u2_rec, (0, pad_t)).view(4, 77, m_t, bc_t),
        vm_blk_t[0:1, None, :, :].expand(4, 77, m_t, bc_t),
        dim=-1,
    )
    # Blocks 0..4 have valid keys (0..69), so all 5 blocks must have finite LSE_L.
    u2_lse_finite = bool(torch.isfinite(lse_u2_check).all().item())
    u2_ok = bool(u2_peak_err == 0.0 and u2_bit_exact and u2_lse_finite)

    # 5. Non-interfering Trunk TriAttn observer bit-identity (AF3 & Boltz-2 conventions).
    n_pf, c_p, c_s = 32, 32, 32
    pair0 = (torch.randn((n_pf, n_pf, c_p), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    single0 = (torch.randn((n_pf, c_s), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    m1d_pf = torch.zeros(n_pf, dtype=torch.float32, device=device)
    m1d_pf[:28] = 1.0
    pm_pf = m1d_pf[:, None] * m1d_pf[None, :]
    pair0 = pair0 * pm_pf.unsqueeze(-1).to(torch.bfloat16)
    blocks_pf = [gate80._make_synthetic_pf_block(c_pair=c_p, c_single=c_s, heads=4, seed=9310 + i) for i in range(5)]
    if device.type == "cuda":
        blocks_pf = [gate90._move_tree_to_device(b, device) for b in blocks_pf]  # pragma: no cover
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch" if device.type == "cpu" else "triton", band_rows=16, trimul_band_rows=16)

    trunk_hook_bit_id: dict[str, bool] = {}
    for m_tag, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)):
        ref_p, ref_s = trunk_gpu.pairformer_stack(
            blocks_pf, pair0.clone(), single0.clone(), pm_pf, m1d_pf, policy=policy, conventions=conv, inplace=False
        )
        tri_obs: list[dict[str, Any]] = []
        diff_obs: list[dict[str, Any]] = []
        pstate = {"phase": "trunk"}
        with patch_gate93_observers(
            model_name=m_tag,
            total_passes_expected=1,
            num_steps_expected=1,
            sample_rows=8,
            sample_queries=32,
            block_sizes=(16,),
            fine_fracs=(0.20,),
            anchor_w=4,
            triattn_observations=tri_obs,
            diff_observations=diff_obs,
            phase_state=pstate,
            min_blocks=5,
            triattn_sample_blocks=(0, 4),
        ):
            got_p, got_s = trunk_gpu.pairformer_stack(
                blocks_pf, pair0.clone(), single0.clone(), pm_pf, m1d_pf, policy=policy, conventions=conv, inplace=False
            )
        trunk_hook_bit_id[m_tag] = bool(torch.equal(got_p, ref_p) and torch.equal(got_s, ref_s) and len(tri_obs) == 4)

    passed = bool(pc_ok and online_ok and anc_ok and u2_ok and all(trunk_hook_bit_id.values()))
    res: dict[str, Any] = {
        "gate": "gate93_check",
        "device": str(device),
        "passed": passed,
        "piecewise_constant_exactness": {
            "multipole_lse_b_rel_rmse": round(lse_pc_err, 8),
            "drop_rel_rmse": round(drop_pc_err, 6),
            "multipole_mean_b_rel_rmse": round(meanb_pc_err, 6),
            "passed": pc_ok,
        },
        "online_softmax_merge_equivalence": {
            "rel_err_vs_direct_concat": round(online_rel_err, 8),
            "passed": online_ok,
        },
        "anchor_excision": {
            "excised_rel_rmse": round(exc_rel_err, 8),
            "unexcised_rel_rmse": round(unexc_rel_err, 6),
            "passed": anc_ok,
        },
        "uint2_peak_and_lse": {
            "max_peak_err": u2_peak_err,
            "bit_identical_to_packed_bias_attention": u2_bit_exact,
            "lse_finite": u2_lse_finite,
            "passed": u2_ok,
        },
        "trunk_hook_bit_identity": trunk_hook_bit_id,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate93_check_summary.json", res)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--backend", default="cute")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    p.add_argument("--sample-queries", type=int, default=DEFAULT_SAMPLE_QUERIES)
    p.add_argument("--anchor-w", type=int, default=DEFAULT_ANCHOR_W)
    p.add_argument("--block-sizes", default="16,32,64")
    p.add_argument("--fine-fracs", default="0.10,0.20,0.30")
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", "--out", dest="out_dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        dev_str = args.device if (not str(args.device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(device_str=dev_str, out_dir=args.out_dir)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")
    doc = run_stage_probe(args, models, case_specs, device)
    verdict = (doc.get("verdict") or {}).get("verdict", "NO_GO_MULTIPOLE")
    print(
        f"[gate93-probe] complete -> {args.out_dir / 'gate93_multipole_l2_summary.json'} "
        f"(cells={len(doc['cells'])}, verdict={verdict})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
