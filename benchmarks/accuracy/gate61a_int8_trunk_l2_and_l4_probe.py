"""Gate 61a (Iter 3): Zero-Outlier INT8 / 4b+4b Trunk Closure (Level-2) & Real Triton INT8 Kernels (Level-4).

Closes the Level-2 -> Level-4 hardware bridge without touching ``src/``:
  - Part 1 (Level-2 on real 2k_30gd AF3 + Boltz-2 Pairformer blocks):
    - TriMul (9 arms): ``int8_1x64`` (exact match for Triton BLOCK_K=64), ``int8_1x128``, ``r64_int8_1x64``,
      bitwise-exact 4b+4b nibble-split ``i4split_1x64`` (asserts max_abs == 0.0 vs ``int8_1x64``), disjoint
      zero-cross-term k-column split ``r64_kcol2/5_bf16_int8row``, 1-pass RMS threshold
      ``r64_thresh25_bf16_int8row``, ``r64_int4_int4_2t_1x32``, and ``r64_top2_bf16_nvfp4_rowscale``.
    - TriAttn (6 arms): zero-cost weight-folded ``qk_int8_r32``, full hardware INT8 QKV variants
      (``qk_int8_r32_p7_vcol``, ``vtile64``, ``vrow``), ``qk_int8_raw_p7_vcol``, and ``qk_fp8_r32``.
  - Part 2 (Level-4 real GPU Triton ``tl.dot(..., out_dtype=tl.int32)`` kernels & paired A/B timing):
    - TriMul ``_quant_int8_block_kernel``, ``_contract_int8_block_kernel`` (BLOCK_K in {64, 128}), and
      4b+4b nibble-unpacking ``_contract_i4split_block_kernel`` + full ``TriMul`` op A/B at N=2048,4096.
    - TriAttn ``_flash_fwd_int8_qk`` and ``_flash_fwd_int8_qkv`` (grouped G=8, D=32, B=64 band rows)
      vs production ``flash_attention(..., backend="triton", batch_group=8)`` at N=2048,4096.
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
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from functools import partial  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    E2M1_MAX,
    E4M3_MAX,
    SUPPORTED_MODELS,
    _bf16_ulp_noise,
    _fp32_attn,
    _null_mean,
    _patched_attrs,
    _project_trimul_slices,
    _query_gpu_stats,
    _ratio_record,
    _round_e4m3,
    _sampled_blocks,
    _StopAfterPairformer,
    _trimul_epilogue,
    error_summary,
    per_vector_errors,
    quant_int8_sym,
    round_e2m1,
)
from benchmarks.accuracy.gate60b_hadamard_trimul_and_exact_triattn_probe import (  # noqa: E402
    quant_int4_int4_split,
    quant_int8_per_row,
)
from benchmarks.accuracy.gate60c_rhadamard_outlier_trimul_and_2stage_triattn import (  # noqa: E402
    rand_block_hadamard,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
    triangle_multiplication,
)
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

MIB = float(2**20)


# ------------------------------------------------------------------ Exact Bitwise Nibble Split & Quantizers


def pack_int8_to_i4split(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack signed ``int8`` ``[..., K]`` into bit-exact ``(hi_packed, lo_packed)`` ``uint8`` ``[..., K // 2]``."""
    if q.dtype != torch.int8:
        raise TypeError(f"pack_int8_to_i4split expects int8, got {q.dtype}")
    if q.shape[-1] % 2 != 0:
        raise ValueError(f"last dimension must be even, got {q.shape[-1]}")
    u = q.view(torch.uint8)
    even = u[..., 0::2]
    odd = u[..., 1::2]
    hi_p = ((even >> 4) & 0x0F) | (odd & 0xF0)
    lo_p = (even & 0x0F) | ((odd & 0x0F) << 4)
    return hi_p.contiguous(), lo_p.contiguous()


def unpack_i4split_to_int8(hi_p: torch.Tensor, lo_p: torch.Tensor) -> torch.Tensor:
    """Reconstruct exact two's-complement ``int8`` ``[..., K]`` from ``(hi_packed, lo_packed)``."""
    even = ((hi_p & 0x0F) << 4) | (lo_p & 0x0F)
    odd = (hi_p & 0xF0) | ((lo_p >> 4) & 0x0F)
    return torch.stack((even, odd), dim=-1).flatten(-2).contiguous().view(torch.int8)


def quant_int8_block(x: torch.Tensor, block: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric ``INT8`` per ``block`` elements along ``dim=-1``, returning ``(q_i8, scale_f32)``."""
    xf = x.float()
    k = xf.shape[-1]
    pad = (-k) % block
    xp = F.pad(xf, (0, pad)) if pad else xf
    grp = xp.unflatten(-1, (-1, block))
    amax = grp.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
    q = torch.clamp(torch.round(grp / scale.unsqueeze(-1)), -127.0, 127.0)
    q = torch.where((amax > 0).unsqueeze(-1), q, torch.zeros_like(q)).to(torch.int8).flatten(-2)
    return q.contiguous(), scale.contiguous()


def dequant_int8_block(q: torch.Tensor, scale: torch.Tensor, orig_k: int, *, block: int = 64, dtype=torch.float32) -> torch.Tensor:
    """Dequantize ``(q_i8, scale_f32)`` back to float/bf16 sliced to ``orig_k``."""
    dec = (q.float().unflatten(-1, (-1, block)) * scale.float().unsqueeze(-1)).flatten(-2)[..., :orig_k]
    return dec.to(dtype)


def quant_nvfp4_per_row(x: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """NVFP4 E2M1 (1x16 E4M3FN local scale) with independent global FP32 scale per row (``dim=-1``)."""
    xf = x.float()
    n = xf.shape[-1]
    pad = (-n) % group_size
    xp = F.pad(xf, (0, pad)) if pad else xf
    g_amax = xp.abs().amax(dim=-1, keepdim=True)
    g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30).unsqueeze(-1)
    grp = xp.unflatten(-1, (-1, group_size))
    amax = grp.abs().amax(dim=-1, keepdim=True)
    s_ideal = (amax / (E2M1_MAX * g_scale)).clamp(max=E4M3_MAX)
    s_e4m3 = _round_e4m3(s_ideal).float().clamp_min(2.0**-9)
    s_eff = torch.where(amax > 0, s_e4m3 * g_scale, torch.ones_like(amax))
    dec = torch.where(amax > 0, round_e2m1(grp / s_eff) * s_eff, torch.zeros_like(grp))
    return dec.flatten(-2)[..., :n].to(x.dtype)


def quant_fp8_per_row(x: torch.Tensor) -> torch.Tensor:
    """Symmetric FP8 E4M3FN with one FP32 scale per row along ``dim=-1``."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax)).clamp_min(1e-30)
    q = _round_e4m3(xf / scale).float()
    return torch.where(amax > 0, q * scale, torch.zeros_like(xf)).to(x.dtype)


def quant_p7_u8(p: torch.Tensor) -> torch.Tensor:
    """Round non-negative attention probabilities ``p in [0, 1]`` to 7-bit ``round(p * 127) / 127``."""
    return torch.clamp(torch.round(p.float() * 127.0), 0.0, 127.0) / 127.0


def quant_v_col_centered_int8(v: torch.Tensor) -> torch.Tensor:
    """Dequantized mean-centered per-column symmetric INT8 ``V`` along sequence axis ``dim=-2``."""
    vf = v.float()
    v_mean = vf.mean(dim=-2, keepdim=True)
    vc = vf - v_mean
    amax = vc.abs().amax(dim=-2, keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
    vq = torch.clamp(torch.round(vc / scale), -127.0, 127.0)
    return torch.where(amax > 0, vq * scale, torch.zeros_like(vc)) + v_mean


def quant_v_tile64_int8(v: torch.Tensor, tile_k: int = 64) -> torch.Tensor:
    """Per-tile ``[tile_k, D]`` scalar symmetric INT8 quantization of ``V``."""
    vf = v.float()
    k = vf.shape[-2]
    pad = (-k) % tile_k
    vp = F.pad(vf, (0, 0, 0, pad)) if pad else vf
    grp = vp.unflatten(-2, (-1, tile_k))
    amax = grp.abs().amax(dim=(-2, -1), keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
    vq = torch.clamp(torch.round(grp / scale), -127.0, 127.0)
    dec = torch.where(amax > 0, vq * scale, torch.zeros_like(grp)).flatten(-3, -2)[..., :k, :]
    return dec


def _attn_with_qv_quant(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    mask_mode: str,
    quant_p7: bool,
) -> torch.Tensor:
    """FP32 attention reference supporting 7-bit quantized softmax probabilities ``P``."""
    if not quant_p7:
        return _fp32_attn(q, k, v, bias, key_mask, mask_mode=mask_mode)
    d = q.shape[-1]
    logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * (d**-0.5) + bias.float()[None]
    km = key_mask[:, None, None, :].bool()
    if mask_mode == "where":
        logits = logits.masked_fill(~km, constants.FLOAT32_MIN)
    else:
        logits = logits - constants.ADDITIVE_MASK_VALUE * (~km).float()
    probs = quant_p7_u8(torch.softmax(logits, dim=-1))
    return torch.einsum("bhqk,bhkd->bhqd", probs, v.float())


# ------------------------------------------------------------------ Part 1: Level-2 Closure (TriMul & TriAttn)


def _kcol_split_bmm(
    lc: torch.Tensor,
    rc: torch.Tensor,
    keep_frac: float,
    *,
    rot_block: int = 64,
    seed: int = 42,
) -> torch.Tensor:
    """Disjoint K-column split: top ``keep_frac`` K-cols in exact BF16, remainder in ``R_64 + per-row INT8``."""
    c_cnt, r_cnt, k_len = lc.shape
    n_v = rc.shape[1]
    k_hi = max(1, min(k_len - 1, int(round(keep_frac * k_len))))
    score = torch.maximum(lc.abs().amax(dim=1), rc.abs().amax(dim=1))  # [C, K]
    hi_idx = torch.topk(score, k_hi, dim=-1, largest=True, sorted=False).indices
    hi_mask = torch.zeros((c_cnt, k_len), device=lc.device, dtype=torch.bool).scatter_(1, hi_idx, True)
    lo_mask = ~hi_mask
    lo_idx = torch.nonzero(lo_mask, as_tuple=False)[:, 1].reshape(c_cnt, k_len - k_hi)

    l_hi = torch.gather(lc, 2, hi_idx[:, None, :].expand(c_cnt, r_cnt, k_hi))
    r_hi = torch.gather(rc, 2, hi_idx[:, None, :].expand(c_cnt, n_v, k_hi))
    mm_hi = torch.bmm(l_hi, r_hi.transpose(1, 2))

    l_lo = torch.gather(lc, 2, lo_idx[:, None, :].expand(c_cnt, r_cnt, k_len - k_hi))
    r_lo = torch.gather(rc, 2, lo_idx[:, None, :].expand(c_cnt, n_v, k_len - k_hi))
    l_lo_q = quant_int8_per_row(rand_block_hadamard(l_lo, rot_block, seed=seed))
    r_lo_q = quant_int8_per_row(rand_block_hadamard(r_lo, rot_block, seed=seed))
    return mm_hi + torch.bmm(l_lo_q, r_lo_q.transpose(1, 2))


def evaluate_trimul_iter3(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    sample_rows: int = 64,
    c_chunk: int = 16,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate zero-outlier ``int8_1x64``/``i4split_1x64`` and structured K-col / RMS-thresh schemes."""
    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    left_all, right_all, x_rows, _ = _project_trimul_slices(
        act, pair_mask, w, valid_idx, row_idx, outgoing=outgoing, fast_variance=fast_variance
    )
    c = left_all.shape[0]
    arm_names = (
        "int8_1x64",
        "int8_1x128",
        "r64_int8_1x64",
        "i4split_1x64",
        "r64_kcol2_bf16_int8row",
        "r64_kcol5_bf16_int8row",
        "r64_thresh25_bf16_int8row",
        "r64_int4_int4_2t_1x32",
        "r64_top2_bf16_nvfp4_rowscale",
    )
    raw_ref = torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32)
    raw_nulls = [torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for _ in range(3)]
    raw_arms = {name: torch.empty((c, r_cnt, n_v), device=act.device, dtype=torch.float32) for name in arm_names}
    t25_fracs: list[float] = []
    i4split_max_diff = 0.0

    for c0 in range(0, c, c_chunk):
        c1 = min(c0 + c_chunk, c)
        lc = left_all[c0:c1].float()
        rc = right_all[c0:c1].float()
        base_mm = torch.bmm(lc, rc.transpose(1, 2))
        raw_ref[c0:c1] = base_mm

        for s_idx in range(3):
            gen = torch.Generator(device=act.device).manual_seed(seed * 1009 + c0 * 17 + s_idx)
            raw_nulls[s_idx][c0:c1] = torch.bmm(_bf16_ulp_noise(lc, gen), _bf16_ulp_noise(rc, gen).transpose(1, 2))

        l64_q, l64_s = quant_int8_block(lc, 64)
        r64_q, r64_s = quant_int8_block(rc, 64)
        l64_d = dequant_int8_block(l64_q, l64_s, n_v, block=64)
        r64_d = dequant_int8_block(r64_q, r64_s, n_v, block=64)
        mm_64 = torch.bmm(l64_d, r64_d.transpose(1, 2))
        raw_arms["int8_1x64"][c0:c1] = mm_64

        r_hi, r_lo = pack_int8_to_i4split(r64_q)
        r64_unpacked = unpack_i4split_to_int8(r_hi, r_lo)
        r64_d_split = dequant_int8_block(r64_unpacked, r64_s, n_v, block=64)
        mm_split = torch.bmm(l64_d, r64_d_split.transpose(1, 2))
        raw_arms["i4split_1x64"][c0:c1] = mm_split
        i4split_max_diff = max(i4split_max_diff, float((mm_split - mm_64).abs().max().item()))
        del l64_q, l64_s, r64_q, r64_s, l64_d, r64_d, r_hi, r_lo, r64_unpacked, r64_d_split, mm_64, mm_split

        raw_arms["int8_1x128"][c0:c1] = torch.bmm(quant_int8_sym(lc, 128), quant_int8_sym(rc, 128).transpose(1, 2))

        lr64 = rand_block_hadamard(lc, 64, seed=42)
        rr64 = rand_block_hadamard(rc, 64, seed=42)
        k_pad = lr64.shape[-1]
        raw_arms["r64_int8_1x64"][c0:c1] = torch.bmm(
            quant_int8_sym(lr64, 64), quant_int8_sym(rr64, 64).transpose(1, 2)
        )

        # Disjoint k-column split + zero-micro-scale per-row INT8
        raw_arms["r64_kcol2_bf16_int8row"][c0:c1] = _kcol_split_bmm(lc, rc, 0.02, rot_block=64, seed=42)
        raw_arms["r64_kcol5_bf16_int8row"][c0:c1] = _kcol_split_bmm(lc, rc, 0.05, rot_block=64, seed=42)

        # 1-pass RMS threshold sparse BF16 + R_64 per-row INT8
        l_rms = lc.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
        r_rms = rc.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
        mt_l = lc.abs() > (2.5 * l_rms)
        mt_r = rc.abs() > (2.5 * r_rms)
        t25_fracs.append(float(mt_r.float().mean().item()))
        l_rem = torch.where(mt_l, torch.zeros_like(lc), lc)
        r_rem = torch.where(mt_r, torch.zeros_like(rc), rc)
        lq_i8 = quant_int8_per_row(rand_block_hadamard(l_rem, 64, seed=42))
        rq_i8 = quant_int8_per_row(rand_block_hadamard(r_rem, 64, seed=42))
        raw_arms["r64_thresh25_bf16_int8row"][c0:c1] = (
            (base_mm - torch.bmm(l_rem, r_rem.transpose(1, 2))) + torch.bmm(lq_i8, rq_i8.transpose(1, 2))
        )

        # R_64 + dense 2-term INT4+INT4 1x32
        la_hi, la_lo = quant_int4_int4_split(lr64, 32)
        rb_hi, rb_lo = quant_int4_int4_split(rr64, 32)
        mm_hh = torch.bmm(la_hi, rb_hi.transpose(1, 2))
        raw_arms["r64_int4_int4_2t_1x32"][c0:c1] = (
            mm_hh + torch.bmm(la_hi, rb_lo.transpose(1, 2)) + torch.bmm(la_lo, rb_hi.transpose(1, 2))
        )

        # R_64 + top 2% BF16 + per-row NVFP4
        from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _select_top_mask

        m2_l = _select_top_mask(lc.abs().flatten(1), 0.02, dim=-1).view_as(lc)
        m2_r = _select_top_mask(rc.abs().flatten(1), 0.02, dim=-1).view_as(rc)
        lr_rem2 = torch.where(m2_l, torch.zeros_like(lc), lc)
        rr_rem2 = torch.where(m2_r, torch.zeros_like(rc), rc)
        lq_n4 = quant_nvfp4_per_row(rand_block_hadamard(lr_rem2, 64, seed=42), 16)
        rq_n4 = quant_nvfp4_per_row(rand_block_hadamard(rr_rem2, 64, seed=42), 16)
        raw_arms["r64_top2_bf16_nvfp4_rowscale"][c0:c1] = (
            (base_mm - torch.bmm(lr_rem2, rr_rem2.transpose(1, 2))) + torch.bmm(lq_n4, rq_n4.transpose(1, 2))
        )
        del k_pad, lr64, rr64, l_rem, r_rem, lq_i8, rq_i8, la_hi, la_lo, rb_hi, rb_lo, mm_hh, lr_rem2, rr_rem2, lq_n4, rq_n4

    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    raw_ref_rnc = raw_ref.movedim(0, -1).contiguous()
    blk_ref = _trimul_epilogue(raw_ref, x_rows, w, fast_variance=fast_variance)

    raw_null_stats = [error_summary(per_vector_errors(rn.movedim(0, -1), raw_ref_rnc, valid_vec)) for rn in raw_nulls]
    blk_null_stats = [
        error_summary(per_vector_errors(_trimul_epilogue(rn, x_rows, w, fast_variance=fast_variance), blk_ref, valid_vec))
        for rn in raw_nulls
    ]
    null_raw = _null_mean(raw_null_stats)
    null_blk = _null_mean(blk_null_stats)

    arm_results: dict[str, Any] = {}
    for name in arm_names:
        arm_raw = raw_arms[name]
        raw_err = per_vector_errors(arm_raw.movedim(0, -1), raw_ref_rnc, valid_vec)
        blk_out = _trimul_epilogue(arm_raw, x_rows, w, fast_variance=fast_variance)
        blk_err = per_vector_errors(blk_out, blk_ref, valid_vec)
        arm_results[name] = {
            "raw_vs_null": _ratio_record(raw_err, null_raw),
            "block_vs_null": _ratio_record(blk_err, null_blk),
        }

    return {
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "channels": c,
        "outgoing": bool(outgoing),
        "thresh25_sp_frac": round(float(statistics.fmean(t25_fracs)), 4),
        "i4split_max_abs_vs_int8_1x64": i4split_max_diff,
        "arms": arm_results,
    }


def evaluate_triattn_iter3(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    fast_variance: bool,
    bias_from_untransposed: bool,
    key_mask_swapped: bool,
    mask_mode: str,
    sample_rows: int = 32,
    seed: int = 1,
) -> dict[str, Any]:
    """Evaluate R32 weight-folded QK INT8/FP8 and full hardware INT8 QKV (P7 + V_col/V_tile64/V_row)."""
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads

    bias_full = torch.empty((heads, n, n), device=act.device, dtype=act.dtype)
    layer_norm_linear(
        act, w.norm_scale, w.norm_offset, w.pair_bias,
        out=bias_full.permute(1, 2, 0), fast_variance=fast_variance, backend="torch",
    )
    bias_eff = bias_full.transpose(-1, -2) if (transpose and not bias_from_untransposed) else bias_full

    valid_tok = pair_mask.diagonal() > 0.5
    valid_idx = torch.nonzero(valid_tok, as_tuple=False).squeeze(-1).contiguous()
    n_v = int(valid_idx.numel())
    r_cnt = min(int(sample_rows), n_v)
    row_pos = torch.linspace(0, n_v - 1, steps=r_cnt, device=act.device).long()
    row_idx = valid_idx[row_pos].contiguous()

    bias_v = bias_eff[:, valid_idx][:, :, valid_idx].contiguous()
    w_qkv = torch.cat([w.q, w.k, w.v], dim=1).to(act.dtype).contiguous()
    rows = act.transpose(0, 1)[row_idx][:, valid_idx] if transpose else act[row_idx][:, valid_idx]
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkv, fast_variance=fast_variance, backend="torch")
    q_sub, k_sub, v_sub = proj.split(hd, dim=-1)
    q_sub = q_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    k_sub = k_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    v_sub = v_sub.unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else pair_mask
    if transpose and not key_mask_swapped:
        km_raw = km_raw.transpose(0, 1)
    km_sub = km_raw[row_idx][:, valid_idx].bool()

    ref_out = _fp32_attn(q_sub, k_sub, v_sub, bias_v, km_sub, mask_mode=mask_mode)
    valid_vec = torch.ones((r_cnt, n_v), device=act.device, dtype=torch.bool)
    ref_vec = ref_out.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd).contiguous()

    all_null_stats = []
    for s_idx in range(3):
        g_q = torch.Generator(device=act.device).manual_seed(seed * 2011 + 100 + s_idx)
        g_k = torch.Generator(device=act.device).manual_seed(seed * 2011 + 200 + s_idx)
        g_v = torch.Generator(device=act.device).manual_seed(seed * 2011 + 300 + s_idx)
        g_b = torch.Generator(device=act.device).manual_seed(seed * 2011 + s_idx)
        na = _fp32_attn(
            _bf16_ulp_noise(q_sub, g_q), _bf16_ulp_noise(k_sub, g_k), _bf16_ulp_noise(v_sub, g_v),
            _bf16_ulp_noise(bias_v, g_b), km_sub, mask_mode=mask_mode,
        )
        all_null_stats.append(error_summary(per_vector_errors(na.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)))
    null_all = _null_mean(all_null_stats)

    q_r32 = rand_block_hadamard(q_sub, 32, seed=101)
    k_r32 = rand_block_hadamard(k_sub, 32, seed=101)
    q_i8_r32 = quant_int8_per_row(q_r32).float()
    k_i8_r32 = quant_int8_per_row(k_r32).float()
    q_i8_raw = quant_int8_per_row(q_sub).float()
    k_i8_raw = quant_int8_per_row(k_sub).float()

    v_col = quant_v_col_centered_int8(v_sub)
    v_tile = quant_v_tile64_int8(v_sub, 64)
    v_row = quant_int8_per_row(v_sub).float()

    specs = {
        "qk_int8_r32": (q_i8_r32, k_i8_r32, v_sub, False),
        "qk_int8_r32_p7_vcol": (q_i8_r32, k_i8_r32, v_col, True),
        "qk_int8_r32_p7_vtile64": (q_i8_r32, k_i8_r32, v_tile, True),
        "qk_int8_r32_p7_vrow": (q_i8_r32, k_i8_r32, v_row, True),
        "qk_int8_raw_p7_vcol": (q_i8_raw, k_i8_raw, v_col, True),
        "qk_fp8_r32": (quant_fp8_per_row(q_r32).float(), quant_fp8_per_row(k_r32).float(), v_sub, False),
    }
    arms: dict[str, Any] = {}
    for name, (qa, ka, va, p7) in specs.items():
        ao = _attn_with_qv_quant(qa, ka, va, bias_v, km_sub, mask_mode=mask_mode, quant_p7=p7)
        err = per_vector_errors(ao.permute(0, 2, 1, 3).reshape(r_cnt, n_v, hd), ref_vec, valid_vec)
        arms[name] = _ratio_record(err, null_all)

    return {
        "transpose": bool(transpose),
        "heads": heads,
        "dim": dim,
        "n_valid": n_v,
        "sample_rows": r_cnt,
        "arms": arms,
    }


def _aggregate_trimul_iter3(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    out: dict[str, Any] = {}
    for name in cells[0]["arms"]:
        out[name] = {
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["block_vs_null"]["pass_rule7"]),
            "total": len(cells),
            "worst_ratio_max": max(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells),
            "worst_ratio_median": round(
                float(statistics.median(c["arms"][name]["block_vs_null"]["worst_ratio"] for c in cells)), 3
            ),
        }
    return out


def _aggregate_triattn_iter3(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    out: dict[str, Any] = {}
    for name in cells[0]["arms"]:
        out[name] = {
            "ruleB_pass": sum(1 for c in cells if c["arms"][name]["pass_ruleB"]),
            "rule7_pass": sum(1 for c in cells if c["arms"][name]["pass_rule7"]),
            "total": len(cells),
            "worst_ratio_max": max(c["arms"][name]["worst_ratio"] for c in cells),
            "worst_ratio_median": round(
                float(statistics.median(c["arms"][name]["worst_ratio"] for c in cells)), 3
            ),
        }
    return out


def run_model_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    trimul_rows: int = 64,
    triattn_rows: int = 32,
    c_chunk: int = 16,
    seed: int = 1,
) -> dict[str, Any]:
    """Run one resident pass through trunk pairformer and probe sampled blocks cleanly."""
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
    orig_trimul = gpu.triangle_multiplication
    orig_triattn = gpu.triangle_attention

    state = {"in_pf": False, "block_idx": -1, "n_blocks": 0, "sampled": frozenset()}
    trimul_cells: list[dict[str, Any]] = []
    triattn_cells: list[dict[str, Any]] = []

    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs):
        state["in_pf"] = True
        state["block_idx"] = -1
        state["n_blocks"] = len(blocks)
        state["sampled"] = _sampled_blocks(len(blocks))
        try:
            out = orig_pf_stack(blocks, pair, single, pair_mask, seq_mask, **kwargs)
            del out
        finally:
            state["in_pf"] = False
        raise _StopAfterPairformer()

    def wrapped_pf_iter(*args, **kwargs):
        if state["in_pf"]:
            state["block_idx"] += 1
        return orig_pf_iter(*args, **kwargs)

    def wrapped_trimul(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if state["in_pf"] and state["block_idx"] in state["sampled"]:
            cell = evaluate_trimul_iter3(
                act, pair_mask, w, outgoing=outgoing,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                sample_rows=trimul_rows, c_chunk=c_chunk, seed=seed + state["block_idx"] * 2 + int(outgoing),
            )
            cell["block"] = state["block_idx"]
            trimul_cells.append(cell)
        return orig_trimul(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        if state["in_pf"] and state["block_idx"] in state["sampled"]:
            ta = evaluate_triattn_iter3(
                act, pair_mask, w, transpose=transpose,
                fast_variance=conventions.triangle_attention_fast_variance,
                bias_from_untransposed=conventions.bias_from_untransposed,
                key_mask_swapped=conventions.key_mask_swapped,
                mask_mode=conventions.triangle_mask_mode,
                sample_rows=triattn_rows,
                seed=seed + state["block_idx"] * 2 + int(transpose),
            )
            ta["block"] = state["block_idx"]
            triattn_cells.append(ta)
        return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    patches = [
        (gpu, "pairformer_stack", wrapped_pf_stack),
        (gpu, "_pairformer_iteration", wrapped_pf_iter),
        (gpu, "triangle_multiplication", wrapped_trimul),
        (gpu, "triangle_attention", wrapped_triattn),
    ]
    with _patched_attrs(patches), contextlib.suppress(_StopAfterPairformer):
        policy = FastPolicy(backend=backend, dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
        if model_name == "af3":
            model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
            gathers = model.atom_gathers(batch)
            emb = model.run_trunk(batch, num_recycles=0, generator=torch.Generator(device="cpu").manual_seed(seed), gathers=gathers)
            close_pair(emb)
        else:
            b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params, batch, recycling_steps=0, sampling_steps=1, samples=1, msa_indices=None,
                draws=draws, mode="recompute", precision=b2_prec, config=config, offload=boltz2_model.Offload(),
            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    gpu_stats = _query_gpu_stats(device)
    i4split_max = max((c["i4split_max_abs_vs_int8_1x64"] for c in trimul_cells), default=0.0)
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "n_blocks": int(state["n_blocks"]),
        "sampled_blocks": sorted(state["sampled"]),
        "elapsed_s": elapsed_s,
        "i4split_max_abs_vs_int8_1x64": i4split_max,
        **gpu_stats,
        "trimul_summary": _aggregate_trimul_iter3(trimul_cells),
        "triattn_summary": _aggregate_triattn_iter3(triattn_cells),
        "trimul_cells": trimul_cells,
        "triattn_cells": triattn_cells,
    }


# ------------------------------------------------------------------ Part 2: Level-4 Real Triton INT8 Kernels


def _paired_ab_timing(fn_a: Callable[[], Any], fn_b: Callable[[], Any], *, warmup: int = 5, repeats: int = 25) -> dict[str, Any]:
    """Interleaved A/B CUDA-event timing on a single GPU after untimed warmup."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()
    a_ms: list[float] = []
    b_ms: list[float] = []
    for rep in range(repeats):
        order = (0, 1) if (rep % 2 == 0) else (1, 0)
        for which in order:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            ev0.record()
            if which == 0:
                fn_a()
            else:
                fn_b()
            ev1.record()
            torch.cuda.synchronize()
            dt = float(ev0.elapsed_time(ev1))
            if which == 0:
                a_ms.append(dt)
            else:
                b_ms.append(dt)
    med_a = float(statistics.median(a_ms))
    med_b = float(statistics.median(b_ms))
    return {
        "repeats": repeats,
        "base_median_ms": round(med_a, 4),
        "base_spread_ms": [round(min(a_ms), 4), round(max(a_ms), 4)],
        "cand_median_ms": round(med_b, 4),
        "cand_spread_ms": [round(min(b_ms), 4), round(max(b_ms), 4)],
        "speedup_base_over_cand": round(med_a / med_b if med_b > 0 else 0.0, 4),
    }


def _rel_l2_and_max(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    diff = got.float() - ref.float()
    ref_norm = float(ref.float().norm().item())
    rel = float(diff.norm().item() / max(ref_norm, 1e-12))
    mx = float(diff.abs().max().item())
    return round(rel, 6), round(mx, 6)


def run_l4_benchmarks(device: torch.device, *, repeats: int = 25, warmup: int = 5, seed: int = 1) -> dict[str, Any]:
    """Run paired Level-4 GPU Triton INT8 kernel accuracy, memory, and timing benchmarks."""
    if device.type != "cuda":
        raise RuntimeError("Level-4 Triton kernel benchmark requires CUDA")

    import triton
    import triton.language as tl

    from src.kernels._trimul_triton import contract as triton_bf16_contract

    log2_e_c = tl.constexpr(constants.LOG2_E)
    f32_min_c = tl.constexpr(constants.FLOAT32_MIN)

    @triton.jit
    def _round_even(x, qmax):
        xc = tl.minimum(tl.maximum(x, -qmax), qmax)
        f = tl.floor(xc)
        frac = xc - f
        is_odd = (f.to(tl.int32) & 1) != 0
        return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)

    @triton.jit
    def _quant_int8_block_kernel(X, Q, S, NROWS, K, sxr, sqr, ssr, ssk, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_r = tl.program_id(0)
        pid_k = tl.program_id(1)
        rows = pid_r * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        rmask = rows < NROWS
        cmask = cols < K
        vals = tl.load(X + rows[:, None].to(tl.int64) * sxr + cols[None, :].to(tl.int64),
                       mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=1)
        nz = amax > 0.0
        scale = tl.where(nz, tl.maximum(amax / 127.0, 1e-30), 1.0)
        q = tl.where(nz[:, None] & cmask[None, :], _round_even(vals / scale[:, None], 127.0), 0.0).to(tl.int8)
        tl.store(Q + rows[:, None].to(tl.int64) * sqr + cols[None, :].to(tl.int64), q, mask=rmask[:, None])
        tl.store(S + rows.to(tl.int64) * ssr + pid_k.to(tl.int64) * ssk, scale, mask=rmask)

    @triton.jit
    def _quant_row_int8_kernel(X, Q, S, NROWS, post_scale, D: tl.constexpr, BLOCK_M: tl.constexpr):
        pid_r = tl.program_id(0)
        rows = pid_r * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < NROWS
        cols = tl.arange(0, D)
        vals = tl.load(X + rows[:, None].to(tl.int64) * D + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=1)
        nz = amax > 0.0
        scale = tl.where(nz, tl.maximum(amax / 127.0, 1e-30), 1.0)
        q = tl.where(nz[:, None], _round_even(vals / scale[:, None], 127.0), 0.0).to(tl.int8)
        tl.store(Q + rows[:, None].to(tl.int64) * D + cols[None, :], q, mask=rmask[:, None])
        tl.store(S + rows, scale * post_scale, mask=rmask)

    @triton.jit
    def _contract_int8_block_kernel(
        AQ, AS, BQ, BS, OUT,
        M, N, K_PAD, NK,
        saz, sam, sas_k, sas_z, sbz, sbn, sbs_k, sbs_z, soz, som,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch = tl.program_id(1).to(tl.int64)
        num_m = tl.cdiv(M, BLOCK_M)
        num_n = tl.cdiv(N, BLOCK_N)
        group = GROUP_M * num_n
        first_m = (pid // group) * GROUP_M
        size_m = min(num_m - first_m, GROUP_M)
        pid_m = first_m + (pid % group) % size_m
        pid_n = (pid % group) // size_m

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        rm_ok = rm < M
        rn_ok = rn < N

        a_ptr = AQ + batch * saz + rm[:, None].to(tl.int64) * sam + rk[None, :].to(tl.int64)
        b_ptr = BQ + batch * sbz + rn[:, None].to(tl.int64) * sbn + rk[None, :].to(tl.int64)
        as_ptr = AS + batch * sas_z + rm.to(tl.int64)
        bs_ptr = BS + batch * sbs_z + rn.to(tl.int64)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_idx in range(0, NK):
            a = tl.load(a_ptr, mask=rm_ok[:, None], other=0)
            b = tl.load(b_ptr, mask=rn_ok[:, None], other=0)
            dot_i32 = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
            sa = tl.load(as_ptr, mask=rm_ok, other=0.0)
            sb = tl.load(bs_ptr, mask=rn_ok, other=0.0)
            acc += dot_i32.to(tl.float32) * (sa[:, None] * sb[None, :])
            a_ptr += BLOCK_K
            b_ptr += BLOCK_K
            as_ptr += sas_k
            bs_ptr += sbs_k
        o_ptr = OUT + batch * soz + rm[:, None].to(tl.int64) * som + rn[None, :].to(tl.int64)
        tl.store(o_ptr, acc.to(OUT.dtype.element_ty), mask=rm_ok[:, None] & rn_ok[None, :])

    @triton.jit
    def _contract_i4split_block_kernel(
        AQ, AS, BHI, BLO, BS, OUT,
        M, N, NK,
        saz, sam, sas_k, sas_z, sbz, sbn, sbs_k, sbs_z, soz, som,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch = tl.program_id(1).to(tl.int64)
        num_m = tl.cdiv(M, BLOCK_M)
        num_n = tl.cdiv(N, BLOCK_N)
        group = GROUP_M * num_n
        first_m = (pid // group) * GROUP_M
        size_m = min(num_m - first_m, GROUP_M)
        pid_m = first_m + (pid % group) % size_m
        pid_n = (pid % group) // size_m

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        half_k: tl.constexpr = BLOCK_K // 2
        rk_h = tl.arange(0, half_k)
        rm_ok = rm < M
        rn_ok = rn < N

        a_ptr = AQ + batch * saz + rm[:, None].to(tl.int64) * sam + rk[None, :].to(tl.int64)
        b_hi_ptr = BHI + batch * sbz + rn[:, None].to(tl.int64) * sbn + rk_h[None, :].to(tl.int64)
        b_lo_ptr = BLO + batch * sbz + rn[:, None].to(tl.int64) * sbn + rk_h[None, :].to(tl.int64)
        as_ptr = AS + batch * sas_z + rm.to(tl.int64)
        bs_ptr = BS + batch * sbs_z + rn.to(tl.int64)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_idx in range(0, NK):
            a = tl.load(a_ptr, mask=rm_ok[:, None], other=0)
            hi_r = tl.load(b_hi_ptr, mask=rn_ok[:, None], other=0).to(tl.int32)
            lo_r = tl.load(b_lo_ptr, mask=rn_ok[:, None], other=0).to(tl.int32)
            u_ev = ((hi_r & 0xF) << 4) | (lo_r & 0xF)
            u_od = (hi_r & 0xF0) | ((lo_r >> 4) & 0xF)
            b_ev = ((u_ev << 24) >> 24).to(tl.int8)
            b_od = ((u_od << 24) >> 24).to(tl.int8)
            b = tl.interleave(b_ev, b_od)
            dot_i32 = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
            sa = tl.load(as_ptr, mask=rm_ok, other=0.0)
            sb = tl.load(bs_ptr, mask=rn_ok, other=0.0)
            acc += dot_i32.to(tl.float32) * (sa[:, None] * sb[None, :])
            a_ptr += BLOCK_K
            b_hi_ptr += half_k
            b_lo_ptr += half_k
            as_ptr += sas_k
            bs_ptr += sbs_k
        o_ptr = OUT + batch * soz + rm[:, None].to(tl.int64) * som + rn[None, :].to(tl.int64)
        tl.store(o_ptr, acc.to(OUT.dtype.element_ty), mask=rm_ok[:, None] & rn_ok[None, :])

    @triton.jit
    def _flash_fwd_int8_qk(
        Q_I8, SQ, K_I8, SK, V, BIAS, MASK, OUT,
        sqb, sqh, sqt, sqd, ssqb, ssqh, ssqt,
        skb, skh, skt, skd, sskb, sskh, sskt,
        svb, svh, svt, svd,
        sbb, sbh, sbq, sbk, smb, smk,
        sob, soh, sot, sod,
        H, TQ, TK, B, G,
        D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        per_head = B * nq
        h = (pid // per_head).to(tl.int64)
        r = pid - h.to(tl.int32) * per_head
        per_group = G * nq
        gi = r // per_group
        g0 = gi * G
        gs = tl.minimum(B - g0, G)
        r = r - gi * per_group
        pid_q = r // gs
        b = (g0 + r % gs).to(tl.int64)

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        q_valid = offs_q < TQ

        q = tl.load(Q_I8 + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                    mask=q_valid[:, None], other=0)
        sq = tl.load(SQ + b * ssqb + h * ssqh + offs_q * ssqt, mask=q_valid, other=0.0)
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, D], tl.float32)

        for start in range(0, TK, BLOCK_K):
            offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_valid = (offs_k < TK) | EVEN_K
            k = tl.load(K_I8 + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                        mask=k_valid[:, None], other=0)
            sk = tl.load(SK + b * sskb + h * sskh + offs_k * sskt, mask=k_valid, other=0.0)
            s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (sq[:, None] * sk[None, :])
            s += tl.load(BIAS + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                         mask=q_valid[:, None] & k_valid[None, :], other=0.0).to(tl.float32) * log2_e_c
            keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
            s = tl.where(keep[None, :], s, f32_min_c)
            if not EVEN_K:
                s = tl.where(k_valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                        mask=k_valid[:, None], other=0.0)
            pv = tl.dot(p.to(v.dtype), v)
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        out = acc / l_i[:, None]
        tl.store(OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                 out.to(OUT.dtype.element_ty), mask=q_valid[:, None])

    @triton.jit
    def _flash_fwd_int8_qkv(
        Q_I8, SQ, K_I8, SK, V_I8, VS, VM, BIAS, MASK, OUT,
        sqb, sqh, sqt, sqd, ssqb, ssqh, ssqt,
        skb, skh, skt, skd, sskb, sskh, sskt,
        svb, svh, svt, svd, ssvb, ssvh, ssvd,
        sbb, sbh, sbq, sbk, smb, smk,
        sob, soh, sot, sod,
        H, TQ, TK, B, G,
        D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        per_head = B * nq
        h = (pid // per_head).to(tl.int64)
        r = pid - h.to(tl.int32) * per_head
        per_group = G * nq
        gi = r // per_group
        g0 = gi * G
        gs = tl.minimum(B - g0, G)
        r = r - gi * per_group
        pid_q = r // gs
        b = (g0 + r % gs).to(tl.int64)

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        q_valid = offs_q < TQ

        q = tl.load(Q_I8 + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                    mask=q_valid[:, None], other=0)
        sq = tl.load(SQ + b * ssqb + h * ssqh + offs_q * ssqt, mask=q_valid, other=0.0)
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, D], tl.float32)

        for start in range(0, TK, BLOCK_K):
            offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_valid = (offs_k < TK) | EVEN_K
            k = tl.load(K_I8 + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                        mask=k_valid[:, None], other=0)
            sk = tl.load(SK + b * sskb + h * sskh + offs_k * sskt, mask=k_valid, other=0.0)
            s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (sq[:, None] * sk[None, :])
            s += tl.load(BIAS + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                         mask=q_valid[:, None] & k_valid[None, :], other=0.0).to(tl.float32) * log2_e_c
            keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
            s = tl.where(keep[None, :], s, f32_min_c)
            if not EVEN_K:
                s = tl.where(k_valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            p_i8 = tl.minimum(tl.maximum(tl.floor(p * 127.0 + 0.5).to(tl.int32), 0), 127).to(tl.int8)
            v = tl.load(V_I8 + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                        mask=k_valid[:, None], other=0)
            pv = tl.dot(p_i8, v, out_dtype=tl.int32).to(tl.float32)
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        vs = tl.load(VS + b * ssvb + h * ssvh + offs_d * ssvd)
        vm = tl.load(VM + b * ssvb + h * ssvh + offs_d * ssvd)
        out = (acc / (127.0 * l_i[:, None])) * vs[None, :] + vm[None, :]
        tl.store(OUT + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                 out.to(OUT.dtype.element_ty), mask=q_valid[:, None])

    def _quant_block_gpu(x: torch.Tensor, block_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        z, m, k = x.shape
        nk = math.ceil(k / block_k)
        k_pad = nk * block_k
        xr = x.contiguous().reshape(z * m, k)
        q = torch.empty((z, m, k_pad), device=x.device, dtype=torch.int8)
        s = torch.empty((nk, z, m), device=x.device, dtype=torch.float32)
        nrows = z * m
        _quant_int8_block_kernel[(triton.cdiv(nrows, 16), nk)](
            xr, q.reshape(nrows, k_pad), s.reshape(nk, nrows),
            nrows, k, xr.stride(0), k_pad, 1, nrows,
            BLOCK_M=16, BLOCK_K=block_k, num_warps=4, num_stages=2,
        )
        return q, s

    def _contract_int8_gpu(aq: torch.Tensor, a_s: torch.Tensor, bq: torch.Tensor, b_s: torch.Tensor, block_k: int, out: torch.Tensor | None = None) -> torch.Tensor:
        z, m, k_pad = aq.shape
        n = bq.shape[1]
        nk = a_s.shape[0]
        if out is None:
            out = torch.empty((z, m, n), device=aq.device, dtype=torch.bfloat16)
        bm, bn = 128, 128
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), z)
        _contract_int8_block_kernel[grid](
            aq, a_s, bq, b_s, out, m, n, k_pad, nk,
            aq.stride(0), aq.stride(1), a_s.stride(0), a_s.stride(1),
            bq.stride(0), bq.stride(1), b_s.stride(0), b_s.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=block_k, GROUP_M=8,
            num_warps=8, num_stages=3 if block_k == 64 else 2,
        )
        return out

    def _contract_i4split_gpu(aq: torch.Tensor, a_s: torch.Tensor, bhi: torch.Tensor, blo: torch.Tensor, b_s: torch.Tensor, block_k: int = 64, out: torch.Tensor | None = None) -> torch.Tensor:
        z, m, _ = aq.shape
        n = bhi.shape[1]
        nk = a_s.shape[0]
        if out is None:
            out = torch.empty((z, m, n), device=aq.device, dtype=torch.bfloat16)
        bm, bn = 128, 128
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), z)
        _contract_i4split_block_kernel[grid](
            aq, a_s, bhi, blo, b_s, out, m, n, nk,
            aq.stride(0), aq.stride(1), a_s.stride(0), a_s.stride(1),
            bhi.stride(0), bhi.stride(1), b_s.stride(0), b_s.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=block_k, GROUP_M=8,
            num_warps=8, num_stages=3,
        )
        return out

    def _quant_qk_gpu(t: torch.Tensor, post_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        b, h, n_len, d = t.shape
        q = torch.empty_like(t, dtype=torch.int8)
        s = torch.empty((b, h, n_len), device=t.device, dtype=torch.float32)
        nrows = b * h * n_len
        _quant_row_int8_kernel[(triton.cdiv(nrows, 32),)](
            t.reshape(nrows, d), q.reshape(nrows, d), s.reshape(nrows),
            nrows, float(post_scale), D=d, BLOCK_M=32, num_warps=4, num_stages=2,
        )
        return q, s

    def _quant_vcol_gpu(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vm = v.float().mean(dim=-2)
        vc = v.float() - vm.unsqueeze(-2)
        amax = vc.abs().amax(dim=-2)
        vs = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).clamp_min(1e-30)
        vq = torch.where((amax > 0).unsqueeze(-2), torch.clamp(torch.round(vc / vs.unsqueeze(-2)), -127.0, 127.0), 0.0)
        return vq.to(torch.int8).contiguous(), vs.contiguous(), vm.contiguous()

    def _time_trimul_64(a: torch.Tensor, b: torch.Tensor, b_t: torch.Tensor, ref_fp32: torch.Tensor, n_len: int):
        aq64, as64 = _quant_block_gpu(a, 64)
        bq64, bs64 = _quant_block_gpu(b, 64)
        out_i8_64 = _contract_int8_gpu(aq64, as64, bq64, bs64, 64)
        rel_64, max_64 = _rel_l2_and_max(out_i8_64, ref_fp32)
        b_hi, b_lo = pack_int8_to_i4split(bq64)
        out_i4sp = _contract_i4split_gpu(aq64, as64, b_hi, b_lo, bs64, 64)
        i4sp_diff = float((out_i4sp - out_i8_64).abs().max().item())
        n_bands = max(1, n_len // a.shape[1])

        def _amort_64():
            aq_k, as_k = _quant_block_gpu(a, 64)
            _contract_int8_gpu(aq_k, as_k, bq64, bs64, 64)

        b_int8_64_mib = round((bq64.numel() + bs64.numel() * 4) / MIB, 2)
        b_i4hi_mib = round((b_hi.numel() + bs64.numel() * 4) / MIB, 2)
        b_quant_res = _paired_ab_timing(partial(triton_bf16_contract, a, b_t), partial(_quant_block_gpu, b, 64), warmup=warmup, repeats=repeats)
        t_cub_tri = _paired_ab_timing(partial(triton_bf16_contract, a, b_t), partial(torch.bmm, a, b_t), warmup=warmup, repeats=repeats)
        t_64_tri = _paired_ab_timing(partial(triton_bf16_contract, a, b_t), partial(_contract_int8_gpu, aq64, as64, bq64, bs64, 64), warmup=warmup, repeats=repeats)
        t_64q_tri = _paired_ab_timing(partial(triton_bf16_contract, a, b_t), _amort_64, warmup=warmup, repeats=repeats)
        t_64_cub = _paired_ab_timing(partial(torch.bmm, a, b_t), partial(_contract_int8_gpu, aq64, as64, bq64, bs64, 64), warmup=warmup, repeats=repeats)
        return {
            "b_int8_1x64_mib": b_int8_64_mib,
            "b_i4hi_gpu_mib": b_i4hi_mib,
            "rel_l2_int8_1x64": rel_64,
            "max_abs_int8_1x64": max_64,
            "i4split_max_abs_vs_int8_1x64": i4sp_diff,
            "cublas_bf16": t_cub_tri,
            "int8_1x64_contract": t_64_tri,
            "int8_1x64_with_quant_a": t_64q_tri,
            "quant_b_1x64_only_ms": b_quant_res["cand_median_ms"],
            "quant_b_amortized_ms": round(b_quant_res["cand_median_ms"] / n_bands, 4),
            "vs_cub_64": t_64_cub,
        }

    def _time_trimul_i4split(a: torch.Tensor, b: torch.Tensor, b_t: torch.Tensor):
        aq64, as64 = _quant_block_gpu(a, 64)
        bq64, bs64 = _quant_block_gpu(b, 64)
        b_hi, b_lo = pack_int8_to_i4split(bq64)
        del bq64
        torch.cuda.empty_cache()
        t_sp_tri = _paired_ab_timing(partial(triton_bf16_contract, a, b_t), partial(_contract_i4split_gpu, aq64, as64, b_hi, b_lo, bs64, 64), warmup=warmup, repeats=repeats)
        t_sp_cub = _paired_ab_timing(partial(torch.bmm, a, b_t), partial(_contract_i4split_gpu, aq64, as64, b_hi, b_lo, bs64, 64), warmup=warmup, repeats=repeats)
        return t_sp_tri, t_sp_cub

    def _time_trimul_128(a: torch.Tensor, b: torch.Tensor, b_t: torch.Tensor, ref_fp32: torch.Tensor):
        aq128, as128 = _quant_block_gpu(a, 128)
        bq128, bs128 = _quant_block_gpu(b, 128)
        out_i8_128 = _contract_int8_gpu(aq128, as128, bq128, bs128, 128)
        rel_128, max_128 = _rel_l2_and_max(out_i8_128, ref_fp32)
        t_128_tri = _paired_ab_timing(partial(triton_bf16_contract, a, b_t), partial(_contract_int8_gpu, aq128, as128, bq128, bs128, 128), warmup=warmup, repeats=repeats)
        t_128_cub = _paired_ab_timing(partial(torch.bmm, a, b_t), partial(_contract_int8_gpu, aq128, as128, bq128, bs128, 128), warmup=warmup, repeats=repeats)
        return rel_128, max_128, t_128_tri, t_128_cub

    def _time_cublas_int_mm(a: torch.Tensor, b: torch.Tensor, b_t: torch.Tensor) -> dict[str, Any]:
        a_i8_r = torch.clamp(torch.round(a.float() / (a.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)), -127, 127).to(torch.int8)
        b_i8_r = torch.clamp(torch.round(b.float() / (b.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)), -127, 127).to(torch.int8)
        b_i8_rt = b_i8_r.transpose(1, 2)
        c_dim = a.shape[0]
        return _paired_ab_timing(
            partial(torch.bmm, a, b_t),
            lambda: [torch._int_mm(a_i8_r[ci], b_i8_rt[ci]) for ci in range(c_dim)],
            warmup=warmup, repeats=repeats,
        )

    def _bench_trimul_one(n_len: int) -> dict[str, Any]:
        c_dim, band_m = 128, 256
        a = (torch.randn((c_dim, band_m, n_len), generator=gen, device=device, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
        b = (torch.randn((c_dim, n_len, n_len), generator=gen, device=device, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
        idx_out = torch.randint(0, band_m, (c_dim, 4), generator=gen, device=device)
        idx_k = torch.randint(0, n_len, (c_dim, 4), generator=gen, device=device)
        a.scatter_(1, idx_out[:, :, None].expand(c_dim, 4, n_len), float(a.abs().amax().item()) * 6.0)
        b.scatter_(2, idx_k[:, None, :].expand(c_dim, n_len, 4), float(b.abs().amax().item()) * 6.0)

        b_t = b.transpose(1, 2)
        ref_fp32 = torch.empty((c_dim, band_m, n_len), device=device, dtype=torch.float32)
        for c0 in range(0, c_dim, 16):
            c1 = min(c0 + 16, c_dim)
            ref_fp32[c0:c1] = torch.bmm(a[c0:c1].float(), b_t[c0:c1].float())
        rel_bf16, _ = _rel_l2_and_max(triton_bf16_contract(a, b_t), ref_fp32)
        r64 = _time_trimul_64(a, b, b_t, ref_fp32, n_len)
        torch.cuda.empty_cache()
        t_sp_tri, t_sp_cub = _time_trimul_i4split(a, b, b_t)
        torch.cuda.empty_cache()
        rel_128, max_128, t_128_tri, t_128_cub = _time_trimul_128(a, b, b_t, ref_fp32)
        torch.cuda.empty_cache()

        res_entry: dict[str, Any] = {
            "n": n_len,
            "band_rows": band_m,
            "channels": c_dim,
            "b_bf16_mib": round(b.numel() * b.element_size() / MIB, 2),
            "b_int8_1x64_mib": r64["b_int8_1x64_mib"],
            "b_i4hi_gpu_mib": r64["b_i4hi_gpu_mib"],
            "rel_l2_triton_bf16": rel_bf16,
            "rel_l2_int8_1x64": r64["rel_l2_int8_1x64"],
            "max_abs_int8_1x64": r64["max_abs_int8_1x64"],
            "rel_l2_int8_1x128": rel_128,
            "max_abs_int8_1x128": max_128,
            "i4split_max_abs_vs_int8_1x64": r64["i4split_max_abs_vs_int8_1x64"],
            "vs_triton_bf16": {
                "cublas_bf16": r64["cublas_bf16"],
                "int8_1x64_contract": r64["int8_1x64_contract"],
                "int8_1x64_with_quant_a": r64["int8_1x64_with_quant_a"],
                "int8_1x128_contract": t_128_tri,
                "i4split_1x64_contract": t_sp_tri,
                "quant_b_1x64_only_ms": r64["quant_b_1x64_only_ms"],
                "quant_b_amortized_ms": r64["quant_b_amortized_ms"],
            },
            "vs_cublas_bf16": {
                "int8_1x64_contract": r64["vs_cub_64"],
                "int8_1x128_contract": t_128_cub,
                "i4split_1x64_contract": t_sp_cub,
            },
        }
        if hasattr(torch, "_int_mm"):
            try:
                res_entry["vs_cublas_bf16"]["cublas_int_mm_loop"] = _time_cublas_int_mm(a, b, b_t)
            except RuntimeError as exc:
                res_entry["vs_cublas_bf16"]["cublas_int_mm_error"] = str(exc)
        return res_entry

    gen = torch.Generator(device=device).manual_seed(seed)
    trimul_bench = {f"n{n_len}": _bench_trimul_one(n_len) for n_len in (2048, 4096)}
    torch.cuda.empty_cache()

    def _bench_full_trimul_op() -> dict[str, Any]:
        n_full, c_full, band_full = 2048, 128, 256
        act_tm = (torch.randn((n_full, n_full, c_full), generator=gen, device=device, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        mask_tm = torch.ones((n_full, n_full), device=device, dtype=torch.bfloat16)
        w_tm = TriangleMultiplicationWeights(
            ln_scale=torch.ones(c_full, device=device, dtype=torch.bfloat16),
            ln_offset=torch.zeros(c_full, device=device, dtype=torch.bfloat16),
            w_projection=(torch.randn((c_full, 2 * c_full), generator=gen, device=device) * (c_full**-0.5)).to(torch.bfloat16),
            w_gate=(torch.randn((c_full, 2 * c_full), generator=gen, device=device) * (c_full**-0.5)).to(torch.bfloat16),
            center_scale=torch.ones(c_full, device=device, dtype=torch.bfloat16),
            center_offset=torch.zeros(c_full, device=device, dtype=torch.bfloat16),
            w_output=(torch.randn((c_full, c_full), generator=gen, device=device) * (c_full**-0.5)).to(torch.bfloat16),
            w_gating=(torch.randn((c_full, c_full), generator=gen, device=device) * (c_full**-0.5)).to(torch.bfloat16),
        )
        stages = TriangleMultiplicationStages(w_tm, act_tm, contraction="triton", fast_variance=True, backend="triton")

        def _run_bf16_trimul_op() -> torch.Tensor:
            return triangle_multiplication(act_tm, mask_tm, w_tm, outgoing=True, fast_variance=True, backend="triton", band_rows=band_full, contraction="triton")

        def _run_int8_trimul_op() -> torch.Tensor:
            b_full = stages.operand(act_tm, mask_tm).view(c_full, n_full, n_full)
            bq, bs = _quant_block_gpu(b_full, 64)
            out = torch.empty_like(act_tm)
            for r0 in range(0, n_full, band_full):
                rb = min(band_full, n_full - r0)
                rows = act_tm[r0:r0 + rb]
                a_band = stages.operand_a(rows, mask_tm[r0:r0 + rb]).view(c_full, rb, n_full)
                aq, a_s = _quant_block_gpu(a_band, 64)
                cij = _contract_int8_gpu(aq, a_s, bq, bs, 64)
                stages._epilogue(cij, rows, out[r0:r0 + rb], False)
            return out

        rel_full, max_full = _rel_l2_and_max(_run_int8_trimul_op(), _run_bf16_trimul_op())
        ab = _paired_ab_timing(_run_bf16_trimul_op, _run_int8_trimul_op, warmup=3, repeats=15)
        ab["rel_l2_vs_bf16_op"] = rel_full
        ab["max_abs_vs_bf16_op"] = max_full
        return ab

    trimul_op_ab = _bench_full_trimul_op()
    torch.cuda.empty_cache()

    def _bench_triattn_one(n_len: int) -> dict[str, Any]:
        b_rows, heads, d_head = 64, 4, 32
        q = (torch.randn((b_rows, heads, n_len, d_head), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16).contiguous()
        k = (torch.randn((b_rows, heads, n_len, d_head), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16).contiguous()
        v = (torch.randn((b_rows, heads, n_len, d_head), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16).contiguous()
        bias = (torch.randn((heads, n_len, n_len), generator=gen, device=device, dtype=torch.float32) * 1.5).to(torch.bfloat16).contiguous()
        km = torch.ones((b_rows, n_len), device=device, dtype=torch.bool)
        km[:, -32:] = False
        km_u8 = km.to(torch.uint8)

        inv_sqrt_d = d_head**-0.5
        q_i8, sq = _quant_qk_gpu(q, inv_sqrt_d * constants.LOG2_E)
        k_i8, sk = _quant_qk_gpu(k, 1.0)
        v_i8, vs, vm = _quant_vcol_gpu(v)

        def _run_fa_bf16() -> torch.Tensor:
            return flash_attention(q, k, v, bias=bias, key_mask=km, scale=inv_sqrt_d, mask_mode="where", backend="triton", batch_group=8)

        def _launch_fa_int8_qk(q_arg, sq_arg, k_arg, sk_arg) -> torch.Tensor:
            out = torch.empty_like(q)
            grid = (heads * b_rows * math.ceil(n_len / 64),)
            _flash_fwd_int8_qk[grid](
                q_arg, sq_arg, k_arg, sk_arg, v, bias, km_u8, out,
                *q_arg.stride(), *sq_arg.stride(),
                *k_arg.stride(), *sk_arg.stride(),
                *v.stride(),
                0, bias.stride(0), bias.stride(1), bias.stride(2),
                km_u8.stride(0), km_u8.stride(1),
                *out.stride(),
                heads, n_len, n_len, b_rows, 8,
                D=d_head, BLOCK_Q=64, BLOCK_K=64, EVEN_K=(n_len % 64 == 0),
                num_warps=constants.FLASH_NUM_WARPS, num_stages=constants.FLASH_NUM_STAGES,
            )
            return out

        def _launch_fa_int8_qkv(q_arg, sq_arg, k_arg, sk_arg, v_arg, vs_arg, vm_arg) -> torch.Tensor:
            out = torch.empty_like(q)
            grid = (heads * b_rows * math.ceil(n_len / 64),)
            _flash_fwd_int8_qkv[grid](
                q_arg, sq_arg, k_arg, sk_arg, v_arg, vs_arg, vm_arg, bias, km_u8, out,
                *q_arg.stride(), *sq_arg.stride(),
                *k_arg.stride(), *sk_arg.stride(),
                *v_arg.stride(), *vs_arg.stride(),
                0, bias.stride(0), bias.stride(1), bias.stride(2),
                km_u8.stride(0), km_u8.stride(1),
                *out.stride(),
                heads, n_len, n_len, b_rows, 8,
                D=d_head, BLOCK_Q=64, BLOCK_K=64, EVEN_K=(n_len % 64 == 0),
                num_warps=constants.FLASH_NUM_WARPS, num_stages=constants.FLASH_NUM_STAGES,
            )
            return out

        def _run_fa_i8_qk_quant() -> torch.Tensor:
            q_k, sq_k = _quant_qk_gpu(q, inv_sqrt_d * constants.LOG2_E)
            k_k, sk_k = _quant_qk_gpu(k, 1.0)
            return _launch_fa_int8_qk(q_k, sq_k, k_k, sk_k)

        def _run_fa_i8_qkv_quant() -> torch.Tensor:
            q_k, sq_k = _quant_qk_gpu(q, inv_sqrt_d * constants.LOG2_E)
            k_k, sk_k = _quant_qk_gpu(k, 1.0)
            v_k, vs_k, vm_k = _quant_vcol_gpu(v)
            return _launch_fa_int8_qkv(q_k, sq_k, k_k, sk_k, v_k, vs_k, vm_k)

        ref_fa = torch.empty_like(q, dtype=torch.float32)
        for b0 in range(0, b_rows, 4):
            b1 = min(b0 + 4, b_rows)
            ref_fa[b0:b1] = _fp32_attn(q[b0:b1], k[b0:b1], v[b0:b1], bias, km[b0:b1], mask_mode="where")
        rel_bf, _ = _rel_l2_and_max(_run_fa_bf16(), ref_fa)
        rel_qk, max_qk = _rel_l2_and_max(_launch_fa_int8_qk(q_i8, sq, k_i8, sk), ref_fa)
        rel_qkv, max_qkv = _rel_l2_and_max(_launch_fa_int8_qkv(q_i8, sq, k_i8, sk, v_i8, vs, vm), ref_fa)

        return {
            "n": n_len,
            "band_rows": b_rows,
            "heads": heads,
            "dim": d_head,
            "rel_l2_bf16": rel_bf,
            "rel_l2_int8_qk": rel_qk,
            "max_abs_int8_qk": max_qk,
            "rel_l2_int8_qkv": rel_qkv,
            "max_abs_int8_qkv": max_qkv,
            "int8_qk_kernel_only": _paired_ab_timing(_run_fa_bf16, partial(_launch_fa_int8_qk, q_i8, sq, k_i8, sk), warmup=warmup, repeats=repeats),
            "int8_qk_with_quant": _paired_ab_timing(_run_fa_bf16, _run_fa_i8_qk_quant, warmup=warmup, repeats=repeats),
            "int8_qkv_kernel_only": _paired_ab_timing(_run_fa_bf16, partial(_launch_fa_int8_qkv, q_i8, sq, k_i8, sk, v_i8, vs, vm), warmup=warmup, repeats=repeats),
            "int8_qkv_with_quant": _paired_ab_timing(_run_fa_bf16, _run_fa_i8_qkv_quant, warmup=warmup, repeats=repeats),
        }

    triattn_bench: dict[str, Any] = {}
    for n_len in (2048, 4096):
        triattn_bench[f"n{n_len}"] = _bench_triattn_one(n_len)
        torch.cuda.empty_cache()

    return {
        "device_name": torch.cuda.get_device_name(device),
        "trimul_contraction": trimul_bench,
        "trimul_full_op_n2048": trimul_op_ab,
        "triattn_flash": triattn_bench,
    }


def _run_dry(device: torch.device, seed: int) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(seed)
    n, c, h, d = 80, 32, 4, 32
    act = torch.randn((n, n, c), generator=gen, device=device, dtype=torch.bfloat16) * 0.4 + 0.35
    idx = torch.arange(n, device=device)
    act[idx, idx] *= 25.0
    mask = torch.ones((n, n), device=device, dtype=torch.bfloat16)
    mask[72:, :] = 0
    mask[:, 72:] = 0

    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        ln_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        w_projection=(torch.randn((c, 2 * c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        w_gate=(torch.randn((c, 2 * c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        center_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        center_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        w_output=(torch.randn((c, c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        w_gating=(torch.randn((c, c), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
    )
    hd = h * d
    w_ta = TriangleAttentionWeights(
        norm_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, h), generator=gen, device=device) * 4.0).to(torch.bfloat16),
        q=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        k=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        v=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        gate=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        output=(torch.randn((hd, c), generator=gen, device=device) * (hd**-0.5)).to(torch.bfloat16),
        num_heads=h,
    )
    tm_res = evaluate_trimul_iter3(
        act, mask, w_tm, outgoing=True, fast_variance=True, sample_rows=16, c_chunk=16, seed=seed
    )
    ta_res = evaluate_triattn_iter3(
        act, mask, w_ta, transpose=False, fast_variance=True,
        bias_from_untransposed=True, key_mask_swapped=True, mask_mode="where",
        sample_rows=16, seed=seed,
    )
    return {
        "gate": "gate61a",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": {
            "synthetic_dry": {
                "model": "synthetic_dry",
                "tokens": n,
                "i4split_max_abs_vs_int8_1x64": tm_res["i4split_max_abs_vs_int8_1x64"],
                "trimul_summary": _aggregate_trimul_iter3([tm_res]),
                "triattn_summary": _aggregate_triattn_iter3([ta_res]),
            }
        },
        "level4": None,
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 61a: Zero-Outlier INT8/4b+4b Closure & Real Triton INT8 Kernels")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    p.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--trimul-rows", type=int, default=64)
    p.add_argument("--triattn-rows", type=int, default=32)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--skip-l4", action="store_true")
    p.add_argument("--l4-only", action="store_true")
    p.add_argument("--l4-repeats", type=int, default=25)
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
        l4_data = None
        if not args.skip_l4 and device.type == "cuda":
            l4_data = run_l4_benchmarks(device, repeats=args.l4_repeats, seed=args.seed)
            print("completed level4 benchmarks", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        results: dict[str, Any] = {}
        if not args.l4_only:
            models = [m.strip() for m in args.models.split(",") if m.strip()]
            bad = [m for m in models if m not in SUPPORTED_MODELS]
            if not models or bad:
                raise ValueError(f"unsupported --models {models}; expected subset of {SUPPORTED_MODELS}")
            for model_name in models:
                results[model_name] = run_model_probe(
                    model_name,
                    case_dir=args.case_dir,
                    backend=args.backend,
                    device=device,
                    weights_path=args.weights,
                    trimul_rows=args.trimul_rows,
                    triattn_rows=args.triattn_rows,
                    c_chunk=args.c_chunk,
                    seed=args.seed,
                )
        payload = {
            "gate": "gate61a",
            "mode": "real",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "torch": torch.__version__,
            "models": results,
            "level4": l4_data,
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
