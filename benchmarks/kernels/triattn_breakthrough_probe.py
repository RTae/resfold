"""Round 035 4-track breakthrough probe for >=1.7x Hopper SM90 triangle attention.

Tests across all 6/6 cached real AF3 layer-36 captures:
  Track 1: Zero-MUFU direct-BF16 exp2 (1-FFMA Schraudolph, 50% hybrid, degree-2 quadratic).
  Track 2: FP16 Q@K^T accumulator (HGMMA.F16.F16.F16 k=16+k=16) + FP16 bias + direct-BF16 exp2.
  Track 3: 2x Tensor Core FP8 E4M3FN QK (weight-folded 32x32 Hadamard + K-mean + blk64/tok) and
           shifted-256 (2^(z+8)) FP8 E4M3FN P x E4M3FN V (exact & 1-HFMA2 direct-E4M3 exp2).
  Track 4: Full-operation stage timing & projection Amdahl roofline (Triton LN+linear vs shared-LN cuBLAS & FP8 _scaled_mm).
"""

from __future__ import annotations

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.accuracy.attention_input_error import RULE_7_BAR, summary
from benchmarks.accuracy.operation_error import per_vector_errors
from src.kernels.constants import SM90_KEY_TILE, SM90_QUERY_TILE
from src.kernels.fused_linear import gated_projection, layer_norm_linear

RULE_B_BAR = 1.25
SUB_CHUNK = 32
CHUNKS_PER_STEP = SM90_KEY_TILE // SUB_CHUNK  # 4
LOG2E = math.log2(math.e)
FTZ_THRESHOLD = 2.0**-126
_BF16_MAGIC0 = float(1.5 * (2**23) + 127 * 128)
_BF16_MIN_RAW = float(1.5 * (2**23))
_BF16_MAX_RAW = float(1.5 * (2**23) + 32639.0)  # 0x7f7f = BF16 max finite (never inf/NaN)
_FP8_E4M3_MAX = 448.0


def exp2_schraudolph_bf16(z: torch.Tensor, c: float = 5.5) -> torch.Tensor:
    """Bit-accurate 1-FFMA Schraudolph 2^z direct to BF16 (0 MUFU.EX2, 0 F2FP)."""
    zf = torch.nan_to_num(z.float(), nan=-1e9, posinf=127.0, neginf=-1e9)
    raw = (zf * 128.0 + (_BF16_MAGIC0 - c)).clamp(min=_BF16_MIN_RAW, max=_BF16_MAX_RAW)
    return (raw.view(torch.int32) & 0xFFFF).to(torch.int16).view(torch.bfloat16)


def exp2_quad_bf16(z: torch.Tensor, a: float = 0.330) -> torch.Tensor:
    """Bit-accurate 2^f ~ 1 + f + a*f*(f-1) direct to BF16 (<0.9% max / 0.33% RMS rel err, 0 MUFU)."""
    zf = torch.nan_to_num(z.float(), nan=-1e9, posinf=127.0, neginf=-1e9)
    clamped = zf.clamp(min=-128.0, max=127.0)
    fl = torch.floor(clamped)
    f = clamped - fl
    raw = (128.0 * zf + _BF16_MAGIC0 + (128.0 * a) * f * (f - 1.0)).clamp(
        min=_BF16_MIN_RAW, max=_BF16_MAX_RAW
    )
    return (raw.view(torch.int32) & 0xFFFF).to(torch.int16).view(torch.bfloat16)


def exp2_hfma2_e4m3_shift256(z: torch.Tensor, c: float = 0.35) -> torch.Tensor:
    """Bit-accurate 1-HFMA2 direct-FP8-E4M3FN 2^(z+8) (0 MUFU, ~0.5 HFMA2/score)."""
    zh = torch.nan_to_num(z.float(), nan=-1e4, posinf=10.0, neginf=-1e4).clamp(min=-1e4, max=10.0).to(torch.float16)
    raw = (zh.float() * 8.0 + (1024.0 + 120.0 - c)).to(torch.float16).clamp(min=1024.0, max=1150.0)
    return (raw.view(torch.int16) & 0xFF).to(torch.uint8).view(torch.float8_e4m3fn)


def hadamard_matrix(d: int, device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Construct orthonormal d x d Walsh-Hadamard matrix (H @ H.T == I)."""
    if d < 1 or (d & (d - 1)) != 0:
        raise ValueError(f"d must be a positive power of 2, got {d}")
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(float(d))).to(dtype=dtype)


def _exact_exp2_bf16(z: torch.Tensor) -> torch.Tensor:
    p = torch.exp2(z)
    return torch.where(p < FTZ_THRESHOLD, torch.zeros_like(p), p).to(torch.bfloat16)


def _exact_exp2_e4m3_shift256(z: torch.Tensor) -> torch.Tensor:
    p = torch.exp2(z + 8.0)
    p = torch.where(p < FTZ_THRESHOLD, torch.zeros_like(p), p).clamp(max=_FP8_E4M3_MAX)
    return p.to(torch.float8_e4m3fn)


def _quant_e4m3_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = (x.abs().amax(dim=-1, keepdim=True) / _FP8_E4M3_MAX).clamp(min=1e-12)
    return (x / s).to(torch.float8_e4m3fn), s


def _quant_e4m3_block64(x_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., T_pad, D] where T_pad % 64 == 0 per 64-token block into E4M3FN + [..., T_pad//64, 1, 1]."""
    *lead, t_pad, d = x_pad.shape
    blk = x_pad.view(*lead, t_pad // 64, 64, d)
    s = (blk.abs().amax(dim=(-2, -1), keepdim=True) / _FP8_E4M3_MAX).clamp(min=1e-12)
    q = (blk / s).to(torch.float8_e4m3fn)
    return q.view(*lead, t_pad, d), s


def _quant_v_e4m3_per_channel(v_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize valid V [band, H, kp, D] per (band_row, H, channel) -> (v_f8 [band, H, kp, D], s_v [band, H, 1, D])."""
    s_v = (v_valid.abs().amax(dim=2, keepdim=True) / _FP8_E4M3_MAX).clamp(min=1e-12)
    return (v_valid / s_v).to(torch.float8_e4m3fn), s_v


def _safe_diff_old_new(m_old: torch.Tensor, m_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    grow = (m_new - m_old) > 0.0
    diff = torch.where(grow & torch.isfinite(m_old), m_old - m_new, float("-inf"))
    return grow, diff


def _apply_alpha(mode: str, grow: torch.Tensor, diff_m: torch.Tensor, shape_l: tuple[int, ...], dev) -> torch.Tensor:
    one = torch.ones(shape_l, dtype=torch.float32, device=dev)
    if mode == "exact":
        a = torch.exp2(diff_m)
    elif mode == "schr45":
        a = exp2_schraudolph_bf16(diff_m, c=4.5).float()
    elif mode == "schr55":
        a = exp2_schraudolph_bf16(diff_m, c=5.5).float()
    elif mode == "schr65":
        a = exp2_schraudolph_bf16(diff_m, c=6.5).float()
    elif mode == "quad330":
        a = exp2_quad_bf16(diff_m, a=0.330).float()
    elif mode == "hfma2":
        a = exp2_hfma2_e4m3_shift256(diff_m, c=0.35).float() / 256.0
    else:
        raise ValueError(f"unknown alpha mode {mode!r}")
    return torch.where(grow, a, one)


def _step_variants(
    acc_o: dict[str, torch.Tensor],
    acc_l: dict[str, torch.Tensor],
    sc_l2: torch.Tensor,
    m_log2: torch.Tensor,
    variant_defs: list[tuple],
    vc_tensors: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Update online accumulators for a list of variants sharing sc_l2 & m_log2."""
    mx_l2 = sc_l2.amax(dim=-1)
    new_m = torch.maximum(m_log2, mx_l2)
    grow, diff_m = _safe_diff_old_new(m_log2, new_m)
    neg = torch.where(torch.isfinite(new_m), -new_m, torch.zeros_like(new_m))
    z = sc_l2 + neg[..., None]

    alphas: dict[str, torch.Tensor] = {}
    for name, p_fn, alpha_mode, v_key in variant_defs:
        if alpha_mode not in alphas:
            alphas[alpha_mode] = _apply_alpha(alpha_mode, grow, diff_m, new_m.shape, sc_l2.device)
        alpha = alphas[alpha_mode]
        p = p_fn(z).float()
        v_mat = vc_tensors[v_key]
        acc_o[name] = acc_o[name] * alpha[..., None] + torch.matmul(p, v_mat)
        acc_l[name] = acc_l[name] * alpha + p.sum(dim=-1)
    return new_m


def _finalize(
    acc_o: torch.Tensor,
    acc_l: torch.Tensor,
    n: int,
    *,
    post_scale: torch.Tensor | None = None,
    post_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    inv_l = torch.where(acc_l > 0.0, 1.0 / acc_l, torch.zeros_like(acc_l))
    out = acc_o * inv_l[..., None]
    if post_scale is not None:
        out = out * post_scale
    if post_bias is not None:
        out = out + post_bias
    br, heads, n_qt, qt_sz, dim = out.shape
    return out.reshape(br, heads, n_qt * qt_sz, dim)[:, :, :n, :].to(torch.bfloat16)


@torch.no_grad()
def eval_breakthrough_variants(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    bias_bf16: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    chunk_r: int = 4,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Evaluate Track 1-3 precision architectures in exact SM90 32-key online chunks."""
    band, heads, n, dim = qh.shape
    dev = qh.device
    scale_log2 = float(scale * LOG2E)
    n_qt = -(-n // SM90_QUERY_TILE)
    n_kt = -(-n // SM90_KEY_TILE)
    qp = n_qt * SM90_QUERY_TILE
    kp = n_kt * SM90_KEY_TILE

    q_pad_bf = F.pad(qh.to(torch.bfloat16), (0, 0, 0, qp - n)).float()
    k_pad_bf = F.pad(kh.to(torch.bfloat16), (0, 0, 0, kp - n)).float()
    v_pad_bf = F.pad(vh.to(torch.bfloat16), (0, 0, 0, kp - n)).float()
    v_pad_f16 = F.pad(vh.to(torch.float16), (0, 0, 0, kp - n)).float()

    km_pad = F.pad(key_mask.to(torch.bool), (0, kp - n), value=False)
    km_3d = km_pad[:, None, :, None]
    v_valid_f = torch.where(km_3d, v_pad_bf, 0.0)
    v_f8_pad, s_v_ch = _quant_v_e4m3_per_channel(v_valid_f)

    # Shifted (V - v_mean) for P@V invariance check
    km_4d = key_mask[:, None, :, None]
    k_cnt = km_4d.sum(dim=2, keepdim=True).clamp(min=1.0)
    v_valid_unpad = torch.where(km_4d, vh.to(torch.bfloat16).float(), 0.0)
    v_mean_ch = v_valid_unpad.sum(dim=2, keepdim=True) / k_cnt  # [band, H, 1, D]
    v_centered_pad = torch.where(km_3d, v_pad_bf - v_mean_ch, 0.0)
    vm_f8_pad, s_vm_ch = _quant_v_e4m3_per_channel(v_centered_pad)

    # Telemetry
    b_div_raw = bias_bf16.float() / scale
    b_div_bf16 = b_div_raw.to(torch.bfloat16).float()
    b_div_fp16 = b_div_raw.to(torch.float16).float()
    any_k = key_mask.any(dim=0)
    telemetry = {
        "max_abs_q": round(float(qh.abs().amax().item()), 4),
        "max_abs_k": round(float(torch.where(km_4d, kh.float().abs(), 0.0).amax().item()), 4),
        "max_abs_v": round(float(torch.where(km_4d, vh.float().abs(), 0.0).amax().item()), 4),
        "max_abs_bias_div": round(float(torch.where(any_k[None, None, :], b_div_bf16.abs(), 0.0).amax().item()), 4),
        "max_abs_qk_plus_bias_fp16": 0.0,
        "fp16_qk_all_finite": True,
    }

    b_pad_bf = F.pad(b_div_bf16, (0, kp - n, 0, qp - n)).view(heads, n_qt, SM90_QUERY_TILE, n_kt, CHUNKS_PER_STEP, SUB_CHUNK)
    b_pad_f16 = F.pad(b_div_fp16, (0, kp - n, 0, qp - n)).view(heads, n_qt, SM90_QUERY_TILE, n_kt, CHUNKS_PER_STEP, SUB_CHUNK)

    q_tiles_bf = q_pad_bf.view(band, heads, n_qt, SM90_QUERY_TILE, dim)
    k_tiles_bf = k_pad_bf.view(band, heads, n_kt, CHUNKS_PER_STEP, SUB_CHUNK, dim)
    v_tiles_bf = v_pad_bf.view(band, heads, n_kt, CHUNKS_PER_STEP, SUB_CHUNK, dim)
    v_tiles_f16 = v_pad_f16.view(band, heads, n_kt, CHUNKS_PER_STEP, SUB_CHUNK, dim)
    v_tiles_f8 = v_f8_pad.float().view(band, heads, n_kt, CHUNKS_PER_STEP, SUB_CHUNK, dim)
    vm_tiles_f8 = vm_f8_pad.float().view(band, heads, n_kt, CHUNKS_PER_STEP, SUB_CHUNK, dim)

    # Precompute FP8 E4M3FN Q and K representations
    h32 = hadamard_matrix(dim, dev, torch.float32)
    q_raw_tok_f8, s_q_raw_tok = _quant_e4m3_per_token(q_pad_bf)
    k_raw_tok_f8, s_k_raw_tok = _quant_e4m3_per_token(torch.where(km_3d, k_pad_bf, 0.0))

    # Weight-foldable static per-head channel scaling + K-mean + 32x32 Hadamard rotation
    k_mean = torch.where(km_4d, kh.float(), 0.0).sum(dim=2, keepdim=True) / k_cnt
    k_centered_unpad = torch.where(km_4d, kh.float() - k_mean, 0.0)
    rms_q = torch.sqrt(qh.float().pow(2).mean(dim=(0, 2), keepdim=True) + 1e-8)
    total_k_cnt = km_4d.sum(dim=(0, 2), keepdim=True).clamp(min=1.0)
    rms_k = torch.sqrt(k_centered_unpad.pow(2).sum(dim=(0, 2), keepdim=True) / total_k_cnt + 1e-8)
    d_bal = torch.sqrt(rms_k / rms_q).clamp(0.25, 4.0)

    q_rot = torch.matmul(q_pad_bf * d_bal, h32)
    k_centered_pad = torch.where(km_3d, k_pad_bf - k_mean, 0.0)
    k_rot = torch.matmul(k_centered_pad / d_bal, h32)

    q_had_b64_f8, s_q_had_b64 = _quant_e4m3_block64(q_rot)  # s: [B, H, qp//64, 1, 1]
    k_had_b64_f8, s_k_had_b64 = _quant_e4m3_block64(k_rot)  # s: [B, H, kp//64, 1, 1]
    q_had_tok_f8, s_q_had_tok = _quant_e4m3_per_token(q_rot)
    k_had_tok_f8, s_k_had_tok = _quant_e4m3_per_token(k_rot)

    even_mask = (torch.arange(SUB_CHUNK, device=dev) % 2) == 0

    def _p_hyb50(z):
        p_ex = _exact_exp2_bf16(z).float()
        p_sc = exp2_schraudolph_bf16(z, c=5.5).float()
        return torch.where(even_mask, p_ex, p_sc).to(torch.bfloat16)

    def _p_fp16_exact(z):
        p = torch.exp2(z)
        return torch.where(p < FTZ_THRESHOLD, torch.zeros_like(p), p).to(torch.float16)

    grp_a_defs = [
        ("bf16_exact_ctrl", _exact_exp2_bf16, "exact", "v_bf"),
        ("schraudolph_bf16_c45", lambda z: exp2_schraudolph_bf16(z, c=4.5), "schr45", "v_bf"),
        ("schraudolph_bf16_c55", lambda z: exp2_schraudolph_bf16(z, c=5.5), "schr55", "v_bf"),
        ("schraudolph_bf16_c65", lambda z: exp2_schraudolph_bf16(z, c=6.5), "schr65", "v_bf"),
        ("schraudolph_bf16_hyb50", _p_hyb50, "exact", "v_bf"),
        ("quad_bf16_a330", lambda z: exp2_quad_bf16(z, a=0.330), "quad330", "v_bf"),
        ("fp8_pv_shift256_exact", _exact_exp2_e4m3_shift256, "exact", "v_f8"),
        ("fp8_pv_shift256_hfma2", lambda z: exp2_hfma2_e4m3_shift256(z, c=0.35), "hfma2", "v_f8"),
        ("fp8_pv_shift256_exact_vmean", _exact_exp2_e4m3_shift256, "exact", "vm_f8"),
    ]
    grp_b_defs = [
        ("fp16_qk_acc_exact", _p_fp16_exact, "exact", "v_f16"),
        ("fp16_qk_acc_schr55", lambda z: exp2_schraudolph_bf16(z, c=5.5).to(torch.float16), "schr55", "v_f16"),
        ("fp16_qk_acc_quad330", lambda z: exp2_quad_bf16(z, a=0.330).to(torch.float16), "quad330", "v_f16"),
    ]
    grp_c1_defs = [
        ("fp8_qk_raw_tok", _exact_exp2_bf16, "exact", "v_bf"),
    ]
    grp_c2_defs = [
        ("fp8_qk_had_kmean_blk64", _exact_exp2_bf16, "exact", "v_bf"),
        ("fp8_all_had_blk64_shift256_exact", _exact_exp2_e4m3_shift256, "exact", "v_f8"),
        ("fp8_all_had_blk64_shift256_hfma2", lambda z: exp2_hfma2_e4m3_shift256(z, c=0.35), "hfma2", "v_f8"),
    ]
    grp_c3_defs = [
        ("fp8_qk_had_kmean_tok", _exact_exp2_bf16, "exact", "v_bf"),
        ("fp8_all_had_tok_shift256_exact", _exact_exp2_e4m3_shift256, "exact", "v_f8"),
        ("fp8_all_had_tok_shift256_hfma2", lambda z: exp2_hfma2_e4m3_shift256(z, c=0.35), "hfma2", "v_f8"),
    ]

    all_names = [d[0] for g in (grp_a_defs, grp_b_defs, grp_c1_defs, grp_c2_defs, grp_c3_defs) for d in g]
    outputs = {name: torch.empty((band, heads, n, dim), dtype=torch.bfloat16, device=dev) for name in all_names}
    km_sub = km_pad.view(band, n_kt, CHUNKS_PER_STEP, SUB_CHUNK)
    q_has_valid = (torch.arange(qp, device=dev) < n).view(n_qt, SM90_QUERY_TILE)

    max_qk_b_fp16 = 0.0
    fp16_all_fin = True

    for r0 in range(0, band, chunk_r):
        r1 = min(band, r0 + chunk_r)
        br = r1 - r0
        shape_o = (br, heads, n_qt, SM90_QUERY_TILE, dim)
        shape_l = (br, heads, n_qt, SM90_QUERY_TILE)
        acc_o = {name: torch.zeros(shape_o, dtype=torch.float32, device=dev) for name in all_names}
        acc_l = {name: torch.zeros(shape_l, dtype=torch.float32, device=dev) for name in all_names}
        m_a = torch.full(shape_l, float("-inf"), dtype=torch.float32, device=dev)
        m_b = torch.full(shape_l, float("-inf"), dtype=torch.float32, device=dev)
        m_c1 = torch.full(shape_l, float("-inf"), dtype=torch.float32, device=dev)
        m_c2 = torch.full(shape_l, float("-inf"), dtype=torch.float32, device=dev)
        m_c3 = torch.full(shape_l, float("-inf"), dtype=torch.float32, device=dev)

        qt_bf = q_tiles_bf[r0:r1]
        qt_f16 = qt_bf.to(torch.float16).float()
        qt_raw_tok = q_raw_tok_f8[r0:r1].float().view(br, heads, n_qt, SM90_QUERY_TILE, dim)
        sq_raw_tok = s_q_raw_tok[r0:r1].view(br, heads, n_qt, SM90_QUERY_TILE, 1)

        qt_had_b64 = q_had_b64_f8[r0:r1].float().view(br, heads, n_qt, SM90_QUERY_TILE, dim)
        sq_had_b64 = s_q_had_b64[r0:r1].view(br, heads, n_qt, 2, 1, 1).expand(br, heads, n_qt, 2, 64, 1).reshape(
            br, heads, n_qt, SM90_QUERY_TILE, 1
        )
        qt_had_tok = q_had_tok_f8[r0:r1].float().view(br, heads, n_qt, SM90_QUERY_TILE, dim)
        sq_had_tok = s_q_had_tok[r0:r1].view(br, heads, n_qt, SM90_QUERY_TILE, 1)

        for kt in range(n_kt):
            for c in range(CHUNKS_PER_STEP):
                kmc = km_sub[r0:r1, kt, c]  # [br, 32]
                km_mask = kmc[:, None, None, None, :]
                bc_bf = b_pad_bf[:, :, :, kt, c, :]
                bc_f16 = b_pad_f16[:, :, :, kt, c, :]

                vc_tensors = {
                    "v_bf": v_tiles_bf[r0:r1, :, kt, c][:, :, None, :, :],
                    "v_f16": v_tiles_f16[r0:r1, :, kt, c][:, :, None, :, :],
                    "v_f8": v_tiles_f8[r0:r1, :, kt, c][:, :, None, :, :],
                    "vm_f8": vm_tiles_f8[r0:r1, :, kt, c][:, :, None, :, :],
                }

                # Group A: BF16 QK
                kc_bf = k_tiles_bf[r0:r1, :, kt, c][:, :, None, :, :]
                qk_a = torch.matmul(qt_bf, kc_bf.transpose(-1, -2)) + bc_bf[None]
                sc_a = torch.where(km_mask, qk_a * scale_log2, float("-inf"))
                m_a = _step_variants(acc_o, acc_l, sc_a, m_a, grp_a_defs, vc_tensors)

                # Group B: FP16 QK accumulator (HGMMA.F16.F16.F16: k=16 + k=16 in fp16)
                kc_f16 = kc_bf.to(torch.float16).float()
                acc0_f16 = (
                    torch.matmul(qt_f16[..., :16], kc_f16[..., :16].transpose(-1, -2)) + bc_f16[None]
                ).to(torch.float16)
                acc1_f16 = (
                    torch.matmul(qt_f16[..., 16:], kc_f16[..., 16:].transpose(-1, -2)) + acc0_f16.float()
                ).to(torch.float16)
                valid_pos = q_has_valid[None, None, :, :, None] & km_mask
                fin_step = bool(torch.isfinite(torch.where(valid_pos, acc1_f16.float(), 0.0)).all().item())
                fp16_all_fin = fp16_all_fin and fin_step
                step_max = float(torch.where(valid_pos, acc1_f16.float().abs(), 0.0).amax().item())
                max_qk_b_fp16 = max(max_qk_b_fp16, step_max)
                sc_b = torch.where(km_mask, acc1_f16.float() * scale_log2, float("-inf"))
                m_b = _step_variants(acc_o, acc_l, sc_b, m_b, grp_b_defs, vc_tensors)

                # Group C1: Raw per-token FP8 QK
                k0_idx = kt * SM90_KEY_TILE + c * SUB_CHUNK
                k1_idx = k0_idx + SUB_CHUNK
                kc_raw_tok = k_raw_tok_f8[r0:r1, :, k0_idx:k1_idx].float()[:, :, None, :, :]
                sk_raw_tok = s_k_raw_tok[r0:r1, :, k0_idx:k1_idx][:, :, None, :, :]
                qk_c1 = torch.matmul(qt_raw_tok, kc_raw_tok.transpose(-1, -2)) * (sq_raw_tok * sk_raw_tok.transpose(-1, -2))
                sc_c1 = torch.where(km_mask, (qk_c1 + bc_bf[None]) * scale_log2, float("-inf"))
                m_c1 = _step_variants(acc_o, acc_l, sc_c1, m_c1, grp_c1_defs, vc_tensors)

                # Group C2: Weight-folded Hadamard + K-mean + blk64 FP8 QK
                blk64_idx = 2 * kt + (c // 2)
                kc_had_b64 = k_had_b64_f8[r0:r1, :, k0_idx:k1_idx].float()[:, :, None, :, :]
                sk_had_b64 = s_k_had_b64[r0:r1, :, blk64_idx : blk64_idx + 1, :, :].view(br, heads, 1, 1, 1)
                qk_c2 = torch.matmul(qt_had_b64, kc_had_b64.transpose(-1, -2)) * (sq_had_b64 * sk_had_b64)
                sc_c2 = torch.where(km_mask, (qk_c2 + bc_bf[None]) * scale_log2, float("-inf"))
                m_c2 = _step_variants(acc_o, acc_l, sc_c2, m_c2, grp_c2_defs, vc_tensors)

                # Group C3: Weight-folded Hadamard + K-mean + per-token FP8 QK
                kc_had_tok = k_had_tok_f8[r0:r1, :, k0_idx:k1_idx].float()[:, :, None, :, :]
                sk_had_tok = s_k_had_tok[r0:r1, :, k0_idx:k1_idx][:, :, None, :, :]
                qk_c3 = torch.matmul(qt_had_tok, kc_had_tok.transpose(-1, -2)) * (sq_had_tok * sk_had_tok.transpose(-1, -2))
                sc_c3 = torch.where(km_mask, (qk_c3 + bc_bf[None]) * scale_log2, float("-inf"))
                m_c3 = _step_variants(acc_o, acc_l, sc_c3, m_c3, grp_c3_defs, vc_tensors)

        # Finalize all variants in this band slice
        sv = s_v_ch[r0:r1][:, :, None, :, :]
        svm = s_vm_ch[r0:r1][:, :, None, :, :]
        vm = v_mean_ch[r0:r1][:, :, None, :, :]
        for name, _, _, v_key in grp_a_defs + grp_b_defs + grp_c1_defs + grp_c2_defs + grp_c3_defs:
            if v_key == "v_f8":
                outputs[name][r0:r1] = _finalize(acc_o[name], acc_l[name], n, post_scale=sv)
            elif v_key == "vm_f8":
                outputs[name][r0:r1] = _finalize(acc_o[name], acc_l[name], n, post_scale=svm, post_bias=vm)
            else:
                outputs[name][r0:r1] = _finalize(acc_o[name], acc_l[name], n)

    telemetry["max_abs_qk_plus_bias_fp16"] = round(max_qk_b_fp16, 4)
    telemetry["fp16_qk_all_finite"] = fp16_all_fin
    return outputs, telemetry


def _accuracy_metrics(
    got: torch.Tensor,
    ref_out: torch.Tensor,
    valid_q: torch.Tensor,
    kept_stat: dict,
    null_qk: list[dict],
    null_bias: list[dict],
    null_v: list[dict],
) -> dict:
    errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2), ref_out.transpose(1, 2).flatten(-2), valid_q)
    st = summary(errs.cpu())
    qk_med = statistics.mean(nl["median"] for nl in null_qk)
    qk_wst = statistics.mean(nl["worst"] for nl in null_qk)
    b_med = statistics.mean(nl["median"] for nl in null_bias)
    b_p999 = statistics.mean(nl["p999"] for nl in null_bias)
    v_med = statistics.mean(nl["median"] for nl in null_v)
    v_wst = statistics.mean(nl["worst"] for nl in null_v)

    med_r = st["median"] / max(qk_med, 1e-12)
    wst_r = st["worst"] / max(qk_wst, 1e-12)
    b_med_r = st["median"] / max(b_med, 1e-12)
    b_p999_r = st["p999"] / max(b_p999, 1e-12)
    v_med_r = st["median"] / max(v_med, 1e-12)
    v_wst_r = st["worst"] / max(v_wst, 1e-12)
    return {
        "median": round(st["median"], 6),
        "p999": round(st["p999"], 6),
        "worst": round(st["worst"], 6),
        "vs_kept_med": round(st["median"] / max(kept_stat["median"], 1e-12), 3),
        "vs_kept_p999": round(st["p999"] / max(kept_stat["p999"], 1e-12), 3),
        "ruleB_median_ratio": round(b_med_r, 3),
        "ruleB_p999_ratio": round(b_p999_r, 3),
        "pass_ruleB": bool(b_med_r <= RULE_B_BAR and b_p999_r <= RULE_B_BAR),
        "rule7_median_ratio": round(med_r, 3),
        "rule7_worst_ratio": round(wst_r, 3),
        "rule7_v_median_ratio": round(v_med_r, 3),
        "rule7_v_worst_ratio": round(v_wst_r, 3),
        "pass_rule7": bool(med_r <= RULE_7_BAR and wst_r <= RULE_7_BAR and v_med_r <= RULE_7_BAR and v_wst_r <= RULE_7_BAR),
    }


def _time_fn(fn, *, warmups: int = 2, repeats: int = 5) -> dict:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        samples.append(e0.elapsed_time(e1))
    return {
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
    }


@torch.no_grad()
def profile_complete_op_stages(
    act_orig: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    transpose: bool,
    band_rows: int = 128,
) -> dict:
    """Measure every complete-operation stage and projection optimization baseline on H100."""
    from src.kernels import triattn_sm90 as sm90
    from src.kernels import triattn_sm90_mp as sm90_mp

    n = act_orig.shape[0]
    c_in = act_orig.shape[-1]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads
    scale = dim**-0.5
    dtype = act_orig.dtype
    dev = act_orig.device

    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
    w_bias = w.pair_bias.to(dtype).contiguous()
    w_qkvg_bias = torch.cat([w_bias, w_qkvg], dim=1).contiguous()  # [128, 516]
    w_out = w.output.to(dtype).contiguous()
    ln_g = w.norm_scale.to(dtype).contiguous()
    ln_b = w.norm_offset.to(dtype).contiguous()
    key_mask = pair_mask.transpose(0, 1).to(torch.bool).contiguous()
    work = act_orig.clone()
    bias = torch.empty((heads, n, n), device=dev, dtype=dtype)

    # 1. bias_rows_triton
    bias_rows_t = _time_fn(
        lambda: layer_norm_linear(
            work, w.norm_scale, w.norm_offset, w_bias, out=bias.permute(1, 2, 0),
            fast_variance=True, backend="triton",
        )
    )

    # 2. stage_bias_bf16
    staged_ref: list[dict] = []

    def _run_stage():
        staged_ref.clear()
        staged_ref.append(sm90_mp.stage_call_mp(bias, scale, key_mask, bias_mode="bf16", key_chunk=32, backend="triton"))

    stage_t = _time_fn(_run_stage)
    call = staged_ref[0]
    all_bits = sm90.row_flags(key_mask)

    # 3. qkvg_triton across all bands
    def _run_qkvg_triton():
        for r0 in range(0, n, band_rows):
            band = min(band_rows, n - r0)
            rows = work[:, r0 : r0 + band] if transpose else work[r0 : r0 + band]
            proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend="triton")
            del proj

    qkvg_triton_t = _time_fn(_run_qkvg_triton)

    # 4. gated_o_triton across all bands
    tail_band = n - ((n - 1) // band_rows) * band_rows
    full_shape = (n, band_rows, hd) if transpose else (band_rows, n, hd)
    tail_shape = (n, tail_band, hd) if transpose else (tail_band, n, hd)
    band_out_full = torch.randn(full_shape, device=dev, dtype=dtype) * 0.1
    band_gate_full = torch.randn(full_shape, device=dev, dtype=dtype) * 0.1
    band_out_tail = band_out_full if tail_band == band_rows else torch.randn(tail_shape, device=dev, dtype=dtype) * 0.1
    band_gate_tail = band_gate_full if tail_band == band_rows else torch.randn(tail_shape, device=dev, dtype=dtype) * 0.1

    def _run_gated_o():
        for r0 in range(0, n, band_rows):
            band = min(band_rows, n - r0)
            rows = work[:, r0 : r0 + band] if transpose else work[r0 : r0 + band]
            is_full = (band == band_rows)
            b_o = band_out_full if is_full else band_out_tail
            b_g = band_gate_full if is_full else band_gate_tail
            gated_projection(b_o, b_g, w_out, residual=rows, out=rows, backend="triton")

    gated_o_t = _time_fn(_run_gated_o)

    # 5. Pure attention kernel (spec-dblp-ip) across all bands
    cfg = sm90_mp.SM90_MP_PRESETS["bf16qk-b16step-k32-smma-q2b2-spec-dblp-ip"]
    qh_b = torch.randn((band_rows, heads, n, dim), device=dev, dtype=dtype)
    kh_b = torch.randn((band_rows, heads, n, dim), device=dev, dtype=dtype)
    vh_b = torch.randn((band_rows, heads, n, dim), device=dev, dtype=dtype)
    oh_b = torch.empty((band_rows, heads, n, dim), device=dev, dtype=dtype)
    statuses: list[torch.Tensor] = []

    def _run_attn_only():
        statuses.clear()
        for r0 in range(0, n, band_rows):
            band = min(band_rows, n - r0)
            bits = all_bits[r0 : r0 + band]
            res = sm90_mp.band_attention_mp(
                qh_b[:band], kh_b[:band], vh_b[:band], call["staged"], bits,
                call["key_in_bits"], call["key_val_bits"], oh_b[:band],
                scale=scale, key_chunk=cfg["key_chunk"], bias_mode=cfg["bias_mode"],
                q_in_registers=cfg["q_in_registers"], b_stages=cfg["b_stages"],
                q_stages=cfg["q_stages"], p_split=cfg["p_split"], row_group=cfg["row_group"],
                use_sum_mma=cfg["use_sum_mma"], fused_vote=cfg["fused_vote"], dbl_p=cfg["dbl_p"],
                raw_max=cfg["raw_max"], poly_div=cfg["poly_div"], fast_wait=cfg["fast_wait"],
                spec_max=cfg["spec_max"], spec_pp=cfg["spec_pp"], spec_df=cfg["spec_df"],
                inplace_acc=cfg["inplace_acc"], vote_before_wait=cfg["vote_before_wait"],
                order=cfg["order"],
            )
            statuses.append(res["status"])

    attn_only_t = _time_fn(_run_attn_only)
    attn_bad = sum(int(s.item()) for s in statuses)

    # 6. Shared-LN + single cuBLAS matmul [128 -> 516] prototype (replaces BOTH bias_rows_triton AND qkvg_triton)
    bias_out_perm = bias.permute(1, 2, 0)

    def _run_shared_ln_cublas():
        for r0 in range(0, n, band_rows):
            band = min(band_rows, n - r0)
            rows = work[:, r0 : r0 + band] if transpose else work[r0 : r0 + band]
            xn = F.layer_norm(rows, (c_in,), ln_g, ln_b, eps=1e-5)
            merged = torch.matmul(xn, w_qkvg_bias)  # [..., 516]
            b_slice = merged[..., :heads]
            if transpose:
                bias_out_perm[:, r0 : r0 + band].copy_(b_slice)
            else:
                bias_out_perm[r0 : r0 + band].copy_(b_slice)
            del xn, merged, b_slice

    shared_ln_t = _time_fn(_run_shared_ln_cublas)

    # 7. FP8 torch._scaled_mm projection prototype for QKVG [128 -> 512]
    w_qkvg_t_f = w_qkvg.t().contiguous().float()  # [512, 128] row-major
    s_w_val = float(w_qkvg_t_f.abs().amax().item() / _FP8_E4M3_MAX)
    s_w_qkvg = torch.tensor(max(s_w_val, 1e-12), dtype=torch.float32, device=dev)
    w_qkvg_f8_t = (w_qkvg_t_f / s_w_qkvg).to(torch.float8_e4m3fn).t()  # [128, 512] col-major (stride=(1, 128))
    del w_qkvg_t_f
    fp8_mm_t: dict | None = None
    try:
        def _run_fp8_scaled_mm():
            for r0 in range(0, n, band_rows):
                band = min(band_rows, n - r0)
                rows = work[:, r0 : r0 + band] if transpose else work[r0 : r0 + band]
                xn = F.layer_norm(rows, (c_in,), ln_g, ln_b, eps=1e-5).reshape(-1, c_in)
                m_cur = xn.shape[0]
                pad_m = (-m_cur) % 16
                if pad_m:
                    xn = F.pad(xn, (0, 0, 0, pad_m))
                s_x = (xn.abs().amax() / _FP8_E4M3_MAX).to(torch.float32).clamp(min=1e-12)
                x_f8 = (xn.float() / s_x).to(torch.float8_e4m3fn)
                out_mm = torch._scaled_mm(x_f8, w_qkvg_f8_t, scale_a=s_x, scale_b=s_w_qkvg, out_dtype=dtype)
                del xn, x_f8, out_mm

        fp8_mm_t = _time_fn(_run_fp8_scaled_mm)
    except Exception as exc:
        fp8_mm_t = {"error": f"{type(exc).__name__}: {exc}"}

    # 8. Whole complete-op baseline timing (spec-dblp-ip via LowPrecOpAdapter)
    from benchmarks.kernels.triattn_int8_bench import VARIANTS, LowPrecOpAdapter

    adapter = LowPrecOpAdapter(VARIANTS["bf16qk-b16step-k32-smma-q2b2-spec-dblp-ip"])

    def _run_full_op():
        work.copy_(act_orig)
        adapter.run_operation(work, pair_mask, w, transpose=transpose, record_breakdown=False)
        adapter.check_status()

    full_op_t = _time_fn(_run_full_op)

    sum_parts = round(
        bias_rows_t["median_ms"] + stage_t["median_ms"] + qkvg_triton_t["median_ms"]
        + gated_o_t["median_ms"] + attn_only_t["median_ms"],
        3,
    )
    proj_ms = round(bias_rows_t["median_ms"] + qkvg_triton_t["median_ms"] + gated_o_t["median_ms"], 3)
    proj_pct = round(proj_ms / max(full_op_t["median_ms"], 1e-6) * 100.0, 2)
    return {
        "n": n,
        "tail_band_rows": tail_band,
        "attn_status_bad": attn_bad,
        "bias_rows_triton": bias_rows_t,
        "stage_bias_bf16": stage_t,
        "qkvg_triton": qkvg_triton_t,
        "gated_o_triton": gated_o_t,
        "attn_only_spec_dblp_ip": attn_only_t,
        "shared_ln_cublas_516": shared_ln_t,
        "qkvg_fp8_scaled_mm": fp8_mm_t,
        "full_op_spec_dblp_ip": full_op_t,
        "sum_parts_ms": sum_parts,
        "proj_only_ms": proj_ms,
        "proj_share_of_full_pct": proj_pct,
        "shared_ln_vs_bias_plus_qkvg_ratio": round(
            (bias_rows_t["median_ms"] + qkvg_triton_t["median_ms"]) / max(shared_ln_t["median_ms"], 1e-6), 3
        ),
    }


@torch.no_grad()
def run_probe(
    out_dir: Path,
    targets: list[str],
    nodes: list[str],
    *,
    cache_dir: Path | None = None,
    sample_rows: int = 32,
) -> dict:
    """Run all 4 breakthrough tracks across cached real AF3 layer-36 captures."""
    from benchmarks.kernels.triattn_int8_bench import (
        _REAL_SUMS_MAP,
        _gpu_info,
        _load_or_capture_real,
        _real_accuracy_gpu,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(os.environ["STREAMFOLD_AF3_WEIGHTS"])
    report: dict = {"gpu": _gpu_info(), "sample_rows": sample_rows, "cells": []}

    for target in targets:
        for node in nodes:
            t0 = time.perf_counter()
            sums_path, pin_sha = _REAL_SUMS_MAP.get(target, (None, None))
            cap_rec, act_orig, pair_mask, w = _load_or_capture_real(
                target, node, weights=weights, natural=True, sums_path=sums_path, pin_sha=pin_sha,
                cache_dir=cache_dir,
            )
            transpose = (node == "ending")
            n = act_orig.shape[0]
            heads = w.num_heads
            hd = w.q.shape[1]
            dim = hd // heads
            scale = dim**-0.5
            dtype = act_orig.dtype
            w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
            key_mask = pair_mask.transpose(0, 1).to(torch.bool)
            seq_valid = key_mask.any(dim=0)
            row_valid = key_mask.any(dim=1)
            valid_row_idx = torch.nonzero(row_valid, as_tuple=False).squeeze(-1)
            step = max(1, len(valid_row_idx) // sample_rows)
            chosen = valid_row_idx[::step][:sample_rows]
            band = len(chosen)

            bias = torch.empty((heads, n, n), device=act_orig.device, dtype=dtype)
            layer_norm_linear(
                act_orig, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
                fast_variance=True, backend="triton",
            )
            rows = act_orig[:, chosen] if transpose else act_orig[chosen]
            proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend="triton")
            q, k, v, _ = proj.split(hd, dim=-1)

            def by_head(t):
                t = t.unflatten(-1, (heads, dim))
                return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

            qh, kh, vh = by_head(q), by_head(k), by_head(v)
            km_b = key_mask[chosen]
            valid_q = seq_valid[None].expand(band, n)

            acc_cache_path = (cache_dir / f"{target}_{node}_nat1_acc{sample_rows}.pt") if cache_dir is not None else None
            acc = _real_accuracy_gpu(
                act_orig, pair_mask, w, transpose=transpose, variants=[], sample_rows=sample_rows,
                acc_cache_path=acc_cache_path, batch_sha=cap_rec.get("batch_sha256"),
            )
            ab = torch.load(acc_cache_path, map_location="cpu", weights_only=False)
            ref_out = ab["ref_out"].to(device=act_orig.device, dtype=torch.float32)
            kept_stat = acc["kept_bf16"]
            null_qk, null_bias, null_v = ab["null_qk"], ab["null_bias"], ab["null_v"]

            outs, telemetry = eval_breakthrough_variants(qh, kh, vh, bias, km_b, scale=scale)
            acc_map: dict[str, dict] = {}
            for vname, v_out in outs.items():
                acc_map[vname] = _accuracy_metrics(v_out, ref_out, valid_q, kept_stat, null_qk, null_bias, null_v)

            del outs, bias, proj, q, k, v, qh, kh, vh, ref_out, ab
            torch.cuda.empty_cache()

            stage_timing = profile_complete_op_stages(act_orig, pair_mask, w, transpose=transpose)
            elapsed_s = round(time.perf_counter() - t0, 2)

            cell_rec = {
                "target": target,
                "node": node,
                "n": n,
                "elapsed_s": elapsed_s,
                "telemetry": telemetry,
                "accuracy": acc_map,
                "stage_timing": stage_timing,
            }
            report["cells"].append(cell_rec)

            print(f"\n=== {target}/{node} (n={n}, {elapsed_s:.2f}s) | max_qk+b_fp16={telemetry['max_abs_qk_plus_bias_fp16']} ===")
            for vname, m in acc_map.items():
                print(
                    f"  {vname:34s}: B={m['ruleB_median_ratio']:5.3f}/{m['ruleB_p999_ratio']:6.3f}x({str(m['pass_ruleB']):5s}) | "
                    f"7qk={m['rule7_median_ratio']:5.3f}/{m['rule7_worst_ratio']:6.3f}x | "
                    f"7v={m['rule7_v_median_ratio']:5.3f}/{m['rule7_v_worst_ratio']:6.3f}x({m['pass_rule7']})"
                )
            st = stage_timing
            print(
                f"  [stage ms] full={st['full_op_spec_dblp_ip']['median_ms']:.2f} | "
                f"bias_ln={st['bias_rows_triton']['median_ms']:.2f} + stage={st['stage_bias_bf16']['median_ms']:.2f} + "
                f"qkvg={st['qkvg_triton']['median_ms']:.2f} + gated={st['gated_o_triton']['median_ms']:.2f} + "
                f"attn={st['attn_only_spec_dblp_ip']['median_ms']:.2f} (proj={st['proj_share_of_full_pct']}%) | "
                f"sharedLN+cuBLAS={st['shared_ln_cublas_516']['median_ms']:.2f} ({st['shared_ln_vs_bias_plus_qkvg_ratio']:.2f}x) | "
                f"fp8_mm={st['qkvg_fp8_scaled_mm']}"
            )
            del act_orig, pair_mask, w
            torch.cuda.empty_cache()

    # 6-cell summary
    vnames = list(report["cells"][0]["accuracy"].keys())
    summary_6 = {"variants": {}, "stage_timing_mean_proj_pct": round(
        statistics.mean(c["stage_timing"]["proj_share_of_full_pct"] for c in report["cells"]), 2
    )}
    for vn in vnames:
        rows = [c["accuracy"][vn] for c in report["cells"]]
        summary_6["variants"][vn] = {
            "pass_ruleB_count": sum(1 for r in rows if r["pass_ruleB"]),
            "pass_rule7_count": sum(1 for r in rows if r["pass_rule7"]),
            "pass_both_count": sum(1 for r in rows if r["pass_ruleB"] and r["pass_rule7"]),
            "max_ruleB_p999": max(r["ruleB_p999_ratio"] for r in rows),
            "max_rule7_qk_worst": max(r["rule7_worst_ratio"] for r in rows),
            "max_rule7_v_worst": max(r["rule7_v_worst_ratio"] for r in rows),
            "max_vs_kept_med": max(r["vs_kept_med"] for r in rows),
            "total_cells": len(rows),
        }
    report["summary_6cell"] = summary_6
    (out_dir / "breakthrough_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== 6-CELL BREAKTHROUGH SUMMARY ===")
    for vn, s in summary_6["variants"].items():
        print(
            f"  {vn:34s}: B={s['pass_ruleB_count']}/6 (max={s['max_ruleB_p999']:6.3f}x) | "
            f"7={s['pass_rule7_count']}/6 (max_qk={s['max_rule7_qk_worst']:6.3f}x, max_v={s['max_rule7_v_worst']:6.3f}x) | "
            f"both={s['pass_both_count']}/6"
        )
    print("  mean_proj_share_pct:", summary_6["stage_timing_mean_proj_pct"])
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--targets", default="L1,9RVY,9GK2")
    p.add_argument("--nodes", default="starting,ending")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--sample-rows", type=int, default=32)
    args = p.parse_args()
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    run_probe(args.out, targets, nodes, cache_dir=args.cache_dir, sample_rows=args.sample_rows)


if __name__ == "__main__":
    main()
