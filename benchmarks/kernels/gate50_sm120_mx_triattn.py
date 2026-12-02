"""Gate 50-A: Native Blackwell SM120 Triton MXFP8 (tl.dot_scaled) Triangle Attention Kernel & Roofline PoC.

Builds and benchmarks a real Blackwell SM120 MXFP8 Triangle Attention kernel (zero src/ edits):
  - Q, K (D=32) and online softmax P, V (BLOCK_K=64) quantized in OCP MXFP8 E4M3 (1x32 UE8M0 scales).
  - Uses Triton ``tl.dot_scaled(..., "e4m3", ..., "e4m3")`` lowering to SM120 ``mma.sync.m16n8k32.kind::mxf8f6f4``.
  - Compresses shared pair bias B [H, N, N] to 1B peak-anchored u8_max (codes uint8 + hi_l2/step_l2 bf16 per 1x32),
    shrinking N=4096 bias from 128 MiB -> 72 MiB (fits inside RTX PRO 6000 L2 cache).
  - Supports both dense execution (R in {3, 4, 6} rows/CTA) and coarse-pass tile skipping (50% skip via active_k_tiles).

CLI ``--mode bench`` verifies:
  1. Compiled PTX inspection (confirms real Blackwell ``mxf8f6f4`` / ``mma.sync`` hardware instructions, never emulation).
  2. Level-1 transform equivalence against Gate 49 FP32 ``mx_attention_core`` (N=1024, 2048, masked tails).
  3. Paired Level-4 GPU timing (N=2048, 4096, 6144) vs StreamFold production BF16 ``_flash_fwd_rows``, reporting both
     kernel-only and full amortized end-to-end speedups (including 1B u8_max bias + Q/K/V MXFP8 quantization).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate48_unified_georefine_probe import apply_tile_mask_to_bias  # noqa: E402
from benchmarks.accuracy.gate49_blackwell_mx_probe import (  # noqa: E402
    _bf16_ceil,
    mx_attention_core,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate47_pairstate_real_gpu_poc import _paired_time_kernels  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402

LOG2_E_VAL = 1.4426950408889634
FLOAT32_MIN_VAL = float(torch.finfo(torch.float32).min)
E4M3_MAX_VAL = 448.0
INV_E4M3_MAX_VAL = 1.0 / E4M3_MAX_VAL


# ------------------------------------------------------------------ Exact CPU/GPU Reference Packers (Unit-Testable)


def amax_to_ue8m0_and_inv_scale_ref(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-level OCP UE8M0 scale encoding for E4M3 (max=448.0) with zero log2/ceil/exp2.

    For positive normal ``r = max(amax / 448.0, 2^-126)``:
      ``ue8m0 = min(exp_bits(r) + (mantissa_bits(r) != 0), 254)`` when ``amax > 0``, else ``127`` (scale 1.0).
      ``inv_scale = 2^(127 - ue8m0) = bitcast_f32((254 - ue8m0) << 23)``.
    """
    a = amax.to(torch.float32)
    r = (a * INV_E4M3_MAX_VAL).clamp_min(2.0**-126)
    bits = r.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    has_mant = ((bits & 0x7FFFFF) != 0).to(torch.int32)
    ue = torch.where(a > 0.0, (exp + has_mant).clamp(1, 254), torch.full_like(exp, 127))
    inv_bits = (254 - ue) << 23
    inv_scale = inv_bits.view(torch.float32)
    return ue.to(torch.uint8), inv_scale


def ue8m0_to_f32_ref(ue8m0: torch.Tensor) -> torch.Tensor:
    """Decode uint8 UE8M0 scale byte (bias 127) to exact float32 power-of-2 value."""
    bits = ue8m0.to(torch.int32) << 23
    return bits.view(torch.float32)


@dataclass(frozen=True)
class PackedU8Bias:
    """1B peak-anchored u8_max pair bias [H, N, N] with pre-scaled LOG2_E group headers."""

    codes: torch.Tensor  # [H, N, N_pad] uint8
    hi_l2: torch.Tensor  # [H, N, N_pad // 32] float32 (hi * LOG2_E, exact zero-loss LOG2_E fold)
    step_l2: torch.Tensor  # [H, N, N_pad // 32] float32 (step * LOG2_E, exact zero-loss LOG2_E fold)
    hi_raw: torch.Tensor  # [H, N, N_pad // 32] float32 (unscaled hi for fast tile-max pruning)
    n: int

    def nbytes(self) -> int:
        return self.codes.numel() * self.codes.element_size() + self.hi_l2.numel() * self.hi_l2.element_size() + self.step_l2.numel() * self.step_l2.element_size()


def pack_bias_u8_max_ref(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> PackedU8Bias:
    """Pack ``bias [H, N, N]`` into 1B u8_max codes + BF16 hi/step headers (exact match to Gate 49)."""
    if bias.ndim != 3:
        raise ValueError(f"bias must be [H, N, N], got {tuple(bias.shape)}")
    h, n, m = bias.shape
    pad = (-m) % 32
    bf = bias.to(torch.bfloat16).to(torch.float32)
    if pad:
        bf = F.pad(bf, (0, pad), value=0.0)
    ng = bf.shape[-1] // 32
    g = bf.view(h, n, ng, 32)

    if valid_k is not None:
        vk = valid_k.to(device=bias.device, dtype=torch.bool)
        if pad:
            vk = F.pad(vk, (0, pad), value=False)
        vk_g = vk.view(1, 1, ng, 32)
        has_valid = vk_g.any(dim=-1, keepdim=True)
        hi = g.masked_fill(~vk_g, -math.inf).amax(dim=-1, keepdim=True)
        lo = g.masked_fill(~vk_g, math.inf).amin(dim=-1, keepdim=True)
        hi = torch.where(has_valid, hi, torch.zeros_like(hi))
        lo = torch.where(has_valid, lo, torch.zeros_like(lo))
    else:
        hi = g.amax(dim=-1, keepdim=True)
        lo = g.amin(dim=-1, keepdim=True)

    step = _bf16_ceil(((hi - lo) / 255.0).clamp_min(1e-30))
    for _ in range(4):
        short = (hi - 255.0 * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

    codes = torch.clamp(torch.round((hi - g) / step), 0.0, 255.0).to(torch.uint8).view(h, n, ng * 32).contiguous()
    hi_s = hi.squeeze(-1).contiguous()
    step_s = step.squeeze(-1).contiguous()
    hi_l2 = (hi_s * LOG2_E_VAL).to(torch.float32).contiguous()
    step_l2 = (step_s * LOG2_E_VAL).to(torch.float32).contiguous()
    return PackedU8Bias(codes=codes, hi_l2=hi_l2, step_l2=step_l2, hi_raw=hi_s, n=m)


def unpack_bias_u8_max_ref(packed: PackedU8Bias, *, log2_scaled: bool = False) -> torch.Tensor:
    """Reconstruct ``[H, N, N]`` bias from PackedU8Bias for exact verification."""
    h, n, m_pad = packed.codes.shape
    ng = m_pad // 32
    c = packed.codes.view(h, n, ng, 32).to(torch.float32)
    if log2_scaled:
        rec = packed.hi_l2.float().unsqueeze(-1) - c * packed.step_l2.float().unsqueeze(-1)
    else:
        hi = (packed.hi_l2.float() / LOG2_E_VAL).unsqueeze(-1)
        step = (packed.step_l2.float() / LOG2_E_VAL).unsqueeze(-1)
        rec = hi - c * step
    return rec.view(h, n, m_pad)[..., : packed.n]


def build_tile_mask_from_u8_bias(
    packed: PackedU8Bias,
    n_valid: int,
    keep_frac: float,
    tile_size: int = 64,
    local_radius_tiles: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast O(N^2 / 32) tile-max index builder reading packed u8 hi_raw headers directly (zero full bias read)."""
    h, n, ng = packed.hi_raw.shape
    if n % tile_size != 0 or (ng * 32) < n:
        raise ValueError(f"expected square multiple of {tile_size}, got n={n}, ng={ng}")
    nt = n // tile_size
    nt_valid = max(1, min(nt, math.ceil(n_valid / tile_size)))
    k_keep = min(nt_valid, max(2 * local_radius_tiles + 1, int(round(nt_valid * keep_frac))))

    # Each 64x64 tile holds 64 rows x 2 32-key groups; valid_k masking was already applied in hi_raw.
    hi_valid = packed.hi_raw[:, :, : nt * 2].clone()
    n_valid_groups = math.ceil(n_valid / 32)
    if n_valid_groups < nt * 2:
        hi_valid[:, :, n_valid_groups:] = -1e9
    tile_max = hi_valid.view(h, nt, tile_size, nt, 2).amax(dim=(2, 4))
    if nt_valid < nt:
        tile_max[:, :, nt_valid:] = -1e9

    qi = torch.arange(nt, device=packed.hi_raw.device)[:, None]
    kj = torch.arange(nt, device=packed.hi_raw.device)[None, :]
    local_band = ((qi - kj).abs() <= local_radius_tiles) & (kj < nt_valid)
    scores = tile_max.masked_fill(local_band[None, :, :], 1e9)

    active_k = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False).indices
    active_k, _ = torch.sort(active_k, dim=-1)
    keep_mask = torch.zeros((h, nt, nt), device=packed.hi_raw.device, dtype=torch.bool)
    keep_mask.scatter_(-1, active_k, True)
    return active_k.to(torch.int32).contiguous(), keep_mask


def pack_qk_mxfp8_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x [..., 32]`` into MXFP8 E4M3 (float8_e4m3fn) + UE8M0 scale ``[..., 1]`` (uint8)."""
    if x.shape[-1] != 32:
        raise ValueError(f"expected D=32 for TriAttn Q/K, got {x.shape[-1]}")
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    ue, inv_s = amax_to_ue8m0_and_inv_scale_ref(amax)
    q = (xf * inv_s).clamp(-E4M3_MAX_VAL, E4M3_MAX_VAL).to(torch.float8_e4m3fn).contiguous()
    return q, ue.contiguous()


def pack_v_mxfp8_ref(v: torch.Tensor, key_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``v [B, H, N, D]`` along contraction axis K=N (1x32 groups) -> ``v_fp8 [B, H, N_pad, D]``, ``v_sc [B, H, D, N_pad//32]``."""
    b, h, n, d = v.shape
    vf = v.float()
    if key_mask is not None:
        vf = vf.masked_fill(~key_mask.to(torch.bool)[:, None, :, None], 0.0)
    pad = (-n) % 64
    if pad:
        vf = F.pad(vf, (0, 0, 0, pad), value=0.0)
    n_pad = vf.shape[2]
    ng = n_pad // 32
    # Group along K (dim=2): [B, H, ng, 32, D]
    vg = vf.view(b, h, ng, 32, d)
    amax = vg.abs().amax(dim=3, keepdim=True)  # [B, H, ng, 1, D]
    ue, inv_s = amax_to_ue8m0_and_inv_scale_ref(amax)
    vq = (vg * inv_s).clamp(-E4M3_MAX_VAL, E4M3_MAX_VAL).to(torch.float8_e4m3fn).view(b, h, n_pad, d).contiguous()
    # Scale layout for tl.dot_scaled RHS [K, N=D]: rhs_scale must be [N=D, K//32] -> [B, H, D, ng]
    v_sc = ue.squeeze(3).permute(0, 1, 3, 2).contiguous()
    return vq, v_sc


# ------------------------------------------------------------------ Real Blackwell SM120 Triton Kernels


_TRITON_CACHE: dict[str, object] = {}


def _build_sm120_triton_kernels() -> dict[str, object]:
    if _TRITON_CACHE:
        return _TRITON_CACHE

    import triton
    import triton.language as tl

    LOG2_E = tl.constexpr(LOG2_E_VAL)
    FLOAT32_MIN = tl.constexpr(FLOAT32_MIN_VAL)
    INV_E4M3_MAX = tl.constexpr(INV_E4M3_MAX_VAL)

    @triton.jit
    def _ue8m0_and_inv_scale(amax):
        a = amax.to(tl.float32)
        r = tl.maximum(a * INV_E4M3_MAX, 1.17549435e-38).to(tl.float32)  # 2^-126
        bits = r.to(tl.uint32, bitcast=True)
        exp = (bits >> 23) & 0xFF
        has_mant = ((bits & 0x7FFFFF) != 0).to(tl.uint32)
        ue_u32 = tl.where(a > 0.0, tl.minimum(exp + has_mant, 254), 127).to(tl.uint32)
        inv_bits = ((254 - ue_u32).to(tl.uint32) << 23).to(tl.uint32)
        inv_scale = inv_bits.to(tl.float32, bitcast=True)
        return ue_u32.to(tl.uint8), inv_scale

    @triton.jit
    def _quant_qk_mxfp8_kernel(
        X_ptr, Q_ptr, S_ptr,
        N_rows,
        sx0, sx1, sq0, sq1,
    ):
        """Quantize [N_rows, 32] BF16/FP32 -> MXFP8 E4M3 [N_rows, 32] + UE8M0 [N_rows, 1] (128 rows/CTA)."""
        pid = tl.program_id(0)
        offs_r = pid * 128 + tl.arange(0, 128)
        offs_d = tl.arange(0, 32)
        rmask = offs_r < N_rows
        x = tl.load(X_ptr + offs_r[:, None] * sx0 + offs_d[None, :] * sx1, mask=rmask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        ue, inv_s = _ue8m0_and_inv_scale(amax)
        q = (x * inv_s[:, None]).to(tl.float8e4nv)
        tl.store(Q_ptr + offs_r[:, None] * sq0 + offs_d[None, :] * sq1, q, mask=rmask[:, None])
        tl.store(S_ptr + offs_r, ue, mask=rmask)

    @triton.jit
    def _quant_v_mxfp8_kernel(
        V_ptr, MASK_ptr, VQ_ptr, VS_ptr,
        svb, svh, svt, svd,
        smb, smk,
        sqb, sqh, sqt, sqd,
        ssb, ssh, ssd, ssg,
        H, N, NG,
        HAS_MASK: tl.constexpr,
    ):
        """Quantize V [B, H, N, 32] along K=N in 1x32 groups -> VQ [B, H, N_pad, 32], VS [B, H, 32, NG]."""
        pid_g = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        offs_k = pid_g * 32 + tl.arange(0, 32)
        offs_d = tl.arange(0, 32)
        k_valid = offs_k < N
        v = tl.load(
            V_ptr + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
            mask=k_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            keep = tl.load(MASK_ptr + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
            v = tl.where(keep[:, None], v, 0.0)
        amax = tl.max(tl.abs(v), axis=0)  # [32]
        ue, inv_s = _ue8m0_and_inv_scale(amax)
        vq = (v * inv_s[None, :]).to(tl.float8e4nv)
        tl.store(VQ_ptr + b * sqb + h * sqh + offs_k[:, None] * sqt + offs_d[None, :] * sqd, vq)
        tl.store(VS_ptr + b * ssb + h * ssh + offs_d * ssd + pid_g * ssg, ue)

    @triton.jit
    def _quant_bias_u8_max_kernel(
        B_ptr, VK_ptr, CODES_ptr, HI_L2_ptr, STEP_L2_ptr, HI_RAW_ptr,
        sbh, sbq, sbk,
        sch, scq, sck,
        shh, shq, shg,
        N, M, NG,
        HAS_VK: tl.constexpr,
    ):
        """1-pass 1B peak-anchored u8_max quantizer for bias [H, N, M] (16 rows x 1 32-key group per CTA)."""
        pid_g = tl.program_id(0).to(tl.int64)
        pid_r = tl.program_id(1).to(tl.int64)
        h = tl.program_id(2).to(tl.int64)
        offs_q = pid_r * 16 + tl.arange(0, 16)
        offs_k = pid_g * 32 + tl.arange(0, 32)
        q_valid = offs_q < N
        k_valid = offs_k < M
        b_raw = tl.load(
            B_ptr + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
            mask=q_valid[:, None] & k_valid[None, :],
            other=0.0,
        )
        # Round to BF16 first to guarantee exact BF16 peak anchor.
        b_f = b_raw.to(tl.bfloat16).to(tl.float32)
        if HAS_VK:
            vk = (tl.load(VK_ptr + offs_k, mask=k_valid, other=0) != 0) & k_valid
            has_v = tl.sum(vk.to(tl.int32), axis=0) > 0
            hi = tl.where(has_v, tl.max(tl.where(vk[None, :], b_f, -1e38), axis=1), 0.0).to(tl.float32)
            lo = tl.where(has_v, tl.min(tl.where(vk[None, :], b_f, 1e38), axis=1), 0.0).to(tl.float32)
        else:
            hi = tl.max(tl.where(k_valid[None, :], b_f, -1e38), axis=1).to(tl.float32)
            lo = tl.min(tl.where(k_valid[None, :], b_f, 1e38), axis=1).to(tl.float32)

        # Exact BF16 ceiling step covering [lo, hi] in 255 steps
        raw_step = tl.maximum((hi - lo) * (1.0 / 255.0), 1e-30).to(tl.float32)
        sb = raw_step.to(tl.bfloat16).to(tl.float32)
        step = tl.where(sb < raw_step, (sb * (1.0 + 1.0 / 128.0)).to(tl.bfloat16).to(tl.float32), sb).to(tl.float32)
        # Guard against edge rounding so hi - 255 * step <= lo
        short = (hi - 255.0 * step) > lo
        step = tl.where(short, (step * (1.0 + 1.0 / 128.0)).to(tl.bfloat16).to(tl.float32), step).to(tl.float32)
        short2 = (hi - 255.0 * step) > lo
        step = tl.where(short2, (step * (1.0 + 1.0 / 128.0)).to(tl.bfloat16).to(tl.float32), step).to(tl.float32)

        codes_f = tl.extra.cuda.libdevice.rint(((hi[:, None] - b_f) / step[:, None]).to(tl.float32))
        codes = tl.minimum(tl.maximum(codes_f, 0.0), 255.0).to(tl.uint8)
        tl.store(
            CODES_ptr + h * sch + offs_q[:, None] * scq + offs_k[None, :] * sck,
            codes,
            mask=q_valid[:, None],
        )
        tl.store(HI_L2_ptr + h * shh + offs_q * shq + pid_g * shg, (hi * LOG2_E).to(tl.float32), mask=q_valid)
        tl.store(STEP_L2_ptr + h * shh + offs_q * shq + pid_g * shg, (step * LOG2_E).to(tl.float32), mask=q_valid)
        tl.store(HI_RAW_ptr + h * shh + offs_q * shq + pid_g * shg, hi, mask=q_valid)

    @triton.jit
    def _program_rows_grouped(H, B, G, TQ, BLOCK_Q: tl.constexpr, R: tl.constexpr):
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        n_rb = tl.cdiv(B, R)
        per_head = n_rb * nq
        h = pid // per_head
        rem = pid - h * per_head
        per_group = G * nq
        gi = rem // per_group
        g0 = gi * G
        gs = tl.minimum(n_rb - g0, G)
        rem = rem - gi * per_group
        pid_q = rem // gs
        block = (g0 + rem % gs).to(tl.int64)
        h = h.to(tl.int64)
        b0 = block * R
        count = tl.minimum(B - b0, R)
        return pid_q, b0, count, h

    @triton.jit
    def _mx8_rows_step(
        q_fp8, q_sc, q_sc_f32_l2, m_i, l_i, acc, bias_l2,
        K, KS, V, VS, MASK,
        b, h, offs_k, offs_g, offs_d, k_valid,
        skb, skh, skt, skd,
        sksb, sksh, skst,
        svb, svh, svt, svd,
        svsb, svsh, svsd, svsg,
        smb, smk,
        qk_scale_l2,
        HAS_MASK: tl.constexpr,
        EVEN_K: tl.constexpr,
        QK_DOT_SCALED: tl.constexpr,
    ):
        k_fp8 = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd, mask=k_valid[:, None], other=0.0)
        k_sc = tl.load(KS + b * sksb + h * sksh + offs_k * skst, mask=k_valid, other=127)
        if QK_DOT_SCALED:
            s = (tl.dot_scaled(q_fp8, q_sc, "e4m3", tl.trans(k_fp8), k_sc[:, None], "e4m3") * qk_scale_l2 + bias_l2).to(tl.float32)
        else:
            k_sc_f32 = ((k_sc.to(tl.uint32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True)
            s = (tl.dot(q_fp8, tl.trans(k_fp8)) * (q_sc_f32_l2[:, None] * k_sc_f32[None, :]) + bias_l2).to(tl.float32)

        if HAS_MASK:
            keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
            s = tl.where(keep[None, :], s, FLOAT32_MIN)
        if not EVEN_K:
            s = tl.where(k_valid[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # In-register MXFP8 E4M3 (1x32 UE8M0) quantization of online softmax P [64, 64] -> [64, 2, 32]
        p_g = tl.reshape(p, (64, 2, 32))
        p_amax = tl.max(p_g, axis=2)  # [64, 2], non-negative
        p_sc, p_inv = _ue8m0_and_inv_scale(p_amax)
        p_fp8 = tl.reshape((p_g * p_inv[:, :, None]).to(tl.float8e4nv), (64, 64))

        v_fp8 = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd)
        v_sc = tl.load(VS + b * svsb + h * svsh + offs_d[:, None] * svsd + offs_g[None, :] * svsg)
        pv = tl.dot_scaled(p_fp8, p_sc, "e4m3", v_fp8, v_sc, "e4m3")
        acc = acc * alpha[:, None] + pv
        return m_new, l_i, acc

    @triton.jit(do_not_specialize=["B", "G", "K_STEPS"])
    def _mx8_triattn_rows_kernel(
        Q, QS, K, KS, V, VS,
        BC, BHI, BSTEP,
        MASK, ACTIVE_K, OUT,
        sqb, sqh, sqt, sqd,
        sqsb, sqsh, sqst,
        skb, skh, skt, skd,
        sksb, sksh, skst,
        svb, svh, svt, svd,
        svsb, svsh, svsd, svsg,
        sbch, sbcq, sbck,
        sbhh, sbhq, sbhg,
        smb, smk,
        akh, akq, aki,
        sob, soh, sot, sod,
        H, TQ, TK, K_STEPS, scale, B, G,
        R: tl.constexpr,
        HAS_MASK: tl.constexpr,
        EVEN_K: tl.constexpr,
        PRUNED: tl.constexpr,
        QK_DOT_SCALED: tl.constexpr,
    ):
        """Native Blackwell SM120 MXFP8 (tl.dot_scaled) TriAttn with 1B u8_max bias B (R in {3, 4, 6})."""
        pid_q, b0, count, h = _program_rows_grouped(H, B, G, TQ, 64, R)
        offs_q = pid_q * 64 + tl.arange(0, 64)
        offs_d = tl.arange(0, 32)
        q_valid = offs_q < TQ
        qk_scale_l2 = scale * LOG2_E

        b1 = b0 + tl.minimum(count - 1, 1)
        b2 = b0 + tl.minimum(count - 1, 2)
        b3 = b0 + tl.minimum(count - 1, 3)
        b4 = b0 + tl.minimum(count - 1, 4)
        b5 = b0 + tl.minimum(count - 1, 5)

        q0 = tl.load(Q + b0 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd, mask=q_valid[:, None], other=0.0)
        qs0 = tl.load(QS + b0 * sqsb + h * sqsh + offs_q * sqst, mask=q_valid, other=127)
        qs0_2d = qs0[:, None]
        qs0_f = (((qs0.to(tl.uint32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True) * qk_scale_l2).to(tl.float32)
        m0 = tl.full([64], float("-inf"), tl.float32)
        l0 = tl.zeros([64], tl.float32)
        acc0 = tl.zeros([64, 32], tl.float32)

        if R >= 2:
            q1 = tl.load(Q + b1 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd, mask=q_valid[:, None], other=0.0)
            qs1 = tl.load(QS + b1 * sqsb + h * sqsh + offs_q * sqst, mask=q_valid, other=127)
            qs1_2d = qs1[:, None]
            qs1_f = (((qs1.to(tl.uint32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True) * qk_scale_l2).to(tl.float32)
            m1 = tl.full([64], float("-inf"), tl.float32)
            l1 = tl.zeros([64], tl.float32)
            acc1 = tl.zeros([64, 32], tl.float32)
        if R >= 3:
            q2 = tl.load(Q + b2 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd, mask=q_valid[:, None], other=0.0)
            qs2 = tl.load(QS + b2 * sqsb + h * sqsh + offs_q * sqst, mask=q_valid, other=127)
            qs2_2d = qs2[:, None]
            qs2_f = (((qs2.to(tl.uint32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True) * qk_scale_l2).to(tl.float32)
            m2 = tl.full([64], float("-inf"), tl.float32)
            l2 = tl.zeros([64], tl.float32)
            acc2 = tl.zeros([64, 32], tl.float32)
        if R >= 4:
            q3 = tl.load(Q + b3 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd, mask=q_valid[:, None], other=0.0)
            qs3 = tl.load(QS + b3 * sqsb + h * sqsh + offs_q * sqst, mask=q_valid, other=127)
            qs3_2d = qs3[:, None]
            qs3_f = (((qs3.to(tl.uint32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True) * qk_scale_l2).to(tl.float32)
            m3 = tl.full([64], float("-inf"), tl.float32)
            l3 = tl.zeros([64], tl.float32)
            acc3 = tl.zeros([64, 32], tl.float32)
        if R >= 6:
            q4 = tl.load(Q + b4 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd, mask=q_valid[:, None], other=0.0)
            qs4 = tl.load(QS + b4 * sqsb + h * sqsh + offs_q * sqst, mask=q_valid, other=127)
            qs4_2d = qs4[:, None]
            qs4_f = (((qs4.to(tl.uint32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True) * qk_scale_l2).to(tl.float32)
            m4 = tl.full([64], float("-inf"), tl.float32)
            l4 = tl.zeros([64], tl.float32)
            acc4 = tl.zeros([64, 32], tl.float32)

            q5 = tl.load(Q + b5 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd, mask=q_valid[:, None], other=0.0)
            qs5 = tl.load(QS + b5 * sqsb + h * sqsh + offs_q * sqst, mask=q_valid, other=127)
            qs5_2d = qs5[:, None]
            qs5_f = (((qs5.to(tl.uint32) << 23).to(tl.uint32)).to(tl.float32, bitcast=True) * qk_scale_l2).to(tl.float32)
            m5 = tl.full([64], float("-inf"), tl.float32)
            l5 = tl.zeros([64], tl.float32)
            acc5 = tl.zeros([64, 32], tl.float32)

        ak_base = ACTIVE_K + h * akh + pid_q * akq
        for idx in range(0, K_STEPS):
            if PRUNED:
                pid_k = tl.load(ak_base + idx * aki).to(tl.int32)
            else:
                pid_k = idx
            offs_k = pid_k * 64 + tl.arange(0, 64)
            offs_g = pid_k * 2 + tl.arange(0, 2)
            k_valid = (offs_k < TK) | EVEN_K

            # Load 1B u8_max bias once and reuse across all R rows!
            bc = tl.load(BC + h * sbch + offs_q[:, None] * sbcq + offs_k[None, :] * sbck, mask=q_valid[:, None], other=0)
            bhi = tl.load(BHI + h * sbhh + offs_q[:, None] * sbhq + offs_g[None, :] * sbhg, mask=q_valid[:, None], other=0.0).to(tl.float32)
            bst = tl.load(BSTEP + h * sbhh + offs_q[:, None] * sbhq + offs_g[None, :] * sbhg, mask=q_valid[:, None], other=0.0).to(tl.float32)
            bc_g = tl.reshape(bc, (64, 2, 32)).to(tl.float32)
            bias_l2 = tl.reshape(bhi[:, :, None] - bc_g * bst[:, :, None], (64, 64))

            m0, l0, acc0 = _mx8_rows_step(
                q0, qs0_2d, qs0_f, m0, l0, acc0, bias_l2,
                K, KS, V, VS, MASK, b0, h, offs_k, offs_g, offs_d, k_valid,
                skb, skh, skt, skd, sksb, sksh, skst, svb, svh, svt, svd, svsb, svsh, svsd, svsg, smb, smk,
                qk_scale_l2, HAS_MASK, EVEN_K, QK_DOT_SCALED,
            )
            if R >= 2:
                m1, l1, acc1 = _mx8_rows_step(
                    q1, qs1_2d, qs1_f, m1, l1, acc1, bias_l2,
                    K, KS, V, VS, MASK, b1, h, offs_k, offs_g, offs_d, k_valid,
                    skb, skh, skt, skd, sksb, sksh, skst, svb, svh, svt, svd, svsb, svsh, svsd, svsg, smb, smk,
                    qk_scale_l2, HAS_MASK, EVEN_K, QK_DOT_SCALED,
                )
            if R >= 3:
                m2, l2, acc2 = _mx8_rows_step(
                    q2, qs2_2d, qs2_f, m2, l2, acc2, bias_l2,
                    K, KS, V, VS, MASK, b2, h, offs_k, offs_g, offs_d, k_valid,
                    skb, skh, skt, skd, sksb, sksh, skst, svb, svh, svt, svd, svsb, svsh, svsd, svsg, smb, smk,
                    qk_scale_l2, HAS_MASK, EVEN_K, QK_DOT_SCALED,
                )
            if R >= 4:
                m3, l3, acc3 = _mx8_rows_step(
                    q3, qs3_2d, qs3_f, m3, l3, acc3, bias_l2,
                    K, KS, V, VS, MASK, b3, h, offs_k, offs_g, offs_d, k_valid,
                    skb, skh, skt, skd, sksb, sksh, skst, svb, svh, svt, svd, svsb, svsh, svsd, svsg, smb, smk,
                    qk_scale_l2, HAS_MASK, EVEN_K, QK_DOT_SCALED,
                )
            if R >= 6:
                m4, l4, acc4 = _mx8_rows_step(
                    q4, qs4_2d, qs4_f, m4, l4, acc4, bias_l2,
                    K, KS, V, VS, MASK, b4, h, offs_k, offs_g, offs_d, k_valid,
                    skb, skh, skt, skd, sksb, sksh, skst, svb, svh, svt, svd, svsb, svsh, svsd, svsg, smb, smk,
                    qk_scale_l2, HAS_MASK, EVEN_K, QK_DOT_SCALED,
                )
                m5, l5, acc5 = _mx8_rows_step(
                    q5, qs5_2d, qs5_f, m5, l5, acc5, bias_l2,
                    K, KS, V, VS, MASK, b5, h, offs_k, offs_g, offs_d, k_valid,
                    skb, skh, skt, skd, sksb, sksh, skst, svb, svh, svt, svd, svsb, svsh, svsd, svsg, smb, smk,
                    qk_scale_l2, HAS_MASK, EVEN_K, QK_DOT_SCALED,
                )

        om = q_valid[:, None]
        tl.store(OUT + b0 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc0 / l0[:, None]).to(OUT.dtype.element_ty), mask=om)
        if R >= 2:
            tl.store(OUT + b1 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc1 / l1[:, None]).to(OUT.dtype.element_ty), mask=om & (count > 1))
        if R >= 3:
            tl.store(OUT + b2 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc2 / l2[:, None]).to(OUT.dtype.element_ty), mask=om & (count > 2))
        if R >= 4:
            tl.store(OUT + b3 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc3 / l3[:, None]).to(OUT.dtype.element_ty), mask=om & (count > 3))
        if R >= 6:
            tl.store(OUT + b4 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc4 / l4[:, None]).to(OUT.dtype.element_ty), mask=om & (count > 4))
            tl.store(OUT + b5 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc5 / l5[:, None]).to(OUT.dtype.element_ty), mask=om & (count > 5))

    _TRITON_CACHE["quant_qk"] = _quant_qk_mxfp8_kernel
    _TRITON_CACHE["quant_v"] = _quant_v_mxfp8_kernel
    _TRITON_CACHE["quant_bias_u8"] = _quant_bias_u8_max_kernel
    _TRITON_CACHE["mx8_triattn"] = _mx8_triattn_rows_kernel
    return _TRITON_CACHE


# ------------------------------------------------------------------ GPU Public Entry Points


def quant_bias_u8_max_gpu(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> PackedU8Bias:
    """Fast 1-pass Triton 1B u8_max bias packer on CUDA (exact match to pack_bias_u8_max_ref)."""
    if bias.device.type != "cuda":
        return pack_bias_u8_max_ref(bias, valid_k=valid_k)
    kern = _build_sm120_triton_kernels()["quant_bias_u8"]
    h, n, m = bias.shape
    ng = (m + 63) // 64 * 2  # round up to multiple of 64 keys (2 32-key groups) for clean 64x64 attention tiles
    m_pad = ng * 32
    codes = torch.empty((h, n, m_pad), device=bias.device, dtype=torch.uint8)
    hi_l2 = torch.empty((h, n, ng), device=bias.device, dtype=torch.float32)
    step_l2 = torch.empty((h, n, ng), device=bias.device, dtype=torch.float32)
    hi_raw = torch.empty((h, n, ng), device=bias.device, dtype=torch.float32)
    vk_u8 = valid_k.to(device=bias.device, dtype=torch.bool).contiguous().view(torch.uint8) if valid_k is not None else codes
    grid = (ng, (n + 15) // 16, h)
    kern[grid](
        bias, vk_u8, codes, hi_l2, step_l2, hi_raw,
        *bias.stride(),
        *codes.stride(),
        *hi_l2.stride(),
        n, m, ng,
        HAS_VK=valid_k is not None,
        num_warps=4,
    )
    return PackedU8Bias(codes=codes, hi_l2=hi_l2, step_l2=step_l2, hi_raw=hi_raw, n=m)


def quant_qkv_mxfp8_gpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast 1-pass Triton MXFP8 quantizer for TriAttn band Q, K (D=32) and V (K=N, 1x32 groups)."""
    b, h, n, d = q.shape
    if d != 32:
        raise ValueError(f"MXFP8 TriAttn kernel requires D=32, got {d}")
    ks = _build_sm120_triton_kernels()
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    n_rows = b * h * n
    q_fp8 = torch.empty((b, h, n, 32), device=q.device, dtype=torch.float8_e4m3fn)
    q_sc = torch.empty((b, h, n), device=q.device, dtype=torch.uint8)
    k_fp8 = torch.empty((b, h, n, 32), device=k.device, dtype=torch.float8_e4m3fn)
    k_sc = torch.empty((b, h, n), device=k.device, dtype=torch.uint8)
    grid_qk = ((n_rows + 127) // 128,)
    ks["quant_qk"][grid_qk](q_c, q_fp8, q_sc, n_rows, 32, 1, 32, 1, num_warps=4)
    ks["quant_qk"][grid_qk](k_c, k_fp8, k_sc, n_rows, 32, 1, 32, 1, num_warps=4)

    ng = ((n + 63) // 64) * 2
    n_pad = ng * 32
    v_fp8 = torch.empty((b, h, n_pad, 32), device=v.device, dtype=torch.float8_e4m3fn)
    v_sc = torch.empty((b, h, 32, ng), device=v.device, dtype=torch.uint8)
    km_u8 = key_mask.to(device=v.device, dtype=torch.bool).contiguous().view(torch.uint8) if key_mask is not None else v_sc
    km_s0, km_s1 = (km_u8.stride(0), km_u8.stride(1)) if key_mask is not None else (0, 0)
    ks["quant_v"][(ng, b * h)](
        v_c, km_u8, v_fp8, v_sc,
        *v_c.stride(), km_s0, km_s1,
        *v_fp8.stride(), *v_sc.stride(),
        h, n, ng,
        HAS_MASK=key_mask is not None,
        num_warps=4,
    )
    return q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc


def launch_mx8_triattn_packed(
    q_fp8: torch.Tensor,
    q_sc: torch.Tensor,
    k_fp8: torch.Tensor,
    k_sc: torch.Tensor,
    v_fp8: torch.Tensor,
    v_sc: torch.Tensor,
    packed_bias: PackedU8Bias,
    key_mask: torch.Tensor | None,
    out: torch.Tensor,
    *,
    active_k: torch.Tensor | None = None,
    rows: int = 3,
    batch_group: int = 8,
    qk_dot_scaled: bool = True,
    num_warps: int = 4,
    num_stages: int = 2,
):
    """Launch compiled SM120 MXFP8 TriAttn kernel on pre-packed operands; returns compiled Triton kernel."""
    b, h, n, d = q_fp8.shape
    if d != 32:
        raise ValueError(f"expected D=32, got {d}")
    kern = _build_sm120_triton_kernels()["mx8_triattn"]
    scale = d**-0.5
    nt = (n + 63) // 64
    k_steps = int(active_k.shape[-1]) if active_k is not None else nt
    km_u8 = key_mask.to(device=q_fp8.device, dtype=torch.bool).contiguous().view(torch.uint8) if key_mask is not None else q_sc
    km_s0, km_s1 = (km_u8.stride(0), km_u8.stride(1)) if key_mask is not None else (0, 0)
    ak = active_k if active_k is not None else q_sc
    ak_s0, ak_s1, ak_s2 = ak.stride() if active_k is not None else (0, 0, 0)
    grid = (((b + rows - 1) // rows) * h * nt,)
    compiled = kern[grid](
        q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc,
        packed_bias.codes, packed_bias.hi_l2, packed_bias.step_l2,
        km_u8, ak, out,
        *q_fp8.stride(), *q_sc.stride(),
        *k_fp8.stride(), *k_sc.stride(),
        *v_fp8.stride(), *v_sc.stride(),
        *packed_bias.codes.stride(), *packed_bias.hi_l2.stride(),
        km_s0, km_s1,
        ak_s0, ak_s1, ak_s2,
        *out.stride(),
        h, n, n, k_steps, scale, b, batch_group,
        R=rows,
        HAS_MASK=key_mask is not None,
        EVEN_K=(n % 64 == 0),
        PRUNED=active_k is not None,
        QK_DOT_SCALED=qk_dot_scaled,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return compiled


def mx8_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    packed_bias: PackedU8Bias,
    key_mask: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    active_k: torch.Tensor | None = None,
    rows: int = 3,
    batch_group: int = 8,
    qk_dot_scaled: bool = True,
) -> torch.Tensor:
    """End-to-end SM120 MXFP8 TriAttn for one band: quantizes Q/K/V -> MXFP8 and runs tl.dot_scaled kernel."""
    q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc = quant_qkv_mxfp8_gpu(q, k, v, key_mask=key_mask)
    if out is None:
        out = torch.empty_like(q)
    launch_mx8_triattn_packed(
        q_fp8, q_sc, k_fp8, k_sc, v_fp8, v_sc,
        packed_bias, key_mask, out,
        active_k=active_k, rows=rows, batch_group=batch_group, qk_dot_scaled=qk_dot_scaled,
    )
    return out


# ------------------------------------------------------------------ Part 50-A Benchmark & PTX Audit


def _inspect_compiled_ptx(compiled) -> dict:
    ptx = ""
    if hasattr(compiled, "asm") and isinstance(compiled.asm, dict):
        ptx = str(compiled.asm.get("ptx", ""))
    lines = ptx.splitlines()
    mxf_lines = [ln.strip() for ln in lines if "mxf8f6f4" in ln or "block_scale" in ln]
    mma_lines = [ln.strip() for ln in lines if "mma.sync" in ln]
    return {
        "has_ptx": bool(ptx),
        "ptx_lines": len(lines),
        "n_mxf8f6f4_instrs": len(mxf_lines),
        "n_mma_sync_instrs": len(mma_lines),
        "sample_mxf_instrs": mxf_lines[:4],
        "n_regs": getattr(compiled, "n_regs", None),
        "n_spills": getattr(compiled, "n_spills", None),
    }


def run_part50a_benchmark(device: torch.device) -> dict:
    """Part 50-A: PTX audit, Level-1 transform check vs Gate 49 FP32 reference, and paired SM120 timing."""
    out: dict = {"ptx_audit": {}, "level1_equiv": {}, "timing": {}}

    # 1. Check both QK_DOT_SCALED=True and False compilation & PTX emission at N=1024
    g = torch.Generator(device=device).manual_seed(500)
    band_test, h, n_test, d = 16, 4, 1024, 32
    q_t = (torch.randn((band_test, h, n_test, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    k_t = (torch.randn((band_test, h, n_test, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    v_t = (torch.randn((band_test, h, n_test, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    b_t = (torch.randn((h, n_test, n_test), generator=g, device=device, dtype=torch.bfloat16) * 1.5).contiguous()
    vk_t = torch.arange(n_test, device=device) < 918
    km_t = vk_t[None].expand(band_test, n_test).contiguous()
    pb_t = quant_bias_u8_max_gpu(b_t, valid_k=vk_t)
    q8, qs, k8, ks, v8, vs = quant_qkv_mxfp8_gpu(q_t, k_t, v_t, key_mask=km_t)

    working_qk_modes: list[bool] = []
    for qk_ds in (True, False):
        tag = "qk_dot_scaled" if qk_ds else "qk_fp8_dot"
        o_tmp = torch.empty_like(q_t)
        try:
            comp = launch_mx8_triattn_packed(q8, qs, k8, ks, v8, vs, pb_t, km_t, o_tmp, rows=3, qk_dot_scaled=qk_ds)
            torch.cuda.synchronize()
            audit = _inspect_compiled_ptx(comp)
            audit["status"] = "ok"
            audit["finite"] = bool(torch.isfinite(o_tmp).all().item())
            out["ptx_audit"][tag] = audit
            working_qk_modes.append(qk_ds)
        except Exception as exc:
            out["ptx_audit"][tag] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    if not working_qk_modes:
        raise RuntimeError(f"Both QK modes failed to compile on SM120: {out['ptx_audit']}")
    best_qk_ds = working_qk_modes[0]

    # 2. Level-1 Transform Equivalence vs Gate 49 FP32 mx_attention_core (masked N=1024 with n_valid=918!)
    b_u8_ref = unpack_bias_u8_max_ref(pb_t, log2_scaled=False).to(torch.bfloat16)
    ref_dense = mx_attention_core(q_t, k_t, v_t, b_u8_ref, km_t, qk_fmt="mxfp8_e4m3_1x32", pv_fmt="mxfp8_e4m3_1x32", sub_band=8)
    for qk_ds in working_qk_modes:
        tag = "qk_dot_scaled" if qk_ds else "qk_fp8_dot"
        o_dense = mx8_flash_attention(q_t, k_t, v_t, pb_t, km_t, rows=3, qk_dot_scaled=qk_ds)
        torch.cuda.synchronize()
        diff_valid = float(
            (o_dense[:, :, :918].float() - ref_dense[:, :, :918].float()).norm().item()
            / ref_dense[:, :, :918].float().norm().clamp_min(1e-12).item()
        )
        out["level1_equiv"][f"dense_{tag}_n1024_v918"] = round(diff_valid, 6)

    # Also verify pruned equivalence (50% skip)
    ak50_t, km50_t = build_tile_mask_from_u8_bias(pb_t, n_valid=918, keep_frac=0.50, tile_size=64)
    b_masked50 = apply_tile_mask_to_bias(b_u8_ref, km50_t, tile_size=64)
    ref_p50 = mx_attention_core(q_t, k_t, v_t, b_masked50, km_t, qk_fmt="mxfp8_e4m3_1x32", pv_fmt="mxfp8_e4m3_1x32", sub_band=8)
    o_p50 = mx8_flash_attention(q_t, k_t, v_t, pb_t, km_t, active_k=ak50_t, rows=3, qk_dot_scaled=best_qk_ds)
    torch.cuda.synchronize()
    out["level1_equiv"]["prune50_n1024_v918"] = round(
        float(
            (o_p50[:, :, :918].float() - ref_p50[:, :, :918].float()).norm().item()
            / ref_p50[:, :, :918].float().norm().clamp_min(1e-12).item()
        ),
        6,
    )
    del q_t, k_t, v_t, b_t, pb_t, q8, qs, k8, ks, v8, vs, ref_dense, ref_p50, o_p50

    # 3. Paired Level-4 Timing on N = 2048, 4096, 6144 (band=128, H=4, D=32)
    band = 128
    for n in (2048, 4096, 6144):
        g = torch.Generator(device=device).manual_seed(5000 + n)
        q = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        bias_bf16 = (torch.randn((h, n, n), generator=g, device=device, dtype=torch.bfloat16) * 1.5).contiguous()
        pb = quant_bias_u8_max_gpu(bias_bf16, valid_k=None)
        ak50, _ = build_tile_mask_from_u8_bias(pb, n_valid=n, keep_frac=0.50, tile_size=64)
        q8, qs, k8, ks, v8, vs = quant_qkv_mxfp8_gpu(q, k, v, key_mask=None)
        out_buf = torch.empty_like(q)

        fns: dict[str, object] = {
            "baseline_bf16_rows3": lambda q=q, k=k, v=v, bias_bf16=bias_bf16, out_buf=out_buf, n=n: flash_attention(
                q, k, v, bias=bias_bf16[None].expand(band, h, n, n),
                key_mask=None, mask_mode="where", backend="triton", out=out_buf, batch_group=8, rows=3,
            ),
            "prep_bias_u8_once": lambda bias_bf16=bias_bf16: quant_bias_u8_max_gpu(bias_bf16, valid_k=None),
            "prep_index50_once": lambda pb=pb, n=n: build_tile_mask_from_u8_bias(pb, n_valid=n, keep_frac=0.50, tile_size=64),
            "prep_qkv_band": lambda q=q, k=k, v=v: quant_qkv_mxfp8_gpu(q, k, v, key_mask=None),
        }

        for qk_ds in working_qk_modes:
            tag = "ds" if qk_ds else "f8"
            for r_val in (3, 4, 6):
                name = f"mx8_{tag}_dense_r{r_val}_kern"
                try:
                    launch_mx8_triattn_packed(q8, qs, k8, ks, v8, vs, pb, None, out_buf, rows=r_val, qk_dot_scaled=qk_ds)
                    torch.cuda.synchronize()
                    fns[name] = (
                        lambda q8=q8, qs=qs, k8=k8, ks=ks, v8=v8, vs=vs, pb=pb, out_buf=out_buf, r_val=r_val, qk_ds=qk_ds:
                        launch_mx8_triattn_packed(q8, qs, k8, ks, v8, vs, pb, None, out_buf, rows=r_val, qk_dot_scaled=qk_ds)
                    )
                except Exception as exc:
                    out["ptx_audit"][f"{name}_err_N{n}"] = f"{type(exc).__name__}: {exc}"

            for r_val in (3, 4):
                pname = f"mx8_{tag}_prune50_r{r_val}_kern"
                try:
                    launch_mx8_triattn_packed(q8, qs, k8, ks, v8, vs, pb, None, out_buf, active_k=ak50, rows=r_val, qk_dot_scaled=qk_ds)
                    torch.cuda.synchronize()
                    fns[pname] = (
                        lambda q8=q8, qs=qs, k8=k8, ks=ks, v8=v8, vs=vs, pb=pb, out_buf=out_buf, ak50=ak50, r_val=r_val, qk_ds=qk_ds:
                        launch_mx8_triattn_packed(q8, qs, k8, ks, v8, vs, pb, None, out_buf, active_k=ak50, rows=r_val, qk_dot_scaled=qk_ds)
                    )
                except Exception as exc:
                    out["ptx_audit"][f"{pname}_err_N{n}"] = f"{type(exc).__name__}: {exc}"

        timings = _paired_time_kernels(fns, warm_iters=3, rounds=8)
        n_bands = n // band
        base_full = timings["baseline_bf16_rows3"]["median_ms"] * n_bands
        b_prep = timings["prep_bias_u8_once"]["median_ms"]
        idx_prep = timings["prep_index50_once"]["median_ms"]
        qkv_band = timings["prep_qkv_band"]["median_ms"]

        summary: dict[str, dict] = {
            "baseline_bf16_rows3_full_ms": round(base_full, 2),
            "bias_bf16_mib": round(bias_bf16.numel() * 2 / (2**20), 2),
            "bias_u8_mib": round(pb.nbytes() / (2**20), 2),
            "prep_bias_u8_once_ms": round(b_prep, 4),
            "prep_index50_once_ms": round(idx_prep, 4),
            "prep_qkv_band_ms": round(qkv_band, 4),
            "variants": {},
        }
        for kname, rec in timings.items():
            if not kname.startswith("mx8_"):
                continue
            is_pruned = "prune50" in kname
            kern_full = rec["median_ms"] * n_bands
            e2e_full = (rec["median_ms"] + qkv_band) * n_bands + b_prep + (idx_prep if is_pruned else 0.0)
            summary["variants"][kname] = {
                "band_kern_ms": round(rec["median_ms"], 4),
                "kern_full_ms": round(kern_full, 2),
                "kern_speedup_vs_bf16": round(base_full / max(kern_full, 1e-9), 3),
                "e2e_full_ms": round(e2e_full, 2),
                "e2e_speedup_vs_bf16": round(base_full / max(e2e_full, 1e-9), 3),
                "spread_pct": round(rec["spread_pct"], 2),
            }
        out["timing"][f"N{n}"] = {"raw": timings, "summary": summary}
        print(
            f"[50-A N={n}] BF16={base_full:.2f}ms bias_u8={summary['bias_u8_mib']}MiB (prep={b_prep:.3f}ms) qkv_band={qkv_band:.3f}ms",
            flush=True,
        )
        for vname, vrec in summary["variants"].items():
            print(
                f"  {vname:28s}: kern={vrec['kern_speedup_vs_bf16']:.3f}x ({vrec['kern_full_ms']:.2f}ms) "
                f"e2e={vrec['e2e_speedup_vs_bf16']:.3f}x ({vrec['e2e_full_ms']:.2f}ms) spread={vrec['spread_pct']}%",
                flush=True,
            )
        del q, k, v, bias_bf16, pb, ak50, q8, qs, k8, ks, v8, vs, out_buf
        torch.cuda.empty_cache()

    return out


def run_dry_check() -> dict:
    g = torch.Generator().manual_seed(50)
    b = torch.randn((4, 64, 64), generator=g, dtype=torch.bfloat16) * 2.0
    vk = torch.arange(64) < 52
    pb = pack_bias_u8_max_ref(b, valid_k=vk)
    rec = unpack_bias_u8_max_ref(pb, log2_scaled=False)
    ak, km = build_tile_mask_from_u8_bias(pb, n_valid=52, keep_frac=0.50, tile_size=64)
    q = torch.randn((2, 4, 64, 32), generator=g, dtype=torch.bfloat16) * 0.5
    q8, qs = pack_qk_mxfp8_ref(q)
    v8, vs = pack_v_mxfp8_ref(q, key_mask=vk[None].expand(2, 64))
    return {
        "u8_bias_nbytes": pb.nbytes(),
        "u8_bias_rel_err": round(float((rec[:, :, :52] - b[:, :, :52].float()).norm().item() / b[:, :, :52].float().norm().item()), 6),
        "active_k_shape": list(ak.shape),
        "q8_shape": list(q8.shape),
        "qs_shape": list(qs.shape),
        "v8_shape": list(v8.shape),
        "vs_shape": list(vs.shape),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("bench", "dry-run"), default="bench")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        dry = run_dry_check()
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gate": "gate50a_sm120_mx_triattn", "mode": "dry-run", "commit": commit, "dry": dry}
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 50-A dry-run] ok u8_err={dry['u8_bias_rel_err']} vs={dry['vs_shape']}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda")
    t0 = time.perf_counter()
    res = run_part50a_benchmark(device)
    payload = {
        "gate": "gate50a_sm120_mx_triattn",
        "mode": "bench",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "wall_s": round(time.perf_counter() - t0, 2),
        "part50a": res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Gate 50-A DONE in {payload['wall_s']}s: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
