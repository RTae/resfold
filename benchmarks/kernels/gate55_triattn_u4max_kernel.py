"""Gate 55: Fused Triton Peak-Anchored 4-Bit (u4_max) Triangle Attention Kernel (Trunk).

In AlphaFold 3's Pairformer trunk, Triangle Attention reads a shared ``[H=4, N, N]`` pair bias
across all ``B=N`` rows (``D=32``, ``mask_mode="where"``). Earlier hardware profiling
(``02.7 Kernel premise tests``) proved that this pair bias accounts for 98.0% of Triangle
Attention's DRAM reads, and Gate 52 Part A (jobs 27989 and 28041) proved that 4-bit
peak-anchored ``u4_max (1x32)`` bias (5.0 b/entry, 3.20x smaller than BF16) preserves full
11-pass Level-3 AF3 accuracy and covalent geometry on both 7NU0 (0.9805 lDDT) and L1
(0.8490 topTM, 10.0 clashes, 0/0 bond/angle outliers, 0.7299 rank_conf).

Gate 55 brings Gate 54b's vectorized ``LDG.128`` + ``tl.interleave`` + pre-folded ``LOG2_E``
Triton architecture to the Trunk:
  1. Fused Triton ``_pack_u4_max_1x32_kernel`` packs ``[H, N, N]`` BF16 bias into
     ``codes [H, N_pad, N_pad//2] uint8`` + ``hi/step [H, N_pad, N_pad//32] bf16`` on GPU.
  2. Fused Triton ``_triattn_u4max_rows_fwd`` (``BLOCK_Q=64, BLOCK_K=64, BLOCK_D=32``,
     ``R in {1, 2, 3}``, grouped launch order ``G=8``) unpacks each ``u4_max`` bias tile ONCE
     for ``R`` consecutive rows. Unlike Diffusion (D=48), D=32 halves accumulator registers so
     R=2 and R=3 fit without spilling while shrinking bias DRAM/L2 footprint by 3.20x
     (40 MiB at N=4096 fits inside L2 cache; 160 MiB vs 512 MiB at N=8064).

Zero edits to ``src/``. Benchmarks full-N banded Triangle Attention (band_rows=128) at
N=2048, 4096, and 8064 against StreamFold's production ``flash_attention`` (default, rows=2, rows=3),
reporting BOTH kernel-only AND pack+kernel end-to-end medians and spreads.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate49_blackwell_mx_probe import _bf16_ceil  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import read_cpu_info, read_gpu_hw_state  # noqa: E402
from src.kernels.constants import FLOAT32_MIN, LOG2_E, TRIANGLE_ATTENTION_BATCH_GROUP  # noqa: E402
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402

BLOCK_Q = 64
BLOCK_K = 64


@dataclass
class PackedU4MaxBias:
    """Bit-packed 4-bit peak-anchored ``u4_max (1x32)`` pair bias for ``[H, N, N]`` (5.0 b/entry)."""

    codes: torch.Tensor  # [H, N_pad, N_pad // 2] uint8 (2 x 4-bit codes 0..15 per byte)
    hi: torch.Tensor  # [H, N_pad, N_pad // 32] bfloat16
    step: torch.Tensor  # [H, N_pad, N_pad // 32] bfloat16
    n: int

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.hi.nbytes + self.step.nbytes)


# ------------------------------------------------------------------ Exact Reference Pack / Unpack


def pack_u4_max_1x32(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> PackedU4MaxBias:
    """Reference PyTorch bit-packer for ``u4_max (1x32)`` matching Gate 52 ``quant_u_max_anchored_1x32(bits=4)``."""
    if bias.ndim != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"expected [H, N, N] bias, got {tuple(bias.shape)}")
    h, n, _ = bias.shape
    pad = (-n) % 32
    n_pad = n + pad
    bf = bias.to(torch.bfloat16).to(torch.float32)
    if pad:
        bf = F.pad(bf, (0, pad, 0, pad), value=0.0)
    ng = n_pad // 32
    g = bf.view(h, n_pad, ng, 32)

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

    step = _bf16_ceil(((hi - lo) / 15.0).clamp_min(1e-30))
    for _ in range(4):
        short = (hi - 15.0 * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

    q = torch.clamp(torch.round((hi - g) / step), 0.0, 15.0).to(torch.uint8)
    q2 = q.view(h, n_pad, n_pad // 2, 2)
    packed = (q2[..., 0] | (q2[..., 1] << 4)).contiguous()
    return PackedU4MaxBias(
        codes=packed,
        hi=hi.squeeze(-1).to(torch.bfloat16).contiguous(),
        step=step.squeeze(-1).to(torch.bfloat16).contiguous(),
        n=n,
    )


def unpack_u4_max_1x32(pb: PackedU4MaxBias) -> torch.Tensor:
    """Reference FP32 unpack of :class:`PackedU4MaxBias` to ``[H, N, N]``."""
    h, n_pad, n2 = pb.codes.shape
    c0 = (pb.codes & 15).to(torch.float32)
    c1 = ((pb.codes >> 4) & 15).to(torch.float32)
    q = torch.stack([c0, c1], dim=-1).view(h, n_pad, (n2 * 2) // 32, 32)
    rec = pb.hi.float().unsqueeze(-1) - q * pb.step.float().unsqueeze(-1)
    return rec.view(h, n_pad, n_pad)[:, : pb.n, : pb.n].contiguous()


# ------------------------------------------------------------------ Fused Triton Packer & TriAttn Kernels


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:
    _LOG2_E = tl.constexpr(LOG2_E)
    _FLOAT32_MIN = tl.constexpr(FLOAT32_MIN)

    @triton.jit
    def _pack_u4_max_1x32_kernel(
        BIAS, VALID_K, CODES, HI, STEP,
        sbh, sbq, sbk,
        sch, scq,
        ssh, ssq,
        H, N, N_PAD, NG,
        BLOCK_R: tl.constexpr,
        HAS_VALID_K: tl.constexpr,
    ):
        """Fused GPU packer: one CTA packs ``BLOCK_R x 32`` BF16 logits into ``BLOCK_R x 16`` uint8 + hi/step."""
        pid_hr = tl.program_id(0)
        grp = tl.program_id(1)
        nr_blks = tl.cdiv(N_PAD, BLOCK_R)
        h = (pid_hr // nr_blks).to(tl.int64)
        rb = pid_hr % nr_blks

        offs_r = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_r64 = offs_r.to(tl.int64)
        r_in_pad = offs_r < N_PAD
        r_valid = offs_r < N

        k0 = grp * 32
        offs_p = tl.arange(0, 16)
        k_even = k0 + (offs_p << 1)
        k_odd = k_even + 1
        ev_valid = k_even < N
        od_valid = k_odd < N

        b_base = BIAS + h * sbh
        xe = tl.load(
            b_base + offs_r64[:, None] * sbq + k_even.to(tl.int64)[None, :] * sbk,
            mask=r_valid[:, None] & ev_valid[None, :],
            other=0.0,
        ).to(tl.bfloat16).to(tl.float32)
        xo = tl.load(
            b_base + offs_r64[:, None] * sbq + k_odd.to(tl.int64)[None, :] * sbk,
            mask=r_valid[:, None] & od_valid[None, :],
            other=0.0,
        ).to(tl.bfloat16).to(tl.float32)

        if HAS_VALID_K:
            vke = (tl.load(VALID_K + k_even.to(tl.int64), mask=ev_valid, other=0) != 0) & ev_valid
            vko = (tl.load(VALID_K + k_odd.to(tl.int64), mask=od_valid, other=0) != 0) & od_valid
            has_v = (tl.sum(vke.to(tl.int32), axis=0) + tl.sum(vko.to(tl.int32), axis=0)) > 0
            hi_e = tl.max(tl.where(vke[None, :], xe, float("-inf")), axis=1)
            hi_o = tl.max(tl.where(vko[None, :], xo, float("-inf")), axis=1)
            lo_e = tl.min(tl.where(vke[None, :], xe, float("inf")), axis=1)
            lo_o = tl.min(tl.where(vko[None, :], xo, float("inf")), axis=1)
            hi = tl.where(has_v, tl.maximum(hi_e, hi_o), 0.0)
            lo = tl.where(has_v, tl.minimum(lo_e, lo_o), 0.0)
        else:
            has_v = (tl.sum(ev_valid.to(tl.int32), axis=0) + tl.sum(od_valid.to(tl.int32), axis=0)) > 0
            hi_e = tl.max(tl.where(ev_valid[None, :], xe, float("-inf")), axis=1)
            hi_o = tl.max(tl.where(od_valid[None, :], xo, float("-inf")), axis=1)
            lo_e = tl.min(tl.where(ev_valid[None, :], xe, float("inf")), axis=1)
            lo_o = tl.min(tl.where(od_valid[None, :], xo, float("inf")), axis=1)
            hi = tl.where(has_v, tl.maximum(hi_e, hi_o), 0.0)
            lo = tl.where(has_v, tl.minimum(lo_e, lo_o), 0.0)

        hi = tl.where(r_valid, hi, 0.0)
        lo = tl.where(r_valid, lo, 0.0)
        raw_step = tl.maximum((hi - lo) / 15.0, 1e-30)
        # Exact IEEE BF16 ceiling for positive FP32: carry into bit 16 iff low 16 bits != 0.
        raw_bits = raw_step.to(tl.uint32, bitcast=True)
        step_bits = (raw_bits + 0x0000FFFF) & 0xFFFF0000
        step = step_bits.to(tl.float32, bitcast=True)
        # Match _bf16_ceil safety loop: step up by exact 1 BF16 ULP if hi - 15*step > lo.
        for _ in range(4):
            short = (hi - 15.0 * step) > lo
            next_step = (step.to(tl.uint32, bitcast=True) + 0x00010000).to(tl.float32, bitcast=True)
            step = tl.where(short, next_step, step)

        qe = tl.minimum(tl.maximum(tl.floor((hi[:, None] - xe) / step[:, None] + 0.5), 0.0), 15.0).to(tl.int32)
        qo = tl.minimum(tl.maximum(tl.floor((hi[:, None] - xo) / step[:, None] + 0.5), 0.0), 15.0).to(tl.int32)
        packed = (qe | (qo << 4)).to(tl.uint8)

        tl.store(
            CODES + h * sch + offs_r64[:, None] * scq + (grp * 16 + offs_p).to(tl.int64)[None, :],
            packed,
            mask=r_in_pad[:, None],
        )
        tl.store(HI + h * ssh + offs_r64 * ssq + grp, hi.to(tl.bfloat16), mask=r_in_pad)
        tl.store(STEP + h * ssh + offs_r64 * ssq + grp, step.to(tl.bfloat16), mask=r_in_pad)

    @triton.jit
    def _triattn_program_rows(H, B, G, TQ, BLOCK_Q: tl.constexpr, R: tl.constexpr):
        """Grouped row-block launch order matching ``src/kernels/_flash_triton.py:_program_rows``."""
        pid = tl.program_id(0)
        rblks = tl.cdiv(B, R)
        nq = tl.cdiv(TQ, BLOCK_Q)
        per_head = rblks * nq
        h = pid // per_head
        r = pid - h * per_head
        per_group = G * nq
        gi = r // per_group
        g0 = gi * G
        gs = tl.minimum(rblks - g0, G)
        r = r - gi * per_group
        pid_q = r // gs
        block = g0 + (r % gs)
        b0 = block * R
        count = tl.minimum(B - b0, R)
        return pid_q, b0, count, h.to(tl.int64)

    @triton.jit
    def _triattn_row_step(
        q, m_i, l_i, acc, bias_l2,
        K, V, MASK, b, h, offs_k64, offs_d, k_valid, d_valid,
        skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
        qk_scale,
        HAS_MASK: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        k = tl.load(
            K + b * skb + h * skh + offs_k64[:, None] * skt + offs_d[None, :] * skd,
            mask=k_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * qk_scale + bias_l2
        if HAS_MASK:
            keep = tl.load(MASK + b * smb + offs_k64 * smk, mask=k_valid, other=0) != 0
            s = tl.where(keep[None, :], s, _FLOAT32_MIN)
        if not EVEN_K:
            s = tl.where(k_valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + b * svb + h * svh + offs_k64[:, None] * svt + offs_d[None, :] * svd,
            mask=k_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        return m_new, l_i, acc

    @triton.jit(do_not_specialize=["B", "G"])
    def _triattn_u4max_rows_fwd(
        Q, K, V, MASK, OUT,
        BASE_CODES, BASE_HI, BASE_STEP,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        smb, smk,
        sob, soh, sot, sod,
        sbc_h, sbc_q,
        sbs_h, sbs_q,
        H, N, scale, B, G,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        R: tl.constexpr,
        HAS_MASK: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """Fused Triangle Attention reading 4-bit peak-anchored u4_max (1x32) bias shared across R rows."""
        pid_q, b0_i32, count, h = _triattn_program_rows(H, B, G, N, BLOCK_Q, R)
        b0 = b0_i32.to(tl.int64)
        b1 = (b0_i32 + tl.minimum(count - 1, 1)).to(tl.int64)
        b2 = (b0_i32 + tl.minimum(count - 1, 2)).to(tl.int64)

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_q64 = offs_q.to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        q_valid = offs_q < N
        d_valid = (offs_d < D) | (D == BLOCK_D)
        qd_mask = q_valid[:, None] & d_valid[None, :]

        q0 = tl.load(Q + b0 * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd, mask=qd_mask, other=0.0)
        m0 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l0 = tl.zeros([BLOCK_Q], tl.float32)
        acc0 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        if R >= 2:
            q1 = tl.load(Q + b1 * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd, mask=qd_mask, other=0.0)
            m1 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
            l1 = tl.zeros([BLOCK_Q], tl.float32)
            acc1 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)
        if R >= 3:
            q2 = tl.load(Q + b2 * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd, mask=qd_mask, other=0.0)
            m2 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
            l2 = tl.zeros([BLOCK_Q], tl.float32)
            acc2 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        qk_scale = scale * _LOG2_E
        bc_base = BASE_CODES + h * sbc_h
        hi_base = BASE_HI + h * sbs_h
        st_base = BASE_STEP + h * sbs_h
        in_g0 = (tl.arange(0, 32) < 16)[None, :]

        for start in range(0, N, BLOCK_K):
            offs_k = start + tl.arange(0, BLOCK_K)
            offs_k64 = offs_k.to(tl.int64)
            k_valid = (offs_k < N) | EVEN_K

            # Contiguous [64, 32] uint8 LDG.128 load -> unpack 4-bit u4_max (1x32) ONCE for R rows
            offs_b = (start >> 1) + tl.arange(0, 32)
            b_valid = ((offs_b << 1) < N) | EVEN_K
            packed = tl.load(
                bc_base + offs_q64[:, None] * sbc_q + offs_b.to(tl.int64)[None, :],
                mask=q_valid[:, None] & b_valid[None, :],
                other=0,
            )
            grp0 = start >> 5
            has_g1 = ((start + 32) < N) | EVEN_K
            hi0 = tl.load(hi_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            hi1 = tl.load(hi_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * _LOG2_E
            st0 = tl.load(st_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            st1 = tl.load(st_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * _LOG2_E
            hi = tl.where(in_g0, hi0[:, None], hi1[:, None])
            st = tl.where(in_g0, st0[:, None], st1[:, None])
            pi = packed.to(tl.int32)
            b0_val = hi - (pi & 15).to(tl.float32) * st
            b1_val = hi - ((pi >> 4) & 15).to(tl.float32) * st
            bias_l2 = tl.interleave(b0_val, b1_val)

            m0, l0, acc0 = _triattn_row_step(
                q0, m0, l0, acc0, bias_l2,
                K, V, MASK, b0, h, offs_k64, offs_d, k_valid, d_valid,
                skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                qk_scale, HAS_MASK, EVEN_K,
            )
            if R >= 2:
                m1, l1, acc1 = _triattn_row_step(
                    q1, m1, l1, acc1, bias_l2,
                    K, V, MASK, b1, h, offs_k64, offs_d, k_valid, d_valid,
                    skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                    qk_scale, HAS_MASK, EVEN_K,
                )
            if R >= 3:
                m2, l2, acc2 = _triattn_row_step(
                    q2, m2, l2, acc2, bias_l2,
                    K, V, MASK, b2, h, offs_k64, offs_d, k_valid, d_valid,
                    skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                    qk_scale, HAS_MASK, EVEN_K,
                )

        out0 = acc0 / l0[:, None]
        tl.store(OUT + b0 * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod, out0.to(OUT.dtype.element_ty), mask=qd_mask)
        if R >= 2:
            out1 = acc1 / l1[:, None]
            tl.store(
                OUT + b1 * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod,
                out1.to(OUT.dtype.element_ty),
                mask=qd_mask & (count > 1),
            )
        if R >= 3:
            out2 = acc2 / l2[:, None]
            tl.store(
                OUT + b2 * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod,
                out2.to(OUT.dtype.element_ty),
                mask=qd_mask & (count > 2),
            )


def pack_u4_max_1x32_triton(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> PackedU4MaxBias:
    """Fast GPU Triton packer for ``u4_max (1x32)`` ``[H, N, N]`` pair bias."""
    if not _HAS_TRITON or not bias.is_cuda:
        raise RuntimeError("pack_u4_max_1x32_triton requires Triton and CUDA tensors (no silent fallback)")
    if bias.ndim != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"expected [H, N, N] bias, got {tuple(bias.shape)}")
    h, n, _ = bias.shape
    pad = (-n) % 32
    n_pad = n + pad
    ng = n_pad // 32
    codes = torch.empty((h, n_pad, n_pad // 2), dtype=torch.uint8, device=bias.device)
    hi = torch.empty((h, n_pad, ng), dtype=torch.bfloat16, device=bias.device)
    step = torch.empty((h, n_pad, ng), dtype=torch.bfloat16, device=bias.device)

    has_vk = valid_k is not None
    vk_u8 = valid_k.to(device=bias.device, dtype=torch.uint8) if has_vk else codes
    block_r = 16
    grid = (h * math.ceil(n_pad / block_r), ng)
    _pack_u4_max_1x32_kernel[grid](
        bias, vk_u8, codes, hi, step,
        bias.stride(0), bias.stride(1), bias.stride(2),
        codes.stride(0), codes.stride(1),
        hi.stride(0), hi.stride(1),
        h, n, n_pad, ng,
        BLOCK_R=block_r, HAS_VALID_K=has_vk,
        num_warps=4, num_stages=2,
    )
    return PackedU4MaxBias(codes=codes, hi=hi, step=step, n=n)


def triattn_u4max_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_u4: PackedU4MaxBias,
    *,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    rows: int = 1,
    batch_group: int = TRIANGLE_ATTENTION_BATCH_GROUP,
    backend: str = "triton",
    num_warps: int | None = None,
    num_stages: int = 2,
) -> torch.Tensor:
    """Trunk Triangle Attention reading 4-bit peak-anchored ``u4_max (1x32)`` bias (``mask_mode='where'``)."""
    if rows not in (1, 2, 3):
        raise ValueError(f"rows must be 1, 2, or 3, got {rows!r}")
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"q, k, v must share shape [B, H, N, D], got {tuple(q.shape)}")
    b, h, n, d = q.shape
    eff_scale = (d**-0.5) if scale is None else float(scale)

    if backend == "torch":
        bias = unpack_u4_max_1x32(bias_u4)
        return reference_attention(
            q, k, v, bias=bias[None].expand(b, h, n, n), key_mask=key_mask,
            scale=eff_scale, mask_mode="where",
        )
    if backend != "triton":
        raise ValueError(f"backend must be 'torch' or 'triton', got {backend!r}")
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("backend='triton' requires Triton and CUDA tensors (no silent fallback)")

    out = torch.empty_like(q)
    block_d = max(16, 1 << (d - 1).bit_length())
    warps = (8 if rows == 3 else 4) if num_warps is None else int(num_warps)
    has_mask = key_mask is not None
    km = key_mask.to(torch.uint8) if has_mask else bias_u4.codes
    smb, smk = (km.stride(0), km.stride(1)) if has_mask else (0, 0)

    rblks = math.ceil(b / rows)
    nq_blks = math.ceil(n / BLOCK_Q)
    grid = (h * rblks * nq_blks,)
    _triattn_u4max_rows_fwd[grid](
        q, k, v, km, out,
        bias_u4.codes, bias_u4.hi, bias_u4.step,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        smb, smk,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        bias_u4.codes.stride(0), bias_u4.codes.stride(1),
        bias_u4.hi.stride(0), bias_u4.hi.stride(1),
        h, n, eff_scale, b, int(batch_group),
        D=d, BLOCK_D=block_d, BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, R=rows,
        HAS_MASK=has_mask, EVEN_K=(n % BLOCK_K == 0),
        num_warps=warps, num_stages=num_stages,
    )
    return out


# ------------------------------------------------------------------ Level-1 Verification & Level-4 Timing Benchmark


def _stats_ms(samples: list[float]) -> dict:
    med = statistics.median(samples)
    lo, hi = min(samples), max(samples)
    return {
        "median_ms": round(med, 3),
        "min_ms": round(lo, 3),
        "max_ms": round(hi, 3),
        "spread_pct": round(100.0 * (hi - lo) / max(med, 1e-9), 2),
        "repeats": len(samples),
        "drop_first_median_ms": round(statistics.median(samples[1:]), 3) if len(samples) >= 3 else round(med, 3),
    }


def verify_level1_triattn_gpu(device: torch.device) -> list[dict]:
    """Verify Triton u4_max packer and TriAttn (R=1,2,3) across aligned + unaligned lengths."""
    checks: list[dict] = []
    for n, n_valid in ((128, 112), (200, 185), (512, 480)):
        g = torch.Generator(device="cpu").manual_seed(5500 + n)
        b, h, d = 64, 4, 32
        q = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        k = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        v = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        bias = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
        seq_mask = torch.arange(n, device=device) < n_valid
        key_mask = seq_mask[None].expand(b, n).contiguous()

        pb_ref = pack_u4_max_1x32(bias, valid_k=seq_mask)
        pb_tri = pack_u4_max_1x32_triton(bias, valid_k=seq_mask)
        rec_ref = unpack_u4_max_1x32(pb_ref)
        rec_tri = unpack_u4_max_1x32(pb_tri)
        pack_diff = (rec_tri[:, :n_valid, :n_valid] - rec_ref[:, :n_valid, :n_valid]).abs()
        pack_rel = float(pack_diff.norm().item() / rec_ref[:, :n_valid, :n_valid].norm().clamp_min(1e-12).item())
        pack_pass = bool(torch.isfinite(rec_tri).all() and pack_rel < 0.015)
        checks.append({"n": n, "n_valid": n_valid, "check": "triton_pack_vs_ref", "rel_l2": round(pack_rel, 6), "pass": pack_pass})
        if not pack_pass:
            raise RuntimeError(f"Level-1 packer check FAILED for n={n}: rel={pack_rel}")

        out_ref = reference_attention(
            q, k, v, bias=rec_tri[None].expand(b, h, n, n), key_mask=key_mask, mask_mode="where",
        )
        for rows in (1, 2, 3):
            out_tri = triattn_u4max_attention(q, k, v, pb_tri, key_mask=key_mask, rows=rows, backend="triton")
            torch.cuda.synchronize(device)
            diff = (out_tri.float()[:, :, :n_valid] - out_ref.float()[:, :, :n_valid]).abs()
            rel = float(diff.norm().item() / out_ref.float()[:, :, :n_valid].norm().clamp_min(1e-12).item())
            mx = float(diff.max().item())
            passed = bool(torch.isfinite(out_tri).all() and rel < 0.015 and mx < 0.05)
            checks.append({
                "n": n, "n_valid": n_valid, "check": f"triattn_u4max_r{rows}",
                "rel_l2": round(rel, 6), "max_abs": round(mx, 6), "pass": passed,
            })
            if not passed:
                raise RuntimeError(f"Level-1 TriAttn check FAILED for n={n} r={rows}: rel={rel} max={mx}")
    return checks


def bench_triattn_u4max(
    sizes: list[int],
    *,
    device: torch.device,
    repeats: int,
    band_rows: int = 128,
    num_head: int = 4,
    head_dim: int = 32,
) -> list[dict]:
    """Paired alternating full-N banded TriAttn timing (BF16 vs fused Triton u4_max R=1,2,3)."""
    rows_out: list[dict] = []
    for n in sizes:
        n_bands = math.ceil(n / band_rows)
        g = torch.Generator(device="cpu").manual_seed(5550 + n)
        # Allocate one band of q, k, v [band_rows, H=4, N, D=32] (exact StreamFold banded TriAttn pattern)
        q = (torch.randn((band_rows, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        k = (torch.randn((band_rows, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        v = (torch.randn((band_rows, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        key_mask = torch.ones((band_rows, n), device=device, dtype=torch.bool)
        bias_bf16 = (torch.randn((num_head, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
        pb_u4 = pack_u4_max_1x32_triton(bias_bf16)

        # Warm up every variant once before timed rounds
        _ = pack_u4_max_1x32_triton(bias_bf16)
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(band_rows, num_head, n, n), key_mask=key_mask, mask_mode="where", backend="triton", batch_group=8)
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(band_rows, num_head, n, n), key_mask=key_mask, mask_mode="where", backend="triton", rows=2, num_warps=4, batch_group=8)
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(band_rows, num_head, n, n), key_mask=key_mask, mask_mode="where", backend="triton", rows=3, num_warps=8, batch_group=8)
        for r_val in (1, 2, 3):
            _ = triattn_u4max_attention(q, k, v, pb_u4, key_mask=key_mask, rows=r_val, batch_group=8, backend="triton")
        torch.cuda.synchronize(device)

        timings: dict[str, list[float]] = {
            "pack_u4max_only": [],
            "bf16_flash_default": [],
            "bf16_flash_rows2": [],
            "bf16_flash_rows3": [],
            "u4max_r1_kern": [],
            "u4max_r2_kern": [],
            "u4max_r3_kern": [],
        }
        variants = list(timings.keys())

        # Stream full N rows across n_bands per timed repeat (exact full-grid TriAttn attention cost)
        for rep in range(repeats):
            order = variants if (rep % 2 == 0) else list(reversed(variants))
            for name in order:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                if name == "pack_u4max_only":
                    _ = pack_u4_max_1x32_triton(bias_bf16)
                elif name == "bf16_flash_default":
                    for _ in range(n_bands):
                        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(band_rows, num_head, n, n), key_mask=key_mask, mask_mode="where", backend="triton", batch_group=8)
                elif name == "bf16_flash_rows2":
                    for _ in range(n_bands):
                        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(band_rows, num_head, n, n), key_mask=key_mask, mask_mode="where", backend="triton", rows=2, num_warps=4, batch_group=8)
                elif name == "bf16_flash_rows3":
                    for _ in range(n_bands):
                        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(band_rows, num_head, n, n), key_mask=key_mask, mask_mode="where", backend="triton", rows=3, num_warps=8, batch_group=8)
                elif name == "u4max_r1_kern":
                    for _ in range(n_bands):
                        _ = triattn_u4max_attention(q, k, v, pb_u4, key_mask=key_mask, rows=1, batch_group=8, backend="triton")
                elif name == "u4max_r2_kern":
                    for _ in range(n_bands):
                        _ = triattn_u4max_attention(q, k, v, pb_u4, key_mask=key_mask, rows=2, batch_group=8, backend="triton")
                elif name == "u4max_r3_kern":
                    for _ in range(n_bands):
                        _ = triattn_u4max_attention(q, k, v, pb_u4, key_mask=key_mask, rows=3, batch_group=8, backend="triton")
                torch.cuda.synchronize(device)
                timings[name].append((time.perf_counter() - t0) * 1000.0)

        st = {k_name: _stats_ms(v_list) for k_name, v_list in timings.items()}
        pack_ms = st["pack_u4max_only"]["median_ms"]
        best_bf16_ms = min(
            st["bf16_flash_default"]["median_ms"],
            st["bf16_flash_rows2"]["median_ms"],
            st["bf16_flash_rows3"]["median_ms"],
        )
        best_u4_e2e_ms = min(
            st["u4max_r1_kern"]["median_ms"],
            st["u4max_r2_kern"]["median_ms"],
            st["u4max_r3_kern"]["median_ms"],
        ) + pack_ms

        rows_out.append({
            "n": n,
            "n_bands": n_bands,
            "band_rows": band_rows,
            "bias_mib": {
                "bf16": round(bias_bf16.nbytes / (1024**2), 2),
                "u4_max": round(pb_u4.nbytes / (1024**2), 2),
                "compression_x": round(bias_bf16.nbytes / max(pb_u4.nbytes, 1), 2),
            },
            "full_n_ms": st,
            "summary": {
                "pack_ms": round(pack_ms, 3),
                "best_bf16_ms": round(best_bf16_ms, 3),
                "best_u4_plus_pack_ms": round(best_u4_e2e_ms, 3),
                "u4_r1_e2e_vs_bf16_default_x": round(st["bf16_flash_default"]["median_ms"] / (st["u4max_r1_kern"]["median_ms"] + pack_ms), 3),
                "u4_r2_e2e_vs_bf16_default_x": round(st["bf16_flash_default"]["median_ms"] / (st["u4max_r2_kern"]["median_ms"] + pack_ms), 3),
                "u4_r3_e2e_vs_bf16_default_x": round(st["bf16_flash_default"]["median_ms"] / (st["u4max_r3_kern"]["median_ms"] + pack_ms), 3),
                "best_u4_e2e_vs_best_bf16_x": round(best_bf16_ms / max(best_u4_e2e_ms, 1e-9), 3),
            },
        })
        del q, k, v, key_mask, bias_bf16, pb_u4
        torch.cuda.empty_cache()

    return rows_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("bench", "dry-run"), default="bench")
    ap.add_argument("--sizes", type=str, default="2048,4096,8064")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(5500)
        b, h, n, d = 8, 4, 64, 32
        q = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        k = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        v = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.0
        pb = pack_u4_max_1x32(bias)
        out = triattn_u4max_attention(q, k, v, pb, rows=2, backend="torch")
        payload = {
            "gate": "gate55_triattn_u4max_kernel",
            "mode": "dry-run",
            "commit": commit,
            "u4_bytes": pb.nbytes,
            "bf16_bytes": bias.nbytes,
            "finite": bool(torch.isfinite(out).all()),
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 55 dry-run] ok u4={pb.nbytes}B bf16={bias.nbytes}B")
        return 0

    device = torch.device("cuda")
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()

    print(f"[Gate 55] running Level-1 TriAttn u4_max verification on {gpu_info.get('gpu_name')} ...", flush=True)
    l1_checks = verify_level1_triattn_gpu(device)
    for c in l1_checks:
        print(f"  L1 n={c['n']:4d} {c['check']:22s} rel={c['rel_l2']:.6f} pass={c['pass']}", flush=True)

    print(f"\n[Gate 55] running paired Level-4 full-N banded TriAttn timing for N={sizes} (repeats={args.repeats}) ...", flush=True)
    bench_rows = bench_triattn_u4max(sizes, device=device, repeats=args.repeats)

    payload = {
        "gate": "gate55_triattn_u4max_kernel",
        "mode": "bench",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_info": cpu_info,
        "gpu_hw_state": gpu_info,
        "level1_checks": l1_checks,
        "bench_rows": bench_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for r in bench_rows:
        fm = r["full_n_ms"]
        sm = r["summary"]
        bm = r["bias_mib"]
        print(
            f"\n  N={r['n']:4d} (bias MiB: BF16={bm['bf16']} u4_max={bm['u4_max']} [{bm['compression_x']}x], pack={sm['pack_ms']:.2f}ms)\n"
            f"    BF16 ms  : def={fm['bf16_flash_default']['median_ms']:.2f} r2={fm['bf16_flash_rows2']['median_ms']:.2f} r3={fm['bf16_flash_rows3']['median_ms']:.2f}\n"
            f"    u4_max ms: r1={fm['u4max_r1_kern']['median_ms']:.2f} r2={fm['u4max_r2_kern']['median_ms']:.2f} r3={fm['u4max_r3_kern']['median_ms']:.2f}\n"
            f"    e2e (+pk): r1/def={sm['u4_r1_e2e_vs_bf16_default_x']}x r2/def={sm['u4_r2_e2e_vs_bf16_default_x']}x "
            f"r3/def={sm['u4_r3_e2e_vs_bf16_default_x']}x best_u4/best_bf16={sm['best_u4_e2e_vs_best_bf16_x']}x",
            flush=True,
        )

    print(f"\n=== Gate 55 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
