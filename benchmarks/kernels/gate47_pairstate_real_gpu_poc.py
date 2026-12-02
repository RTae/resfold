"""Gate 47: Real-GPU Kernel Speedup & Memory Proof-of-Concept on Blackwell RTX PRO 6000 (SM120).

Proves Level-4 deployment benefit (real GPU wall-clock speedups + real GPU VRAM reduction, NOT fake quant)
for PairState's Space (SymTile 6.0 b/entry upper-triangle S_8b + A_4b) + Time (fused sub-16-bit NVFP4 / INT8 / FP8)
kernels without editing src/:

  1. Real Triton SymTile + Sub-16-Bit Triangle Attention (72.2% of AF3 Pairformer block time at N=4096):
     - baseline_bf16_rows3         : StreamFold's production BF16 _flash_fwd_rows (R=3, G=8, 64x64)
     - dense_int8_rows3_e2e/_kern  : Native SM120 INT8 QK^T (s8*s8->s32) + INT8 PV (s8*s8->s32) w/ per-(b,h) scale
     - dense_fp8_rows3_e2e/_kern   : Native SM120 FP8 E4M3 QK^T & PV (64x64) w/ per-(b,h) scale
     - dense_fp8_k128_e2e/_kern    : Native SM120 FP8 E4M3 QK^T & PV (64x128, half softmax rescales)
     - symtile_notrans_bf16/int8/fp8 : Zero-tl.trans, zero-tl.interleave in-kernel SymTile unpack
     - symtile_amort_fp8/int8_e2e  : Persistent SymTile VRAM (2.42x smaller) + 1-pass Triton unpack amortized
                                     across full N-row TriAttn (plus unamortized single-band timing)

  2. Real Fused Triton Dynamic-Quantize + Native SM120 NVFP4 & INT8 TriMul Contraction (21.9% of block time):
     - baseline_bf16_mm            : torch.mm BF16 (and BF16 sigmoid-gate + torch.mm)
     - fused_int8_e2e              : 1-pass Triton BF16->INT8 + torch._int_mm + fused dequant
     - fused_nvfp4_e2e             : 1-pass Triton BF16->NVFP4 (E2M1 + SWIZZLE_32_4_4) + F.scaled_mm
     - fused_gate_nvfp4_e2e        : 1-pass Triton (a * sigmoid(g)) -> NVFP4 E2M1 + SWIZZLE_32_4_4 + F.scaled_mm
     Sweeps band M in {256, 512, 1024, 4096} at N=4096 plus band=256 at N=6528.

  3. Real GPU Allocated Memory Proof (N=2048, 4096, 8192):
     Measures actual simultaneous torch.cuda.memory_allocated() for full AF3 2D state
     (Z [N,N,128] + TriAttn B [4,N,N] + 24-block Diffusion L [24,16,N,N]) in BF16 vs real packed SymTileTensor.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy.gate46_poc_probe import SymTileTensor, pack_symtile  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402

GIB = 2**30
MIB = 2**20
LOG2_E_VAL = 1.4426950408889634


# ------------------------------------------------------------------ Exact FP4 E2M1 & SWIZZLE_32_4_4 Reference Helpers


def swizzle_32_4_4_ref(scales: torch.Tensor) -> torch.Tensor:
    """Reference cuBLASLt SWIZZLE_32_4_4 layout for a ``[M, K_s]`` block-scale tensor (M % 128 == 0, K_s % 4 == 0)."""
    m, ks = scales.shape
    if m % 128 != 0 or ks % 4 != 0:
        raise ValueError(f"SWIZZLE_32_4_4 requires M%128==0 and K_s%4==0, got {(m, ks)}")
    return scales.view(m // 128, 4, 32, ks // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(m, ks)


def quant_e2m1_nibbles_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference BF16/FP32 -> packed FP4 E2M1 nibbles + FP8 E4M3 1x16 scales (CPU/GPU testable)."""
    m, k = x.shape
    if k % 16 != 0:
        raise ValueError(f"K={k} must be a multiple of 16 for NVFP4 1x16")
    g = x.float().view(m, k // 16, 16)
    amax = g.abs().amax(dim=-1)
    s_f32 = (amax / 6.0).clamp_min(1e-6)
    s_fp8 = s_f32.to(torch.float8_e4m3fn)
    s_eff = s_fp8.float().clamp_min(1e-12)
    v = g / s_eff.unsqueeze(-1)
    a = v.abs()
    code = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a >= 5.00).to(torch.uint8)
    )
    nib = code | ((v < 0.0).to(torch.uint8) << 3)
    nib_pairs = nib.view(m, k // 2, 2)
    packed = (nib_pairs[..., 0] | (nib_pairs[..., 1] << 4)).contiguous()
    return packed, s_fp8.contiguous()


def dequant_e2m1_nibbles_ref(packed: torch.Tensor, s_fp8: torch.Tensor) -> torch.Tensor:
    """Exact inverse of quant_e2m1_nibbles_ref for numerical verification."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device, dtype=torch.float32)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    nibs = torch.stack((lo, hi), dim=-1).view(packed.shape[0], packed.shape[1] * 2)
    mag = lut[(nibs & 0x07).long()]
    sign = torch.where((nibs & 0x08) != 0, -1.0, 1.0)
    vals = (mag * sign).view(packed.shape[0], -1, 16) * s_fp8.float().unsqueeze(-1)
    return vals.view(packed.shape[0], -1)


# ------------------------------------------------------------------ Triton Kernels (Imported Only on CUDA)


def _build_triton_kernels():
    import triton
    import triton.language as tl

    LOG2_E = tl.constexpr(LOG2_E_VAL)

    @triton.jit
    def _fused_quant_int8_row_kernel(
        X_ptr, Q_ptr, S_ptr,
        M, K,
        sx0, sx1, sq0, sq1,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        amax = tl.zeros((), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            x = tl.load(X_ptr + row * sx0 + offs_k * sx1, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
        scale = tl.where(amax > 0.0, amax / 127.0, 1.0)
        inv_s = 1.0 / scale
        tl.store(S_ptr + row, scale)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            x = tl.load(X_ptr + row * sx0 + offs_k * sx1, mask=mask, other=0.0).to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(x * inv_s)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(Q_ptr + row * sq0 + offs_k * sq1, q, mask=mask)

    @triton.jit
    def _fused_dequant_int32_to_bf16_kernel(
        C_ptr, SA_ptr, SB_ptr, OUT_ptr,
        M, N,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        c = tl.load(C_ptr + rm[:, None] * N + rn[None, :], mask=mask, other=0).to(tl.float32)
        sa = tl.load(SA_ptr + rm, mask=rm < M, other=1.0)
        sb = tl.load(SB_ptr + rn, mask=rn < N, other=1.0)
        out = (c * sa[:, None] * sb[None, :]).to(tl.bfloat16)
        tl.store(OUT_ptr + rm[:, None] * N + rn[None, :], out, mask=mask)

    @triton.jit
    def _fused_quant_nvfp4_swz_kernel(
        X_ptr, G_ptr, P_ptr, S_swz_ptr,
        M, K, K_s,
        BLOCK_M: tl.constexpr, BLOCK_G: tl.constexpr,
        FUSE_SIGMOID_GATE: tl.constexpr,
    ):
        """1-pass fused BF16 (optionally * sigmoid(G)) -> packed NVFP4 E2M1 (uint8) + SWIZZLE_32_4_4 FP8 scales."""
        pm = tl.program_id(0)
        pg = tl.program_id(1)
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rg = pg * BLOCK_G + tl.arange(0, BLOCK_G)
        m_valid = rm < M
        g_valid = rg < K_s

        offs_p = tl.arange(0, 8)
        base_k = rg[None, :, None] * 16 + offs_p[None, None, :] * 2
        idx_even = rm[:, None, None] * K + base_k
        idx_odd = idx_even + 1
        mask_3d = m_valid[:, None, None] & g_valid[None, :, None]
        x_ev = tl.load(X_ptr + idx_even, mask=mask_3d, other=0.0).to(tl.float32)
        x_od = tl.load(X_ptr + idx_odd, mask=mask_3d, other=0.0).to(tl.float32)
        if FUSE_SIGMOID_GATE:
            g_ev = tl.load(G_ptr + idx_even, mask=mask_3d, other=0.0).to(tl.float32)
            g_od = tl.load(G_ptr + idx_odd, mask=mask_3d, other=0.0).to(tl.float32)
            x_ev = x_ev * tl.sigmoid(g_ev)
            x_od = x_od * tl.sigmoid(g_od)

        amax = tl.maximum(tl.max(tl.abs(x_ev), axis=2), tl.max(tl.abs(x_od), axis=2))
        s_f32 = tl.maximum(amax / 6.0, 1e-6)
        s_fp8 = s_f32.to(tl.float8e4nv)
        inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)

        v_ev = x_ev * inv_s[:, :, None]
        a_ev = tl.abs(v_ev)
        c_ev = (
            (a_ev >= 0.25).to(tl.uint8)
            + (a_ev >= 0.75).to(tl.uint8)
            + (a_ev >= 1.25).to(tl.uint8)
            + (a_ev >= 1.75).to(tl.uint8)
            + (a_ev >= 2.50).to(tl.uint8)
            + (a_ev >= 3.50).to(tl.uint8)
            + (a_ev >= 5.00).to(tl.uint8)
        )
        n_ev = c_ev | ((v_ev < 0.0).to(tl.uint8) << 3)

        v_od = x_od * inv_s[:, :, None]
        a_od = tl.abs(v_od)
        c_od = (
            (a_od >= 0.25).to(tl.uint8)
            + (a_od >= 0.75).to(tl.uint8)
            + (a_od >= 1.25).to(tl.uint8)
            + (a_od >= 1.75).to(tl.uint8)
            + (a_od >= 2.50).to(tl.uint8)
            + (a_od >= 3.50).to(tl.uint8)
            + (a_od >= 5.00).to(tl.uint8)
        )
        n_od = c_od | ((v_od < 0.0).to(tl.uint8) << 3)

        packed = n_ev | (n_od << 4)
        idx_out = rm[:, None, None] * (K // 2) + rg[None, :, None] * 8 + offs_p[None, None, :]
        tl.store(P_ptr + idx_out, packed, mask=mask_3d)

        r_outer = rm // 128
        r_inner = rm % 128
        r_4 = r_inner // 32
        r_32 = r_inner % 32
        c_outer = rg // 4
        c_4 = rg % 4
        ks4 = K_s // 4
        swz_idx = (
            (((r_outer[:, None] * ks4 + c_outer[None, :]) * 32 + r_32[:, None]) * 4 + r_4[:, None]) * 4
            + c_4[None, :]
        )
        tl.store(S_swz_ptr + swz_idx, s_fp8, mask=m_valid[:, None] & g_valid[None, :])

    # ---------- Zero-tl.trans, Zero-tl.interleave SymTile Upper-Triangle Bias Loader ----------

    @triton.jit
    def _load_symtile_bias_notrans(
        S_Q, S_SC, A_PK, A_SC,
        h, pid_q, pid_k, NT,
        s_sh, s_su, s_sr, s_sc,
        ss_sh, ss_su, ss_sr, ss_sg,
        a_sh, a_su, a_sr, a_sc,
        as_sh, as_su, as_sr, as_sg,
    ):
        """Zero-tl.trans, zero-tl.interleave 64x64 SymTile loader (swaps pointer offsets for lower triangle)."""
        lo = tl.minimum(pid_q, pid_k)
        hi = tl.maximum(pid_q, pid_k)
        u_idx = lo * NT - (lo * (lo - 1)) // 2 + (hi - lo)
        r = tl.arange(0, 64)
        c = tl.arange(0, 64)
        r2 = tl.broadcast_to(r[:, None], [64, 64])
        c2 = tl.broadcast_to(c[None, :], [64, 64])

        if pid_q < pid_k:
            tr = r2
            tc = c2
            a_sign = tl.full([64, 64], 1.0, tl.float32)
        else:
            if pid_q > pid_k:
                tr = c2
                tc = r2
                a_sign = tl.full([64, 64], -1.0, tl.float32)
            else:
                tr = tl.minimum(r2, c2)
                tc = tl.maximum(r2, c2)
                a_sign = tl.where(r2 < c2, 1.0, tl.where(r2 > c2, -1.0, 0.0))

        base_s = h * s_sh + u_idx * s_su
        base_ss = h * ss_sh + u_idx * ss_su
        base_a = h * a_sh + u_idx * a_su
        base_as = h * as_sh + u_idx * as_su

        s_q = tl.load(S_Q + base_s + tr * s_sr + tc * s_sc).to(tl.float32)
        s_sc_v = tl.load(S_SC + base_ss + tr * ss_sr + (tc // 32) * ss_sg).to(tl.float32)
        pk = tl.load(A_PK + base_a + tr * a_sr + (tc // 2) * a_sc)
        a_q = (((pk >> ((tc & 1) * 4)) & 0x0F).to(tl.int16) - 7).to(tl.float32)
        a_sc_v = tl.load(A_SC + base_as + tr * as_sr + (tc // 32) * as_sg).to(tl.float32)
        return s_q * s_sc_v + (a_q * a_sc_v) * a_sign

    @triton.jit
    def _unpack_symtile_grid_kernel(
        S_Q, S_SC, A_PK, A_SC, OUT_B,
        NT,
        s_sh, s_su, s_sr, s_sc,
        ss_sh, ss_su, ss_sr, ss_sg,
        a_sh, a_su, a_sr, a_sc,
        as_sh, as_su, as_sr, as_sg,
        ob_sh, ob_sr, ob_sc,
    ):
        """1-pass Triton unpack of SymTile -> BF16 [H, N, N]; each CTA reads ONE upper-tri tile & writes its mirror pair!"""
        pid_u = tl.program_id(0)
        h = tl.program_id(1)
        # Map pid_u in [0, NT*NT) -> (ti, tj); skip strictly lower triangle so each upper-tri tile loads ONCE!
        ti = pid_u // NT
        tj = pid_u - ti * NT
        if ti > tj:
            return
        u_idx = ti * NT - (ti * (ti - 1)) // 2 + (tj - ti)
        r = tl.arange(0, 64)
        c = tl.arange(0, 64)
        half_idx = c // 32

        s_q = tl.load(S_Q + h * s_sh + u_idx * s_su + r[:, None] * s_sr + c[None, :] * s_sc).to(tl.float32)
        s_sc_v = tl.load(S_SC + h * ss_sh + u_idx * ss_su + r[:, None] * ss_sr + half_idx[None, :] * ss_sg).to(tl.float32)
        s_val = s_q * s_sc_v

        pk = tl.load(A_PK + h * a_sh + u_idx * a_su + r[:, None] * a_sr + (c[None, :] // 2) * a_sc)
        a_q = (((pk >> ((c[None, :] & 1) * 4)) & 0x0F).to(tl.int16) - 7).to(tl.float32)
        a_sc_v = tl.load(A_SC + h * as_sh + u_idx * as_su + r[:, None] * as_sr + half_idx[None, :] * as_sg).to(tl.float32)
        a_val = a_q * a_sc_v

        r_out = ti * 64 + r
        c_out = tj * 64 + c
        if ti < tj:
            up = (s_val + a_val).to(tl.bfloat16)
            dn = tl.trans((s_val - a_val).to(tl.bfloat16))
            tl.store(OUT_B + h * ob_sh + r_out[:, None] * ob_sr + c_out[None, :] * ob_sc, up)
            tl.store(OUT_B + h * ob_sh + c_out[:, None] * ob_sr + r_out[None, :] * ob_sc, dn)
        else:
            triu = r[:, None] <= c[None, :]
            strict = r[:, None] < c[None, :]
            s_sym = tl.where(triu, s_val, tl.trans(s_val))
            a_anti = tl.where(strict, a_val, -tl.trans(a_val))
            a_anti = tl.where(r[:, None] == c[None, :], 0.0, a_anti)
            tl.store(OUT_B + h * ob_sh + r_out[:, None] * ob_sr + c_out[None, :] * ob_sc, (s_sym + a_anti).to(tl.bfloat16))

    # ---------- Fast Per-(B,H) Scalar Quantizers (ZERO Inner-Loop Dequant Muls in TriAttn!) ----------

    @triton.jit
    def _quant_qkv_bh_int8_kernel(
        Q_ptr, K_ptr, V_ptr,
        Qq_ptr, Kq_ptr, Vq_ptr, QKS_ptr, VS_ptr,
        N, scale_qk, D: tl.constexpr,
    ):
        """Quantize Q, K, V per (b, h) slice to INT8 with ONE fused scalar QK scale & ONE V scale (0 inner-loop muls!)."""
        pid_bh = tl.program_id(0)
        offs_d = tl.arange(0, D)
        base_bh = pid_bh * N * D
        q_amax = tl.zeros((), dtype=tl.float32)
        k_amax = tl.zeros((), dtype=tl.float32)
        v_amax = tl.zeros((), dtype=tl.float32)
        for n0 in range(0, N, 64):
            rn = n0 + tl.arange(0, 64)
            idx = base_bh + rn[:, None] * D + offs_d[None, :]
            q = tl.load(Q_ptr + idx).to(tl.float32)
            k = tl.load(K_ptr + idx).to(tl.float32)
            v = tl.load(V_ptr + idx).to(tl.float32)
            q_amax = tl.maximum(q_amax, tl.max(tl.abs(q)))
            k_amax = tl.maximum(k_amax, tl.max(tl.abs(k)))
            v_amax = tl.maximum(v_amax, tl.max(tl.abs(v)))

        qs = tl.maximum(q_amax / 127.0, 1e-12)
        ks = tl.maximum(k_amax / 127.0, 1e-12)
        vs = tl.maximum(v_amax / 127.0, 1e-12)
        tl.store(QKS_ptr + pid_bh, qs * ks * scale_qk * LOG2_E)
        tl.store(VS_ptr + pid_bh, vs / 127.0)
        iq, ik, iv = 1.0 / qs, 1.0 / ks, 1.0 / vs
        for n0 in range(0, N, 64):
            rn = n0 + tl.arange(0, 64)
            idx = base_bh + rn[:, None] * D + offs_d[None, :]
            q = tl.load(Q_ptr + idx).to(tl.float32)
            k = tl.load(K_ptr + idx).to(tl.float32)
            v = tl.load(V_ptr + idx).to(tl.float32)
            tl.store(Qq_ptr + idx, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(q * iq), -127.0), 127.0).to(tl.int8))
            tl.store(Kq_ptr + idx, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(k * ik), -127.0), 127.0).to(tl.int8))
            tl.store(Vq_ptr + idx, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v * iv), -127.0), 127.0).to(tl.int8))

    @triton.jit
    def _quant_qkv_bh_fp8_kernel(
        Q_ptr, K_ptr, V_ptr,
        Qq_ptr, Kq_ptr, Vq_ptr, QKS_ptr, VS_ptr,
        N, scale_qk, D: tl.constexpr,
    ):
        """Quantize Q, K, V per (b, h) slice to FP8 E4M3 with ONE scalar QK scale & ONE V scale."""
        pid_bh = tl.program_id(0)
        offs_d = tl.arange(0, D)
        base_bh = pid_bh * N * D
        q_amax = tl.zeros((), dtype=tl.float32)
        k_amax = tl.zeros((), dtype=tl.float32)
        v_amax = tl.zeros((), dtype=tl.float32)
        for n0 in range(0, N, 64):
            rn = n0 + tl.arange(0, 64)
            idx = base_bh + rn[:, None] * D + offs_d[None, :]
            q = tl.load(Q_ptr + idx).to(tl.float32)
            k = tl.load(K_ptr + idx).to(tl.float32)
            v = tl.load(V_ptr + idx).to(tl.float32)
            q_amax = tl.maximum(q_amax, tl.max(tl.abs(q)))
            k_amax = tl.maximum(k_amax, tl.max(tl.abs(k)))
            v_amax = tl.maximum(v_amax, tl.max(tl.abs(v)))

        qs = tl.maximum(q_amax / 448.0, 1e-12)
        ks = tl.maximum(k_amax / 448.0, 1e-12)
        vs = tl.maximum(v_amax / 448.0, 1e-12)
        tl.store(QKS_ptr + pid_bh, qs * ks * scale_qk * LOG2_E)
        tl.store(VS_ptr + pid_bh, vs)
        iq, ik, iv = 1.0 / qs, 1.0 / ks, 1.0 / vs
        for n0 in range(0, N, 64):
            rn = n0 + tl.arange(0, 64)
            idx = base_bh + rn[:, None] * D + offs_d[None, :]
            q = tl.load(Q_ptr + idx).to(tl.float32)
            k = tl.load(K_ptr + idx).to(tl.float32)
            v = tl.load(V_ptr + idx).to(tl.float32)
            tl.store(Qq_ptr + idx, (q * iq).to(tl.float8e4nv))
            tl.store(Kq_ptr + idx, (k * ik).to(tl.float8e4nv))
            tl.store(Vq_ptr + idx, (v * iv).to(tl.float8e4nv))

    # ---------- Grouped Program Helper & Dense / SymTile Sub-16-Bit Flash Rows Kernels ----------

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
    def _step_bf16(q, m_i, l_i, acc, bias_log2, K, V, b, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qk_s):
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd)
        s = tl.dot(q, tl.trans(k)) * qk_s + bias_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        return m_new, l_i, acc

    @triton.jit
    def _step_int8_scalar(q, qk_s, m_i, l_i, acc, bias_log2, K, V, b, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd):
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * qk_s + bias_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        p_i8 = (p * 127.0 + 0.5).to(tl.int8)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd)
        acc = acc * alpha[:, None] + tl.dot(p_i8, v, out_dtype=tl.int32).to(tl.float32)
        return m_new, l_i, acc

    @triton.jit
    def _step_fp8_scalar(q, qk_s, m_i, l_i, acc, bias_log2, K, V, b, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd):
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd)
        s = tl.dot(q, tl.trans(k)) * qk_s + bias_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), v)
        return m_new, l_i, acc

    @triton.jit
    def _step_bf16_diag(q, m_i, l_i, acc, bias_log2, K, V, b, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qk_s, NO_EXP2: tl.constexpr):
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd)
        s = tl.dot(q, tl.trans(k)) * qk_s + bias_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        if NO_EXP2:
            p = (s - m_new[:, None]) * 0.01 + 1.0
            alpha = tl.full([64], 1.0, tl.float32)
        else:
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        return m_new, l_i, acc

    @triton.jit
    def _step_fp8_diag(q, qk_s, m_i, l_i, acc, bias_log2, K, V, b, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, NO_EXP2: tl.constexpr):
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd)
        s = tl.dot(q, tl.trans(k)) * qk_s + bias_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        if NO_EXP2:
            p = (s - m_new[:, None]) * 0.01 + 1.0
            alpha = tl.full([64], 1.0, tl.float32)
        else:
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), v)
        return m_new, l_i, acc

    @triton.jit(do_not_specialize=["B", "G"])
    def _dense_sub16_flash_rows3(
        Q, K, V, QKS, VS, BIAS, OUT,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        sbh, sbq, sbk,
        sob, soh, sot, sod,
        H, N, B, G,
        D: tl.constexpr, BLOCK_K: tl.constexpr, MODE: tl.constexpr,  # 0=BF16, 1=INT8, 2=FP8
        PRE_LOG2: tl.constexpr, NO_EXP2: tl.constexpr,
    ):
        """Native SM120 BF16 / INT8 / FP8 TriAttn (R=3, G=8) reading BF16 bias (dense or amortized SymTile unpack)."""
        pid_q, b0, count, h = _program_rows_grouped(H, B, G, N, 64, 3)
        offs_q = pid_q * 64 + tl.arange(0, 64)
        offs_d = tl.arange(0, D)
        b1 = b0 + tl.minimum(count - 1, 1)
        b2 = b0 + tl.minimum(count - 1, 2)

        q0 = tl.load(Q + b0 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        q1 = tl.load(Q + b1 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        q2 = tl.load(Q + b2 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        qks0 = tl.load(QKS + b0 * H + h)
        qks1 = tl.load(QKS + b1 * H + h)
        qks2 = tl.load(QKS + b2 * H + h)

        m0 = tl.full([64], float("-inf"), tl.float32)
        l0 = tl.zeros([64], tl.float32)
        acc0 = tl.zeros([64, D], tl.float32)
        m1 = tl.full([64], float("-inf"), tl.float32)
        l1 = tl.zeros([64], tl.float32)
        acc1 = tl.zeros([64, D], tl.float32)
        m2 = tl.full([64], float("-inf"), tl.float32)
        l2 = tl.zeros([64], tl.float32)
        acc2 = tl.zeros([64, D], tl.float32)

        for start in range(0, N, BLOCK_K):
            offs_k = start + tl.arange(0, BLOCK_K)
            b_raw = tl.load(BIAS + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk).to(tl.float32)
            bias_log2 = b_raw if PRE_LOG2 else (b_raw * LOG2_E)
            if MODE == 0:
                m0, l0, acc0 = _step_bf16_diag(q0, m0, l0, acc0, bias_log2, K, V, b0, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qks0, NO_EXP2)
                m1, l1, acc1 = _step_bf16_diag(q1, m1, l1, acc1, bias_log2, K, V, b1, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qks1, NO_EXP2)
                m2, l2, acc2 = _step_bf16_diag(q2, m2, l2, acc2, bias_log2, K, V, b2, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qks2, NO_EXP2)
            elif MODE == 1:
                m0, l0, acc0 = _step_int8_scalar(q0, qks0, m0, l0, acc0, bias_log2, K, V, b0, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
                m1, l1, acc1 = _step_int8_scalar(q1, qks1, m1, l1, acc1, bias_log2, K, V, b1, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
                m2, l2, acc2 = _step_int8_scalar(q2, qks2, m2, l2, acc2, bias_log2, K, V, b2, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
            else:
                m0, l0, acc0 = _step_fp8_diag(q0, qks0, m0, l0, acc0, bias_log2, K, V, b0, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, NO_EXP2)
                m1, l1, acc1 = _step_fp8_diag(q1, qks1, m1, l1, acc1, bias_log2, K, V, b1, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, NO_EXP2)
                m2, l2, acc2 = _step_fp8_diag(q2, qks2, m2, l2, acc2, bias_log2, K, V, b2, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, NO_EXP2)

        vs0 = tl.load(VS + b0 * H + h)
        tl.store(OUT + b0 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, ((acc0 / l0[:, None]) * vs0).to(tl.bfloat16))
        if count > 1:
            vs1 = tl.load(VS + b1 * H + h)
            tl.store(OUT + b1 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, ((acc1 / l1[:, None]) * vs1).to(tl.bfloat16))
        if count > 2:
            vs2 = tl.load(VS + b2 * H + h)
            tl.store(OUT + b2 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, ((acc2 / l2[:, None]) * vs2).to(tl.bfloat16))

    @triton.jit(do_not_specialize=["B", "G"])
    def _symtile_notrans_flash_rows3(
        Q, K, V, QKS, VS, S_Q, S_SC, A_PK, A_SC, OUT,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        s_sh, s_su, s_sr, s_sc,
        ss_sh, ss_su, ss_sr, ss_sg,
        a_sh, a_su, a_sr, a_sc,
        as_sh, as_su, as_sr, as_sg,
        sob, soh, sot, sod,
        H, N, NT, scale, B, G,
        D: tl.constexpr, MODE: tl.constexpr,  # 0=BF16, 1=INT8, 2=FP8
    ):
        """Zero-tl.trans, zero-tl.interleave in-kernel SymTile TriAttn (BF16 / INT8 / FP8)."""
        pid_q, b0, count, h = _program_rows_grouped(H, B, G, N, 64, 3)
        offs_q = pid_q * 64 + tl.arange(0, 64)
        offs_d = tl.arange(0, D)
        b1 = b0 + tl.minimum(count - 1, 1)
        b2 = b0 + tl.minimum(count - 1, 2)

        q0 = tl.load(Q + b0 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        q1 = tl.load(Q + b1 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        q2 = tl.load(Q + b2 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        if MODE == 0:
            qks0 = scale * LOG2_E
            qks1 = scale * LOG2_E
            qks2 = scale * LOG2_E
        else:
            qks0 = tl.load(QKS + b0 * H + h)
            qks1 = tl.load(QKS + b1 * H + h)
            qks2 = tl.load(QKS + b2 * H + h)

        m0 = tl.full([64], float("-inf"), tl.float32)
        l0 = tl.zeros([64], tl.float32)
        acc0 = tl.zeros([64, D], tl.float32)
        m1 = tl.full([64], float("-inf"), tl.float32)
        l1 = tl.zeros([64], tl.float32)
        acc1 = tl.zeros([64, D], tl.float32)
        m2 = tl.full([64], float("-inf"), tl.float32)
        l2 = tl.zeros([64], tl.float32)
        acc2 = tl.zeros([64, D], tl.float32)

        for pid_k in range(0, NT):
            offs_k = pid_k * 64 + tl.arange(0, 64)
            bias_log2 = _load_symtile_bias_notrans(
                S_Q, S_SC, A_PK, A_SC, h, pid_q, pid_k, NT,
                s_sh, s_su, s_sr, s_sc, ss_sh, ss_su, ss_sr, ss_sg,
                a_sh, a_su, a_sr, a_sc, as_sh, as_su, as_sr, as_sg,
            )
            if MODE == 0:
                m0, l0, acc0 = _step_bf16(q0, m0, l0, acc0, bias_log2, K, V, b0, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qks0)
                m1, l1, acc1 = _step_bf16(q1, m1, l1, acc1, bias_log2, K, V, b1, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qks1)
                m2, l2, acc2 = _step_bf16(q2, m2, l2, acc2, bias_log2, K, V, b2, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qks2)
            elif MODE == 1:
                m0, l0, acc0 = _step_int8_scalar(q0, qks0, m0, l0, acc0, bias_log2, K, V, b0, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
                m1, l1, acc1 = _step_int8_scalar(q1, qks1, m1, l1, acc1, bias_log2, K, V, b1, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
                m2, l2, acc2 = _step_int8_scalar(q2, qks2, m2, l2, acc2, bias_log2, K, V, b2, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
            else:
                m0, l0, acc0 = _step_fp8_scalar(q0, qks0, m0, l0, acc0, bias_log2, K, V, b0, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
                m1, l1, acc1 = _step_fp8_scalar(q1, qks1, m1, l1, acc1, bias_log2, K, V, b1, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)
                m2, l2, acc2 = _step_fp8_scalar(q2, qks2, m2, l2, acc2, bias_log2, K, V, b2, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd)

        vs0 = 1.0 if MODE == 0 else tl.load(VS + b0 * H + h)
        tl.store(OUT + b0 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, ((acc0 / l0[:, None]) * vs0).to(tl.bfloat16))
        if count > 1:
            vs1 = 1.0 if MODE == 0 else tl.load(VS + b1 * H + h)
            tl.store(OUT + b1 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, ((acc1 / l1[:, None]) * vs1).to(tl.bfloat16))
        if count > 2:
            vs2 = 1.0 if MODE == 0 else tl.load(VS + b2 * H + h)
            tl.store(OUT + b2 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, ((acc2 / l2[:, None]) * vs2).to(tl.bfloat16))

    return {
        "quant_int8_row": _fused_quant_int8_row_kernel,
        "dequant_i32_bf16": _fused_dequant_int32_to_bf16_kernel,
        "quant_nvfp4_swz": _fused_quant_nvfp4_swz_kernel,
        "unpack_symtile_grid": _unpack_symtile_grid_kernel,
        "quant_qkv_bh_int8": _quant_qkv_bh_int8_kernel,
        "quant_qkv_bh_fp8": _quant_qkv_bh_fp8_kernel,
        "dense_sub16_rows3": _dense_sub16_flash_rows3,
        "symtile_notrans_rows3": _symtile_notrans_flash_rows3,
    }


# ------------------------------------------------------------------ Paired Timing Helper (Alternating Order!)


def _paired_time_kernels(fns: dict[str, callable], *, warm_iters: int = 4, rounds: int = 8) -> dict[str, dict]:
    """Time multiple GPU callables in alternating round order (forward / reversed) to eliminate thermal drift."""
    names = list(fns.keys())
    for name in names:
        for _ in range(warm_iters):
            fns[name]()
    torch.cuda.synchronize()

    per_name: dict[str, list[float]] = {n: [] for n in names}
    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fns[name]()
            e1.record()
            torch.cuda.synchronize()
            per_name[name].append(e0.elapsed_time(e1))

    out = {}
    base_med = statistics.median(per_name[names[0]])
    for name in names:
        vals = per_name[name]
        med = statistics.median(vals)
        spread_pct = 100.0 * (max(vals) - min(vals)) / max(med, 1e-9)
        out[name] = {
            "median_ms": round(med, 4),
            "min_ms": round(min(vals), 4),
            "max_ms": round(max(vals), 4),
            "spread_pct": round(spread_pct, 2),
            "speedup_vs_baseline": round(base_med / max(med, 1e-9), 3),
            "rounds": rounds,
        }
    return out


# ------------------------------------------------------------------ Benchmark 1: Real SymTile + Sub-16-Bit TriAttn


def _bench_one_triattn_n(kernels: dict, n: int, device: torch.device) -> dict:
    from src.kernels.flash_attention import flash_attention

    band, h, d = 128, 4, 32
    nt = n // 64
    g = torch.Generator(device=device).manual_seed(101 + n)
    q = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    k = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    v = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    raw_b = torch.randn((h, n, n), generator=g, device=device, dtype=torch.float32)
    bias_bf16 = (0.5 * (raw_b + raw_b.transpose(-1, -2)) + 0.06 * 0.5 * (raw_b - raw_b.transpose(-1, -2))).to(torch.bfloat16).contiguous()
    del raw_b
    st_b: SymTileTensor = pack_symtile(bias_bf16, tile_size=64, group_size=32, channels_last=False)

    out_base = torch.empty_like(q)
    out_buf = torch.empty_like(q)
    bias_unpacked = torch.empty_like(bias_bf16)

    q_i8 = torch.empty_like(q, dtype=torch.int8)
    k_i8 = torch.empty_like(k, dtype=torch.int8)
    v_i8 = torch.empty_like(v, dtype=torch.int8)
    qks_i8 = torch.empty((band * h,), device=device, dtype=torch.float32)
    vs_i8 = torch.empty((band * h,), device=device, dtype=torch.float32)

    q_f8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    k_f8 = torch.empty_like(k, dtype=torch.float8_e4m3fn)
    v_f8 = torch.empty_like(v, dtype=torch.float8_e4m3fn)
    qks_f8 = torch.empty((band * h,), device=device, dtype=torch.float32)
    vs_f8 = torch.empty((band * h,), device=device, dtype=torch.float32)
    dummy_s = torch.ones((band * h,), device=device, dtype=torch.float32)

    scale = d**-0.5
    grid_rows3 = (((band + 2) // 3) * h * nt,)
    s_q, a_pk = st_b.s_q, st_b.a_packed
    s_sc_raw, a_sc_raw = st_b.s_scale, st_b.a_scale
    s_sc_l2 = (st_b.s_scale.float() * LOG2_E_VAL).to(torch.float16).contiguous()
    a_sc_l2 = (st_b.a_scale.float() * LOG2_E_VAL).to(torch.float16).contiguous()

    qks_bf_l2 = torch.full((band * h,), scale * LOG2_E_VAL, device=device, dtype=torch.float32)
    bias_unpacked_l2 = torch.empty_like(bias_bf16)

    def run_baseline():
        flash_attention(
            q, k, v, bias=bias_bf16[None].expand(band, h, n, n),
            key_mask=None, mask_mode="where", backend="triton", out=out_base,
            batch_group=8, rows=3,
        )

    def run_baseline_w8():
        flash_attention(
            q, k, v, bias=bias_bf16[None].expand(band, h, n, n),
            key_mask=None, mask_mode="where", backend="triton", out=out_base,
            batch_group=8, rows=3, num_warps=8,
        )

    def run_unpack_symtile():
        kernels["unpack_symtile_grid"][(nt * nt, h)](
            s_q, s_sc_raw, a_pk, a_sc_raw, bias_unpacked, nt,
            *s_q.stride(), *s_sc_raw.stride(), *a_pk.stride(), *a_sc_raw.stride(),
            *bias_unpacked.stride(), num_warps=4,
        )

    def run_unpack_symtile_l2():
        kernels["unpack_symtile_grid"][(nt * nt, h)](
            s_q, s_sc_l2, a_pk, a_sc_l2, bias_unpacked_l2, nt,
            *s_q.stride(), *s_sc_l2.stride(), *a_pk.stride(), *a_sc_l2.stride(),
            *bias_unpacked_l2.stride(), num_warps=4,
        )

    def run_dense_int8_kern():
        kernels["dense_sub16_rows3"][grid_rows3](
            q_i8, k_i8, v_i8, qks_i8, vs_i8, bias_unpacked_l2, out_buf,
            *q_i8.stride(), *k_i8.stride(), *v_i8.stride(), *bias_unpacked_l2.stride(), *out_buf.stride(),
            h, n, band, 8, D=d, BLOCK_K=64, MODE=1, PRE_LOG2=True, NO_EXP2=False, num_warps=4, num_stages=2,
        )

    def run_dense_int8_e2e():
        kernels["quant_qkv_bh_int8"][(band * h,)](
            q, k, v, q_i8, k_i8, v_i8, qks_i8, vs_i8, n, scale, D=d, num_warps=4,
        )
        run_dense_int8_kern()

    def run_dense_fp8_k64_kern():
        kernels["dense_sub16_rows3"][grid_rows3](
            q_f8, k_f8, v_f8, qks_f8, vs_f8, bias_unpacked_l2, out_buf,
            *q_f8.stride(), *k_f8.stride(), *v_f8.stride(), *bias_unpacked_l2.stride(), *out_buf.stride(),
            h, n, band, 8, D=d, BLOCK_K=64, MODE=2, PRE_LOG2=True, NO_EXP2=False, num_warps=4, num_stages=2,
        )

    def run_dense_fp8_k64_w8_kern():
        kernels["dense_sub16_rows3"][grid_rows3](
            q_f8, k_f8, v_f8, qks_f8, vs_f8, bias_unpacked_l2, out_buf,
            *q_f8.stride(), *k_f8.stride(), *v_f8.stride(), *bias_unpacked_l2.stride(), *out_buf.stride(),
            h, n, band, 8, D=d, BLOCK_K=64, MODE=2, PRE_LOG2=True, NO_EXP2=False, num_warps=8, num_stages=2,
        )

    def run_dense_fp8_k64_e2e():
        kernels["quant_qkv_bh_fp8"][(band * h,)](
            q, k, v, q_f8, k_f8, v_f8, qks_f8, vs_f8, n, scale, D=d, num_warps=4,
        )
        run_dense_fp8_k64_kern()

    def run_diag_bf16_no_exp2():
        kernels["dense_sub16_rows3"][grid_rows3](
            q, k, v, qks_bf_l2, dummy_s, bias_unpacked_l2, out_buf,
            *q.stride(), *k.stride(), *v.stride(), *bias_unpacked_l2.stride(), *out_buf.stride(),
            h, n, band, 8, D=d, BLOCK_K=64, MODE=0, PRE_LOG2=True, NO_EXP2=True, num_warps=4, num_stages=2,
        )

    def run_diag_fp8_no_exp2():
        kernels["dense_sub16_rows3"][grid_rows3](
            q_f8, k_f8, v_f8, qks_f8, vs_f8, bias_unpacked_l2, out_buf,
            *q_f8.stride(), *k_f8.stride(), *v_f8.stride(), *bias_unpacked_l2.stride(), *out_buf.stride(),
            h, n, band, 8, D=d, BLOCK_K=64, MODE=2, PRE_LOG2=True, NO_EXP2=True, num_warps=4, num_stages=2,
        )

    def run_symtile_notrans_bf16():
        kernels["symtile_notrans_rows3"][grid_rows3](
            q, k, v, dummy_s, dummy_s, s_q, s_sc_l2, a_pk, a_sc_l2, out_buf,
            *q.stride(), *k.stride(), *v.stride(),
            *s_q.stride(), *s_sc_l2.stride(), *a_pk.stride(), *a_sc_l2.stride(),
            *out_buf.stride(), h, n, nt, scale, band, 8, D=d, MODE=0, num_warps=4, num_stages=2,
        )

    def run_symtile_notrans_int8_e2e():
        kernels["quant_qkv_bh_int8"][(band * h,)](
            q, k, v, q_i8, k_i8, v_i8, qks_i8, vs_i8, n, scale, D=d, num_warps=4,
        )
        kernels["symtile_notrans_rows3"][grid_rows3](
            q_i8, k_i8, v_i8, qks_i8, vs_i8, s_q, s_sc_l2, a_pk, a_sc_l2, out_buf,
            *q_i8.stride(), *k_i8.stride(), *v_i8.stride(),
            *s_q.stride(), *s_sc_l2.stride(), *a_pk.stride(), *a_sc_l2.stride(),
            *out_buf.stride(), h, n, nt, scale, band, 8, D=d, MODE=1, num_warps=4, num_stages=2,
        )

    def run_symtile_notrans_fp8_e2e():
        kernels["quant_qkv_bh_fp8"][(band * h,)](
            q, k, v, q_f8, k_f8, v_f8, qks_f8, vs_f8, n, scale, D=d, num_warps=4,
        )
        kernels["symtile_notrans_rows3"][grid_rows3](
            q_f8, k_f8, v_f8, qks_f8, vs_f8, s_q, s_sc_l2, a_pk, a_sc_l2, out_buf,
            *q_f8.stride(), *k_f8.stride(), *v_f8.stride(),
            *s_q.stride(), *s_sc_l2.stride(), *a_pk.stride(), *a_sc_l2.stride(),
            *out_buf.stride(), h, n, nt, scale, band, 8, D=d, MODE=2, num_warps=4, num_stages=2,
        )

    run_baseline()
    run_unpack_symtile()
    run_unpack_symtile_l2()
    torch.cuda.synchronize()
    unpack_rel_err = float((bias_unpacked.float() - bias_bf16.float()).norm().item() / bias_bf16.float().norm().item())
    ref_slice = out_base[:4].float()
    ref_norm = ref_slice.norm().clamp_min(1e-12)

    fns = {
        "baseline_bf16_rows3": run_baseline,
        "baseline_bf16_rows3_w8": run_baseline_w8,
        "symtile_unpack_once": run_unpack_symtile_l2,
    }
    errors = {"symtile_unpack_bias_rel_err": round(unpack_rel_err, 5)}

    candidates = (
        ("symtile_amort_int8_e2e", run_dense_int8_e2e, "symtile_amort_int8_kern", run_dense_int8_kern),
        ("symtile_amort_fp8_e2e", run_dense_fp8_k64_e2e, "symtile_amort_fp8_kern", run_dense_fp8_k64_kern),
        ("symtile_amort_fp8_w8_kern", run_dense_fp8_k64_w8_kern, None, None),
        ("symtile_notrans_bf16", run_symtile_notrans_bf16, None, None),
        ("symtile_notrans_int8_e2e", run_symtile_notrans_int8_e2e, None, None),
        ("symtile_notrans_fp8_e2e", run_symtile_notrans_fp8_e2e, None, None),
    )
    for label, fn, klabel, kfn in candidates:
        try:
            fn()
            torch.cuda.synchronize()
            if not torch.isfinite(out_buf).all():
                raise RuntimeError("non-finite output")
            rel_e = float((out_buf[:4].float() - ref_slice).norm().item() / ref_norm.item())
            errors[label] = round(rel_e, 5)
            fns[label] = fn
            if klabel is not None and kfn is not None:
                fns[klabel] = kfn
        except Exception as exc:
            errors[label] = f"FAILED: {type(exc).__name__}: {str(exc).splitlines()[0][:180]}"

    if n == 4096:
        # Diagnostic-only MUFU.EX2 bottleneck isolation (NOT an accuracy-valid attention path!)
        run_diag_bf16_no_exp2()
        run_diag_fp8_no_exp2()
        torch.cuda.synchronize()
        fns["diag_bf16_no_exp2"] = run_diag_bf16_no_exp2
        fns["diag_fp8_no_exp2"] = run_diag_fp8_no_exp2

    timings = _paired_time_kernels(fns, warm_iters=3, rounds=8)
    n_bands = n // band
    base_full_ms = timings["baseline_bf16_rows3"]["median_ms"] * n_bands
    unpack_ms = timings["symtile_unpack_once"]["median_ms"]
    full_op_summary = {"n_bands": n_bands, "baseline_full_ms": round(base_full_ms, 2), "unpack_once_ms": round(unpack_ms, 4)}
    for k in ("symtile_amort_int8_e2e", "symtile_amort_fp8_e2e"):
        if k in timings:
            full_ms = timings[k]["median_ms"] * n_bands + unpack_ms
            full_op_summary[k] = {
                "full_ms": round(full_ms, 2),
                "speedup_vs_baseline": round(base_full_ms / max(full_ms, 1e-9), 3),
                "unpack_share_pct": round(100.0 * unpack_ms / max(full_ms, 1e-9), 3),
            }

    rec = {
        "band": band,
        "heads": h,
        "bias_bf16_mib": round(st_b.bf16_baseline_bytes() / MIB, 2),
        "bias_symtile_mib": round(st_b.nbytes() / MIB, 2),
        "bias_compression": round(st_b.compression_ratio_vs_bf16(), 3),
        "rel_err_vs_bf16": errors,
        "timings": timings,
        "full_n_triattn_amortized": full_op_summary,
    }
    print(
        f"[47v2 TriAttn N={n}] bias {rec['bias_bf16_mib']}->{rec['bias_symtile_mib']} MiB ({rec['bias_compression']}x, unpack={unpack_ms:.4f}ms) | "
        + " | ".join(
            f"{kn}={vt['median_ms']:.2f}ms({vt['speedup_vs_baseline']}x)" for kn, vt in timings.items() if kn != "symtile_unpack_once"
        )
        + f" | errs={errors}",
        flush=True,
    )
    return rec


def bench_symtile_triattn(kernels: dict, device: torch.device) -> dict:
    results = {}
    for n in (2048, 4096, 6144):
        results[f"N{n}"] = _bench_one_triattn_n(kernels, n, device)
        torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------ Benchmark 2: Fused Quant + Native SM120 TriMul


def _bench_one_trimul_shape(kernels: dict, sname: str, m: int, n: int, k: int, device: torch.device) -> dict:
    recipe_nv4 = F.ScalingType.BlockWise1x16
    swz = F.SwizzleType.SWIZZLE_32_4_4
    g = torch.Generator(device=device).manual_seed(303 + m + n)
    a_bf = (torch.randn((m, k), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    gate_bf = torch.randn((m, k), generator=g, device=device, dtype=torch.bfloat16).contiguous()
    b_bf = (torch.randn((n, k), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    b_bf_t = b_bf.t()

    b_i8 = torch.empty((n, k), device=device, dtype=torch.int8)
    sb_i8 = torch.empty((n,), device=device, dtype=torch.float32)
    kernels["quant_int8_row"][(n,)](b_bf, b_i8, sb_i8, n, k, *b_bf.stride(), *b_i8.stride(), BLOCK_K=1024, num_warps=4)
    b_i8_t = b_i8.t()

    ks = k // 16
    b_nv4_u8 = torch.empty((n, k // 2), device=device, dtype=torch.uint8)
    sb_nv4_swz = torch.empty((n, ks), device=device, dtype=torch.float8_e4m3fn)
    bm_q, bg_q = (32, 8) if (m % 32 == 0 and n % 32 == 0 and ks % 8 == 0) else (16, 4)
    kernels["quant_nvfp4_swz"][(n // bm_q, ks // bg_q)](
        b_bf, b_bf, b_nv4_u8, sb_nv4_swz, n, k, ks, BLOCK_M=bm_q, BLOCK_G=bg_q, FUSE_SIGMOID_GATE=False, num_warps=4,
    )
    b_nv4_t = b_nv4_u8.view(torch.float4_e2m1fn_x2).t()
    sb_nv4_candidates = [("view_ks_n", sb_nv4_swz.view(ks, n)), ("t_view", sb_nv4_swz.t())]

    a_i8 = torch.empty((m, k), device=device, dtype=torch.int8)
    sa_i8 = torch.empty((m,), device=device, dtype=torch.float32)
    out_bf = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    a_nv4_u8 = torch.empty((m, k // 2), device=device, dtype=torch.uint8)
    sa_nv4_swz = torch.empty((m, ks), device=device, dtype=torch.float8_e4m3fn)

    def run_bf16():
        return torch.mm(a_bf, b_bf_t)

    def run_bf16_gated():
        return torch.mm(a_bf * torch.sigmoid(gate_bf), b_bf_t)

    def run_int8_gemm_only():
        return torch._int_mm(a_i8, b_i8_t)

    def run_fused_int8_e2e():
        kernels["quant_int8_row"][(m,)](a_bf, a_i8, sa_i8, m, k, *a_bf.stride(), *a_i8.stride(), BLOCK_K=1024, num_warps=4)
        c_i32 = torch._int_mm(a_i8, b_i8_t)
        kernels["dequant_i32_bf16"][((m + 63) // 64, (n + 63) // 64)](
            c_i32, sa_i8, sb_i8, out_bf, m, n, BLOCK_M=64, BLOCK_N=64, num_warps=4,
        )
        return out_bf

    ref_out = run_bf16().float()
    ref_norm = ref_out[:64, :256].norm().clamp_min(1e-12)
    ref_gated = run_bf16_gated().float()
    ref_g_norm = ref_gated[:64, :256].norm().clamp_min(1e-12)
    got_i8 = run_fused_int8_e2e().float()
    err_i8 = float((got_i8[:64, :256] - ref_out[:64, :256]).norm().item() / ref_norm.item())

    fns = {
        "baseline_bf16_mm": run_bf16,
        "baseline_bf16_gated_mm": run_bf16_gated,
        "fused_int8_e2e": run_fused_int8_e2e,
        "int8_gemm_only": run_int8_gemm_only,
    }
    errs = {"fused_int8_e2e": round(err_i8, 5)}

    nv4_best = None
    nv4_errs = []
    kernels["quant_nvfp4_swz"][(m // bm_q, ks // bg_q)](
        a_bf, gate_bf, a_nv4_u8, sa_nv4_swz, m, k, ks, BLOCK_M=bm_q, BLOCK_G=bg_q, FUSE_SIGMOID_GATE=False, num_warps=4,
    )
    for cname, sb_cand in sb_nv4_candidates:
        try:
            got_nv4 = F.scaled_mm(
                a_nv4_u8.view(torch.float4_e2m1fn_x2), b_nv4_t,
                [sa_nv4_swz], [recipe_nv4], [sb_cand], [recipe_nv4],
                swizzle_a=[swz], swizzle_b=[swz], output_dtype=torch.bfloat16,
            ).float()
            torch.cuda.synchronize()
            err_nv4 = float((got_nv4[:64, :256] - ref_out[:64, :256]).norm().item() / ref_norm.item())
            if torch.isfinite(got_nv4).all() and (nv4_best is None or err_nv4 < nv4_best[0]):
                nv4_best = (err_nv4, cname, sb_cand)
            nv4_errs.append(f"{cname}:{err_nv4:.4f}")
        except Exception as exc:
            nv4_errs.append(f"{cname}:ERR({type(exc).__name__}:{str(exc).splitlines()[0][:80]})")

    if nv4_best is not None and nv4_best[0] <= 0.35:
        err_nv4, _, sb_nv4_ok = nv4_best
        errs["fused_nvfp4_e2e"] = round(err_nv4, 5)

        def run_nvfp4_gemm_only(sb_use=sb_nv4_ok):
            return F.scaled_mm(
                a_nv4_u8.view(torch.float4_e2m1fn_x2), b_nv4_t,
                [sa_nv4_swz], [recipe_nv4], [sb_use], [recipe_nv4],
                swizzle_a=[swz], swizzle_b=[swz], output_dtype=torch.bfloat16,
            )

        def run_fused_nvfp4_e2e(sb_use=sb_nv4_ok):
            kernels["quant_nvfp4_swz"][(m // bm_q, ks // bg_q)](
                a_bf, gate_bf, a_nv4_u8, sa_nv4_swz, m, k, ks, BLOCK_M=bm_q, BLOCK_G=bg_q, FUSE_SIGMOID_GATE=False, num_warps=4,
            )
            return F.scaled_mm(
                a_nv4_u8.view(torch.float4_e2m1fn_x2), b_nv4_t,
                [sa_nv4_swz], [recipe_nv4], [sb_use], [recipe_nv4],
                swizzle_a=[swz], swizzle_b=[swz], output_dtype=torch.bfloat16,
            )

        def run_fused_gate_nvfp4_e2e(sb_use=sb_nv4_ok):
            kernels["quant_nvfp4_swz"][(m // bm_q, ks // bg_q)](
                a_bf, gate_bf, a_nv4_u8, sa_nv4_swz, m, k, ks, BLOCK_M=bm_q, BLOCK_G=bg_q, FUSE_SIGMOID_GATE=True, num_warps=4,
            )
            return F.scaled_mm(
                a_nv4_u8.view(torch.float4_e2m1fn_x2), b_nv4_t,
                [sa_nv4_swz], [recipe_nv4], [sb_use], [recipe_nv4],
                swizzle_a=[swz], swizzle_b=[swz], output_dtype=torch.bfloat16,
            )

        got_gnv4 = run_fused_gate_nvfp4_e2e().float()
        torch.cuda.synchronize()
        errs["fused_gate_nvfp4_e2e"] = round(float((got_gnv4[:64, :256] - ref_gated[:64, :256]).norm().item() / ref_g_norm.item()), 5)
        fns["fused_nvfp4_e2e"] = run_fused_nvfp4_e2e
        fns["fused_gate_nvfp4_e2e"] = run_fused_gate_nvfp4_e2e
        fns["nvfp4_gemm_only"] = run_nvfp4_gemm_only
    else:
        errs["fused_nvfp4_e2e"] = "FAILED: " + " ; ".join(nv4_errs)

    timings = _paired_time_kernels(fns, warm_iters=5, rounds=12)
    gated_speedup = None
    if "fused_gate_nvfp4_e2e" in timings:
        gated_speedup = round(
            timings["baseline_bf16_gated_mm"]["median_ms"] / max(timings["fused_gate_nvfp4_e2e"]["median_ms"], 1e-9), 3
        )
    rec = {
        "m": m,
        "n": n,
        "k": k,
        "operand_b_mib": {
            "bf16": round(b_bf.numel() * 2 / MIB, 2),
            "int8": round((b_i8.numel() + sb_i8.numel() * 4) / MIB, 2),
            "nvfp4": round((b_nv4_u8.numel() + sb_nv4_swz.numel()) / MIB, 2),
        },
        "rel_err_vs_bf16": errs,
        "gated_nvfp4_vs_gated_bf16": gated_speedup,
        "timings": timings,
    }
    print(
        f"[47v2 TriMul {sname}] "
        + " | ".join(
            f"{kn}={vt['median_ms']:.4f}ms({vt['speedup_vs_baseline']}x)" for kn, vt in timings.items()
        )
        + f" | gated_nvfp4/gated_bf16={gated_speedup}x | errs={errs}",
        flush=True,
    )
    return rec


def bench_fused_trimul(kernels: dict, device: torch.device) -> dict:
    results = {}
    shapes = (
        ("trimul_band256_n4096", 256, 4096, 4096),
        ("trimul_band512_n4096", 512, 4096, 4096),
        ("trimul_band1024_n4096", 1024, 4096, 4096),
        ("trimul_full_n4096", 4096, 4096, 4096),
        ("trimul_band256_n6528", 256, 6528, 6528),
        ("diff_qkv_n4096", 4096, 2304, 768),
        ("diff_ffn_up_n4096", 4096, 1536, 768),
        ("diff_ffn_dn_n4096", 4096, 768, 1536),
    )
    for sname, m, n, k in shapes:
        results[sname] = _bench_one_trimul_shape(kernels, sname, m, n, k, device)
        torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------ Benchmark 4: Real Pinned-Host PCIe H2D + Unpack


def _bench_one_pcie_tensor(kernels: dict, ch: int, n: int, device: torch.device) -> dict:
    nt = n // 64
    g = torch.Generator(device=device).manual_seed(707 + ch)
    x_gpu = torch.randn((ch, n, n), generator=g, device=device, dtype=torch.bfloat16)
    st_gpu = pack_symtile(x_gpu, tile_size=64, group_size=32, channels_last=False)

    host_bf = x_gpu.to("cpu", non_blocking=False).pin_memory()
    host_sq = st_gpu.s_q.to("cpu").pin_memory()
    host_ss = st_gpu.s_scale.to("cpu").pin_memory()
    host_ap = st_gpu.a_packed.to("cpu").pin_memory()
    host_as = st_gpu.a_scale.to("cpu").pin_memory()

    dst_bf = torch.empty_like(x_gpu)
    dst_sq = torch.empty_like(st_gpu.s_q)
    dst_ss = torch.empty_like(st_gpu.s_scale)
    dst_ap = torch.empty_like(st_gpu.a_packed)
    dst_as = torch.empty_like(st_gpu.a_scale)
    bf_bytes = host_bf.numel() * 2
    st_bytes = st_gpu.nbytes()
    del x_gpu, st_gpu

    def run_bf16_h2d():
        dst_bf.copy_(host_bf, non_blocking=True)

    def run_symtile_h2d_only():
        dst_sq.copy_(host_sq, non_blocking=True)
        dst_ss.copy_(host_ss, non_blocking=True)
        dst_ap.copy_(host_ap, non_blocking=True)
        dst_as.copy_(host_as, non_blocking=True)

    def run_symtile_h2d_plus_unpack():
        run_symtile_h2d_only()
        kernels["unpack_symtile_grid"][(nt * nt, ch)](
            dst_sq, dst_ss, dst_ap, dst_as, dst_bf, nt,
            *dst_sq.stride(), *dst_ss.stride(), *dst_ap.stride(), *dst_as.stride(),
            *dst_bf.stride(), num_warps=4,
        )

    timings = _paired_time_kernels(
        {
            "bf16_pcie_h2d": run_bf16_h2d,
            "symtile_pcie_h2d_only": run_symtile_h2d_only,
            "symtile_pcie_h2d_plus_unpack": run_symtile_h2d_plus_unpack,
        },
        warm_iters=2,
        rounds=6,
    )
    bf_gib = bf_bytes / GIB
    st_gib = st_bytes / GIB
    bf_gbps = (bf_bytes / 1e9) / (timings["bf16_pcie_h2d"]["median_ms"] * 1e-3)
    st_eff_gbps = (bf_bytes / 1e9) / (timings["symtile_pcie_h2d_plus_unpack"]["median_ms"] * 1e-3)
    return {
        "bf16_gib": round(bf_gib, 3),
        "symtile_gib": round(st_gib, 3),
        "bf16_pcie_gbps": round(bf_gbps, 2),
        "symtile_effective_gbps": round(st_eff_gbps, 2),
        "timings": timings,
    }


def bench_pcie_offload_symtile(kernels: dict, device: torch.device) -> dict:
    """Pair pinned-host PCIe H2D transfer of BF16 vs SymTile H2D + 1-pass Triton unpack on N=4096."""
    results = {}
    for label, ch in (("diff_superblock_64h_N4096", 64), ("pair_Z_128c_N4096", 128)):
        rec = _bench_one_pcie_tensor(kernels, ch, 4096, device)
        results[label] = rec
        t = rec["timings"]
        print(
            f"[47v3 PCIe {label}] BF16 {rec['bf16_gib']:.2f}GiB={t['bf16_pcie_h2d']['median_ms']:.2f}ms ({rec['bf16_pcie_gbps']:.1f} GB/s) | "
            f"SymTile+unpack {rec['symtile_gib']:.2f}GiB={t['symtile_pcie_h2d_plus_unpack']['median_ms']:.2f}ms "
            f"({t['symtile_pcie_h2d_plus_unpack']['speedup_vs_baseline']}x, eff {rec['symtile_effective_gbps']:.1f} GB/s!)",
            flush=True,
        )
        torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------ Benchmark 3: Real GPU VRAM Footprint (2D AF3 State)


def bench_real_vram_footprint(device: torch.device) -> dict:
    """Measure real simultaneous torch.cuda.memory_allocated() for Z + B + 24-block Diff L up to N=8192."""
    out = {}
    for n in (2048, 4096, 8192):
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated(device)
        bf16_z_b = n * n * 128 * 2
        bf16_bias_b = 4 * n * n * 2
        bf16_diff_b = 24 * 16 * n * n * 2
        bf16_total_gib = (bf16_z_b + bf16_bias_b + bf16_diff_b) / GIB

        # Pack Z (128 ch) in 4 chunks of 32 channels so temporary FP32 staging fits 96 GiB even at N=8192!
        st_z_chunks = []
        for _ in range(4):
            z_ch = torch.randn((32, n, n), device=device, dtype=torch.bfloat16)
            st_z_chunks.append(pack_symtile(z_ch, tile_size=64, group_size=32, channels_last=False))
            del z_ch
        b_tmp = torch.randn((4, n, n), device=device, dtype=torch.bfloat16)
        st_b = pack_symtile(b_tmp, tile_size=64, group_size=32, channels_last=False)
        del b_tmp
        # Pack Diffusion L (384 heads = 24 blocks x 16 heads) in 12 chunks of 32 heads (peak temp <= 16 GiB at N=8192!)
        st_diff_chunks = []
        for _ in range(12):
            l_ch = torch.randn((32, n, n), device=device, dtype=torch.bfloat16)
            st_diff_chunks.append(pack_symtile(l_ch, tile_size=64, group_size=32, channels_last=False))
            del l_ch

        torch.cuda.empty_cache()
        live_symtile_gib = (torch.cuda.memory_allocated(device) - base_mem) / GIB
        z_sym_b = sum(x.nbytes() for x in st_z_chunks)
        d_sym_b = sum(x.nbytes() for x in st_diff_chunks)
        exact_bytes_gib = (z_sym_b + st_b.nbytes() + d_sym_b) / GIB

        out[f"N{n}"] = {
            "bf16_total_gib": round(bf16_total_gib, 3),
            "symtile_live_cuda_alloc_gib": round(live_symtile_gib, 3),
            "symtile_exact_tensor_gib": round(exact_bytes_gib, 3),
            "vram_saved_gib": round(bf16_total_gib - live_symtile_gib, 3),
            "compression_vs_bf16": round(bf16_total_gib / max(live_symtile_gib, 1e-9), 3),
            "breakdown_mib": {
                "Z_bf16": round(bf16_z_b / MIB, 1),
                "Z_symtile": round(z_sym_b / MIB, 1),
                "B_bf16": round(bf16_bias_b / MIB, 1),
                "B_symtile": round(st_b.nbytes() / MIB, 1),
                "DiffL_bf16": round(bf16_diff_b / MIB, 1),
                "DiffL_symtile": round(d_sym_b / MIB, 1),
            },
        }
        print(
            f"[47v2 Real VRAM N={n}] BF16={bf16_total_gib:.2f} GiB -> SymTile live={live_symtile_gib:.2f} GiB "
            f"(saved {bf16_total_gib - live_symtile_gib:.2f} GiB, {out[f'N{n}']['compression_vs_bf16']}x smaller!)",
            flush=True,
        )
        del st_z_chunks, st_b, st_diff_chunks
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ CLI & Dry-Run


def run_dry_check() -> dict:
    g = torch.Generator().manual_seed(7)
    x = torch.randn((128, 64), generator=g, dtype=torch.bfloat16) * 0.5
    pk, sc = quant_e2m1_nibbles_ref(x)
    rec = dequant_e2m1_nibbles_ref(pk, sc)
    rel_e = float((rec - x.float()).norm().item() / x.float().norm().item())
    swz = swizzle_32_4_4_ref(sc)
    return {"e2m1_roundtrip_rel_err": round(rel_e, 5), "swizzle_shape": list(swz.shape)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.dry_run:
        dry = run_dry_check()
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gate": "gate47_pairstate_real_gpu_poc", "mode": "dry-run", "commit": commit, "dry": dry}
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 47 dry-run] ok e2m1_err={dry['e2m1_roundtrip_rel_err']}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda")
    kernels = _build_triton_kernels()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "gate": "gate47_pairstate_real_gpu_poc_v2",
        "level": "Level-4 Real-GPU Kernel Speedup & Real VRAM Proof (Blackwell SM120)",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
    }

    print("\n=== Gate 47v2-1: Real Triton SymTile (Amortized + Zero-Trans) + Sub-16-Bit TriAttn ===", flush=True)
    payload["symtile_triattn"] = bench_symtile_triattn(kernels, device)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Gate 47v2-2: Real Fused Triton Quant/Gate + SM120 NVFP4 & INT8 TriMul ===", flush=True)
    payload["fused_trimul"] = bench_fused_trimul(kernels, device)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Gate 47v3-3: Real GPU VRAM Allocation (Z + TriAttn B + 24-Block Diffusion L, up to N=8192) ===", flush=True)
    payload["real_vram_footprint"] = bench_real_vram_footprint(device)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Gate 47v3-4: Real Pinned-Host PCIe H2D + SymTile Triton Unpack (N=4096) ===", flush=True)
    payload["pcie_offload_symtile"] = bench_pcie_offload_symtile(kernels, device)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Gate 47v3 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
